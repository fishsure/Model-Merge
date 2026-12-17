"""Re-score cached SynLogic responses from this CLI or a historical veRL dump."""

import argparse
import json
from pathlib import Path

from evaluate import metrics
from registry import DATA
from synlogic import compute_score


def rescore(path):
    rows = [json.loads(l) for l in (DATA / "synlogic.jsonl").read_text().splitlines()]
    by_prompt = {r["prompt"]: r for r in rows}
    by_id = {r["id"]: r for r in rows}
    if len(by_prompt) != 350 or len(by_id) != 350:
        raise ValueError("Expected 350 unique puzzles")
    if path.is_dir():
        source = (json.loads(p.read_text()) for p in sorted(path.glob("*.json")))
    else:
        source = (json.loads(l) for l in path.read_text().splitlines())
    results = {}
    for record in source:
        if "gts" in record:
            game = json.loads(record["gts"])
            row = by_prompt[game["question"]]
            if row["game"] != game:
                raise ValueError("Mismatched game metadata")
            answer = record["output"]
        else:
            row = by_id[record["id"]]
            answer = record["response"]
        key = row["id"]
        if key in results:
            raise ValueError("Duplicate puzzle")
        acc = compute_score(
            row["source"], answer, json.dumps(row["game"], ensure_ascii=False)
        )["acc"]
        results[key] = {"acc": acc, "old": record["acc"], "task": row["source"]}
    if results.keys() != by_id.keys():
        raise ValueError("Incomplete responses")
    return {
        **metrics("synlogic", list(results.values())),
        "old_correct": sum(r["old"] for r in results.values()),
        "correct": sum(r["acc"] for r in results.values()),
        "changed": [i for i, r in results.items() if r["old"] != r["acc"]],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    print(json.dumps(rescore(parser.parse_args().path), indent=2))
