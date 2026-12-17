import hashlib
import json
import random
import re
from collections import defaultdict

EXPECTED_SHA256 = "93dcf1f58acd527fe5b8b5c1697d18c73c2dff70e10dafae3edbea84bac08678"
SEED = 20260916
REVISION = "92ef969ad0a8bd6e195e0ac18af2c46e307e0cc2"
PAPER_INSTRUCTION = (
    "Given a question and four options, select the right answer. "
    "Respond with <reasoning> ... </reasoning> and <answer> ... </answer>. "
    "For the answer, only output the letter corresponding to the correct option."
)


def question_key(row: dict) -> str:
    normalized = re.sub(r"\s+", " ", row["question"].casefold()).strip()
    return hashlib.sha256(normalized.encode()).hexdigest()


def prompt_for(row: dict) -> str:
    choices = row["choices"]
    options = "\n".join(
        f"{label}. {value}"
        for label, value in zip(choices["label"], choices["text"], strict=True)
    )
    return (
        f"{PAPER_INSTRUCTION}\n\n"
        f"Question:\n{row['question'].strip()}\n\nOptions:\n{options}"
    )


def load(SOURCE):
    actual_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if actual_hash != EXPECTED_SHA256:
        raise SystemExit(f"Unexpected SciKnowEval V2 SHA-256: {actual_hash}")
    with SOURCE.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    if len(records) != 28392:
        raise SystemExit(f"Unexpected row count: {len(records)}")

    eligible = [
        row
        for row in records
        if row["details"].get("level") == "L3"
        and row["type"] == "mcq-4-choices"
        and row.get("answerKey") in {"A", "B", "C", "D"}
        and len(row["choices"]["text"]) == 4
        and len(row["choices"]["label"]) == 4
    ]
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in eligible:
        groups[question_key(row)].append(row)
    # Keep one copy of repeated questions. Conflicting answer keys need manual review.
    conflicts = [
        key
        for key, group in groups.items()
        if len({row["answerKey"] for row in group}) != 1
    ]
    # Some repeated questions reorder their options, so their letters differ.
    # Exclude these ambiguous groups from the pilot instead of guessing a label.
    unique = [group[0] for key, group in groups.items() if key not in conflicts]

    by_domain: dict[str, list[dict]] = defaultdict(list)
    for row in unique:
        by_domain[row["domain"]].append(row)
    splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    for domain, domain_rows in sorted(by_domain.items()):
        rng = random.Random(f"{SEED}-{domain}")
        domain_rows.sort(key=question_key)
        rng.shuffle(domain_rows)
        n_train = round(len(domain_rows) * 0.8)
        n_val = round(len(domain_rows) * 0.1)
        splits["train"].extend(domain_rows[:n_train])
        splits["validation"].extend(domain_rows[n_train : n_train + n_val])
        splits["test"].extend(domain_rows[n_train + n_val :])

    seen: set[str] = set()
    for name, rows in splits.items():
        keys = {question_key(row) for row in rows}
        if seen & keys:
            raise SystemExit(f"Question leakage in {name}")
        seen |= keys

    test_rows = []
    for row in splits["test"]:
        test_rows.append(
            {
                "id": f"sciknoweval-{question_key(row)[:20]}",
                "benchmark": "sciknoweval_l3_mcq_holdout",
                "subject": row["domain"],
                "question": row["question"],
                "prompt": prompt_for(row),
                "ground_truth": {"type": "choice", "answer": row["answerKey"]},
                "metadata": row["details"],
            }
        )
    return test_rows
