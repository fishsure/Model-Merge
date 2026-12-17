"""Fetch upstream evaluation inputs; export no training rows."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import sciknoweval
from registry import DATA, ROOT, VENDOR
from synlogic import REVISION

REPOS = {
    "CAPO": ("AgentR1/CAPO", "175e6b6af4d452bc05d3ed548c3be36234711642"),
    "SynLogic": ("MiniMax-AI/SynLogic", "d8c527fd17edb739172619efb9b681805fc74b8d"),
}
COUNTS = {
    "sciknoweval": 405,
    "synlogic": 350,
    "scienceworld": 1819,
    "alfworld": 274,
    "webshop": 200,
}


def split(name):
    return [
        json.loads(l)
        for l in (ROOT / "splits" / (name + ".jsonl")).read_text().splitlines()
    ]


def vendor(name):
    repo, rev = REPOS[name]
    p = VENDOR / name
    if not p.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                "https://github.com/" + repo + ".git",
                str(p),
            ],
            check=True,
        )
        subprocess.run(["git", "-C", str(p), "checkout", "--detach", rev], check=True)
    if (
        subprocess.check_output(
            ["git", "-C", str(p), "rev-parse", "HEAD"], text=True
        ).strip()
        != rev
    ):
        raise ValueError(f"Expected {repo} at {rev}")
    return p


def verified(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch: {path}")
    return path


def fetch(name, url, digest):
    path = DATA / name
    if not path.is_file():
        tmp = path.with_suffix(".part")
        subprocess.run(
            ["curl", "--fail", "--location", "--retry", "3", url, "-o", str(tmp)],
            check=True,
        )
        verified(tmp, digest).replace(path)
    return verified(path, digest)


def prepare(task):
    if task == "scienceworld":
        for name, v in split("scienceworld"):
            yield dict(id=f"{name}/{v}", task=name, variation=v)
    elif task == "sciknoweval":
        p = fetch(
            "sciknoweval_raw.jsonl",
            f"https://huggingface.co/datasets/hicai-zju/SciKnowEval/resolve/{sciknoweval.REVISION}/data/v2/sciknoweval_test_v2.jsonl",
            sciknoweval.EXPECTED_SHA256,
        )
        rows = {r["id"]: r for r in sciknoweval.load(p)}
        if set(rows) != set(split("ske")):
            raise ValueError("SciKnowEval split drift")
        for k in split("ske"):
            yield dict(
                id=k, prompt=rows[k]["prompt"], answer=rows[k]["ground_truth"]["answer"]
            )
    elif task == "synlogic":
        import pyarrow.parquet as pq

        vendor("SynLogic")
        p = fetch(
            "validation-hard.parquet",
            f"https://huggingface.co/datasets/MiniMaxAI/SynLogic/resolve/{REVISION}/synlogic_hard/validation.parquet",
            "b0387f1fc34f555c6d110449cde99a77f8b1aa638bd9479bee9fc6d4eed819ef",
        )
        for i, r in enumerate(
            pq.read_table(p, columns=["extra_info", "data_source"]).to_pylist()
        ):
            game = json.loads(r["extra_info"]["game_data_str"])
            game.pop("gpt_response", None)
            yield dict(
                id=str(i),
                prompt=game["question"],
                game=game,
                source="synlogic_hard/" + r["data_source"].removeprefix("val/"),
            )
    elif task == "alfworld":
        sys.path.insert(0, str(vendor("CAPO")))
        from recipe.alfworld.prepare_alfworld_arft import _extract_goal_text

        url = "https://github.com/alfworld/alfworld/releases/download/"
        games = fetch(
            "games.zip",
            url + "0.4.2/json_2.1.3_tw-pddl.zip",
            "5df77ea759f2211a4106082839ddbbb790f1ba4e7d097ed732cf453f72aa36cf",
        )
        traj = fetch(
            "trajectories.zip",
            url + "0.2.2/json_2.1.1_json.zip",
            "25171f16e20ad7b048c47275c45b0babf3aa1cbab29cec97387922350a9844bc",
        )
        with zipfile.ZipFile(games) as z, zipfile.ZipFile(traj) as t:
            for group in ["valid_seen", "valid_unseen"]:
                for rel in split(group):
                    if Path(rel).parts[0] != group or ".." in Path(rel).parts:
                        raise ValueError(rel)
                    buf = z.read("json_2.1.1/" + rel)
                    desc = json.loads(
                        t.read(
                            "json_2.1.1/" + str(Path(rel).with_name("traj_data.json"))
                        )
                    )
                    goal = _extract_goal_text(json.loads(buf), desc)
                    target = DATA / "games" / rel
                    target.parent.mkdir(exist_ok=True, parents=True)
                    target.write_bytes(buf)
                    yield dict(
                        id=rel, game_relative_path=rel, goal_text=goal, split=group
                    )
    elif task == "webshop":
        import pyarrow.parquet as pq

        repo = vendor("CAPO")
        fetch(
            "items_shuffle_1000.json",
            "https://huggingface.co/datasets/YWZBrandon/webshop-data/resolve/ce990fff5aee388db2706f07820c578ab68e0453/items_shuffle_1000.json",
            "30a4765c3a327af72d9a9a95a6b2486d516f0fa1d3ecd83681901ce82a21b269",
        )
        fetch(
            "items_ins_v2_1000.json",
            "https://huggingface.co/datasets/YWZBrandon/webshop-data/resolve/ce990fff5aee388db2706f07820c578ab68e0453/items_ins_v2_1000.json",
            "f88a36314a397b53b3d9c3fa5878e5f7b26d35019a51ec83fbedeca61a948f6f",
        )
        test = verified(
            repo / "data/webshop/test.parquet",
            "4b81568230463a0e6ff54b23f8eca0d60a93daa629477d9a48c52b15eb2febb0",
        )
        indices = [
            r["goal_index"] for r in pq.read_table(test)["extra_info"].to_pylist()
        ]
        if indices != split("webshop"):
            raise ValueError("WebShop goal sequence changed")
        for i in indices:
            yield dict(id=str(i), goal_index=i)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*")
    DATA.mkdir(exist_ok=True, parents=True)
    for task in parser.parse_args().tasks or COUNTS:
        if task not in COUNTS:
            parser.error(task)
        rows = list(prepare(task))
        if len(rows) != len(set(r["id"] for r in rows)) or len(rows) != COUNTS[task]:
            raise ValueError(task)
        target = DATA / (task + ".jsonl")
        if target.is_symlink():
            raise ValueError(f"Refusing to write through a symlink: {target}")
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=DATA, delete=False
        ) as tmp:
            for row in rows:
                tmp.write(json.dumps(row, ensure_ascii=False) + "\n")
        Path(tmp.name).replace(target)
        print(task, len(rows), hashlib.sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
