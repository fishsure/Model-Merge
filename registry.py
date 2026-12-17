"""Paths, expert order and frozen Hub revisions."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("MERGE_MODELS", ROOT / "models")).resolve()
DATA = Path(os.environ.get("MERGE_DATA", ROOT / "data")).resolve()
VENDOR = ROOT / "vendor"
BASE = MODEL_DIR / "base"
EXPERTS = {
    k: MODEL_DIR / k
    for k in ("sciknoweval", "synlogic", "scienceworld", "alfworld", "webshop")
}
METADATA = {
    "tokenizer.json",
    "tokenizer_config.json",
    "config.json",
    "processor_config.json",
    "generation_config.json",
    "chat_template.jinja",
}
REVISIONS = json.loads((ROOT / "models.lock.json").read_text())
REPOS = {
    "base": "Qwen/Qwen3.5-4B",
    **{k: f"fishsure/Qwen3.5-4B-{k}-expert" for k in EXPERTS},
}

if __name__ == "__main__":
    import argparse

    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "names", nargs="*", help="base or expert names; defaults to all six"
    )
    for key in parser.parse_args().names or REPOS:
        repo = REPOS[key]
        snapshot_download(
            repo,
            revision=REVISIONS[repo],
            local_dir=MODEL_DIR / key,
            allow_patterns=["*.safetensors", "*.json", "*.jinja", "*.txt", "LICENSE"],
        )
