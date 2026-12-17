"""Single-rollout evaluation using a local vLLM completions server."""

import argparse
import atexit
import functools
import hashlib
import json
import os
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

import scienceworld_harness as sw
from episodes import Episode
from prepare import COUNTS
from registry import DATA, VENDOR

SYSTEM = "Complete the task in the simulator. Return exactly one action per turn, without reasoning or Markdown. Use the available commands. In WebShop use search[query] or click[label]."


def extract_choice(text):
    matches = re.findall(r"<answer>\s*([A-D])\s*</answer>", text, re.I) or re.findall(
        r"final(?: answer)?\s*[:：]\s*([A-D])", text, re.I
    )
    return matches[-1].upper() if matches else None


def generate(args, ids, limit, task):
    body = dict(
        model=args.model, prompt=ids, max_tokens=limit, temperature=0.0, top_p=1.0
    )
    if task == "sciknoweval":
        body.update(temperature=0.6, top_p=0.95)
    if task in ("scienceworld", "alfworld", "webshop"):
        body["stop"] = ["\n", "\r"]
    headers = {"Content-Type": "application/json"}
    if os.environ.get("VLLM_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["VLLM_API_KEY"]
    req = urllib.request.Request(
        args.url.rstrip("/") + "/completions",
        data=json.dumps(body).encode(),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=args.timeout) as f:
        reply = json.load(f)
    choice = reply["choices"][0]
    if choice.get("finish_reason") not in {"stop", "length"}:
        raise RuntimeError("Unexpected completion termination")
    return choice["text"]


@functools.lru_cache(maxsize=1)
def science():
    from scienceworld import ScienceWorldEnv

    env = ScienceWorldEnv(envStepLimit=40)
    atexit.register(env.close)
    return env


def run_agent(task, row, ask):
    world = task == "scienceworld"
    steps = {"scienceworld": 40, "alfworld": 20, "webshop": 15}[task]
    if world:
        env = science()
        env.load(row["task"], row["variation"], "easy")
        obs, info = env.reset()
        info = sw.refresh_state(env, obs, info)
        prompt = sw.initial_state_prompt(env, obs, info)
        score = float(info.get("score", 0))
    else:
        if str(VENDOR / "CAPO") not in sys.path:
            sys.path.insert(0, str(VENDOR / "CAPO"))
        ep = Episode(
            task,
            str(DATA),
            str(VENDOR / "CAPO/data/webshop/index"),
            "small",
            steps,
            row,
        )
        ep.reset()
        prompt = ep.prompt()
        score = 0.0
    messages = [dict(role="system", content=sw.SYSTEM_PROMPT if world else SYSTEM)]
    trace = []
    actions = []
    repeats = Counter()
    stalled = 0
    success = False
    reason = "steps"
    try:
        for _ in range(steps):
            messages.append(dict(role="user", content=prompt))
            text = ask(messages, 64 if world else 96)
            if text is None:
                reason = "context"
                break
            messages.append(dict(role="assistant", content=text))
            if world:
                try:
                    action = sw.checked_action(text, info)
                except ValueError as exc:
                    action = text.strip()
                    obs = f"Invalid action (not executed): {exc}"
                    delta, done = 0, False
                else:
                    obs, delta, done, info = env.step(action)
                actions.append(action)
                if not done:
                    info = sw.refresh_state(env, obs, info)
                current = float(info.get("score", score + delta))
                key = (action.casefold().strip(), obs.casefold().strip())
                repeats[key] += 1
                if current > score:
                    stalled = 0
                    repeats.clear()
                else:
                    stalled += 1
                score = current
                success = score >= 100
                if not done:
                    prompt = sw.next_state_prompt(
                        obs,
                        info,
                        previous_action=action,
                        score_delta=delta,
                        recent_actions=actions,
                    )
            else:
                action = re.sub(
                    r"^(?:action|command)\s*:\s*", "", text.strip(), flags=re.I
                ).strip("` ")
                reward, done, success, valid = ep.step(action)
                if done:
                    score = reward
                if task == "alfworld":
                    prompt = (
                        ep.prompt(include_goal=False)
                        if valid
                        else "Invalid command. State is unchanged. Choose a different available action from the latest observation."
                    )
                else:
                    prompt = (
                        "" if valid else "Invalid command. State remains unchanged.\n"
                    ) + ep.prompt()
            trace.append(dict(action=action, score=score))
            if done:
                reason = "done"
                break
            if world and (repeats[key] >= 4 or stalled >= 20):
                reason = "loop" if repeats[key] >= 4 else "no_progress"
                break
    finally:
        if not world:
            ep.close()
    return dict(
        success=int(success),
        score=score,
        trace=trace,
        termination=reason,
        split=row.get("split"),
    )


@functools.lru_cache(maxsize=3)
def tokenizer(path, mode):
    from transformers import AutoTokenizer

    t = AutoTokenizer.from_pretrained(path, local_files_only=True)
    return (
        sw.action_tokenizer(t)
        if mode == "scienceworld"
        else sw.canonical_action_tokenizer(t)
        if mode == "agent"
        else t
    )


def evaluate(args, task, row):
    qa = task in ("sciknoweval", "synlogic")
    tok = tokenizer(
        args.tokenizer,
        "qa" if qa else "scienceworld" if task == "scienceworld" else "agent",
    )
    first = None

    def ask(messages, cap):
        nonlocal first
        ids = tok.apply_chat_template(
            messages,
            enable_thinking=False,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
        )
        if first is None:
            first = len(ids)
        if qa:
            if first > 8192:
                raise ValueError("QA prompt overflow")
        else:
            if first > 2048:
                raise ValueError("Agent prompt overflow")
            remaining = (14336 if task == "scienceworld" else 6144) - (len(ids) - first)
            cap = min(cap, remaining - int(task != "scienceworld"))
            if cap < 1:
                return None
        return generate(args, ids, cap, task)

    if qa:
        text = ask([dict(role="user", content=row["prompt"])], 8192)
        if task == "sciknoweval":
            correct = extract_choice(text) == row["answer"]
        else:
            from synlogic import compute_score

            correct = compute_score(
                row["source"], text, json.dumps(row["game"], ensure_ascii=False)
            )["acc"]
        result = dict(acc=int(correct), response=text)
    else:
        result = run_agent(task, row, ask)
    return dict(id=row["id"], **result)


def metrics(task, rows):
    def mean(k, group=None):
        values = [x[k] for x in rows if group is None or x["split"] == group]
        return sum(values) / len(values) if values else None

    if task in ("sciknoweval", "synlogic"):
        return {task + "_accuracy": 100 * mean("acc")}
    if task == "alfworld":
        return {
            "alfworld_" + g: 100 * mean("success", "valid_" + g)
            for g in ("seen", "unseen")
            if mean("success", "valid_" + g) is not None
        }
    return {
        task + "_success": 100 * mean("success"),
        task + "_score": mean("score") * (100 if task == "webshop" else 1),
    }


def average(m):
    return (
        m["sciknoweval_accuracy"]
        + m["synlogic_accuracy"]
        + m["scienceworld_success"]
        + (m["alfworld_seen"] + m["alfworld_unseen"]) / 2
        + m["webshop_success"]
    ) / 5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True, help="served model ID")
    parser.add_argument("--tokenizer", required=True, help="local Qwen checkpoint")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", choices=COUNTS, nargs="+", default=list(COUNTS))
    parser.add_argument("--limit", type=int, help="smoke only, per domain")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    files = {t: DATA / (t + ".jsonl") for t in args.tasks}
    config = dict(
        model=args.model,
        tokenizer=str(Path(args.tokenizer).resolve()),
        limit=args.limit,
        inputs={
            t: hashlib.sha256(p.read_bytes()).hexdigest() for t, p in files.items()
        },
    )
    run = args.out / "config.json"
    if run.exists() and json.loads(run.read_text()) != config:
        raise ValueError("Use a fresh output directory for changed configurations")
    run.write_text(json.dumps(config, indent=2))
    summary = {}
    for task, path in files.items():
        data = [json.loads(line) for line in path.read_text().splitlines()]
        if len(data) != COUNTS[task] or len({r["id"] for r in data}) != len(data):
            raise ValueError("Incomplete split: " + task)
        data = data[: args.limit]
        dest = args.out / task
        dest.mkdir(exist_ok=True)
        results = []
        for i, r in enumerate(data):
            p = dest / f"{i:04}.json"
            if not p.exists():
                out = evaluate(args, task, r)
                tmp = p.with_suffix(".tmp")
                tmp.write_text(json.dumps(out, ensure_ascii=False))
                tmp.replace(p)
            result = json.loads(p.read_text())
            if result["id"] != r["id"]:
                raise ValueError(p)
            results.append(result)
            if (i + 1) % 10 == 0:
                print(task, i + 1, len(data), flush=True)
        scores = metrics(task, results)
        print(task, scores, flush=True)
        summary.update(scores)
    if not args.limit and set(files) == set(COUNTS):
        summary["avg"] = average(summary)
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
