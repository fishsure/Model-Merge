"""Merge locally cached models. All arithmetic runs on CPU."""

import argparse
from pathlib import Path

import torch

import merge_five_experts as core
import merge_spectral_experts as spectral
from registry import EXPERTS, MODEL_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "method", choices=[*core.METHODS, *spectral.METHODS, "ta_sum", "ta_search"]
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--weights", type=float, nargs=5, help="TA only, order: " + " ".join(EXPERTS)
    )
    parser.add_argument("--dare-input", type=Path, default=MODEL_DIR / "dare_ties")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to keep tensor checks enabled")
    if args.weights and args.method != "task_arithmetic":
        parser.error("--weights requires task_arithmetic")
    out = args.output or MODEL_DIR / args.method
    torch.set_num_threads(args.threads)
    if args.method in spectral.METHODS:
        spectral.DARE_ROOT = args.dare_input
        spectral.merge(args.method, out, args.threads)
    else:
        weights = {"ta_sum": [1] * 5, "ta_search": [1, 0.8, 1.2, 1.4, 1.2]}.get(
            args.method, args.weights
        )
        core.merge(
            "task_arithmetic" if weights else args.method,
            out,
            coefficients=dict(zip(EXPERTS, weights)) if weights else None,
        )


if __name__ == "__main__":
    main()
