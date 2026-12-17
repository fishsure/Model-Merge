"""Tiny BF16 CPU integration tests; no downloads."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

import merge_five_experts as core
import merge_spectral_experts as spectral
from merge_utils import mask


class Tests(unittest.TestCase):
    def test_masks(self):
        a = mask("w", 2, 0, 37, 0.2, 42)
        self.assertTrue((a[7:] == mask("w", 2, 7, 30, 0.2, 42)).all())

    def test_merges(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            experts = {k: root / k for k in core.EXPERTS}
            base = root / "base"
            g = torch.Generator().manual_seed(17)
            w = "model.layers.0.mlp.down_proj.weight"
            inputs = []
            for p in [base, *experts.values()]:
                p.mkdir()
                for name in ["chat_template.jinja", "tokenizer.json"]:
                    (p / name).write_text("test")
                x = torch.randn(16, 16, generator=g).bfloat16()
                inputs.append(x.float())
                save_file(
                    {w: x, "norm.weight": torch.ones(16, dtype=torch.bfloat16)},
                    str(p / "model.safetensors"),
                )
            with (
                patch.multiple(core, BASE=base, EXPERTS=experts),
                patch.multiple(
                    spectral, BASE=base, EXPERTS=experts, DARE_ROOT=root / "dare_ties"
                ),
            ):
                for method in [*core.METHODS, *spectral.METHODS, "ta_sum", "ta_search"]:
                    out = root / method
                    if method in spectral.METHODS:
                        spectral.merge(method, out, 1)
                    elif method.startswith("ta_"):
                        coefs = (
                            [1.0] * 5
                            if method == "ta_sum"
                            else [1.0, 0.8, 1.2, 1.4, 1.2]
                        )
                        core.merge(
                            "task_arithmetic",
                            out,
                            coefficients=dict(zip(experts, coefs)),
                        )
                    else:
                        core.merge(method, out)
                    self.assertTrue(
                        json.loads((out / "merge_manifest.json").read_text())[
                            "complete"
                        ]
                    )
                    result = load_file(str(next(out.glob("*.safetensors"))))
                    self.assertTrue(torch.isfinite(result[w]).all())
                    self.assertTrue(torch.all(result["norm.weight"] == 1))
                    if method == "average":
                        self.assertTrue(
                            torch.equal(
                                result[w], torch.stack(inputs[1:]).mean(0).bfloat16()
                            )
                        )
                    if method.startswith("ta_"):
                        expected = inputs[0] + (
                            (torch.stack(inputs[1:]) - inputs[0])
                            * torch.tensor(coefs)[:, None, None]
                        ).sum(0)
                        self.assertTrue(torch.equal(result[w], expected.bfloat16()))
