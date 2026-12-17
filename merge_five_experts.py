"""CPU-only five-expert merges using the fixed Qwen3.5-4B expert checkpoints."""

import json
import shutil
from contextlib import ExitStack

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from merge_utils import (
    catalog,
    kth_rank,
    magnitude_bits,
    mask,
    select_bin,
    threshold_from_bins,
    trimmed,
)
from registry import BASE, EXPERTS, METADATA

METHODS = {
    "average": {"scale": 0.2, "density": 1.0},
    "task_arithmetic": {"scale": 0.4, "density": 1.0},
    "ties": {"scale": 1.0, "density": 0.2},
    "dare_linear": {"scale": 0.4, "density": 0.2},
    "dare_ties": {"scale": 1.0, "density": 0.2},
}
RECENT_METHODS = {
    "ram": {"scale": 1.0, "density": 1.0, "epsilon": 1e-5, "r": 0.0, "alpha": 2.0},
    "ram_plus": {"scale": 1.0, "density": 1.0, "epsilon": 1e-5, "r": 0.1, "alpha": 2.0},
    "sce": {
        "scale": 1.0,
        "density": 0.1,
        "selection": "top 10% nonzero variance per tensor",
    },
}
METHODS.update(RECENT_METHODS)
SEED = 20261210
CHUNK = 2**20
SHARD_BYTES = 2 * 1024**3


def disjoint_mean(values, global_sign):
    elected = values.sum(dim=0).sign()
    elected = torch.where(elected == 0, global_sign, elected)
    keep = torch.where(elected > 0, values > 0, values < 0)
    return (values * keep).sum(dim=0) / keep.sum(dim=0).clamp(min=1)


def merge(method, output, *, coefficients=None):
    params = dict(METHODS[method])
    weights_ta = None
    if coefficients is not None:
        if method != "task_arithmetic" or set(coefficients) != set(EXPERTS):
            raise ValueError(
                "Expected one Task Arithmetic coefficient for each of the five experts"
            )
        values = [float(coefficients[name]) for name in EXPERTS]
        weights_ta = torch.tensor(values, dtype=torch.float32)[:, None]
        if not torch.isfinite(weights_ta).all():
            raise ValueError("Nonfinite Task Arithmetic coefficient")
        params["coefficients"] = dict(zip(EXPERTS, values))
        if len(set(values)) == 1:
            params["scale"] = values[0]
            weights_ta = None
        else:
            params["scale"] = 1.0
    density, scale = params["density"], params["scale"]
    roots = [BASE, *EXPERTS.values()]
    catalogs = [catalog(p) for p in roots]
    keys = sorted(catalogs[1])
    assert set(keys) <= set(catalogs[0])
    for cat in catalogs[1:]:
        assert set(cat) == set(keys)
        assert all(
            cat[k]["shape"] == catalogs[0][k]["shape"] and cat[k]["dtype"] == "BF16"
            for k in keys
        )
    from merge_utils import check_tokenizers

    check_tokenizers(roots)
    output = output.resolve()
    work = output.with_name(output.name + ".building")
    assert not output.exists() and not work.exists()
    work.mkdir(parents=True)
    for p in roots[1].iterdir():
        if p.is_file() and p.name in METADATA:
            shutil.copy2(p, work / p.name)
    n_experts = len(EXPERTS)
    thresholds = None
    global_sign = None
    total_coords = 0
    with ExitStack() as stack:
        readers = [
            {
                f: stack.enter_context(
                    safe_open(str(root / f), framework="pt", device="cpu")
                )
                for f in {cat[k]["file"] for k in keys}
            }
            for root, cat in zip(roots, catalogs)
        ]

        def chunks(key):
            tensors = [
                reader[cat[key]["file"]].get_tensor(key).reshape(-1)
                for reader, cat in zip(readers, catalogs)
            ]
            block = CHUNK
            for start in range(0, tensors[0].numel(), block):
                end = min(start + block, tensors[0].numel())
                anchor = tensors[0][start:end].to(torch.bfloat16).float()
                expert = torch.stack([v[start:end].float() for v in tensors[1:]])
                yield start, end, anchor, expert

        def sparse(key, start, raw):
            if method == "ties":
                return torch.stack(
                    [trimmed(v, thresholds[i]) for i, v in enumerate(raw)]
                )
            if method.startswith("dare"):
                return torch.stack(
                    [
                        torch.where(
                            torch.from_numpy(
                                mask(key, i, start, v.numel(), density, SEED)
                            ),
                            v / density,
                            0.0,
                        )
                        for i, v in enumerate(raw)
                    ]
                )
            return raw

        if method == "ties":
            high = [torch.zeros(65536, dtype=torch.int64) for _ in EXPERTS]
            for idx, key in enumerate(keys, 1):
                for start, end, base, expert in chunks(key):
                    total_coords += end - start
                    for i, d in enumerate(expert - base):
                        high[i] += torch.bincount(
                            magnitude_bits(d) >> 16, minlength=65536
                        )
                if idx % 100 == 0:
                    print("TIES high histogram", idx, len(keys), flush=True)
            rank = kth_rank(total_coords, density)
            bins = [select_bin(h, rank) for h in high]
            low = [torch.zeros(65536, dtype=torch.int64) for _ in EXPERTS]
            for idx, key in enumerate(keys, 1):
                for _, _, base, expert in chunks(key):
                    for i, d in enumerate(expert - base):
                        bits = magnitude_bits(d)
                        low[i] += torch.bincount(
                            bits[(bits >> 16) == bins[i][0]] & 65535, minlength=65536
                        )
                if idx % 100 == 0:
                    print("TIES low histogram", idx, len(keys), flush=True)
            thresholds = [
                threshold_from_bins(bins[i][0], select_bin(low[i], bins[i][1])[0])
                for i in range(n_experts)
            ]
            print("TIES thresholds", thresholds, flush=True)
        if method in ("ties", "dare_ties"):
            sign_sum = 0
            for idx, key in enumerate(keys, 1):
                for start, _, base, expert in chunks(key):
                    elected = sparse(key, start, expert - base).sum(dim=0).sign()
                    sign_sum += int(torch.count_nonzero(elected > 0)) - int(
                        torch.count_nonzero(elected < 0)
                    )
                if idx % 100 == 0:
                    print("sign election", idx, len(keys), flush=True)
            global_sign = 1 if sign_sum > 0 else -1

        ram_stats = None
        ram_scale = None
        if method in ("ram", "ram_plus"):
            shared = torch.zeros(n_experts, dtype=torch.int64)
            unique = torch.zeros_like(shared)
            histogram = torch.zeros(n_experts + 1, dtype=torch.int64)
            for idx, key in enumerate(keys, 1):
                for _, _, base, expert in chunks(key):
                    active = (expert - base).abs() > params["epsilon"]
                    count = active.sum(dim=0)
                    shared += (active & (count > 1)).sum(dim=1)
                    unique += (active & (count == 1)).sum(dim=1)
                    histogram += torch.bincount(count, minlength=n_experts + 1)
                if idx % 100 == 0:
                    print("RAM global overlap", idx, len(keys), flush=True)
            rho = shared.double() / unique.clamp(min=1).double()
            ram_scale = (1 + params["r"] * rho.clamp(max=params["alpha"])).float()
            ram_stats = {
                "shared": shared.tolist(),
                "unique": unique.tolist(),
                "overlap_histogram": histogram.tolist(),
                "lambda": ram_scale.tolist(),
            }
            print("RAM global statistics", ram_stats, flush=True)

        def sce_prepare(key, numel):
            # SCE selection and energy weights are computed over each entire tensor.
            var = torch.empty(numel, dtype=torch.float32)
            for start, end, base, expert in chunks(key):
                var[start:end] = (expert - base).var(dim=0, unbiased=False)
            k = int(torch.count_nonzero(var).item() * density)
            select = torch.zeros(numel, dtype=torch.bool)
            if k:
                _, indices = torch.topk(var, k, sorted=False)
                select[indices] = True
                del indices
            del var
            energy = torch.zeros(n_experts, dtype=torch.float64)
            for start, end, base, expert in chunks(key):
                raw = (expert - base) * select[start:end]
                energy += raw.square().sum(dim=1, dtype=torch.float64)
            if energy.sum().item() == 0:
                weights = torch.full((n_experts,), 1 / n_experts)
            else:
                weights = (energy / energy.sum()).float()
            return select, weights[:, None]

        shard, shard_bytes, size, index, pending = 0, 0, 0, {}, {}

        def flush():
            nonlocal shard, shard_bytes, pending
            if not pending:
                return
            shard += 1
            filename = f"model-merged-{shard:05d}.safetensors"
            save_file(pending, str(work / filename), metadata={"format": "pt"})
            index.update(dict.fromkeys(pending, filename))
            pending, shard_bytes = {}, 0

        for idx, key in enumerate(keys, 1):
            out = torch.empty(catalogs[1][key]["shape"], dtype=torch.bfloat16)
            flat = out.reshape(-1)
            if method == "sce":
                selected, weights = sce_prepare(key, flat.numel())
            for start, end, base, expert in chunks(key):
                if method in ("ram", "ram_plus"):
                    raw = expert - base
                    active = raw.abs() > params["epsilon"]
                    count = active.sum(dim=0)
                    filtered = raw * active
                    delta = torch.where(
                        count == 1,
                        (filtered * ram_scale[:, None]).sum(dim=0),
                        filtered.sum(dim=0) / count.clamp(min=1),
                    )
                    value = base + delta
                elif method == "sce":
                    raw = (expert - base) * selected[start:end]
                    elected = raw.sum(dim=0) >= 0
                    keep = raw.sign() == (2 * elected.to(raw.dtype) - 1)
                    masked = weights * keep
                    value = base + (raw * masked).sum(dim=0) / masked.sum(dim=0).clamp(
                        min=1e-6
                    )
                elif weights_ta is not None:
                    value = base + ((expert - base) * weights_ta).sum(dim=0)
                elif method == "average":
                    value = expert.mean(dim=0)
                else:
                    raw = expert - base
                    values = sparse(key, start, raw)
                    delta = (
                        disjoint_mean(values, global_sign)
                        if global_sign is not None
                        else values.sum(dim=0)
                    )
                    value = base + scale * delta
                assert torch.isfinite(value).all()
                flat[start:end].copy_(value.to(out.dtype))
            nbytes = out.numel() * out.element_size()
            if shard_bytes + nbytes > SHARD_BYTES:
                flush()
            pending[key] = out
            shard_bytes += nbytes
            size += nbytes
            if idx % 100 == 0:
                print("merge", method, idx, len(keys), flush=True)
        flush()
    result = catalog(work)
    assert set(result) == set(keys)
    assert all(
        result[k]["shape"] == catalogs[1][k]["shape"] and result[k]["dtype"] == "BF16"
        for k in keys
    )
    (work / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": size}, "weight_map": index}, indent=2)
        + "\n"
    )
    manifest = {
        "method": method,
        **params,
        "seed": SEED if method.startswith("dare") else None,
        "base": str(BASE),
        "experts": {k: str(v) for k, v in EXPERTS.items()},
        "tensor_count": len(keys),
        "base_precision": "BF16 aligned, FP32 arithmetic",
        "thresholds": thresholds,
        "global_sign": global_sign,
        "ram_stats": ram_stats,
        "output_weight_bytes": size,
        "excluded_base_only_tensors": sorted(set(catalogs[0]) - set(keys)),
        "complete": True,
    }
    (work / "merge_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    work.rename(output)
    print("complete", method, output, flush=True)
