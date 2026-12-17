"""CPU implementations adapted for the five Qwen experts."""

import json
import math
import shutil
from contextlib import ExitStack

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from merge_five_experts import (
    BASE,
    CHUNK,
    EXPERTS,
    SEED,
    SHARD_BYTES,
    catalog,
    disjoint_mean,
    mask,
)
from registry import METADATA, MODEL_DIR

METHODS = {
    "resmerge": {
        "rank": 1,
        "beta_min": 0.7,
        "beta_max": 1.0,
        "head_budget": 0.20,
        "svd": "exact CPU SVD",
        "fallback": "expert mean for nonmatrix/embedding/norm",
    },
    "cusd_ta": {
        "pi": 0.001,
        "beta": 0.3,
        "scale": 0.4,
        "classify": "rel_std",
        "breakpoint": "kde",
        "embedding": "base (upstream LLM skip)",
    },
    "dare_ties_svc": {
        "alpha": 0.2,
        "density": 0.2,
        "seed": SEED,
        "scale": 1.0,
        "svd": "all singular values, left projection",
        "embedding": "unchanged DARE-TIES",
    },
    "scf_rkl": {
        "alpha": 1.5,
        "epsilon": 1e-8,
        "quantiles": [0.25, 0.5, 0.75],
        "order": list(EXPERTS),
        "initial": "first expert; iterative pairwise",
        "zero_threshold": "literal >= from paper",
    },
}
DARE_ROOT = MODEL_DIR / "dare_ties"


def cos(a, b, eps=1e-8):
    return float(
        (torch.dot(a.reshape(-1), b.reshape(-1)) / (a.norm() * b.norm() + eps)).item()
    )


def resmerge(key, ds, p):
    heads = []
    tails = []
    for d in ds:
        if not torch.count_nonzero(d):
            h = torch.zeros_like(d)
        else:
            u, s, vh = torch.linalg.svd(d, full_matrices=False)
            h = s[0] * torch.outer(u[:, 0], vh[0])
            del u, s, vh
        heads.append(h)
        tails.append(d - h)
    norms = [float(t.norm()) for t in tails]
    if max(norms) <= 1e-8:
        return torch.zeros_like(ds[0])
    q = [t / (r + 1e-8) for t, r in zip(tails, norms)]
    qsum = sum(q)
    n = len(q)
    if float(qsum.norm()) <= 1e-8:
        r = sum(tails) / n
    else:
        direction = qsum / (qsum.norm() + 1e-8)
        coherence = max(0.0, min(1.0, sum(cos(v, direction) for v in q) / n))
        pair = sum(cos(q[i], q[j]) for i in range(n) for j in range(i + 1, n)) / (
            n * (n - 1) / 2
        )
        family = any(
            v in key for v in (".self_attn.", ".linear_attn.", ".mlp.", ".attn.")
        )
        score = (
            max(0.0, min(1.0, 0.5 * ((pair + 1.0) * 0.5 + (coherence + 1.0) * 0.5)))
            if family
            else 0.0
        )
        beta = p["beta_max"] - (p["beta_max"] - p["beta_min"]) * score
        r = (
            sum(tails) / n
            if coherence <= 1 / math.sqrt(n)
            else direction * (coherence**beta * sum(norms) / n)
        )
    hn = [h for h in heads if float(h.norm()) > 1e-8]
    if len(hn) >= 2:
        agree = sum(
            max(0.0, cos(hn[i], hn[j]))
            for i in range(len(hn))
            for j in range(i + 1, len(hn))
        ) / (len(hn) * (len(hn) - 1) / 2)
    elif len(hn) == 1:
        agree = 1.0
    else:
        agree = 0.0
    hm = sum(heads) / n
    if agree > 0 and float(r.norm()) > 1e-8 and float(hm.norm()) > 1e-8:
        r = r + hm / hm.norm() * (p["head_budget"] * agree * r.norm())
    return r


def kde_partition(sigmas):
    import numpy as np
    from scipy.signal import argrelmin
    from scipy.stats import gaussian_kde

    s = torch.stack(sigmas).double().numpy()
    dispersion = (s / np.maximum(s.mean(0), 1e-12)[None, :]).std(0)
    valid = dispersion[dispersion > 1e-8]
    if len(valid) < 10 or np.ptp(valid) == 0:
        return torch.zeros(len(dispersion), dtype=torch.bool)
    try:
        kde = gaussian_kde(valid, bw_method="scott")
        grid = np.linspace(valid.min(), valid.max(), 1000)
        mins = argrelmin(kde(grid), order=20)[0]
        if len(mins):
            th = grid[
                mins[np.argmin(abs(grid[mins] - (valid.min() + valid.max()) / 2))]
            ]
            return torch.from_numpy(dispersion >= th)
    except (ValueError, np.linalg.LinAlgError):
        pass
    return torch.zeros(len(dispersion), dtype=torch.bool)


def cusd(ds, p):
    # Exact algebraic equivalent of the upstream all-pairs HOGSVD quotient:
    # sum_(i != j) G_i^-1 G_j = (sum_i G_i^-1)(sum_j G_j) - K I.
    # FP64 Gram, Cholesky inverse and symmetric eigensolver.
    k = len(ds)
    n = ds[0].shape[1]
    eye = torch.eye(n, dtype=torch.float64)
    gram_sum = torch.zeros_like(eye)
    inv_sum = torch.zeros_like(eye)
    for d in ds:
        a = d.double()
        g = a.T @ a
        g.diagonal().add_(p["pi"])
        del a
        gram_sum.add_(g)
        inv_sum.add_(torch.cholesky_inverse(torch.linalg.cholesky(g)))
        del g
    q = (inv_sum @ gram_sum - k * eye) / (k * (k - 1))
    q = (q + q.T) * 0.5
    del eye, gram_sum, inv_sum
    _, v = torch.linalg.eigh(q)
    del q
    v = v.float()
    sig = [torch.linalg.vector_norm(d @ v, dim=0) for d in ds]
    unique = kde_partition(sig)
    total = sum(ds)
    # TA is linear; project the sum once rather than each matrix separately.
    if not bool(unique.any()):
        return p["scale"] * total, 0, n
    if bool(unique.all()):
        return p["beta"] * total, n, n
    if int(unique.sum()) <= n // 2:
        vu = v[:, unique]
        part = (total @ vu) @ vu.T
        result = p["scale"] * total + (p["beta"] - p["scale"]) * part
    else:
        vc = v[:, ~unique]
        part = (total @ vc) @ vc.T
        result = p["beta"] * total + (p["scale"] - p["beta"]) * part
    return result, int(unique.sum()), n


def svc(ds, merged, p):
    if not bool(torch.count_nonzero(merged)):
        return merged
    u, s, vh = torch.linalg.svd(merged, full_matrices=False)
    am = s[:, None] * vh
    eta = torch.zeros_like(s)
    for d in ds:
        ai = u.T @ d
        ratio = (am * ai).sum(1) / ai.square().sum(1).clamp_min(1e-12)
        eta.add_(ratio.clamp_min(p["alpha"]))
    eta /= len(ds)
    return (u * (s / eta)[None, :]) @ vh


def quantiles(x):
    # torch.quantile fails for >16M coordinates; use exact order statistics
    # and linear interpolation with the same quantile definition.
    flat = x.reshape(-1)
    N = flat.numel()
    if N <= 2**24:
        return torch.quantile(flat, torch.tensor([0.25, 0.5, 0.75], dtype=flat.dtype))
    vals = []
    for q in (0.25, 0.5, 0.75):
        pos = q * (N - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        x0 = flat.kthvalue(lo + 1).values
        x1 = x0 if hi == lo else flat.kthvalue(hi + 1).values
        vals.append(x0 + (x1 - x0) * (pos - lo))
    return torch.stack(vals)


def scf_pair(b, s, p):
    # Per-output-channel softmax; FP64 per row to avoid cancellation at RL update scale.
    # For non-matrix parameters, use their last dimension as the distribution.
    if torch.equal(b, s):
        return b, 0, 0.0
    bs = b.reshape(-1, b.shape[-1]) if b.ndim else b.reshape(1, 1)
    ss = s.reshape(bs.shape)
    vals = torch.empty(bs.shape, dtype=torch.float32)
    stride = max(1, CHUNK // bs.shape[1])
    for i in range(0, bs.shape[0], stride):
        bb = bs[i : i + stride].double()
        yy = ss[i : i + stride].double()
        q = bb.softmax(-1) + p["epsilon"]
        r = yy.softmax(-1) + p["epsilon"]
        # log(q/r) via log1p improves precision for almost identical values.
        kl = (q * torch.log1p((q - r) / r)).sum(-1).clamp_min(0)
        vals[i : i + stride] = ((yy - bb).abs() * kl[:, None]).float()
    q1, med, q3 = quantiles(vals)
    threshold = med + p["alpha"] * (q3 - q1)
    selected = vals >= threshold
    out = torch.where(selected, ss, bs).reshape(b.shape)
    return out, int(((ss != bs) & selected).sum()), float(threshold)


def spectral_matrix(key, shape):
    return len(shape) == 2 and not any(
        x in key
        for x in (
            "embed_tokens",
            "lm_head",
            "norm",
            "pos_embed",
            "embedding",
            "text_projection",
        )
    )


@torch.inference_mode()
def merge(method, output, threads):
    torch.set_num_threads(threads)
    p = METHODS[method]
    roots = [BASE, *EXPERTS.values()]
    if method == "dare_ties_svc":
        roots.append(DARE_ROOT)
    cats = [catalog(x) for x in roots]
    keys = sorted(cats[1])
    assert set(keys) <= set(cats[0])
    for c in cats[1:]:
        assert set(c) == set(keys)
        assert all(
            c[k]["shape"] == cats[0][k]["shape"] and c[k]["dtype"] == "BF16"
            for k in keys
        )
    from merge_utils import check_tokenizers

    check_tokenizers(roots)
    output = output.resolve()
    work = output.with_name(output.name + ".building")
    assert not output.exists() and not work.exists()
    work.mkdir(parents=True)
    for f in roots[1].iterdir():
        if f.is_file() and f.name in METADATA:
            shutil.copy2(f, work / f.name)
    if method == "dare_ties_svc":
        prior = json.loads((DARE_ROOT / "merge_manifest.json").read_text())
        assert (
            prior["method"] == "dare_ties"
            and prior["density"] == p["density"]
            and prior["seed"] == p["seed"]
        )
        sign = prior["global_sign"]
    shard = 0
    nbytes = 0
    total_bytes = 0
    pending = {}
    index = {}
    details = {}

    def flush():
        nonlocal shard, nbytes, pending
        if not pending:
            return
        shard += 1
        f = f"model-merged-{shard:05d}.safetensors"
        save_file(pending, str(work / f), metadata={"format": "pt"})
        index.update(dict.fromkeys(pending, f))
        pending = {}
        nbytes = 0

    with ExitStack() as st:
        readers = [
            {
                f: st.enter_context(
                    safe_open(str(root / f), framework="pt", device="cpu")
                )
                for f in {cat[k]["file"] for k in keys}
            }
            for root, cat in zip(roots, cats)
        ]
        for idx, k in enumerate(keys, 1):
            ts = [rd[cat[k]["file"]].get_tensor(k) for rd, cat in zip(readers, cats)]
            base = ts[0].bfloat16()
            experts = ts[1 : 1 + len(EXPERTS)]
            shape = base.shape
            # No changes: exact skip, including frozen visual tensors.
            if all(torch.equal(base, x) for x in experts):
                out = base.clone()
                mode = "unchanged"
            elif method == "scf_rkl":
                current = experts[0].float()
                stats = []
                for ex in experts[1:]:
                    current, c, t = scf_pair(current, ex.float(), p)
                    stats.append({"changed": c, "threshold": t})
                out = current.bfloat16()
                mode = "pairwise"
                details[k] = stats
            elif method == "cusd_ta" and any(
                x in k for x in ("embed_tokens", "lm_head")
            ):
                out = base.clone()
                mode = "embedding_base"
            elif not spectral_matrix(k, shape):
                if method == "dare_ties_svc":
                    out = ts[-1].clone()
                    mode = "dare_ties_fallback"
                else:
                    out = torch.empty_like(base)
                    for start in range(0, base.numel(), CHUNK):
                        end = min(start + CHUNK, base.numel())
                        a = base.reshape(-1)[start:end].float()
                        z = torch.stack(
                            [x.reshape(-1)[start:end].float() for x in experts]
                        )
                        val = (
                            z.mean(0)
                            if method == "resmerge"
                            else a + p["scale"] * (z - a).sum(0)
                        )
                        out.reshape(-1)[start:end] = val.bfloat16()
                    mode = "direct"
            else:
                a = base.float()
                ds = [x.float() - a for x in experts]
                if method == "resmerge":
                    delta = resmerge(k, ds, p)
                    mode = "resmerge"
                elif method == "cusd_ta":
                    delta, unique, n = cusd(ds, p)
                    mode = "cusd"
                    details[k] = {"unique": unique, "directions": n}
                else:
                    raw = torch.stack(ds).reshape(len(ds), -1)
                    merged = torch.empty_like(a).reshape(-1)
                    for start in range(0, a.numel(), CHUNK):
                        end = min(start + CHUNK, a.numel())
                        vals = torch.stack(
                            [
                                torch.where(
                                    torch.from_numpy(
                                        mask(
                                            k,
                                            j,
                                            start,
                                            end - start,
                                            p["density"],
                                            p["seed"],
                                        )
                                    ),
                                    raw[j, start:end] / p["density"],
                                    0.0,
                                )
                                for j in range(len(ds))
                            ]
                        )
                        merged[start:end] = disjoint_mean(vals, sign)
                    merged = merged.reshape_as(a)
                    assert torch.equal((a + merged).bfloat16(), ts[-1]), (
                        f"DARE-TIES reconstruction differs: {k}"
                    )
                    delta = svc(ds, merged, p)
                    mode = "svc"
                out = (a + delta).bfloat16()
                del a, ds, delta
                if method == "dare_ties_svc":
                    del raw, merged
            assert out.shape == shape and torch.isfinite(out).all(), k
            size = out.numel() * out.element_size()
            if nbytes + size > SHARD_BYTES:
                flush()
            pending[k] = out.contiguous()
            nbytes += size
            total_bytes += size
            if idx % 10 == 0 or idx == len(keys):
                print(f"{method} {idx}/{len(keys)} {mode} {k}", flush=True)
        flush()
    result = catalog(work)
    assert set(result) == set(keys)
    assert all(
        result[k]["shape"] == cats[1][k]["shape"] and result[k]["dtype"] == "BF16"
        for k in keys
    )
    (work / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {"total_size": total_bytes}, "weight_map": index}, indent=2
        )
        + "\n"
    )
    (work / "merge_manifest.json").write_text(
        json.dumps(
            {
                "method": method,
                **p,
                "base": str(BASE),
                "experts": {k: str(v) for k, v in EXPERTS.items()},
                "tensor_count": len(keys),
                "output_weight_bytes": total_bytes,
                "base_precision": "BF16 aligned, FP32 arithmetic (FP64 Gram/KL)",
                "details": details,
                "complete": True,
            },
            indent=2,
        )
        + "\n"
    )
    work.rename(output)
    print("completed", method, output, flush=True)
