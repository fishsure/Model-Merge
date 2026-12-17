import hashlib
import json
import struct


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def catalog(root):
    files = sorted(root.glob("*.safetensors"))
    assert files, root
    entries = {}
    for path in files:
        with path.open("rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            assert 0 < size < 100 * 1024**2
            header = json.loads(stream.read(size))
        for name, value in header.items():
            if name == "__metadata__":
                continue
            assert name not in entries, name
            entries[name] = {
                "file": path.name,
                "shape": value["shape"],
                "dtype": value["dtype"],
            }
    return entries


def kth_rank(n, density):
    assert n > 0 and 0 < density <= 1
    # Match the reference kthvalue convention, including its boundary tie.
    return 1 if density == 1 else max(1, n - int(n * density))


def magnitude_bits(values):
    import torch

    assert values.dtype == torch.float32
    return values.abs().contiguous().view(torch.int32).to(torch.int64)


def select_bin(hist, rank):
    import torch

    assert hist.dtype == torch.int64 and 1 <= rank <= int(hist.sum())
    index = int(
        torch.searchsorted(hist.cumsum(0), torch.tensor(rank, dtype=torch.int64))
    )
    return index, rank - int(hist[:index].sum())


def threshold_from_bins(high, low):
    return struct.unpack("<f", struct.pack("<I", (high << 16) | low))[0]


def trimmed(values, threshold):
    import torch

    return torch.where(values.abs() >= threshold, values, torch.zeros_like(values))


def mask(key, expert, start, count, density, seed):
    """A tensor-local PCG64 stream, independently addressable by flat offset."""
    import numpy as np

    if density == 1:
        return np.ones(count, dtype=bool)
    material = f"{seed}:{expert}:{key}".encode()
    sub_seed = int.from_bytes(
        hashlib.blake2b(material, digest_size=16).digest(), "little"
    )
    stream = np.random.PCG64(sub_seed)
    stream.advance(start)
    return stream.random_raw(count) < np.uint64(int(density * (1 << 64)))


def check_tokenizers(roots):
    """The Hub base and exported experts use different JSON serialization."""
    if len({sha256(p / "chat_template.jinja") for p in roots}) != 1:
        raise ValueError("Chat templates differ")
    if len({sha256(p / "tokenizer.json") for p in roots[1:]}) != 1:
        raise ValueError("Expert tokenizers differ")
    if sha256(roots[0] / "tokenizer.json") != sha256(roots[1] / "tokenizer.json"):
        # The original Qwen export stores seven special tokens in the sidecar.
        from transformers import AutoTokenizer

        def vocab(p):
            return AutoTokenizer.from_pretrained(p, local_files_only=True).get_vocab()

        if vocab(roots[0]) != vocab(roots[1]):
            raise ValueError("Base and expert token IDs differ")
