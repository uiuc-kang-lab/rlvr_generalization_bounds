"""Compute the prefix-free compression size of a LoRA adapter at a given
quantization level, using the primitives from sublora-bounds-for-llms.

All trainable tensors are concatenated into a single flat float32 vector and
quantized jointly with a shared codebook (matching the pure-LoRA branch of
`sublora/bounds/bound_utils.py::quantize_model`).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import OrderedDict

import numpy as np
import scipy.stats
import torch
from safetensors.torch import load_file as safetensors_load

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from utils import (  # noqa: E402
    do_arithmetic_encoding,
    get_kmeans_symbols_and_codebook,
    get_message_len,
    get_random_symbols_and_codebook,
)


def load_adapter(path: pathlib.Path) -> "OrderedDict[str, torch.Tensor]":
    path = pathlib.Path(path)
    if path.suffix == ".safetensors":
        raw = safetensors_load(str(path))
    else:
        raw = torch.load(str(path), map_location="cpu")
        if not isinstance(raw, dict):
            raise ValueError(f"Unsupported checkpoint object in {path}: {type(raw)}")
    # Preserve insertion order so flatten/unflatten round-trip is deterministic.
    return OrderedDict((k, raw[k]) for k in raw)


def flatten_adapter(state):
    shapes, dtypes, keys, chunks = [], [], [], []
    for k, t in state.items():
        if not torch.is_tensor(t):
            raise TypeError(f"Value for {k!r} is not a tensor ({type(t)})")
        shapes.append(tuple(t.shape))
        dtypes.append(t.dtype)
        keys.append(k)
        chunks.append(t.detach().to(torch.float32).cpu().numpy().reshape(-1))
    flat = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    return flat, shapes, dtypes, keys


def compute_stats(vec: np.ndarray, levels: int, use_kmeans: bool):
    if use_kmeans:
        symbols, codebook = get_kmeans_symbols_and_codebook(vec, levels, np.float16)
    else:
        symbols, codebook = get_random_symbols_and_codebook(vec, levels, np.float16)

    probs = np.array([float(np.mean(symbols == i)) for i in range(levels)])
    _, coded_symbols_size = do_arithmetic_encoding(symbols, probs, levels)
    coded_symbols_size = float(coded_symbols_size)

    message_len = get_message_len(
        coded_symbols_size=coded_symbols_size,
        codebook=codebook,
        max_count=len(symbols),
    )
    message_len = float(message_len)
    prefix_message_len = (
        message_len + 2.0 * float(np.log2(message_len)) if message_len > 0 else 0.0
    )

    codebook_bits_size = 16 if codebook.dtype == np.float16 else 32
    codebook_bits = int(len(codebook) * codebook_bits_size)
    probability_bits = int(np.ceil(np.log2(len(symbols))) * len(codebook))

    entropy_bits = float(scipy.stats.entropy(probs, base=2))
    naive_bits = float(len(symbols) * np.log2(levels))

    return {
        "num_params": int(len(vec)),
        "levels": int(levels),
        "quantizer": "kmeans" if use_kmeans else "uniform",
        "codebook_dtype": str(codebook.dtype),
        "coded_symbols_size": coded_symbols_size,
        "codebook_bits": codebook_bits,
        "probability_bits": probability_bits,
        "message_len": message_len,
        "prefix_message_len": prefix_message_len,
        "entropy_bits_per_symbol": entropy_bits,
        "naive_bits": naive_bits,
        "probs": probs.tolist(),
    }


def format_report(path, num_tensors, stats):
    lines = [
        f"adapter            : {path}",
        f"tensors            : {num_tensors}",
        f"params             : {stats['num_params']}",
        f"levels             : {stats['levels']}",
        f"quantizer          : {stats['quantizer']}",
        f"codebook dtype     : {stats['codebook_dtype']}",
        "--- breakdown (bits) ---",
        f"coded_symbols_size : {stats['coded_symbols_size']:.2f}",
        f"codebook_bits      : {stats['codebook_bits']}",
        f"probability_bits   : {stats['probability_bits']}",
        f"message_len        : {stats['message_len']:.2f}",
        f"prefix_message_len : {stats['prefix_message_len']:.2f}",
        "--- baselines ---",
        f"entropy (bits/sym) : {stats['entropy_bits_per_symbol']:.4f}",
        f"naive (N*log2 L)   : {stats['naive_bits']:.2f}",
    ]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("adapter", type=pathlib.Path, help="Path to .safetensors / .bin / .pt adapter")
    p.add_argument("--levels", type=int, required=True, help="Number of codebook entries")
    p.add_argument("--use-kmeans", action="store_true", help="Use KMeans clustering instead of uniform binning")
    p.add_argument("--json", action="store_true", help="Emit JSON instead of a formatted report")
    args = p.parse_args()

    if args.levels < 2:
        p.error("--levels must be >= 2")

    state = load_adapter(args.adapter)
    flat, _, _, _ = flatten_adapter(state)
    if flat.size == 0:
        p.error(f"No tensors found in {args.adapter}")

    stats = compute_stats(flat, args.levels, args.use_kmeans)
    stats["adapter"] = str(args.adapter)
    stats["num_tensors"] = len(state)

    if args.json:
        print(json.dumps(stats, indent=2))
    else:
        print(format_report(args.adapter, len(state), stats))


if __name__ == "__main__":
    main()
