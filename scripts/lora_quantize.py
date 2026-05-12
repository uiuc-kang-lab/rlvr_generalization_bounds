"""Quantize a LoRA adapter at one or more levels, using the primitives from
sublora-bounds-for-llms.

All trainable tensors are concatenated into a single flat float32 vector and
quantized jointly with a shared fp16 codebook (matching the pure-LoRA branch
of `sublora/bounds/bound_utils.py::quantize_model`). Each tensor's values are
replaced by their nearest centroid; the output is written as a safetensors
file with the same keys, shapes, and dtypes as the input.

Two input modes:
  - file  (.safetensors/.bin/.pt): writes `{stem}_q{lvl}.safetensors` per level
  - directory (containing adapter_model.safetensors): writes `{stem}_q{lvl}/`
    per level, with adapter_model.safetensors and a copy of adapter_config.json
"""
from __future__ import annotations

import argparse
import pathlib
import shutil
import sys
from collections import OrderedDict

import numpy as np
import scipy.stats
import torch
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from utils import (  # noqa: E402
    do_arithmetic_encoding,
    get_kmeans_symbols_and_codebook,
    get_message_len,
    get_random_symbols_and_codebook,
    quantize_vector,
)


def load_adapter(path: pathlib.Path) -> "OrderedDict[str, torch.Tensor]":
    path = pathlib.Path(path)
    if path.suffix == ".safetensors":
        raw = safetensors_load(str(path))
    else:
        raw = torch.load(str(path), map_location="cpu")
        if not isinstance(raw, dict):
            raise ValueError(f"Unsupported checkpoint object in {path}: {type(raw)}")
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


def unflatten_adapter(flat_vec, shapes, dtypes, keys):
    out = OrderedDict()
    offset = 0
    for key, shape, dtype in zip(keys, shapes, dtypes):
        n = int(np.prod(shape)) if len(shape) > 0 else 1
        chunk = flat_vec[offset : offset + n].reshape(shape)
        offset += n
        out[key] = torch.from_numpy(np.ascontiguousarray(chunk)).to(dtype)
    if offset != len(flat_vec):
        raise RuntimeError(f"Flat vector length {len(flat_vec)} != sum of shapes {offset}")
    return out


def compute_stats(vec: np.ndarray, levels: int, use_kmeans: bool):
    if use_kmeans:
        symbols, codebook = get_kmeans_symbols_and_codebook(vec, levels, np.float16)
    else:
        symbols, codebook = get_random_symbols_and_codebook(vec, levels, np.float16)

    probs = np.array([float(np.mean(symbols == i)) for i in range(levels)])
    _, coded_symbols_size = do_arithmetic_encoding(symbols, probs, levels)
    coded_symbols_size = float(coded_symbols_size)

    message_len = float(
        get_message_len(
            coded_symbols_size=coded_symbols_size,
            codebook=codebook,
            max_count=len(symbols),
        )
    )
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
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("adapter", type=pathlib.Path,
                   help="Adapter file (.safetensors/.bin/.pt) or directory")
    p.add_argument("--levels", type=int, nargs="+", required=True,
                   help="One or more quantization levels (e.g. --levels 2 4 8)")
    p.add_argument("--out-dir", type=pathlib.Path, required=True,
                   help="Output parent directory")
    p.add_argument("--use-kmeans", action="store_true",
                   help="Use KMeans clustering instead of uniform binning")
    args = p.parse_args()

    if any(lvl < 2 for lvl in args.levels):
        p.error("--levels must all be >= 2")

    src = args.adapter
    if src.is_dir():
        adapter_file = src / "adapter_model.safetensors"
        config_file = src / "adapter_config.json"
        if not adapter_file.exists():
            p.error(f"{adapter_file} not found")
        stem = src.name
        dir_mode = True
    else:
        adapter_file = src
        config_file = None
        stem = src.stem
        dir_mode = False

    state = load_adapter(adapter_file)
    flat, shapes, dtypes, keys = flatten_adapter(state)
    if flat.size == 0:
        p.error(f"No tensors found in {adapter_file}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    quantizer = "kmeans" if args.use_kmeans else "uniform"

    print(f"Source adapter : {adapter_file}")
    print(f"D              : {len(flat):,}")
    print(f"Quantizer      : {quantizer}")
    print(f"Output dir     : {args.out_dir}")
    print()
    print(f"{'levels':>6}  {'entropy':>8}  {'message_len':>14}  {'prefix_len':>14}  output")
    print("-" * 90)

    levels_sorted = sorted(set(args.levels))
    for lvl in levels_sorted:
        decoded, _ = quantize_vector(flat, levels=lvl, use_kmeans=args.use_kmeans)
        q_state = unflatten_adapter(decoded.astype(np.float32), shapes, dtypes, keys)

        if dir_mode:
            out_path = args.out_dir / f"{stem}_q{lvl}"
            out_path.mkdir(parents=True, exist_ok=True)
            if config_file and config_file.exists():
                shutil.copy(config_file, out_path / "adapter_config.json")
            out_file = out_path / "adapter_model.safetensors"
            label = out_path.name
        else:
            out_file = args.out_dir / f"{stem}_q{lvl}.safetensors"
            label = out_file.name

        safetensors_save(q_state, str(out_file))
        stats = compute_stats(flat, lvl, args.use_kmeans)
        print(
            f"{lvl:>6}  {stats['entropy_bits_per_symbol']:>8.4f}  "
            f"{stats['message_len']:>14,.1f}  {stats['prefix_message_len']:>14,.1f}  "
            f"{label}"
        )


if __name__ == "__main__":
    main()
