"""
subsample_eval.py
=================
Produce a deterministic m'=4096 evaluation subsample from a curated parquet
dataset. The subsample is the empirical estimator m_0 used by Corollary 1
(subsampled-evaluation bound) of the paper at delta = 0.05.

Usage
-----
    python -m data.subsample_eval \
        --input  data/<domain>/train.parquet \
        --output data/<domain>/eval.parquet \
        --m 4096

The script uses a fixed RNG seed (42) so the eval set is reproducible across
runs and machines. The output parquet preserves the input schema and adds no
extra columns.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd


SEED = 42
DEFAULT_M = 4096


def subsample(input_path: str, output_path: str, m: int = DEFAULT_M, seed: int = SEED) -> None:
    df = pd.read_parquet(input_path)
    n = len(df)
    if n < m:
        raise ValueError(
            f"Input parquet at {input_path} has only {n} rows, but m'={m} were requested."
        )

    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=m, replace=False)
    idx.sort()
    sub = df.iloc[idx].reset_index(drop=True)

    Path(os.path.dirname(output_path) or ".").mkdir(parents=True, exist_ok=True)
    sub.to_parquet(output_path, index=False)

    print(f"[subsample_eval] {input_path} ({n} rows) -> {output_path} ({m} rows)")
    print(f"[subsample_eval] seed = {seed}")
    print(f"[subsample_eval] schema = {list(sub.columns)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Path to curated parquet from build_*.py")
    parser.add_argument("--output", required=True, help="Output path for the m_0-row eval parquet")
    parser.add_argument("--m", type=int, default=DEFAULT_M, help="Subsample size m_0 (default 4096)")
    parser.add_argument("--seed", type=int, default=SEED, help="RNG seed for reproducibility")
    args = parser.parse_args()

    subsample(args.input, args.output, m=args.m, seed=args.seed)


if __name__ == "__main__":
    main()
