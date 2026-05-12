#!/usr/bin/env python3
"""
06_compute_bounds.py — compute the per-domain Corollary 1 lower bound on the
population reward, given a quantized TinyLoRA adapter and an eval-metrics
JSON produced by 05_eval.sh.

The bound (paper Corollary 1, sub-sampled empirical reward + PAC-Bayes
compression term) is:

    R(h)  >=  R_hat_{m_0,n}(h)
              -  Delta * sqrt(log(2/delta) / (2 * m_0))
              -  Delta * (1 + sqrt(1/n)) *
                 sqrt( (C(h) * log 2 + 2 * log C(h) + log(2/delta))
                       / (2 * m) )

where
    R_hat(h)   = empirical mean reward over m_0 evaluation prompts (n samples each)
    m_0        = subsample size used for evaluation (paper: 4096)
    m          = full training-set size driving the PAC-Bayes term
    n          = number of generations per prompt
    Delta      = reward range (1.0 for binary; 2.0 for tri-level SQL)
    C(h)       = description length in bits (KT arithmetic code on the
                 quantized adapter, plus the 84-bit per-h header)
    delta      = confidence parameter (default 0.05)

This script also reports each ingredient of C(h) and the empirical reward,
so the final number can be cross-checked against the paper's results table.

Usage examples
--------------
# Reproduce the paper's bound for the bundled q5 math adapter using a
# previously-saved eval JSON:
    python scripts/run_pipeline/06_compute_bounds.py \
        --domain math \
        --adapter models/math/Qwen3.5-4B_TinyLoRA_OPD_q5.safetensors \
        --eval_json runs/math/eval/metrics.json

# Quick C(h)-only sanity check (no eval JSON required):
    python scripts/run_pipeline/06_compute_bounds.py \
        --domain math \
        --adapter models/math/Qwen3.5-4B_TinyLoRA_OPD_q5.safetensors \
        --R_hat 0.71
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

# Reuse the description-length code already in scripts/.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from compute_description_length import compute_domain  # type: ignore  # noqa: E402

ARTIFACT_ROOT = HERE.parent.parent
sys.path.insert(0, str(ARTIFACT_ROOT))
from configs.loader import load_config  # noqa: E402


# --------------------------------------------------------------------- #
# Description length
# --------------------------------------------------------------------- #

def description_length_bits(adapter_path: Path, qlevel_grid_size: int = 10) -> int:
    """Compute C(h) in bits for a quantized TinyLoRA adapter.

    Reuses the breakdown from scripts/compute_description_length.py: KT
    arithmetic-coded indices + 16k-bit fp16 codebook + ceil(log2(grid))
    bits for the quantization-level selection.
    """
    import compute_description_length as cdl  # noqa: WPS433

    # Patch globals so compute_domain points at the requested file.
    saved_root = cdl.MODELS_ROOT
    saved_name = cdl.ADAPTER_FILENAME
    saved_grid = cdl.QLEVEL_GRID_SIZE
    cdl.MODELS_ROOT = str(adapter_path.parent.parent)
    # The compute_domain helper expects MODELS_ROOT/<domain>/<filename>.
    # Encode whatever subdir we're in so it resolves.
    domain_subdir = adapter_path.parent.name
    cdl.ADAPTER_FILENAME = adapter_path.name
    cdl.QLEVEL_GRID_SIZE = qlevel_grid_size
    try:
        stats = cdl.compute_domain(domain_subdir)
    finally:
        cdl.MODELS_ROOT = saved_root
        cdl.ADAPTER_FILENAME = saved_name
        cdl.QLEVEL_GRID_SIZE = saved_grid
    return stats.C_h_kt, stats


# --------------------------------------------------------------------- #
# Theorem 1 bound
# --------------------------------------------------------------------- #

def corollary1_bound(
    *,
    R_hat: float,
    delta: float,
    Delta: float,
    C_h_bits: int,
    m_train: int,
    m_0: int,
    n: int,
) -> dict:
    """Compute the lower bound from Corollary 1 (subsampled PAC-Bayes for RLVR)."""
    log2 = math.log(2.0)
    B_h = C_h_bits * log2 + 2.0 * math.log(max(C_h_bits, 1)) + math.log(2.0 / delta)
    pacbayes = Delta * (1.0 + math.sqrt(1.0 / n)) * math.sqrt(B_h / (2.0 * m_train))
    subsample = Delta * math.sqrt(math.log(2.0 / delta) / (2.0 * m_0))
    penalty = pacbayes + subsample
    bound = R_hat - penalty
    return {
        "R_hat": R_hat,
        "Delta": Delta,
        "delta": delta,
        "C_h_bits": C_h_bits,
        "B_h_nats": B_h,
        "m_train": m_train,
        "m_0": m_0,
        "n": n,
        "penalty_pacbayes": pacbayes,
        "penalty_subsample": subsample,
        "penalty_total": penalty,
        "bound": bound,
    }


# --------------------------------------------------------------------- #
# Empirical reward extraction
# --------------------------------------------------------------------- #

def empirical_reward(eval_json: Path) -> float:
    with open(eval_json, "r") as f:
        data = json.load(f)
    for key in ("avg_reward", "mean_reward", "average_reward",
                "mean_sample_acc", "pass_at_1"):
        if key in data:
            return float(data[key])
    raise KeyError(
        f"Could not find an empirical reward in {eval_json}; expected one of "
        "{avg_reward, mean_reward, average_reward, mean_sample_acc, pass_at_1}."
    )


def reward_range(domain: str, cfg: dict) -> float:
    """Delta = max - min of the reward range. Binary: 1.0; tri-level: 2.0."""
    rng = cfg.get("student", {}).get("reward_range") \
        or cfg.get("teacher", {}).get("reward_range") \
        or [0.0, 1.0]
    return float(max(rng) - min(rng))


# --------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------- #

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domain", required=True, choices=["math", "code", "general", "sql"])
    ap.add_argument("--adapter", required=True, type=Path,
                    help="Path to the quantized TinyLoRA adapter "
                         "(e.g. models/math/Qwen3.5-4B_TinyLoRA_OPD_q5.safetensors)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--eval_json", type=Path,
                   help="Eval metrics JSON produced by 05_eval.sh")
    g.add_argument("--R_hat", type=float,
                   help="Pass empirical reward directly (skip eval JSON parsing)")
    ap.add_argument("--delta", type=float, default=None,
                    help="Confidence parameter (default: from configs/<domain>.json)")
    ap.add_argument("--m_train", type=int, default=None,
                    help="m (training-set size for the PAC-Bayes term; default from config)")
    ap.add_argument("--m_0", type=int, default=None,
                    help="m_0 (eval subsample size; default 4096 from config)")
    ap.add_argument("--n", type=int, default=None,
                    help="n (samples per prompt; default: from config)")
    args = ap.parse_args()

    cfg = load_config(args.domain)
    delta = args.delta if args.delta is not None else float(cfg["evaluation"]["delta"])
    m_0 = args.m_0 if args.m_0 is not None else int(cfg["evaluation"]["m_prime"])
    m_train = args.m_train if args.m_train is not None else int(cfg["data"]["m_train_for_bound"])
    n_samples = args.n if args.n is not None else int(cfg["evaluation"]["n"])
    Delta = reward_range(args.domain, cfg)

    # 1. Description length
    C_h, stats = description_length_bits(
        args.adapter,
        qlevel_grid_size=int(cfg["quantization"]["k_grid"].__len__()),
    )

    # 2. Empirical reward
    if args.eval_json is not None:
        R_hat = empirical_reward(args.eval_json)
    else:
        R_hat = float(args.R_hat)

    # 3. Corollary 1 bound (subsampled empirical reward + PAC-Bayes term)
    result = corollary1_bound(
        R_hat=R_hat, delta=delta, Delta=Delta,
        C_h_bits=C_h, m_train=m_train, m_0=m_0, n=n_samples,
    )

    expected_C_h = cfg.get("expected_C_h_q5_bits")

    # ---- print a paper-style row ----
    print("=" * 64)
    print(f"PAC-Bayes bound for RLVR  --  domain = {args.domain}")
    print("=" * 64)
    print(f"  adapter            : {args.adapter}")
    print(f"  H(h)               : {stats.H_emp:.4f} bits/parameter")
    print(f"  C(h) (KT)          : {C_h} bits"
          + (f"   (paper: {expected_C_h} bits)" if expected_C_h is not None else ""))
    if expected_C_h is not None and abs(C_h - expected_C_h) > 0:
        print(f"  >>> WARNING: C(h) differs from paper value by {C_h - expected_C_h} bits")
    print(f"  Delta              : {Delta}")
    print(f"  delta (confidence) : {delta}")
    print(f"  m (training set)   : {m_train}")
    print(f"  m_0 (eval prompts) : {m_0}")
    print(f"  n (samples/prompt) : {n_samples}")
    print(f"  R_hat (empirical)  : {R_hat:.4f}")
    print(f"  PAC-Bayes penalty  : {result['penalty_pacbayes']:.4f}")
    print(f"  Subsample penalty  : {result['penalty_subsample']:.4f}")
    print(f"  Total penalty      : {result['penalty_total']:.4f}")
    print(f"  -> R(h) >=         : {result['bound']:.4f}")
    print()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
