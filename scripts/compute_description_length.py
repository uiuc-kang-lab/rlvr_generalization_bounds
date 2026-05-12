#!/usr/bin/env python3
"""
Full description-length breakdown for TinyLoRA-OPD adapters at quantization
level 5 (q5 = 5 codebook levels), across the four experimental domains.

Encoding-scheme spec (matches user's confirmation that placement, SVD basis,
projection matrices/seeds, alpha/r, tau, T, u, r are FIXED for all h ∈ H).
What's left as per-h information needed to reconstruct h:

  TinyLoRA-adapter stream
  -----------------------
  S1.  Index stream over u·L = 3984 components, each in {0,...,k-1} where
       k=5 codebook levels. Counted under both:
         (a) Uniform code (worst case): N · ceil(log2 k) bits.
         (b) Universal Krichevsky-Trofimov (KT) arithmetic code: matches
             empirical entropy up to a (k-1)/2 · log2(N) overhead and is
             SELF-DECODABLE (no separate frequency header is needed).

  Additional C(h) header (beyond the index stream)
  ------------------------------------------------
  S2.  Codebook: k=5 float entries (per-h, since the codebook differs
       across domains -- empirically verified below).
  S3.  Frequency-model header: 0 if KT universal code is used (it is
       self-decodable). For an explicit-counts arithmetic code, it is
       (k-1) · ceil(log2(N+1)) bits since one count is implied by N.
       Both options are reported.
  S4.  Quantization-level selection: ceil(log2(|grid|)) bits if you
       searched over a per-h grid of q-levels; 0 if you committed to
       a single q level a priori.
  S5.  Per-tensor scales: 0 here (the codebook is GLOBAL across all
       249 tensors, so no per-tensor scale is fit).
  S6.  Misc: 0 (everything else is in the fixed decoder spec).

Reminder: the +2·log C(h) self-delimiting prefix-code overhead is
already inside the bound's penalty B(h); it is NOT counted in C(h)
itself and is therefore NOT included in this script's totals.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
from safetensors import safe_open


# --------------------------------------------------------------------- #
# Configuration -- edit MODELS_ROOT or the per-domain spec if needed.
# --------------------------------------------------------------------- #

MODELS_ROOT = str(Path(__file__).resolve().parent.parent / "models")
ADAPTER_FILENAME = "Qwen3.5-4B_TinyLoRA_OPD_q5.safetensors"
DOMAINS = ["math", "code", "general", "sql"]
Q_LEVEL = 5              # number of codebook entries
CODEBOOK_PRECISION_BITS = 16   # fp16 storage of each codebook scalar


# Per-h selection cost for the quantization level k (Option B: bound is
# the best across k). We search k in {2, 3, 4, 5, 6, 7, 8, 16, 32, 64},
# so this contributes ceil(log2(10)) = 4 bits to C(h).
# Set to 1 if you instead report per-k curves (Option A: each curve is
# its own valid PAC-Bayes bound, no k-selection cost).
#
# NOTE: training hyperparameters (learning rate, random seed, batch size,
# optimizer, KL coefficient, etc.) are NOT included in C(h). They affect
# which h in H gets selected, but they do not change H itself; the
# PAC-Bayes bound is uniform over H and therefore holds for whichever h
# the training procedure outputs, regardless of how it was selected.
QLEVEL_GRID_SIZE = 10


# --------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------- #

def grid_index_bits(grid_size: int) -> int:
    if grid_size <= 1:
        return 0
    return math.ceil(math.log2(grid_size))


@dataclass
class DomainStats:
    domain: str
    num_tensors: int
    N: int                     # total param count across all tensors
    codebook: np.ndarray
    counts: np.ndarray
    H_emp: float               # empirical entropy in bits/param

    # description-length pieces (all in bits)
    bits_index_uniform: int
    bits_index_kt: int          # KT arithmetic code (self-decodable)
    bits_index_arith_emp: int   # arith with explicit empirical counts header

    bits_codebook: int
    bits_freq_header: int       # for explicit-counts variant
    bits_qlevel_selection: int

    @property
    def bits_additional_kt(self) -> int:
        """Additional C(h) header beyond the index stream, KT variant.

        Under KT, the index stream is self-decodable, so the only
        remaining per-h information is the codebook + any selection.
        """
        return self.bits_codebook + self.bits_qlevel_selection

    @property
    def bits_additional_explicit(self) -> int:
        """Additional C(h) header beyond the index stream, explicit-counts variant."""
        return (
            self.bits_codebook
            + self.bits_freq_header
            + self.bits_qlevel_selection
        )

    @property
    def C_h_kt(self) -> int:
        """Total C(h) using KT arithmetic code."""
        return self.bits_index_kt + self.bits_additional_kt

    @property
    def C_h_explicit(self) -> int:
        """Total C(h) using explicit empirical-counts arithmetic code."""
        return self.bits_index_arith_emp + self.bits_additional_explicit

    @property
    def C_h_uniform(self) -> int:
        """Total C(h) using uniform fixed-length code (no entropy coding)."""
        # uniform code is self-decodable given k => no freq header
        return self.bits_index_uniform + self.bits_codebook + self.bits_qlevel_selection


# --------------------------------------------------------------------- #
# Per-domain computation
# --------------------------------------------------------------------- #

def compute_domain(domain: str) -> DomainStats:
    path = os.path.join(MODELS_ROOT, domain, ADAPTER_FILENAME)
    with safe_open(path, framework="pt") as st:
        keys = list(st.keys())
        chunks = [st.get_tensor(k).flatten().numpy() for k in keys]

    all_v = np.concatenate(chunks)
    N = int(all_v.size)

    codebook, inverse = np.unique(all_v, return_inverse=True)
    counts = np.bincount(inverse, minlength=codebook.size).astype(np.int64)
    k = codebook.size
    assert k == Q_LEVEL, f"{domain}: expected {Q_LEVEL} levels, got {k}"

    # Empirical entropy in bits/param (avoid 0·log0).
    p = counts.astype(np.float64) / N
    H_emp = float(-(p[p > 0] * np.log2(p[p > 0])).sum())

    # ----- Index-stream sizes ----------------------------------------
    bits_uniform = N * math.ceil(math.log2(k))

    # KT (Krichevsky-Trofimov) arithmetic-code length, self-decodable:
    #   L_KT  =  -sum_i log2( (n_i + 1/2) * (n_i + 3/2) * ... * (n_i + n_i - 1/2)
    #                         / ( (k/2) * (k/2 + 1) * ... * (k/2 + N - 1) ) )
    # Equivalently: -log2( prod_i Gamma(n_i + 1/2)/Gamma(1/2)
    #                       / [ Gamma(N + k/2) / Gamma(k/2) ] )
    # We use lgamma for numerical stability.
    from math import lgamma, log
    log2 = lambda x: log(x) / log(2)
    log_p_kt = (
        sum(lgamma(c + 0.5) - lgamma(0.5) for c in counts)
        - (lgamma(N + k / 2.0) - lgamma(k / 2.0))
    ) / log(2)
    bits_index_kt = int(math.ceil(-log_p_kt))

    # Arithmetic code at empirical entropy + explicit-counts header.
    #   L_arith ~= ceil(N · H_emp) + small constant; we add 2 bits for
    #   the arithmetic-coder termination, which is conservative.
    bits_index_arith_emp = int(math.ceil(N * H_emp)) + 2

    # ----- Codebook --------------------------------------------------
    bits_codebook = k * CODEBOOK_PRECISION_BITS

    # ----- Frequency header for explicit-counts variant --------------
    # Transmit k-1 counts in [0, N]; the kth is implied by sum=N.
    bits_freq_header = (k - 1) * math.ceil(math.log2(N + 1))

    # ----- q-level selection bits ------------------------------------
    bits_qlevel_selection = grid_index_bits(QLEVEL_GRID_SIZE)

    return DomainStats(
        domain=domain,
        num_tensors=len(keys),
        N=N,
        codebook=codebook,
        counts=counts,
        H_emp=H_emp,
        bits_index_uniform=bits_uniform,
        bits_index_kt=bits_index_kt,
        bits_index_arith_emp=bits_index_arith_emp,
        bits_codebook=bits_codebook,
        bits_freq_header=bits_freq_header,
        bits_qlevel_selection=bits_qlevel_selection,
    )


# --------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------- #

def fmt_bits(b: int) -> str:
    return f"{b:>8d} bits  ({b/8:>9.1f} B  /  {b/8/1024:>6.3f} KB)"


def print_per_domain(stats: DomainStats) -> None:
    print(f"\n{'='*78}")
    print(f"Domain: {stats.domain}    (file: {ADAPTER_FILENAME})")
    print("=" * 78)
    print(f"  tensors                    : {stats.num_tensors}")
    print(f"  total components N         : {stats.N}")
    print(f"  codebook (k={Q_LEVEL}, learned per-h):")
    for i, (v, c) in enumerate(zip(stats.codebook, stats.counts)):
        print(f"     level {i}: value = {v:+.6f}   count = {c:5d}   "
              f"freq = {c/stats.N:.4f}")
    print(f"  empirical entropy          : {stats.H_emp:.4f} bits/param")
    print(f"  uniform-code rate          : {math.ceil(math.log2(Q_LEVEL))} bits/param")

    print()
    print("  Index-stream length (the 'TinyLoRA adapter' itself)")
    print(f"    Uniform fixed-length     : {fmt_bits(stats.bits_index_uniform)}"
          f"  -> {stats.bits_index_uniform/stats.N:.4f} bits/param")
    print(f"    KT universal arithmetic  : {fmt_bits(stats.bits_index_kt)}"
          f"  -> {stats.bits_index_kt/stats.N:.4f} bits/param")
    print(f"    Empirical arithmetic     : {fmt_bits(stats.bits_index_arith_emp)}"
          f"  -> {stats.bits_index_arith_emp/stats.N:.4f} bits/param")

    print()
    print("  Additional C(h) header (beyond the index stream)")
    print(f"    S2 codebook (k * {CODEBOOK_PRECISION_BITS} bits) : "
          f"{fmt_bits(stats.bits_codebook)}")
    print(f"    S3 freq header (explicit) : {fmt_bits(stats.bits_freq_header)}")
    print(f"    S3 freq header (KT)        :        0 bits  (self-decodable)")
    print(f"    S4 q-level selection       : {fmt_bits(stats.bits_qlevel_selection)}"
          f"  (grid size = {QLEVEL_GRID_SIZE})")
    print(f"    S5 per-tensor scales       :        0 bits  (global codebook)")
    print(f"    S6 misc                    :        0 bits")
    print("    " + "-" * 60)
    print(f"    Total additional, KT       : "
          f"{fmt_bits(stats.bits_additional_kt)}")
    print(f"    Total additional, explicit : "
          f"{fmt_bits(stats.bits_additional_explicit)}")

    print()
    print("  Full C(h) (index stream + additional header)")
    print(f"    KT arithmetic              : {fmt_bits(stats.C_h_kt)}")
    print(f"    Empirical arithmetic       : {fmt_bits(stats.C_h_explicit)}")
    print(f"    Uniform fixed-length       : {fmt_bits(stats.C_h_uniform)}")


def print_summary_table(all_stats: List[DomainStats]) -> None:
    print()
    print("=" * 96)
    print("Summary across domains (all values in bits)")
    print("=" * 96)
    header = (
        f"{'Domain':10s} {'H_emp':>8s} {'idx_KT':>10s} {'idx_emp':>10s} "
        f"{'idx_unif':>10s} {'add_KT':>9s} {'add_exp':>9s} {'C(h)_KT':>10s} "
        f"{'C(h)_emp':>10s} {'C(h)_unif':>11s}"
    )
    print(header)
    print("-" * 96)
    for s in all_stats:
        print(
            f"{s.domain:10s} {s.H_emp:8.4f} {s.bits_index_kt:10d} "
            f"{s.bits_index_arith_emp:10d} {s.bits_index_uniform:10d} "
            f"{s.bits_additional_kt:9d} {s.bits_additional_explicit:9d} "
            f"{s.C_h_kt:10d} {s.C_h_explicit:10d} {s.bits_index_uniform + s.bits_codebook + s.bits_qlevel_selection:11d}"
        )
    print("-" * 96)
    print()
    print("Legend:")
    print("  H_emp       = empirical entropy (bits/param)")
    print("  idx_*       = index-stream length under each coding scheme")
    print("  add_*       = additional C(h) header beyond the index stream")
    print("  C(h)_*      = full description length")
    print()
    print("Ratios (helpful for the paper's encoding-scheme paragraph):")
    print(f"{'Domain':10s} {'add_KT/C(h)_KT':>16s} {'add_KT (B)':>12s} "
          f"{'C(h)_KT (B)':>13s}")
    for s in all_stats:
        ratio = s.bits_additional_kt / s.C_h_kt
        print(f"{s.domain:10s} {ratio:>16.4%} "
              f"{s.bits_additional_kt/8:>12.1f} {s.C_h_kt/8:>13.1f}")


# --------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------- #

def main() -> None:
    print("TinyLoRA-OPD q5 description-length breakdown")
    print(f"Models root : {MODELS_ROOT}")
    print(f"Adapter file: {ADAPTER_FILENAME}")
    print(f"q-level     : {Q_LEVEL} codebook entries")
    print(f"Codebook precision: {CODEBOOK_PRECISION_BITS}-bit floats")
    print(f"Q-level selection grid: {QLEVEL_GRID_SIZE} "
          f"({grid_index_bits(QLEVEL_GRID_SIZE)} bits)")

    all_stats = [compute_domain(d) for d in DOMAINS]
    for s in all_stats:
        print_per_domain(s)
    print_summary_table(all_stats)


if __name__ == "__main__":
    main()
