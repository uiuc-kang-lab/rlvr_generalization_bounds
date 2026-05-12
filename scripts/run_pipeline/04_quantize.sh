#!/usr/bin/env bash
# 04_quantize.sh — sweep quantization levels k in {2,3,4,5,6,7,8,16,32,64} for
# a per-domain TinyLoRA adapter, writing one safetensors per level to
# runs/<domain>/quantize/.
#
# This wrapper invokes the canonical quantizer scripts/lora_quantize.py for
# each level. The default input is the unquantized OPD adapter that was
# bundled with the artifact (or that you produced via 03_train_student.sh);
# pass --adapter to use a different one.
#
# NOTE on canonicality: the q5 adapters under `models/<domain>/` were produced
# by the paper's original training pipeline. Running this sweep starts from
# the unquantized adapter and re-quantizes, which produces an adapter with
# the same number of unique levels and a similar empirical entropy / C(h),
# but a numerically different codebook (uniform binning of v's value range).
# For exact paper-reproduction of C(h), use the pre-computed adapters under
# models/<domain>/ as input to 06_compute_bounds.py.
#
# Usage:
#   bash scripts/run_pipeline/04_quantize.sh <domain> [--adapter <path>] [--use-kmeans]
# Outputs: runs/<domain>/quantize/<base>_q{k}.safetensors  for each k

set -euo pipefail

DOMAIN="${1:-}"
shift || true
if [[ -z "${DOMAIN}" ]]; then
  echo "usage: $0 <math|code|general|sql> [--adapter <path>] [--use-kmeans]" >&2
  exit 1
fi

ARTIFACT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ARTIFACT_ROOT}"

# Default adapter: the bundled unquantized OPD adapter for this domain.
ADAPTER="${ARTIFACT_ROOT}/models/${DOMAIN}/Qwen3.5-4B_TinyLoRA_OPD.safetensors"
EXTRA_ARGS=()
while (( "$#" )); do
  case "$1" in
    --adapter)    ADAPTER="$2"; shift 2 ;;
    --use-kmeans) EXTRA_ARGS+=("--use-kmeans"); shift ;;
    *) echo "unknown arg: $1" >&2; exit 1 ;;
  esac
done

if [[ ! -f "${ADAPTER}" ]]; then
  echo "[04_quantize] adapter not found: ${ADAPTER}" >&2
  exit 1
fi

# Pull the per-domain quantization grid from the config.
eval "$(python3 -m configs.loader "${DOMAIN}" --shell quantization.k_grid)"
K_GRID="${QUANTIZATION_K_GRID//[\(\)]/}"   # drop the parentheses from shell array literal

OUT_DIR="${ARTIFACT_ROOT}/runs/${DOMAIN}/quantize"
mkdir -p "${OUT_DIR}"

echo "[04_quantize] domain=${DOMAIN}"
echo "  adapter        = ${ADAPTER}"
echo "  k grid         = ${K_GRID}"
echo "  out_dir        = ${OUT_DIR}"

python3 scripts/lora_quantize.py \
  "${ADAPTER}" \
  --levels ${K_GRID} \
  --out-dir "${OUT_DIR}" \
  "${EXTRA_ARGS[@]}"

echo "[04_quantize] done. quantized adapters:"
ls -la "${OUT_DIR}"
