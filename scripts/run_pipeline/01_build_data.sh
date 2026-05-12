#!/usr/bin/env bash
# 01_build_data.sh — curate the per-domain dataset from public HF sources, then
# emit the m'=4096 deterministic eval split used by Corollary 1 of the paper.
#
# This is a thin wrapper around the existing per-domain curation scripts
# (see data/README.md for the pointers); it adds output-path normalization
# and the eval subsampling step.
#
# Usage:   bash scripts/run_pipeline/01_build_data.sh <math|code|general|sql>
# Outputs: data/<domain>/{train.parquet,eval.parquet}  (sql adds databases/)

set -euo pipefail

DOMAIN="${1:-}"
if [[ -z "${DOMAIN}" ]]; then
  echo "usage: $0 <math|code|general|sql>" >&2
  exit 1
fi

ARTIFACT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ARTIFACT_ROOT}"

OUT_DIR="${ARTIFACT_ROOT}/data/${DOMAIN}"
mkdir -p "${OUT_DIR}"

case "${DOMAIN}" in
  math)
    echo "[01_build_data] curating math (target n=456,285)"
    python3 SkyRL/examples/train/eurus_rl_math/eurus_rl_math_fixed_dataset.py \
      --output_dir "${OUT_DIR}"
    TRAIN_PARQUET="${OUT_DIR}/train.parquet"
    ;;

  code)
    echo "[01_build_data] curating code (target n=504,885)"
    python3 SkyRL/examples/train/mix_code/download_data.py \
      --output_dir "${OUT_DIR}" \
      --seed 42
    # download_data.py writes train_data.parquet; symlink for the wrapper convention
    [[ -e "${OUT_DIR}/train.parquet" ]] || ln -s train_data.parquet "${OUT_DIR}/train.parquet"
    TRAIN_PARQUET="${OUT_DIR}/train.parquet"
    ;;

  general)
    echo "[01_build_data] curating general (target n=438,908)"
    python3 SkyRL/examples/train/mix_general/download_datasets.py \
      --output_path "${OUT_DIR}/train.parquet"
    TRAIN_PARQUET="${OUT_DIR}/train.parquet"
    ;;

  sql)
    echo "[01_build_data] curating SQL (target n=2,544,390 over 16,583 databases)"
    echo "[01_build_data] NOTE: the SynSQL-2.5M loader expects a local clone of"
    echo "                  seeklhy/SynSQL-2.5M in the working directory. Set"
    echo "                  SYNSQL_CLONE=/path/to/SynSQL-2.5M to point elsewhere."
    if [[ -n "${SYNSQL_CLONE:-}" ]]; then
      pushd "${SYNSQL_CLONE}/.." >/dev/null
    fi
    python3 SkyRL/examples/train/synsql/download_data.py \
      --output_path "${OUT_DIR}/train.parquet"
    [[ -n "${SYNSQL_CLONE:-}" ]] && popd >/dev/null
    TRAIN_PARQUET="${OUT_DIR}/train.parquet"
    ;;

  *)
    echo "unknown domain: ${DOMAIN}" >&2
    exit 1
    ;;
esac

echo "[01_build_data] producing m'=4096 eval subsample (seed=42, deterministic)"
python3 -m data.subsample_eval \
  --input  "${TRAIN_PARQUET}" \
  --output "${OUT_DIR}/eval.parquet" \
  --m 4096 \
  --seed 42

echo "[01_build_data] done. outputs:"
ls -la "${OUT_DIR}"
