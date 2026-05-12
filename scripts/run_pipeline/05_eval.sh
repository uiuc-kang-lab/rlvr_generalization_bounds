#!/usr/bin/env bash
# 05_eval.sh — evaluate a TinyLoRA adapter on the per-domain m'=4096 eval set.
#
# Pulls evaluation hyperparameters from configs/<domain>.json and dispatches
# to the per-domain eval entry point. Produces a JSON metrics file that
# 06_compute_bounds.py reads.
#
# Usage:
#   bash scripts/run_pipeline/05_eval.sh <domain> <adapter_path>
# Outputs: runs/<domain>/eval/metrics.json (and dumped generations alongside)

set -euo pipefail

DOMAIN="${1:-}"
ADAPTER="${2:-}"
if [[ -z "${DOMAIN}" || -z "${ADAPTER}" ]]; then
  echo "usage: $0 <math|code|general|sql> <adapter_safetensors_or_dir>" >&2
  exit 1
fi
if [[ ! -e "${ADAPTER}" ]]; then
  echo "[05_eval] adapter not found: ${ADAPTER}" >&2
  exit 1
fi

ARTIFACT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ARTIFACT_ROOT}"

eval "$(python3 -m configs.loader "${DOMAIN}" --shell \
  base_model \
  evaluation.m_prime \
  evaluation.n \
  evaluation.temperature \
  evaluation.max_generation_length)"

OUT_DIR="${ARTIFACT_ROOT}/runs/${DOMAIN}/eval"
DATA_PATH="${DATA_PATH:-${ARTIFACT_ROOT}/data/${DOMAIN}/eval.parquet}"
mkdir -p "${OUT_DIR}"

echo "[05_eval] domain=${DOMAIN}"
echo "  adapter           = ${ADAPTER}"
echo "  base_model        = ${BASE_MODEL}"
echo "  data_path         = ${DATA_PATH}"
echo "  m' (num_problems) = ${EVALUATION_M_PRIME}"
echo "  n (samples)       = ${EVALUATION_N}"
echo "  temperature       = ${EVALUATION_TEMPERATURE}"
echo "  max_gen_length    = ${EVALUATION_MAX_GENERATION_LENGTH}"
echo "  out_dir           = ${OUT_DIR}"

case "${DOMAIN}" in
  math)
    python3 -m examples.train.eurus_rl_math.eval_checkpoint \
      --lora_adapter "${ADAPTER}" \
      --base_model_path "${BASE_MODEL}" \
      --data_path "${DATA_PATH}" \
      --num_problems "${EVALUATION_M_PRIME}" \
      --n_samples "${EVALUATION_N}" \
      --temperature "${EVALUATION_TEMPERATURE}" \
      --max_generate_length "${EVALUATION_MAX_GENERATION_LENGTH}" \
      --output_path "${OUT_DIR}/metrics.json" \
      --dump_gen_dir "${OUT_DIR}/generations" \
      2>&1 | tee "${OUT_DIR}/eval.log"
    ;;

  code)
    # mix_code uses code_eval.py; adapter is loaded by name.
    python3 -m examples.train.mix_code.code_eval \
      --adapter "${ADAPTER}" \
      --base_model "${BASE_MODEL}" \
      --data_path "${DATA_PATH}" \
      --num_problems "${EVALUATION_M_PRIME}" \
      --n_samples "${EVALUATION_N}" \
      --temperature "${EVALUATION_TEMPERATURE}" \
      --max_generate_length "${EVALUATION_MAX_GENERATION_LENGTH}" \
      --output_path "${OUT_DIR}/metrics.json" \
      2>&1 | tee "${OUT_DIR}/eval.log"
    ;;

  general)
    python3 -m examples.train.mix_general.eval_teacher \
      --adapter "${ADAPTER}" \
      --base_model "${BASE_MODEL}" \
      --data_path "${DATA_PATH}" \
      --num_problems "${EVALUATION_M_PRIME}" \
      --n_samples "${EVALUATION_N}" \
      --temperature "${EVALUATION_TEMPERATURE}" \
      --max_generate_length "${EVALUATION_MAX_GENERATION_LENGTH}" \
      --output_path "${OUT_DIR}/metrics.json" \
      2>&1 | tee "${OUT_DIR}/eval.log"
    ;;

  sql)
    python3 -m examples.train.synsql.eval_teacher \
      --adapter "${ADAPTER}" \
      --base_model "${BASE_MODEL}" \
      --data_path "${DATA_PATH}" \
      --databases_dir "${ARTIFACT_ROOT}/data/sql/databases" \
      --num_problems "${EVALUATION_M_PRIME}" \
      --n_samples "${EVALUATION_N}" \
      --temperature "${EVALUATION_TEMPERATURE}" \
      --max_generate_length "${EVALUATION_MAX_GENERATION_LENGTH}" \
      --output_path "${OUT_DIR}/metrics.json" \
      2>&1 | tee "${OUT_DIR}/eval.log"
    ;;
esac

echo "[05_eval] done. metrics: ${OUT_DIR}/metrics.json"
