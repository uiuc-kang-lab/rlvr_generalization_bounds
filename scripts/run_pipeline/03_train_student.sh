#!/usr/bin/env bash
# 03_train_student.sh — train the per-domain TinyLoRA student via either
# on-policy distillation (default) or direct RLVR (ablation).
#
# This wrapper sources hyperparameters from configs/<domain>.json, then invokes
# the corresponding launcher under SkyRL/scripts/. The student LR is uniformly
# 1e-4 across domains per the paper (Table 1).
#
# Required env: DATA_DIR (output of step 01), CHECKPOINT_BASE_PATH, and a path
# to the teacher LoRA weights for OPD via TEACHER_MODEL.
#
# Usage:
#   bash scripts/run_pipeline/03_train_student.sh <domain> [opd|direct_rlvr]
# Outputs: runs/<domain>/student-<variant>/

set -euo pipefail

DOMAIN="${1:-}"
VARIANT="${2:-opd}"
if [[ -z "${DOMAIN}" ]]; then
  echo "usage: $0 <math|code|general|sql> [opd|direct_rlvr]" >&2
  exit 1
fi

ARTIFACT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ARTIFACT_ROOT}"

eval "$(python3 -m configs.loader "${DOMAIN}" --shell \
  base_model \
  student.svd_rank \
  student.num_coefficients \
  student.lr_final \
  student.training_steps \
  student.batch_size_groups \
  student.group_size \
  student.max_generation_length)"

echo "[03_train_student] domain=${DOMAIN}  variant=${VARIANT}"
echo "  base_model       = ${BASE_MODEL}"
echo "  svd_rank (r)     = ${STUDENT_SVD_RANK}"
echo "  num_coeffs (u)   = ${STUDENT_NUM_COEFFICIENTS}"
echo "  lr_final         = ${STUDENT_LR_FINAL}"
echo "  training_steps   = ${STUDENT_TRAINING_STEPS}"
echo "  batch (groups)   = ${STUDENT_BATCH_SIZE_GROUPS}"
echo "  group_size       = ${STUDENT_GROUP_SIZE}"

# Pick the launcher under SkyRL/scripts/. Each one delegates to the per-domain
# run_*.sh inside SkyRL/examples/train/<domain>/.
case "${DOMAIN}-${VARIANT}" in
  math-opd)         LAUNCHER="SkyRL/scripts/qwen3_5-4B_tinylora_opd.sh" ;;
  math-direct_rlvr) LAUNCHER="SkyRL/scripts/qwen3_5-4B_tinylora.sh" ;;
  code-opd)         LAUNCHER="SkyRL/scripts/qwen3_5-4B_code_tinylora.sh" ;;
  general-opd)      LAUNCHER="SkyRL/scripts/qwen3_5-4B_general_tinylora.sh" ;;
  sql-opd)          LAUNCHER="SkyRL/scripts/qwen3_5-4B_tinylora_synsql_opd.sh" ;;
  *)
    echo "[03_train_student] no launcher for (${DOMAIN}, ${VARIANT}); valid combos: math-{opd,direct_rlvr}, code-opd, general-opd, sql-opd" >&2
    exit 1
    ;;
esac

# The launchers hard-code lr=5e-3, which is paper-inconsistent; export overrides
# so the inner run_opd.sh / run_eurus_rl_math_*.sh respect them.
export LR="${STUDENT_LR_FINAL}"
export LEARNING_RATE="${STUDENT_LR_FINAL}"
export NUM_COEFFICIENTS="${STUDENT_NUM_COEFFICIENTS}"
export SVD_RANK="${STUDENT_SVD_RANK}"
export GROUP_SIZE="${STUDENT_GROUP_SIZE}"
export TRAIN_BATCH_SIZE="${STUDENT_BATCH_SIZE_GROUPS}"
export EVAL_BATCH_SIZE="${STUDENT_BATCH_SIZE_GROUPS}"
export MAX_GENERATE_LENGTH="${STUDENT_MAX_GENERATION_LENGTH}"
export TRAINING_STEPS="${STUDENT_TRAINING_STEPS}"

# WandB: default to the public project name; override via $WANDB_PROJECT.
export WANDB_PROJECT="${WANDB_PROJECT:-progressive-rlvr}"
export WANDB_NAME="student_${DOMAIN}_${VARIANT}_qwen3_5_4b_n${STUDENT_NUM_COEFFICIENTS}r${STUDENT_SVD_RANK}_lr${STUDENT_LR_FINAL}"

# Reasonable defaults if caller hasn't set them.
export DATA_DIR="${DATA_DIR:-${ARTIFACT_ROOT}/data/${DOMAIN}}"
export CHECKPOINT_BASE_PATH="${CHECKPOINT_BASE_PATH:-${ARTIFACT_ROOT}/runs/${DOMAIN}/student-${VARIANT}}"
mkdir -p "${CHECKPOINT_BASE_PATH}"

echo "[03_train_student] launcher=${LAUNCHER}"
echo "[03_train_student] DATA_DIR=${DATA_DIR}"
echo "[03_train_student] CHECKPOINT_BASE_PATH=${CHECKPOINT_BASE_PATH}"
echo "[03_train_student] WANDB_PROJECT=${WANDB_PROJECT}  WANDB_NAME=${WANDB_NAME}"
[[ -n "${TEACHER_MODEL:-}" ]] && echo "[03_train_student] TEACHER_MODEL=${TEACHER_MODEL}"

# SkyRL launchers `source .env`; create a transient one if it's missing so they
# don't fail. The wrapper's exports above take precedence.
[[ -f SkyRL/.env ]] || echo "# auto-generated; populate as needed" > SkyRL/.env

bash "${LAUNCHER}" 2>&1 | tee "${CHECKPOINT_BASE_PATH}/train.log"

echo "[03_train_student] done. log: ${CHECKPOINT_BASE_PATH}/train.log"
echo "[03_train_student] adapter checkpoints under: ${CHECKPOINT_BASE_PATH}"
