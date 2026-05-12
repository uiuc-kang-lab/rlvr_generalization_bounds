#!/usr/bin/env bash
# 02_train_teacher.sh — train the per-domain rank-64 LoRA teacher with Tinker.
#
# This wrapper sources hyperparameters from configs/<domain>.json, then invokes
# the corresponding launcher under tinker-cookbook/scripts/. Override any
# resolved value via environment variables before calling.
#
# Required: TINKER_API_KEY env var (see tinker-cookbook/docs/install.mdx).
#
# Usage:   bash scripts/run_pipeline/02_train_teacher.sh <math|code|general|sql>
# Outputs: runs/<domain>/teacher/  (logs and checkpoints; teacher weights
#          live inside Tinker until you `tinker download`).

set -euo pipefail

DOMAIN="${1:-}"
if [[ -z "${DOMAIN}" ]]; then
  echo "usage: $0 <math|code|general|sql>" >&2
  exit 1
fi

ARTIFACT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ARTIFACT_ROOT}"

# Resolve paper-authoritative hyperparameters from the per-domain config.
eval "$(python3 -m configs.loader "${DOMAIN}" --shell \
  base_model \
  teacher.rank \
  teacher.lr_final \
  teacher.training_steps \
  teacher.batch_size_groups \
  teacher.group_size \
  teacher.max_generation_length)"

echo "[02_train_teacher] domain=${DOMAIN}"
echo "  base_model       = ${BASE_MODEL}"
echo "  lora_rank        = ${TEACHER_RANK}"
echo "  lr_final         = ${TEACHER_LR_FINAL}"
echo "  training_steps   = ${TEACHER_TRAINING_STEPS}"
echo "  batch (groups)   = ${TEACHER_BATCH_SIZE_GROUPS}"
echo "  group_size       = ${TEACHER_GROUP_SIZE}"
echo "  max_gen_length   = ${TEACHER_MAX_GENERATION_LENGTH}"

# WandB: default to the public project name; override via $WANDB_PROJECT.
export WANDB_PROJECT="${WANDB_PROJECT:-progressive-rlvr}"
export WANDB_NAME="teacher_${DOMAIN}_qwen3_5_4b_r${TEACHER_RANK}_lr${TEACHER_LR_FINAL}"

LAUNCHER="tinker-cookbook/scripts/$(case "${DOMAIN}" in
  math)    echo "eurus_math_qwen3_5_4b_tinker.sh" ;;
  code)    echo "mix_code_qwen3_5_4b_tinker.sh" ;;
  general) echo "mix_general_qwen3_5_4b_tinker.sh" ;;
  sql)     echo "synsql_qwen3_5_4b_tinker.sh" ;;
esac)"

if [[ ! -f "${LAUNCHER}" ]]; then
  cat <<EOF >&2
[02_train_teacher] missing launcher: ${LAUNCHER}

For ${DOMAIN}, no native Tinker launcher is shipped. Either:
  1. Add tinker-cookbook/scripts/${DOMAIN}_qwen3_5_4b_tinker.sh by analogy with
     eurus_math_qwen3_5_4b_tinker.sh, swapping in the appropriate
     env={eurus_math|mix_code|mix_general|synsql} kwarg, OR
  2. Train the teacher directly via the existing per-domain SkyRL entry point
     under SkyRL/examples/train/${DOMAIN}/.
EOF
  exit 1
fi

mkdir -p "runs/${DOMAIN}/teacher"

# The vendored launchers hard-code some hyperparameters that drift from the
# paper. Override via env vars — the underlying tinker recipe accepts them via
# the chz CLI conventions.
export LORA_RANK="${TEACHER_RANK}"
export LEARNING_RATE="${TEACHER_LR_FINAL}"
export GROUP_SIZE="${TEACHER_GROUP_SIZE}"
export GROUPS_PER_BATCH="${TEACHER_BATCH_SIZE_GROUPS}"
export MAX_TOKENS="${TEACHER_MAX_GENERATION_LENGTH}"
export NUM_TRAINING_STEPS="${TEACHER_TRAINING_STEPS}"

echo "[02_train_teacher] launcher=${LAUNCHER}"
bash "${LAUNCHER}" 2>&1 | tee "runs/${DOMAIN}/teacher/train.log"

echo "[02_train_teacher] done. log: runs/${DOMAIN}/teacher/train.log"
echo "[02_train_teacher] download teacher weights with:"
echo "    tinker download <run_id> --output runs/${DOMAIN}/teacher/weights/"
