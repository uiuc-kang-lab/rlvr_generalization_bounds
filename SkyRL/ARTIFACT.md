# SkyRL component (Progressive RLVR student pipeline)

This directory is a vendored snapshot of an upstream open-source RL training
stack used for student-side on-policy distillation and direct RLVR in the
Progressive RLVR pipeline. The canonical entry point is the top-level
`README.md`, which describes the full pipeline (teacher → student →
quantize → eval → bound), the per-domain hyperparameter source-of-truth in
`configs/`, and the numbered orchestration wrappers under
`scripts/run_pipeline/`. Run launchers through those wrappers rather than
directly here, so the paper-authoritative hyperparameters are applied
consistently.

The paper-specific contributions added under `SkyRL/` are:

- `examples/train/{eurus_rl_math, mix_code, mix_general, synsql}/` — per-domain
  curation, training, and eval entry points (called by `01_build_data.sh`,
  `03_train_student.sh`, and `05_eval.sh`).
- `examples/train/eval/` — the unified cross-domain evaluator.
- `scripts/qwen3_5-4B_*.sh` — student-training launchers wrapped by
  `03_train_student.sh`.
- `scripts/merge_tinylora.py` — TinyLoRA → nn.Linear merge utility used by
  the cross-domain eval path.

Everything else under `SkyRL/skyrl-*` is a vendored copy of the upstream
project with project-specific patches; refer to the upstream documentation
for those internals.
