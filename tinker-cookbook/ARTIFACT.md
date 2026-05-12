# Tinker-cookbook component (Progressive RLVR teacher pipeline)

This directory is a vendored snapshot of an upstream open-source RL
training cookbook used for teacher-side RLVR in the Progressive RLVR
pipeline. The canonical entry point is the top-level `README.md`, which
describes the full pipeline (teacher → student → quantize → eval →
bound), the per-domain hyperparameter source-of-truth in `configs/`, and
the numbered orchestration wrappers under `scripts/run_pipeline/`. Run
launchers through those wrappers rather than directly here, so the
paper-authoritative hyperparameters are applied consistently.

The paper-specific contributions added under `tinker-cookbook/` are:

- `scripts/eurus_math_qwen3_5_4b_tinker.sh` — math-domain rank-64 LoRA
  teacher launcher (Qwen3.5-4B, Tinker backend); called by
  `02_train_teacher.sh math`.
- `scripts/eurus_math_qwen3_5_4b.sh` — non-Tinker (local) variant of the
  math-domain teacher launcher.
- `scripts/eurus_math_qwen3_5_27b_tinker.sh` — math-domain teacher at
  the Qwen3.5-27B scale (used in the scale ablation).
- `scripts/mix_code_qwen3_5_4b_tinker.sh`,
  `scripts/mix_code_qwen3_5_27b_tinker.sh` — code-domain teacher
  launchers at 4B and 27B; called by `02_train_teacher.sh code`.
- `scripts/mix_general_qwen3_5_4b_tinker.sh` — general-knowledge teacher
  launcher; called by `02_train_teacher.sh general`.
- `scripts/synsql_qwen3_5_4b_tinker.sh` — Text-to-SQL teacher launcher
  (multi-turn, `max_turns=5`); called by `02_train_teacher.sh sql`.

Everything else under `tinker-cookbook/` is a vendored copy of the
upstream project; refer to the upstream documentation for those
internals.
