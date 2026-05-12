# Data curation

Per the artifact policy, no dataset files are shipped. This directory holds:

- `subsample_eval.py` — single new script that produces the deterministic
  m'=4096 evaluation subsample referenced by Corollary 1 of the paper
  (seed 42).
- `<domain>/` subdirectories — runtime output of the curation scripts.

Curation logic itself lives next to each domain's training code:

| Domain  | Curation script                                                              | Notes                                                                                          |
|---------|------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------|
| math    | `SkyRL/examples/train/eurus_rl_math/eurus_rl_math_fixed_dataset.py`          | Loads `anon-org/Eurus-2-RL-Data-Math-Fixed`, filters `ability=='math'`, target n=456,285.       |
| code    | `SkyRL/examples/train/mix_code/download_data.py`                              | Merges `PRIME-RL/Eurus-2-RL-Data` (code subset) and `KodCode/KodCode-V1`; applies the shipped `kodcode_excluded_indices.json`. Target n=504,885. |
| general | `SkyRL/examples/train/mix_general/download_datasets.py`                      | Concatenates Med-QA, LogiQA, C-Eval, ARC, LegalBench, MMLU, Webinstruct-verified (math removed). Target n=438,908. Uses the shipped `legalbench_prompts/` directory for in-context prompts. |
| sql     | `SkyRL/examples/train/synsql/download_data.py`                                | Streams `seeklhy/SynSQL-2.5M`'s JSON into parquet; user must clone the dataset locally first. Target n=2,544,390 over 16,583 databases. |

The orchestration wrapper `scripts/run_pipeline/01_build_data.sh <domain>`
calls each script with output paths under `data/<domain>/` and then runs
`subsample_eval.py` to produce `data/<domain>/eval.parquet` (m'=4096 rows).

## Disk usage estimates

| Domain  | Train (approx) | Eval (m'=4096) |
|---------|---------------:|---------------:|
| math    |       ~ 1.5 GB |        ~ 13 MB |
| code    |       ~ 2.0 GB |        ~ 17 MB |
| general |       ~ 1.0 GB |         ~ 8 MB |
| sql     |       ~ 8.0 GB |        ~ 35 MB |

Train sizes assume the full curated parquet; the bound itself only needs the
eval subsample.

## Reproducibility

- All curation scripts are deterministic: `eurus_rl_math_fixed_dataset.py`
  shuffles with seed 42; `mix_code/download_data.py` accepts `--seed`
  (defaults to 42).
- `subsample_eval.py` always uses seed 42; rerunning regenerates byte-identical
  parquet output.
- Upstream third-party datasets (PRIME-RL, KodCode, MMLU, …) are pinned by
  their HuggingFace dataset IDs; we do not pin commit revisions, so anyone
  reproducing the paper's numbers should record the HF dataset checksums of
  the version they pulled.
