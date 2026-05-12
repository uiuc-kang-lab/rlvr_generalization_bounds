uv run tinker_cookbook/recipes/math_rl/train.py  \
    base_url=http://localhost:8000 \
    model_name="Qwen/Qwen3.5-4B" \
    env=eurus_math \
    lora_rank=64 \
    learning_rate=1e-5 \
    max_tokens=4096 \
    group_size=8 \
    max_steps=200 \
    groups_per_batch=64 \
    wandb_project=anon-project \
    wandb_name=eurus_math_qwen3_5_4b_r64_lr1e-5 > eurus_math_qwen3_5_4b_r64_lr1e-5.log 2>&1
