uv run tinker_cookbook/recipes/mix_general_rl/train.py  \
    model_name="Qwen/Qwen3.5-4B" \
    lora_rank=64 \
    learning_rate=1e-5 \
    max_tokens=4096 \
    group_size=8 \
    groups_per_batch=64 \
    wandb_project=anon-project \
    max_steps=200 \
    save_every=10 \
    log_path=runs/general/teacher \
    wandb_name=mix_general_qwen3_5_4b_r64_lr1e-5 > mix_general_qwen3_5_4b_r64_lr1e-5.log 2>&1
