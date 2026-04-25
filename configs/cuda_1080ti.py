"""CUDA 1080 Ti config overlay — import a base config first, then override device settings.

Usage:
  # MoR on 1080 Ti (single GPU)
  NANOCHAT_DTYPE=float16 uv run python train.py --config configs/mor_135m.py --device cuda

  # MoR on 1080 Ti (2x GPU DDP)
  NANOCHAT_DTYPE=float16 uv run torchrun --nproc_per_node=2 train.py --config configs/mor_135m.py --device cuda

Notes:
  - 1080 Ti (Pascal) has NO bfloat16 support — must use float16 + GradScaler
  - 11GB VRAM per card — batch_size=4 should fit, reduce to 2 if OOM
  - No tensor cores — torch.compile may help but don't expect miracles
  - Set NANOCHAT_DTYPE=float16 env var (the codebase reads this, not a config field)

This file exists as documentation — the actual overrides are just:
  device = "cuda"
  compile_model = False  (test True later)
  batch_size = 4         (reduce to 2 if OOM, increase grad_accum to compensate)
"""

# Device
device = "cuda"
compile_model = False              # test True after confirming basic training works

# Architecture — same as mor_135m
block_size = 2048
vocab_size = 49152
n_layer = 32
n_head = 9
n_embd = 576
Nr = 2

# Routing — same as mor_135m
router_arch = "linear"
router_activation = "sigmoid"
aux_loss_coeff = 0.001
use_output_norm = True
output_norm_init = 0.1
use_attn_res = False
recursion_injection = "none"       # set to "input_injection" for Exp 4a+

# Training — conservative for 11GB VRAM
batch_size = 4                     # reduce to 2 if OOM
gradient_accumulation_steps = 32   # effective batch = 128
learning_rate = 3e-4
max_iters = 10000
warmup_iters = 500
lr_decay_iters = 10000
min_lr = 3e-5
weight_decay = 0.1
grad_clip = 1.0
optimizer_type = "muon"

# Evaluation
eval_interval = 500
eval_iters = 100
log_interval = 50

# Checkpointing
out_dir = "out/mor_135m_cuda"
checkpoint_interval = 2000
