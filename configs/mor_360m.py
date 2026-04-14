"""MoR 360M configuration — extended experiments on home machine."""

# Model architecture
block_size = 2048
vocab_size = 49152
n_layer = 32              # (32-2)=30; 30/Nr=2=15 per recursion, 30/Nr=3=10
n_head = 15
n_embd = 960
Nr = 2

# Routing
router_arch = "linear"
router_activation = "sigmoid"
aux_loss_coeff = 0.001
use_output_norm = True
output_norm_init = 0.1

# Training
batch_size = 32
gradient_accumulation_steps = 4    # effective batch = 128
learning_rate = 3e-4
max_iters = 25000                  # ~5B tokens
warmup_iters = 1000
lr_decay_iters = 25000
min_lr = 3e-5
weight_decay = 0.1
grad_clip = 1.0
optimizer_type = "muon"

# Evaluation
eval_interval = 1000
eval_iters = 200
log_interval = 100

# Device (override via CLI)
device = "cuda"
compile_model = True

# Checkpointing
out_dir = "out/mor_360m"
checkpoint_interval = 5000
