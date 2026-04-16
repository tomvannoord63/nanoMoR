"""Vanilla transformer baseline — DO NOT MODIFY after first run."""

# Model architecture
block_size = 2048
vocab_size = 49152
n_layer = 30
n_head = 9
n_embd = 576

# Training
batch_size = 4
gradient_accumulation_steps = 32   # effective batch = 128 (4*32=128, same as before)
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

# Device (override via CLI)
device = "mps"
compile_model = False

# Checkpointing
out_dir = "out/vanilla_135m"
checkpoint_interval = 2000
