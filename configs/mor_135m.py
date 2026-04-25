"""MoR 135M configuration — primary experiment target."""

# Model architecture
block_size = 2048
vocab_size = 49152        # SmolLM tokenizer, matches MoR paper
n_layer = 32              # (32 - 2) = 30 middle layers; 30 / Nr=2 = 15 per recursion
n_head = 9
n_embd = 576
Nr = 2                    # Start with Nr=2 (safer at 135M per MoR paper)

# Routing
router_arch = "linear"
router_activation = "sigmoid"
aux_loss_coeff = 0.001
use_output_norm = True
output_norm_init = 0.1
use_attn_res = False
recursion_injection = "input_injection"  # Exp 4a: OpenMythos/Parcae input injection

# Training
batch_size = 4
gradient_accumulation_steps = 32   # effective batch = 128 (4*32=128, same as before)
learning_rate = 3e-4
max_iters = 10000                  # ~2B tokens at batch=128, block=2048
warmup_iters = 500
lr_decay_iters = 10000
min_lr = 3e-5
weight_decay = 0.1
grad_clip = 1.0
optimizer_type = "muon"            # "muon" or "adamw"

# Evaluation
eval_interval = 500
eval_iters = 100
log_interval = 50

# Device (override via CLI)
device = "mps"
compile_model = False              # torch.compile — test False first on MPS

# Checkpointing
out_dir = "out/mor_135m"
checkpoint_interval = 2000
