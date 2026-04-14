# Training Pipeline Spec — nanoMoR

This document specifies changes to train.py and the config files needed for MoR.

---

## Changes to train.py

Minimal changes from nanochat. The main additions are:

### 1. Routing diagnostics logging

After each eval step, extract and log diagnostics from the model forward pass:

```python
# In the training loop, after computing loss:
logits, loss, diagnostics = model(x, targets=y)

# Log routing health every eval_interval steps
if step % eval_interval == 0:
    entropy = diagnostics['routing_entropy']
    dead = diagnostics['dead_token_ratio']
    balance = diagnostics['expert_load_balance']
    aux = diagnostics['aux_loss']
    
    print(f"step {step}: val_loss={val_loss:.4f} | "
          f"routing_entropy={entropy:.4f} | "
          f"dead_ratio={dead:.4f} | "
          f"aux_loss={aux:.6f}")
    
    # Machine-parseable format for autoresearch
    print(f"ROUTING_DIAG: entropy={entropy:.4f} dead={dead:.4f} "
          f"balance={[f'{b:.2f}' for b in balance]}")
    
    # Final result always last
    if step == max_steps:
        print(f"FINAL_RESULT: {val_loss:.6f}")
```

### 2. Muon optimizer compatibility

The Muon optimizer from nanochat should work without modification.
However, the auxiliary router loss uses a separate parameter group
to prevent router gradients from flowing into the main model:

```python
# Separate param groups: main model vs router
router_params = list(model.transformer.routers.parameters())
router_param_ids = {id(p) for p in router_params}
main_params = [p for p in model.parameters() if id(p) not in router_param_ids]

# Muon for main params, Adam for router (router is small, Adam is fine)
optimizer = Muon(main_params, lr=learning_rate, ...)
router_optimizer = torch.optim.Adam(router_params, lr=learning_rate * 0.1)
```

Actually, verify whether gradient blocking in ExpertChoiceRouter
(using `.detach()` on router input) makes the separate optimizer unnecessary.
If the router input is detached, router gradients only come from aux_loss,
not from the main cross-entropy loss — the separate optimizer may not be needed.

### 3. Smoke test mode

```python
if args.smoke_test:
    # Run 100 steps, verify diagnostics are non-degenerate, exit
    for step in range(100):
        # ... normal training step ...
        pass
    
    # Verify routing health
    assert diagnostics['routing_entropy'] > 0.01, "Router entropy collapsed to zero"
    assert diagnostics['dead_token_ratio'] < 0.5, "Too many dead tokens"
    assert all(b > 0 for b in diagnostics['expert_load_balance']), "Some depths unused"
    
    # Verify return_intermediates works
    _, _, diag = model(x_test, return_intermediates=True)
    assert 'intermediates' in diag
    assert len(diag['intermediates']) == config.Nr
    for i, h in enumerate(diag['intermediates']):
        assert h.ndim == 3, f"Intermediate {i} should be [B, T_active, C]"
    
    print("SMOKE TEST PASSED")
    sys.exit(0)
```

---

## Config Files

### configs/mor_135m.py

```python
"""MoR 135M configuration — primary experiment target."""

# Model architecture
block_size = 2048
vocab_size = 49152        # SmolLM tokenizer, matches MoR paper
n_layer = 32             # (32 - 2) = 30 middle layers; 30 / Nr=2 = 15 per block
                          # For Nr=3: use n_layer=32 (30/3=10 per block) ✓
                          # Must satisfy: (n_layer - 2) % Nr == 0
n_head = 9
n_embd = 576
Nr = 2                   # Start with Nr=2 (safer at 135M per MoR paper)

# Routing
router_arch = "linear"
router_activation = "sigmoid"
aux_loss_coeff = 0.001
use_output_norm = True
output_norm_init = 0.1

# Training
batch_size = 16
gradient_accumulation_steps = 8    # effective batch = 128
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

# Data
dataset = "fineweb_edu"
data_dir = "data/fineweb_edu"

# Device (override via CLI)
device = "mps"
dtype = "bfloat16"
compile = False            # torch.compile — test with False first on MPS

# Checkpointing
out_dir = "out/mor_135m"
checkpoint_interval = 2000
```

### configs/mor_360m.py

```python
"""MoR 360M configuration — extended experiments on home machine."""

block_size = 2048
vocab_size = 49152
n_layer = 32             # (32-2)=30; 30/Nr=2=15 per block, or 30/Nr=3=10 per block
n_head = 15
n_embd = 960
Nr = 2

router_arch = "linear"
router_activation = "sigmoid"
aux_loss_coeff = 0.001
use_output_norm = True
output_norm_init = 0.1

batch_size = 32
gradient_accumulation_steps = 4
learning_rate = 3e-4
max_iters = 25000                  # ~5B tokens
warmup_iters = 1000
lr_decay_iters = 25000
min_lr = 3e-5
weight_decay = 0.1
grad_clip = 1.0
optimizer_type = "muon"

eval_interval = 1000
eval_iters = 200
log_interval = 100

dataset = "fineweb_edu"
data_dir = "data/fineweb_edu"

device = "cuda"
dtype = "bfloat16"
compile = True

out_dir = "out/mor_360m"
checkpoint_interval = 5000
```

### configs/vanilla_135m.py

```python
"""Vanilla transformer baseline — DO NOT MODIFY after first run."""

block_size = 2048
vocab_size = 49152
n_layer = 30
n_head = 9
n_embd = 576

batch_size = 16
gradient_accumulation_steps = 8
learning_rate = 3e-4
max_iters = 10000
warmup_iters = 500
lr_decay_iters = 10000
min_lr = 3e-5
weight_decay = 0.1
grad_clip = 1.0
optimizer_type = "muon"

eval_interval = 500
eval_iters = 100
log_interval = 50

dataset = "fineweb_edu"
data_dir = "data/fineweb_edu"

device = "mps"
dtype = "bfloat16"
compile = False

out_dir = "out/vanilla_135m"
checkpoint_interval = 2000
```

---

## Makefile Targets

```makefile
.PHONY: smoke train-mor train-vanilla eval research-env result

# Default config
CONFIG ?= configs/mor_135m.py
DEVICE ?= mps
SEED ?= 42
STEPS ?= 10000

smoke:
	python train.py --config $(CONFIG) --device $(DEVICE) \
	  --max-steps 100 --smoke-test --seed $(SEED)

train-mor:
	python train.py --config configs/mor_135m.py --device $(DEVICE) \
	  --max-steps $(STEPS) --seed $(SEED) \
	  2>&1 | tee /tmp/nanomor-experiment.log

train-vanilla:
	python train.py --config configs/vanilla_135m.py --device $(DEVICE) \
	  --max-steps $(STEPS) --seed $(SEED) \
	  2>&1 | tee /tmp/nanomor-vanilla.log

agent-run:
	python train.py --config $(CONFIG) --device $(DEVICE) \
	  --max-steps 2000 --agent-mode --seed $(SEED) \
	  2>&1 | tee /tmp/nanomor-experiment.log

result:
	@grep "FINAL_RESULT:" /tmp/nanomor-experiment.log | tail -1 | awk '{print $$2}'

routing:
	@grep "ROUTING_DIAG:" /tmp/nanomor-experiment.log | tail -5

status:
	@tail -20 /tmp/nanomor-experiment.log

multi-seed:
	for SEED in 42 1 7; do \
	  python train.py --config $(CONFIG) --device $(DEVICE) \
	    --max-steps 2000 --seed $$SEED \
	    2>&1 | tee /tmp/nanomor-seed$$SEED.log; \
	done
```

---

## Data Preparation

Follow nanochat's FineWeb-Edu data preparation exactly.
The data pipeline should not be modified — use it as-is.

Expected data directory structure:
```
data/fineweb_edu/
├── train.bin      # tokenized training data
└── val.bin        # tokenized validation data
```

For initial MacBook experiments, prepare a small subset:
- Target: ~2B tokens for meaningful training
- Val set: 10M tokens (fixed, never changes across experiments)

---

## Logging Convention

All experiments must output in this format for autoresearch compatibility:

```
step 0: train_loss=10.8341
step 50: train_loss=8.2134
...
step 500: val_loss=4.2341 | routing_entropy=0.6234 | dead_ratio=0.0123 | aux_loss=0.001234
ROUTING_DIAG: entropy=0.6234 dead=0.0123 balance=['1.00', '0.67', '0.33']
...
step 10000: val_loss=3.0912 | routing_entropy=0.3421 | dead_ratio=0.0034 | aux_loss=0.000123
ROUTING_DIAG: entropy=0.3421 dead=0.0034 balance=['1.00', '0.66', '0.34']
FINAL_RESULT: 3.091200
```

The `FINAL_RESULT:` line must always be the last line of output.
The value is validation NLL (lower is better).
