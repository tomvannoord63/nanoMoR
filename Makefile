.PHONY: smoke train-mor train-vanilla agent-run result routing status status-vanilla multi-seed \
       exp run-bg smoke-bg status-exp result-exp routing-exp ps kill-exp

# Defaults
CONFIG ?= configs/mor_135m.py
DEVICE ?= mps
SEED ?= 42
STEPS ?= 10000
EXP ?= experiment    # experiment name, used for log file: /tmp/nanomor-$(EXP).log
WANDB ?=             # set WANDB=1 to enable wandb logging (run name = EXP)

# Environment presets per device
# MPS: bfloat16, allow exceeding the hard memory ceiling (uses swap rather than crashing)
MPS_ENV = NANOCHAT_DTYPE=bfloat16 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 PYTHONUNBUFFERED=1
# CUDA (1080 Ti): float16 + GradScaler (no bfloat16 on Pascal)
CUDA_ENV = NANOCHAT_DTYPE=float16 PYTHONUNBUFFERED=1
# Select environment based on DEVICE
TRAIN_ENV = $(if $(filter cuda,$(DEVICE)),$(CUDA_ENV),$(MPS_ENV))
# Wandb flag: --wandb-run $(EXP) when WANDB=1
WANDB_FLAG = $(if $(WANDB),--wandb-run $(EXP),)
LOG = /tmp/nanomor-$(EXP).log

# ---- Experiment targets (use EXP= to name runs) ----

# Run experiment in foreground with logging
exp:
	$(TRAIN_ENV) uv run python train.py --config $(CONFIG) --device $(DEVICE) \
	  --max-steps $(STEPS) --seed $(SEED) $(WANDB_FLAG) \
	  2>&1 | tee $(LOG)

# Run experiment in background (returns immediately)
# After calling this, set up a Claude Code Monitor on $(LOG)
run-bg:
	@echo "=== Experiment: $(EXP) ==="
	@echo "Log: $(LOG)"
	@echo "Config: $(CONFIG) | Steps: $(STEPS) | Seed: $(SEED)"
	@$(TRAIN_ENV) uv run python train.py --config $(CONFIG) --device $(DEVICE) \
	  --max-steps $(STEPS) --seed $(SEED) $(WANDB_FLAG) \
	  > $(LOG) 2>&1 & echo "PID: $$!"
	@echo "=== Monitor with: tail -f $(LOG) | grep -E --line-buffered 'val_loss|FINAL_RESULT|Error|Traceback' ==="

# Run smoke test in background
smoke-bg:
	@echo "=== Smoke test: $(EXP) ==="
	@echo "Log: /tmp/nanomor-smoke-$(EXP).log"
	@$(TRAIN_ENV) uv run python train.py --config $(CONFIG) --device $(DEVICE) \
	  --max-steps 100 --smoke-test --seed $(SEED) $(WANDB_FLAG) \
	  > /tmp/nanomor-smoke-$(EXP).log 2>&1 & echo "PID: $$!"

# Check status of named experiment
status-exp:
	@tail -20 $(LOG)

# Get final result of named experiment
result-exp:
	@grep "FINAL_RESULT:" $(LOG) | tail -1

# Get routing diagnostics of named experiment
routing-exp:
	@grep "ROUTING_DIAG:" $(LOG) | tail -5

# Show running training processes
ps:
	@ps aux | grep "[t]rain.py" | awk '{print $$2, $$11, $$12, $$13, $$14, $$15}'

# Kill all running training processes
kill-exp:
	@pkill -f "train.py" && echo "Killed all training processes" || echo "No training processes found"

# ---- Legacy targets (backwards compatible) ----

smoke:
	$(TRAIN_ENV) uv run python train.py --config $(CONFIG) --device $(DEVICE) \
	  --max-steps 100 --smoke-test --seed $(SEED) $(WANDB_FLAG)

train-mor:
	$(TRAIN_ENV) uv run python train.py --config configs/mor_135m.py --device $(DEVICE) \
	  --max-steps $(STEPS) --seed $(SEED) $(WANDB_FLAG) \
	  2>&1 | tee /tmp/nanomor-experiment.log

train-vanilla:
	$(TRAIN_ENV) uv run python train.py --config configs/vanilla_135m.py --device $(DEVICE) \
	  --max-steps $(STEPS) --seed $(SEED) $(WANDB_FLAG) \
	  2>&1 | tee /tmp/nanomor-vanilla.log

agent-run:
	$(TRAIN_ENV) uv run python train.py --config $(CONFIG) --device $(DEVICE) \
	  --max-steps 2000 --agent-mode --seed $(SEED) $(WANDB_FLAG) \
	  2>&1 | tee /tmp/nanomor-experiment.log

result:
	@grep "FINAL_RESULT:" /tmp/nanomor-experiment.log | tail -1 | awk '{print $$2}'

routing:
	@grep "ROUTING_DIAG:" /tmp/nanomor-experiment.log | tail -5

status:
	@tail -20 /tmp/nanomor-experiment.log

status-vanilla:
	@tail -20 /tmp/nanomor-vanilla.log

multi-seed:
	for SEED in 42 1 7; do \
	  $(TRAIN_ENV) uv run python train.py --config $(CONFIG) --device $(DEVICE) \
	    --max-steps 2000 --seed $$SEED \
	    2>&1 | tee /tmp/nanomor-seed$$SEED.log; \
	done
