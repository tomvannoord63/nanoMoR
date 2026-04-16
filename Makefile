.PHONY: smoke train-mor train-vanilla agent-run result routing status status-vanilla multi-seed

# Defaults
CONFIG ?= configs/mor_135m.py
DEVICE ?= mps
SEED ?= 42
STEPS ?= 10000

# MPS memory: allow exceeding the hard ceiling (uses swap rather than crashing)
# Safe to remove on machines with plenty of headroom.
MPS_ENV = NANOCHAT_DTYPE=bfloat16 PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0 PYTHONUNBUFFERED=1

smoke:
	$(MPS_ENV) uv run python train.py --config $(CONFIG) --device $(DEVICE) \
	  --max-steps 100 --smoke-test --seed $(SEED)

train-mor:
	$(MPS_ENV) uv run python train.py --config configs/mor_135m.py --device $(DEVICE) \
	  --max-steps $(STEPS) --seed $(SEED) \
	  2>&1 | tee /tmp/nanomor-experiment.log

train-vanilla:
	$(MPS_ENV) uv run python train.py --config configs/vanilla_135m.py --device $(DEVICE) \
	  --max-steps $(STEPS) --seed $(SEED) \
	  2>&1 | tee /tmp/nanomor-vanilla.log

agent-run:
	$(MPS_ENV) uv run python train.py --config $(CONFIG) --device $(DEVICE) \
	  --max-steps 2000 --agent-mode --seed $(SEED) \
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
	  $(MPS_ENV) uv run python train.py --config $(CONFIG) --device $(DEVICE) \
	    --max-steps 2000 --seed $$SEED \
	    2>&1 | tee /tmp/nanomor-seed$$SEED.log; \
	done
