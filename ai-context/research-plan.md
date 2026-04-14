# Research Plan — nanoMoR

## Goal

Build a small, readable implementation of Mixture-of-Recursions (MoR) on top of the
nanochat codebase. Validate that expert-choice routing with Middle-Cycle parameter sharing
can match or exceed a vanilla transformer at equal FLOPs, at GPT-2 scale (~135-360M parameters).
Then add a DFlash-style block diffusion head as a second phase.

This is a pet project in the spirit of nanoGPT — the point is learning through implementation,
not publishing. Novel combinations are welcome; we don't expect to beat frontier models.

---

## Prior Art Summary

### MoR (Mixture-of-Recursions) — Bae et al. 2025
- Recursive Transformer + adaptive per-token recursion depth via routing
- Key findings at our scale:
  - Middle-Cycle parameter sharing consistently best
  - Expert-choice routing + auxiliary loss beats token-choice
  - Nr=2 safer than Nr=3 at 135M (recursive capacity bottleneck)
  - OutputNorm + small init prevents PostNorm gradient explosion
  - Recursion-wise KV caching preferred over recursive KV sharing for expert-choice
  - Dead token ratio < 5% with auxiliary loss + linear router + sigmoid activation
  - MoR underperforms vanilla at 135M at low compute; matches/beats at 360M+
- Code: https://github.com/raymin0223/mixture_of_recursions

### nanochat — Karpathy 2025
- Full pipeline: tokenization → pretraining → SFT → GRPO → web UI
- GPT-2-grade in <$100 on 8xH100 in 4 hours
- Uses Muon optimizer, alternating banded attention, FineWeb-Edu
- Code: https://github.com/karpathy/nanochat

### autoresearch — Karpathy March 2026
- Autonomous ML experimentation: propose → train → evaluate → keep/discard → repeat
- 700 experiments in 2 days, 20 real optimizations found
- Our loop is inspired by this but uses longer eval windows than the 5-min default

### DFlash — Chen et al. Feb 2026
- Block diffusion model for speculative decoding
- 5-layer diffusion drafter conditioned on target model hidden states via KV injection
- 6x speedup over autoregressive baseline, 2.5x over EAGLE-3
- Key insight: condition on hidden states from multiple depths of target model
- For MoR: conditioning on recursion-step outputs rather than layer outputs
- Code: https://github.com/zlab-ucsd/dflash

### WeLM (Weixin LM) — Jan 2026
- Loss-free balance routing + sigmoid gates + shared expert
- Shared expert = always-active pathway alongside sparse routing
- We are NOT implementing shared expert in Phase 1 (deferred experiment)

---

## Phase 1: MoR Implementation and Validation

### Architecture Decisions (Fixed)

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Parameter sharing | Middle-Cycle | Consistently best in MoR ablations |
| Routing type | Expert-choice | Better load balance, cleaner routing signal |
| Router architecture | Linear | Best per MoR ablations (not MLP) |
| Router activation | Sigmoid | Best per MoR ablations (not tanh) |
| Auxiliary loss type | BCELoss on main router | Better than separate auxiliary router |
| KV caching | Recursion-wise | Preferred with expert-choice routing |
| Stability | OutputNorm + small init | Prevents PostNorm gradient explosion |
| Optimizer | Muon | nanochat speedrun default |
| Tokenizer | 49k vocab (SmolLM) | Matches MoR paper, future checkpoint compat |
| Starting Nr | 2 | Safer at 135M per MoR paper |
| Shared expert | No (deferred) | Keep Phase 1 simple |
| LoRA per loop | No (deferred) | Only useful for uptraining |

### Architecture Decisions (Open — for autoresearch)

| Decision | Search Space | Notes |
|----------|-------------|-------|
| Nr | {2, 3} | Start with 2, test 3 |
| aux_loss_coeff | {0.0001, 0.001, 0.01} | Too high destabilizes |
| capacity_factor_schedule | {fixed, warmup} | Warmup = start at 1.0, tighten |
| Muon vs AdamW | both | Does Muon interact well with aux loss? |
| n_layer | {30, 32} | Must be divisible by Nr |

### Validation Criteria (Phase 1 Complete When...)

1. MoR 135M trains stably for 2B tokens without loss spikes
2. Routing diagnostics are healthy throughout:
   - dead_token_ratio < 5%
   - routing_entropy intermediate and decreasing (not collapsed, not random)
   - expert_load_balance approximately follows target ratios
3. Val NLL ≤ vanilla baseline at equal FLOPs (not just equal steps)
4. At least one autoresearch discovery that improves on the initial config

---

## Phase 2: DFlash Head (Do Not Start Until Phase 1 Complete)

### Plan
- Freeze MoR base model weights
- Train 5-layer block diffusion head from scratch
- Conditioning: inject MoR recursion-step hidden states into diffusion head KV cache
  - Sample uniformly from [r1_hidden, r2_hidden, ..., rNr_hidden]
  - Use `return_intermediates=True` flag from Phase 1
- Training data: generate from frozen MoR base, train drafter to match
- Target: meaningful acceptance length improvement over autoregressive baseline

### Interface Contract
```python
# MoR forward pass with intermediates
output, intermediates = model(x, return_intermediates=True)
# intermediates[i].shape = [B, T_active_i, C]

# DFlash uses these as conditioning:
# 1. Concatenate intermediates, project to context_dim
# 2. Inject as persistent KV into each diffusion layer
# 3. Train diffusion head to denoise masked token blocks
```

### Open Questions for Phase 2
- Does conditioning on recursion-step outputs (MoR) vs. layer outputs (DFlash original)
  change the acceptance rate profile?
- Is there a meaningful interaction between Nr and diffusion head quality?
  (Hypothesis: higher Nr → richer intermediate representations → better conditioning)
- Can the diffusion head block size be tied to Nr in a principled way?

---

## Deferred Experiments (Phase 3+)

These are interesting but explicitly out of scope for now:

**Shared expert**: Add always-active pathway alongside sparse routing. WeLM showed this
helps generalization. Interesting interaction with routing entropy.

**LoRA per recursion loop**: Relaxed Recursive Transformer showed this helps for uptraining
from dense checkpoints. Not needed for training from scratch.

**Recursion depth as inference dial**: Train with a range of capacity factors so Nr can be
adjusted at inference time. Requires either token-choice routing or a more flexible
expert-choice design. Directly relevant to robotics planning horizon control.

**Robotics integration**: Use MoR base + DFlash head as controller-planner backbone.
Recursion depth = planning horizon. Shared latent space with UseLeSs controller.
This is the long-term motivating application but requires Phase 1+2 to be solid first.

---

## Hardware and Compute Budget

### Development (MacBook, 36GB unified memory)
- Model size: 135M parameters max
- Batch size: 8-16 with gradient accumulation
- Training tokens per run: 0.5-2B (smoke tests: 100M)
- Expected throughput: ~15-25k tokens/sec on MPS
- Primary use: architecture validation, autoresearch loop, routing diagnostics

### Extended runs (Home machine, 22GB VRAM + 32GB RAM)
- Model size: up to 360M parameters
- Batch size: 32-64 with gradient accumulation
- Training tokens per run: 2-10B
- Expected throughput: ~40-80k tokens/sec
- Use: multi-seed validation, scaling experiments

### Cloud (when needed)
- Only after MacBook experiments identify a promising configuration
- Target: reproduce MoR paper's 16.5e18 FLOPs budget at 360M scale
- Do not spin up cloud before Phase 1 is validated locally

---

## Open Questions

1. Does Muon optimizer interact well with the auxiliary router loss?
   MoR paper used AdamW; nanochat uses Muon. Unknown interaction.

2. Is the 135M recursive capacity bottleneck fixable with larger n_embd at same n_layer?
   (Same parameter count, different shape)

3. How sensitive is routing health to learning rate? The MoR paper found sigmoid + linear
   router to be robust, but didn't ablate learning rate interaction with aux loss.

4. Can autoresearch discover the OutputNorm init scale from scratch, or does it need to be
   seeded as a fixed hyperparameter?

5. For the DFlash phase: does sampling all Nr recursion steps for conditioning
   outperform sampling just the final recursion step?
