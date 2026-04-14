# DFlash Phase 2 Spec — Block Diffusion Head

**STATUS: DO NOT IMPLEMENT UNTIL PHASE 1 IS COMPLETE**

This document specifies the DFlash integration once MoR is stable.
Keep this as a reference. Do not begin implementation until:
- MoR trains stably for 2B tokens without loss spikes
- Routing diagnostics are healthy (dead_ratio < 5%, entropy non-collapsed)
- Val NLL ≤ vanilla baseline at equal FLOPs
- `return_intermediates=True` is tested and working

---

## Overview

DFlash adds a lightweight block diffusion model on top of the frozen MoR base.
The diffusion head generates multiple tokens in parallel by denoising masked blocks,
conditioned on MoR's recursion-step hidden states.

Key differences from original DFlash (Chen et al. Feb 2026):
- Original: conditions on hidden states from uniformly sampled *layers* of target
- Ours: conditions on hidden states from recursion *steps* of MoR target
- Original: 5-layer diffusion drafter
- Ours: start with 3-layer, ablate to 5
- Interface: `return_intermediates=True` exposes the conditioning signal

---

## Architecture

### diffusion_head.py

```python
class DFlashHead(nn.Module):
    """
    Block diffusion head for speculative decoding on top of frozen MoR base.
    
    Conditioned on MoR recursion-step hidden states via KV injection.
    Generates a block of tokens in parallel by denoising masked positions.
    
    Key design (from DFlash paper):
    - Target context features injected into EVERY draft layer's KV cache
    - This provides strong, consistent conditioning throughout draft model
    - Better than fusing features only at input (which dilutes with depth)
    
    MoR adaptation:
    - Context features = concatenation of Nr recursion-step hidden states
    - Projected to context_dim via lightweight projection layer
    - Same KV injection mechanism as DFlash original
    """
    def __init__(self, config: DFlashConfig):
        super().__init__()
        
        # Project MoR intermediates to context dim
        # Input: concatenation of Nr hidden states, each shape [B, T, C]
        # After mean-pooling each intermediate: [B, Nr * C]
        self.context_proj = nn.Linear(config.Nr * config.n_embd, config.context_dim)
        
        # Diffusion layers (bidirectional attention within each block)
        self.layers = nn.ModuleList([
            DiffusionLayer(config) for _ in range(config.n_draft_layers)
        ])
        
        # Shared with target model (frozen)
        self.lm_head = None  # set externally from MoR model
    
    def extract_context(self, intermediates: List[torch.Tensor]) -> torch.Tensor:
        """
        Build context feature from MoR recursion-step hidden states.
        
        intermediates[r]: [B, T_active_r, C] — active tokens at depth r
        
        Strategy: mean-pool each intermediate to [B, C], then concatenate.
        This handles variable T_active_r across recursion steps.
        """
        pooled = [h.mean(dim=1) for h in intermediates]  # list of [B, C]
        combined = torch.cat(pooled, dim=-1)              # [B, Nr * C]
        return self.context_proj(combined)                # [B, context_dim]
    
    def forward(
        self,
        masked_block: torch.Tensor,    # [B, block_size] masked token ids
        context: torch.Tensor,         # [B, context_dim] from extract_context
        n_steps: int = 1,              # diffusion denoising steps
    ) -> torch.Tensor:
        """
        Denoise a masked block conditioned on MoR context.
        
        Returns: [B, block_size, vocab_size] logits for each position
        """
        # Embed masked block
        x = self.target_embedding(masked_block)  # [B, block_size, C]
        
        # Inject context into each layer's KV cache
        # Context is treated as persistent KV entries prepended to sequence
        context_kv = context.unsqueeze(1)  # [B, 1, context_dim]
        
        for layer in self.layers:
            x = layer(x, context_kv=context_kv)
        
        logits = self.lm_head(x)  # [B, block_size, vocab_size]
        return logits
```

### Training Procedure

```python
def train_diffusion_head(
    mor_model: MoRTransformer,   # frozen
    diffusion_head: DFlashHead,
    train_dataloader: DataLoader,
    config: DFlashTrainConfig,
):
    """
    Train diffusion head on target model outputs.
    
    Steps:
    1. Run MoR forward pass with return_intermediates=True
    2. Extract context features from recursion-step hidden states
    3. Randomly sample anchor tokens, mask remaining positions in block
    4. Train diffusion head to denoise masked tokens
    5. Loss weighted by position (earlier positions in block weighted higher)
    
    DFlash training insight: condition on FROZEN target's hidden states,
    not on diffusion head's own representations. This prevents the
    dilution problem that limits EAGLE-3's depth scaling.
    """
    mor_model.eval()  # frozen
    diffusion_head.train()
    
    for batch in train_dataloader:
        x, y = batch
        
        with torch.no_grad():
            # Get MoR hidden states
            _, _, diag = mor_model(x, return_intermediates=True)
            intermediates = diag['intermediates']
        
        # Extract context features
        context = diffusion_head.extract_context(intermediates)  # [B, context_dim]
        
        # Sample anchor tokens and mask blocks
        # (follow DFlash random sampling strategy)
        masked_block, targets, positions = sample_masked_block(
            x, block_size=config.block_size
        )
        
        # Forward pass
        logits = diffusion_head(masked_block, context)
        
        # Position-weighted cross-entropy loss
        # Earlier positions weighted higher (errors propagate in speculative decoding)
        loss = position_weighted_ce(logits, targets, positions, gamma=config.loss_decay_gamma)
        
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
```

---

## Interface Contract (Phase 1 Must Implement)

The only Phase 1 obligation for DFlash compatibility:

```python
# In MoRTransformer.forward():
if return_intermediates:
    # intermediates[r] = hidden states of ACTIVE tokens after recursion step r
    # Shape: [B, T_active_r, C] where T_active_r <= T
    # T_active_r varies by recursion step (hierarchical filtering)
    diagnostics['intermediates'] = intermediates  # List[Tensor], length = Nr
```

This is already specced in model-spec.md. Verify in smoke test.

---

## DFlashConfig

```python
@dataclass  
class DFlashConfig:
    # From MoR base (must match)
    Nr: int = 2
    n_embd: int = 576
    vocab_size: int = 49152
    
    # Diffusion head
    n_draft_layers: int = 3      # start with 3, ablate to 5
    context_dim: int = 256       # projected context feature size
    block_size: int = 8          # tokens generated per diffusion step
    n_denoise_steps: int = 1     # single-step denoising (fastest)
    
    # Training
    loss_decay_gamma: float = 5.0  # exponential position weighting
    learning_rate: float = 6e-4
    n_epochs: int = 6
    max_seq_len: int = 2048
    n_anchor_positions: int = 512  # random anchors per sequence
```

---

## Expected Results

Based on DFlash paper (adapted for MoR conditioning):
- Acceptance length: target > 4.0 tokens per draft step
- Speedup vs. autoregressive: target > 2.5×
- Latency overhead vs. EAGLE-3: DFlash should be faster (parallel generation)

The key unknown: does conditioning on MoR recursion-step outputs (variable T_active)
work as well as conditioning on full-sequence layer outputs (fixed T)?
This is the primary research question for Phase 2.

Hypothesis: recursion-step outputs may be BETTER conditioning because they represent
the model's internal "confidence" hierarchy — tokens that survived multiple recursion
steps are the ones the model found most semantically rich. The diffusion head
conditioning on these high-information tokens may produce higher acceptance rates
than conditioning on all tokens equally.

This is genuinely novel and worth testing carefully.
