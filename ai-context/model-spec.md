# model.py — MoR Architecture Implementation Spec

This document specifies exactly what to implement in model.py.
Build this as a clean addition to the nanochat model file, keeping
the vanilla GPT class intact as model_vanilla.py.

---

## Design Principles

**Simplified nanochat base.** The MoR model reuses nanochat's proven building blocks
(RoPE, parameterless RMSNorm, QK-norm, relu² MLP, dtype-casting Linear, flash attention)
but strips out nanochat-specific extras that complicate recursion or add confounds:

| Kept from nanochat | Dropped from nanochat | Reason dropped |
|---|---|---|
| RoPE (rotary embeddings) | Value embeddings (ResFormer) | Layer-indexed, breaks with shared recursion block |
| Parameterless `F.rms_norm` | Per-layer scalars (`resid_lambdas`, `x0_lambdas`) | Per-layer, needs rethinking for shared layers |
| QK-norm with 1.2 sharpening | Smear (bigram mixing) | Extra confound for MoR experiments |
| `relu²` MLP activation | Backout (mid-layer subtraction) | Extra confound, interacts with recursion depth |
| dtype-casting `Linear` class | Sliding window attention pattern | Per-layer pattern doesn't map to recursion |
| Logit softcapping (softcap=15) | GQA (n_kv_head != n_head) | Simplicity; add later if needed |
| Flash attention (SDPA fallback) | | |

**Untied embed/unembed weights.** Nanochat unties them and found it works better.
We match this for fair comparison against the vanilla baseline. Configurable via
`tie_weights` in `MoRConfig` (default: `False`).

**bf16 on MPS confirmed.** PyTorch 2.9.1 supports bf16 on Apple Silicon MPS for all
required ops (matmul, rms_norm, SDPA, topk, scatter, BCE, backward). Set
`NANOCHAT_DTYPE=bfloat16` env var to override nanochat's default fp32-on-MPS detection.

---

## File Structure

```python
# model.py

# 1. Imports (torch, nanochat.common, nanochat.flash_attention)
# 2. Reused from nanochat: norm(), Linear, apply_rotary_emb()
# 3. MoRConfig             — dataclass
# 4. OutputNorm             — scalar gate for attention stability
# 5. MoRAttention           — causal self-attention with RoPE + QK-norm (simplified)
# 6. MLP                    — relu² feed-forward (same as nanochat)
# 7. MoRBlock               — attention + FFN, used for all layers (first, recursion, last)
# 8. ExpertChoiceRouter     — lightweight linear router
# 9. MoRTransformer         — full model class
# 10. Diagnostic helpers    — routing entropy, dead token ratio
```

---

## MoRConfig

```python
@dataclass
class MoRConfig:
    # Dimensions
    block_size: int = 2048
    vocab_size: int = 49152
    n_layer: int = 32          # total unrolled depth (must satisfy: (n_layer - 2) % Nr == 0)
    n_head: int = 9
    n_embd: int = 576

    # MoR-specific
    Nr: int = 2                # number of recursion steps
    router_arch: str = "linear"           # "linear" or "mlp"
    router_activation: str = "sigmoid"    # "sigmoid" or "tanh"
    aux_loss_coeff: float = 0.001         # coefficient for auxiliary BCE loss
    use_output_norm: bool = True          # OutputNorm on attention output
    output_norm_init: float = 0.1         # small init for stability

    # Standard
    dropout: float = 0.0
    tie_weights: bool = False  # untied by default (matches nanochat)

    # Derived
    @property
    def n_recursion_layers(self) -> int:
        """Number of layers in the shared recursion block."""
        return (self.n_layer - 2) // self.Nr

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head
```

---

## Reused from nanochat (import or copy)

```python
# Parameterless RMSNorm — from nanochat/gpt.py
def norm(x):
    return F.rms_norm(x, (x.size(-1),))

# dtype-casting Linear — from nanochat/gpt.py
class Linear(nn.Linear):
    """nn.Linear that casts weights to match input dtype in forward."""
    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))

# RoPE application — from nanochat/gpt.py
def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4  # (B, T, H, D)
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)
```

---

## OutputNorm

Critical for training stability with recursive models.
Apply to attention output with small weight initialization.

```python
class OutputNorm(nn.Module):
    """
    Scalar gate applied to attention output before residual addition.
    Initialized near zero to stabilize early training in recursive models.

    Prevents the gradient explosion documented in MoR paper (Section 3):
    PostNorm causes residual norm to reach small values → abnormal gradient
    amplification in subsequent RMSNorm backward pass → training collapse.

    Usage: apply to attention output, NOT to FFN output.
    """
    def __init__(self, n_embd: int, init_weight: float = 0.1):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n_embd) * init_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight
```

---

## MoRAttention

Simplified attention for MoR. Key differences from nanochat's CausalSelfAttention:
- No value embeddings, no sliding windows, no ve_gate
- Accepts position indices for correct RoPE on token subsets
- Uses nanochat's flash attention wrapper (SDPA fallback on MPS)

```python
class MoRAttention(nn.Module):
    """
    Causal self-attention with RoPE and QK-norm.

    Simplified from nanochat: no GQA, no value embeddings, no sliding windows.
    Supports attention over token subsets via position_ids for correct RoPE.
    """
    def __init__(self, config: MoRConfig):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.head_dim
        self.c_q = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_v = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_proj = Linear(self.n_embd, self.n_embd, bias=False)

    def forward(
        self,
        x: torch.Tensor,            # [B, T, C]
        cos: torch.Tensor,          # precomputed RoPE cos
        sin: torch.Tensor,          # precomputed RoPE sin
        position_ids: torch.Tensor, # [B, T] original sequence positions
    ) -> torch.Tensor:
        """
        Forward pass. position_ids indexes into cos/sin for correct RoPE
        when attending over a subset of tokens (non-contiguous positions).

        For full-sequence layers (first/last), position_ids = arange(T).
        For recursion layers, position_ids = original positions of active tokens.
        """
        B, T, C = x.size()

        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_head, self.head_dim)

        # RoPE: index into precomputed cos/sin by position_ids
        # cos, sin are [1, max_seq_len, 1, head_dim//2] from precompute
        # position_ids is [B, T] → gather to [B, T, 1, head_dim//2]
        cos_pos = cos[:, :, :, :].squeeze(0).squeeze(1)  # [max_seq_len, head_dim//2]
        sin_pos = sin[:, :, :, :].squeeze(0).squeeze(1)  # [max_seq_len, head_dim//2]
        # Gather by position_ids: [B, T] → index into [max_seq_len, D] → [B, T, 1, D]
        cos_sel = cos_pos[position_ids].unsqueeze(2)  # [B, T, 1, head_dim//2]
        sin_sel = sin_pos[position_ids].unsqueeze(2)  # [B, T, 1, head_dim//2]

        q = apply_rotary_emb(q, cos_sel, sin_sel)
        k = apply_rotary_emb(k, cos_sel, sin_sel)

        # QK-norm with sharpening (from nanochat)
        q, k = norm(q), norm(k)
        q = q * 1.2
        k = k * 1.2

        # Attention via SDPA (causal, full context within the active set)
        # Transpose to (B, H, T, D) for SDPA
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # IMPORTANT: For recursion layers, T is the number of active tokens,
        # and causal masking must respect ORIGINAL positions, not packed indices.
        # We build an explicit causal mask from position_ids.
        if T > 1:
            # position_ids: [B, T] — build mask where pos[i] >= pos[j]
            # Use first batch element (positions are identical across batch
            # because expert-choice selects the same k per batch element)
            pos = position_ids[0]  # [T]
            causal_mask = pos.unsqueeze(0) >= pos.unsqueeze(1)  # [T, T]
            # SDPA expects [B, 1, T, T] or broadcastable
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=causal_mask.unsqueeze(0).unsqueeze(0))
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)

        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        y = self.c_proj(y)
        return y
```

### Critical: RoPE and Causal Masking for Active Token Subsets

When the router selects a subset of tokens at recursion step r, the active tokens
have non-contiguous original positions (e.g., [0, 3, 7, 12, ...]). Two things
must be handled correctly:

1. **RoPE must use original positions.** If active token at packed index 0 has
   original position 3, it must get the RoPE embedding for position 3, not
   position 0. This is handled by `position_ids` indexing into the precomputed
   `cos`/`sin` buffers.

2. **Causal mask must respect original positions.** Token at original position 7
   can attend to token at original position 3 (earlier), but not position 12
   (later). Using `is_causal=True` on the packed tensor would be wrong because
   packed index order may not match original position order. We build an explicit
   boolean mask from `position_ids`.

   Note: With expert-choice top-k, the selected indices from `topk()` are returned
   in descending score order, NOT in position order. We must sort by position before
   packing to ensure the causal mask is correct, OR use the explicit mask approach
   (which handles any order). We use the explicit mask for correctness and simplicity.

---

## MLP

```python
class MLP(nn.Module):
    """Feed-forward with relu² activation (matches nanochat)."""
    def __init__(self, config: MoRConfig):
        super().__init__()
        self.c_fc = Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.relu(x).square()
        x = self.c_proj(x)
        return x
```

---

## MoRBlock

A single transformer layer used for ALL positions in the architecture:
first layer (unique), recursion layers (shared weights), last layer (unique).
Same class, different instances.

```python
class MoRBlock(nn.Module):
    """
    Transformer layer: pre-norm attention + OutputNorm gate + pre-norm FFN.

    Used for:
    - first_layer (unique weights, processes full sequence)
    - recursion_block (shared weights, processes active token subsets)
    - last_layer (unique weights, processes full sequence)
    """
    def __init__(self, config: MoRConfig):
        super().__init__()
        self.attn = MoRAttention(config)
        self.mlp = MLP(config)

        if config.use_output_norm:
            self.output_norm = OutputNorm(config.n_embd, config.output_norm_init)
        else:
            self.output_norm = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,            # [B, T, C]
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,  # [B, T] original sequence positions
    ) -> torch.Tensor:
        # Pre-norm attention with OutputNorm gate
        attn_out = self.attn(norm(x), cos, sin, position_ids)
        x = x + self.output_norm(attn_out)

        # Pre-norm FFN
        x = x + self.mlp(norm(x))

        return x
```

---

## ExpertChoiceRouter

```python
class ExpertChoiceRouter(nn.Module):
    """
    Expert-choice router for MoR. At each recursion step, selects top-k tokens
    to continue to the next recursion block.

    Key design choices (from MoR ablations):
    - Linear architecture (not MLP) — best performance
    - Sigmoid activation (not softmax/tanh) — best performance
    - Auxiliary BCE loss on main router (not separate auxiliary router)
    - Hierarchical filtering: only tokens selected at step r can be selected at r+1

    Gradient blocking:
    Router input is detached from the main computation graph. The router is trained
    ONLY by the auxiliary BCE loss, not by the main cross-entropy loss. This prevents
    the router from interfering with representation learning.
    """
    def __init__(self, config: MoRConfig):
        super().__init__()
        self.router = Linear(config.n_embd, 1, bias=False)
        self.activation = nn.Sigmoid()
        self.aux_loss_coeff = config.aux_loss_coeff

    def forward(
        self,
        x: torch.Tensor,           # [B, T_active, C] — currently active tokens
        recursion_step: int,        # r in {0, ..., Nr-1}
        Nr: int,                    # total recursion steps
        training: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Select top-k tokens for next recursion step.

        Capacity factor: step r keeps fraction (Nr - r) / Nr of tokens.
        Example Nr=3: step 0 keeps 3/3=100%, step 1 keeps 2/3, step 2 keeps 1/3.

        Returns:
            scores:    [B, T_active] router scores (sigmoid output)
            keep_mask: [B, T_active] bool, True for tokens continuing
            aux_loss:  scalar auxiliary BCE loss (None if not training)
        """
        # Compute router scores
        # Detach from main computation graph — auxiliary loss trains router separately
        scores = self.activation(self.router(x.detach()).squeeze(-1))  # [B, T_active]

        # Determine capacity: fraction of tokens to keep
        T_active = x.shape[1]
        capacity = (Nr - recursion_step) / Nr
        k = max(1, int(T_active * capacity))

        # Select top-k tokens (expert-choice)
        _, top_indices = scores.topk(k, dim=-1)  # [B, k]
        keep_mask = torch.zeros_like(scores, dtype=torch.bool)
        keep_mask.scatter_(-1, top_indices, True)  # [B, T_active]

        # Auxiliary BCE loss: train router to output 1.0 for selected, 0.0 for others
        aux_loss = None
        if training and self.aux_loss_coeff > 0:
            targets = keep_mask.float()
            # Cast scores to float32 for BCE numerical stability
            aux_loss = F.binary_cross_entropy(scores.float(), targets) * self.aux_loss_coeff

        return scores, keep_mask, aux_loss
```

---

## MoRTransformer

```python
class MoRTransformer(nn.Module):
    """
    Mixture-of-Recursions Transformer.

    Architecture (Middle-Cycle strategy):
        Embedding + norm
        → first_layer (unique weights, full sequence)
        → [recursion_block with routing] × Nr  (shared weights)
        → last_layer (unique weights, full sequence)
        → LM Head with logit softcapping

    At each recursion step:
    1. Router selects top-k tokens to continue
    2. Selected tokens pass through recursion_block
    3. Unselected tokens carry forward their current hidden state (early exit)
    4. Hidden states merged back to full sequence
    """
    def __init__(self, config: MoRConfig):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),
            drop = nn.Dropout(config.dropout),
            # Unique first layer (Layer 0)
            first_layer = MoRBlock(config),
            # Shared recursion block (applied Nr times with same weights)
            recursion_block = MoRBlock(config),
            # Per-recursion-step routers (NOT shared — each step has its own router)
            routers = nn.ModuleList([
                ExpertChoiceRouter(config) for _ in range(config.Nr)
            ]),
            # Unique last layer (Layer L-1)
            last_layer = MoRBlock(config),
        ))
        self.lm_head = Linear(config.n_embd, config.vocab_size, bias=False)

        # Optional weight tying
        if config.tie_weights:
            self.transformer.wte.weight = self.lm_head.weight

        # Precompute rotary embeddings (same approach as nanochat)
        self.rotary_seq_len = config.block_size * 10  # over-allocate
        head_dim = config.head_dim
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=100000):
        """Same as nanochat: precompute cos/sin for RoPE."""
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        # Shape: [1, seq_len, 1, head_dim//2] for broadcasting
        cos = cos[None, :, None, :]
        sin = sin[None, :, None, :]
        return cos, sin

    @torch.no_grad()
    def init_weights(self):
        """
        Initialize weights following nanochat conventions.

        Embedding:   normal, std=0.8
        LM head:     normal, std=0.001
        Attn Q/K/V:  uniform, std=1/sqrt(n_embd)
        Attn proj:   zeros (residual init)
        MLP c_fc:    uniform, std=0.4/sqrt(n_embd)
        MLP c_proj:  zeros (residual init)
        OutputNorm:  constant (config.output_norm_init)
        Router:      uniform, std=1/sqrt(n_embd)
        """
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5

        # Embedding and unembedding
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.8)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)

        # Initialize all MoRBlocks (first_layer, recursion_block, last_layer)
        for block in [self.transformer.first_layer,
                      self.transformer.recursion_block,
                      self.transformer.last_layer]:
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            torch.nn.init.zeros_(block.attn.c_proj.weight)
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -s * 0.4, s * 0.4)
            torch.nn.init.zeros_(block.mlp.c_proj.weight)

        # Router weights
        for router in self.transformer.routers:
            torch.nn.init.uniform_(router.router.weight, -s, s)

    def forward(
        self,
        idx: torch.Tensor,              # [B, T] token indices
        targets: Optional[torch.Tensor] = None,  # [B, T] for loss computation
        return_intermediates: bool = False,       # expose recursion-step hidden states
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], dict]:
        """
        Forward pass.

        Returns:
            logits:        [B, T, vocab_size]
            loss:          scalar (None if targets not provided)
            diagnostics:   dict with routing metrics and optionally intermediates
                {
                    'aux_loss': scalar,
                    'routing_entropy': float,
                    'dead_token_ratio': float,
                    'expert_load_balance': List[float],
                    'intermediates': List[Tensor],  # only if return_intermediates
                }
        """
        B, T = idx.shape
        device = idx.device

        # --- Embedding + norm (matches nanochat) ---
        x = self.transformer.wte(idx)
        x = norm(x)
        x = self.transformer.drop(x)

        # --- Full-sequence position ids for first/last layers ---
        full_position_ids = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)

        # --- Unique first layer (full sequence) ---
        x = self.transformer.first_layer(x, self.cos, self.sin, full_position_ids)

        # --- Recursive middle layers ---
        # active_mask: [B, T] bool — which positions are still being processed
        active_mask = torch.ones(B, T, dtype=torch.bool, device=device)
        # position_tracker: [B, T] int — original sequence positions (for RoPE + causal mask)
        # Initially just arange(T), updated as tokens are filtered
        position_tracker = full_position_ids.clone()

        total_aux_loss = 0.0
        all_scores = []          # for entropy computation
        depth_fractions = []     # expert_load_balance
        intermediates = []       # for DFlash (return_intermediates=True)

        for r in range(self.config.Nr):
            # --- Gather active tokens ---
            # active_mask is [B, T] bool with exactly T_active True entries per row
            T_active = active_mask[0].sum().item()  # same count across batch (expert-choice)

            # Get indices of active positions (same for all batch elements)
            active_indices = active_mask[0].nonzero(as_tuple=True)[0]  # [T_active]

            # Gather active hidden states: [B, T_active, C]
            x_active = x[:, active_indices, :]

            # Get original positions for active tokens: [B, T_active]
            active_positions = position_tracker[:, active_indices]

            # --- Router: select tokens for next step ---
            # (routing happens BEFORE the recursion block processes tokens)
            scores, keep_mask, aux_loss = self.transformer.routers[r](
                x_active, recursion_step=r, Nr=self.config.Nr,
                training=self.training,
            )

            # --- Apply recursion block to ALL currently active tokens ---
            x_active = self.transformer.recursion_block(
                x_active, self.cos, self.sin, active_positions
            )

            # --- Scatter updated hidden states back to full sequence ---
            x[:, active_indices, :] = x_active

            # --- Update active mask for next recursion step ---
            # keep_mask is [B, T_active] bool — which of the active tokens continue
            # Map keep_mask back to full sequence positions
            new_active_mask = torch.zeros_like(active_mask)
            # keep_mask applies to active_indices positions
            # Use first batch element (same selection across batch with expert-choice)
            kept_local_indices = keep_mask[0].nonzero(as_tuple=True)[0]  # indices within active subset
            kept_global_indices = active_indices[kept_local_indices]      # map to full sequence
            new_active_mask[:, kept_global_indices] = True
            active_mask = new_active_mask

            # --- Collect diagnostics ---
            if aux_loss is not None:
                total_aux_loss = total_aux_loss + aux_loss
            all_scores.append(scores.detach())
            depth_fractions.append(T_active / T)

            # --- Collect intermediates for DFlash ---
            if return_intermediates:
                intermediates.append(x_active.detach())

        # --- Unique last layer (all tokens, full sequence) ---
        x = self.transformer.last_layer(x, self.cos, self.sin, full_position_ids)
        x = norm(x)

        # --- LM Head with logit softcapping ---
        softcap = 15
        logits = self.lm_head(x)
        logits = logits.float()
        logits = softcap * torch.tanh(logits / softcap)

        # --- Loss ---
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
            # Add auxiliary routing loss
            if isinstance(total_aux_loss, torch.Tensor):
                loss = loss + total_aux_loss

        # --- Routing diagnostics ---
        entropy = _compute_routing_entropy(all_scores)
        dead_ratio = _compute_dead_token_ratio(all_scores, B, T)

        diagnostics = {
            'aux_loss': total_aux_loss.item() if isinstance(total_aux_loss, torch.Tensor) else 0.0,
            'routing_entropy': entropy,
            'dead_token_ratio': dead_ratio,
            'expert_load_balance': depth_fractions,
        }
        if return_intermediates:
            diagnostics['intermediates'] = intermediates

        return logits, loss, diagnostics
```

---

## Diagnostic Helper Functions

```python
def _compute_routing_entropy(all_scores: List[torch.Tensor]) -> float:
    """
    Compute average entropy of router score distributions across recursion steps.

    Healthy routing: entropy is intermediate (not 0, not max) and decreases over training.
    - Near 0: routing collapsed (all tokens same score)
    - Near max: routing is random
    - Target: ~0.3-0.7 of max entropy, decreasing toward lower values over training
    """
    entropies = []
    for scores in all_scores:
        # scores: [B, T_active], sigmoid outputs treated as Bernoulli probabilities
        p = scores.float().clamp(1e-6, 1 - 1e-6)
        h = -(p * p.log() + (1-p) * (1-p).log())
        entropies.append(h.mean().item())
    return float(sum(entropies) / len(entropies)) if entropies else 0.0


def _compute_dead_token_ratio(
    all_scores: List[torch.Tensor],
    B: int,
    T: int,
) -> float:
    """
    Fraction of sequence positions never selected at the final recursion step.

    Target: < 0.05 (< 5%)
    High values indicate positional bias: router always ignores same positions.
    """
    if not all_scores:
        return 0.0
    final_scores = all_scores[-1]  # [B, T_final_active]
    dead = (final_scores < 0.5).float().mean().item()
    return dead
```

---

## Implementation Notes

### Active Token Indexing Strategy

Expert-choice with fixed capacity factor guarantees exactly `k` tokens are selected
per batch element at each recursion step. This avoids ragged tensors entirely.

The indexing pattern at each recursion step:
1. **Gather**: `x_active = x[:, active_indices, :]` — extract active tokens
2. **Process**: run through recursion_block with correct position_ids
3. **Scatter**: `x[:, active_indices, :] = x_active` — write back to full tensor
4. **Filter**: router's keep_mask selects subset for next step

`active_indices` is the same across all batch elements (expert-choice selects the
same positions), so we use `active_indices = active_mask[0].nonzero()` and broadcast.

### RoPE and Causal Masking for Token Subsets

The two correctness-critical details for recursion layers:

1. **RoPE indexing**: `position_ids[b, i]` gives the original sequence position of
   the i-th active token in batch element b. We index into the precomputed cos/sin
   buffers with these positions, not with packed indices.

2. **Causal mask**: Built from position_ids — `mask[i,j] = (pos[i] >= pos[j])`.
   This ensures a token at original position 7 can attend to position 3 but not 12,
   regardless of their order in the packed tensor. We always use an explicit mask
   (not `is_causal=True`) for recursion layers.

### Parameter Count Verification

After implementation, verify parameter counts match expectations:
- Vanilla 135M: ~106M non-embedding params
- MoR 135M (Nr=2): ~57M non-embedding params (roughly half, due to sharing)
- MoR 135M (Nr=3): ~40M non-embedding params (roughly one-third)

The MoR model processes more tokens per parameter due to recursion,
achieving similar effective compute to vanilla at equal FLOPs.

### Smoke Test Checklist

The smoke test (`--max-steps 100 --smoke-test`) must verify:
1. Forward pass completes without error
2. Loss is finite and decreasing
3. `return_intermediates=True` returns correct shapes
4. `diagnostics['dead_token_ratio']` < 0.5 at step 100 (routing hasn't collapsed)
5. `diagnostics['routing_entropy']` is non-zero (router is active)
6. Auxiliary loss is present and finite
7. RoPE positions are correct for active token subsets
8. Causal mask respects original positions (no future attention leakage)
