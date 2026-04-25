"""
MoR (Mixture-of-Recursions) Transformer — nanoMoR

Middle-Cycle parameter sharing with expert-choice routing on a simplified
nanochat base. See ai-context/model-spec.md for the full design rationale.

Architecture:
    Embedding + norm
    → first_layer  (unique weights, full sequence)
    → [recursion_block + router] × Nr  (shared weights, active token subsets)
    → last_layer   (unique weights, full sequence)
    → LM head with logit softcapping

Building blocks reused from nanochat:
    - Parameterless RMSNorm (F.rms_norm)
    - dtype-casting Linear (master weights fp32, compute in activation dtype)
    - RoPE (rotary position embeddings)
    - QK-norm with 1.2 sharpening scale
    - relu² MLP activation
    - SDPA attention (flash attention on Hopper+)

Stripped from nanochat (complicate recursion or add experimental confounds):
    - Value embeddings, per-layer scalars, smear, backout, sliding windows, GQA
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanochat.common import COMPUTE_DTYPE

# ---------------------------------------------------------------------------
# Reused from nanochat/gpt.py
# ---------------------------------------------------------------------------

def norm(x):
    """Parameterless RMSNorm."""
    return F.rms_norm(x, (x.size(-1),))


class Linear(nn.Linear):
    """nn.Linear that casts weights to match input dtype in forward.
    Replaces autocast: master weights stay fp32 for optimizer precision,
    but matmuls run in the activation dtype (typically bf16)."""
    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))


def apply_rotary_emb(x, cos, sin):
    """Apply rotary position embeddings. x is (B, T, H, D)."""
    assert x.ndim == 4
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class MoRConfig:
    # Dimensions
    block_size: int = 2048
    vocab_size: int = 49152
    n_layer: int = 32           # total unrolled depth: (n_layer - 2) must be divisible by Nr
    n_head: int = 9
    n_embd: int = 576

    # MoR-specific
    Nr: int = 2                 # recursion steps for the shared block
    router_arch: str = "linear"
    router_activation: str = "sigmoid"
    aux_loss_coeff: float = 0.001
    use_output_norm: bool = True
    output_norm_init: float = 0.1

    # RecursionAttnRes (Exp 3 — AttnRes over recursion depth)
    use_attn_res: bool = False

    # Recursion injection (Exp 4a/4b)
    # "none" | "input_injection" | "residual_gate"
    recursion_injection: str = "none"

    # Standard
    dropout: float = 0.0
    tie_weights: bool = False   # untied by default (matches nanochat)

    @property
    def n_recursion_layers(self) -> int:
        """Number of effective layers inside the shared recursion block."""
        return (self.n_layer - 2) // self.Nr

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def __post_init__(self):
        assert self.n_embd % self.n_head == 0, "n_embd must be divisible by n_head"
        assert (self.n_layer - 2) % self.Nr == 0, (
            f"(n_layer - 2) must be divisible by Nr: ({self.n_layer} - 2) % {self.Nr} != 0"
        )


# ---------------------------------------------------------------------------
# OutputNorm — stability gate for recursive attention
# ---------------------------------------------------------------------------

class OutputNorm(nn.Module):
    """Scalar gate on attention output, initialized near zero for stability.

    Prevents gradient explosion in recursive models where PostNorm causes
    residual norm to shrink → abnormal gradient amplification in RMSNorm
    backward pass → training collapse (MoR paper Section 3).
    """
    def __init__(self, n_embd: int, init_weight: float = 0.1):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n_embd) * init_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight


# ---------------------------------------------------------------------------
# MoRAttention — causal self-attention with RoPE + QK-norm
# ---------------------------------------------------------------------------

class MoRAttention(nn.Module):
    """Causal self-attention with RoPE and QK-norm.

    Simplified from nanochat: no GQA, no value embeddings, no sliding windows.
    Supports attention over active-token subsets via position_ids for correct
    RoPE indexing and causal masking by original sequence position.
    """
    def __init__(self, config: MoRConfig):
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.head_dim
        self.c_q = Linear(config.n_embd, config.n_head * config.head_dim, bias=False)
        self.c_k = Linear(config.n_embd, config.n_head * config.head_dim, bias=False)
        self.c_v = Linear(config.n_embd, config.n_head * config.head_dim, bias=False)
        self.c_proj = Linear(config.n_embd, config.n_embd, bias=False)

    def forward(
        self,
        x: torch.Tensor,             # [B, T, C]
        cos: torch.Tensor,           # [1, max_seq, 1, head_dim//2]
        sin: torch.Tensor,           # [1, max_seq, 1, head_dim//2]
        position_ids: torch.Tensor,  # [B, T] original sequence positions
    ) -> torch.Tensor:
        B, T, C = x.size()

        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_head, self.head_dim)

        # RoPE: index cos/sin by original positions, not packed indices
        cos_flat = cos.squeeze(0).squeeze(1)  # [max_seq, head_dim//2]
        sin_flat = sin.squeeze(0).squeeze(1)  # [max_seq, head_dim//2]
        # position_ids [B, T] → cos_sel [B, T, 1, head_dim//2]
        cos_sel = cos_flat[position_ids].unsqueeze(2)
        sin_sel = sin_flat[position_ids].unsqueeze(2)

        q = apply_rotary_emb(q, cos_sel, sin_sel)
        k = apply_rotary_emb(k, cos_sel, sin_sel)

        # QK-norm with sharpening (from nanochat)
        q, k = norm(q), norm(k)
        q = q * 1.2
        k = k * 1.2

        # Transpose to (B, H, T, D) for SDPA
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # is_causal=True is safe because active_indices come from
        # active_mask.nonzero(), which returns indices in ascending order.
        # Active tokens are therefore always in position order, so the standard
        # lower-triangular causal mask is correct.  This also enables Flash
        # Attention, which gives a large speedup over explicit mask SDPA.
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        y = self.c_proj(y)
        return y


# ---------------------------------------------------------------------------
# MLP — relu² feed-forward (matches nanochat)
# ---------------------------------------------------------------------------

class MLP(nn.Module):
    def __init__(self, config: MoRConfig):
        super().__init__()
        self.c_fc = Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        x = self.c_fc(x)
        # Clamp pre-activation to prevent squared values from exploding
        # (inspired by DeepSeek-V4's SwiGLU clamping for training stability)
        x = F.relu(x).square().clamp(max=100.0)
        x = self.c_proj(x)
        return x


# ---------------------------------------------------------------------------
# MoRBlock — one transformer layer (used for first, recursion, and last)
# ---------------------------------------------------------------------------

class MoRBlock(nn.Module):
    """Pre-norm attention (with OutputNorm gate) + pre-norm FFN.

    Same class is instantiated three times with separate weights:
      first_layer   — unique, processes full sequence
      recursion_block — shared, processed Nr times on active subsets
      last_layer    — unique, processes full sequence
    """
    def __init__(self, config: MoRConfig):
        super().__init__()
        self.attn = MoRAttention(config)
        self.mlp = MLP(config)
        self.output_norm = (
            OutputNorm(config.n_embd, config.output_norm_init)
            if config.use_output_norm
            else nn.Identity()
        )

    def forward(
        self,
        x: torch.Tensor,             # [B, T, C]
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,   # [B, T]
    ) -> torch.Tensor:
        x = x + self.output_norm(self.attn(norm(x), cos, sin, position_ids))
        x = x + self.mlp(norm(x))
        return x


# ---------------------------------------------------------------------------
# RecursionAttnRes — Attention Residuals over recursion depth
# ---------------------------------------------------------------------------

class RecursionAttnRes(nn.Module):
    """Attention Residuals over recursion-depth intermediates.

    Replaces fixed residual accumulation with learned pseudo-query attention
    over preceding recursion states. Before each recursion application, a
    learned pseudo-query attends over all stored intermediates to produce a
    weighted combination, giving the model selective access to representations
    from all prior recursion depths.

    Novel application of Chen et al. "Attention Residuals" (arXiv:2603.15031)
    to recursion depth in MoR. With Nr=2, only 3-4 states are involved, so
    Full AttnRes is used (no block approximation needed).

    Pseudo-queries are zero-initialized → uniform weighting at init, which
    prevents training volatility (per paper ablation). RMSNorm on keys is
    critical (per paper ablation).
    """
    def __init__(self, config: MoRConfig):
        super().__init__()
        # Nr queries for recursion steps + 1 for last_layer
        n_queries = config.Nr + 1
        self.queries = nn.ParameterList([
            nn.Parameter(torch.zeros(config.n_embd))
            for _ in range(n_queries)
        ])

    def forward(self, query_idx: int, states: List[torch.Tensor]) -> torch.Tensor:
        """Compute weighted combination of recursion states.

        Args:
            query_idx: 0..Nr-1 for recursion steps, Nr for last_layer
            states: list of [B, T, C] tensors from preceding recursion depths

        Returns:
            [B, T, C] weighted combination of states
        """
        if len(states) == 1:
            return states[0]

        w = self.queries[query_idx]                        # [C]
        S = torch.stack(states, dim=0)                     # [n_states, B, T, C]
        S_normed = norm(S)                                 # RMSNorm on keys

        # Score: pseudo-query dot normed state at each (state, batch, position)
        scores = torch.einsum('c, sbtc -> sbt',
                              w.to(S_normed.dtype), S_normed)
        weights = F.softmax(scores, dim=0)                 # [n_states, B, T]

        # Weighted sum of unnormed states
        return (weights.unsqueeze(-1) * S).sum(dim=0)      # [B, T, C]


# ---------------------------------------------------------------------------
# InputInjection — Exp 4a (OpenMythos/Parcae)
# ---------------------------------------------------------------------------

class InputInjection(nn.Module):
    """Inject encoded input at every recursion step.

    Before each recursion block application:
        h = A * h + B * e
    where e is the first_layer output (encoded input), A and B are learned
    per-channel vectors. This prevents representation drift by keeping the
    original input signal alive throughout recursion.

    Init: A=1, B=0 → identity at init (no injection).

    Based on Parcae (Prairie et al., 2026). For Nr=2 we skip spectral radius
    constraints; add Parcae-style A = exp(-softplus(a)) for Nr=3+.
    """
    def __init__(self, config: MoRConfig):
        super().__init__()
        self.A = nn.Parameter(torch.ones(config.n_embd))
        self.B = nn.Parameter(torch.zeros(config.n_embd))

    def forward(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        return self.A.to(h.dtype) * h + self.B.to(h.dtype) * e


# ---------------------------------------------------------------------------
# ResidualGate — Exp 4b
# ---------------------------------------------------------------------------

class ResidualGate(nn.Module):
    """Learned scalar gate mixing current state with encoded input.

    Before each recursion block application:
        h = (1 - α) * h + α * e
    where α = sigmoid(gate_logit) and e is the first_layer output.

    Minimal version of "selective access to earlier representations."
    Gate initialized near 0 (gate_logit=-4 → α≈0.018) so behavior is
    near-identity at init. One gate per recursion step + 1 for last_layer.

    Gradient for gate_logit: σ'(g) * (e - h), which is non-zero as soon
    as the recursion block produces non-trivial output.
    """
    def __init__(self, config: MoRConfig):
        super().__init__()
        n_gates = config.Nr + 1  # Nr recursion steps + 1 for last_layer
        self.gate_logits = nn.Parameter(torch.full((n_gates,), -4.0))

    def forward(self, h: torch.Tensor, e: torch.Tensor, step: int) -> torch.Tensor:
        alpha = torch.sigmoid(self.gate_logits[step])
        return (1 - alpha) * h + alpha * e


# ---------------------------------------------------------------------------
# ExpertChoiceRouter
# ---------------------------------------------------------------------------

class ExpertChoiceRouter(nn.Module):
    """Expert-choice router: selects top-k tokens to continue recursion.

    Design choices from MoR ablations:
    - Linear (not MLP)
    - Sigmoid activation (not softmax/tanh)
    - Auxiliary BCE loss on main router (not separate auxiliary router)
    - Router input detached — trained only by aux loss, not main CE loss
    """
    def __init__(self, config: MoRConfig):
        super().__init__()
        self.router = Linear(config.n_embd, 1, bias=False)
        self.activation = nn.Sigmoid()
        self.aux_loss_coeff = config.aux_loss_coeff

    def forward(
        self,
        x: torch.Tensor,        # [B, T_active, C]
        recursion_step: int,     # r in {0, ..., Nr-1}
        Nr: int,
        training: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Select top-k tokens for next recursion step.

        Capacity: step r keeps (Nr - r) / Nr of tokens.
        Nr=3 example: step 0 → 3/3, step 1 → 2/3, step 2 → 1/3.

        Returns (scores, keep_mask, aux_loss).
        """
        # Detach: router gradients come only from aux loss
        scores = self.activation(self.router(x.detach()).squeeze(-1))  # [B, T_active]

        T_active = x.shape[1]
        capacity = (Nr - recursion_step) / Nr
        k = max(1, int(T_active * capacity))

        _, top_indices = scores.topk(k, dim=-1)          # [B, k]
        keep_mask = torch.zeros_like(scores, dtype=torch.bool)
        keep_mask.scatter_(-1, top_indices, True)          # [B, T_active]

        aux_loss = None
        if training and self.aux_loss_coeff > 0:
            targets = keep_mask.float()
            aux_loss = (
                F.binary_cross_entropy(scores.float(), targets)
                * self.aux_loss_coeff
            )

        return scores, keep_mask, aux_loss


# ---------------------------------------------------------------------------
# MoRTransformer — full model
# ---------------------------------------------------------------------------

class MoRTransformer(nn.Module):
    """Mixture-of-Recursions Transformer (Middle-Cycle strategy)."""

    def __init__(self, config: MoRConfig):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),
            drop=nn.Dropout(config.dropout),
            first_layer=MoRBlock(config),
            recursion_block=MoRBlock(config),
            routers=nn.ModuleList([
                ExpertChoiceRouter(config) for _ in range(config.Nr)
            ]),
            last_layer=MoRBlock(config),
        ))
        self.lm_head = Linear(config.n_embd, config.vocab_size, bias=False)

        if config.use_attn_res:
            self.transformer['attn_res'] = RecursionAttnRes(config)

        if config.recursion_injection == "input_injection":
            self.transformer['injection'] = InputInjection(config)
        elif config.recursion_injection == "residual_gate":
            self.transformer['injection'] = ResidualGate(config)

        if config.tie_weights:
            self.transformer.wte.weight = self.lm_head.weight

        # Precompute rotary embeddings
        rotary_seq_len = config.block_size * 10
        cos, sin = self._precompute_rotary(rotary_seq_len, config.head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    # -- Rotary embeddings ---------------------------------------------------

    @staticmethod
    def _precompute_rotary(seq_len: int, head_dim: int, base: float = 100_000.0):
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        cos = freqs.cos()[None, :, None, :]   # [1, seq_len, 1, head_dim//2]
        sin = freqs.sin()[None, :, None, :]
        return cos, sin

    # -- Weight init (nanochat conventions) -----------------------------------

    @torch.no_grad()
    def init_weights(self):
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5  # uniform bound matching normal std

        # Embedding / unembedding
        nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.8)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)

        # All MoRBlocks
        for block in [
            self.transformer.first_layer,
            self.transformer.recursion_block,
            self.transformer.last_layer,
        ]:
            nn.init.uniform_(block.attn.c_q.weight, -s, s)
            nn.init.uniform_(block.attn.c_k.weight, -s, s)
            nn.init.uniform_(block.attn.c_v.weight, -s, s)
            nn.init.zeros_(block.attn.c_proj.weight)
            nn.init.uniform_(block.mlp.c_fc.weight, -s * 0.4, s * 0.4)
            nn.init.zeros_(block.mlp.c_proj.weight)

        # Routers
        for router_mod in self.transformer.routers:
            nn.init.uniform_(router_mod.router.weight, -s, s)

        # Recompute rotary buffers on the correct device
        cos, sin = self._precompute_rotary(
            self.cos.shape[1], self.config.head_dim,
        )
        device = self.transformer.wte.weight.device
        self.cos = cos.to(device=device, dtype=COMPUTE_DTYPE)
        self.sin = sin.to(device=device, dtype=COMPUTE_DTYPE)

        # Cast embeddings to compute dtype (same trick as nanochat)
        if COMPUTE_DTYPE != torch.float16:
            self.transformer.wte.to(dtype=COMPUTE_DTYPE)

    # -- Forward --------------------------------------------------------------

    def forward(
        self,
        idx: torch.Tensor,                       # [B, T]
        targets: Optional[torch.Tensor] = None,   # [B, T]
        return_intermediates: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], dict]:
        B, T = idx.shape
        device = idx.device

        # Embedding + norm
        x = self.transformer.wte(idx)
        x = x.to(COMPUTE_DTYPE)
        x = norm(x)
        x = self.transformer.drop(x)

        # Full-sequence position ids
        full_pos = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)

        # ---- Unique first layer (full sequence) ----
        x = self.transformer.first_layer(x, self.cos, self.sin, full_pos)

        # Store encoded input for injection (Exp 4a/4b)
        has_injection = self.config.recursion_injection != "none"
        if has_injection:
            e = x  # first_layer output, stays in the graph

        # ---- Recursive middle layers ----
        active_mask = torch.ones(B, T, dtype=torch.bool, device=device)
        use_attn_res = self.config.use_attn_res

        # Store recursion intermediates for AttnRes (h_0 = after first_layer)
        # Detached: AttnRes queries learn from snapshots, main CE loss flows
        # through the normal residual path. Avoids 2.5x throughput regression
        # from keeping the full graph alive through stored states.
        if use_attn_res:
            recursion_states = [x.detach().clone()]

        total_aux_loss: torch.Tensor | float = 0.0
        all_scores: List[torch.Tensor] = []
        depth_fractions: List[float] = []   # fraction of T tokens that PASS each router
        selected_pos_means: List[float] = []  # mean fractional position of kept tokens
        intermediates: List[torch.Tensor] = []

        for r in range(self.config.Nr):
            # Gather active tokens (same indices across batch)
            active_indices = active_mask[0].nonzero(as_tuple=True)[0]  # [T_active]
            T_active = active_indices.shape[0]

            x_active = x[:, active_indices, :]           # [B, T_active, C]
            active_positions = full_pos[:, active_indices]  # [B, T_active]

            # AttnRes: replace x_active with weighted combination of prior states.
            # The last state is the live x_active (keeps gradients flowing);
            # earlier states are detached snapshots (avoids graph blowup).
            if use_attn_res and len(recursion_states) > 1:
                active_states = [s[:, active_indices, :] for s in recursion_states[:-1]]
                active_states.append(x_active)  # live tensor, not detached
                x_active = self.transformer.attn_res(r, active_states)

            # Input injection: mix current state with encoded input before block
            if has_injection:
                e_active = e[:, active_indices, :]
                if self.config.recursion_injection == "input_injection":
                    x_active = self.transformer.injection(x_active, e_active)
                else:  # residual_gate
                    x_active = self.transformer.injection(x_active, e_active, step=r)

            # Route: decide which tokens continue to next step
            scores, keep_mask, aux_loss = self.transformer.routers[r](
                x_active,
                recursion_step=r,
                Nr=self.config.Nr,
                training=self.training,
            )

            # Apply shared recursion block to all currently active tokens
            x_active = self.transformer.recursion_block(
                x_active, self.cos, self.sin, active_positions,
            )

            # Scatter back to full sequence
            x[:, active_indices, :] = x_active

            # Store state for AttnRes (after scatter, captures full sequence)
            if use_attn_res:
                recursion_states.append(x.detach().clone())

            # Update active mask for next step
            kept_local = keep_mask[0].nonzero(as_tuple=True)[0]
            kept_global = active_indices[kept_local]
            new_mask = torch.zeros_like(active_mask)
            new_mask[:, kept_global] = True
            active_mask = new_mask

            # Diagnostics
            if aux_loss is not None:
                total_aux_loss = total_aux_loss + aux_loss
            all_scores.append(scores.detach())
            # depth_fractions: fraction of T that CONTINUE after this router
            depth_fractions.append(kept_global.shape[0] / T)
            # position_bias: mean fractional position of kept tokens (0.5 = uniform)
            selected_pos_means.append(kept_global.float().mean().item() / T)

            if return_intermediates:
                intermediates.append(x_active.detach())

        # AttnRes before last layer: attend over all recursion depths.
        # Replace the last stored state with live x (keeps gradient graph intact
        # so last_layer gradients flow back through the recursion blocks).
        if use_attn_res:
            recursion_states[-1] = x
            x = self.transformer.attn_res(self.config.Nr, recursion_states)

        # Input injection before last layer
        if has_injection:
            if self.config.recursion_injection == "input_injection":
                x = self.transformer.injection(x, e)
            else:  # residual_gate
                x = self.transformer.injection(x, e, step=self.config.Nr)

        # ---- Unique last layer (full sequence) ----
        x = self.transformer.last_layer(x, self.cos, self.sin, full_pos)
        x = norm(x)

        # ---- LM head with logit softcapping ----
        softcap = 15
        logits = self.lm_head(x)
        logits = logits.float()
        logits = softcap * torch.tanh(logits / softcap)

        # ---- Loss ----
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
            )
            if isinstance(total_aux_loss, torch.Tensor):
                loss = loss + total_aux_loss

        # ---- Routing diagnostics ----
        diagnostics = {
            "aux_loss": total_aux_loss.item() if isinstance(total_aux_loss, torch.Tensor) else 0.0,
            "routing_entropy": _compute_routing_entropy(all_scores),
            "position_bias": _compute_position_bias(selected_pos_means),
            "expert_load_balance": depth_fractions,
        }
        if return_intermediates:
            diagnostics["intermediates"] = intermediates

        return logits, loss, diagnostics

    # -- Utilities ------------------------------------------------------------

    def estimate_flops(self) -> int:
        """Estimated FLOPs per token (forward + backward), following nanochat."""
        cfg = self.config
        # Non-embedding matmul params: 3 blocks × (4 linears in attn + 2 in MLP)
        # But recursion_block is reused Nr times → count it Nr times for FLOPs
        block_params = (
            4 * cfg.n_embd * cfg.n_embd          # Q, K, V, proj
            + 2 * cfg.n_embd * 4 * cfg.n_embd    # c_fc, c_proj
        )
        n_effective_blocks = 2 + cfg.Nr  # first + last + Nr recursion passes
        router_params = cfg.Nr * cfg.n_embd  # one Linear(n_embd, 1) per step
        lm_head_params = cfg.n_embd * cfg.vocab_size
        matmul_params = n_effective_blocks * block_params + router_params + lm_head_params

        # Attention FLOPs: 12 * n_head * head_dim * seq_len per layer
        h, d, t = cfg.n_head, cfg.head_dim, cfg.block_size
        attn_flops_per_layer = 12 * h * d * t
        attn_flops = n_effective_blocks * attn_flops_per_layer

        return 6 * matmul_params + attn_flops

    def num_params(self) -> dict:
        """Parameter counts by group."""
        wte = self.transformer.wte.weight.numel()
        lm_head = self.lm_head.weight.numel()
        blocks = sum(p.numel() for name, p in self.named_parameters()
                     if "first_layer" in name or "recursion_block" in name or "last_layer" in name)
        routers = sum(p.numel() for name, p in self.named_parameters() if "routers" in name)
        total = sum(p.numel() for p in self.parameters())
        return {
            "wte": wte,
            "lm_head": lm_head,
            "blocks": blocks,
            "routers": routers,
            "total": total,
            "non_embedding": total - wte,
        }


# ---------------------------------------------------------------------------
# Diagnostic helpers
# ---------------------------------------------------------------------------

def _compute_routing_entropy(all_scores: List[torch.Tensor]) -> float:
    """Average binary entropy of router scores across recursion steps.

    Healthy: intermediate (0.3–0.7 of max), decreasing over training.
    Near 0 → collapsed routing.  Near max → random routing.
    """
    if not all_scores:
        return 0.0
    entropies = []
    for scores in all_scores:
        p = scores.float().clamp(1e-6, 1 - 1e-6)
        h = -(p * p.log() + (1 - p) * (1 - p).log())
        entropies.append(h.mean().item())
    return sum(entropies) / len(entropies)


def _compute_position_bias(selected_pos_means: List[float]) -> float:
    """Mean fractional position of selected tokens across all recursion steps.

    0.5 = perfectly uniform (no positional bias).
    Near 0 = router preferentially selects early tokens.
    Near 1 = router preferentially selects late tokens.
    Deviation from 0.5 indicates positional bias; content-based routing
    should stay close to 0.5 throughout training.
    """
    if not selected_pos_means:
        return 0.5
    return sum(selected_pos_means) / len(selected_pos_means)
