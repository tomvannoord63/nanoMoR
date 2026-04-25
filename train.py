"""
Train MoR (Mixture-of-Recursions) model on FineWeb-Edu.

Usage:
    python train.py --config configs/mor_135m.py --device mps
    python train.py --config configs/mor_135m.py --device mps --max-steps 100 --smoke-test
    python train.py --config configs/mor_135m.py --device mps --max-steps 2000 --agent-mode

Config files set model architecture and training hyperparameters.
CLI args override config values where specified.
"""

import os
os.environ.setdefault("NANOCHAT_DTYPE", "bfloat16")

import sys
import math
import time
import argparse
from types import SimpleNamespace

import torch
import torch.nn as nn

from model import MoRConfig, MoRTransformer
from nanochat.common import compute_init, compute_cleanup, print0, COMPUTE_DTYPE
from nanochat.dataloader import (
    tokenizing_distributed_data_loader_bos_bestfit,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
)
from nanochat.tokenizer import get_tokenizer, get_token_bytes
from nanochat.optim import MuonAdamW

# ---------------------------------------------------------------------------
# Config loading: exec the .py config file, then override with CLI args
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> dict:
    """Load a Python config file as a dict of variables."""
    cfg = {}
    with open(config_path) as f:
        exec(f.read(), cfg)
    # Remove builtins injected by exec
    return {k: v for k, v in cfg.items() if not k.startswith("__")}


def parse_args():
    p = argparse.ArgumentParser(description="Train MoR model")
    p.add_argument("--config", type=str, required=True, help="Path to config .py file")
    # CLI overrides
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--max-steps", type=int, default=None, help="Override max_iters")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true", help="Run 100 steps, verify diagnostics, exit")
    p.add_argument("--agent-mode", action="store_true", help="Short run (2000 steps) for hypothesis testing")
    p.add_argument("--compile", action="store_true", default=None, help="Enable torch.compile")
    p.add_argument("--no-compile", dest="compile", action="store_false")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--Nr", type=int, default=None, help="Override recursion depth")
    p.add_argument("--aux-loss-coeff", type=float, default=None)
    p.add_argument("--learning-rate", type=float, default=None)
    p.add_argument("--wandb-run", type=str, default=None, help="Wandb run name (None = disabled)")
    return p.parse_args()


def build_config(args) -> SimpleNamespace:
    """Merge config file defaults with CLI overrides."""
    cfg = load_config(args.config)

    # Defaults for fields that might not be in every config
    defaults = dict(
        Nr=2, router_arch="linear", router_activation="sigmoid",
        aux_loss_coeff=0.001, use_output_norm=True, output_norm_init=0.1,
        compile_model=False, log_interval=50, checkpoint_interval=2000,
        out_dir="out/mor", warmup_iters=500, lr_decay_iters=10000,
        min_lr=3e-5, weight_decay=0.1, grad_clip=1.0,
        optimizer_type="muon", eval_interval=500, eval_iters=100,
        batch_size=16, gradient_accumulation_steps=8, learning_rate=3e-4,
        max_iters=10000, block_size=2048, vocab_size=49152,
        n_layer=32, n_head=9, n_embd=576, device="mps",
        tie_weights=False, dropout=0.0, use_attn_res=False,
        recursion_injection="none",
    )
    for k, v in defaults.items():
        cfg.setdefault(k, v)

    # CLI overrides
    if args.device is not None:
        cfg["device"] = args.device
    if args.max_steps is not None:
        cfg["max_iters"] = args.max_steps
    if args.smoke_test:
        cfg["max_iters"] = 100
    if args.agent_mode:
        cfg["max_iters"] = 2000
    if args.compile is not None:
        cfg["compile_model"] = args.compile
    if args.batch_size is not None:
        cfg["batch_size"] = args.batch_size
    if args.Nr is not None:
        cfg["Nr"] = args.Nr
    if args.aux_loss_coeff is not None:
        cfg["aux_loss_coeff"] = args.aux_loss_coeff
    if args.learning_rate is not None:
        cfg["learning_rate"] = args.learning_rate

    cfg["seed"] = args.seed
    cfg["smoke_test"] = args.smoke_test
    cfg["agent_mode"] = args.agent_mode
    cfg["wandb_run"] = args.wandb_run

    return SimpleNamespace(**cfg)


# ---------------------------------------------------------------------------
# Learning rate schedule: linear warmup → cosine decay → min_lr
# ---------------------------------------------------------------------------

def get_lr(step: int, cfg) -> float:
    # Linear warmup
    if step < cfg.warmup_iters:
        return cfg.learning_rate * (step + 1) / cfg.warmup_iters
    # Cosine decay
    if step <= cfg.lr_decay_iters:
        decay_ratio = (step - cfg.warmup_iters) / (cfg.lr_decay_iters - cfg.warmup_iters)
        coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
        return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)
    # After decay: constant min_lr
    return cfg.min_lr


# ---------------------------------------------------------------------------
# Validation loss
# ---------------------------------------------------------------------------

@torch.no_grad()
def estimate_val_loss(model, val_loader, eval_iters: int) -> float:
    """Estimate mean validation NLL over eval_iters batches."""
    model.eval()
    losses = []
    batch_iter = iter(val_loader)
    for _ in range(eval_iters):
        x, y = next(batch_iter)
        _, loss, _ = model(x, targets=y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


# ---------------------------------------------------------------------------
# Optimizer setup
# ---------------------------------------------------------------------------

def setup_optimizer(model: MoRTransformer, cfg) -> torch.optim.Optimizer:
    """Build MuonAdamW optimizer with separate param groups.

    Following nanochat conventions:
    - Muon for 2D matrix params in transformer blocks
    - AdamW for embeddings, lm_head, and router params
    """
    n_embd = cfg.n_embd
    dmodel_lr_scale = (n_embd / 768) ** -0.5

    # Collect parameter groups
    embedding_params = list(model.transformer.wte.parameters())
    lm_head_params = list(model.lm_head.parameters())
    router_params = list(model.transformer.routers.parameters())

    # AttnRes pseudo-query params (1D vectors, trained with AdamW)
    attn_res_params = []
    if hasattr(model.transformer, 'attn_res'):
        attn_res_params = list(model.transformer.attn_res.parameters())

    # Injection params (InputInjection or ResidualGate, trained with AdamW)
    injection_params = []
    if hasattr(model.transformer, 'injection'):
        injection_params = list(model.transformer.injection.parameters())

    # OutputNorm params (scalar, 1D)
    output_norm_params = []
    for block in [model.transformer.first_layer,
                  model.transformer.recursion_block,
                  model.transformer.last_layer]:
        if hasattr(block.output_norm, 'weight') and isinstance(block.output_norm, nn.Module):
            output_norm_params.extend(list(block.output_norm.parameters()))

    # Matrix params: everything in the blocks that isn't output_norm
    output_norm_ids = {id(p) for p in output_norm_params}
    matrix_params = []
    for block in [model.transformer.first_layer,
                  model.transformer.recursion_block,
                  model.transformer.last_layer]:
        for p in block.parameters():
            if id(p) not in output_norm_ids:
                matrix_params.append(p)

    # Verify all params accounted for
    all_param_ids = (
        {id(p) for p in embedding_params}
        | {id(p) for p in lm_head_params}
        | {id(p) for p in router_params}
        | {id(p) for p in attn_res_params}
        | {id(p) for p in injection_params}
        | {id(p) for p in output_norm_params}
        | {id(p) for p in matrix_params}
    )
    for name, p in model.named_parameters():
        if id(p) not in all_param_ids:
            # Dropout has no params, but catch anything else
            print0(f"WARNING: parameter {name} not in any optimizer group")

    lr = cfg.learning_rate

    param_groups = [
        # AdamW groups
        dict(kind="adamw", params=embedding_params,
             lr=0.2 * dmodel_lr_scale, betas=(0.8, 0.995), eps=1e-10, weight_decay=0.001),
        dict(kind="adamw", params=lm_head_params,
             lr=0.004 * dmodel_lr_scale, betas=(0.8, 0.96), eps=1e-10, weight_decay=0.01),
        dict(kind="adamw", params=router_params,
             lr=lr * 0.1, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0),
    ]

    if attn_res_params:
        param_groups.append(
            dict(kind="adamw", params=attn_res_params,
                 lr=lr * 0.1, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0),
        )

    if injection_params:
        param_groups.append(
            dict(kind="adamw", params=injection_params,
                 lr=lr * 0.1, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0),
        )

    if output_norm_params:
        param_groups.append(
            dict(kind="adamw", params=output_norm_params,
                 lr=0.5 * 0.01, betas=(0.8, 0.95), eps=1e-10, weight_decay=0.05),
        )

    # Muon groups: group matrix params by shape for stacking
    for shape in sorted({p.shape for p in matrix_params}):
        group = [p for p in matrix_params if p.shape == shape]
        param_groups.append(dict(
            kind="muon", params=group, lr=0.02,
            momentum=0.95, ns_steps=5, beta2=0.9, weight_decay=cfg.weight_decay,
        ))

    optimizer = MuonAdamW(param_groups)
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
    return optimizer


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    cfg = build_config(args)

    print0(f"{'='*60}")
    print0(f"nanoMoR — Mixture-of-Recursions Training")
    print0(f"{'='*60}")
    print0(f"Config: {args.config}")
    print0(f"Device: {cfg.device} | Seed: {cfg.seed}")
    print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE}")
    if cfg.smoke_test:
        print0("MODE: smoke test (100 steps)")
    elif cfg.agent_mode:
        print0("MODE: agent (2000 steps)")

    # Device init
    device_type = cfg.device
    _, ddp_rank, _, _, device = compute_init(device_type)
    torch.manual_seed(cfg.seed)

    # Tokenizer
    tokenizer = get_tokenizer()
    vocab_size = tokenizer.get_vocab_size()
    print0(f"Tokenizer vocab: {vocab_size:,}")

    # Build model
    model_config = MoRConfig(
        block_size=cfg.block_size,
        vocab_size=vocab_size,
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        n_embd=cfg.n_embd,
        Nr=cfg.Nr,
        router_arch=cfg.router_arch,
        router_activation=cfg.router_activation,
        aux_loss_coeff=cfg.aux_loss_coeff,
        use_output_norm=cfg.use_output_norm,
        output_norm_init=cfg.output_norm_init,
        dropout=cfg.dropout,
        tie_weights=cfg.tie_weights,
        use_attn_res=cfg.use_attn_res,
        recursion_injection=cfg.recursion_injection,
    )
    print0(f"Building MoR model: n_layer={cfg.n_layer}, Nr={cfg.Nr}, "
           f"n_embd={cfg.n_embd}, n_head={cfg.n_head}")

    model = MoRTransformer(model_config).to(device)
    model.init_weights()

    params = model.num_params()
    print0(f"Parameters: total={params['total']:,} | non_emb={params['non_embedding']:,} | "
           f"blocks={params['blocks']:,} | routers={params['routers']:,}")
    print0(f"FLOPs/token: {model.estimate_flops():e}")

    # Optionally compile
    if cfg.compile_model:
        print0("Compiling model with torch.compile...")
        model = torch.compile(model, dynamic=False)

    # Optimizer
    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
    optimizer = setup_optimizer(raw_model, cfg)
    print0(f"Optimizer: MuonAdamW ({len(optimizer.param_groups)} param groups)")

    # GradScaler for fp16 training on CUDA (bf16/fp32 don't need it, MPS doesn't support it)
    scaler = None
    if COMPUTE_DTYPE == torch.float16 and device_type == "cuda":
        scaler = torch.amp.GradScaler()
        print0("GradScaler enabled for fp16 training")

    # Data loaders
    B = cfg.batch_size
    T = cfg.block_size
    print0(f"Batch: {B} x {T} = {B*T:,} tok/micro | "
           f"grad_accum={cfg.gradient_accumulation_steps} | "
           f"effective={B * T * cfg.gradient_accumulation_steps:,} tok/step")

    train_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(
        tokenizer, B, T, split="train", device=device,
    )
    build_val_loader = lambda: tokenizing_distributed_data_loader_bos_bestfit(
        tokenizer, B, T, split="val", device=device,
    )

    # Prefetch first batch
    x, y, _ = next(train_loader)

    # Wandb
    wandb_run = None
    if cfg.wandb_run:
        import wandb
        wandb_run = wandb.init(project="nanomor", name=cfg.wandb_run,
                               config=vars(cfg))

    # Training loop
    print0(f"\nStarting training for {cfg.max_iters} steps...")
    print0(f"{'='*60}")

    best_val_loss = float("inf")
    t_train_start = time.time()

    for step in range(cfg.max_iters + 1):
        last_step = (step == cfg.max_iters)

        # --- Evaluation ---
        if step % cfg.eval_interval == 0 or last_step:
            val_loader = build_val_loader()
            val_loss = estimate_val_loss(
                raw_model if hasattr(model, "_orig_mod") else model,
                val_loader,
                cfg.eval_iters,
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss

            # Get routing diagnostics from a forward pass
            model.eval()
            with torch.no_grad():
                _, _, diag = (raw_model if hasattr(model, "_orig_mod") else model)(x, targets=y)
            model.train()

            entropy = diag["routing_entropy"]
            pos_bias = diag["position_bias"]
            balance = diag["expert_load_balance"]
            aux = diag["aux_loss"]

            print0(f"step {step:05d}: val_loss={val_loss:.4f} | "
                   f"routing_entropy={entropy:.4f} | "
                   f"pos_bias={pos_bias:.4f} | "
                   f"aux_loss={aux:.6f}")
            print0(f"ROUTING_DIAG: entropy={entropy:.4f} pos_bias={pos_bias:.4f} "
                   f"balance={[f'{b:.2f}' for b in balance]}")

            if wandb_run:
                log_dict = {
                    "step": step, "val/loss": val_loss,
                    "routing/entropy": entropy, "routing/pos_bias": pos_bias,
                    "routing/aux_loss": aux,
                }
                for i, b in enumerate(balance):
                    log_dict[f"routing/balance_r{i}"] = b
                wandb_run.log(log_dict)

            if last_step:
                print0(f"FINAL_RESULT: {val_loss:.6f}")
                break

        # --- Smoke test checks ---
        if cfg.smoke_test and step == cfg.max_iters:
            # Verify routing health
            assert diag["routing_entropy"] > 0.01, \
                f"SMOKE TEST FAILED: Router entropy collapsed ({diag['routing_entropy']:.6f})"
            assert 0.2 < diag["position_bias"] < 0.8, \
                f"SMOKE TEST FAILED: Router has extreme positional bias ({diag['position_bias']:.4f})"
            # Verify return_intermediates
            model.eval()
            with torch.no_grad():
                _, _, diag_inter = (raw_model if hasattr(model, "_orig_mod") else model)(
                    x, return_intermediates=True
                )
            assert "intermediates" in diag_inter
            assert len(diag_inter["intermediates"]) == model_config.Nr, \
                f"Expected {model_config.Nr} intermediates, got {len(diag_inter['intermediates'])}"
            for i, h in enumerate(diag_inter["intermediates"]):
                assert h.ndim == 3, f"Intermediate {i} should be [B, T_active, C], got ndim={h.ndim}"
            print0("SMOKE TEST PASSED")
            break

        # --- Training step ---
        t0 = time.time()
        lr = get_lr(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * (lr / cfg.learning_rate)

        # Gradient accumulation
        for micro_step in range(cfg.gradient_accumulation_steps):
            _, loss, diag = model(x, targets=y)
            train_loss = loss.detach()
            loss = loss / cfg.gradient_accumulation_steps
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            x, y, _ = next(train_loader)

        # Unscale before clipping (fp16) or just clip (bf16/fp32)
        if scaler is not None:
            scaler.unscale_(optimizer)
        if cfg.grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

        # Optimizer step
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        model.zero_grad(set_to_none=True)
        dt = time.time() - t0

        # --- Logging ---
        if step % cfg.log_interval == 0:
            tok_per_sec = B * T * cfg.gradient_accumulation_steps / dt
            t_entropy  = diag["routing_entropy"]
            t_pos_bias = diag["position_bias"]
            t_aux      = diag["aux_loss"]
            print0(f"step {step:05d}: train_loss={train_loss.item():.4f} | "
                   f"lr={lr:.2e} | dt={dt*1000:.0f}ms | tok/s={tok_per_sec:,.0f} | "
                   f"entropy={t_entropy:.4f} | pos_bias={t_pos_bias:.4f} | aux={t_aux:.6f}")

            if wandb_run:
                wandb_run.log({
                    "step": step,
                    "train/loss": train_loss.item(),
                    "train/lr": lr,
                    "train/tok_per_sec": tok_per_sec,
                    "train/routing_entropy": t_entropy,
                    "train/pos_bias": t_pos_bias,
                    "train/aux_loss": t_aux,
                })

        # --- Checkpointing ---
        if (not cfg.smoke_test and not cfg.agent_mode
                and cfg.checkpoint_interval > 0
                and step > 0
                and step % cfg.checkpoint_interval == 0):
            os.makedirs(cfg.out_dir, exist_ok=True)
            ckpt_path = os.path.join(cfg.out_dir, f"ckpt_{step:06d}.pt")
            ckpt = {
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "config": vars(cfg),
                "model_config": vars(model_config) if not hasattr(model_config, "__dataclass_fields__") else {
                    k: getattr(model_config, k) for k in model_config.__dataclass_fields__
                    if not isinstance(getattr(type(model_config), k, None), property)
                },
            }
            torch.save(ckpt, ckpt_path)
            print0(f"Saved checkpoint to {ckpt_path}")

    # Summary
    elapsed = time.time() - t_train_start
    print0(f"\nTraining complete in {elapsed/60:.1f} minutes")
    print0(f"Best validation loss: {best_val_loss:.6f}")

    if wandb_run:
        wandb_run.finish()
    compute_cleanup()


if __name__ == "__main__":
    main()
