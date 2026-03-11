"""
Autoresearch SAE training script. Single-GPU, single-file.
The agent modifies this file to experiment with different SAE architectures,
hyperparameters, optimizers, and training strategies.

Usage:
    python train_sae.py                          # single run on GPU 0
    python train_sae.py --gpu 3                  # single run on GPU 3
    python train_sae.py --gpu 0 --k 32 --lr 3e-4 # override hyperparameters

CLI args override the defaults below. This allows parallel sweeps:
    python train_sae.py --gpu 0 --k 32 &
    python train_sae.py --gpu 1 --k 64 &
    python train_sae.py --gpu 2 --k 128 &
    wait
"""

import os
import sys
import time
import math
import argparse

import torch as t
import torch.nn as nn
import torch.nn.functional as F
import einops

from prepare_sae import (
    TIME_BUDGET, ACTIVATION_DIM, BATCH_SIZE, DEFAULT_LAYER, MODEL_NAME,
    make_activation_loader, evaluate_sae, get_model_and_submodule,
    load_norm_factor,
)

# ---------------------------------------------------------------------------
# SAE Architecture — BatchTopK
# ---------------------------------------------------------------------------

class BatchTopKSAE(nn.Module):
    """Batch Top-K SAE: top-k across the entire batch during training,
    threshold-based during inference. Distributes feature usage more evenly."""

    def __init__(self, activation_dim, dict_size, k):
        super().__init__()
        self.activation_dim = activation_dim
        self.dict_size = dict_size
        self.k = k

        self.encoder = nn.Linear(activation_dim, dict_size)
        self.decoder = nn.Linear(dict_size, activation_dim, bias=False)
        self.b_dec = nn.Parameter(t.zeros(activation_dim))

        # Threshold for inference (updated via EMA during training)
        self.register_buffer("threshold", t.tensor(-1.0))

        # Init: decoder columns = unit norm, encoder = decoder.T, bias = 0
        with t.no_grad():
            self.decoder.weight.data /= self.decoder.weight.norm(dim=0, keepdim=True)
            self.encoder.weight.data = self.decoder.weight.T.clone()
            self.encoder.bias.zero_()

    def encode(self, x, return_topk=False, use_threshold=True):
        pre_acts = F.relu(self.encoder(x - self.b_dec))

        if use_threshold and self.threshold >= 0:
            # Inference mode: use learned threshold
            acts = pre_acts * (pre_acts > self.threshold)
        else:
            # Training mode: batch-level top-k
            batch_size = x.shape[0]
            total_k = self.k * batch_size
            flattened = pre_acts.flatten()
            topk = flattened.topk(total_k, sorted=False)
            acts = t.zeros_like(flattened).scatter_(-1, topk.indices, topk.values).reshape(pre_acts.shape)

        if return_topk:
            return acts, pre_acts
        return acts

    def decode(self, f):
        return self.decoder(f) + self.b_dec

    def forward(self, x, output_features=False):
        f = self.encode(x, use_threshold=True)
        x_hat = self.decode(f)
        if output_features:
            return x_hat, f
        return x_hat

    def scale_biases(self, scale):
        self.encoder.bias.data *= scale
        self.b_dec.data *= scale
        if self.threshold >= 0:
            self.threshold *= scale


class BoostedSAE(nn.Module):
    """Wrapper combining a frozen primary SAE with a residual SAE.
    The residual SAE reconstructs what the primary misses."""

    def __init__(self, primary, residual):
        super().__init__()
        self.primary = primary
        self.residual = residual
        self.dict_size = primary.dict_size + residual.dict_size

    def forward(self, x, output_features=False):
        f1 = self.primary.encode(x, use_threshold=True)
        x_hat1 = self.primary.decode(f1)
        resid = x - x_hat1
        f2 = self.residual.encode(resid, use_threshold=True)
        x_hat2 = self.residual.decode(f2)
        x_hat = x_hat1 + x_hat2
        if output_features:
            f = t.cat([f1, f2], dim=-1)
            return x_hat, f
        return x_hat

    def scale_biases(self, scale):
        self.primary.scale_biases(scale)
        self.residual.scale_biases(scale)


class SoftWhitenedSAE(nn.Module):
    """Wraps an SAE with soft PCA whitening (regularized eigenvalue scaling)."""

    def __init__(self, inner_sae, transform, inv_transform, mean):
        super().__init__()
        self.inner = inner_sae
        self.register_buffer("P", transform)
        self.register_buffer("P_inv", inv_transform)
        self.register_buffer("mean", mean)
        self.dict_size = inner_sae.dict_size

    def forward(self, x, output_features=False):
        z = (x - self.mean) @ self.P.T
        if output_features:
            z_hat, f = self.inner(z, output_features=True)
            x_hat = z_hat @ self.P_inv.T + self.mean
            return x_hat, f
        z_hat = self.inner(z)
        x_hat = z_hat @ self.P_inv.T + self.mean
        return x_hat

    def scale_biases(self, scale):
        self.mean.data *= scale
        self.inner.scale_biases(scale)


# ---------------------------------------------------------------------------
# Training utilities
# ---------------------------------------------------------------------------

@t.no_grad()
def geometric_median(points, max_iter=100, tol=1e-5):
    """Compute geometric median for decoder bias initialization."""
    guess = points.mean(dim=0)
    for _ in range(max_iter):
        prev = guess
        weights = 1.0 / t.norm(points - guess, dim=1).clamp_min(1e-8)
        weights /= weights.sum()
        guess = (weights.unsqueeze(1) * points).sum(dim=0)
        if t.norm(guess - prev) < tol:
            break
    return guess


@t.no_grad()
def compute_soft_whitening(loader, device, norm_factor, eps=0.1, n_batches=20):
    """Compute soft PCA whitening matrix with regularized eigenvalues."""
    all_acts = []
    for i, batch in enumerate(loader):
        if i >= n_batches:
            break
        x = batch.to(device=device, dtype=t.float32) / norm_factor
        all_acts.append(x)
    X = t.cat(all_acts, dim=0)
    mean = X.mean(dim=0)
    X_centered = X - mean
    cov = (X_centered.T @ X_centered) / (X_centered.shape[0] - 1)
    eigenvalues, eigenvectors = t.linalg.eigh(cov)
    scales = 1.0 / t.sqrt(eigenvalues + eps)
    P = (eigenvectors * scales.unsqueeze(0)).T
    inv_scales = t.sqrt(eigenvalues + eps)
    P_inv = eigenvectors * inv_scales.unsqueeze(0)
    return P.to(t.bfloat16), P_inv.to(t.bfloat16), mean.to(t.bfloat16)


@t.no_grad()
def set_decoder_norm_to_unit_norm(decoder_weight, activation_dim, dict_size):
    """Normalize decoder columns to unit norm."""
    D, F = decoder_weight.shape
    assert D == activation_dim and F == dict_size
    eps = t.finfo(decoder_weight.dtype).eps
    norm = t.norm(decoder_weight, dim=0, keepdim=True)
    decoder_weight.div_(norm + eps)


@t.no_grad()
def remove_gradient_parallel_to_decoder_directions(decoder_weight, decoder_grad,
                                                    activation_dim, dict_size):
    """Project decoder gradients perpendicular to decoder column directions."""
    D, F = decoder_weight.shape
    assert D == activation_dim and F == dict_size
    normed = decoder_weight / (t.norm(decoder_weight, dim=0, keepdim=True) + 1e-6)
    parallel = einops.einsum(decoder_grad, normed,
                             "d_in d_sae, d_in d_sae -> d_sae")
    decoder_grad -= einops.einsum(parallel, normed,
                                  "d_sae, d_in d_sae -> d_in d_sae")

# ---------------------------------------------------------------------------
# Hyperparameters (edit these defaults for architecture experiments)
# CLI args override these for parallel sweeps — see parse_args() below.
# ---------------------------------------------------------------------------

# Architecture
EXPANSION = 2               # dict_size = EXPANSION * ACTIVATION_DIM
K = 70                      # primary SAE: active features per token
BOOST_K = 10                # residual SAE: active features
BOOST_EXPANSION = 2         # residual SAE: dict_size = BOOST_EXPANSION * ACTIVATION_DIM
BOOST_SPLIT = 0.6           # fraction of TIME_BUDGET for primary SAE
WHITEN_EPS = 0.03           # soft whitening regularization (0 = no whitening)

# Optimization
LR = 7.54e-4                # 2x auto-LR (auto=3.77e-4 for exp=4)
WARMUP_RATIO = 0.015        # fraction of time budget for LR warmup
WARMDOWN_RATIO = 0.3        # fraction of time budget for LR decay
FINAL_LR_FRAC = 0.0         # final LR as fraction of initial
AUXK_ALPHA = 1 / 32         # auxiliary loss weight for dead features
DEAD_FEATURE_THRESHOLD = 50_000      # tokens before a feature is "dead"
THRESHOLD_BETA = 0.999       # EMA decay for inference threshold
THRESHOLD_START_STEP = 1000  # start updating threshold after this many steps

# Hardware
GPU = 0
DEVICE_BATCH_SIZE = BATCH_SIZE  # reduce if OOM

# ---------------------------------------------------------------------------
# CLI overrides (for parallel sweeps — these take precedence over defaults)
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Train SAE")
    p.add_argument('--gpu', type=int, default=None, help='GPU index (default: use GPU constant above)')
    p.add_argument('--layer', type=int, default=None, help='Override layer (default: DEFAULT_LAYER from prepare_sae)')
    p.add_argument('--expansion', type=int, default=None, help='Override EXPANSION')
    p.add_argument('--k', type=int, default=None, help='Override K')
    p.add_argument('--lr', type=float, default=None, help='Override LR (0 = auto)')
    p.add_argument('--auxk-alpha', type=float, default=None, help='Override AUXK_ALPHA')
    p.add_argument('--warmup-ratio', type=float, default=None, help='Override WARMUP_RATIO')
    p.add_argument('--warmdown-ratio', type=float, default=None, help='Override WARMDOWN_RATIO')
    p.add_argument('--tag', type=str, default='', help='Run identifier (printed in summary)')
    p.add_argument('--seed', type=int, default=42, help='Random seed')
    p.add_argument('--boost-k', type=int, default=None, help='Residual SAE k')
    p.add_argument('--boost-expansion', type=int, default=None, help='Residual SAE expansion')
    p.add_argument('--boost-split', type=float, default=None, help='Primary budget fraction')
    p.add_argument('--whiten-eps', type=float, default=None, help='Soft whitening epsilon (0=disable)')
    p.add_argument('--save-path', type=str, default=None, help='Save trained SAE to this path')
    return p.parse_args()

_args = parse_args()
if _args.gpu is not None: GPU = _args.gpu
if _args.expansion is not None: EXPANSION = _args.expansion
if _args.k is not None: K = _args.k
if _args.lr is not None: LR = _args.lr if _args.lr != 0 else None
if _args.auxk_alpha is not None: AUXK_ALPHA = _args.auxk_alpha
if _args.warmup_ratio is not None: WARMUP_RATIO = _args.warmup_ratio
if _args.warmdown_ratio is not None: WARMDOWN_RATIO = _args.warmdown_ratio
if _args.boost_k is not None: BOOST_K = _args.boost_k
if _args.boost_expansion is not None: BOOST_EXPANSION = _args.boost_expansion
if _args.boost_split is not None: BOOST_SPLIT = _args.boost_split
if _args.whiten_eps is not None: WHITEN_EPS = _args.whiten_eps
LAYER = _args.layer if _args.layer is not None else DEFAULT_LAYER

# ---------------------------------------------------------------------------
# Setup: activations, model, SAE, optimizer
# ---------------------------------------------------------------------------

t_start = time.time()
t.manual_seed(_args.seed)
t.cuda.manual_seed(_args.seed)
device = f"cuda:{GPU}"
autocast_ctx = t.amp.autocast(device_type="cuda", dtype=t.bfloat16)

# Load cached activations
norm_factor = load_norm_factor(LAYER)
loader = make_activation_loader(LAYER, DEVICE_BATCH_SIZE)

# Build SAE
DICT_SIZE = EXPANSION * ACTIVATION_DIM
if LR is None:
    lr = 2e-4 / (DICT_SIZE / 2**14) ** 0.5
else:
    lr = LR

PRIMARY_BUDGET = TIME_BUDGET * BOOST_SPLIT
RESIDUAL_BUDGET = TIME_BUDGET * (1.0 - BOOST_SPLIT)
RESIDUAL_DICT_SIZE = BOOST_EXPANSION * ACTIVATION_DIM
residual_lr = 2e-4 / (RESIDUAL_DICT_SIZE / 2**14) ** 0.5

print(f"Boosted BatchTopK SAE config:")
print(f"  Primary: layer={LAYER}, dict={DICT_SIZE}, k={K}, lr={lr:.6f}, budget={PRIMARY_BUDGET:.0f}s")
print(f"  Residual: dict={RESIDUAL_DICT_SIZE}, k={BOOST_K}, lr={residual_lr:.6f}, budget={RESIDUAL_BUDGET:.0f}s")
if WHITEN_EPS > 0:
    print(f"  Soft whitening: eps={WHITEN_EPS}")

# Compute soft whitening if enabled (reuses training loader to avoid double shard loading)
whiten_P, whiten_P_inv, whiten_mean = None, None, None
if WHITEN_EPS > 0:
    print("Computing soft whitening matrix...")
    whiten_P, whiten_P_inv, whiten_mean = compute_soft_whitening(
        loader, device, norm_factor, eps=WHITEN_EPS)
    print(f"  Done: {whiten_P.shape}")

def apply_whiten(x):
    if whiten_P is not None:
        return (x - whiten_mean) @ whiten_P.T
    return x

sae = BatchTopKSAE(ACTIVATION_DIM, DICT_SIZE, K).to(device)
num_params = sum(p.numel() for p in sae.parameters())
print(f"Primary SAE parameters: {num_params:,} ({num_params/1e6:.1f}M)")

# Optimizer
optimizer = t.optim.Adam(sae.parameters(), lr=lr, betas=(0.9, 0.999))

# Load LM for final evaluation
model, submodule = get_model_and_submodule(LAYER, device)

# Dead feature tracking
num_tokens_since_fired = t.zeros(DICT_SIZE, dtype=t.long, device=device)

# Prefetch first batch
x = apply_whiten(next(loader).to(device=device, dtype=t.bfloat16) / norm_factor)

print(f"Norm factor: {norm_factor:.4f}")

# Schedules (all based on progress = training_time / phase_budget)

def get_lr_multiplier(progress):
    if progress < WARMUP_RATIO:
        return progress / WARMUP_RATIO if WARMUP_RATIO > 0 else 1.0
    elif progress < 1.0 - WARMDOWN_RATIO:
        return 1.0
    else:
        cooldown = (1.0 - progress) / WARMDOWN_RATIO
        return cooldown * 1.0 + (1 - cooldown) * FINAL_LR_FRAC

# ---------------------------------------------------------------------------
# Phase 1: Train primary SAE
# ---------------------------------------------------------------------------

print(f"\n=== Phase 1: Primary SAE ({PRIMARY_BUDGET:.0f}s) ===")
t_start_training = time.time()
smooth_l2_loss = 0
total_training_time = 0
step = 0

while True:
    t0 = time.time()

    # --- Forward pass ---
    with autocast_ctx:
        f, post_relu = sae.encode(x, return_topk=True, use_threshold=False)
        x_hat = sae.decode(f)

        residual = x - x_hat
        l2_loss = residual.pow(2).sum(dim=-1).mean()

        batch_size = x.shape[0]
        did_fire = (f != 0).any(dim=0)
        num_tokens_since_fired += batch_size
        num_tokens_since_fired[did_fire] = 0

        dead = num_tokens_since_fired >= DEAD_FEATURE_THRESHOLD
        n_dead = dead.sum().item()
        auxk_loss = t.tensor(0.0, device=device)

        if n_dead > 0 and AUXK_ALPHA > 0:
            k_aux = min(ACTIVATION_DIM // 2, n_dead)
            auxk_latents = t.where(dead[None], post_relu, -t.inf)
            auxk_acts, auxk_idx = auxk_latents.topk(k_aux, sorted=False)
            buf = t.zeros_like(post_relu)
            auxk_sparse = buf.scatter_(dim=-1, index=auxk_idx, src=auxk_acts)
            x_aux = sae.decoder(auxk_sparse)
            l2_aux = (residual.detach().float() - x_aux.float()).pow(2).sum(dim=-1).mean()
            resid_mu = residual.detach().mean(dim=0, keepdim=True)
            loss_denom = (residual.detach().float() - resid_mu.float()).pow(2).sum(dim=-1).mean()
            auxk_loss = (l2_aux / loss_denom).nan_to_num(0.0)

        loss = l2_loss + AUXK_ALPHA * auxk_loss

    # --- Backward + optimizer step ---
    loss.backward()

    if sae.decoder.weight.grad is not None:
        remove_gradient_parallel_to_decoder_directions(
            sae.decoder.weight, sae.decoder.weight.grad,
            ACTIVATION_DIM, DICT_SIZE,
        )
    t.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)

    optimizer.step()
    optimizer.zero_grad()

    set_decoder_norm_to_unit_norm(sae.decoder.weight.data, ACTIVATION_DIM, DICT_SIZE)

    if step > THRESHOLD_START_STEP:
        with t.no_grad():
            active = f[f > 0]
            if active.numel() > 0:
                min_act = active.min().float()
                if sae.threshold < 0:
                    sae.threshold.fill_(min_act)
                else:
                    sae.threshold.lerp_(min_act, 1 - THRESHOLD_BETA)

    if step == 0:
        sae.b_dec.data = geometric_median(x).to(sae.b_dec.dtype)

    progress = min(total_training_time / PRIMARY_BUDGET, 1.0) if PRIMARY_BUDGET > 0 else 0
    lrm = get_lr_multiplier(progress)
    for pg in optimizer.param_groups:
        pg["lr"] = lr * lrm

    x = apply_whiten(next(loader).to(device=device, dtype=t.bfloat16) / norm_factor)

    t1 = time.time()
    dt = t1 - t0

    if step > 5:
        total_training_time += dt

    l2_val = l2_loss.item()
    ema_beta = 0.95
    smooth_l2_loss = ema_beta * smooth_l2_loss + (1 - ema_beta) * l2_val
    debiased = smooth_l2_loss / (1 - ema_beta ** (step + 1))
    pct = 100 * progress
    remaining = max(0, PRIMARY_BUDGET - total_training_time)

    if step % 500 == 0:
        print(f"[primary] step {step:06d} ({pct:.1f}%) | l2: {debiased:.4f} | auxk: {auxk_loss.item():.4f} | "
              f"dead: {n_dead} | lrm: {lrm:.3f} | dt: {dt*1000:.0f}ms | remaining: {remaining:.0f}s")

    if l2_val > 1e6:
        print("FAIL: loss exploded")
        exit(1)

    step += 1

    if step > 5 and total_training_time >= PRIMARY_BUDGET:
        break

primary_steps = step
primary_time = total_training_time
print(f"[primary] Done: {primary_steps} steps in {primary_time:.1f}s")

# ---------------------------------------------------------------------------
# Phase 2: Train residual SAE on reconstruction error
# ---------------------------------------------------------------------------

print(f"\n=== Phase 2: Residual SAE ({RESIDUAL_BUDGET:.0f}s) ===")

# Freeze primary
sae.eval()
for p in sae.parameters():
    p.requires_grad_(False)

residual_sae = BatchTopKSAE(ACTIVATION_DIM, RESIDUAL_DICT_SIZE, BOOST_K).to(device)
residual_params = sum(p.numel() for p in residual_sae.parameters())
print(f"Residual SAE parameters: {residual_params:,} ({residual_params/1e6:.1f}M)")

residual_optimizer = t.optim.Adam(residual_sae.parameters(), lr=residual_lr, betas=(0.9, 0.999))
residual_tokens_since_fired = t.zeros(RESIDUAL_DICT_SIZE, dtype=t.long, device=device)

# Get first residual batch (in whitened space if whitening enabled)
z = apply_whiten(next(loader).to(device=device, dtype=t.bfloat16) / norm_factor)
with t.no_grad():
    z_hat_primary = sae(z)
x_resid = z - z_hat_primary

# Init residual decoder bias
residual_sae.b_dec.data = geometric_median(x_resid).to(residual_sae.b_dec.dtype)

smooth_l2_loss_r = 0
total_residual_time = 0
step_r = 0

while True:
    t0 = time.time()

    with autocast_ctx:
        f_r, post_relu_r = residual_sae.encode(x_resid, return_topk=True, use_threshold=False)
        x_hat_r = residual_sae.decode(f_r)

        residual_r = x_resid - x_hat_r
        l2_loss_r = residual_r.pow(2).sum(dim=-1).mean()

        batch_size = x_resid.shape[0]
        did_fire_r = (f_r != 0).any(dim=0)
        residual_tokens_since_fired += batch_size
        residual_tokens_since_fired[did_fire_r] = 0

        dead_r = residual_tokens_since_fired >= DEAD_FEATURE_THRESHOLD
        n_dead_r = dead_r.sum().item()
        auxk_loss_r = t.tensor(0.0, device=device)

        if n_dead_r > 0 and AUXK_ALPHA > 0:
            k_aux_r = min(ACTIVATION_DIM // 2, n_dead_r)
            auxk_latents_r = t.where(dead_r[None], post_relu_r, -t.inf)
            auxk_acts_r, auxk_idx_r = auxk_latents_r.topk(k_aux_r, sorted=False)
            buf_r = t.zeros_like(post_relu_r)
            auxk_sparse_r = buf_r.scatter_(dim=-1, index=auxk_idx_r, src=auxk_acts_r)
            x_aux_r = residual_sae.decoder(auxk_sparse_r)
            l2_aux_r = (residual_r.detach().float() - x_aux_r.float()).pow(2).sum(dim=-1).mean()
            resid_mu_r = residual_r.detach().mean(dim=0, keepdim=True)
            loss_denom_r = (residual_r.detach().float() - resid_mu_r.float()).pow(2).sum(dim=-1).mean()
            auxk_loss_r = (l2_aux_r / loss_denom_r).nan_to_num(0.0)

        loss_r = l2_loss_r + AUXK_ALPHA * auxk_loss_r

    loss_r.backward()

    if residual_sae.decoder.weight.grad is not None:
        remove_gradient_parallel_to_decoder_directions(
            residual_sae.decoder.weight, residual_sae.decoder.weight.grad,
            ACTIVATION_DIM, RESIDUAL_DICT_SIZE,
        )
    t.nn.utils.clip_grad_norm_(residual_sae.parameters(), 1.0)

    residual_optimizer.step()
    residual_optimizer.zero_grad()

    set_decoder_norm_to_unit_norm(residual_sae.decoder.weight.data, ACTIVATION_DIM, RESIDUAL_DICT_SIZE)

    if step_r > THRESHOLD_START_STEP:
        with t.no_grad():
            active_r = f_r[f_r > 0]
            if active_r.numel() > 0:
                min_act_r = active_r.min().float()
                if residual_sae.threshold < 0:
                    residual_sae.threshold.fill_(min_act_r)
                else:
                    residual_sae.threshold.lerp_(min_act_r, 1 - THRESHOLD_BETA)

    progress_r = min(total_residual_time / RESIDUAL_BUDGET, 1.0) if RESIDUAL_BUDGET > 0 else 0
    lrm_r = get_lr_multiplier(progress_r)
    for pg in residual_optimizer.param_groups:
        pg["lr"] = residual_lr * lrm_r

    # Get next residual batch (in whitened space if whitening enabled)
    z = apply_whiten(next(loader).to(device=device, dtype=t.bfloat16) / norm_factor)
    with t.no_grad():
        z_hat_primary = sae(z)
    x_resid = z - z_hat_primary

    t1 = time.time()
    dt = t1 - t0
    if step_r > 5:
        total_residual_time += dt

    l2_val_r = l2_loss_r.item()
    ema_beta = 0.95
    smooth_l2_loss_r = ema_beta * smooth_l2_loss_r + (1 - ema_beta) * l2_val_r
    debiased_r = smooth_l2_loss_r / (1 - ema_beta ** (step_r + 1))
    pct_r = 100 * progress_r
    remaining_r = max(0, RESIDUAL_BUDGET - total_residual_time)

    if step_r % 500 == 0:
        print(f"[residual] step {step_r:06d} ({pct_r:.1f}%) | l2: {debiased_r:.4f} | auxk: {auxk_loss_r.item():.4f} | "
              f"dead: {n_dead_r} | lrm: {lrm_r:.3f} | dt: {dt*1000:.0f}ms | remaining: {remaining_r:.0f}s")

    if l2_val_r > 1e6:
        print("FAIL: residual loss exploded")
        exit(1)

    step_r += 1
    if step_r > 5 and total_residual_time >= RESIDUAL_BUDGET:
        break

residual_steps = step_r
print(f"[residual] Done: {residual_steps} steps in {total_residual_time:.1f}s")

# ---------------------------------------------------------------------------
# Combine for evaluation
# ---------------------------------------------------------------------------

total_steps = primary_steps + residual_steps
total_training_time = primary_time + total_residual_time
boosted = BoostedSAE(sae, residual_sae)

# Wrap with soft whitening for evaluation (so it operates on raw activations)
if whiten_P is not None:
    boosted = SoftWhitenedSAE(boosted, whiten_P, whiten_P_inv, whiten_mean)

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

print("\nRunning evaluation...")
eval_loader = make_activation_loader(LAYER, DEVICE_BATCH_SIZE)

with autocast_ctx:
    results = evaluate_sae(
        boosted, eval_loader,
        model=model, submodule=submodule,
        device=device, norm_factor=norm_factor,
    )

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

t_end = time.time()
peak_vram_mb = t.cuda.max_memory_allocated() / 1024 / 1024

print("---")
if _args.tag:
    print(f"tag:                     {_args.tag}")
print(f"gpu:                     {GPU}")
print(f"frac_variance_explained: {results.get('frac_variance_explained', -1):.6f}")
print(f"frac_recovered:          {results.get('frac_recovered', -1):.6f}")
print(f"l0:                      {results.get('l0', -1):.6f}")
print(f"frac_alive:              {results.get('frac_alive', -1):.6f}")
print(f"l2_loss:                 {results.get('l2_loss', -1):.6f}")
print(f"cossim:                  {results.get('cossim', -1):.6f}")
print(f"training_seconds:        {total_training_time:.1f}")
print(f"total_seconds:           {t_end - t_start:.1f}")
print(f"peak_vram_mb:            {peak_vram_mb:.1f}")
print(f"num_steps:               {total_steps}")
print(f"layer:                   {LAYER}")
print(f"dict_size:               {boosted.dict_size}")
print(f"k:                       {K}")
print(f"expansion:               {EXPANSION}")
print(f"boost_k:                 {BOOST_K}")
print(f"boost_expansion:         {BOOST_EXPANSION}")
print(f"boost_split:             {BOOST_SPLIT}")
print(f"whiten_eps:              {WHITEN_EPS}")

# ---------------------------------------------------------------------------
# Save trained SAE
# ---------------------------------------------------------------------------

save_path = _args.save_path
if save_path is None:
    save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"sae_layer{LAYER}.pt")

t.save({
    'config': {
        'model_name': MODEL_NAME,
        'activation_dim': ACTIVATION_DIM,
        'layer': LAYER,
        'expansion': EXPANSION,
        'k': K,
        'boost_k': BOOST_K,
        'boost_expansion': BOOST_EXPANSION,
        'boost_split': BOOST_SPLIT,
        'whiten_eps': WHITEN_EPS,
        'norm_factor': norm_factor,
    },
    'primary_state_dict': sae.state_dict(),
    'residual_state_dict': residual_sae.state_dict(),
    'whiten_P': whiten_P,
    'whiten_P_inv': whiten_P_inv,
    'whiten_mean': whiten_mean,
}, save_path)
print(f"Saved SAE to {save_path}")
