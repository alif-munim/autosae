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
    TIME_BUDGET, ACTIVATION_DIM, BATCH_SIZE, DEFAULT_LAYER,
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
K = 80                      # number of active features per token (average for BatchTopK)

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
    return p.parse_args()

_args = parse_args()
if _args.gpu is not None: GPU = _args.gpu
if _args.expansion is not None: EXPANSION = _args.expansion
if _args.k is not None: K = _args.k
if _args.lr is not None: LR = _args.lr if _args.lr != 0 else None
if _args.auxk_alpha is not None: AUXK_ALPHA = _args.auxk_alpha
if _args.warmup_ratio is not None: WARMUP_RATIO = _args.warmup_ratio
if _args.warmdown_ratio is not None: WARMDOWN_RATIO = _args.warmdown_ratio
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
print(f"BatchTopK SAE config: layer={LAYER}, dict_size={DICT_SIZE}, k={K}, lr={lr:.6f}")

sae = BatchTopKSAE(ACTIVATION_DIM, DICT_SIZE, K).to(device)
num_params = sum(p.numel() for p in sae.parameters())
print(f"SAE parameters: {num_params:,} ({num_params/1e6:.1f}M)")

# Optimizer
optimizer = t.optim.Adam(sae.parameters(), lr=lr, betas=(0.9, 0.999))

# Load LM for final evaluation
model, submodule = get_model_and_submodule(LAYER, device)

# Dead feature tracking
num_tokens_since_fired = t.zeros(DICT_SIZE, dtype=t.long, device=device)

# Prefetch first batch
x = next(loader).to(device=device, dtype=t.bfloat16) / norm_factor

print(f"Time budget: {TIME_BUDGET}s")
print(f"Norm factor: {norm_factor:.4f}")

# Schedules (all based on progress = training_time / TIME_BUDGET)

def get_lr_multiplier(progress):
    if progress < WARMUP_RATIO:
        return progress / WARMUP_RATIO if WARMUP_RATIO > 0 else 1.0
    elif progress < 1.0 - WARMDOWN_RATIO:
        return 1.0
    else:
        cooldown = (1.0 - progress) / WARMDOWN_RATIO
        return cooldown * 1.0 + (1 - cooldown) * FINAL_LR_FRAC

# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

t_start_training = time.time()
smooth_l2_loss = 0
total_training_time = 0
step = 0

while True:
    t0 = time.time()

    # --- Forward pass ---
    with autocast_ctx:
        # BatchTopK: use_threshold=False for batch-level selection during training
        f, post_relu = sae.encode(x, return_topk=True, use_threshold=False)
        x_hat = sae.decode(f)

        # Reconstruction loss
        residual = x - x_hat
        l2_loss = residual.pow(2).sum(dim=-1).mean()

        # Update dead feature tracking — use which features actually fired
        batch_size = x.shape[0]
        did_fire = (f != 0).any(dim=0)
        num_tokens_since_fired += batch_size
        num_tokens_since_fired[did_fire] = 0

        # Auxiliary loss for dead features
        dead = num_tokens_since_fired >= DEAD_FEATURE_THRESHOLD
        n_dead = dead.sum().item()
        auxk_loss = t.tensor(0.0, device=device)

        if n_dead > 0 and AUXK_ALPHA > 0:
            k_aux = min(ACTIVATION_DIM // 2, n_dead)
            auxk_latents = t.where(dead[None], post_relu, -t.inf)
            auxk_acts, auxk_idx = auxk_latents.topk(k_aux, sorted=False)
            buf = t.zeros_like(post_relu)
            auxk_sparse = buf.scatter_(dim=-1, index=auxk_idx, src=auxk_acts)
            x_aux = sae.decoder(auxk_sparse)  # decoder only, no bias
            l2_aux = (residual.detach().float() - x_aux.float()).pow(2).sum(dim=-1).mean()
            resid_mu = residual.detach().mean(dim=0, keepdim=True)
            loss_denom = (residual.detach().float() - resid_mu.float()).pow(2).sum(dim=-1).mean()
            auxk_loss = (l2_aux / loss_denom).nan_to_num(0.0)

        loss = l2_loss + AUXK_ALPHA * auxk_loss

    # --- Backward + optimizer step ---
    loss.backward()

    # Gradient projection: remove component parallel to decoder directions
    if sae.decoder.weight.grad is not None:
        remove_gradient_parallel_to_decoder_directions(
            sae.decoder.weight, sae.decoder.weight.grad,
            ACTIVATION_DIM, DICT_SIZE,
        )
    t.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)

    optimizer.step()
    optimizer.zero_grad()

    # Decoder norm constraint: renormalize to unit norm
    set_decoder_norm_to_unit_norm(sae.decoder.weight.data, ACTIVATION_DIM, DICT_SIZE)

    # Update inference threshold via EMA
    if step > THRESHOLD_START_STEP:
        with t.no_grad():
            active = f[f > 0]
            if active.numel() > 0:
                min_act = active.min().float()
                if sae.threshold < 0:
                    sae.threshold.fill_(min_act)
                else:
                    sae.threshold.lerp_(min_act, 1 - THRESHOLD_BETA)

    # Initialize decoder bias on first step (geometric median)
    if step == 0:
        sae.b_dec.data = geometric_median(x).to(sae.b_dec.dtype)

    # LR schedule
    progress = min(total_training_time / TIME_BUDGET, 1.0) if TIME_BUDGET > 0 else 0
    lrm = get_lr_multiplier(progress)
    for pg in optimizer.param_groups:
        pg["lr"] = lr * lrm

    # Prefetch next batch
    x = next(loader).to(device=device, dtype=t.bfloat16) / norm_factor

    t1 = time.time()
    dt = t1 - t0

    if step > 5:
        total_training_time += dt

    # Logging
    l2_val = l2_loss.item()
    ema_beta = 0.95
    smooth_l2_loss = ema_beta * smooth_l2_loss + (1 - ema_beta) * l2_val
    debiased = smooth_l2_loss / (1 - ema_beta ** (step + 1))
    pct = 100 * progress
    remaining = max(0, TIME_BUDGET - total_training_time)

    if step % 500 == 0:
        print(f"step {step:06d} ({pct:.1f}%) | l2: {debiased:.4f} | auxk: {auxk_loss.item():.4f} | "
              f"dead: {n_dead} | lrm: {lrm:.3f} | dt: {dt*1000:.0f}ms | remaining: {remaining:.0f}s")

    # Fast fail
    if l2_val > 1e6:
        print("FAIL: loss exploded")
        exit(1)

    step += 1

    if step > 5 and total_training_time >= TIME_BUDGET:
        break

print(f"\nTraining done: {step} steps in {total_training_time:.1f}s")

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

print("\nRunning evaluation...")
eval_loader = make_activation_loader(LAYER, DEVICE_BATCH_SIZE)

with autocast_ctx:
    results = evaluate_sae(
        sae, eval_loader,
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
print(f"num_steps:               {step}")
print(f"layer:                   {LAYER}")
print(f"dict_size:               {DICT_SIZE}")
print(f"k:                       {K}")
print(f"expansion:               {EXPANSION}")
