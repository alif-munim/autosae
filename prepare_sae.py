"""
One-time data preparation for SAE autoresearch experiments.
Caches LLM activations to disk and provides runtime utilities for training and evaluation.

Usage:
    python prepare_sae.py                    # full prep (default: Gemma 3 1B IT, layer 13)
    python prepare_sae.py --num-shards 5     # fewer shards for testing
    python prepare_sae.py --layer 7          # different layer

Activations are stored in ~/.cache/dictionary_learning/activations/<model>/layer_<N>/
"""

import os
import sys
import time
import json
import argparse

import torch as t

# ---------------------------------------------------------------------------
# Constants (fixed, do not modify)
# ---------------------------------------------------------------------------

TIME_BUDGET = 300          # training time budget in seconds (5 minutes)
EVAL_BATCHES = 20          # number of batches for final evaluation
BATCH_SIZE = 8192          # SAE training batch size
MODEL_NAME = "google/gemma-3-1b-it"
DEFAULT_LAYER = 13
ACTIVATION_DIM = 1152      # hidden_size of Gemma 3 1B IT

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CACHE_DIR = os.environ.get("SAE_CACHE_DIR", os.path.join(
    "/mnt/custom-file-systems/efs/fs-0049217cdf69186d7_fsap-0fa7145b64eaa046b",
    "autoresearch", "activation_cache",
))
SHARD_SIZE = 500_000       # activations per shard file
DEFAULT_NUM_SHARDS = 10    # 10 shards = 5M activations (~11.5 GB on disk)

# ---------------------------------------------------------------------------
# Activation caching
# ---------------------------------------------------------------------------

def get_activation_dir(layer=DEFAULT_LAYER):
    slug = MODEL_NAME.replace("/", "_")
    return os.path.join(CACHE_DIR, "activations", slug, f"layer_{layer}")


def _compute_norm_factor(act_dir):
    """Compute activation normalization factor from first shard."""
    nf_path = os.path.join(act_dir, "norm_factor.json")
    if os.path.exists(nf_path):
        return
    shard_path = os.path.join(act_dir, "shard_0000.pt")
    shard = t.load(shard_path, map_location="cpu")
    mean_sq_norm = t.mean(t.sum(shard.float() ** 2, dim=1)).item()
    nf = mean_sq_norm ** 0.5
    with open(nf_path, "w") as f:
        json.dump({"norm_factor": nf, "mean_squared_norm": mean_sq_norm}, f)
    print(f"  Norm factor: {nf:.4f}")


def cache_activations(layer=DEFAULT_LAYER, num_shards=DEFAULT_NUM_SHARDS, gpu=0):
    """Run LM forward passes and save activation tensors to disk."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from nnsight import LanguageModel

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from dictionary_learning.utils import hf_dataset_to_generator
    from dictionary_learning.buffer import ActivationBuffer

    device = f"cuda:{gpu}"
    act_dir = get_activation_dir(layer)
    os.makedirs(act_dir, exist_ok=True)

    existing = sorted(f for f in os.listdir(act_dir)
                      if f.startswith("shard_") and f.endswith(".pt"))
    if len(existing) >= num_shards:
        print(f"Activations: {len(existing)} shards already cached at {act_dir}")
        _compute_norm_factor(act_dir)
        return

    print(f"Loading {MODEL_NAME} for activation caching...")
    local_only = os.path.isdir(os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub", f"models--{MODEL_NAME.replace('/', '--')}"))
    torch_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=t.bfloat16, device_map=device, local_files_only=local_only,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=local_only)
    model = LanguageModel(torch_model, tokenizer=tokenizer)
    submodule = model.model.layers[layer]

    data = hf_dataset_to_generator("monology/pile-uncopyrighted")
    buffer = ActivationBuffer(
        data=data, model=model, submodule=submodule,
        d_submodule=ACTIVATION_DIM, n_ctxs=30_000, ctx_len=128,
        refresh_batch_size=128, out_batch_size=BATCH_SIZE, device=device,
    )

    print(f"Caching activations for layer {layer} ({num_shards} shards, {SHARD_SIZE:,} each)...")
    t0 = time.time()

    for shard_idx in range(num_shards):
        shard_path = os.path.join(act_dir, f"shard_{shard_idx:04d}.pt")
        if os.path.exists(shard_path):
            print(f"  Shard {shard_idx} already exists, skipping")
            continue

        acts = []
        collected = 0
        while collected < SHARD_SIZE:
            batch = next(buffer).cpu()
            acts.append(batch)
            collected += batch.shape[0]

        shard = t.cat(acts, dim=0)[:SHARD_SIZE]
        t.save(shard, shard_path)
        elapsed = time.time() - t0
        print(f"  Saved shard {shard_idx}: {shard.shape} ({elapsed:.0f}s elapsed)")

    _compute_norm_factor(act_dir)
    total = time.time() - t0
    print(f"\nDone! {num_shards} shards cached at {act_dir} ({total:.0f}s)")

# ---------------------------------------------------------------------------
# Runtime utilities (imported by train_sae.py)
# ---------------------------------------------------------------------------

def load_norm_factor(layer=DEFAULT_LAYER):
    """Load the cached activation normalization factor."""
    path = os.path.join(get_activation_dir(layer), "norm_factor.json")
    with open(path) as f:
        return json.load(f)["norm_factor"]


def make_activation_loader(layer=DEFAULT_LAYER, batch_size=BATCH_SIZE):
    """
    Infinite shuffled iterator over cached activations.
    Returns raw (unnormalized) bf16 tensors on CPU.
    The training script is responsible for normalization and GPU transfer.
    """
    act_dir = get_activation_dir(layer)
    shard_files = sorted(f for f in os.listdir(act_dir)
                         if f.startswith("shard_") and f.endswith(".pt"))
    assert len(shard_files) > 0, (
        f"No cached activations at {act_dir}. Run: python prepare_sae.py"
    )

    print(f"Loading {len(shard_files)} activation shards from {act_dir}...")
    shards = []
    for f in shard_files:
        shards.append(t.load(os.path.join(act_dir, f), map_location="cpu"))
    all_acts = t.cat(shards, dim=0)
    del shards
    n = all_acts.shape[0]
    print(f"Loaded {n:,} activations, shape {all_acts.shape}")

    while True:
        perm = t.randperm(n)
        for i in range(0, n - batch_size + 1, batch_size):
            yield all_acts[perm[i:i + batch_size]]


def get_model_and_submodule(layer=DEFAULT_LAYER, device="cuda:0"):
    """Load the LM and return (model, submodule) for evaluation."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from nnsight import LanguageModel

    print(f"Loading {MODEL_NAME} for evaluation...")
    local_only = os.path.isdir(os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub", f"models--{MODEL_NAME.replace('/', '--')}"))
    torch_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=t.bfloat16, device_map=device, local_files_only=local_only,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=local_only)
    model = LanguageModel(torch_model, tokenizer=tokenizer)
    submodule = model.model.layers[layer]
    return model, submodule


def get_text_batch(n=32):
    """Get a batch of text strings for loss_recovered evaluation."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from dictionary_learning.utils import hf_dataset_to_generator
    gen = hf_dataset_to_generator("monology/pile-uncopyrighted")
    return [next(gen) for _ in range(n)]

# ---------------------------------------------------------------------------
# Evaluation (DO NOT CHANGE -- this is the fixed metric)
# ---------------------------------------------------------------------------

@t.no_grad()
def evaluate_sae(sae, cached_loader, model=None, submodule=None,
                 device="cuda:0", norm_factor=1.0, n_batches=EVAL_BATCHES):
    """
    Evaluate an SAE on cached activations. Returns metrics dict.

    The SAE is expected to be trained on normalized activations (divided by norm_factor).
    This function normalizes the raw cached activations before computing reconstruction metrics.

    If model and submodule are provided, also computes loss_recovered by temporarily
    scaling the SAE biases for raw-activation evaluation via nnsight intervention.

    Required SAE interface:
        - forward(x, output_features=True) -> (x_hat, features)
        - .dict_size: int attribute
        - .scale_biases(float) method (only needed for loss_recovered)
    """
    sae.eval()

    totals = {k: 0.0 for k in [
        "frac_variance_explained", "l0", "l2_loss", "cossim"
    ]}
    active_features = t.zeros(sae.dict_size, dtype=t.float32, device=device)

    for _ in range(n_batches):
        x_raw = next(cached_loader).to(device=device, dtype=t.bfloat16)
        x = x_raw / norm_factor

        x_hat, f = sae(x, output_features=True)
        xf, xhf = x.float(), x_hat.float()

        # L0
        totals["l0"] += (f != 0).float().sum(dim=-1).mean().item()

        # Variance explained
        total_var = t.var(xf, dim=0).sum()
        resid_var = t.var(xf - xhf, dim=0).sum()
        totals["frac_variance_explained"] += (1 - resid_var / total_var).item()

        # L2 loss
        totals["l2_loss"] += t.linalg.norm(xf - xhf, dim=-1).mean().item()

        # Cosine similarity
        xn = xf / t.linalg.norm(xf, dim=-1, keepdim=True).clamp_min(1e-8)
        xhn = xhf / t.linalg.norm(xhf, dim=-1, keepdim=True).clamp_min(1e-8)
        totals["cossim"] += (xn * xhn).sum(dim=-1).mean().item()

        # Track which features are alive
        active_features += (f != 0).float().sum(dim=0)

    results = {k: v / n_batches for k, v in totals.items()}
    results["frac_alive"] = (active_features > 0).float().mean().item()

    # Loss recovered (requires the full LM)
    if model is not None and submodule is not None:
        try:
            sae.scale_biases(norm_factor)

            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from dictionary_learning.evaluation import loss_recovered as lr_fn

            texts = get_text_batch(32)
            loss_orig, loss_recon, loss_zero = lr_fn(
                texts, model, submodule, sae, max_len=128,
            )
            frac_rec = ((loss_recon - loss_zero) / (loss_orig - loss_zero)).item()
            results["frac_recovered"] = frac_rec

            sae.scale_biases(1.0 / norm_factor)
        except Exception as e:
            print(f"Warning: loss_recovered failed: {e}")
            results["frac_recovered"] = -1.0
            try:
                sae.scale_biases(1.0 / norm_factor)
            except:
                pass

    sae.train()
    return results

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Cache LLM activations for SAE autoresearch"
    )
    parser.add_argument("--layer", type=int, default=DEFAULT_LAYER,
                        help=f"Layer to cache (0-{DEFAULT_LAYER*2-1})")
    parser.add_argument("--num-shards", type=int, default=DEFAULT_NUM_SHARDS,
                        help=f"Number of shards ({SHARD_SIZE:,} activations each)")
    parser.add_argument("--gpu", type=int, default=0,
                        help="GPU index")
    args = parser.parse_args()

    print(f"Cache directory: {CACHE_DIR}")
    print()
    cache_activations(args.layer, args.num_shards, args.gpu)
