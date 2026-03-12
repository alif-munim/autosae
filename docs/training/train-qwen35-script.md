# train_qwen35.py Reference

Training script for Top-K SAEs on Qwen3.5-0.8B using The Pile. Located at repo root.

## Usage

```bash
# Single layer (default: layer 12, GPU 0):
LD_PRELOAD=/opt/conda/lib/libstdc++.so.6 python train_qwen35.py --layer 12

# All 8 GPUs, evenly-spaced layers:
LD_PRELOAD=/opt/conda/lib/libstdc++.so.6 python train_qwen35.py --all-layers

# Custom layers:
LD_PRELOAD=/opt/conda/lib/libstdc++.so.6 python train_qwen35.py --layers 0 4 8 12 16 20

# Override token budget:
LD_PRELOAD=/opt/conda/lib/libstdc++.so.6 python train_qwen35.py --all-layers --tokens 500000000
```

## CLI Arguments

| Argument | Default | Description |
|---|---|---|
| `--layer` | 12 | Layer to train on (0-23) |
| `--layers` | — | Train multiple layers in parallel |
| `--all-layers` | — | Train 8 evenly-spaced layers across all GPUs |
| `--gpu` | 0 | GPU index for single-layer mode |
| `--tokens` | 100,000,000 | Number of tokens to train on |
| `--k` | 64 | Active features per token |
| `--expansion` | 16 | Dictionary expansion factor |
| `--save-dir` | `./sae_qwen35_checkpoints` | Checkpoint directory |

## Implementation Notes

- Loads model via `AutoModelForCausalLM` + wraps with nnsight (workaround for VLM config issue)
- Uses `remove_bos=True` and `max_activation_norm_multiple=10` for Qwen
- `normalize_activations=True` for hyperparameter transfer
- `autocast_dtype=t.bfloat16` for speed
- LR auto-selected via TopK paper scaling
- Checkpoints at 25%, 50%, 75% of training
- Multi-layer mode uses `subprocess.Popen` — each child is a fully independent training process

## LD_PRELOAD Requirement

Qwen3.5 uses GatedDeltaNet which requires `causal-conv1d` and `flash-linear-attention`. These packages need a newer libstdc++ than the system provides. `LD_PRELOAD=/opt/conda/lib/libstdc++.so.6` makes the conda version available.
