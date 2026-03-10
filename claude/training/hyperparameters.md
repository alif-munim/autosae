# Training Hyperparameters

## Current Best: BatchTopK SAE

### Candidate config (exp=2, validated in exp034/036)

| Parameter | Value | Notes |
|---|---|---|
| Architecture | `BatchTopKSAE` | Batch-level top-k selection |
| `expansion` | 2 | dict_size = 2 * 1152 = 2304 |
| `k` | 80 | 3.5% of dict_size — high ratio gives better gradient signal |
| `lr` | 7.54e-4 | 2x auto-LR for exp=4, works well across expansions |
| `auxk_alpha` | 1/32 | Auxiliary loss for dead features |
| `warmup_ratio` | 0.05 | Linear LR warmup (default) |
| `warmdown_ratio` | 0.3 | Linear LR decay — free win (+3.4% recovered) |
| `DEAD_FEATURE_THRESHOLD` | 50,000 | Essential for 5-min budget (was 10M) |
| `out_batch_size` | 8192 | SAE training batch size |
| Training budget | 5 min wall clock | Fixed constraint |

**Metrics (8 seeds, layer 13):** alive=0.969+-0.012, recovered=0.885+-0.014, var=0.984, L0=78.8

### Committed config (exp=3, committed in exp024)

| Parameter | Value | Notes |
|---|---|---|
| `expansion` | 3 | dict_size = 3 * 1152 = 3456 |
| `k` | 80 | 2.3% of dict_size |
| All other params | Same as above | |

**Metrics (8 seeds, layer 13):** alive=0.973+-0.008, recovered=0.869+-0.021, var=0.986, L0=79.3

## Key Insights

1. **BatchTopK >> TopK**: Batch-level selection eliminates alive-k tradeoff (alive: 0.505 -> 0.868)
2. **Lower expansion = higher alive**: 16->8->4->3->2 maps to alive 0.008->0.084->0.547->0.973->0.969
3. **k/dict_size ratio matters**: Higher ratio (3.5% at exp=2 vs 2.3% at exp=3) gives features more gradient signal per step
4. **LR 2x auto**: Critical for recovered (0.772 -> 0.858). The auto formula is `2e-4 / sqrt(dict_size / 2^14)`.
5. **Warmdown 0.3**: Free win for recovered (+3.4%) with negligible alive cost. Sweet spot is 0.25-0.35.
6. **Dead threshold 50K**: Essential fix for 5-min budget. Default 10M means auxk loss never engages.
7. **Noise band**: rec +-0.014 (exp=2), +-0.021 (exp=3); alive +-0.012. Most single-run deltas are within noise.

## LR Auto-Selection

When `lr=None` in TopK/BatchTopK trainers, the learning rate is computed as:
```
lr = 2e-4 / sqrt(dict_size / 2^14)
```
For dict_size=2304 (exp=2): auto-lr = 5.33e-4. We use 7.54e-4 (approx 1.4x auto).
For dict_size=3456 (exp=3): auto-lr = 4.35e-4. We use 7.54e-4 (approx 1.7x auto).

## Cross-Layer Performance (exp=2 k=80)

| Layer | rec | alive | var | All targets met |
|-------|-----|-------|-----|-----------------|
| 0 | 0.824 | 0.997 | 0.991 | NO (rec) |
| 4 | 0.884 | 0.947 | 0.993 | YES |
| 7 | 0.955 | 0.818 | 0.994 | YES |
| 10 | 0.947 | 0.919 | 0.993 | YES |
| 13 | 0.885* | 0.969* | 0.984 | YES |
| 17 | 0.921 | 1.000 | 0.954 | YES |
| 21 | 0.929 | 1.000 | 0.900 | NO (var) |
| 25 | 0.885 | 1.000 | 0.814 | NO (var) |

*Layer 13 uses exp034 8-seed mean (cross-layer run has cached data artifact)

5/8 layers meet all targets. Late layers (21, 25) have fundamentally low var_explained — not fixable with expansion alone.

## Dataset & Model

- **Model**: Gemma 3 1B IT (`google/gemma-3-1b-it`)
- **Activation dim**: 1152
- **Dataset**: Pile (`monology/pile-uncopyrighted`), streaming
- **Activations**: Pre-cached to disk (~11.5 GB per layer)
- **Context length**: 128 tokens

## Token Budget Guidelines

Total tokens = `steps * out_batch_size`. With 5-min budget:
- ~5,000-6,000 steps typical (depends on activation loading speed)
- ~40-50M tokens per run
- Training loss still decreasing at end — budget is the bottleneck
