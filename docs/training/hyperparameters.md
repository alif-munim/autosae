# Training Hyperparameters

## Current Best: Boosted BatchTopK SAE (exp039)

Two-phase training: primary SAE on raw activations, then residual SAE on reconstruction errors.

### Primary SAE

| Parameter | Value | Notes |
|---|---|---|
| Architecture | `BatchTopKSAE` | Batch-level top-k selection |
| `expansion` | 2 | dict_size = 2 * 1152 = 2304 |
| `k` | 70 | Active features per token |
| `lr` | 7.54e-4 | 2x auto-LR for exp=4, works across expansions |
| `auxk_alpha` | 1/32 | Auxiliary loss for dead features |
| `warmup_ratio` | 0.015 | Linear LR warmup |
| `warmdown_ratio` | 0.3 | Linear LR decay |
| `DEAD_FEATURE_THRESHOLD` | 50,000 | Essential for 5-min budget |
| Budget | 60% of 5 min = 3 min | `BOOST_SPLIT = 0.6` |

### Residual SAE

| Parameter | Value | Notes |
|---|---|---|
| Architecture | `BatchTopKSAE` | Same architecture, trained on residuals |
| `expansion` | 1 | dict_size = 1 * 1152 = 1152 |
| `k` | 10 | Low k — residuals are simpler |
| `lr` | auto | `2e-4 / sqrt(dict_size / 2^14)` |
| `auxk_alpha` | 1/32 | Same |
| Budget | 40% of 5 min = 2 min | Remaining budget |

### Combined

| Parameter | Value |
|---|---|
| Total dict_size | 3456 (2304 + 1152) |
| Effective L0 | 79.8 (70 primary + ~10 residual) |
| Training budget | 5 min wall clock (fixed constraint) |
| `out_batch_size` | 8192 |

**Metrics (8 seeds, layer 13):** alive=0.992+-0.006, recovered=0.933+-0.008, var=0.986, L0=79.8

### Previous config: Single BatchTopK (exp=2, exp034/036)

**Metrics (8 seeds, layer 13):** alive=0.969+-0.012, recovered=0.885+-0.014, var=0.984, L0=78.8

### Improvement

| Metric | Single SAE | Boosted | Delta | p-value |
|--------|-----------|---------|-------|---------|
| recovered | 0.885+-0.014 | 0.933+-0.008 | +0.048 | <0.0001 |
| alive | 0.969+-0.012 | 0.992+-0.006 | +0.023 | <0.001 |
| var | 0.984 | 0.986 | +0.002 | n.s. |
| L0 | 78.8 | 79.8 | +1.0 | n.s. |

## Key Insights

1. **Boosted SAE is the breakthrough**: Residual SAE captures features critical for downstream loss that the primary misses, even though the l2 improvement is small (0.004->0.0036)
2. **Budget split matters**: 60% primary / 40% residual. Primary needs enough steps for major features; residual has cleaner signal (residuals simpler than raw activations)
3. **BatchTopK >> TopK**: Batch-level selection eliminates alive-k tradeoff (alive: 0.505 -> 0.868)
4. **Lower expansion = higher alive**: 16->8->4->3->2 maps to alive 0.008->0.084->0.547->0.973->0.969
5. **k/dict_size ratio matters**: Higher ratio gives features more gradient signal per step
6. **LR 2x auto**: Critical for recovered (0.772 -> 0.858). Auto formula: `2e-4 / sqrt(dict_size / 2^14)`
7. **Warmdown 0.3**: Free win for recovered (+3.4%). Sweet spot is 0.25-0.35
8. **Dead threshold 50K**: Essential fix for 5-min budget. Default 10M means auxk loss never engages
9. **Noise band**: rec +-0.008 (boosted), +-0.014 (single exp=2), +-0.021 (single exp=3)

## Cross-Layer Performance (boosted SAE, exp040)

| Layer | rec (boosted) | rec (single) | delta | alive | var | All targets |
|-------|--------------|-------------|-------|-------|-----|-------------|
| 0 | **0.987** | 0.824 | +0.163 | 0.996 | 0.993 | YES (was NO) |
| 4 | **0.981** | 0.884 | +0.097 | 0.986 | 0.994 | YES |
| 7 | **0.992** | 0.955 | +0.037 | 0.898 | 0.995 | YES |
| 10 | **0.986** | 0.947 | +0.039 | 0.961 | 0.993 | YES |
| 13 | **0.933*** | 0.885 | +0.048 | 0.992* | 0.986 | YES |
| 17 | **0.963** | 0.921 | +0.042 | 1.000 | 0.956 | YES |
| 21 | **0.956** | 0.929 | +0.027 | 1.000 | 0.906 | YES (was NO) |
| 25 | **0.925** | 0.885 | +0.040 | 1.000 | 0.819 | YES (was NO) |

*Layer 13 uses exp039 8-seed mean (cross-layer run has cached data artifact)

**8/8 layers meet all targets** (was 5/8 with single SAE). Late layers (21, 25) still have low var but now clear rec threshold.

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
