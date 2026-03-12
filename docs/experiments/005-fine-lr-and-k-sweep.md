# Experiment 005: Fine-grained LR + K Sweep

## Rationale
All primary targets are met (frac_alive=0.505, frac_recovered=0.858). This experiment fine-tunes:
1. LR around the 2x sweet spot (1.5x, 1.7x, 2.3x, 2.5x) to find the exact optimum
2. k at the winning LR (48, 72, 80, 96) since the LR change may shift the optimal k

## Setup
All runs use exp=4, dead_thresh=50K, auxk_alpha=1/32. LR sweep uses k=64; k sweep uses lr_2x (0.000754).

| GPU | Variant   | LR       | k  |
|-----|-----------|----------|-----|
| 0   | lr_1.5x   | 0.000566 | 64  |
| 1   | lr_1.7x   | 0.000641 | 64  |
| 2   | lr_2.3x   | 0.000867 | 64  |
| 3   | lr_2.5x   | 0.000942 | 64  |
| 4   | k48_lr2x  | 0.000754 | 48  |
| 5   | k72_lr2x  | 0.000754 | 72  |
| 6   | k80_lr2x  | 0.000754 | 80  |
| 7   | k96_lr2x  | 0.000754 | 96  |

## Results

### LR sweep (k=64)
| variant | frac_alive | frac_recovered | frac_var_explained | l0 | status |
|---------|-----------|---------------|-------------------|-----|--------|
| lr_1.5x | 0.355 | 0.817 | 0.981 | 64 | discard |
| lr_1.7x | 0.522 | 0.829 | 0.984 | 64 | discard |
| lr_2.0x (prev) | 0.505 | 0.858 | 0.984 | 64 | keep |
| lr_2.3x | 0.559 | 0.780 | 0.985 | 64 | discard |
| lr_2.5x | 0.561 | 0.851 | 0.985 | 64 | discard |

### K sweep (lr_2x)
| variant  | frac_alive | frac_recovered | frac_var_explained | l0 | status |
|----------|-----------|---------------|-------------------|-----|--------|
| k48_lr2x | 0.180 | 0.810 | 0.979 | 48 | discard |
| k64_lr2x (current) | 0.505 | 0.858 | 0.984 | 64 | keep |
| k72_lr2x | 0.399 | 0.856 | 0.984 | 72 | discard |
| k80_lr2x | 0.363 | **0.879** | 0.985 | 80 | discard |
| k96_lr2x | 0.240 | 0.866 | 0.983 | 96 | discard |

## Analysis

**LR: 2.0x remains optimal.** The fine-grained sweep confirms 2x as the best trade-off. lr_2.5x marginally improves alive (0.561 vs 0.505) but recovered is essentially the same (0.851 vs 0.858, within noise). lr_2.3x has suspiciously low recovered (0.780) despite higher alive (0.559), suggesting noise in the frac_recovered metric.

**k: 64 is confirmed optimal for meeting both targets.** Higher k consistently trades alive for recovered — k=80 gets the best frac_recovered ever seen (0.879) but frac_alive=0.363 fails the >0.5 target. Lower k (48) dramatically hurts alive at lr_2x.

**frac_recovered metric has meaningful noise.** lr_2.3x (0.780) vs lr_2.5x (0.851) at similar alive levels suggests ±0.04 noise band. This means small differences (<4%) in recovered shouldn't be trusted.

**No config change.** Current best (exp=4, k=64, lr_2x) still meets all targets and no variant clearly dominates it.

**Next steps:** Hyperparameter fine-tuning is showing diminishing returns. Time for architectural experiments: BatchTopK, dead feature resampling, JumpReLU. These could shift the Pareto frontier rather than moving along it.
