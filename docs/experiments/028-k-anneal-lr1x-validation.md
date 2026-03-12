# Experiment 028: K-Anneal and LR 1x Validation

## Rationale
Exp027 found two promising variants:
- **k_anneal_120**: Start k=120, anneal to k=80. rec=0.888, alive=0.977 (single run)
- **lr_1x**: Auto LR (3.77e-4, half of current 2x). rec=0.881, alive=0.984 (single run)

Both are within the noise band of baseline (rec=0.869±0.021, alive=0.973±0.008), so need 4-seed validation each to test significance.

## Setup
| GPU | Variant | Seed |
|-----|---------|------|
| 0 | k_anneal_120 | 42 |
| 1 | k_anneal_120 | 43 |
| 2 | k_anneal_120 | 44 |
| 3 | k_anneal_120 | 45 |
| 4 | lr_1x | 42 |
| 5 | lr_1x | 43 |
| 6 | lr_1x | 44 |
| 7 | lr_1x | 45 |

## Results

**k_anneal_120 (4 seeds):**
| Seed | rec | alive | L0 |
|------|-----|-------|-----|
| 42 | 0.903 | 0.955 | 80.2 |
| 43 | 0.906 | 0.978 | 79.8 |
| 44 | 0.883 | 0.939 | 80.2 |
| 45 | 0.871 | 0.964 | 80.2 |
| **Mean** | **0.891** | **0.959** | 80.1 |

**lr_1x (4 seeds):**
| Seed | rec | alive | L0 |
|------|-----|-------|-----|
| 42 | 0.886 | 0.993 | 79.1 |
| 43 | 0.910 | 0.987 | 79.4 |
| 44 | 0.900 | 0.964 | 79.7 |
| 45 | 0.872 | 0.978 | 79.2 |
| **Mean** | **0.892** | **0.981** | 79.4 |

**Baseline (8 seeds, exp024):** rec=0.876±0.019, alive=0.972±0.008

## Statistical Analysis
- **lr_1x rec**: +0.016 vs baseline, t=1.43, p=0.19 (not significant)
- **lr_1x alive**: +0.008 vs baseline, t=1.22, p=0.28 (not significant)
- **k_anneal_120 rec**: +0.015, alive: -0.014 (tradeoff along Pareto frontier)

## Decision: NOT SIGNIFICANT
Both variants show suggestive improvements but fail statistical significance. k_anneal_120 trades alive for rec. lr_1x has slightly better both but within noise.
