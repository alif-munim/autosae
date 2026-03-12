# Experiment 034: exp=2 k=80 Multi-Seed Validation

## Rationale
exp033 found exp=2 k=80 with rec=0.891, alive=0.971 — potentially better than our exp=3 k=80 baseline (rec=0.869, alive=0.973). Need 8-seed validation.

Higher k/dict ratio (80/2304 = 3.47% vs 80/3456 = 2.31%) gives each feature more gradient signal per training step.

## Setup
8 seeds (42-49) of exp=2, k=80, LR=7.54e-4, warmdown=0.3

## Results
| Seed | rec | alive | L0 | var |
|------|-----|-------|-----|-----|
| 42 | 0.905 | 0.962 | 79.2 | 0.984 |
| 43 | 0.875 | 0.987 | 77.9 | 0.984 |
| 44 | 0.878 | 0.954 | 79.2 | 0.984 |
| 45 | 0.890 | 0.970 | 79.2 | 0.984 |
| 46 | 0.904 | 0.981 | 78.2 | 0.985 |
| 47 | 0.886 | 0.977 | 78.6 | 0.983 |
| 48 | 0.872 | 0.961 | 78.8 | 0.984 |
| 49 | 0.868 | 0.958 | 78.9 | 0.984 |
| **Mean** | **0.885 ± 0.014** | **0.969 ± 0.012** | **78.8** | **0.984** |

## Comparison vs baseline (exp=3 k=80, 8-seed from exp024)
| Metric | exp=3 k=80 | exp=2 k=80 | Delta | t-stat |
|--------|-----------|-----------|-------|--------|
| rec | 0.869 ± 0.021 | 0.885 ± 0.014 | +0.016 | t=1.77, p≈0.05 |
| alive | 0.973 ± 0.008 | 0.969 ± 0.012 | -0.004 | t=0.82, n.s. |
| dict_size | 3456 | 2304 | -33% | |
| seeds > 0.85 | 6/8 | **8/8** | more reliable | |
| min rec | 0.845 | 0.868 | +0.023 | |

## Decision: PROMISING (p≈0.05)
Marginal but consistent improvement. Key advantages:
1. All 8 seeds above 0.85 target (vs 6/8 at exp=3)
2. Better worst-case rec (0.868 vs 0.845)
3. 33% fewer features (simpler for downstream analysis)
4. Rec improvement p≈0.05 (one-tailed)

Proceeding with exp=2 k=80 LR/k/warmdown optimization (exp035).
