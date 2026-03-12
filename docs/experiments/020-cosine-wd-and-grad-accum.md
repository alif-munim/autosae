# Experiment 020: Cosine Warmdown Validation + Grad Accum LR Compensation

## Rationale
Exp019 found two promising leads:
1. **Cosine warmdown** got rec=0.899 (vs baseline 0.874 mean) — needs multi-seed validation
2. **Grad accum 2x** gave alive=0.984 (vs 0.892) but rec=0.758 — needs LR compensation for fewer optimizer steps

## Setup
| GPU | Variant | Key Change |
|-----|---------|------------|
| 0 | cosine_s42 | Cosine warmdown, seed 42 |
| 1 | cosine_s43 | Cosine warmdown, seed 43 |
| 2 | cosine_s44 | Cosine warmdown, seed 44 |
| 3 | cosine_s45 | Cosine warmdown, seed 45 |
| 4 | ga2_lr1.5x | Grad accum 2 + LR 1.5x (1.131e-3) |
| 5 | ga2_lr2x | Grad accum 2 + LR 2x (1.508e-3) |
| 6 | ga3_lr2x | Grad accum 3 + LR 2x (1.508e-3) |
| 7 | cosine_ga2_lr1.5x | Cosine warmdown + grad accum 2 + LR 1.5x |

## Results

### Cosine warmdown (4 seeds)
| Seed | recovered | alive | var | L0 |
|------|-----------|-------|-----|-----|
| 42 | 0.856 | 0.887 | 0.986 | 79.5 |
| 43 | 0.897 | 0.819 | 0.986 | 79.7 |
| 44 | 0.878 | 0.888 | 0.986 | 79.4 |
| 45 | 0.899 | 0.853 | 0.985 | 79.1 |
| **Mean** | **0.883±0.020** | **0.862±0.033** | 0.986 | 79.4 |

vs Linear warmdown (12 seeds): rec=0.874±0.027, alive=0.892±0.043

Delta: rec +0.008 (not significant), alive -0.030 (not significant). **No improvement.**

### Grad accum + LR compensation
| Variant | recovered | alive | Verdict |
|---------|-----------|-------|---------|
| ga2_lr1.5x | 0.415 | 0.974 | CATASTROPHIC |
| ga2_lr2x | -0.225 | 0.971 | CATASTROPHIC |
| ga3_lr2x | -0.326 | 0.988 | CATASTROPHIC |
| cosine_ga2_lr1.5x | 0.232 | 0.970 | CATASTROPHIC |

**All grad accum variants catastrophic for recovered.** Higher LR doesn't compensate for fewer optimizer steps — it causes instability. Grad accumulation is fundamentally incompatible with the 5-min budget.

## Conclusion
We are at the optimization limit for BatchTopK + 5-min budget. No frontier shift found in experiments 018-020. Time to either accept the config or try radically different architectures.
