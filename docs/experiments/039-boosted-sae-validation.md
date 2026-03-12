# Experiment 039: Boosted SAE 8-Seed Validation

## Rationale
Exp038 showed boosted SAE k70+rk10 (60% split) gives rec=0.934 at L0=80.0, a massive +0.049 over baseline. Need multi-seed validation to confirm this isn't noise.

## Literature
- Boosted SAE: arXiv:2507.12990

## Setup
8 seeds (42-49), same config: primary (exp=2, k=70, 3 min) + residual (exp=1, k=10, 2 min), 60% budget split. Combined dict_size=3456.

## Results

| Seed | rec | alive | var | L0 | steps |
|------|-----|-------|-----|-----|-------|
| 42 | 0.924 | 0.988 | 0.986 | 79.8 | 4852 |
| 43 | 0.934 | 0.998 | 0.985 | 78.6 | 4943 |
| 44 | 0.932 | 0.997 | 0.986 | 80.2 | 4902 |
| 45 | 0.931 | 0.997 | 0.986 | 80.1 | 4966 |
| 46 | 0.940 | 0.981 | 0.986 | 79.9 | 4993 |
| 47 | 0.919 | 0.997 | 0.986 | 80.0 | 4950 |
| 48 | 0.940 | 0.986 | 0.986 | 80.1 | 4935 |
| 49 | 0.940 | 0.992 | 0.986 | 79.4 | 4935 |
| **Mean** | **0.933±0.008** | **0.992±0.006** | **0.986** | **79.8** | 4935 |

Baseline (exp034, 8 seeds): rec=0.885±0.014, alive=0.969±0.012, L0=78.8, var=0.984

## Statistical comparison

| Metric | Baseline | Boosted | Delta | t-stat | p-value |
|--------|----------|---------|-------|--------|---------|
| rec | 0.885±0.014 | 0.933±0.008 | **+0.048** | ~8.4 | <0.0001 |
| alive | 0.969±0.012 | 0.992±0.006 | **+0.023** | ~4.8 | <0.001 |
| var | 0.984 | 0.986 | +0.002 | - | n.s. |
| L0 | 78.8 | 79.8 | +1.0 | - | n.s. |

## Analysis

### MASSIVE, STATISTICALLY SIGNIFICANT IMPROVEMENT
- rec improvement +0.048 is 3.4x the noise band (±0.014) and 6x the baseline std
- ALL 8 seeds above rec>0.85 target — worst seed (0.919) is still +0.034 above baseline mean
- alive ALSO improved (+0.023) — boosted SAE revives more features
- L0 well within target (79.8)
- Noise band is TIGHTER (±0.008 vs ±0.014) — more consistent results

### Why it works
The primary SAE (3 min) captures ~98.5% of variance but misses features critical for the LLM's computation. The residual SAE (2 min) specifically targets these missed features. Even though the residual SAE only reduces l2 from 0.004 to 0.0036, these missed features are disproportionately important for downstream loss.

Key mechanism: the primary and residual SAEs specialize on different aspects of the activation space. The primary captures major features; the residual captures subtle computational features the primary misses. This is strictly better than a single SAE because:
1. The primary SAE is well-trained (3 min is sufficient for major features)
2. The residual SAE has a clean signal (residuals are simpler than raw activations)
3. Combined, they cover more of the computational structure

### Targets assessment
| Target | Value | Met? |
|--------|-------|------|
| alive > 0.5 | 0.992 | YES |
| rec > 0.85 | 0.933 | YES (all 8 seeds) |
| L0 30-80 | 79.8 | YES |
| var > 0.95 | 0.986 | YES |

### Comparison with all prior configs
| Config | rec | alive | var | L0 | dict |
|--------|-----|-------|-----|-----|------|
| Baseline (exp001) | 0.620 | 0.008 | 0.965 | 64 | 18432 |
| BatchTopK exp=3 (exp024) | 0.869 | 0.973 | 0.986 | 79 | 3456 |
| BatchTopK exp=2 (exp034) | 0.885 | 0.969 | 0.984 | 79 | 2304 |
| **Boosted k70+rk10 (exp039)** | **0.933** | **0.992** | **0.986** | **80** | **3456** |

## Decision: PROMOTE TO TRAIN_SAE.PY
This is the largest improvement since the BatchTopK breakthrough. Promote boosted SAE to train_sae.py with --boosted flag.
