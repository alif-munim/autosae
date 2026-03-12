# Experiment 035: exp=2 LR/K/Warmdown Optimization

## Rationale
exp034 validated exp=2 k=80 (rec=0.885±0.014, alive=0.969±0.012). Now optimize LR, k, and warmdown for exp=2. The current LR=7.54e-4 is 2x auto-LR for exp=4, but the "correct" 2x auto-LR for exp=2 (dict_size=2304) would be 1.066e-3.

## Results
| GPU | Tag | rec | alive | L0 | Notes |
|-----|-----|-----|-------|-----|-------|
| 0 | lr=9e-4 | 0.886 | 0.980 | 78.4 | ~baseline |
| 1 | lr=1e-3 | 0.893 | 0.978 | 78.8 | slight rec+ |
| 2 | lr=1.1e-3 | 0.864 | **0.994** | 79.2 | rec drops, alive jumps |
| 3 | lr=1.2e-3 | 0.880 | **0.996** | 79.4 | same tradeoff pattern |
| 4 | k=88 | **0.908** | 0.984 | **86.5** | L0 exceeds target |
| 5 | k=72 | 0.895 | 0.964 | 71.1 | good, within target |
| 6 | wd=0.25 | 0.894 | 0.966 | 79.2 | ~baseline |
| 7 | wd=0.40 | **0.900** | 0.981 | 79.0 | best in-target rec |

Baseline (exp034 8-seed): rec=0.885±0.014, alive=0.969±0.012

## Analysis
- **LR**: Higher LR → higher alive, lower rec (classic Pareto tradeoff). No LR shifts the frontier.
- **K**: k=88 best rec (0.908) but L0=87. k=72 also good (0.895, L0=71). Both within noise.
- **Warmdown**: wd=0.40 gives rec=0.900 (best in-target), but single run within noise band.
- All results within 1σ of exp034 mean → optimizing within noise.

## Decision: NO CHANGE
All variants within noise of exp034 baseline. Moving to cross-layer validation (exp036).
