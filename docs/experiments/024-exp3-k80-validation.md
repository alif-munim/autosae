# Experiment 024: exp=3 k=80 Multi-Seed Validation

## Rationale
Exp023 found exp=3, k=80 achieves alive=0.979, rec=0.874 — potentially a Pareto improvement over the baseline exp=4, k=80 (alive=0.892, rec=0.874). The key insight: fewer total features (3456 vs 4608) means higher k/dict_size ratio (2.3% vs 1.7%), giving features more gradient signal and preventing death.

Need 8-seed validation to confirm this isn't noise.

## Setup
8 seeds (42-49) of exp=3, k=80, LR=7.54e-4, warmdown=0.3 (same as baseline except expansion).

| GPU | Seed |
|-----|------|
| 0-7 | 42, 43, 44, 45, 46, 47, 48, 49 |

## Results
(pending)
