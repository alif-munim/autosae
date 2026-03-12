# Experiment 030: Stuck Protocol — Matryoshka BatchTopK

## Rationale
Stuck Protocol triggered (2nd time, 5 consecutive non-improving experiments since exp024).

**New idea: Matryoshka BatchTopK** — divide features into groups and compute reconstruction loss at each group prefix. This forces features to be ordered by importance: early groups must reconstruct the bulk of the signal, later groups refine it. Benefits:
1. Features in early groups get stronger gradient signal (they contribute to ALL group losses)
2. Natural feature prioritization — important features learn first
3. Already proven in the codebase (matryoshka_batch_top_k.py)

Also testing stronger decoder orthogonality (0.1 weight) since 0.01 showed marginal improvement in exp029.

## Setup
| GPU | Variant | Key Change |
|-----|---------|------------|
| 0 | matry_2g | Matryoshka 2 groups (50%/50%) |
| 1 | matry_3g | Matryoshka 3 groups (33%/33%/33%) |
| 2 | matry_4g | Matryoshka 4 groups (25%/25%/25%/25%) |
| 3 | matry_6g | Matryoshka 6 groups |
| 4 | matry_2g_lr1x | Matryoshka 2 groups + lr=3.77e-4 |
| 5 | matry_3g_lr1x | Matryoshka 3 groups + lr=3.77e-4 |
| 6 | dec_ortho_0.1 | Decoder orthogonality weight=0.1 (10x stronger) |
| 7 | dec_ortho_1.0 | Decoder orthogonality weight=1.0 (100x stronger) |

## Results
| GPU | Tag | rec | alive | L0 | Notes |
|-----|-----|-----|-------|-----|-------|
| 0 | matry_2g | 0.864 | 0.494 | 78.9 | alive crashes! |
| 1 | matry_3g | 0.871 | 0.437 | 79.3 | worse |
| 2 | matry_4g | 0.863 | 0.356 | 79.4 | terrible |
| 3 | matry_6g | (died) | | | eval crash |
| 4 | matry_2g_lr1x | 0.867 | 0.778 | 79.8 | better but still bad |
| 5 | matry_3g_lr1x | 0.859 | 0.757 | 79.5 | same |
| 6 | **dec_ortho_0.1** | **0.890** | 0.967 | 79.4 | 2nd independent run showing +0.014 |
| 7 | dec_ortho_1.0 | 0.858 | 0.982 | 79.5 | too strong |

## Analysis
1. **Matryoshka is wrong for BatchTopK**: The prefix-based loss creates a feature hierarchy where later-group features get weaker gradients. Since BatchTopK selects top-k across all features equally, later-group features can't compete and die. More groups = worse alive (2g: 0.49, 3g: 0.44, 4g: 0.36). Lower LR helps somewhat (0.78) but fundamentally conflicts with BatchTopK's design.

2. **dec_ortho_0.1 consistently promising**: rec=0.890 in this run, rec=0.891 in exp029 (at weight=0.01). Two independent runs both showing +0.014 above baseline. Theoretically sound: pushing decoder columns apart forces feature specialization.

3. **dec_ortho_1.0 too strong**: rec drops to 0.858. The orthogonality penalty dominates reconstruction loss.

## Decision: VALIDATE dec_ortho_0.1 with multi-seed
