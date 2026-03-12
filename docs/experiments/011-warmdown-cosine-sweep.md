# Experiment 011: Warmdown and Cosine Sweep

## Rationale
Exp 010 showed warmdown_0.3 gives best-ever recovered (0.908) and cosine LR improves both metrics. Map the warmdown curve and test combinations.

## Setup
All runs use BatchTopK, expansion=4, k=80, LR=7.54e-4 (unless noted), auxk=1/32, dead_thresh=50K.

| GPU | Variant | Key Change |
|-----|---------|------------|
| 0 | warmdown_0.25 | Warmdown=0.25 |
| 1 | warmdown_0.35 | Warmdown=0.35 |
| 2 | warmdown_0.4 | Warmdown=0.4 |
| 3 | warmdown_0.5 | Warmdown=0.5 |
| 4 | cosine_lr1.8x | Cosine + LR=1.8x |
| 5 | cosine_lr2.2x | Cosine + LR=2.2x |
| 6 | wd03_lr1.8x | Warmdown=0.3 + LR=1.8x |
| 7 | wd03_lr2.2x | Warmdown=0.3 + LR=2.2x |

## Results
| variant | frac_alive | frac_recovered | frac_var | L0 | status |
|---------|-----------|---------------|----------|------|--------|
| warmdown_0.25 | 0.847 | 0.904 | 0.986 | 79.5 | promising |
| warmdown_0.35 | 0.847 | 0.906 | 0.987 | 80.5 | promising |
| warmdown_0.4 | 0.862 | 0.889 | 0.987 | 80.0 | discard |
| warmdown_0.5 | 0.973 | 0.807 | 0.987 | 80.0 | discard |
| cosine_lr1.8x | 0.919 | 0.888 | 0.986 | 79.9 | promising |
| cosine_lr2.2x | 0.982 | 0.832 | 0.986 | 80.5 | discard |
| wd03_lr1.8x | 0.901 | 0.885 | 0.987 | 80.0 | discard |
| wd03_lr2.2x | 0.947 | 0.784 | 0.987 | 80.2 | discard |

Current best (warmdown_0.3): alive=0.831, recovered=0.908, var=0.987, L0=80

## Analysis

**Warmdown curve peaks at 0.25-0.35.** The recovered values: 0.2→0.874, **0.25→0.904, 0.30→0.908, 0.35→0.906**, 0.4→0.889, 0.5→0.807. The sweet spot is broad (0.25-0.35 all give ~0.905), with 0.3 slightly best. Beyond 0.4, too much cooldown time means not enough learning time at full LR.

**Cosine_lr1.8x is a strong alternative** for high-alive use cases: alive=0.919 with recovered=0.888.

**Combinations didn't beat singles.** warmdown_0.3 + lr1.8x (0.885) is worse than warmdown_0.3 alone (0.908). Lower LR reduces the effective learning, and the warmdown already provides adequate cooling.

**Higher LR consistently kills recovered** regardless of schedule. lr2.2x variants: 0.832 (cosine) and 0.784 (warmdown).

## Decision
warmdown_0.3 confirmed as optimal. No config change needed.
