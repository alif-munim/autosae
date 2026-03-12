# Experiment 041: Boosted SAE Variants + Data Whitening

## Rationale
Exp039 established boosted SAE as breakthrough (rec=0.933, p<0.0001). Exp040 confirmed cross-layer generalization. Now testing extensions: 3-stage boosting, data whitening, residual size/split variants.

## Literature
- Boosted SAE: arXiv:2507.12990
- Data Whitening for SAEs: arXiv:2511.13981

## Setup
8 GPUs, layer 13, seed 42. Baseline: 2-stage boosted (k70+rk10, 60% split) rec=0.933+-0.008.

## Results

| GPU | Variant | rec | alive | var | L0 | steps | status |
|-----|---------|-----|-------|-----|-----|-------|--------|
| 0 | 3-stage k55+rk10+rk5 | 0.902 | 0.987 | 0.986 | 70.8 | 4879 | discard |
| 1 | 3-stage k60+rk10+rk5 | 0.910 | 0.984 | 0.986 | 75.5 | 5101 | discard |
| 2 | 2-stage + whitening | **0.969** | 1.000 | **0.318** | 79.7 | 5753 | investigate |
| 3 | Residual exp=2 | **0.941** | 0.989 | 0.986 | 80.3 | 5192 | promising |
| 4 | Residual k=20, primary k=60 | 0.936 | 0.979 | 0.986 | 80.7 | 5165 | discard |
| 5 | Split 50/50 | 0.933 | 0.983 | 0.986 | 79.6 | 5089 | baseline |
| 6 | Primary exp=3 | crash | - | - | - | 5132 | crash |
| 7 | 3-stage + whitening | 0.963 | 1.000 | 0.288 | 69.9 | 5766 | investigate |

## Analysis

### 3-stage boosting: WORSE (rec -0.023 to -0.031)
3-stage gives rec=0.902-0.910, well below 2-stage baseline (0.933). Each stage gets less training time: primary 2.4min, residual 1.6min, stage3 1min. The per-stage budget is too short for any single SAE to train well. The residual-of-residual signal is also very weak by the 3rd stage. **3-stage is a dead end in the 5-min budget.**

### Residual exp=2: PROMISING (rec +0.008)
Bigger residual dictionary (2304 vs 1152) gives rec=0.941 (+0.008 vs baseline). This is at the edge of the noise band (+-0.008). L0=80.3 (borderline). Needs multi-seed validation to confirm.

### Budget split 50/50: NO CHANGE
rec=0.933, identical to baseline. The 60% split was already tested in exp038 and shown to be near-optimal.

### Residual k=20 (with primary k=60): MARGINAL
rec=0.936, slightly above baseline but fewer primary features. Not an improvement over the standard k70+rk10 config.

### Data whitening: EXTRAORDINARY rec=0.969 but var=0.318
The whitened SAE achieves the HIGHEST rec we've ever seen (0.969!) but only explains 32% of variance. This is because whitening forces the SAE to allocate equal reconstruction effort across all PCA directions. Low-variance directions that are computationally important get proper attention, boosting loss_recovered. But high-variance directions that dominate var_explained get less attention.

This is a legitimate result — the SAE captures what matters for the LLM's computation even without explaining most of the activation variance. However, var=0.318 catastrophically fails the var>0.95 target. The reconstruction is geometrically very different from the original but functionally equivalent.

**Key insight**: loss_recovered and var_explained measure fundamentally different things. Whitening optimizes for loss_recovered at the expense of var_explained.

### Primary exp=3: CRASH
Silent crash during evaluation (known issue — OOM from concurrent shard loading).

## Decisions

- **3-stage boosting**: DISCARD — insufficient per-stage budget
- **Data whitening**: INVESTIGATE further — the rec=0.969 is intriguing but var=0.318 fails targets. Could a partial whitening or soft whitening help?
- **Residual exp=2**: Multi-seed validation needed to confirm +0.008 improvement
- **Other variants**: NO CHANGE — at or below baseline
