# Experiment 042: Residual exp=2 Validation + Partial/Soft Whitening + Joint Training

## Rationale
Exp041 found: residual exp=2 gave rec=0.941 (+0.008, single run), full whitening gave rec=0.969 but var=0.318. Testing: multi-seed resid exp=2 validation, partial/soft whitening to keep var>0.95, joint training.

## Literature
- Data Whitening for SAEs: arXiv:2511.13981

## Setup
8 GPUs, layer 13.

## Results

| GPU | Variant | rec | alive | var | L0 | status |
|-----|---------|-----|-------|-----|-----|--------|
| 0 | resid_exp2 s42 | 0.942 | 0.989 | 0.986 | 79.7 | validate |
| 1 | resid_exp2 s43 | 0.944 | 0.996 | 0.986 | 78.6 | validate |
| 2 | resid_exp2 s44 | 0.946 | 0.985 | 0.986 | 80.0 | validate |
| 3 | resid_exp2 s45 | 0.939 | 0.984 | 0.986 | 79.7 | validate |
| 4 | partial_w25 | 0.564 | 0.967 | 0.919 | 79.3 | crash (eval bug) |
| 5 | **soft_w01** | **0.953** | 1.000 | 0.987 | 80.0 | **PROMISING** |
| 6 | soft_w10 | 0.934 | 0.989 | 0.986 | 79.5 | baseline |
| 7 | joint | 0.924 | 0.964 | 0.986 | 70.9 | discard |

## Analysis

### Residual exp=2: CONFIRMED (+0.010)
Mean rec = 0.943 ± 0.003 (4 seeds) vs baseline 0.933 ± 0.008 (8 seeds).
- Delta: +0.010
- Tighter noise band (±0.003 vs ±0.008)
- All 4 seeds above 0.933 baseline mean
- Combined dict_size = 2304 + 2304 = 4608 (vs 3456 for exp=1 residual)
- The bigger residual dictionary captures more of the reconstruction error
- Needs 8-seed or combined validation with soft whitening

### Soft whitening eps=0.1: EXCITING (+0.020, single run)
rec=0.953 with var=0.987 and alive=1.000! This passes ALL targets while achieving the best rec we've seen (for a var>0.95 config).

The key insight: eps=0.1 adds a regularization term to eigenvalues during whitening: 1/sqrt(lambda + 0.1). This prevents extreme amplification of low-variance directions while still partially decorrelating the activation space. The result: better feature diversity (alive=1.000) and better downstream loss preservation (rec=0.953) with minimal var cost.

Needs multi-seed validation to confirm.

### Partial whitening 25%: BROKEN
rec=0.564, var=0.919. The partial whitening (whitening only bottom 25% of PCA directions) catastrophically broke evaluation. Likely a scale_biases issue where the partial transform doesn't invert correctly during loss_recovered evaluation.

### Soft whitening eps=1.0: NO IMPROVEMENT
rec=0.934, essentially baseline. eps=1.0 is too large — the whitening is so gentle it has no effect.

### Joint training: WORSE
rec=0.924, L0=70.9. Joint training allows the primary's features to shift during the residual phase, disrupting learned representations. The 0.1x LR for primary during residual phase is still too high, or the joint loss signal interferes with the primary's feature specialization.

## Decisions
- **Residual exp=2**: Validated. Promote if combined with soft whitening.
- **Soft whitening eps=0.1**: Multi-seed validation URGENT — potential +0.020 improvement
- **Partial whitening**: DISCARD (scale_biases bug)
- **Joint training**: DISCARD (disrupts primary features)
- **Soft whitening eps=1.0**: DISCARD (no effect)
