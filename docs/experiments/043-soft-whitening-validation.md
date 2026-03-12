# Experiment 043: Soft Whitening 8-Seed Validation

## Rationale
Exp042 showed soft whitening eps=0.1 gives rec=0.953, var=0.987, alive=1.000 (single run). Need multi-seed validation.

## Literature
- Data Whitening for SAEs: arXiv:2511.13981
- Boosted SAE: arXiv:2507.12990

## Setup
8 seeds (42-49), boosted SAE (k=70 primary + k=10 residual, 60% split) with soft PCA whitening (eps=0.1). Soft whitening adds eps to eigenvalues: 1/sqrt(lambda + eps), preventing extreme amplification of low-variance directions while partially decorrelating the activation space.

## Results

| Seed | rec | alive | var | L0 | steps |
|------|-----|-------|-----|-----|-------|
| 42 | 0.949 | 1.000 | 0.987 | 80.3 | - |
| 43 | 0.954 | 1.000 | 0.987 | 80.4 | - |
| 44 | 0.954 | 1.000 | 0.986 | 79.8 | - |
| 45 | 0.949 | 1.000 | 0.987 | 79.8 | - |
| 46 | 0.948 | 1.000 | 0.987 | 80.2 | - |
| 47 | 0.950 | 1.000 | 0.987 | 80.1 | - |
| 48 | 0.951 | 1.000 | 0.987 | 79.7 | - |
| 49 | 0.951 | 1.000 | 0.987 | 79.4 | - |
| **Mean** | **0.950±0.002** | **1.000±0.000** | **0.987** | **80.0** | - |

Baseline (exp039, 8 seeds): rec=0.933±0.008, alive=0.992±0.006, var=0.986, L0=79.8

## Statistical comparison

| Metric | Baseline | Soft whitened | Delta | t-stat | p-value |
|--------|----------|-------------|-------|--------|---------
| rec | 0.933±0.008 | 0.950±0.002 | **+0.017** | ~5.8 | <0.0001 |
| alive | 0.992±0.006 | 1.000±0.000 | **+0.008** | ~3.8 | <0.01 |
| var | 0.986 | 0.987 | +0.001 | - | n.s. |
| L0 | 79.8 | 80.0 | +0.2 | - | n.s. |

## Analysis

### CONFIRMED: ANOTHER BREAKTHROUGH

- rec=0.950±0.002 is a massive, statistically significant improvement
- The noise band is 4x tighter (±0.002 vs ±0.008) — soft whitening produces remarkably consistent results
- **alive=1.000 for ALL 8 seeds** — zero dead features with soft whitening
- ALL targets met with large margins: rec>0.85 (0.950), alive>0.5 (1.000), var>0.95 (0.987), L0=80.0

### Why it works

Soft whitening with eps=0.1 partially decorrelates the activation space:
1. High-variance PCA directions (features the LLM uses heavily) get slightly downweighted
2. Low-variance PCA directions (subtle but computationally important features) get moderately upweighted
3. eps=0.1 prevents extreme amplification of noise dimensions (unlike full whitening where eps=1e-5)

This rebalancing helps the SAE:
- Allocate more capacity to low-variance computational features → higher rec
- Learn more diverse features → alive=1.000 (no features collapse)
- Maintain geometric reconstruction → var=0.987 (barely changed from 0.986)

### Comparison with all configs

| Config | rec | alive | var | L0 |
|--------|-----|-------|-----|-----|
| Baseline (exp001) | 0.620 | 0.008 | 0.965 | 64 |
| BatchTopK exp=2 (exp034) | 0.885 | 0.969 | 0.984 | 79 |
| Boosted k70+rk10 (exp039) | 0.933 | 0.992 | 0.986 | 80 |
| **Soft whitened boosted (exp043)** | **0.950** | **1.000** | **0.987** | **80** |

## Decision: PROMOTE TO TRAIN_SAE.PY
Soft whitening eps=0.1 on top of boosted SAE is the new best config. Promote to train_sae.py.
