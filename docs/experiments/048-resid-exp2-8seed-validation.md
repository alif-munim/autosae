# Experiment 048: Residual exp=2 + Whitening 8-Seed Validation

## Rationale
Validate exp047b finding (rec=0.961±0.001 with 4 seeds) with full 8-seed run for statistical rigor before promoting BOOST_EXPANSION=2.

## Setup
- 8 seeds (42-49), layer 13, BOOST_EXPANSION=2, WHITEN_EPS=0.03
- Everything else same as committed config (primary exp=2 k=70, residual k=10, 60% split)

## Results

| Seed | rec | alive | var | L0 |
|------|-----|-------|-----|------|
| 42 | 0.963 | 1.000 | 0.987 | 80.1 |
| 43 | 0.962 | 1.000 | 0.987 | 80.2 |
| 44 | 0.960 | 1.000 | 0.987 | 79.7 |
| 45 | 0.959 | 1.000 | 0.988 | 79.5 |
| 46 | 0.959 | 1.000 | 0.987 | 80.2 |
| 47 | 0.955 | 1.000 | 0.987 | 79.9 |
| 48 | 0.963 | 1.000 | 0.987 | 80.3 |
| 49 | 0.960 | 1.000 | 0.987 | 79.9 |
| **Mean** | **0.960±0.002** | **1.000** | **0.987** | **80.0** |

## Statistical Comparison

| Config | rec | alive | var | dict_size |
|--------|-----|-------|-----|-----------|
| exp043 (boost_exp=1) | 0.950±0.002 | 1.000 | 0.987 | 3456 |
| **exp048 (boost_exp=2)** | **0.960±0.002** | **1.000** | **0.987** | **4608** |
| Delta | **+0.010** | 0 | 0 | +1152 (+33%) |
| t-statistic | 8.58 | - | - | - |
| p-value | 0.000001 | - | - | - |

## Analysis

The improvement is **highly statistically significant** (p<0.001, t=8.58). Key observations:

1. **+0.010 rec** with same noise band (±0.002) — not a tradeoff, a pure improvement
2. **Worst seed (0.955) > exp043 mean (0.950)** — no overlap in distributions
3. **alive=1.000 for all 8 seeds** — no feature death regression
4. **var=0.987, L0=80.0** — identical to exp043, only rec changes
5. **Cost: +33% params** (4608 vs 3456 total dict_size)

The residual SAE with exp=2 has 2304 features (vs 1152 with exp=1), giving it more capacity to capture subtle reconstruction errors. The additional params are well-utilized — the improvement is 5x the noise band.

## Decision: PROMOTED to train_sae.py

Changed BOOST_EXPANSION from 1 to 2.

## Bug found
Seeds 43, 44 crashed at save time due to `MODEL_NAME` not being imported in train_sae.py. Fixed (added to import). Eval metrics were all printed before the crash, so no data was lost.
