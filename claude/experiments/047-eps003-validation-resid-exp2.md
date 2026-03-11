# Experiment 047: eps=0.03 Validation + Residual exp=2 with Whitening

## Rationale
Two experiments in parallel:
1. **eps=0.03 multi-seed** (4 seeds): Validate eps=0.03 vs eps=0.1 baseline
2. **Residual exp=2 + whitening** (4 seeds): Combine residual exp=2 with soft whitening

## Setup
- **GPUs 0-3**: eps=0.03, seeds 42-45, layer 13. Standard config (residual exp=1).
- **GPUs 4-7**: eps=0.03, seeds 42-45, layer 13. boost_expansion=2 (residual exp=2).

## Results

### Part A: eps=0.03 validation (4 seeds)

| Seed | rec | alive | var | L0 |
|------|-----|-------|-----|-----|
| 42 | 0.955 | 1.000 | 0.987 | 80.0 |
| 43 | 0.951 | 1.000 | 0.986 | 79.7 |
| 44 | 0.955 | 1.000 | 0.987 | 80.0 |
| 45 | 0.949 | 1.000 | 0.987 | 80.1 |
| **Mean** | **0.953±0.003** | **1.000** | **0.987** | **80.0** |

Baseline (exp043, eps=0.1, 8 seeds): rec=0.950±0.002

Delta: +0.003 — within noise. eps=0.03 vs 0.1 is not statistically significant.

### Part B: Residual exp=2 with whitening (4 seeds)

| Seed | rec | alive | var | L0 |
|------|-----|-------|-----|-----|
| 42 | 0.961 | 1.000 | 0.988 | 80.4 |
| 43 | 0.961 | 1.000 | 0.987 | 79.9 |
| 44 | 0.963 | 1.000 | 0.987 | 79.8 |
| 45 | 0.960 | 1.000 | 0.987 | 80.1 |
| **Mean** | **0.961±0.001** | **1.000** | **0.987** | **80.0** |

## Analysis

### Part A: eps=0.03 ≈ eps=0.1
The +0.003 improvement is within the noise band. eps=0.03 is not significantly better than 0.1. Could use either.

### Part B: BREAKTHROUGH — Residual exp=2 + whitening

rec=0.961±0.001 is:
- +0.011 over whitened exp=1 (0.950±0.002 from exp043)
- +0.028 over unwhitened exp=1 (0.933±0.008 from exp039)
- **The tightest noise band ever** (±0.001, 2x tighter than ±0.002 with whitened exp=1)
- alive=1.000 for all 4 seeds
- var=0.987, L0=80.0

Residual exp=2 gives the SAE more capacity in the second stage (2304 features vs 1152), allowing it to capture more of the primary SAE's reconstruction error. Combined with soft whitening which decorrelates activations, this yields the best config ever.

Total dict_size = 2304 + 2304 = 4608 (vs 3456 for exp=1 residual, +33% params)

## Decision: VALIDATE WITH 8 SEEDS, THEN PROMOTE
The improvement is clear (+0.011 rec) but needs 8-seed validation for statistical rigor before promotion.
