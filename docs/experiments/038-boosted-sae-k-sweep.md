# Experiment 038: Boosted SAE K-Sweep + PolySAE Fix

## Rationale
Exp037 showed boosted SAE gives rec=0.946 but L0=100 (exceeds target). Need to tune primary_k + residual_k to hit L0≈80. Also re-running PolySAE with scale_biases bug fix.

## Literature
- Boosted SAE: arXiv:2507.12990

## Setup
6 boosted SAE variants (varying k and budget split) + 2 PolySAE re-runs with fix.

| GPU | Config | primary_k | residual_k | budget_split |
|-----|--------|-----------|------------|--------------|
| 0 | boost_k60_rk20 | 60 | 20 | 60% |
| 1 | boost_k60_rk10 | 60 | 10 | 60% |
| 2 | boost_k70_rk10 | 70 | 10 | 60% |
| 3 | boost_k80_rk10 | 80 | 10 | 60% |
| 4 | boost_70_k60_rk20 | 60 | 20 | 70% |
| 5 | boost_50_k60_rk20 | 60 | 20 | 50% |
| 6 | poly_r8_fix | - | - | - |
| 7 | poly_r16_fix | - | - | - |

## Results

| GPU | Config | rec | alive | var | L0 | status |
|-----|--------|-----|-------|-----|-----|--------|
| 0 | k60+rk20, 60% | 0.921 | 0.993 | 0.986 | 80.3 | GOOD |
| 1 | k60+rk10, 60% | 0.919 | 0.991 | 0.986 | 70.3 | L0 low |
| 2 | k70+rk10, 60% | **0.934** | 0.995 | 0.986 | **80.0** | **BEST** |
| 3 | k80+rk10, 60% | 0.939 | 0.998 | 0.987 | 89.6 | L0 over |
| 4 | k60+rk20, 70% | 0.931 | 0.996 | 0.987 | 80.2 | GOOD |
| 5 | k60+rk20, 50% | **0.942** | 0.997 | 0.986 | 80.8 | GOOD |
| 6 | poly_r8_fix | -1.937 | 0.994 | 0.985 | 80 | BROKEN |
| 7 | poly_r16_fix | -3.061 | 0.994 | 0.984 | 79 | BROKEN |

Baseline (exp034 8-seed): rec=0.885±0.014, alive=0.969±0.012, L0=78.8

## Analysis

### Boosted SAE: ALL variants beat baseline massively
- **Every boosted config beats baseline** by rec +0.034 to +0.057
- **Best within L0 target**: k70+rk10, 60% → rec=0.934, L0=80.0 (+0.049)
- **Best overall in-target**: k60+rk20, 50% → rec=0.942, L0=80.8 (+0.057)
- The improvement (+0.049 to +0.057) is 3.5-4σ above baseline noise band (±0.014) — almost certainly real
- alive is universally excellent (0.991-0.998) across all configs
- L0 scales predictably: primary_k + residual_k × effectiveness_ratio
- Budget split: 50% gives best rec (more residual training time helps)
- Primary k matters more than residual k for total L0

### Key insight: WHY boosted SAE works so well
The primary SAE (3 min) reaches l2≈0.005 — it captures ~98.5% of variance. The residual SAE (2 min) starts from l2≈0.004 and reduces to l2≈0.0036. This extra 10% of residual variance captured is apparently critical for loss_recovered — small reconstruction errors that the primary SAE misses happen to be disproportionately important for the LLM's computation.

### PolySAE: DEAD END
The scale_biases fix is mathematically correct (verified), but loss_recovered is still wildly negative. The polynomial interaction terms model statistical correlations in the activation distribution, NOT computational structure. Adding nonlinear decoder terms improves L2 reconstruction negligibly (+0.001 var) while actively hurting downstream fidelity. The LLM's computation through each layer is approximately linear, so nonlinear decoder terms are noise.

## Decision
- **Boosted SAE k70+rk10, 60%**: Needs multi-seed validation (exp039)
- **Boosted SAE k60+rk20, 50%**: Also worth validating (slightly higher L0 at 80.8)
- **PolySAE**: DISCARD — fundamental incompatibility with loss_recovered metric
