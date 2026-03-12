# Experiment 019: Frontier-Shifting Techniques

## Rationale
Exp018 confirmed we're at a Pareto frontier: alive and recovered are negatively correlated across seeds (mean recovered=0.874, alive=0.892). To improve, we need techniques that shift the frontier — improving both metrics simultaneously or improving one without hurting the other.

## Setup
All runs use BatchTopK, exp=4, k=80, LR=7.54e-4, warmdown=0.3 as base config. Each GPU tests one structural modification.

| GPU | Variant | Key Change |
|-----|---------|------------|
| 0 | twophase_50 | Two-phase k: k=128 for first 50%, then k=80 |
| 1 | twophase_30 | Two-phase k: k=128 for first 30%, then k=80 |
| 2 | pca_init | PCA-based encoder/decoder initialization |
| 3 | tied_enc | Tied encoder (encoder.weight = decoder.T after each step) |
| 4 | grad_accum_2 | Gradient accumulation 2x (larger effective batch) |
| 5 | cosine_wd | Cosine warmdown instead of linear |
| 6 | warmup_5pct | Longer warmup: 5% instead of 1.5% |
| 7 | lr3x_wd04 | Higher LR (1.13e-3 = 3x auto), warmdown=0.4 |

## Hypotheses
- **Two-phase k**: Higher k in early training gives more features signal → more diverse features → better alive. Then narrowing to k=80 forces prioritization → better recovered.
- **PCA init**: Meaningful starting directions → faster convergence → better both metrics.
- **Tied encoder**: Prevents encoder-decoder misalignment → could help or hurt.
- **Grad accumulation**: Larger effective batch → more stable batch-level top-k selection → better feature distribution → better alive.
- **Cosine warmdown**: Gentler early decay, more aggressive late decay → better feature retention.
- **Longer warmup**: More stable early optimization → fewer dead features from bad early updates.
- **Higher LR + more warmdown**: Push recovered harder, compensate with longer decay.

## Results
Baseline (12-seed mean): recovered=0.874, alive=0.892

| Variant | recovered | alive | var | L0 | Verdict |
|---------|-----------|-------|-----|-----|---------|
| twophase_50 | 0.880 | 0.869 | 0.985 | 81.2 | within noise |
| twophase_30 | 0.883 | 0.864 | 0.985 | 79.9 | within noise |
| pca_init | 0.608 | 0.136 | 0.968 | 55.7 | CATASTROPHIC |
| tied_enc | 0.212 | 0.946 | 0.983 | 79.2 | CATASTROPHIC |
| grad_accum_2 | 0.758 | 0.984 | 0.985 | 79.0 | tradeoff (alive++ rec--) |
| cosine_wd | 0.899 | 0.853 | 0.986 | 79.1 | promising (rec) |
| warmup_5pct | 0.863 | 0.674 | 0.987 | 79.5 | worse (alive) |
| lr3x_wd04 | 0.666 | 0.984 | 0.986 | 79.6 | CATASTROPHIC |

## Analysis
1. **Nothing shifted the Pareto frontier.** All techniques either traded alive for recovered, hurt both, or were within noise.
2. **Cosine warmdown** is the only promising result: rec=0.899 (highest in batch, +0.025 vs baseline mean). But alive=0.853 is below baseline. Needs multi-seed validation.
3. **Grad accumulation** reveals an interesting pattern: smoothed gradients (2x accum) give excellent alive (0.984) but insufficient optimizer steps hurt recovered (0.758). Could be rescued with LR compensation.
4. **PCA init is catastrophic**: PCA directions are orthogonal but not sparse — terrible for dictionary learning.
5. **Tied encoder is catastrophic for recovered**: Removing encoder freedom kills reconstruction quality.
6. **Two-phase k is within noise**: Higher k in early training doesn't help because BatchTopK already distributes features well.
7. **Longer warmup hurts alive**: The 5% warmup period has lower LR → features don't get enough signal early → more die.
8. **3x LR is too much**: Even with warmdown=0.4, recovered collapses.

## Next steps
- Multi-seed cosine warmdown validation
- Grad accum + LR compensation experiments
