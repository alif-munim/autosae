# Experiment 017: JumpReLU Architecture

## Rationale
BatchTopK hyperparameter optimization has plateaued (noise floor ±0.023 on recovered). Try a fundamentally different architecture: JumpReLU SAE with per-feature learned thresholds. This uses straight-through estimators for differentiable threshold learning and quadratic L0 penalty for sparsity control.

## Key differences from BatchTopK
1. **Per-feature learned thresholds** (vs global batch-level top-k)
2. **Differentiable sparsity** via STE (vs hard top-k selection)
3. **Quadratic L0 penalty** targeting specific L0 (vs fixed k)
4. **No auxiliary loss** for dead features (sparsity loss handles feature usage)

## Setup
All runs use JumpReLU, expansion=4, warmdown=0.3, dead_thresh=50K.

| GPU | Variant | Key Change |
|-----|---------|------------|
| 0 | jumprelu_base | target_L0=80, bandwidth=0.001, sparsity=1.0 |
| 1 | jumprelu_sp0.5 | sparsity_penalty=0.5 |
| 2 | jumprelu_sp2.0 | sparsity_penalty=2.0 |
| 3 | jumprelu_bw0.01 | bandwidth=0.01 (wider STE) |
| 4 | jumprelu_l060 | target_L0=60 |
| 5 | jumprelu_l0100 | target_L0=100 |
| 6 | jumprelu_lr5e-4 | lower LR (5e-4) |
| 7 | jumprelu_lr1e-3 | higher LR (1e-3) |

## Results
(pending)
