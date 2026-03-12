# Experiment 027: Optimizer and Schedule Alternatives

## Rationale
After 26 experiments, the hyperparameter space is well-explored at exp=3. The remaining potential improvements are structural: different optimizers, learning rate schedules, and training dynamics. Lion optimizer uses sign-based updates (all parameters updated equally), which could help "almost dead" features get stronger gradient signal. K-annealing and LR restart provide different training dynamics.

## Setup
| GPU | Variant | Key Change |
|-----|---------|------------|
| 0 | lion_default | Lion optimizer, lr=lr/3=2.51e-4 |
| 1 | lion_higher | Lion optimizer, lr=lr/2=3.77e-4 |
| 2 | lr_1.5x | LR = 5.66e-4 (1.5x auto) — lower than current 2x |
| 3 | lr_1x | LR = 3.77e-4 (1x auto) — baseline auto LR |
| 4 | k_anneal_120 | Start k=120, anneal to k=80 over first 70% |
| 5 | k_anneal_160 | Start k=160, anneal to k=80 over first 70% |
| 6 | lr_restart | Two warmup+warmdown cycles |
| 7 | beta2_0.99 | Adam beta2=0.99 (faster adaptation) |

## Results
| GPU | Variant | rec | alive | L0 | var | Notes |
|-----|---------|-----|-------|-----|-----|-------|
| 0 | lion_default | -3.622 | 0.178 | 81.2 | 0.977 | CATASTROPHIC — 82% dead |
| 1 | lion_higher | -3.822 | 0.105 | 81.6 | 0.974 | CATASTROPHIC — 90% dead |
| 2 | lr_1.5x | 0.827 | 0.904 | 79.4 | 0.987 | Unreliable (10K steps, cached data) |
| 3 | **lr_1x** | **0.881** | **0.984** | 79.5 | 0.985 | +0.012 rec, +0.011 alive |
| 4 | **k_anneal_120** | **0.888** | **0.977** | 80.2 | 0.986 | +0.019 rec, +0.004 alive |
| 5 | k_anneal_160 | 0.901 | 0.937 | 80.2 | 0.985 | +0.032 rec, -0.036 alive |
| 6 | lr_restart | 0.892 | 0.957 | 79.2 | 0.986 | +0.023 rec, -0.016 alive |
| 7 | beta2_099 | 0.673 | 0.724 | 78.5 | 0.987 | BAD |

**Baseline**: rec=0.869±0.021, alive=0.973±0.008 (exp024 8-seed mean)

## Analysis
1. **Lion optimizer catastrophic**: Sign-based updates don't work for SAEs. 82-90% features die, reconstruction hurts the model. SAE gradients need magnitude information, not just direction.
2. **beta2=0.99 bad**: Faster adaptation destabilizes both alive and recovered. Smooth optimizer state (beta2=0.999) is important.
3. **k_anneal_120 promising**: Starting at k=120 and annealing to k=80 — features learn initial representations with more capacity, then get pruned to the most useful ones. rec=0.888, alive=0.977. Within noise band but suggestive.
4. **lr_1x promising**: Auto LR (3.77e-4, half of current) gives rec=0.881, alive=0.984. Better alive with similar recovered.
5. **k_anneal_160**: More aggressive annealing gives best single-run recovered (0.901) but alive drops to 0.937. Tradeoff, not improvement.
6. **lr_restart**: Two cycles give rec=0.892 but alive=0.957. Tradeoff.

## Decision: VALIDATE k_anneal_120 and lr_1x
Both show possible Pareto improvements (improved rec without alive cost). Need multi-seed validation to distinguish from noise.
