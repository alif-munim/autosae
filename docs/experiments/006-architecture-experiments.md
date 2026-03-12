# Experiment 006: Architecture Experiments + Sweeps

## Rationale
Hyperparameter tuning hit diminishing returns (Exp 005). Testing architectural changes that could shift the Pareto frontier:
1. **BatchTopK**: Batch-level top-k distributes feature usage more evenly
2. **K-annealing**: Start with high k (576), anneal to 64 — gives all features early gradient signal
3. **Dead feature resampling**: Periodically reinitialize dead neurons using high-loss activations

Plus interesting hyperparameter combinations on remaining GPUs.

## Setup

| GPU | Variant      | Change                                    |
|-----|-------------|-------------------------------------------|
| 0   | batchtopk   | Batch-level top-k selection (train_sae_exp1.py) |
| 1   | k_anneal    | K anneals from 576→64 over first 60% (train_sae_exp2.py) |
| 2   | resample    | Resample dead features every 500 steps (train_sae_exp3.py) |
| 3   | k80_lr2.5x  | k=80, lr=0.000942                         |
| 4   | exp5        | expansion=5                                |
| 5   | auxk_1_16   | auxk_alpha=1/16 (revisit at new LR)       |
| 6   | auxk_1_64   | auxk_alpha=1/64                            |
| 7   | warmup_0.05 | warmup_ratio=0.05 (longer warmup)          |

## Results
| variant      | frac_alive | frac_recovered | frac_var_explained | l0   | num_steps | status  |
|-------------|-----------|---------------|-------------------|------|-----------|---------|
| **batchtopk** | **0.916** | 0.807       | 0.985             | 63.8 | 4465      | promising |
| k_anneal    | 0.181     | 0.802         | 0.980             | 64   | 4951      | discard |
| resample    | 0.010     | 0.346         | 0.953             | 36   | 4878      | discard |
| k80_lr2.5x  | 0.437     | **0.889**     | 0.986             | 80   | 4957      | discard |
| exp5        | 0.262     | 0.829         | 0.982             | 64   | 4792      | discard |
| auxk_1_16   | 0.603     | 0.835         | 0.985             | 64   | 4882      | discard |
| auxk_1_64   | 0.578     | 0.612         | 0.985             | 64   | 4799      | discard |
| warmup_0.05 | 0.814     | 0.276         | 0.985             | 64   | 4882      | discard |

Current best: alive=0.505, recovered=0.858, var=0.984

## Training logs

**BatchTopK (alive=0.916):** Dead features: much fewer from the start and keeps dropping.
```
(Standard TopK training dynamics but with batch-level selection)
```

**Resampling (CATASTROPHIC):** Resampled ~4500 features out of 4608 total every 500 steps. The dictionary was essentially being reinitialized repeatedly — features had no time to learn.
```
step 000500 (10.1%) | l2: 0.0108 | dead: 4367  Resampled 4367
step 001000 (20.2%) | l2: 0.0314 | dead: 4526  Resampled 4526  ← l2 spikes after resample
step 002000 (41.1%) | l2: 0.0345 | dead: 4526  Resampled 4526
step 004500 (93.0%) | l2: 0.0150 | dead: 4529                   ← still 98% dead
```
Total resampled: 27,010 features across 7 resample events. Each time, nearly all features were dead and resampled, then immediately died again. The resample disrupts training too much.

**K-annealing (alive=0.181):** Disappointing. High initial k gives gradient signal to all features, but annealing down to k=64 causes mass feature death. The early advantage doesn't persist because features that were only alive due to high k collapse when k shrinks.

## Analysis

**BatchTopK is the breakthrough architecture.** frac_alive=0.916 vs 0.505 with standard TopK — a 1.8x improvement. The batch-level selection distributes feature usage much more evenly, preventing the "rich get richer" dynamic where a few popular features dominate. The tradeoff is frac_recovered=0.807 (below target 0.85 and below current best 0.858). Hypothesis: recovered can be improved by tuning k, LR, or auxk within BatchTopK.

**k80_lr2.5x achieves best-ever recovered (0.889).** But frac_alive=0.437 fails the target. Combining BatchTopK with k=80 could get both: BatchTopK's alive boost + k=80's recovered boost.

**auxk_1_16 at lr_2x reverses the old finding.** In Exp 002 (expansion=16, auto-LR), auxk_1_16 hurt. At expansion=4, lr_2x, it improves alive (0.603 vs 0.505) with only modest recovered drop (0.835 vs 0.858). The auxk findings are config-dependent.

**Resampling failed catastrophically.** Too many dead features → too much resampling → training disruption → features die again. Would need careful tuning: smaller resample budget, longer threshold, gradual reinitialization. Not worth pursuing now given BatchTopK's success.

**K-annealing didn't work.** Features established during high-k die when k shrinks. The mechanism is different from what was hoped — high k doesn't create durable features, just temporarily active ones.

**Next steps:** BatchTopK-focused sweep: try different k (64, 80, 96) and LR (2x, 2.5x, 3x) to push recovered above 0.85 while maintaining the alive advantage.
