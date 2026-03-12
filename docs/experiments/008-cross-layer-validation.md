# Experiment 008: Cross-Layer Validation

## Rationale
After 7 experiments optimizing on layer 13, verify the config generalizes across layers. The cached layers span the full model: early (0, 4), middle (7, 10, 13), and late (17, 21, 25).

## Setup
Current best config (BatchTopK, exp=4, k=80, lr=7.54e-4, auxk=1/32, dead_thresh=50K) run on all 8 cached layers.

## Results
| Layer | frac_alive | frac_recovered | frac_var_explained | L0   | num_steps |
|-------|-----------|---------------|-------------------|------|-----------|
| 0     | 0.991     | 0.828         | 0.993             | 79.1 | 4882      |
| 4     | 0.972     | 0.622         | 0.994             | 79.2 | 5255      |
| 7     | 0.765     | **0.966**     | 0.995             | 79.4 | 5180      |
| 10    | 0.740     | 0.919         | 0.993             | 79.5 | 5272      |
| **13** | 0.748   | 0.783         | 0.988             | 79.8 | 11047     |
| 17    | 1.000     | 0.789         | 0.961             | 79.8 | 5485      |
| 21    | 1.000     | 0.835         | 0.909             | 79.2 | 5441      |
| 25    | 1.000     | 0.873         | 0.826             | 79.5 | 5224      |

**Targets**: alive>0.5, recovered>0.85, var>0.95, L0 30-80

## Analysis

**frac_alive generalizes excellently.** All layers pass the 0.5 target with large margin (0.740-1.000). BatchTopK's batch-level selection is robust across layers. The lowest alive values (0.74-0.75) occur at middle layers (10, 13) where representations are most complex.

**frac_recovered is highly layer-dependent.** Range: 0.622-0.966. Layers meeting 0.85 target: 7 (0.966), 10 (0.919), 25 (0.873). Layers failing: 4 (0.622), 13 (0.783), 0 (0.828), 17 (0.789), 21 (0.835). Layer 4 is particularly poor. Note: layer 13 scored 0.783 here vs 0.874 in Exp 007, suggesting significant noise (~0.09) in this metric.

**frac_var_explained drops for late layers.** Early/middle layers: 0.988-0.995 (excellent). Layer 17: 0.961 (still passes). Layers 21: 0.909, 25: 0.826 (fail 0.95 target). Late layers have more complex representations that a small dictionary (expansion=4) struggles to reconstruct. These layers might need larger expansion.

**L0 is rock-steady** at ~79 across all layers (expected for fixed k=80).

**Red flags:**
1. Layer 4: frac_recovered=0.622 is poor — this layer may have qualitatively different activation patterns
2. Layers 21, 25: frac_var<0.95 — expansion=4 may be too small for late-layer complexity
3. Layer 13 noise: 0.783 vs 0.874 in Exp 007 (~0.09 difference) — frac_recovered has high variance

**Recommendations:**
- For production use across all layers, consider layer-group-specific configs: early (0-4): current config OK for alive, may need different LR for recovered. Late (21-25): needs larger expansion (6-8) for var_explained.
- For layer 13 optimization (our focus), continue with current config. The noise in recovered suggests running multiple seeds to get reliable comparisons.

**Overall**: The config generalizes well for frac_alive (the hardest problem to solve). frac_recovered and frac_var need layer-specific tuning for production deployment, but this is expected.
