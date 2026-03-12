# Experiment 003: Expansion × K Sweep

## Rationale
Experiment 002 showed that reducing expansion from 16 to 8 was the strongest lever for frac_alive (10x improvement). The hypothesis is that further reducing expansion to 4 or 6 should continue this trend — fewer features means each gets more gradient signal. Simultaneously sweeping k (48, 64, 96) tests the sparsity/capacity tradeoff within each expansion level.

## Setup
Used current best defaults (dead_thresh=50K, auxk_alpha=1/32). Swept expansion {4, 6, 8} × k {48, 64, 96} across 8 GPUs (skipping known exp=8, k=64 point).

| GPU | expansion | k  | dict_size |
|-----|-----------|-----|-----------|
| 0   | 4         | 48  | 4608      |
| 1   | 4         | 64  | 4608      |
| 2   | 4         | 96  | 4608      |
| 3   | 6         | 48  | 6912      |
| 4   | 6         | 64  | 6912      |
| 5   | 6         | 96  | 6912      |
| 6   | 8         | 48  | 9216      |
| 7   | 8         | 96  | 9216      |

## Results
| variant   | frac_alive | frac_recovered | frac_var_explained | l0  | num_steps | status  |
|-----------|-----------|---------------|-------------------|-----|-----------|---------|
| exp4_k48  | 0.189     | 0.710         | 0.972             | 48  | 4499      | discard |
| **exp4_k64** | **0.547** | **0.772** | **0.977**       | 64  | 4862      | **keep** |
| exp4_k96  | 0.402     | 0.838         | 0.981             | 96  | 4777      | discard |
| exp6_k48  | 0.071     | 0.659         | 0.969             | 48  | 4607      | discard |
| exp6_k64  | 0.133     | 0.724         | 0.973             | 64  | 4699      | discard |
| exp6_k96  | 0.170     | 0.801         | 0.978             | 96  | 4635      | discard |
| exp8_k48  | 0.056     | 0.655         | 0.970             | 48  | 4471      | discard |
| exp8_k96  | 0.133     | 0.791         | 0.978             | 96  | 4387      | discard |

Previous best (exp=8, k=64): frac_alive=0.084, frac_recovered=0.729, frac_var=0.972

## Training logs

**exp4_k64 (WINNER):** Dead features drop dramatically from 4128 to 2421 during training, with acceleration in the warmdown phase.
```
step 000500 (10.6%) | l2: 0.0115 | auxk: 1.0086 | dead: 4128
step 002000 (43.7%) | l2: 0.0093 | auxk: 1.0048 | dead: 4053
step 003500 (73.8%) | l2: 0.0081 | auxk: 1.0020 | dead: 3781
step 004000 (83.5%) | l2: 0.0078 | auxk: 1.0010 | dead: 3569
step 004500 (93.4%) | l2: 0.0075 | auxk: 0.9999 | dead: 2421
```

**exp4_k96:** More active features per sample but lower frac_alive than k=64. Dead drops from 3569 to 2823.
```
step 000500 (9.9%)  | l2: 0.0097 | auxk: 1.0050 | dead: 3569
step 004500 (94.4%) | l2: 0.0059 | auxk: 1.0003 | dead: 2823
```

**exp4_k48:** Very slow revival — dead drops only from 4306 to 4070. Too few features fire per batch.
```
step 000500 (10.3%) | l2: 0.0124 | auxk: 1.0113 | dead: 4306
step 004000 (89.4%) | l2: 0.0090 | auxk: 1.0004 | dead: 4070
```

## Analysis

**Expansion=4 is a breakthrough.** exp=4, k=64 achieves frac_alive=0.547, crossing the 0.5 target (up from 0.084). The pattern from exp 002 (smaller dict → more alive) continues strongly: exp=4 beats exp=6 beats exp=8 at every k value.

**k=64 is the sweet spot for frac_alive at exp=4.** Counter-intuitively, k=96 gives lower frac_alive (0.402) than k=64 (0.547). This may be because with k=96, a core set of dominant features captures most of the variance, leaving marginal features with less gradient pressure. k=48 is too sparse — features fire too rarely to build gradient signal.

**The warmdown phase drives massive feature revival.** In exp4_k64, dead features drop from 3569 to 2421 between steps 4000-4500 (the LR warmdown phase). Lower LR may help the auxk loss revive features without disrupting already-alive features.

**frac_recovered lags frac_alive.** exp4_k96 has the best frac_recovered (0.838, near 0.85 target) but frac_alive=0.402. The extra capacity from more active features helps functional recovery but doesn't keep all dictionary features alive.

**Trends across the grid:**
- frac_alive: strongly dominated by expansion (4 >> 6 >> 8), with k=64 best within exp=4
- frac_recovered: strongly dominated by k (96 >> 64 >> 48) and weakly by expansion
- frac_var_explained: dominated by k (96 >> 64 >> 48), small expansion effect

**Next steps:** With frac_alive solved (0.547 > 0.5 target), focus shifts to frac_recovered (0.772, target 0.85). Options: try expansion=3 or 2, sweep LR, try architectural changes (BatchTopK, resampling) that could improve frac_recovered without sacrificing frac_alive.
