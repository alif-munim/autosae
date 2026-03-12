# Experiment 004: LR, Expansion, and Warmdown Sweep

## Rationale
With frac_alive solved (0.547 > 0.5 target) via expansion=4, the focus shifts to frac_recovered (0.772, target 0.85). Three hypotheses tested:
1. **LR may be suboptimal**: The auto-LR formula was tuned for larger dictionaries. At exp=4, a higher LR might reach better solutions in the 5-min budget.
2. **Even smaller expansion** (2, 3): Continuing the trend that fewer features → more alive. Risk: too few features for functional recovery.
3. **Longer warmdown**: Since warmdown drives feature revival (Exp 003), extending it might help.

## Setup
All runs use exp=4, k=64 unless otherwise noted. Auto-LR for exp=4 is 3.77e-4.

| GPU | Variant      | Change              |
|-----|-------------|---------------------|
| 0   | lr_0.5x     | LR=0.000189         |
| 1   | lr_2x       | LR=0.000754         |
| 2   | lr_3x       | LR=0.001131         |
| 3   | lr_5x       | LR=0.001886         |
| 4   | exp3        | expansion=3 (auto-LR=4.35e-4) |
| 5   | exp2        | expansion=2 (auto-LR=5.33e-4) |
| 6   | warmdown_0.4| warmdown_ratio=0.4  |
| 7   | warmdown_0.6| warmdown_ratio=0.6  |

## Results
| variant      | frac_alive | frac_recovered | frac_var_explained | l0 | num_steps | status  |
|-------------|-----------|---------------|-------------------|-----|-----------|---------|
| lr_0.5x     | 0.238     | 0.711         | 0.972             | 64  | 4235      | discard |
| **lr_2x**   | **0.505** | **0.858**     | **0.984**         | 64  | 4531      | **keep** |
| lr_3x       | 0.087     | 0.458         | 0.977             | 64  | 4515      | discard |
| lr_5x       | 0.560     | 0.825         | 0.986             | 64  | 4362      | discard |
| exp3        | 0.975     | 0.565         | 0.981             | 64  | 4502      | discard |
| exp2        | —         | —             | —                 | —   | —         | crash   |
| warmdown_0.4| 0.235     | 0.755         | 0.975             | 64  | 4573      | discard |
| warmdown_0.6| 0.210     | 0.736         | 0.974             | 64  | 4468      | discard |

Previous best (exp=4, k=64, auto-LR): frac_alive=0.547, frac_recovered=0.772, frac_var=0.977

## Training logs

**lr_2x (WINNER):** Steady dead feature decline from 3391 to 2286. Higher LR reaches better l2 (0.0049) vs auto (0.0075).
```
step 000500 (11.1%) | l2: 0.0090 | auxk: 1.0034 | dead: 3391
step 002500 (58.6%) | l2: 0.0056 | auxk: 1.0015 | dead: 2582
step 004500 (99.6%) | l2: 0.0049 | auxk: 1.0002 | dead: 2286
```

**lr_3x (COLLAPSED at step ~3500):** Dead features initially decrease (4142→3253) then spike back to 4240. l2 jumps from 0.0056 to 0.0076 and auxk spikes to 1.19.
```
step 003000 (68.4%) | l2: 0.0056 | auxk: 1.0031 | dead: 3419
step 003500 (79.0%) | l2: 0.0076 | auxk: 1.1905 | dead: 3253  ← instability begins
step 004000 (89.5%) | l2: 0.0076 | auxk: 1.0006 | dead: 4240  ← features died en masse
```

**exp3 (frac_alive=0.975!):** Nearly all features alive — dead drops from 2889 to just 91. But frac_recovered=0.565 is terrible. dict_size=3456 is too small for the model.
```
step 003500 (79.7%) | l2: 0.0077 | dead: 2092
step 004000 (89.7%) | l2: 0.0062 | dead: 309   ← massive revival in late training
step 004500 (100%)  | l2: 0.0058 | dead: 91    ← nearly all alive
```

## Analysis

**LR was the missing piece.** 2x auto-LR achieves both targets simultaneously: frac_alive=0.505 (>0.5) and frac_recovered=0.858 (>0.85). The higher LR reaches lower l2 loss (0.0049 vs 0.0075 at auto), meaning better reconstruction, while maintaining enough alive features.

**LR has a sharp instability cliff between 2x and 3x.** lr_3x collapsed at step ~3500 with a sudden l2 spike and mass feature death. Curiously, lr_5x doesn't collapse — it may bypass the instability region and find a different basin. The frac_alive vs LR curve is non-monotonic: 0.5x=0.238, 1x=0.547, 2x=0.505, 3x=0.087, 5x=0.560.

**Expansion=3 keeps features alive but kills recovery.** With dict_size=3456, essentially all features are alive (0.975) but the dictionary is too small to faithfully represent the model. The alive/recovered tradeoff has a Pareto frontier — we need to find the optimal point.

**Longer warmdown hurts.** Both warmdown_ratio=0.4 and 0.6 degraded all metrics vs the default 0.2. More warmdown = less time at full LR for main training.

**Next steps:** Both primary targets are met (frac_alive=0.505, frac_recovered=0.858). Now optimize further: fine-tune LR around 2x (try 1.5x, 1.8x, 2.2x, 2.5x), explore architectural changes (BatchTopK, resampling) that might push further.
