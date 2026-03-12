# Experiment 002: Lower Dead Feature Threshold + Hyperparameter Sweep

## Rationale
The baseline's catastrophic dead feature rate (99.2%) was caused by the DEAD_FEATURE_THRESHOLD of 10M tokens delaying auxk loss until 25% through training. Lowering to 50K (engaging at step ~6) should allow the full training budget for dead feature revival. Simultaneously swept auxk_alpha, expansion, and k to find the optimal combination.

## Setup
Changed `DEAD_FEATURE_THRESHOLD` from 10,000,000 to 50,000 (commit `2dd2736`). Ran 8 parallel variants:

| GPU | Variant   | auxk_alpha | expansion | k   |
|-----|-----------|-----------|-----------|-----|
| 0   | auxk1_32  | 1/32      | 16        | 64  |
| 1   | auxk1_16  | 1/16      | 16        | 64  |
| 2   | auxk1_8   | 1/8       | 16        | 64  |
| 3   | auxk1_4   | 1/4       | 16        | 64  |
| 4   | auxk1_2   | 1/2       | 16        | 64  |
| 5   | exp8      | 1/32      | 8         | 64  |
| 6   | k128      | 1/32      | 16        | 128 |
| 7   | k32       | 1/32      | 16        | 32  |

## Results
| variant  | frac_alive | frac_recovered | frac_var_explained | l0    | num_steps | status  |
|----------|-----------|---------------|-------------------|-------|-----------|---------|
| auxk1_32 | 0.042     | 0.680         | 0.971             | 64.0  | 4886      | discard |
| auxk1_16 | 0.022     | 0.649         | 0.967             | 64.0  | 4756      | discard |
| auxk1_8  | 0.014     | 0.647         | 0.966             | 64.0  | 4725      | discard |
| auxk1_4  | 0.010     | 0.619         | 0.964             | 64.0  | 4761      | discard |
| auxk1_2  | 0.010     | 0.603         | 0.964             | 64.0  | 4750      | discard |
| **exp8** | **0.084** | **0.729**     | **0.972**         | 64.0  | 5614      | **keep** |
| k128     | 0.085     | 0.796         | 0.978             | 128.0 | 4720      | discard |
| k32      | 0.012     | 0.521         | 0.961             | 32.0  | 4823      | discard |

## Training logs

**auxk1_32 (expansion=16, baseline auxk):** auxk engages immediately (dead=17753 at step 500 vs dead=0 at step 500 in baseline). Dead count barely changes (17753→17717). Only ~700 features revived out of 18432.
```
step 000500 (8.6%)  | l2: 0.0131 | auxk: 1.0149 | dead: 17753
step 004500 (91.1%) | l2: 0.0094 | auxk: 1.0020 | dead: 17717
```

**exp8 (expansion=8):** Halved dict_size (9216 features). Dead count starts lower (8674) and drops to 8454. More features per proportion stay alive since each gets 2x the gradient signal.
```
step 000500 (9.3%)  | l2: 0.0124 | auxk: 1.0169 | dead: 8674
step 005500 (98.2%) | l2: 0.0083 | auxk: 1.0003 | dead: 8454
```

**k128 (expansion=16, k=128):** More active features per sample. Dead count 16982→16872. Best frac_recovered (0.796) but L0=128 is too high for interpretability.
```
step 000500 (10.2%) | l2: 0.0104 | auxk: 1.0071 | dead: 16982
step 004500 (95.3%) | l2: 0.0067 | auxk: 1.0009 | dead: 16872
```

## Analysis

**Surprising finding: increasing auxk_alpha *hurts*.** Higher auxk_alpha (1/16 → 1/2) monotonically degraded frac_alive and frac_recovered. The auxk loss at higher weights may distort the reconstruction objective, causing features that *were* alive to die. The default 1/32 is the best among the auxk variants.

**Reducing dict_size is the strongest lever.** Expansion=8 achieved 10x improvement in frac_alive (0.008→0.084) and +11% frac_recovered (0.620→0.729) with better variance explained too. The mechanism is clear: with half the features, each gets 2x the gradient signal and 2x the chance of being selected.

**k=128 has best absolute recovery but L0 is too high.** Doubling k to 128 achieves frac_recovered=0.796 (target: 0.85) but L0=128 is outside the interpretability target of 30-80.

**k=32 is too sparse.** It degraded everything — too few active features means too little capacity.

**Next steps:** Keep expansion=8 as default (commit `10b0ea8`). Explore further within this regime: sweep k around 48-96 with expansion 4-12, and try architectural changes (BatchTopK, dead feature resampling) to push frac_alive above 0.5.
