# Experiment 001: Baseline

## Rationale
Establish baseline metrics with the default TopK SAE configuration before any modifications. Needed to identify the primary bottlenecks.

## Setup
Unmodified `train_sae.py`: TopK SAE, expansion=16, k=64, lr=auto (~4.7e-5), auxk_alpha=1/32, DEAD_FEATURE_THRESHOLD=10M tokens, layer 13.

## Results
| variant  | frac_alive | frac_recovered | frac_var_explained | l0   | num_steps | status |
|----------|-----------|---------------|-------------------|------|-----------|--------|
| baseline | 0.008     | 0.620         | 0.965             | 64.0 | 4838      | keep   |

## Training logs
```
step 000000 (0.0%)  | l2: 0.8254 | auxk: 0.0000 | dead: 0     | lrm: 0.000
step 000500 (9.1%)  | l2: 0.0135 | auxk: 0.0000 | dead: 0     | lrm: 1.000
step 001000 (19.0%) | l2: 0.0123 | auxk: 0.0000 | dead: 0     | lrm: 1.000
step 001500 (29.8%) | l2: 0.0123 | auxk: 1.3953 | dead: 8309  | lrm: 1.000
step 002000 (40.0%) | l2: 0.0118 | auxk: 1.0770 | dead: 12326 | lrm: 1.000
step 003500 (72.3%) | l2: 0.0109 | auxk: 1.0165 | dead: 17641 | lrm: 1.000
step 004000 (82.7%) | l2: 0.0107 | auxk: 1.0103 | dead: 17877 | lrm: 0.866
step 004500 (93.3%) | l2: 0.0106 | auxk: 1.0025 | dead: 17937 | lrm: 0.336
```
Key observations:
- auxk loss is 0.0 until step ~1500 (DEAD_FEATURE_THRESHOLD=10M / BATCH_SIZE=8192 ≈ 1220 steps)
- Dead features climb monotonically from 0 → 8309 → 17937 out of 18432 (97.3%)
- The auxk loss hovers near 1.0 once active — it's normalized so ~1.0 means the dead features reconstruct about as well as the mean, i.e. barely helping
- l2 loss is still decreasing at end (0.0106) — optimization could go further

## Analysis
**frac_alive=0.008 is catastrophic.** With dict_size=18432 and k=64, only 0.35% of features can fire per sample. The dead feature threshold of 10M tokens delays auxk loss until 25% through training, by which point most features are already dead. The auxk loss at 1/32 weight is too weak to revive them in the remaining 75% of training.

Two clear attack vectors:
1. **Lower the dead feature threshold** — let auxk loss engage immediately
2. **Reduce dict_size** — fewer features means each gets more gradient signal. Expansion=8 (9216 features) vs expansion=16 (18432) halves the problem.
