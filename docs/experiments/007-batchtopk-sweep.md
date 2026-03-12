# Experiment 007: BatchTopK k/LR Sweep

## Rationale
Exp 006 showed BatchTopK achieves frac_alive=0.916 but frac_recovered=0.807 (below target). Need to push recovered above 0.85 while maintaining alive advantage. Hypothesis: higher k (80, 96) should improve recovered (more active features = more capacity for reconstruction) while BatchTopK maintains alive.

## Setup
All runs use BatchTopK (train_sae_exp1.py), exp=4, dead_thresh=50K, auxk=1/32.

| GPU | Variant         | k  | LR       | auxk_alpha |
|-----|----------------|-----|----------|-----------|
| 0   | btk_k80        | 80  | 7.54e-4  | 1/32      |
| 1   | btk_k96        | 96  | 7.54e-4  | 1/32      |
| 2   | btk_k80_lr2.5x | 80  | 9.42e-4  | 1/32      |
| 3   | btk_k96_lr2.5x | 96  | 9.42e-4  | 1/32      |
| 4   | btk_lr3x       | 64  | 1.13e-3  | 1/32      |
| 5   | btk_lr5x       | 64  | 1.89e-3  | 1/32      |
| 6   | btk_auxk1_16   | 64  | 7.54e-4  | 1/16      |
| 7   | btk_k80_lr3x   | 80  | 1.13e-3  | 1/32      |

## Results
| variant         | frac_alive | frac_recovered | frac_var_explained | l0   | num_steps | status   |
|----------------|-----------|---------------|-------------------|------|-----------|----------|
| **btk_k80**    | **0.868** | **0.874**     | **0.986**         | 79.0 | 4422      | **keep** |
| btk_k96        | 0.853     | **0.903**     | 0.987             | 94.8 | 4668      | keep-alt |
| btk_k80_lr2.5x | 0.928    | 0.804         | 0.986             | 79.8 | 4650      | discard  |
| btk_k96_lr2.5x | 0.937    | 0.851         | 0.987             | 95.3 | 4685      | discard  |
| btk_lr3x       | 0.964     | 0.589         | 0.986             | 64.6 | 4882      | discard  |
| btk_lr5x       | 0.956     | 0.419         | 0.987             | 64.9 | 5021      | discard  |
| btk_auxk1_16   | 0.945     | 0.757         | 0.985             | 63.5 | 4674      | discard  |
| btk_k80_lr3x   | 0.967     | 0.681         | 0.987             | 79.2 | 4689      | discard  |

Previous best (TopK, exp=4, k=64, lr_2x): alive=0.505, recovered=0.858

## Analysis

**btk_k80 meets ALL targets.** frac_alive=0.868 (+72%), frac_recovered=0.874 (+2%), L0=79.0 (within 30-80), frac_var=0.986. This is the strongest overall config. Promoted to `train_sae.py`.

**btk_k96 has the best frac_recovered ever (0.903)** but L0=94.8 is above the soft 30-80 target. For use cases where L0~95 is acceptable, this is superior.

**Higher LR consistently trades recovered for alive in BatchTopK.** At lr_2x: alive=0.868, recovered=0.874. At lr_2.5x: alive=0.928, recovered=0.804. At lr_3x: alive=0.967, recovered=0.681. The alive/recovered Pareto curve is smooth and predictable.

**BatchTopK + higher k is the winning combination.** The batch-level selection maintains high alive even at k=80/96, while higher k provides more capacity for reconstruction. This is the key insight: BatchTopK eliminates the alive-k tradeoff that plagued standard TopK.

**Promoted BatchTopK k=80 as new default** (commit `1abcad7`). Deleted variant scripts.
