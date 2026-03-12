# Experiment 009: BatchTopK Expansion/K/Auxk Sweep

## Rationale
Test whether BatchTopK can use larger expansion (more features) while maintaining alive advantage. Also fine-tune k around 80 and test auxk sensitivity.

## Setup
All runs use BatchTopK, lr=7.54e-4, dead_thresh=50K.

| GPU | Variant | expansion | k | auxk_alpha |
|-----|---------|-----------|---|-----------|
| 0 | btk_exp6_k80 | 6 | 80 | 1/32 |
| 1 | btk_exp8_k80 | 8 | 80 | 1/32 |
| 2 | btk_exp6_k96 | 6 | 96 | 1/32 |
| 3 | btk_exp8_k96 | 8 | 96 | 1/32 |
| 4 | btk_k72 | 4 | 72 | 1/32 |
| 5 | btk_k88 | 4 | 88 | 1/32 |
| 6 | btk_auxk1_16 | 4 | 80 | 1/16 |
| 7 | btk_auxk1_64 | 4 | 80 | 1/64 |

## Results
| variant | frac_alive | frac_recovered | frac_var | L0 | status |
|---------|-----------|---------------|----------|------|--------|
| btk_exp6_k80 | 0.502 | 0.888 | 0.984 | 78.8 | discard |
| btk_exp8_k80 | 0.266 | 0.843 | 0.982 | 79.7 | discard |
| btk_exp6_k96 | 0.540 | 0.915 | 0.985 | 94.4 | discard |
| btk_exp8_k96 | 0.262 | 0.836 | 0.982 | 95.4 | discard |
| btk_k72 | 0.906 | 0.859 | 0.986 | 71.3 | discard |
| **btk_k88** | 0.834 | **0.906** | 0.987 | 87.3 | keep-alt |
| btk_auxk1_16 | 0.886 | 0.869 | 0.986 | 79.1 | discard |
| btk_auxk1_64 | 0.910 | 0.829 | 0.986 | 79.5 | discard |

Current best (btk_k80): alive=0.868, recovered=0.874, var=0.986, L0=79

## Analysis

**Larger expansion degrades alive significantly.** BatchTopK's advantage is reduced at exp=6 (alive=0.502-0.540 vs 0.868 at exp=4) and nearly eliminated at exp=8 (0.262-0.266). The recovered improvement from more features doesn't justify the alive loss.

**btk_k88 is a strong alternative.** recovered=0.906 (+3.7% over k80) with alive=0.834 (still well above 0.5). L0=87 is only 7 above the soft target. For applications where L0~87 is acceptable, this is the better config.

**The k-frac_recovered curve is smooth:** k72→k80→k88→k96 gives recovered 0.859→0.874→0.906→0.903. The k88 sweet spot has highest recovered, suggesting marginal returns flatten at k96.

**auxk has minimal effect at BatchTopK k=80.** 1/16 vs 1/32 vs 1/64 gives recovered 0.869/0.874/0.829 and alive 0.886/0.868/0.910. The tradeoff is small; 1/32 remains optimal.

**No config change.** btk_k80 remains the best balanced config for all targets.
