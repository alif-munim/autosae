# Experiment 029: Structural Ideas

## Rationale
Exp028 showed k_anneal and lr_1x are not significant improvements. This is experiment 4 since the last improvement (exp024). Need to try genuinely different approaches. Testing:
1. K up-annealing (opposite of down-annealing — curriculum learning for sparsity)
2. Decoder orthogonality loss (push features apart)
3. Cosine similarity loss (different loss landscape)
4. Combinations of promising but non-significant trends

## Setup
| GPU | Variant | Key Change |
|-----|---------|------------|
| 0 | k_up_40 | K up-anneal 40→80 (start very sparse, grow) |
| 1 | k_up_60 | K up-anneal 60→80 (milder up-anneal) |
| 2 | dec_ortho_01 | Decoder orthogonality loss weight=0.01 |
| 3 | dec_ortho_001 | Decoder orthogonality loss weight=0.001 |
| 4 | cosine_01 | Cosine similarity loss weight=0.1 |
| 5 | cosine_1 | Cosine similarity loss weight=1.0 |
| 6 | combined_lr_ka | lr=3.77e-4 + k_anneal 100→80 |
| 7 | enc_wd_1e-4 | Encoder weight decay=1e-4 |

## Results
| GPU | Tag | rec | alive | L0 | Notes |
|-----|-----|-----|-------|-----|-------|
| 0 | k_up_40 | 0.871 | 0.970 | 78.8 | Noise |
| 1 | k_up_60 | 0.869 | 0.964 | 79.0 | Noise |
| 2 | dec_ortho_01 | 0.891 | 0.970 | 79.0 | Suggestive but likely noise (+0.015) |
| 3 | dec_ortho_001 | 0.774* | 0.912 | 79.5 | *Unreliable (10K steps, cached data) |
| 4 | cosine_01 | 0.850 | 0.958 | 79.3 | Hurts recovered |
| 5 | cosine_1 | 0.821 | 0.990 | 79.6 | Tanks rec, improves alive (tradeoff) |
| 6 | combined_lr_ka | 0.886 | 0.980 | 79.9 | Noise |
| 7 | enc_wd_1e4 | 0.859 | 0.981 | 79.2 | Slightly hurts rec |

## Analysis
Nothing helps:
1. **K up-annealing**: Starting sparse doesn't benefit. Features need consistent k throughout.
2. **Cosine loss**: Competes poorly with L2. Higher weight shifts alive up but rec way down — just a different point on the Pareto frontier.
3. **Decoder orthogonality loss**: 0.01 weight gives marginal rec +0.015 but within noise. Not worth validating given k_anneal and lr_1x also showed similar suggestive signals but failed.
4. **Encoder weight decay**: Hurts recovered. Features need strong encoder weights.
5. **Combined lr + k_anneal**: Within noise, as expected from exp028 results.

## Decision: NO CHANGE
5th consecutive non-improving experiment since exp024. Stuck Protocol triggered.
