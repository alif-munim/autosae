# Experiment 046: Original-Space Loss with Whitened Encoding

## Rationale
Hypothesis: Training SAE in whitened space but computing L2 loss in original (un-whitened) space could maintain eigenvalue weighting while benefiting from decorrelation.

## Setup
Layer 13 and Layer 25, seed 42. Compare whitened-space loss (baseline) vs original-space loss at various eps.

## Results

### Layer 13
| Config | rec | alive | var | L0 |
|--------|-----|-------|-----|-----|
| eps=0.03, whitened loss | **0.952** | 1.000 | **0.987** | 79.9 |
| eps=0.03, orig loss | 0.943 | 1.000 | 0.987 | 79.9 |
| eps=0.1, orig loss | 0.937 | 0.998 | 0.986 | 79.2 |

### Layer 25
| Config | rec | alive | var | L0 |
|--------|-----|-------|-----|-----|
| eps=0.1, whitened loss | 0.929 | 1.000 | 0.830 | 79.4 |
| eps=0.1, orig loss | 0.927 | 1.000 | 0.829 | 79.0 |
| eps=0.03, whitened loss | **0.931** | 1.000 | **0.832** | 79.6 |
| eps=0.03, orig loss | 0.930 | 1.000 | 0.832 | 80.0 |
| no whitening | 0.924 | 1.000 | 0.818 | 78.6 |

## Analysis

### Original-space loss HURTS rec, no effect on var

- **Layer 13**: orig loss drops rec by -0.009 at eps=0.03 (0.943 vs 0.952). var unchanged.
- **Layer 25**: orig loss has negligible effect on both rec and var (differences <0.002).
- The hypothesis was WRONG: the benefit of whitening comes from equal weighting of all PCA dimensions in the loss. Original-space loss reweights by eigenvalues, removing this benefit.

### Layer 25 no-whitening baseline confirms corrected analysis
- No whitening: rec=0.924, var=0.818
- This matches exp040's layer 25 (rec=0.925, var=0.819)
- Confirms that whitening helps layer 25 (eps=0.03 whitened: rec=0.931 +0.007, var=0.832 +0.014)

## Decision: DEAD END
Original-space loss does not help. Add to failed.md.
