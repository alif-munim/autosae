# Experiment 016: Layer-Specific Tuning

## Rationale
Exp 015 validated warmdown_0.3 across layers. Key issues: late layers (21, 25) have low var_explained, layer 4 is just below recovered target. Try layer-specific fixes.

## Setup
| GPU | Layer | Change |
|-----|-------|--------|
| 0 | 21 | expansion=6 (fix var) |
| 1 | 21 | expansion=8 (fix var) |
| 2 | 25 | expansion=6 (fix var) |
| 3 | 25 | expansion=8 (fix var) |
| 4 | 4 | warmdown=0.4 (push recovered over 0.85) |
| 5 | 4 | warmdown=0.5 (aggressive cooldown for layer 4) |
| 6 | 4 | k=72 (fewer features, better per-feature quality) |
| 7 | 0 | k=88 (more features for recovered at early layer) |

## Results
(pending)
