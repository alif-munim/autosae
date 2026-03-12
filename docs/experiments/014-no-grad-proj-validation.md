# Experiment 014: No Gradient Projection Validation

## Rationale
Exp 013 found that removing gradient projection on decoder gives recovered=0.900 (vs baseline mean 0.887). Need multi-seed validation and combination testing.

## Setup
All runs use BatchTopK, k=80, warmdown=0.3, LR=7.54e-4, dead_thresh=50K.

| GPU | Variant | Key Change |
|-----|---------|------------|
| 0-3 | no_grad_proj seeds 42-45 | Multi-seed validation |
| 4 | exp5_no_proj | expansion=5 + no grad proj |
| 5 | no_auxk_no_proj | auxk=0 + no grad proj |
| 6 | exp3_repeat | expansion=3 repeat (noise check) |
| 7 | exp5_no_auxk_no_proj | expansion=5 + auxk=0 + no grad proj |

## Results
(pending)
