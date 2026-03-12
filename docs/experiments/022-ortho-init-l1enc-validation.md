# Experiment 022: Orthogonal Init + L1 Encoder Validation

## Rationale
Exp021 found two promising results from Stuck Protocol:
- **Orthogonal init**: rec=0.905, alive=0.860 (rec above baseline mean 0.874)
- **L1 encoder 1e-4**: alive=0.937, rec=0.841 (alive above baseline, rec just below target)
- **L1 encoder 1e-5**: rec=0.901, alive=0.838

Multi-seed validate ortho_init (the most promising). Also test ortho_init + L1 encoder combinations.

## Setup
| GPU | Variant | Key Change |
|-----|---------|------------|
| 0 | ortho_s42 | Orthogonal init, seed 42 |
| 1 | ortho_s43 | Orthogonal init, seed 43 |
| 2 | ortho_s44 | Orthogonal init, seed 44 |
| 3 | ortho_s45 | Orthogonal init, seed 45 |
| 4 | ortho_l1_5e5 | Ortho init + L1 enc weight 5e-5 |
| 5 | ortho_l1_1e4 | Ortho init + L1 enc weight 1e-4 |
| 6 | l1_5e5 | L1 enc weight 5e-5 (no ortho, fine-grain between 1e-5 and 1e-4) |
| 7 | l1_2e4 | L1 enc weight 2e-4 (push alive higher) |

## Results
(pending)
