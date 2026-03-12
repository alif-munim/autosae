# Experiment 021: Stuck Protocol — Structural Ideas

## Rationale
Triggered Stuck Protocol after 9 consecutive experiments without improvement. Plateau diagnosis: 5-min budget is the fundamental bottleneck (training loss still decreasing at end). All hyperparameter variations within noise. Need ideas that make each training step more effective.

Applied brainstorming frameworks:
- **Cross-pollination**: Dropout (standard NN), denoising AE, orthogonal init
- **Recent literature**: L1 encoder weight regularization (arxiv 2603.04198)
- **Simplification**: Remove auxk, remove warmup, remove gradient projection

## Setup
| GPU | Variant | Key Change |
|-----|---------|------------|
| 0 | dropout_10 | Encoder dropout p=0.1 (force feature distribution) |
| 1 | dropout_20 | Encoder dropout p=0.2 (more aggressive) |
| 2 | ortho_init | Orthogonal decoder initialization (max initial diversity) |
| 3 | denoise_01 | Input noise σ=0.01 * norm (denoising AE) |
| 4 | denoise_05 | Input noise σ=0.05 * norm (stronger denoising) |
| 5 | l1_enc_1e5 | L1 encoder weight penalty λ=1e-5 |
| 6 | l1_enc_1e4 | L1 encoder weight penalty λ=1e-4 |
| 7 | minimal | Remove auxk + warmup + grad_proj (simplification test) |

## Hypotheses
- **Encoder dropout**: Randomly zeroing features during training forces the SAE to distribute information across more features (can't rely on few dominant ones). Expected: alive↑, recovered neutral.
- **Orthogonal init**: Maximally different starting directions prevent early feature collapse. Expected: alive↑ by ~5%.
- **Input noise**: Denoising objective regularizes the SAE, learning more robust features. Expected: recovered↑ by ~2%.
- **L1 encoder weight**: Encourages sparse encoder patterns, may help feature specialization. Expected: alive↑.
- **Minimal config**: Test if auxk, warmup, and gradient projection actually matter for BatchTopK. Expected: neutral (exp013-014 suggested they're all individually neutral).

## Results
(pending)
