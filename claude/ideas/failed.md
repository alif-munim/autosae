# Failed Ideas — Dead Ends with Reasons

Ideas tried and conclusively rejected. Do NOT retry these without a fundamentally new approach.

## Architecture

### JumpReLU (exp017)
- **What**: Per-feature learned thresholds with rectangle function STE
- **Result**: Best recovered=0.665 vs BatchTopK's 0.887. Training L0 tracks target but eval L0 drops 20-40%.
- **Why it fails**: Per-feature thresholds don't learn well in 5-min budget with 4608 features. BatchTopK is conclusively superior.

### Switch SAE / MoE routing (exp032-033)
- **What**: MoE-style routing to expert sub-SAEs (arXiv:2410.08201)
- **Result**: Routing overhead costs 15-32% of training steps. All variants worse L2 than baseline. 8-expert version catastrophic (rec=-0.616).
- **Why it fails**: Router computation + load-balancing overhead too costly for 5-min training budget. Might work with longer budgets.

### Matryoshka + BatchTopK (exp030)
- **What**: Hierarchical prefix loss groups on BatchTopK features
- **Result**: Kills alive (2 groups: 0.49, 3 groups: 0.44, 4 groups: 0.36)
- **Why it fails**: Matryoshka prefix-loss conflicts with BatchTopK's even feature distribution. Features in later groups get starved.

### Subspace-constrained init (exp032)
- **What**: Initialize decoder within PCA subspace of activations (arXiv:2508.16929)
- **Result**: Catastrophic — 96% dead features, L0=5, rec=-0.21
- **Why it fails**: PCA-subspace features are inherently correlated. BatchTopK assumes diverse features. Even with scaled-down encoder (0.1x), features collapse.

### PolySAE / Polynomial decoder (exp037-038)
- **What**: Add polynomial feature interaction terms to decoder for ~3% extra params (arXiv:2602.01322)
- **Result**: frac_var improved negligibly (+0.001), loss_recovered catastrophically negative (-1.4 to -3.1)
- **Why it fails**: Polynomial interactions model statistical correlations in activations, NOT computational structure. The LLM's computation through each layer is approximately linear, so nonlinear decoder terms are noise that hurts downstream fidelity while barely helping reconstruction.

### Joint Training (exp042)
- **What**: Don't freeze primary SAE during residual phase — train both simultaneously with 0.1x LR for primary
- **Result**: rec=0.924 (WORSE than frozen primary 0.933), L0=70.9
- **Why it fails**: Joint loss signal from residual phase disrupts the primary's learned feature specialization. The primary SAE needs to be frozen for the residual SAE to learn a clean complementary signal.

### Partial Whitening (exp042)
- **What**: PCA whitening on only the bottom 25% of variance directions
- **Result**: rec=0.564, var=0.919 — catastrophic
- **Why it fails**: The partial transform doesn't compose correctly with scale_biases during loss_recovered evaluation. The hybrid (some dimensions whitened, others not) creates a scale mismatch.

### 3-Stage Boosted SAE (exp041)
- **What**: Primary + residual + residual-of-residual, three BatchTopK stages
- **Result**: rec=0.902-0.910 (WORSE than 2-stage baseline 0.933)
- **Why it fails**: 5-min budget split into 3 stages gives insufficient per-stage training time (2.4 + 1.6 + 1 min). The residual-of-residual signal is also very weak by the 3rd stage. 2-stage is the sweet spot for our budget.

### Resampling (exp006)
- **What**: Periodically reinitialize dead features based on worst-reconstructed examples
- **Result**: Catastrophic performance degradation
- **Why it fails**: Disrupts BatchTopK's batch-level selection mechanism

## Optimization

### Lion optimizer (exp027)
- **What**: Sign-based optimizer (Chen et al. 2023)
- **Result**: 82-90% dead features, catastrophic
- **Why it fails**: Sign updates too aggressive for SAE training — kills feature diversity immediately

### Higher beta1 (beta1=0.95, exp010)
- **What**: Increase Adam momentum
- **Result**: recovered<0.25, catastrophic
- **Why it fails**: Too much momentum smoothing prevents features from specializing

### Encoder LR 2x (exp010)
- **What**: Higher LR for encoder vs decoder
- **Result**: recovered<0.25, catastrophic
- **Why it fails**: Encoder-decoder LR mismatch destabilizes training

### Gradient accumulation (exp019-020)
- **What**: Accumulate gradients over 2-4 batches before optimizer step
- **Result**: alive=0.984 but rec=0.758 (half optimizer steps in same budget)
- **Why it fails**: Halves number of optimizer steps in fixed time budget. The step count reduction hurts more than batch size increase helps.

### PCA initialization (exp019)
- **What**: Initialize encoder/decoder from PCA components of activations
- **Result**: Catastrophic
- **Why it fails**: PCA components are ordered by variance, not sparsity. Creates highly correlated initial features.

### Tied encoder-decoder (exp019)
- **What**: Encoder = Decoder^T (shared weights)
- **Result**: Catastrophic
- **Why it fails**: Encoder and decoder need different properties — encoder for sparse coding, decoder for reconstruction

## Regularization

### Decoder orthogonality loss (exp029-031)
- **What**: L2 penalty on off-diagonal decoder weight correlations
- **Result**: Multi-seed validation: p=0.41 (not significant). "Consistent signal" across 2 runs was noise.
- **Why it fails**: With BatchTopK's even distribution, decoder columns don't overlap enough for orthogonality to matter.

### Encoder dropout (exp021)
- **What**: Dropout on encoder activations during training
- **Result**: At p=0.2, alive=0.989 but rec=0.526 — extreme tradeoff
- **Why it fails**: Dropout kills reconstruction quality. Any alive improvement is offset.

### Encoder weight decay (exp029)
- **What**: L2 regularization on encoder weights
- **Result**: No improvement
- **Why it fails**: Encoder weights are already implicitly regularized by decoder norm constraint

## Training schedule

### Cosine LR schedule (exp010-011, 019-020)
- **What**: Cosine annealing instead of linear warmdown
- **Result**: Multi-seed: rec=0.883±0.020, alive=0.862±0.033. Delta vs linear warmdown: rec+0.008, alive-0.030 (not significant)
- **Why it fails**: Linear warmdown is simpler and equally effective

### K up-annealing (exp029)
- **What**: Start with low k, increase to target
- **Result**: No improvement
- **Why it fails**: Features learned at low k don't transfer well to high k regime

### Longer warmup (exp019)
- **What**: Extended warmup beyond 1000 steps
- **Result**: No improvement
- **Why it fails**: 1000 steps is sufficient for this training budget

### L2 weight regularization (exp037)
- **What**: L2 penalty on encoder and decoder weights (arXiv:2603.04198)
- **Result**: lambda=1e-10 no effect; 1e-8 slight degradation (rec 0.862); 1e-6 catastrophic (alive 0.714, rec 0.745)
- **Why it fails**: Even moderate weight penalties degrade BatchTopK. The paper reported ~90% feature death with TopK; BatchTopK is more robust but still harmed. Weight reg conflicts with the unit-norm decoder constraint.

## Initialization

### Orthogonal init (exp021-022)
- **What**: Orthogonal initialization for encoder/decoder weights
- **Result**: Consistent tradeoff: rec +0.036 but alive -0.105. Not a frontier shift.
- **Why it fails**: Orthogonal features are better at reconstruction but worse at diverse coverage. Net effect is a tradeoff, not improvement.

### Original-space loss with whitened encoding (exp046)
- **What**: Train SAE in whitened space but compute L2 loss in original (un-whitened) space. Hypothesis: preserves eigenvalue weighting while benefiting from decorrelation.
- **Result**: Layer 13: rec drops -0.009 (0.943 vs 0.952 at eps=0.03). Layer 25: negligible effect on both rec and var.
- **Why it fails**: The benefit of soft whitening comes from EQUAL weighting of all PCA dimensions in the loss. Original-space loss reweights by eigenvalues, which undoes this benefit. The decorrelation only helps the encoder find features; the loss is what drives capacity allocation.
