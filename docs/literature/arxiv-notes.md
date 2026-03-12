# arxiv search notes — mar10

## Papers that motivated experiments

### Switch Sparse Autoencoders (arXiv:2410.08201)
- **Key idea**: MoE-style routing to expert sub-SAEs. Router assigns tokens to experts, each expert specializes.
- **Searched during**: Stuck Protocol after exp029 (5 consecutive non-improving experiments)
- **Experiments**: exp032 (initial), exp033 (re-run with 3D fix)
- **Outcome**: FAILED. Routing overhead costs 15-32% of training steps in 5-min budget. All variants worse than baseline. 8-expert version catastrophic.
- **Conclusion**: Not viable for short training budgets. Might work with 30+ min budgets.

### Subspace-Constrained SAE Init (arXiv:2508.16929)
- **Key idea**: Initialize decoder within PCA subspace of activations. Random directions WITHIN subspace, not PCA components directly.
- **Searched during**: Stuck Protocol after exp029
- **Experiments**: exp032
- **Outcome**: FAILED. Catastrophic — 96% dead, rec=-0.21. PCA-subspace features too correlated for BatchTopK.
- **Conclusion**: Fundamental incompatibility with BatchTopK. Do not retry.

### Stable and Steerable SAEs with Weight Regularization (arXiv:2603.04198, 2026-03-04)
- **Key idea**: L2 weight regularization for SAE training stability
- **Searched during**: Research Phase (initial arxiv search)
- **Status**: NOT YET TRIED. Listed in research agenda as potential noise-band tightener.

## Papers found but not yet tried

### Boosted/Residual SAEs (arXiv:2507.12990) — TESTING IN EXP037
- **Key idea**: Frozen primary SAE + trainable residual SAE on reconstruction error. x ≈ x_hat + e_hat.
- **Architecture**: Residual SAE has no decoder bias (prevents correction when features absent). Outputs combine additively.
- **Training**: Residual SAE trains with standard loss on (x - x_hat_primary) residuals. Primary frozen during residual training.
- **Their results**: +25-27% explained variance on domain-specific data, general performance unchanged.
- **Our plan**: Split 5-min budget (3 min primary + 2 min residual). Residual SAE smaller (exp=1, k=20-40).
- **Risk**: Their setup was domain-specific residuals; ours is general. May not help if primary already captures general features well.

### PolySAE (arXiv:2602.01322) — TESTING IN EXP037
- **Key idea**: Polynomial decoder with feature interaction terms. Linear encoder preserved for interpretability.
- **Architecture**: x_hat = W_dec @ f + W_int @ interactions(f) + b_dec. Uses low-rank tensor factorization on shared projection subspace.
- **Their results**: +8% probing F1, 2-10x larger class separation, only 3% param overhead on GPT2. Interaction weights uncorrelated with co-occurrence (r=0.06 vs 0.82).
- **Our plan**: Project features to rank-r subspace, compute pairwise products, decode. r=8 gives ~1% overhead, r=16 gives ~2%.
- **Risk**: Interaction terms may not help with BatchTopK's already-sparse features. Extra compute in decode path.

### Contrastive auxiliary loss (arXiv:2511.05541) — BLOCKED
- **Key idea**: Contrastive loss on adjacent token features for temporal consistency.
- **Architecture**: Operates on top 20% "high-level" features. Pairs (z_t, z_{t-1}) from same sequence.
- **Their results**: Better semantic probing, reduced smoothness scores, Pareto-dominated baselines for steering.
- **BLOCKED**: Requires sequential token pairs. Our cached activations are shuffled individual tokens with no sequence structure preserved. Would need to modify activation caching/loading.

### MonoLoss (arXiv:2602.12403) — BLOCKED
- **Key idea**: Auxiliary loss directly optimizing MonoScore (semantic consistency of feature activations).
- **Architecture**: L_mono = 1 - mean(MS_k). For BatchTopK, lambda=1e-4 to 5e-4. O(N) algorithm.
- **Their results**: MonoScore 0.361→0.514, class purity 0.152→0.723, R² drop <1% for BatchTopK.
- **BLOCKED**: MonoScore computation requires cosine similarity of input embeddings to measure semantic consistency. Our cached activations lack the semantic labels/embeddings needed. Could use activation cosine similarity as proxy but that's untested.

### L2 Weight Regularization (arXiv:2603.04198) — TESTING IN EXP037
- **Key idea**: L2 penalty on encoder and decoder weights. Loss += λ(||W_enc||² + ||W_dec||²).
- **Their results**: Cross-seed feature consistency 1.9%→22.5%, steering success 6.3%→13.0%.
- **WARNING**: Causes ~90% feature death with TopK. BatchTopK behavior unknown.
- **Our plan**: Conservative sweep λ={1e-10, 1e-8, 1e-6, 1e-4}. Watch alive closely.
- **Interactions**: Best with tied init (we already do enc=dec.T) and unit-norm decoder (we already do this).

### Sanity Checks for Sparse Autoencoders (2026-02-15)
- **Key idea**: Do SAEs beat random baselines? Evaluation methodology concerns.
- **Relevance**: Methodological — useful for validating our evaluation approach.

### Sparse Crosscoders for diffing MoEs (2026-03-06)
- **Key idea**: Crosscoder architecture for comparing model internals.
- **Relevance**: Different problem setting (model comparison, not single-model interpretability).

## Key techniques from reference implementations (dictionary_learning/trainers/)

- **TopK**: Auxiliary loss for dead features — our baseline before BatchTopK
- **BatchTopK**: Batch-level top-k selection — our breakthrough architecture (exp006)
- **JumpReLU**: Learned per-feature thresholds — tried and rejected (exp017)
- **GatedAnneal**: p-annealing from L1->L0, adaptive sparsity coefficient — not tried
- **PAnneal**: Similar p-annealing on standard autoencoder — not tried
- **Matryoshka**: Hierarchical prefix loss groups — tried and rejected with BatchTopK (exp030)

## Search methodology

Searches conducted:
1. **Initial search** (Research Phase): `--keywords "sparse autoencoder" "training" --category cs.LG --max-results 20 --sort-by submittedDate`
2. **Stuck Protocol search** (after exp029): `--keywords "sparse autoencoder" --category cs.LG --max-results 30 --sort-by submittedDate` + perplexity search for "sparse autoencoder training tricks improvements beyond TopK 2025 2026"
3. **Targeted search** (after Stuck Protocol): Looked up specific papers on Switch SAEs, subspace init, boosted SAEs
