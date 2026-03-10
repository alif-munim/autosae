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

### Boosted/Residual SAEs (arXiv:2507.12990)
- **Key idea**: Train primary SAE, then secondary SAE on residuals. Ensemble approach.
- **Potential**: Could split 5-min budget (3 min primary + 2 min residual). Novel direction.
- **Priority**: HIGH — next architecture to try

### PolySAE (arXiv:2602.01322)
- **Key idea**: Add polynomial decoder interactions for ~3% more parameters.
- **Potential**: Small parameter increase, could shift Pareto frontier.
- **Priority**: MEDIUM

### Contrastive auxiliary loss (arXiv:2511.05541)
- **Key idea**: Encourage consistent features across adjacent tokens.
- **Potential**: May improve feature quality without hurting alive/rec.
- **Priority**: MEDIUM

### MonoLoss (arXiv:2602.12403)
- **Key idea**: Auxiliary loss specifically designed for monosemantic features.
- **Potential**: Direct optimization of interpretability objective.
- **Priority**: MEDIUM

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
