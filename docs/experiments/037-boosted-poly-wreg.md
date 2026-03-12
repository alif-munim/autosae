# Experiment 037: Boosted SAE, PolySAE, L2 Weight Regularization

## Rationale
Three independent ideas from literature search, tested in parallel:
1. **Boosted/Residual SAE** — train primary SAE, then secondary on residuals (arXiv:2507.12990)
2. **PolySAE** — polynomial decoder with feature interaction terms (arXiv:2602.01322)
3. **L2 weight regularization** — penalize encoder/decoder weight norms (arXiv:2603.04198)

## Literature
- Boosted SAE: arXiv:2507.12990 (Switch Protocol search after exp029)
- PolySAE: arXiv:2602.01322 (research agenda)
- L2 weight reg: arXiv:2603.04198 (initial arxiv search)

## Setup
8 GPUs, commit b6c1ce0 (exp=2, k=80):

| GPU | Variant | Key params |
|-----|---------|------------|
| 0 | boost_60_k20 | 60% budget primary (3min), 40% residual (2min), resid k=20 exp=1 |
| 1 | boost_60_k40 | Same but resid k=40 |
| 2 | poly_r8 | PolySAE rank=8 interaction subspace (36 interaction terms, +1.1% params) |
| 3 | poly_r16 | PolySAE rank=16 (136 interaction terms, +3.6% params) |
| 4 | wreg_1e10 | L2 weight reg lambda=1e-10 |
| 5 | wreg_1e8 | L2 weight reg lambda=1e-8 |
| 6 | wreg_1e6 | L2 weight reg lambda=1e-6 |
| 7 | wreg_1e4 | L2 weight reg lambda=1e-4 |

## Results

| GPU | Tag | rec | alive | var | L0 | steps | dict_size | status |
|-----|-----|-----|-------|-----|-----|-------|-----------|--------|
| 0 | boost_60_k20 | **0.946** | 0.994 | 0.987 | **100** | 4881 | 3456 | L0 exceeds target |
| 1 | boost_60_k40 | CRASH | - | - | - | - | 3456 | OOM during eval |
| 2 | poly_r8 | -1.405 | 0.992 | 0.985 | 80 | 4340 | 2304 | scale_biases bug |
| 3 | poly_r16 | -2.631 | 0.994 | 0.984 | 79 | 2909 | 2304 | scale_biases bug |
| 4 | wreg_1e10 | 0.886 | 0.986 | 0.984 | 79 | 4882 | 2304 | ~baseline |
| 5 | wreg_1e8 | 0.862 | 0.962 | 0.984 | 79 | 4882 | 2304 | degraded |
| 6 | wreg_1e6 | 0.745 | 0.714 | 0.982 | 79 | 4878 | 2304 | catastrophic |
| 7 | wreg_1e4 | CRASH | - | - | - | - | 2304 | OOM during eval |

Baseline (exp034 8-seed): rec=0.885±0.014, alive=0.969±0.012, L0=78.8

## Analysis

### Boosted SAE: VERY PROMISING (rec=0.946)
- **rec=0.946 is +0.061 over baseline** — largest single-run improvement ever seen
- alive=0.994 is excellent (residual SAE had 0 dead features throughout training)
- var=0.987 improved over baseline 0.984
- **BUT L0=100 exceeds target 80.** Combined dict_size=3456 (primary 2304 + residual 1152)
- Primary training: l2 dropped 0.360→0.005 in 3 min (2968 steps)
- Residual training: l2 dropped 0.004→0.004 — residual is already very small, hard to compress further
- The residual SAE contributes ~20 active features on top of the primary's 80
- **Next step**: Reduce total L0 by lowering primary k (e.g., k=60) or residual k (e.g., k=10-15)

### PolySAE: EVALUATION BUG (training OK, eval broken)
- frac_var and L0 look normal during eval metrics (0.985, 80)
- frac_recovered is wildly negative (-1.4 for rank=8, -2.6 for rank=16)
- **Root cause**: scale_biases() only scales encoder bias and b_dec, not the polynomial interaction path. When evaluate_sae calls scale_biases(norm_factor) for loss_recovered, features scale ~norm_factor, but pairwise products scale ~norm_factor². The polynomial decoder contribution is ~norm_factor² instead of ~norm_factor, completely dominating output.
- rank=16 worse than rank=8 because more interaction terms = more quadratic scaling error
- rank=16 also got fewer steps (2909 vs 4340) — polynomial _pairwise loop is slow
- **Fix needed**: scale int_decoder.weight by 1/norm_factor in scale_biases()

### L2 Weight Regularization: HARMFUL
- 1e-10: no effect (as expected — too small)
- 1e-8: slight degradation (rec 0.862, alive 0.962 — both below baseline means)
- 1e-6: catastrophic (alive drops to 0.714, rec drops to 0.745)
- Pattern: even moderate L2 reg degrades BatchTopK. The paper warned about ~90% feature death with TopK; BatchTopK is more robust but still degraded at 1e-6.
- **Conclusion**: L2 weight reg is harmful for BatchTopK. Do not pursue.

### Infrastructure: OOM during eval
- GPUs 1 and 7 died silently during concurrent eval shard loading
- 8 processes × 46 GB (40 shards) = 368 GB CPU RAM needed simultaneously
- **Workaround**: Stagger eval completion or reduce eval shard count. GPU 0 survived because it finished eval before others started.

## Decision
- **Boosted SAE**: VERY PROMISING. Needs L0 tuning in exp038. Could be a genuine Pareto improvement.
- **PolySAE**: INCONCLUSIVE. Fix scale_biases bug and re-run in exp038.
- **L2 Weight Reg**: DISCARD. Even 1e-8 degrades performance.
