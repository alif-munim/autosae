# Experiment 032: Switch SAE + Subspace-Constrained Init

## Rationale
After 7+ consecutive non-improving experiments (025-031), we triggered the Stuck Protocol's research phase. Literature search identified two promising architectural innovations:

1. **Switch SAE** (arXiv:2410.08201): MoE-style routing to expert sub-SAEs. Paper claims "a substantial Pareto improvement in the reconstruction vs. sparsity frontier for a given fixed training compute budget." Each expert specializes in a subset of activations → more efficient feature utilization.

2. **Subspace-Constrained Init** (arXiv:2508.16929): Initialize decoder within PCA subspace rather than random. Reduces dead features from 87% to below 1% by starting features in the active subspace. Note: we use random directions WITHIN the subspace, not PCA components directly (which failed in exp019).

## Setup
| GPU | Variant | Key Change |
|-----|---------|------------|
| 0 | subspace_095 | Subspace init, variance_frac=0.95 |
| 1 | subspace_080 | Subspace init, variance_frac=0.80 |
| 2 | switch_2e | Switch SAE, 2 experts |
| 3 | switch_4e | Switch SAE, 4 experts |
| 4 | switch_2e_sub | Switch SAE 2 experts + subspace init |
| 5 | switch_4e_sub | Switch SAE 4 experts + subspace init |
| 6 | switch_8e | Switch SAE, 8 experts |
| 7 | baseline_s42 | Baseline for comparison |

## Key design decisions
- Switch SAE: total dict_size unchanged (3456), split across experts (2e→1728/each, 4e→864/each, 8e→432/each)
- Router: linear projection to num_experts logits, softmax, argmax routing
- Load-balancing loss: standard Switch Transformer formulation, weight=0.01
- Subspace init: random directions within PCA subspace, then encoder = decoder.T
- Baseline uses same script for consistent timing

## Results
| GPU | Tag | var | rec | L0 | alive | l2 | steps |
|-----|-----|-----|-----|-----|-------|-----|-------|
| 0 | subspace_095 | 0.954 | -0.208 | 4.9 | 0.036 | 0.116 | 9218 |
| 1 | subspace_080 | (crashed during eval — libstdc++) | | | | | |
| 2 | switch_2e | 0.985 | -1* | 80.3 | 0.920 | 0.067 | 5665 |
| 3 | switch_4e | 0.981 | -1* | 81.9 | 0.831 | 0.075 | 5260 |
| 4 | switch_2e_sub | 0.889 | -1 | 7.4 | 0.247 | 0.183 | 5785 |
| 5 | switch_4e_sub | 0.937 | -1 | 1.7 | 0.008 | 0.137 | 5284 |
| 6 | switch_8e | 0.980 | -1* | 81.2 | 0.958 | 0.077 | 4503 |
| 7 | baseline_s42 | 0.986 | 0.833 | 79.4 | 0.963 | 0.065 | 6616 |

*frac_recovered=-1 due to 3D tensor bug in SwitchBatchTopKSAE.forward() — fixed post-run.

## Analysis
1. **Subspace init: CATASTROPHIC.** Encoder scaling 0.1x made activations too small. 96% dead features, L0=5 (target 80). rec=-0.208 means the SAE HURTS the model. Even without scaling, the initial loss explodes to 1.36M (fast fail). Root cause: PCA-subspace features are highly correlated, causing reconstruction overshoot.

2. **Switch SAE: DEGRADATION.** All variants have worse l2 than baseline (0.067-0.077 vs 0.065). More experts = fewer training steps due to routing overhead (6616 → 5665 → 5260 → 4503). alive pattern: 8e (0.958) > 2e (0.920) > 4e (0.831). The 8-expert case has the smallest expert_dict_size (432), giving highest k/expert ratio.

3. **Switch + subspace: DOUBLE CATASTROPHIC.** Combining two failing approaches makes everything worse.

4. **Load-balancing is perfect (lb=1.0)** — router distributes evenly. Not the bottleneck.

## Decision: DISCARD
Both subspace init and Switch SAE are worse than baseline. Switch SAE's routing overhead costs 15-32% of training steps. The 5-minute budget doesn't allow enough time for the router to learn useful specialization.
