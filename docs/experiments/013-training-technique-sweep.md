# Experiment 013: Training Technique Sweep

## Rationale
Hyperparameter tuning hitting noise floor (exp 012: recovered std=0.023). Try training technique variations: auxk, expansion, gradient handling, norm constraints.

## Setup
All runs use BatchTopK, k=80, warmdown=0.3, LR=7.54e-4, dead_thresh=50K.

| GPU | Variant | Key Change |
|-----|---------|------------|
| 0 | no_auxk | auxk_alpha=0 |
| 1 | auxk_1_8 | auxk_alpha=1/8 |
| 2 | exp3 | expansion=3 |
| 3 | exp5 | expansion=5 |
| 4 | no_grad_proj | Remove gradient projection on decoder |
| 5 | grad_clip_0.5 | Gradient clip 0.5 (vs 1.0) |
| 6 | no_dec_norm | Remove decoder norm constraint |
| 7 | enc_unit_norm | Add encoder row norm constraint |

## Results
| variant | frac_alive | frac_recovered | frac_var | L0 | status |
|---------|-----------|---------------|----------|------|--------|
| no_auxk | 0.834 | 0.884 | 0.986 | 79.7 | ~baseline |
| auxk_1_8 | 0.913 | 0.847 | 0.986 | 79.4 | discard |
| **exp3** | **0.955** | 0.892 | 0.986 | 79.8 | promising |
| **exp5** | 0.787 | **0.901** | 0.986 | 79.2 | promising |
| **no_grad_proj** | 0.857 | **0.900** | 0.986 | 79.9 | **promising** |
| grad_clip_0.5 | 0.900 | 0.774 | 0.986 | 79.6 | discard |
| no_dec_norm | 0.956 | 0.827 | 0.985 | 78.9 | discard |
| enc_unit_norm | 0.906 | 0.824 | 0.986 | 79.0 | discard |

Baseline mean (exp 012, 4 seeds): alive=0.874, recovered=0.887

## Analysis

**no_auxk result is notable.** recovered=0.884 is essentially same as baseline mean (0.887). This suggests auxk_alpha=1/32 has minimal effect with BatchTopK + warmdown_0.3. BatchTopK distributes features well enough that the auxiliary loss isn't needed.

**exp3 has excellent alive (0.955)** with competitive recovered (0.892). For applications prioritizing alive, expansion=3 is optimal.

**exp5 has better recovered (0.901)** but alive drops to 0.787. More features help reconstruction but harder to keep all alive. Still above 0.5 target.

**no_grad_proj is the most interesting finding.** recovered=0.900, alive=0.857. Removing gradient projection might let the optimizer find better decoder directions. The projection was designed to keep decoder columns normalized, but the explicit norm constraint already does that. The projection might be removing useful gradient information. **Needs multi-seed validation (Exp 014).**

**grad_clip_0.5 hurts badly.** recovered=0.774. The model needs larger gradient steps during early training.

**Norm constraint variants both hurt recovered.** Removing decoder norm (0.827) or adding encoder norm (0.824) both degrade. The current setup (decoder norm only, no encoder norm) is optimal.
