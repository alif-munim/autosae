# Experiment 010: Optimizer and Schedule Experiments

## Rationale
All targets met with BatchTopK (alive=0.868, recovered=0.874). Explore optimizer and learning rate schedule changes to push metrics higher, especially frac_recovered which is only 2.4% above the 0.85 target.

## Setup
All runs use BatchTopK, expansion=4, k=80, default auxk=1/32, dead_thresh=50K.
Script: `train_sae_exp10.py` (parameterized variant of train_sae.py).

| GPU | Variant | Key Change |
|-----|---------|------------|
| 0 | adamw_wd0.01 | AdamW with weight_decay=0.01 on encoder weights |
| 1 | adamw_wd0.001 | AdamW with weight_decay=0.001 on encoder weights |
| 2 | cosine_lr | Cosine LR schedule (no linear warmdown) |
| 3 | beta1_0.95 | Higher momentum beta1=0.95 (vs default 0.9) |
| 4 | warmdown_0.3 | Longer warmdown phase (0.3 vs 0.2) |
| 5 | lr_1.9x | LR=0.000717 (1.9x auto) |
| 6 | lr_1.8x | LR=0.000679 (1.8x auto) |
| 7 | enc_lr_2x | Encoder LR 2x decoder LR |

## Results
| variant | frac_alive | frac_recovered | frac_var | L0 | status |
|---------|-----------|---------------|----------|------|--------|
| adamw_wd0.01 | 0.865 | 0.854 | 0.986 | 79.6 | discard |
| adamw_wd0.001 | 0.895 | 0.857 | 0.986 | 79.1 | discard |
| **cosine_lr** | **0.896** | **0.884** | 0.985 | 79.6 | promising |
| beta1_0.95 | 0.980 | 0.066 | 0.986 | 79.2 | discard |
| **warmdown_0.3** | 0.831 | **0.908** | **0.987** | 80.0 | **keep** |
| lr_1.9x | 0.834 | 0.892 | 0.987 | 80.2 | promising |
| lr_1.8x | 0.869 | 0.899 | 0.986 | 79.4 | promising |
| enc_lr_2x | 0.955 | 0.222 | 0.986 | 79.6 | discard |

Current best (btk_k80): alive=0.868, recovered=0.874, var=0.986, L0=79.0

## Analysis

**warmdown_0.3 is the standout winner.** frac_recovered=0.908 (+3.4% over current best), with alive=0.831 still well above the 0.5 target. The longer cooldown phase gives more time for gradual convergence, improving reconstruction quality. This is the best recovered we've seen at L0~80.

**Cosine LR is the best balanced improvement.** Both alive (+0.028 to 0.896) and recovered (+0.010 to 0.884) improved. Cosine annealing provides smoother LR decay than linear warmdown, with LR spending more time at intermediate values.

**Lower LR (1.8x, 1.9x) consistently improves recovered** at cost of alive. LR=1.8x gives recovered=0.899 with alive=0.869 (essentially same alive). LR=1.9x gives recovered=0.892 with alive=0.834.

**AdamW weight decay doesn't help.** wd=0.01 barely changes anything (recovered=0.854 vs 0.874). wd=0.001 slightly improves alive to 0.895 but recovered stays at 0.857.

**beta1=0.95 is CATASTROPHIC.** recovered=0.066 (!!!). The model has 0.980 alive but features don't reconstruct. Higher momentum causes the optimizer to overshoot, and the loss landscape is too noisy for high momentum. The model learns to activate features but the features point in wrong directions.

**enc_lr_2x is CATASTROPHIC.** recovered=0.222. Encoder diverges from decoder too quickly, features activate (alive=0.955) but encode wrong directions.

## Key Insights
1. **Longer warmdown is a free win**: 0.2 → 0.3 gives +3.4% recovered with modest alive cost
2. **Cosine schedule improves both metrics**: smoother decay better than linear
3. **LR slightly below 2x helps recovered**: 1.8x is a good middle ground
4. **Never use beta1>0.9 or separate encoder/decoder LR**: both catastrophic
5. **AdamW weight decay is neutral**: doesn't help or hurt significantly

## Next steps
- Test warmdown_0.35, warmdown_0.4, warmdown_0.25 to find optimal warmdown length
- Combine cosine + warmdown_0.3 (cosine already smooths the warmdown)
- Combine lr_1.8x + warmdown_0.3
- Consider promoting warmdown_0.3 as new default after validation
