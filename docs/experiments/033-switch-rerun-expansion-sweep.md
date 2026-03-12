# Experiment 033: Switch SAE Re-run + Extreme Expansion Sweep

## Rationale
Two goals:
1. Re-run Switch SAE 2e and 8e with the fixed 3D forward() to get actual frac_recovered numbers. This completes the Switch SAE evaluation.
2. Sweep extreme expansion values (exp=1, exp=2) with different k values. Previous data:
   - exp=2 k=64: alive=0.950, rec=0.874 (exp023)
   - exp=3 k=80: alive=0.973, rec=0.869 (8-seed)
   We haven't tried exp=2 k=80 or exp=1 at any k. Lower expansion = higher alive, and exp=2 k=80 might achieve rec > 0.85 with excellent alive.

## Setup
| GPU | Variant | Key Change |
|-----|---------|------------|
| 0 | switch_2e_fix | Switch SAE 2 experts (re-run with 3D fix) |
| 1 | switch_8e_fix | Switch SAE 8 experts (re-run with 3D fix) |
| 2 | exp2_k80 | expansion=2, k=80 |
| 3 | exp2_k96 | expansion=2, k=96 |
| 4 | exp1_k64 | expansion=1, k=64 |
| 5 | exp1_k80 | expansion=1, k=80 |
| 6 | exp2_k64 | expansion=2, k=64 (replicate exp023) |
| 7 | baseline_s43 | seed=43 baseline |

## Results
| GPU | Tag | var | rec | L0 | alive | l2 | steps |
|-----|-----|-----|-----|-----|-------|-----|-------|
| 0 | switch_2e_fix | 0.984 | 0.878 | 79.4 | 0.986 | 0.068 | 4158 |
| 1 | switch_8e_fix | 0.978 | -0.616 | 80.7 | 0.935 | 0.081 | 3615 |
| 2 | **exp2_k80** | 0.984 | **0.891** | 78.7 | 0.971 | 0.068 | 5296 |
| 3 | exp2_k96 | 0.985 | **0.906** | 94.7 | 0.985 | 0.066 | 5354 |
| 4 | exp1_k64 | 0.981 | 0.840 | 62.9 | 0.912 | 0.077 | 5182 |
| 5 | exp1_k80 | 0.982 | 0.839 | 79.5 | 0.940 | 0.075 | 5209 |
| 6 | exp2_k64 | 0.983 | 0.857 | 63.2 | 0.921 | 0.071 | 5146 |
| 7 | baseline_s43 | 0.985 | 0.853 | 79.1 | 0.978 | 0.066 | 5081 |

## Analysis
1. **exp2_k80 is the standout: rec=0.891, alive=0.971, L0=78.7.** ALL targets met. rec is +0.022 above current 8-seed mean (0.869). Higher k/dict ratio (3.5% vs 2.3%) gives features more gradient signal → better convergence.

2. **exp2_k96: rec=0.906** (best-ever single run for legal config!) but L0=94.7 exceeds 80 target.

3. **Switch SAE 2e with 3D fix: rec=0.878, alive=0.986** — surprisingly good! The routing actually helps when eval works correctly. But only 4158 steps (18% fewer than baseline).

4. **Switch SAE 8e: rec=-0.616** — catastrophic. 3615 steps too few for 8-expert routing to learn.

5. **exp=1**: Too few features. rec~0.84 regardless of k. Not enough dictionary capacity.

6. **Expansion pattern at k=80**: exp=1 (0.839) < exp=2 (0.891) < exp=3 (0.853 this seed, 0.869 8-seed mean). exp=2 may be the sweet spot at k=80.

## Decision: VALIDATE exp2_k80
Launching 8-seed validation (exp034) to test if rec=0.891 is real or noise.
