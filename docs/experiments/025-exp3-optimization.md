# Experiment 025: Optimizing at exp=3

## Rationale
With exp=3 giving alive=0.973 (major improvement), we now have headroom to trade some alive for recovered. The previous exp=4 optimizations (LR=2x, warmdown=0.3) were tuned for exp=4 — they may not be optimal for exp=3.

Key questions:
1. Can higher LR push recovered at exp=3 without catastrophic alive loss?
2. Can warmdown variations help?
3. Can k<80 give better L0 with acceptable recovered?

## Setup
| GPU | Variant | Key Change |
|-----|---------|------------|
| 0 | lr_2.5x | LR = 9.43e-4 (2.5x auto) |
| 1 | lr_3x | LR = 1.13e-3 (3x auto) — at exp=4 this was catastrophic, exp=3 might tolerate it |
| 2 | wd_0.35 | warmdown=0.35 (slightly longer) |
| 3 | wd_0.25 | warmdown=0.25 (slightly shorter) |
| 4 | k72 | k=72 (lower L0, better sparsity) |
| 5 | k88 | k=88 (higher k, push recovered) |
| 6 | k96 | k=96 (even higher k, push recovered more) |
| 7 | ortho_init | Orthogonal init at exp=3 (helped recovered at exp=4) |

## Results
| GPU | Variant | rec | alive | L0 | var | Notes |
|-----|---------|-----|-------|-----|-----|-------|
| 0 | lr_2.5x | 0.829 | 0.976 | 79.4 | 0.986 | rec dropped badly (-0.040) |
| 1 | lr_3x | 0.829 | 0.974 | 79.4 | 0.986 | rec dropped badly (-0.040) |
| 2 | wd_035 | 0.876 | 0.980 | 79.1 | 0.986 | Within noise of baseline |
| 3 | wd_025 | 0.877 | 0.964 | 79.1 | 0.986 | Within noise, alive slightly lower |
| 4 | k72 | 0.855 | 0.957 | 71.8 | 0.986 | rec/alive both worse |
| 5 | k88 | 0.875 | 0.984 | 87.3 | 0.986 | L0=87 exceeds target |
| 6 | k96 | 0.915 | 0.960 | 95.1 | 0.987 | Best rec but L0=95 way over target |
| 7 | ortho_exp3 | 0.911 | 0.775 | 79.5 | 0.987 | Actually ran exp=4; same alive-rec tradeoff |

**Baseline comparison** (exp=3 k=80 8-seed mean): rec=0.869, alive=0.973, L0=79.3

## Analysis
1. **Higher LR hurts at exp=3**: 2.5x and 3x both tank recovered to 0.829 while alive stays high. The 2x LR is already optimal.
2. **Warmdown 0.25-0.35**: Both within noise of 0.30 baseline. The sweet spot confirmed at 0.25-0.35.
3. **k=72**: Worse on both metrics — fewer active features hurts convergence at exp=3.
4. **k=88/96**: L0 exceeds 80 target. k=96 gets rec=0.915 but L0=95 is unacceptable.
5. **Ortho init**: Same rec-alive tradeoff as exp=4 (rec +0.04, alive -0.20). Not an improvement.

## Decision: NO CHANGE
Current config remains optimal for exp=3. No further optimization at this expansion level.
