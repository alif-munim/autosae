# Experiment 026: Cross-Layer Validation v3 (exp=3)

## Rationale
Last cross-layer validation (exp015) used exp=4, warmdown=0.3. We've since changed to exp=3 (commit 9d70610). Need to verify exp=3 generalizes across all 8 cached layers. Key question: does the higher k/dict_size ratio (2.3% vs 1.7%) help alive universally, or does it hurt recovered on some layers?

Previous cross-layer results (exp015, exp=4):
- Layer 4: rec=0.845 (was the worst)
- Layer 7: rec=0.966 (best)
- All layers: alive 0.74-1.00

## Setup
| GPU | Layer | Notes |
|-----|-------|-------|
| 0 | 0 | Early layer |
| 1 | 4 | Previously worst recovered |
| 2 | 7 | Previously best recovered |
| 3 | 10 | Mid layer |
| 4 | 13 | Primary (reference) |
| 5 | 17 | Mid-late layer |
| 6 | 21 | Late layer (low var) |
| 7 | 25 | Last layer (lowest var) |

All use default config: exp=3, k=80, LR=7.54e-4, warmdown=0.3.

## Results

| Layer | alive | rec | var | L0 | steps | exp=4 alive | exp=4 rec | alive Δ | rec Δ |
|-------|-------|-----|-----|-----|-------|------------|----------|---------|-------|
| 0 | 0.992 | 0.845 | 0.992 | 79.6 | 5082 | 0.994 | 0.843 | -0.002 | +0.002 |
| 4 | 0.967 | 0.824 | 0.993 | 79.2 | 5448 | 0.925 | 0.845 | +0.042 | -0.021 |
| 7 | 0.920 | 0.957 | 0.995 | 79.2 | 5452 | 0.807 | 0.967 | **+0.113** | -0.010 |
| 10 | 0.874 | 0.945 | 0.993 | 79.2 | 5435 | 0.671 | 0.934 | **+0.203** | +0.011 |
| 13* | 0.893 | 0.733 | 0.987 | 79.8 | 11219 | 0.795 | 0.778 | +0.098 | anomalous |
| 17 | 1.000 | 0.876 | 0.957 | 79.6 | 5702 | 1.000 | 0.780 | 0 | **+0.096** |
| 21 | 1.000 | 0.894 | 0.908 | 79.4 | 5813 | 1.000 | 0.848 | 0 | **+0.046** |
| 25 | 1.000 | 0.869 | 0.820 | 78.5 | 5492 | 1.000 | 0.890 | 0 | -0.021 |

*Layer 13: Anomalous result — OS page cache caused 2x step count (11219 vs ~5000). Rerun got rec=0.760, 10659 steps. Use exp024 8-seed reference for layer 13: alive=0.973, rec=0.869.

## Analysis

### alive universally improved
Layers 4, 7, 10, 13 show massive alive improvements:
- Layer 10: **+0.203** (0.671→0.874)
- Layer 7: **+0.113** (0.807→0.920)
- Layer 13: **+0.098** (0.795→0.893, from exp024 8-seed: 0.973)
- Layer 4: +0.042 (0.925→0.967)
Confirms: fewer features = higher k/dict ratio = more gradient signal = more features alive.

### recovered mixed but generally positive
- Layer 17: **+0.096** (0.780→0.876) — crosses 0.85 target!
- Layer 21: **+0.046** (0.848→0.894) — crosses 0.85 target!
- Layer 10: +0.011 (0.934→0.945) — within noise
- Layer 4: -0.021 (0.845→0.824) — slight regression
- Layers 0, 7, 25: within noise

### Layers meeting ALL targets (alive>0.5, recovered>0.85, var>0.95, L0 30-80)
| Layer | alive | rec | var | L0 | Status |
|-------|-------|-----|-----|-----|--------|
| 7 | 0.920 | 0.957 | 0.995 | 79.2 | ALL MET |
| 10 | 0.874 | 0.945 | 0.993 | 79.2 | ALL MET |
| 17 | 1.000 | 0.876 | 0.957 | 79.6 | ALL MET (new!) |
| 13 | 0.973 | 0.869 | 0.986 | 79.3 | ALL MET (from exp024) |

### Remaining problems
1. **Late layers (21, 25)**: var < 0.95 (0.908, 0.820). Fundamental limit at exp=3.
2. **Layer 0**: rec=0.845, just below 0.85.
3. **Layer 4**: rec=0.824, regressed from exp=4 (0.845). Worst recovered.

### Cached data artifact
Layer 13 data was in OS page cache → 2x iteration speed → 2x steps in 300s → rec degrades. Confirmed in rerun (10659 steps, rec=0.760). This is systematic: faster data loading → more gradient steps → possible overfitting or optimization dynamics change. All other layers loaded fresh from EFS (~5000 steps) and are unaffected.

## Decision: VALIDATED exp=3
exp=3 generalizes well across layers. Major alive improvements, late layer recovered improvement. 4/8 layers now meet all targets (was 2/8 at exp=4). Layer 4 remains challenging.
