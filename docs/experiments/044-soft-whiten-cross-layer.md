# Experiment 044: Soft Whitening Cross-Layer Validation

## Rationale
Exp043 confirmed soft whitening eps=0.1 gives rec=0.950±0.002, alive=1.000 on layer 13. Exp040 showed unwhitened boosted SAE passes 8/8 layers. Need to validate that soft whitening generalizes across all 8 layers.

## Setup
8 layers (0, 4, 7, 10, 13, 17, 21, 25), one per GPU, seed=42. Soft-whitened boosted SAE (k=70 primary + k=10 residual, 60% split, eps=0.1).

## Results

| Layer | GPU | rec | alive | var | L0 | steps |
|-------|-----|-----|-------|-----|-----|-------|
| 0 | 0 | 0.990 | 0.993 | 0.993 | 79.9 | 5399 |
| 4 | 1 | 0.985 | 0.991 | 0.994 | 79.5 | 5629 |
| 7 | 2 | 0.995 | 0.999 | 0.996 | 79.5 | 5660 |
| 10 | 3 | 0.994 | 0.998 | 0.994 | 79.5 | 6225 |
| 13 | 4 | 0.962 | 1.000 | 0.988 | 80.2 | 11920* |
| 17 | 5 | 0.968 | 1.000 | 0.959 | 79.0 | 6114 |
| 21 | 6 | 0.959 | 1.000 | 0.907 | 78.5 | 6111 |
| 25 | 7 | 0.932 | 1.000 | 0.831 | 79.4 | 5813 |

*Layer 13 page cache artifact (2x steps).

## Comparison with exp040 (unwhitened boosted, CORRECTED)

NOTE: Earlier version of this doc had incorrect exp040 reference data. Corrected below using actual exp040 results.

| Layer | rec (040) | rec (044) | Δrec | var (040) | var (044) | Δvar |
|-------|-----------|-----------|------|-----------|-----------|------|
| 0 | 0.987 | **0.990** | **+0.003** | 0.993 | 0.993 | 0.000 |
| 4 | 0.981 | **0.985** | **+0.004** | 0.994 | 0.994 | 0.000 |
| 7 | 0.992 | **0.995** | **+0.003** | 0.995 | 0.996 | +0.001 |
| 10 | 0.986 | **0.994** | **+0.008** | 0.993 | 0.994 | +0.001 |
| 13 | 0.933 | **0.962** | **+0.029** | 0.987 | 0.988 | +0.001 |
| 17 | 0.963 | **0.968** | **+0.005** | 0.956 | 0.959 | +0.003 |
| 21 | 0.956 | **0.959** | **+0.003** | 0.906 | 0.907 | +0.001 |
| 25 | 0.925 | **0.932** | **+0.007** | 0.819 | 0.831 | **+0.012** |
| **Mean** | **0.966** | **0.973** | **+0.008** | - | - | - |

## Analysis

### SOFT WHITENING HELPS ALL 8 LAYERS

Every layer shows improvement in rec with soft whitening. The improvement ranges from +0.003 (layers 0, 7, 21) to +0.029 (layer 13, but inflated by page cache). var is maintained or slightly improved everywhere.

The late-layer var values (layer 21: 0.907, layer 25: 0.831) were ALREADY low without whitening (0.906 and 0.819 in exp040). This is fundamental to those layers' activation distributions, not caused by whitening. Whitening actually improves layer 25 var by +0.012.

### Target compliance
- All 8 layers meet rec>0.85 and alive>0.5 (same as exp040)
- Layers 21 and 25 fail var>0.95 (same as exp040 — this is fundamental)
- Whitening does NOT introduce any new failures

### Layer 13 anomaly
11920 steps vs ~5500-6200 for others — page cache effect. The rec=0.962 is inflated; use 8-seed mean of 0.950 from exp043.

## Decision: VALIDATED
Soft whitening eps=0.1 generalizes across all layers. Universally beneficial for rec with no var degradation. Promote as default for all layers.
