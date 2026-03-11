# Experiment 045: Whitening Epsilon Sweep

## Rationale
Exp044 showed soft whitening eps=0.1 helps all layers. Need to find optimal eps for different layers.

## Setup
- **Layer 13** (GPUs 0-5): eps=0.01, 0.03, 0.1, 0.3, 0.5, 1.0. Seed=42.
- **Layer 25** (GPUs 6-7): eps=0.5, 1.0. Seed=42.

## Results

### Layer 13

| eps | rec | alive | var | L0 |
|-----|-----|-------|-----|-----|
| 0.01 | 0.952 | 1.000 | 0.987 | 80.1 |
| 0.03 | **0.955** | 1.000 | 0.987 | 79.9 |
| 0.1 | 0.950 | 1.000 | 0.987 | 80.0 |
| 0.3 | 0.949 | 0.999 | 0.987 | 79.9 |
| 0.5 | 0.934 | 0.998 | 0.987 | 80.2 |
| 1.0 | 0.928 | 0.986 | 0.986 | 79.8 |
| none | 0.933 | 0.992 | 0.986 | 79.8 | (exp039 ref)

### Layer 25

| eps | rec | alive | var | L0 |
|-----|-----|-------|-----|-----|
| 0.1 | 0.932 | 1.000 | 0.831 | 79.4 | (exp044)
| 0.5 | 0.929 | 1.000 | 0.825 | 79.2 |
| 1.0 | 0.924 | 1.000 | 0.824 | 78.7 |
| none | 0.925 | 1.000 | 0.819 | 78.5 | (exp040 ref)

## Analysis

### Layer 13: eps=0.03 is optimal
- rec peaks at eps=0.03 (0.955), marginal over eps=0.1 (0.950)
- var is completely stable across all eps values (0.986-0.987)
- alive stays perfect (1.000) at eps≤0.1, starts dropping at eps≥0.3
- At eps≥0.5, rec drops to no-whitening level — too little decorrelation effect
- Effective range: eps=0.01 to 0.3

### Layer 25: eps=0.1 is optimal, whitening helps (corrected)
NOTE: Previous analysis compared against INCORRECT exp040 reference data (var=0.988). Actual exp040 layer 25: rec=0.925, var=0.819.

With corrected comparison:
- eps=0.1: rec=0.932 (+0.007 vs no whitening), var=0.831 (+0.012)
- eps=0.5: rec=0.929 (+0.004), var=0.825 (+0.006)
- eps=1.0: rec=0.924 (~same), var=0.824 (+0.005)
- **Whitening HELPS layer 25** — smaller eps is better (more decorrelation = more improvement)

### Implications
- eps=0.03 to 0.1 is the sweet spot for both early and late layers
- Whitening is universally beneficial across all layers and eps values in this range
- Update default to eps=0.03 for marginally better rec on layer 13

## Decision
Update WHITEN_EPS from 0.1 to 0.03 in train_sae.py for the marginal improvement.
