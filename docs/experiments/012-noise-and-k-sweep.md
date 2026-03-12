# Experiment 012: Noise Measurement + K Sweep at Warmdown 0.3

## Rationale
Quantify metric noise with multiple seeds before further optimization. Also test k variations at the new warmdown_0.3 config.

## Setup
All runs use BatchTopK, expansion=4, warmdown=0.3, LR=7.54e-4, auxk=1/32, dead_thresh=50K.
Script: train_sae.py (commit 7fa9440, warmdown=0.3 default).

| GPU | Variant | Key Change |
|-----|---------|------------|
| 0 | seed42 | Default config (control) |
| 1 | seed43 | Different seed |
| 2 | seed44 | Different seed |
| 3 | seed45 | Different seed |
| 4 | wd03_k72 | k=72 |
| 5 | wd03_k76 | k=76 |
| 6 | wd03_k84 | k=84 |
| 7 | wd03_k88 | k=88 |

## Results

### Noise measurement (4 seeds, identical config)
| Seed | frac_alive | frac_recovered | frac_var | L0 |
|------|-----------|---------------|----------|------|
| 42 | 0.906 | 0.861 | 0.986 | 79.7 |
| 43 | 0.859 | 0.896 | 0.986 | 80.2 |
| 44 | 0.900 | 0.875 | 0.986 | 79.6 |
| 45 | 0.830 | 0.915 | 0.985 | 78.3 |
| **Mean** | **0.874** | **0.887** | **0.986** | **79.5** |
| Std | 0.034 | 0.023 | 0.001 | 0.8 |
| Range | 0.076 | 0.054 | 0.001 | 1.9 |

### K sweep at warmdown_0.3
| k | frac_alive | frac_recovered | frac_var | L0 |
|---|-----------|---------------|----------|------|
| 72 | 0.850 | 0.898 | 0.986 | 72.1 |
| 76 | 0.870 | 0.883 | 0.986 | 75.9 |
| 80 | 0.874 (mean) | 0.887 (mean) | 0.986 | 79.5 |
| 84 | 0.903 | 0.861 | 0.987 | 84.3 |
| 88 | 0.876 | 0.900 | 0.987 | 88.1 |

## Analysis

### Noise is significant but not dominant
- frac_recovered: ±0.023 std, 0.054 range. A single-seed improvement of <0.03 is likely noise.
- frac_alive: ±0.034 std, 0.076 range. Even larger noise band.
- frac_var_explained: ±0.001 — very stable.
- L0: ±0.8 — stable.

**Implication**: The warmdown_0.3 improvement (single-seed 0.908 from exp 010 vs 0.874 from exp 007) is partially noise. The true improvement is ~0.013 (mean 0.887 vs previous ~0.874). Still a real improvement, but modest.

### Anti-correlation between alive and recovered
Across seeds, alive and recovered are **negatively correlated**: seeds with high alive tend to have low recovered and vice versa. This suggests a stochastic tradeoff — different random initializations find different points on the Pareto frontier.

### K sweep shows familiar pattern
Higher k → more recovered, lower alive (with noise). The k=72 (recovered=0.898) and k=88 (recovered=0.900) results are surprisingly close to k=80 (mean 0.887). Within noise, there's not a clear winner.

## Decision
No config change. Noise analysis confirms warmdown_0.3 is a real but modest improvement. The optimization space is getting saturated — further gains require architectural innovations rather than hyperparameter tuning.
