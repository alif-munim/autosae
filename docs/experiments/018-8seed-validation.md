# Experiment 018: 8-Seed Validation

## Rationale
Run 8 additional seeds (100-107) of current best config to better characterize the performance distribution and determine if we're at the architecture's limit. Combined with exp012's 4 seeds gives 12 total data points.

## Setup
All runs use current best: BatchTopK, exp=4, k=80, LR=7.54e-4, warmdown=0.3, auxk_alpha=1/32, dead_thresh=50K. Layer 13.

| GPU | Seed | recovered | alive | var | L0 |
|-----|------|-----------|-------|-----|-----|
| 0 | 100 | 0.894 | 0.913 | 0.986 | 79.0 |
| 1 | 101 | 0.893 | 0.821 | 0.986 | 79.9 |
| 2 | 102 | 0.805 | 0.964 | 0.986 | 79.6 |
| 3 | 103 | 0.856 | 0.899 | 0.986 | 78.9 |
| 4 | 104 | 0.879 | 0.898 | 0.986 | 79.6 |
| 5 | 105 | 0.880 | 0.895 | 0.986 | 79.7 |
| 6 | 106 | 0.878 | 0.872 | 0.987 | 80.1 |
| 7 | 107 | 0.858 | 0.943 | 0.986 | 79.6 |

## 8-seed stats (this experiment)
- recovered: mean=0.868 std=0.029
- alive: mean=0.901 std=0.043
- var: mean=0.986 std=0.0003
- L0: mean=79.6 std=0.4

## 12-seed stats (combined with exp012 seeds 42-45)
- recovered: mean=0.874 std=0.027
- alive: mean=0.892 std=0.043

## Key observations
1. **Noise is real**: seed 102 got recovered=0.805, well below the 0.85 target. One bad seed in 12 fails the target.
2. **Recovered-alive tradeoff persists**: seed 102 has highest alive (0.964) but lowest recovered (0.805). Negative correlation.
3. **Architecture limit**: With 12 seeds, we see the config's true performance: recovered ~0.87, alive ~0.89.
4. **Variance explained is rock-solid**: std=0.0003, no concern.
5. **L0 is stable**: std=0.4, always within target range.

## Conclusion
The current config is solid but has high seed variance on recovered (~0.03 std). To reliably meet recovered>0.85, we need either:
- A config with higher mean recovered (to buffer against bad seeds)
- Longer training time (not an option in 5-min budget)
- Larger expansion (but hurts alive)

The negative correlation between alive and recovered suggests the architecture is at a Pareto frontier. Next steps should focus on shifting this frontier rather than optimizing within it.
