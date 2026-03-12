# Experiment 023: Expansion Sweep v2 (with warmdown=0.3)

## Rationale
The Pareto frontier with exp=4 is: rec=0.874, alive=0.892 (12-seed mean). The alive-recovered tradeoff is fundamental at this expansion level and 5-min budget.

Key insight: with fixed budget, the total "optimization budget" is divided among features. Fewer features = more optimization per feature = each feature converges better. exp=3 previously (exp013, before full optimizations) gave alive=0.955 with lower recovered. With warmdown=0.3, recovered should improve.

Also test: is the Pareto frontier for exp=3 or exp=5 better positioned?

## Setup
| GPU | Variant | expansion | k | Notes |
|-----|---------|-----------|---|-------|
| 0 | exp3_k60 | 3 | 60 | exp=3 standard density (60/3456=1.7%) |
| 1 | exp3_k72 | 3 | 72 | exp=3 higher k |
| 2 | exp3_k80 | 3 | 80 | exp=3 same k as current config |
| 3 | exp3_k48 | 3 | 48 | exp=3 lower k for higher alive |
| 4 | exp5_k80 | 5 | 80 | exp=5 same k (80/5760=1.4%) |
| 5 | exp5_k100 | 5 | 100 | exp=5 higher k |
| 6 | exp2_k48 | 2 | 48 | exp=2 extreme simplicity |
| 7 | exp2_k64 | 2 | 64 | exp=2 higher k |

## Results
(pending)
