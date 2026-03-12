# Experiment 031: Decoder Orthogonality Validation

## Rationale
dec_ortho has shown +0.014 rec improvement across 2 independent runs (exp029: 0.891 at λ=0.01, exp030: 0.890 at λ=0.1). Need 8-seed validation to test significance.

Using λ=0.1 (stronger signal, alive still 0.967). Testing 4 seeds of dec_ortho_0.1 and 4 seeds of dec_ortho_0.05 (intermediate weight) to find the optimal λ.

## Setup
| GPU | Variant | Seed |
|-----|---------|------|
| 0 | dec_ortho_0.1 | 42 |
| 1 | dec_ortho_0.1 | 43 |
| 2 | dec_ortho_0.1 | 44 |
| 3 | dec_ortho_0.1 | 45 |
| 4 | dec_ortho_0.05 | 42 |
| 5 | dec_ortho_0.05 | 43 |
| 6 | dec_ortho_0.05 | 44 |
| 7 | dec_ortho_0.05 | 45 |

## Results

**dec_ortho_0.1 (4 seeds):**
| Seed | rec | alive | L0 |
|------|-----|-------|-----|
| 42 | 0.905 | 0.979 | 79.3 |
| 43 | 0.910 | 0.973 | 79.6 |
| 44 | 0.858 | 0.956 | 80.0 |
| 45 | 0.877 | 0.972 | 78.9 |
| **Mean** | **0.888** | **0.970** | 79.5 |

**dec_ortho_0.05 (4 seeds):**
| Seed | rec | alive | L0 |
|------|-----|-------|-----|
| 42 | 0.893 | 0.972 | 79.4 |
| 43 | 0.883 | 0.984 | 79.5 |
| 44 | 0.871 | 0.975 | 79.5 |
| 45 | 0.878 | 0.962 | 79.1 |
| **Mean** | **0.881** | **0.973** | 79.4 |

**Baseline**: rec=0.876±0.019, alive=0.972±0.008

## Statistical Analysis
- dec_ortho_0.1: rec +0.011, t=0.81, **p=0.45** (NOT SIGNIFICANT)
- dec_ortho_0.05: rec +0.005, t=0.56, **p=0.59** (NOT SIGNIFICANT)
- Combined 8 seeds: rec +0.008, t=0.86, **p=0.41** (NOT SIGNIFICANT)

The "consistent +0.014" signal from single runs was noise. With 4 seeds, variance reveals the true effect size (~+0.008-0.011), well within the noise band.

## Decision: NOT SIGNIFICANT
7th consecutive non-improving experiment since exp024. Architecture is at genuine Pareto frontier for 5-minute budget.
