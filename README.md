# AutoSAE: Autonomous SAE Research with Claude

An experiment in **autonomous machine learning research**: Claude iteratively designs, runs, and analyzes Sparse Autoencoder (SAE) training experiments, guided by a [research prompt](program.md). Over 48 experiments on 8 GPUs, it improved loss recovered from **0.68 to 0.96** on Gemma 3 1B activations.

![Training progress across experiments](progress.png)

## Results

Starting from a baseline TopK SAE with 99.2% dead features, the system discovered a series of improvements:

| Metric | Baseline | Final (exp 048) |
|--------|----------|-----------------|
| Loss recovered | 0.620 | **0.960 +/- 0.002** |
| Features alive | 0.8% | **100%** |
| Variance explained | 0.965 | 0.987 |
| L0 (active features) | 64 | 80 |

### Progress

| # | Improvement | Exp | recovered | delta | alive | delta | What motivated it |
|---|---|---|---|---|---|---|---|
| 0 | Baseline TopK (expansion=16) | 001 | 0.620 | -- | 0.008 | -- | Default config from dictionary_learning library |
| 1 | Dead threshold fix, expansion 16 -> 4 | 002-003 | 0.772 | +0.152 | 0.547 | +0.539 | 99.2% of features dead; threshold 10M was too high for 5-min budget |
| 2 | 2x learning rate | 004 | 0.858 | +0.086 | 0.505 | -0.042 | Recovered still below 0.85 target; smaller dict allows higher LR |
| 3 | Switch to BatchTopK, tune k | 006-007 | 0.874 | +0.016 | 0.868 | +0.363 | Alive stuck at 0.5; batch-level top-k distributes features evenly across examples |
| 4 | LR warmdown (30% of budget) | 010-011 | 0.908 | +0.034 | 0.892 | +0.024 | Training loss still decreasing at end; LR decay squeezes out more convergence |
| 5 | Reduce expansion 4 -> 3 -> 2 | 023-034 | 0.885 | -0.023 | 0.969 | +0.077 | Same pattern: fewer features = higher alive (0.868 -> 0.973 -> 0.969) |
| 6 | Boosted SAE (primary + residual) | 037-039 | 0.933 | +0.048 | 0.992 | +0.023 | Stuck protocol: literature search found residual SAE idea. Train 2nd SAE on reconstruction error |
| 7 | Soft PCA whitening (eps=0.03) | 042-043 | 0.950 | +0.017 | 1.000 | +0.008 | Full whitening gave best-ever rec (0.969) but var=0.318. Soft version gets the benefit without destroying variance |
| 8 | Residual SAE expansion 1 -> 2 | 047-048 | **0.960** | +0.010 | 1.000 | +0.000 | Residual SAE had dead features with exp=1; more capacity needed |

The final architecture is a **soft-whitened Boosted BatchTopK SAE**: a primary SAE (exp=2, k=70) trains for 60% of the budget, then a residual SAE (exp=2, k=10) trains on the reconstruction error for the remaining 40%.

## Usage

### Prerequisites

Install the `dictionary_learning` package (used for evaluation):

```bash
pip install dictionary-learning
```

### Cache activations

```bash
# Cache activations for one layer (requires GPU + Gemma 3 1B weights)
python prepare_sae.py --layer 13 --gpu 0

# Cache all 8 target layers in parallel
for i in 0 1 2 3 4 5 6 7; do
  python prepare_sae.py --layer ${layers[$i]} --gpu $i &
done
wait
```

### Train an SAE

```bash
# Train on layer 13 (default) with best config
python train_sae.py --gpu 0

# Override hyperparameters
python train_sae.py --gpu 0 --k 64 --lr 3e-4

# Parallel sweep across GPUs
python train_sae.py --gpu 0 --k 32 &
python train_sae.py --gpu 1 --k 64 &
python train_sae.py --gpu 2 --k 128 &
wait
```

Results are appended to `results.tsv`.

### Plot progress

```bash
python plot_progress.py  # generates progress.png from results.tsv
```

## Documentation

- **[Experiment log](docs/experiments/README.md)** -- full narrative of all 48 experiments with metrics and analysis
- **[Research prompt](program.md)** -- the system prompt that drives the autonomous research loop
- **[docs/](docs/)** -- architecture notes, hyperparameter configs, environment setup, literature notes

## How it works

The research loop follows [program.md](program.md):

1. Claude reads the current `train_sae.py` and experiment history
2. Proposes a hypothesis and designs an experiment (typically a sweep across 8 GPUs)
3. Runs the experiment, collects metrics, writes an analysis
4. If the result is statistically significant (multi-seed validation), promotes the change to `train_sae.py`
5. Repeats, using the updated config as the new baseline

The system uses `prepare_sae.py` (fixed infrastructure) to cache activations and evaluate SAEs, and `train_sae.py` (the mutable file) for the SAE architecture and training loop.

## Credits

Built on top of the [`dictionary_learning`](https://github.com/saprmarks/dictionary_learning) library by Samuel Marks, Adam Karvonen, and Aaron Mueller.
