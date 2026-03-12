# Environment Setup

## Current Machine

- 8x A100-SXM4-80GB GPUs
- 96 CPUs (Intel Xeon Platinum 8275CL @ 3.00GHz, 2 sockets, 24 cores each, hyperthreaded)
- 1.1 TB RAM
- Platform: Amazon Linux 2023 (SageMaker)

## Package Versions (as of last session)

Core packages after upgrades for Qwen3.5 support:
- PyTorch 2.10.0+cu128
- transformers 5.3.0 (upgraded from 4.57.3 for Qwen3.5 `qwen3_5` model type)
- datasets 4.7.0 (upgraded from 2.2.1 for huggingface_hub compat)
- nnsight 0.3.7
- wandb 0.25.0
- causal-conv1d 1.6.0 (pre-built wheel, requires matching PyTorch)
- flash-linear-attention 0.4.1
- torchvision 0.25.0

## Dependency Upgrade History

The original environment had PyTorch 2.6.0 and transformers 4.57.3. These were upgraded because:

1. **transformers**: Qwen3.5-0.8B uses model_type `qwen3_5` which wasn't recognized by transformers <5.3.0
2. **datasets**: The upgrade to huggingface_hub (pulled in by transformers) broke `datasets` 2.2.1 (`HfFolder` removed)
3. **PyTorch**: causal-conv1d 1.6.0 pre-built wheel had ABI mismatch with PyTorch 2.6.0. Upgrading to 2.10.0 resolved this.
4. **torchvision**: Old 0.21.0 incompatible with PyTorch 2.10.0
5. **optree**: Needed upgrade for GLIBCXX_3.4.31 compatibility

## libstdc++ Issue

The system's `/usr/lib/x86_64-linux-gnu/libstdc++.so.6` only has GLIBCXX up to 3.4.30. Some packages (causal-conv1d, scipy, optree) need 3.4.31+. Conda has a newer version at `/opt/conda/lib/libstdc++.so.6` (up to 3.4.34).

Fix: `LD_PRELOAD=/opt/conda/lib/libstdc++.so.6` when running scripts that need the optimized kernels.

**IMPORTANT — applying the fix to parallel background jobs:**

`export LD_PRELOAD=...` in a `&&`-chained command only reliably affects the first process in the chain. Background jobs launched with `&` after it may or may not inherit the variable depending on shell scoping. Two patterns that failed and one that works:

```bash
# BAD — only the first backgrounded process gets LD_PRELOAD:
COMMIT=$(git rev-parse --short HEAD) && export LD_PRELOAD=/opt/conda/lib/libstdc++.so.6 && \
python foo.py --gpu 0 > logs/${COMMIT}_g0.log 2>&1 & \
python foo.py --gpu 1 > logs/${COMMIT}_g1.log 2>&1 &   # ← no LD_PRELOAD, no COMMIT

# BAD — COMMIT is set in the first subshell but not exported, so ${COMMIT}
# expands to empty in later & jobs, producing log names like "_g1.log":
COMMIT=$(git rev-parse --short HEAD) && \
env LD_PRELOAD=... python foo.py --gpu 0 > logs/${COMMIT}_g0.log 2>&1 & \
env LD_PRELOAD=... python foo.py --gpu 1 > logs/${COMMIT}_g1.log 2>&1 &

# GOOD — export both variables first, then launch:
export LD_PRELOAD=/opt/conda/lib/libstdc++.so.6
export COMMIT=$(git rev-parse --short HEAD)
python foo.py --gpu 0 > logs/${COMMIT}_g0.log 2>&1 &
python foo.py --gpu 1 > logs/${COMMIT}_g1.log 2>&1 &
wait
```

The key rule: **`export` the variable on its own line before any `&` jobs.** Do not chain it with `&&` into the same compound command that launches background processes.

## Known Incompatibilities (non-blocking warnings)

These are from pre-existing packages on the SageMaker instance and don't affect SAE training:
- `autogluon-timeseries` wants `transformers<4.50` (we have 5.3.0)
- `fastai` wants `torch<2.10` (we have 2.10.0)
- `sagemaker` wants `numpy==1.26.4` (we have 2.4.2)

## HF Authentication

The machine has `HF_TOKEN` set for accessing gated models (e.g., RecurrentGemma-2B). Without it, requests are rate-limited and gated repos are inaccessible.
