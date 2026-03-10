# Model Benchmarks for SAE Training

All benchmarks: 100 steps, `n_ctxs=500`, `ctx_len=128`, `refresh_batch_size=32`, `out_batch_size=4096`, `dict_size=16*hidden_size`, `k=64`, single A100-SXM4-80GB. Includes norm factor calculation overhead.

## Results

| Model | Params | Hidden | Layers | Architecture | Dict Size | 100 steps | steps/s | Est. 100M tokens | Est. 500M tokens | Var. Explained @ step 75 |
|---|---|---|---|---|---|---|---|---|---|---|
| **Gemma 3 1B IT** | 1.0B | 1152 | 26 | Standard transformer (Gemma3) | 18,432 | 94.1s | 1.06 | ~3.2 hr | ~16.0 hr | 56% |
| **Qwen3.5-0.8B** (optimized kernels) | 0.8B | 1024 | 24 | GatedDeltaNet hybrid | 16,384 | 132.9s | 0.75 | ~4.5 hr | ~22.5 hr | 47% |
| **Qwen3.5-0.8B** (fallback torch) | 0.8B | 1024 | 24 | GatedDeltaNet hybrid | 16,384 | 212.4s | 0.47 | ~7 hr | ~36 hr | 47% |
| **RecurrentGemma-2B** | 2B | 2560 | 26 | Griffin (linear recurrence) | 40,960 | 174.1s | 0.57 | ~5.9 hr | ~29.5 hr | 46% |
| **Phi-4-mini (3.8B)** | 3.8B | 3072 | 32 | Standard transformer | 49,152 | 137.6s | 0.73 | ~4.7 hr | ~23.3 hr | 64% |

## Key Observations

1. **Gemma 3 1B IT is the fastest model tested** at 1.06 steps/s. Standard transformer on a 1B model runs very efficiently on A100s.

2. **Standard transformers learn better** — Phi-4-mini (64%) and Gemma 3 (56%) both significantly outperform non-standard architectures (Qwen3.5 GatedDeltaNet 47%, RecurrentGemma Griffin 46%). Standard residual streams appear more amenable to sparse linear decomposition.

3. **RecurrentGemma is the slowest** per step, likely due to its recurrent architecture being less parallelizable.

4. **Optimized kernels give 1.6x speedup for Qwen3.5** — meaningful but not transformative. The bottleneck is the LM forward pass through nnsight's tracing, regardless of kernel speed.

5. **All estimates use a small test buffer** (`n_ctxs=500`). The full training script's larger buffer (`n_ctxs=30000`) amortizes refill overhead better, so real training times should be somewhat lower.

## Hardware

- 8x A100-SXM4-80GB
- 96 CPUs (Intel Xeon Platinum 8275CL @ 3.00GHz)
- 1.1 TB RAM
- SAE training is single-GPU; other GPUs idle unless running parallel layer training

## Speedup from Optimized Kernels (Qwen3.5 only)

Qwen3.5's GatedDeltaNet architecture requires:
- `pip install causal-conv1d flash-linear-attention`
- `LD_PRELOAD=/opt/conda/lib/libstdc++.so.6` (system libstdc++ too old)
- Pre-built wheel for causal-conv1d requires matching PyTorch version (installed with PyTorch 2.10.0)

Without these packages, model prints: "The fast path is not available because one of the required library is not installed. Falling back to torch implementation."
