# Multi-GPU Training

## Overview

This repo's training loop is single-GPU by design. There is no built-in multi-GPU support. However, the typical research workflow (train SAEs across many layers) parallelizes trivially.

## Recommended: Train Multiple Layers in Parallel

Run independent jobs targeting different layers, one per GPU. This is the most effective approach because you usually want SAEs at multiple layers anyway.

The `train_qwen35.py` script supports this directly:

```bash
# 8 evenly-spaced layers across all GPUs (0, 3, 6, 9, 12, 15, 18, 21):
LD_PRELOAD=/opt/conda/lib/libstdc++.so.6 python train_qwen35.py --all-layers

# Custom layer set:
LD_PRELOAD=/opt/conda/lib/libstdc++.so.6 python train_qwen35.py --layers 0 4 8 12 16 20

# Single layer on a specific GPU:
LD_PRELOAD=/opt/conda/lib/libstdc++.so.6 python train_qwen35.py --layer 12 --gpu 3
```

Each process loads its own copy of the LM on its assigned GPU. Checkpoints save to `sae_qwen35_checkpoints/layer_N/`.

## Why Not Data-Parallel a Single SAE?

The bottleneck is the LM forward pass for filling the activation buffer, not the SAE training step. You could parallelize buffer refills across GPUs, but:
- Requires modifying `ActivationBuffer.refresh()` to dispatch/gather across GPUs
- The SAE step is still serial (tiny model, ~10ms per batch)
- Marginal per-run speedup (maybe 2-4x) for significant engineering effort
- Training multiple layers simultaneously gives N-x throughput for free

## Memory Considerations

Each GPU needs to hold: the full LM + one SAE + the activation buffer.

For Qwen3.5-0.8B (1.6GB in bf16) + 16K-feature SAE + buffer on an 80GB A100: trivially fits. For larger models, reduce `n_ctxs` or `refresh_batch_size` to lower buffer memory.
