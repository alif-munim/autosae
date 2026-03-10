# Known Issues & Gotchas

## Active Issues

### Layer 13 cached data artifact
- **Symptom**: Layer 13 runs get ~11,756 steps (vs ~5,000-6,000 for other layers), with degraded metrics
- **Cause**: Layer 13 activation data stays in OS page cache from frequent use as primary dev layer. Faster loading → 2x steps → training goes past optimal point
- **Workaround**: Use multi-seed results from dedicated layer-13 experiments (e.g., exp034) instead of cross-layer runs. Don't compare layer 13 cross-layer results directly with other layers.
- **Proper fix**: Would need root access to drop page caches before runs (`echo 3 > /proc/sys/vm/drop_caches`)

### LD_PRELOAD propagation
- **Symptom**: `ImportError` from scipy or other C extensions when running background processes
- **Cause**: `export LD_PRELOAD=/opt/conda/lib/libstdc++.so.6` doesn't always propagate to `&` background processes
- **Workaround**: Set LD_PRELOAD in launch scripts before any python commands. Use `env LD_PRELOAD=... python ...` syntax if needed.
- **See also**: `claude/environment/setup.md` for full details

### Silent eval crashes
- **Symptom**: A GPU's log file has no final metrics (grep returns empty), but no visible error
- **Cause**: Evaluation calls `loss_recovered()` which runs nnsight forward passes. These can fail silently if CUDA state is corrupted or if OOM happens during eval.
- **Workaround**: Always check for empty grep output after runs. Re-run failed GPUs individually.

## Resolved Issues

### SwitchBatchTopKSAE 3D tensor mismatch (exp032)
- **Symptom**: `frac_recovered=-1` for all Switch SAE variants
- **Cause**: `loss_recovered()` passes 3D tensors (B, L, D) but Switch SAE's encode() assumed 2D
- **Fix**: Added reshape to 2D in forward(), process, reshape back (in train_sae_exp32.py)

### Subspace init loss explosion (exp032)
- **Symptom**: Loss=1,359,232 at step 0, triggers fast-fail
- **Cause**: PCA-subspace decoder columns are highly correlated. Many features get large positive activations → x_hat wildly overshoots
- **Fix**: Tried scaling encoder by 0.1 — training ran but still catastrophic (96% dead, L0=5). Fundamental incompatibility with BatchTopK.
- **Conclusion**: Subspace-constrained init is incompatible with BatchTopK. Do not retry.

### PYTHONUNBUFFERED for log files
- **Symptom**: Log files appear empty or incomplete while training is running
- **Cause**: Python stdout buffering when redirecting to file
- **Fix**: Always set `export PYTHONUNBUFFERED=1` in launch scripts
