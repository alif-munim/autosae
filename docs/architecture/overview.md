# SAE Architecture Overview

## What SAEs Do

Sparse Autoencoders decompose a frozen, pretrained LLM's internal activations into a sparse set of interpretable features. The LLM is never modified. The SAE is a separate, small model that learns an overcomplete dictionary of features from the LLM's activation space.

Neural networks represent many more concepts than they have dimensions (e.g., 1024-dim vectors encoding thousands of distinct concepts). This is called **superposition**. An SAE with a larger dictionary (e.g., 16K features) "unpacks" those superposed representations into individual, sparse features that are often human-interpretable.

## Training Pipeline

```
text data --> ActivationBuffer --> trainSAE() --> saved SAE
```

1. **Data**: A string iterator, typically from `utils.hf_dataset_to_generator()` streaming a HuggingFace dataset.
2. **ActivationBuffer** (`buffer.py`): Wraps an `nnsight.LanguageModel`. Runs LM forward passes to collect activations from a target submodule (e.g., layer 12 residual stream). Stores them in a buffer, yields batches. Auto-refills when half-depleted. This is the main training bottleneck.
3. **trainSAE()** (`training.py`): Main entry point. Takes a buffer + list of trainer configs. Handles the loop, logging, checkpointing, optional wandb, and activation normalization.
4. **Trainers** (`trainers/`): Each SAE architecture has a paired trainer implementing its specific loss and update step. All inherit from `SAETrainer`.

## Supported SAE Architectures

| Trainer | Dictionary Class | Activation Function | Key Hyperparameter |
|---|---|---|---|
| `StandardTrainer` | `AutoEncoder` | ReLU | `l1_penalty` |
| `GatedSAETrainer` | `GatedAutoEncoder` | Gated (separate gate/magnitude) | `l1_penalty` |
| `TopKTrainer` | `AutoEncoderTopK` | Top-K selection | `k` (active features) |
| `BatchTopKSAETrainer` | `BatchTopKSAE` | Batch Top-K | `k` |
| `JumpReluTrainer` | `JumpReluAutoEncoder` | JumpReLU (learned threshold) | `bandwidth` |
| `PAnnealTrainer` | `AutoEncoderNew` | Annealed Lp penalty | `p_start`, `p_end` |
| `GatedAnnealTrainer` | `GatedAutoEncoder` | Gated + annealed penalty | `p_start`, `p_end` |
| `MatryoshkaBatchTopKTrainer` | `MatryoshkaBatchTopKSAE` | Batch Top-K + prefix loss | `k` |

## Key Abstractions

- **`Dictionary`** (ABC in `dictionary.py`): All SAE architectures implement `encode(x)`, `decode(f)`, and `forward(x, output_features=False)`.
- **`SAETrainer`** (`trainers/trainer.py`): Base class. Subclasses implement `update(step, activations)` and `loss()`.
- **`ConstrainedAdam`** (`trainers/trainer.py`): Adam variant that constrains decoder weights to unit norm after each step.
- **`ActivationBuffer`** (`buffer.py`): Three variants — `ActivationBuffer` (main, text-based), `NNsightActivationBuffer` (token-based), `HeadActivationBuffer` (per-attention-head, Llama-specific).

## Evaluation Metrics

Computed by `evaluation.py`:

**Reconstruction quality**: L2 loss, variance explained, cosine similarity, L2 ratio, relative reconstruction bias.

**Sparsity**: L0 (average active features per token), L1 loss, fraction alive (features that fire on at least one token).

**Downstream impact (most important)**: Loss recovered — runs three LM forward passes (original, SAE-reconstructed, zero-ablated) and computes `(loss_reconstructed - loss_zero) / (loss_original - loss_zero)`. Measures how much model behavior is preserved when swapping in the SAE's reconstruction.

## Pretrained Models

The repo provides pretrained SAEs for Pythia-70m-deduped (MLP, attention, residual stream at all 6 layers), trained on 2B tokens from The Pile with 32K dictionary size. Performance: 83-99% variance explained, 88-99% CE loss recovered, L0 ranging from 3-215.
