# Model Compatibility

## General Approach

Works with any HuggingFace model via `nnsight`. The standard pattern:

```python
from nnsight import LanguageModel
model = LanguageModel("model-name", device_map="cuda:0")
submodule = model.model.layers[LAYER]  # target submodule
```

## Models nnsight Can't Load From String

Some models (notably VLMs like Qwen3.5) have config structures that break nnsight's `from_config` meta-model creation. Workaround: load model and tokenizer separately, then wrap:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
torch_model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B", trust_remote_code=True, dtype=t.bfloat16, device_map="cuda:0")
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B", trust_remote_code=True)
model = LanguageModel(torch_model, tokenizer=tokenizer)
```

## Explicitly Supported Architectures

`utils.py:get_submodule()` maps architecture names to submodule paths:

| Architecture | Submodule Pattern |
|---|---|
| `GPTNeoXForCausalLM` (Pythia) | `model.gpt_neox.layers[layer]` |
| `Gemma2ForCausalLM` | `model.model.layers[layer]` |
| `Qwen2ForCausalLM` | `model.model.layers[layer]` |
| `Qwen3ForCausalLM` | `model.model.layers[layer]` |
| `LlamaForCausalLM` | `model.model.layers[layer]` |

## Qwen-Specific Handling

`ActivationBuffer` has two parameters specifically for Qwen models:

- **`remove_bos=True`**: Qwen tokenizers have no `bos_token_id`. When enabled, removes the first non-pad token instead of BOS (`buffer.py:67-70`, `buffer.py:153-161`).
- **`max_activation_norm_multiple=10`**: Qwen models produce random, unpredictable high-norm activation sinks. This filters activations with norm > `median_norm * multiple` (`buffer.py:163-168`). Value of 10 is recommended.

## Qwen3.5-0.8B Specifics

This is a **vision-language model** (VLM), not text-only. Key details:
- When loaded via `AutoModelForCausalLM`, you get the text backbone directly
- Config is `Qwen3_5TextConfig` with `hidden_size=1024`, `num_hidden_layers=24`
- Architecture uses **GatedDeltaNet** (hybrid linear attention), not standard transformer attention
- Requires `causal-conv1d` and `flash-linear-attention` packages for optimized kernels
- Without optimized kernels, falls back to a slow torch implementation (~1.6x slower)
- On systems with old libstdc++, run with: `LD_PRELOAD=/opt/conda/lib/libstdc++.so.6`

## Output Format Varies by Model

Some submodules return tuples instead of plain tensors. The `ActivationBuffer` handles this automatically — if the output is a tuple, it takes the first element (`buffer.py:148-150`). The `loss_recovered` function in `evaluation.py` also handles this case.
