"""
Visualize SAE features: find what tokens and contexts each feature responds to.

Usage:
    # First, train and save an SAE:
    python train_sae.py --layer 13

    # Show the 20 most active features across 200 texts:
    python visualize_features.py --sae-path sae_layer13.pt

    # Show only residual SAE features (what the primary SAE missed):
    python visualize_features.py --sae-path sae_layer13.pt --residual-only

    # Analyze a specific feature:
    python visualize_features.py --sae-path sae_layer13.pt --feature 42

    # Analyze specific text:
    python visualize_features.py --sae-path sae_layer13.pt --text "The capital of France is Paris"

    # Save results to HTML for sharing:
    python visualize_features.py --sae-path sae_layer13.pt --html features.html
"""

import argparse
import os
import sys
from collections import defaultdict

import torch as t
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# SAE Architecture (same as train_sae.py, needed for loading)
# ---------------------------------------------------------------------------

class BatchTopKSAE(nn.Module):
    def __init__(self, activation_dim, dict_size, k):
        super().__init__()
        self.activation_dim = activation_dim
        self.dict_size = dict_size
        self.k = k
        self.encoder = nn.Linear(activation_dim, dict_size)
        self.decoder = nn.Linear(dict_size, activation_dim, bias=False)
        self.b_dec = nn.Parameter(t.zeros(activation_dim))
        self.register_buffer("threshold", t.tensor(-1.0))

    def encode(self, x, return_topk=False, use_threshold=True):
        pre_acts = F.relu(self.encoder(x - self.b_dec))
        if use_threshold and self.threshold >= 0:
            acts = pre_acts * (pre_acts > self.threshold)
        else:
            batch_size = x.shape[0]
            total_k = self.k * batch_size
            flattened = pre_acts.flatten()
            topk = flattened.topk(total_k, sorted=False)
            acts = t.zeros_like(flattened).scatter_(-1, topk.indices, topk.values).reshape(pre_acts.shape)
        if return_topk:
            return acts, pre_acts
        return acts

    def decode(self, f):
        return self.decoder(f) + self.b_dec

    def forward(self, x, output_features=False):
        f = self.encode(x, use_threshold=True)
        x_hat = self.decode(f)
        if output_features:
            return x_hat, f
        return x_hat

    def scale_biases(self, scale):
        self.encoder.bias.data *= scale
        self.b_dec.data *= scale
        if self.threshold >= 0:
            self.threshold *= scale


class BoostedSAE(nn.Module):
    def __init__(self, primary, residual):
        super().__init__()
        self.primary = primary
        self.residual = residual
        self.dict_size = primary.dict_size + residual.dict_size

    def forward(self, x, output_features=False):
        f1 = self.primary.encode(x, use_threshold=True)
        x_hat1 = self.primary.decode(f1)
        resid = x - x_hat1
        f2 = self.residual.encode(resid, use_threshold=True)
        x_hat2 = self.residual.decode(f2)
        x_hat = x_hat1 + x_hat2
        if output_features:
            return x_hat, t.cat([f1, f2], dim=-1)
        return x_hat

    def scale_biases(self, scale):
        self.primary.scale_biases(scale)
        self.residual.scale_biases(scale)


class SoftWhitenedSAE(nn.Module):
    def __init__(self, inner_sae, transform, inv_transform, mean):
        super().__init__()
        self.inner = inner_sae
        self.register_buffer("P", transform)
        self.register_buffer("P_inv", inv_transform)
        self.register_buffer("mean", mean)
        self.dict_size = inner_sae.dict_size

    def forward(self, x, output_features=False):
        z = (x - self.mean) @ self.P.T
        if output_features:
            z_hat, f = self.inner(z, output_features=True)
            x_hat = z_hat.to(self.P_inv.dtype) @ self.P_inv.T + self.mean
            return x_hat, f
        z_hat = self.inner(z)
        x_hat = z_hat.to(self.P_inv.dtype) @ self.P_inv.T + self.mean
        return x_hat

    def scale_biases(self, scale):
        self.mean.data *= scale
        self.inner.scale_biases(scale)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_sae(path, device):
    """Load a saved SAE checkpoint and return the model ready for raw activations."""
    ckpt = t.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt['config']

    primary = BatchTopKSAE(
        cfg['activation_dim'],
        cfg['expansion'] * cfg['activation_dim'],
        cfg['k'],
    )
    primary.load_state_dict(ckpt['primary_state_dict'])

    residual = BatchTopKSAE(
        cfg['activation_dim'],
        cfg['boost_expansion'] * cfg['activation_dim'],
        cfg['boost_k'],
    )
    residual.load_state_dict(ckpt['residual_state_dict'])

    sae = BoostedSAE(primary, residual)

    if ckpt.get('whiten_P') is not None:
        sae = SoftWhitenedSAE(
            sae, ckpt['whiten_P'], ckpt['whiten_P_inv'], ckpt['whiten_mean'],
        )

    # Scale biases so SAE operates on raw (unnormalized) activations
    sae.scale_biases(cfg['norm_factor'])
    sae.to(device)
    sae.eval()
    return sae, cfg


def load_model(model_name, layer, device):
    """Load the LM and return (model, submodule, tokenizer)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from nnsight import LanguageModel

    print(f"Loading {model_name}...")
    local_path = os.path.join(
        os.path.expanduser("~"), ".cache", "huggingface", "hub",
        f"models--{model_name.replace('/', '--')}",
    )
    local_only = os.path.isdir(local_path)
    torch_model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=t.bfloat16, device_map=device,
        local_files_only=local_only,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_only)
    model = LanguageModel(torch_model, tokenizer=tokenizer)
    submodule = model.model.layers[layer]
    return model, submodule, tokenizer


# ---------------------------------------------------------------------------
# Feature collection
# ---------------------------------------------------------------------------

def process_texts(model, submodule, sae, texts, tokenizer, device, max_len=128):
    """Run texts through model + SAE, collect per-token feature activations.

    Returns a list of (feature_idx, activation, token_str, before_ctx, after_ctx).
    """
    records = []

    for i, text in enumerate(texts):
        if (i + 1) % 20 == 0 or i == 0:
            print(f"  Processing text {i+1}/{len(texts)}...")

        try:
            encoding = tokenizer(text, truncation=True, max_length=max_len, return_tensors="pt")
            input_ids = encoding.input_ids.to(device)
        except Exception:
            continue

        with t.no_grad():
            # Get activations from the model
            with model.trace(input_ids, scan=False, validate=False):
                hidden_states = submodule.output.save()
                submodule.output.stop()

            # acts: (1, seq_len, hidden_dim)
            acts = hidden_states.value
            if isinstance(acts, tuple):
                acts = acts[0]
            acts_2d = acts.squeeze(0).to(t.bfloat16)
            _, features = sae(acts_2d, output_features=True)

        seq_len = features.shape[0]
        token_strs = [tokenizer.decode(input_ids[0, j:j+1]) for j in range(seq_len)]

        # Collect activations for each active feature at each position
        for pos in range(seq_len):
            nonzero = (features[pos] > 0).nonzero(as_tuple=True)[0]
            for feat_idx in nonzero:
                fi = feat_idx.item()
                act_val = features[pos, fi].item()

                ctx_start = max(0, pos - 8)
                ctx_end = min(seq_len, pos + 9)
                before = "".join(token_strs[ctx_start:pos])
                token = token_strs[pos]
                after = "".join(token_strs[pos+1:ctx_end])
                records.append((fi, act_val, token, before, after))

    return records


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def display_features(records, n_features=20, n_examples=8, primary_dict_size=None):
    """Print the most active features with their top-activating contexts."""
    by_feature = defaultdict(list)
    for fi, act, tok, before, after in records:
        by_feature[fi].append((act, tok, before, after))

    # Rank features by total activation strength
    feature_scores = [
        (fi, len(exs), sum(a for a, _, _, _ in exs))
        for fi, exs in by_feature.items()
    ]
    feature_scores.sort(key=lambda x: -x[2])

    for fi, count, total in feature_scores[:n_features]:
        if primary_dict_size is not None and fi >= primary_dict_size:
            label = f"Feature {fi} [RESIDUAL #{fi - primary_dict_size}]"
        else:
            label = f"Feature {fi}"

        examples = sorted(by_feature[fi], key=lambda x: -x[0])

        print(f"\n{'='*70}")
        print(f"{label} -- {count} activations, total strength={total:.1f}")
        print(f"{'='*70}")

        for act, tok, before, after in examples[:n_examples]:
            print(f"  [{act:7.2f}]  {before}\033[1;33m{tok}\033[0m{after}")


def save_html(records, path, n_features=50, n_examples=10, primary_dict_size=None):
    """Save feature visualization as a shareable HTML file."""
    by_feature = defaultdict(list)
    for fi, act, tok, before, after in records:
        by_feature[fi].append((act, tok, before, after))

    feature_scores = [
        (fi, len(exs), sum(a for a, _, _, _ in exs))
        for fi, exs in by_feature.items()
    ]
    feature_scores.sort(key=lambda x: -x[2])

    html = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>SAE Feature Viewer</title>
<style>
body { font-family: monospace; background: #1a1a2e; color: #e0e0e0; max-width: 900px; margin: 0 auto; padding: 20px; }
h1 { color: #00d4ff; }
.feature { margin: 20px 0; border: 1px solid #333; border-radius: 8px; padding: 15px; background: #16213e; }
.feature-header { color: #00d4ff; font-size: 1.1em; font-weight: bold; margin-bottom: 10px; }
.residual .feature-header { color: #ff6b6b; }
.example { margin: 4px 0; white-space: pre-wrap; }
.activation { color: #888; display: inline-block; width: 70px; }
.highlight { background: #e2b714; color: #000; font-weight: bold; padding: 1px 2px; border-radius: 2px; }
.stats { color: #888; font-size: 0.9em; }
</style></head><body>
<h1>SAE Feature Viewer</h1>
<p class="stats">Top {n_features} features by total activation strength</p>
"""

    import html as html_module

    for fi, count, total in feature_scores[:n_features]:
        is_residual = primary_dict_size is not None and fi >= primary_dict_size
        if is_residual:
            label = f"Feature {fi} [RESIDUAL #{fi - primary_dict_size}]"
            cls = "feature residual"
        else:
            label = f"Feature {fi}"
            cls = "feature"

        examples = sorted(by_feature[fi], key=lambda x: -x[0])

        html += f'<div class="{cls}">\n'
        html += f'<div class="feature-header">{html_module.escape(label)} -- {count} activations</div>\n'

        for act, tok, before, after in examples[:n_examples]:
            b = html_module.escape(before)
            t_esc = html_module.escape(tok)
            a = html_module.escape(after)
            html += f'<div class="example"><span class="activation">[{act:.2f}]</span> {b}<span class="highlight">{t_esc}</span>{a}</div>\n'

        html += '</div>\n'

    html += "</body></html>"

    with open(path, "w") as f:
        f.write(html)
    print(f"Saved HTML to {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Visualize SAE features")
    parser.add_argument("--sae-path", required=True, help="Path to saved SAE checkpoint")
    parser.add_argument("--n-texts", type=int, default=200, help="Number of texts to process")
    parser.add_argument("--top-features", type=int, default=20, help="Number of features to show")
    parser.add_argument("--n-examples", type=int, default=8, help="Examples per feature")
    parser.add_argument("--feature", type=int, default=None, help="Show a specific feature")
    parser.add_argument("--text", type=str, default=None, help="Analyze specific text")
    parser.add_argument("--residual-only", action="store_true", help="Only show residual SAE features")
    parser.add_argument("--html", type=str, default=None, help="Save results to HTML file")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    device = f"cuda:{args.gpu}"

    print("Loading SAE...")
    sae, cfg = load_sae(args.sae_path, device)
    primary_dict_size = cfg['expansion'] * cfg['activation_dim']
    print(f"  Primary features: 0-{primary_dict_size-1}, "
          f"Residual features: {primary_dict_size}-{sae.dict_size-1}")

    model, submodule, tokenizer = load_model(cfg['model_name'], cfg['layer'], device)

    # Get texts
    if args.text:
        texts = [args.text]
    else:
        print(f"Sampling {args.n_texts} texts from The Pile...")
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from dictionary_learning.utils import hf_dataset_to_generator
        gen = hf_dataset_to_generator("monology/pile-uncopyrighted")
        texts = [next(gen) for _ in range(args.n_texts)]

    print("Running texts through model + SAE...")
    records = process_texts(model, submodule, sae, texts, tokenizer, device)
    print(f"Collected {len(records)} feature activations")

    # Filter
    if args.residual_only:
        records = [(fi, a, tok, b, af) for fi, a, tok, b, af in records
                   if fi >= primary_dict_size]
        print(f"  Residual-only: {len(records)} activations")

    if args.feature is not None:
        records = [(fi, a, tok, b, af) for fi, a, tok, b, af in records
                   if fi == args.feature]
        print(f"  Feature {args.feature}: {len(records)} activations")

    # Display
    display_features(
        records,
        n_features=args.top_features if args.feature is None else 1,
        n_examples=args.n_examples,
        primary_dict_size=primary_dict_size,
    )

    if args.html:
        save_html(
            records, args.html,
            n_features=50 if args.feature is None else 1,
            n_examples=10,
            primary_dict_size=primary_dict_size,
        )


if __name__ == "__main__":
    main()
