# Research Agenda — mar10

## Committed config (exp039, promoted to train_sae.py)
- **Boosted BatchTopK**: Primary (exp=2, k=70, 3 min) + Residual (exp=1, k=10, 2 min), 60% budget split
- Combined dict_size=3456, LR=7.54e-4/auto, warmdown=0.3, auxk_alpha=1/32, dead_thresh=50K
- Mean (8 seeds, layer 13): alive=0.992±0.006, recovered=0.933±0.008, var=0.986, L0=79.8
- **ALL TARGETS MET BY LARGE MARGINS:** alive>0.5 (0.992), recovered>0.85 (0.933), L0 30-80 (79.8), var>0.95 (0.986)
- **ALL 8 seeds above rec>0.85 target — worst seed (0.919) +0.034 above baseline mean**

## What we've learned
- **Boosted SAE is the latest breakthrough**: +0.048 rec (p<0.0001), +0.023 alive over single SAE
- **Why boosted works**: Primary captures ~98.5% of variance but misses features critical for downstream loss. Residual targets these missed features. Even small l2 reduction (0.004→0.0036) is disproportionately important for loss_recovered.
- **Budget split matters**: 60% primary / 40% residual. Primary needs enough time (3 min) for major features; residual has clean signal (residuals simpler than raw activations)
- **BatchTopK is the foundational architecture**: batch-level selection eliminates alive-k tradeoff (0.505→0.868)
- **Expansion 16→8→4→3→2**: strongest lever for frac_alive (0.008→0.084→0.547→0.973→0.969)
- **exp=2 vs exp=3**: higher k/dict ratio (3.5% vs 2.3%) → better gradient signal → better rec
- **LR=7.54e-4** is effective for exp=2 and exp=3 (tuned for exp=4, works across expansions)
- **k=80** is the sweet spot for single SAE at both exp=2 and exp=3
- **Warmdown 0.3** is a free win (+3.4% recovered)
- **Noise band**: recovered ±0.008 (boosted), ±0.014 (single exp=2), ±0.021 (single exp=3)
- **5-min budget is the bottleneck**: training loss still decreasing at end
- **PolySAE**: Polynomial decoder models statistical noise, not computational structure. LLM computation through layers is ~linear → nonlinear terms hurt downstream fidelity
- **L2 weight reg**: Conflicts with unit-norm decoder constraint. Even 1e-8 degrades BatchTopK
- **Contrastive aux loss**: BLOCKED — requires sequential token pairs, our cached activations are shuffled
- **MonoLoss**: BLOCKED — requires semantic embeddings for MonoScore computation
- **Switch SAE**: routing overhead too costly for 5-min budget (15-32% fewer steps)
- **Subspace init**: catastrophic — PCA-subspace features too correlated for BatchTopK
- **Matryoshka**: conflicts with BatchTopK's even distribution (kills alive)
- **Lion optimizer**: catastrophic (82-90% dead features)
- **Decoder orthogonality**: not significant at multi-seed validation (p=0.41)

## Tried (Exp 001–039)
### Foundational (001–009)
- [x] Lower dead threshold to 50K — essential (001–002)
- [x] Expansion/auxk/k sweeps (002–005)
- [x] **BatchTopK** — breakthrough (006)
- [x] K-annealing (TopK), resampling — both failed (006)
- [x] BatchTopK sweeps (007–009)

### Optimization (010–020)
- [x] Optimizer (AdamW, cosine LR, beta1, beta2) (010, 027)
- [x] **Warmdown 0.3** — free win (011, 025)
- [x] Noise quantification (20+ seeds) (012, 018, 024, 034)
- [x] Gradient projection — within noise (013–014)
- [x] Cross-layer validation — exp=3 generalizes (015, 026), exp=2 generalizes better (036)
- [x] Layer-specific tuning — late layer var is fundamental (016)
- [x] JumpReLU — far worse (017)
- [x] Frontier-shifting (PCA init, tied enc, grad accum, cosine wd) — none worked (019–020)

### Architecture search (021–036)
- [x] Encoder dropout/denoising/L1 — tradeoffs (021–022)
- [x] Orthogonal init — tradeoff: rec +0.04, alive -0.20 (022)
- [x] **Expansion=3** — alive breakthrough: 0.892→0.973 (023–024)
- [x] exp=3 optimization (LR, warmdown, k) — at noise floor (025)
- [x] K-anneal 120→80, lr=1x auto — not significant (027–028)
- [x] K up-annealing, cosine loss, enc weight decay — all fail (029)
- [x] **Matryoshka BatchTopK** — kills alive, conflicts with BatchTopK (030)
- [x] **Decoder orthogonality** — not significant at multi-seed (029–031)
- [x] **Switch SAE** — routing overhead too costly (032–033)
- [x] **Subspace-constrained init** — catastrophic (032)
- [x] **Expansion=2** — improved rec, fewer features (033–034)
- [x] exp=2 LR/k/warmdown sweep — at noise floor (035)
- [x] Cross-layer validation exp=2 — 5/8 layers meet all targets (036)

### Boosted SAE (037–039)
- [x] **Boosted SAE discovery** — rec=0.946 but L0=100 (037)
- [x] PolySAE — dead end, polynomial terms model noise not computation (037–038)
- [x] L2 weight reg — dead end, conflicts with decoder norm constraint (037)
- [x] **Boosted SAE k-sweep** — k70+rk10 optimal, L0=80.0 (038)
- [x] **Boosted SAE 8-seed validation** — rec=0.933±0.008 (p<0.0001) (039)

## What to try next
1. **Cross-layer validation of boosted SAE** (Mode 3): Verify boosted config generalizes across all 8 cached layers. This is the immediate priority after a major improvement.
2. **Boosted SAE tuning**: Try different residual expansion (exp=2 vs exp=1), different budget splits (50/50 vs 70/30), or 3-stage boosting.
3. **Contrastive auxiliary loss** (BLOCKED): Needs sequential token pairs. Would need to re-cache activations with sequence structure preserved.
4. **Cross-model validation**: Test boosted SAE config on Qwen3.5-0.8B
5. **Longer training budget**: 10-minute run to see if frontier shifts fundamentally
6. **New literature search**: Look for post-2507 SAE papers with novel ideas

## Session notes
- **train_sae.py**: Boosted SAE config (exp039). Two-phase training with BoostedSAE wrapper.
- **train_sae_exp37.py**: Experimental script with PolySAE, boosted, weight reg support. Keep for reference.
- **Cached data artifact**: Layer 13 data in page cache → 2x steps → degraded metrics. Use exp034/039 8-seed results for layer 13 reference, not cross-layer runs.
- **LD_PRELOAD**: Required: `export LD_PRELOAD=/opt/conda/lib/libstdc++.so.6` in launch scripts.
- **PYTHONUNBUFFERED=1**: Required when redirecting stdout to log files.
