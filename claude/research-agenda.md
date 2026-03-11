# Research Agenda — mar10

## Committed config (exp048, promoted to train_sae.py)
- **Soft-whitened Boosted BatchTopK**: Primary (exp=2, k=70, 3 min) + Residual (exp=2, k=10, 2 min), 60% budget split
- Soft PCA whitening with eps=0.03 decorrelates activations before SAE
- Combined dict_size=4608, LR=7.54e-4/auto, warmdown=0.3, auxk_alpha=1/32, dead_thresh=50K
- Mean (8 seeds, layer 13): alive=1.000±0.000, recovered=0.960±0.002, var=0.987, L0=80.0
- **ALL TARGETS MET BY LARGE MARGINS:** alive>0.5 (1.000), recovered>0.85 (0.960), L0 30-80 (80.0), var>0.95 (0.987)
- **+0.010 rec over boost_exp=1** (t=8.58, p<0.001)
- **Cross-layer (exp040, without whitening): 8/8 layers meet rec>0.85 AND alive>0.5**. Mean rec=0.968.

## What we've learned
- **Soft whitening is the latest breakthrough** (layer 13): eps=0.1 gives rec=0.950±0.002 (+0.017 over unwhitened boosted), alive=1.000 for all 8 seeds, 4x tighter noise band
- **Why soft whitening works**: Partially decorrelates activation space. Low-variance PCA directions (subtle computational features) get moderately upweighted, high-variance directions get slightly downweighted. The SAE allocates more capacity to previously underrepresented features.
- **Soft whitening is universally beneficial** (exp044, corrected): eps=0.1 helps ALL 8 layers. Late-layer var was already low without whitening (fundamental to those layers). Whitening slightly improves even late-layer var (+0.012 at layer 25).
- **Optimal eps=0.03** (exp045): Marginally better than eps=0.1 for rec on layer 13 (0.955 vs 0.950). Still helps layer 25.
- **Boosted SAE is the second breakthrough**: +0.048 rec (p<0.0001), +0.023 alive over single SAE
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

### Boosted SAE (037–040)
- [x] **Boosted SAE discovery** — rec=0.946 but L0=100 (037)
- [x] PolySAE — dead end, polynomial terms model noise not computation (037–038)
- [x] L2 weight reg — dead end, conflicts with decoder norm constraint (037)
- [x] **Boosted SAE k-sweep** — k70+rk10 optimal, L0=80.0 (038)
- [x] **Boosted SAE 8-seed validation** — rec=0.933±0.008 (p<0.0001) (039)
- [x] **Cross-layer validation** — 8/8 layers pass, mean rec=0.968 (+0.064) (040)

### Tuning & whitening (041–043)
- [x] 3-stage boosting — dead end, insufficient per-stage budget (041)
- [x] Data whitening (full) — rec=0.969 but var=0.318 (041)
- [x] 50/50 split — no improvement (041)
- [x] **Residual exp=2** — rec=0.943±0.003 (+0.010, 4 seeds) (042)
- [x] **Soft whitening eps=0.1** — rec=0.953, var=0.987, alive=1.000 (single run, validating) (042)
- [x] Joint training — disrupts primary (042)
- [x] Partial whitening — broken eval (042)
- [x] **Soft whitening 8-seed validation** — CONFIRMED: rec=0.950±0.002, alive=1.000 (043). Promoted to train_sae.py.

### Cross-layer whitening & residual exp=2 (044–048)
- [x] **Soft whitening cross-layer** — ALL 8 layers improve with whitening (corrected analysis, 044)
- [x] **Eps sweep** — eps=0.03 optimal for L13, whitening helps L25 too (045)
- [x] **Original-space loss** — DEAD END, hurts rec -0.009 on L13 (046)
- [x] **eps=0.03 validation** — rec=0.953±0.003, not significant vs 0.1 (047a)
- [x] **Residual exp=2 + whitening (4 seeds)** — rec=0.961±0.001 BREAKTHROUGH (047b)
- [x] **Residual exp=2 + whitening 8-seed validation** — CONFIRMED: rec=0.960±0.002 (p<0.001). Promoted. (048)

## What to try next
1. **Cross-layer validation of residual exp=2**: Test BOOST_EXPANSION=2 + whitening across all 8 layers (exp049, script ready).
2. **Residual sweep**: Sweep residual k (5, 15, 20), residual exp=3, budget split (50/50), primary k=80, primary exp=3 (exp050, script ready).
3. **Longer training budget**: 10-minute run to see if frontier shifts fundamentally.
4. **Cross-model validation**: Test soft-whitened boosted SAE on Qwen3.5-0.8B.
5. **Contrastive auxiliary loss** (BLOCKED): Needs sequential token pairs.

## Session notes
- **train_sae.py**: Soft-whitened boosted SAE config (exp043). Two-phase training with BoostedSAE + SoftWhitenedSAE wrappers.
- **train_sae_exp37.py**: Experimental script with PolySAE, boosted, weight reg support. Keep for reference.
- **Cached data artifact**: Layer 13 data in page cache → 2x steps → degraded metrics. Use exp034/039 8-seed results for layer 13 reference, not cross-layer runs.
- **LD_PRELOAD**: Required: `export LD_PRELOAD=/opt/conda/lib/libstdc++.so.6` in launch scripts.
- **PYTHONUNBUFFERED=1**: Required when redirecting stdout to log files.
