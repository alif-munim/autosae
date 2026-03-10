# Research Agenda — mar10

## Current best (candidate, not yet committed)
- **BatchTopK**, expansion=2, k=80, LR=7.54e-4, warmdown=0.3, auxk_alpha=1/32, dead_thresh=50K
- Mean (8 seeds, layer 13): alive=0.969±0.012, recovered=0.885±0.014, var=0.984, L0=78.8
- **ALL TARGETS MET:** alive>0.5 (0.969), recovered>0.85 (0.885), L0 30-80 (78.8), var>0.95 (0.984)
- **ALL 8 seeds above rec>0.85 target** (previous config had 2/8 misses)
- **Cross-layer: 5/8 layers meet all targets** (was 4/8 at exp=3)
- **Improvement over exp=3**: rec +0.016 (p≈0.05), 33% fewer features, better worst-case

## Committed config (exp024)
- **BatchTopK**, expansion=3, k=80, LR=7.54e-4, warmdown=0.3
- Mean (8 seeds): alive=0.973±0.008, recovered=0.869±0.021, var=0.986, L0=79.3

## What we've learned
- **BatchTopK is the breakthrough**: batch-level selection eliminates alive-k tradeoff (0.505→0.868)
- **Expansion 16→8→4→3→2**: strongest lever for frac_alive (0.008→0.084→0.547→0.973→0.969)
- **exp=2 vs exp=3**: higher k/dict ratio (3.5% vs 2.3%) → better gradient signal → better rec
- **LR=7.54e-4** is effective for exp=2 and exp=3 (tuned for exp=4, works across expansions)
- **k=80** is the sweet spot at both exp=2 and exp=3
- **Warmdown 0.3** is a free win (+3.4% recovered)
- **Noise band**: recovered ±0.014 (exp=2), ±0.021 (exp=3); alive ±0.012 (exp=2), ±0.008 (exp=3)
- **5-min budget is the bottleneck**: training loss still decreasing at end
- **Switch SAE**: routing overhead too costly for 5-min budget (15-32% fewer steps)
- **Subspace init**: catastrophic — PCA-subspace features too correlated for BatchTopK
- **Matryoshka**: conflicts with BatchTopK's even distribution (kills alive)
- **Lion optimizer**: catastrophic (82-90% dead features)
- **Decoder orthogonality**: not significant at multi-seed validation (p=0.41)

## Tried (Exp 001–036)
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

## What to try next (when resuming)
1. **Commit exp=2 k=80**: The evidence supports it (p≈0.05, better cross-layer, all seeds pass). Should update train_sae.py EXPANSION from 3 to 2.
2. **Boosted/Residual SAE**: Train primary SAE for 3 min, then secondary on residuals for 2 min. Novel direction not yet attempted. (arXiv:2507.12990)
3. **PolySAE**: Add polynomial decoder interactions for ~3% more parameters. (arXiv:2602.01322)
4. **Contrastive auxiliary loss**: Encourage consistent features across adjacent tokens. (arXiv:2511.05541)
5. **L2 weight regularization**: Could tighten noise band. (arXiv:2603.04198)
6. **MonoLoss**: Auxiliary loss for monosemantic features. (arXiv:2602.12403)
7. **Cross-model validation**: Test exp=2 config on Qwen3.5-0.8B
8. **Longer training budget**: 10-minute run to see if frontier shifts fundamentally

## Session notes
- **train_sae_exp32.py**: Has Switch SAE and subspace init code. Use for experiments.
- **train_sae.py**: Clean committed version (exp=3). Update when committing exp=2.
- **Cached data artifact**: Layer 13 data in page cache → 2x steps → degraded metrics. Use exp034 8-seed results for layer 13 reference, not cross-layer runs.
- **LD_PRELOAD**: Required: `export LD_PRELOAD=/opt/conda/lib/libstdc++.so.6` in launch scripts.
- **PYTHONUNBUFFERED=1**: Required when redirecting stdout to log files.
