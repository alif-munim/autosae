# Experiment Log

## 001 - Baseline (pre-commit) — KEEP
Established baseline with default TopK SAE (expansion=16, k=64, auxk=1/32, dead_thresh=10M). frac_alive=0.008, frac_recovered=0.620, frac_var=0.965. 99.2% of features dead.

## 002 - Lower dead threshold + auxk/expansion/k sweep (commit 2dd2736, 8 GPUs) — KEEP exp8
Lowered DEAD_FEATURE_THRESHOLD from 10M to 50K. Expansion=8 won: frac_alive 0.008→0.084 (10x), frac_recovered 0.620→0.729. Higher auxk_alpha hurts.

## 003 - Expansion × K sweep (commit 588bc5a, 8 GPUs) — KEEP exp4_k64
exp=4, k=64 achieves frac_alive=0.547 (crossed 0.5 target). frac_recovered=0.772.

## 004 - LR, expansion, warmdown sweep (commit 3ce9245, 8 GPUs) — KEEP lr_2x
lr_2x achieves frac_recovered=0.858 (crossed 0.85 target). frac_alive=0.505. Both primary targets met.

## 005 - Fine-grained LR + K sweep (commit 3ce9245, 8 GPUs) — NO CHANGE
Diminishing returns. k=80 got best recovered (0.879) but alive fails target. No config change.

## 006 - Architecture experiments (commit 3ce9245, 8 GPUs) — KEEP BatchTopK
**BatchTopK: frac_alive=0.916** (1.8x vs TopK). Batch-level top-k distributes features evenly. Recovered=0.807 (below target). K-annealing disappointed, resampling catastrophic.

## 007 - BatchTopK k/LR sweep (commit 1abcad7, 8 GPUs) — KEEP btk_k80
**btk_k80 meets ALL targets:** alive=0.868, recovered=0.874, L0=79, var=0.986. btk_k96 gets best-ever recovered (0.903) but L0=95. Promoted BatchTopK k=80 as default.

## 009 - BatchTopK expansion/k/auxk sweep (commit 1abcad7, 8 GPUs) — NO CHANGE
Larger expansion (6, 8) degrades alive significantly (0.50, 0.27). k=88 gets best recovered (0.906) but L0=87. auxk has minimal effect. No config change.

## 008 - Cross-layer validation (commit 1abcad7, 8 GPUs) — VALIDATED
Config generalizes well for frac_alive (0.74-1.00 across all layers). frac_recovered varies (0.622-0.966) — layer 7 best (0.966), layer 4 worst (0.622). Late layers (21, 25) have low frac_var (<0.95). Layer 13 got 0.783 recovered vs 0.874 in Exp 007, indicating ~0.09 noise band.

## 010 - Optimizer and schedule experiments (commit 1abcad7, 8 GPUs) — KEEP warmdown_0.3
**warmdown_0.3: recovered=0.908** (new best, +3.4%). Cosine LR also promising (alive=0.896, recovered=0.884). beta1=0.95 and enc_lr_2x both catastrophic (recovered<0.25). AdamW weight decay neutral.

## 011 - Warmdown and cosine sweep (commit 7fa9440, 8 GPUs) — CONFIRMED warmdown_0.3
Warmdown curve: 0.25(0.904) → **0.30(0.908)** → 0.35(0.906) → 0.40(0.889) → 0.50(0.807). Broad sweet spot at 0.25-0.35, 0.3 optimal. Combinations (cosine+LR, warmdown+LR) didn't beat warmdown_0.3 alone.

## 012 - Noise measurement + K sweep (commit 7fa9440, 8 GPUs) — NOISE QUANTIFIED
4 seeds: recovered mean=0.887 ±0.023, alive mean=0.874 ±0.034. Noise band ~0.05 for recovered. K sweep at warmdown_0.3 shows k=72 and k=88 both ~0.900 recovered. Optimizing within noise floor.

## 013 - Training technique sweep (commit 7fa9440, 8 GPUs) — no_grad_proj PROMISING
Removed gradient projection gives recovered=0.900 (exp=4). exp=3 has excellent alive (0.955). exp=5 gives recovered=0.901. auxk is neutral with BatchTopK. grad_clip_0.5, no_dec_norm, enc_unit_norm all hurt.

## 014 - No gradient projection validation (commit 7fa9440, 8 GPUs) — NO CHANGE
no_grad_proj multi-seed: mean recovered=0.897 vs baseline 0.887. Difference +0.010, p≈0.22, not significant. Combinations with exp5/no_auxk don't beat singles. **Gradient projection is within noise.**

## 015 - Cross-layer validation v2 (commit 7fa9440, 8 GPUs) — VALIDATED warmdown_0.3
**Layer 4 recovered: 0.622→0.845 (+0.223)!** warmdown_0.3 universally improves convergence. Layers 7, 10 meet all targets. Late layers (21, 25) still need larger expansion for var_explained.

## 016 - Layer-specific tuning (commit 7fa9440, 8 GPUs) — PARTIAL
Late layers: exp=6,8 barely improve var (21: 0.908→0.916, 25: 0.825→0.838). Problem is fundamental. Layer 4 wd05: recovered=0.899 (noisy). Layer 0 k=88: recovered=0.854 passes target.

## 017 - JumpReLU architecture (commit 7fa9440, 8 GPUs) — DISCARD
JumpReLU far worse than BatchTopK: best recovered=0.665 vs 0.887. Per-feature thresholds don't learn well in 5 min with 4608 features. Training L0 tracks target but eval L0 drops 20-40%. BatchTopK is conclusively superior.

## 036 - Cross-Layer Validation exp=2 k=80 (commit 9d70610, 8 GPUs) — GENERALIZES WELL
**5/8 layers meet all targets** (was 4/8 at exp=3). Late layers improve substantially: L21 rec +0.077, L25 rec +0.058, L17 rec +0.029. Layer 4 crosses rec>0.85 (0.884 vs 0.845). Middle layers (7, 10) have marginal within-noise regressions (-0.011, -0.016 rec). exp=2 k=80 is a genuine improvement over exp=3 k=80.

## 035 - exp=2 LR/K/Warmdown Sweep (commit 9d70610, 8 GPUs) — NO CHANGE
All variants within noise of exp034. Higher LR → alive↑, rec↓ (Pareto tradeoff). k=88 best rec (0.908) but L0=87. wd=0.40 gets 0.900 rec (single run, within noise). Optimizing within noise floor.

## 034 - exp=2 k=80 Multi-Seed Validation (commit 9d70610, 8 GPUs) — PROMISING (p≈0.05)
**rec=0.885±0.014** vs baseline 0.869±0.021 (+0.016, t=1.77). alive=0.969 unchanged. **ALL 8 seeds above 0.85** (baseline had 2/8 misses). 33% fewer features (2304 vs 3456). Higher k/dict ratio (3.5% vs 2.3%) = more gradient signal per feature. First potential improvement since exp024.

## 033 - Switch SAE Re-run + Expansion Sweep (commit 9d70610, 8 GPUs) — exp2_k80 DISCOVERED
Switch 2e (with 3D fix): rec=0.878, alive=0.986 (decent, but fewer steps). Switch 8e: catastrophic (rec=-0.616). **exp2_k80: rec=0.891, alive=0.971** — best single-run in target L0 range. exp2_k96: rec=0.906 but L0=95. exp=1 too few features (rec~0.84).

## 032 - Switch SAE + Subspace Init (commit 9d70610, 8 GPUs) — DISCARD
Switch SAE: MoE routing to expert sub-SAEs. Routing overhead costs 15-32% of steps. All variants worse l2 than baseline (0.067-0.077 vs 0.065). alive: 8e=0.958, 2e=0.920, 4e=0.831. Subspace init: catastrophic (96% dead, rec=-0.21). PCA-subspace features are too correlated for BatchTopK. 8th consecutive non-improving experiment.

## 031 - Decoder Orthogonality Validation (commit 9d70610, 8 GPUs) — NOT SIGNIFICANT
dec_ortho_0.1 4-seed: rec=0.888 (+0.011, p=0.45). dec_ortho_0.05 4-seed: rec=0.881 (+0.005, p=0.59). Combined p=0.41. "Consistent signal" was noise. 7th non-improving experiment.

## 030 - Stuck Protocol: Matryoshka BatchTopK (commit 9d70610, 8 GPUs) — MATRYOSHKA FAILS
Matryoshka prefix-loss kills alive (2g: 0.49, 3g: 0.44, 4g: 0.36) — conflicts with BatchTopK's even feature distribution. **dec_ortho_0.1: rec=0.890** (+0.014), 2nd independent run confirming signal. Validating with 8 seeds.

## 029 - Structural Ideas (commit 9d70610, 8 GPUs) — NO CHANGE
K up-annealing, cosine loss, encoder weight decay all fail. dec_ortho_01 marginal (+0.015 rec, noise). 5th consecutive non-improving experiment → Stuck Protocol triggered.

## 028 - K-Anneal & LR 1x Validation (commit 9d70610, 8 GPUs) — NOT SIGNIFICANT
k_anneal_120 4-seed: rec=0.891 (+0.015), alive=0.959 (-0.014) — tradeoff. lr_1x 4-seed: rec=0.892 (+0.016, p=0.19), alive=0.981 (+0.008, p=0.28) — not significant. Neither improves beyond noise.

## 027 - Optimizer and Schedule Alternatives (commit 9d70610, 8 GPUs) — k_anneal_120 & lr_1x PROMISING
Lion optimizer catastrophic (-3.6 rec, 82-90% dead). beta2=0.99 bad. **k_anneal_120** (start k=120→80): rec=0.888, alive=0.977 — possible Pareto improvement. **lr_1x** (auto LR): rec=0.881, alive=0.984 — also promising. lr_restart gives rec=0.892 but alive=0.957 (tradeoff). Needs multi-seed validation.

## 026 - Cross-Layer Validation v3 (commit 9d70610, 8 GPUs) — VALIDATED exp=3
exp=3 generalizes across all 8 layers. alive universally improved: L10 +0.203, L7 +0.113, L13 +0.098, L4 +0.042. Late layers improved: L17 rec +0.096 (crosses 0.85!), L21 rec +0.046 (crosses 0.85!). **4/8 layers now meet all targets** (was 2/8 at exp=4). Layer 4 rec=0.824 (slight regression). Late layer var still low (21: 0.908, 25: 0.820).

## 025 - exp=3 Optimization (commit 9d70610, 8 GPUs) — NO CHANGE
Higher LR (2.5x, 3x) tanks recovered to 0.829. Warmdown 0.25/0.35 within noise of 0.30. k=72 worse, k=88/96 exceed L0 target. Ortho init same tradeoff (rec+0.04, alive-0.20). Current exp=3 config already optimal.

## 024 - exp=3 k=80 Multi-Seed Validation (commit 9d70610, 8 GPUs) — **KEEP exp=3**
**BREAKTHROUGH: frac_alive 0.892→0.973 (+8.1%, t=6.29, p<0.001)** with recovered unchanged (0.869 vs 0.874). Fewer features (3456 vs 4608) = higher k/dict ratio → features get more gradient signal → nearly all alive. Committed expansion=3.

## 023 - Expansion Sweep v2 (commit 7fa9440, 8 GPUs) — KEEP exp3_k80
exp=3 k=80: alive=0.979, rec=0.874 (Pareto improvement). exp=2 k=64: alive=0.950, rec=0.874. exp=5 k=80: alive=0.709, rec=0.905. Clear pattern: lower expansion = higher alive.

## 022 - Orthogonal Init + L1 Encoder Validation (commit 7fa9440, 8 GPUs) — TRADEOFF (not improvement)
Ortho init 4-seed: rec=0.910±0.012 (**+0.036 vs baseline**) but alive=0.787±0.037 (**-0.105**). Consistent tradeoff, not frontier shift. L1 encoder weight 5e-5 is within noise of baseline. Ortho+L1 combinations don't help.

## 021 - Stuck Protocol — Structural Ideas (commit 7fa9440, 8 GPUs) — ortho_init PROMISING
Triggered Stuck Protocol. Tried: encoder dropout, orthogonal init, denoising, L1 encoder weight, minimal config. Dropout: alive=0.989 at p=0.2 but rec=0.526. Ortho init: rec=0.905 (best single-run). Denoising: catastrophic. L1 enc 1e-4: alive=0.937 but rec=0.841.

## 020 - Cosine Warmdown + Grad Accum LR Compensation (commit 7fa9440, 8 GPUs) — NO CHANGE
Cosine warmdown 4-seed: rec=0.883±0.020, alive=0.862±0.033 (delta vs linear: rec+0.008, alive-0.030, not significant). All grad accum+LR variants catastrophic (rec<0.42). Confirmed optimization limit for BatchTopK + 5-min budget.

## 019 - Frontier-Shifting Techniques (commit 7fa9440, 8 GPUs) — NO FRONTIER SHIFT
Tried two-phase k, PCA init, tied encoder, grad accum, cosine warmdown, longer warmup, higher LR. Nothing shifted the Pareto frontier. Cosine warmdown promising (rec=0.899) needs validation. Grad accum gives alive=0.984 but rec=0.758 (half optimizer steps). PCA init and tied encoder catastrophic.

## 018 - 8-Seed Validation (commit 7fa9440, 8 GPUs) — NOISE CONFIRMED
8 new seeds (100-107): recovered mean=0.868±0.029, alive mean=0.901±0.043. Combined 12 seeds: recovered=0.874±0.027, alive=0.892±0.043. Seed 102 got recovered=0.805 (below target). Negative correlation between alive and recovered — architecture is at Pareto frontier.

## 037 - Boosted SAE + PolySAE + L2 Weight Reg (commit b6c1ce0, 8 GPUs) — BOOSTED SAE PROMISING
**Boosted SAE** (3 min primary + 2 min residual): rec=0.946 (+0.061!) alive=0.994, but L0=100 (exceeds target). Residual SAE had 0 dead features. **PolySAE**: eval broken (polynomial terms model noise, not computation — rec wildly negative). **L2 weight reg**: harmful. Even 1e-8 degrades; 1e-6 catastrophic (alive=0.714). 2 GPUs OOM during eval (concurrent shard loading).

## 038 - Boosted SAE K-Sweep + PolySAE Fix (commit b6c1ce0, 8 GPUs) — k70+rk10 OPTIMAL
6 boosted SAE k-sweep variants all beat baseline (rec +0.034 to +0.057). **Best in-target: k70+rk10, 60% split → rec=0.934, L0=80.0.** Budget split matters: 50% > 60% > 70% for rec. PolySAE still broken after fix — polynomial interactions fundamentally hurt downstream loss. DISCARD PolySAE.

## 039 - Boosted SAE 8-Seed Validation (commit b6c1ce0, 8 GPUs) — **BREAKTHROUGH**
**rec=0.933±0.008** vs baseline 0.885±0.014 (+0.048, t≈8.4, p<0.0001). alive=0.992±0.006 (+0.023). ALL 8 seeds above rec>0.85. Worst seed (0.919) still +0.034 above baseline mean. Tighter noise band (±0.008 vs ±0.014). Largest improvement since BatchTopK breakthrough. Config: primary (exp=2, k=70, 3min) + residual (exp=1, k=10, 2min), 60% split, combined dict_size=3456.

## 042 - Residual exp=2 Validation + Partial/Soft Whitening (commit cf56f93, 8 GPUs) — SOFT WHITENING + RESID EXP2 PROMISING
Residual exp=2 (4 seeds): rec=0.943±0.003 (+0.010 vs baseline 0.933). **Soft whitening eps=0.1**: rec=0.953, var=0.987, alive=1.000 (single run — best rec at var>0.95!). Partial whitening (25%): broken eval. Joint training: worse (disrupts primary). Soft whitening eps=1.0: no effect.

## 041 - Boosted SAE Variants + Data Whitening (commit cf56f93, 8 GPUs) — resid_exp2 PROMISING, whitening INTERESTING
3-stage boosting WORSE (rec=0.902-0.910 vs 0.933 — insufficient per-stage budget). **Data whitening**: rec=0.969 (BEST EVER!) but var=0.318 (catastrophic). Whitening forces SAE to focus on all PCA directions equally, capturing low-variance but computationally important features. **Residual exp=2**: rec=0.941 (+0.008, at noise edge). 50/50 split: identical to 60%. Primary exp=3: silent eval crash.

## 040 - Boosted SAE Cross-Layer Validation (commit cf56f93, 8 GPUs) — **ALL 8 LAYERS PASS**
**ALL 8 layers now meet rec>0.85 and alive>0.5** (was 5/8 with single SAE). Mean rec across layers: 0.968 (+0.064 vs single SAE). Layer 0 improved most (+0.163). Layers 21, 25 still have low var but rec is excellent. Boosted SAE is universally better, not layer-13-specific.

## 043 - Soft Whitening 8-Seed Validation (commit f53a9c2, 8 GPUs) — **CONFIRMED BREAKTHROUGH**
rec=0.950±0.002, alive=1.000±0.000, var=0.987, L0=80.0. Massive improvement over exp039: +0.017 rec (p<0.0001), 4x tighter noise band. Promoted to train_sae.py.

## 044 - Soft Whitening Cross-Layer (commit f53a9c2, 8 GPUs) — **LAYER-DEPENDENT**
eps=0.1 helps layers 0-13 (rec +0.012 to +0.025) but hurts layers 17-25 (var drops to 0.831 at layer 25). Late layers have different eigenvalue structure — eps=0.1 too aggressive. 6/8 pass vs 8/8 without whitening.

## 045 - Whitening Eps Sweep (commit f53a9c2, 8 GPUs) — **eps=0.03 optimal for L13, ANY eps bad for L25**
Layer 13: eps=0.03 optimal (rec=0.955), var stable across all eps. Layer 25: even eps=1.0 gives var=0.824 and rec=0.924 (worse than no whitening's 0.952). Whitening is fundamentally harmful for late layers.

## 046 - Original-Space Loss (commit 8670b18, 8 GPUs) — DEAD END
Train with whitened encoding but compute L2 loss in original space. Layer 13: rec drops -0.009 (0.943 vs 0.952). Layer 25: negligible. Original-space loss undoes whitening's benefit (equal capacity allocation). Added to failed.md.

## 047 - eps=0.03 Validation + Residual exp=2 with Whitening (commit 8670b18, 8 GPUs) — BREAKTHROUGH
Part A (eps=0.03, 4 seeds): rec=0.953±0.003 — not significant vs eps=0.1 (+0.003, within noise).
Part B (residual exp=2 + whitening, 4 seeds): **rec=0.961±0.001**, alive=1.000, var=0.987, L0=80.0.
+0.011 over whitened exp=1 (0.950), tightest noise band ever (±0.001). Total dict_size=4608 (+33% params).

## 048 - Residual exp=2 + Whitening 8-Seed Validation (8 GPUs) — **CONFIRMED, PROMOTED**
rec=0.960±0.002 vs exp043 0.950±0.002 (+0.010, t=8.58, p=0.000001). alive=1.000, var=0.987, L0=80.0. Worst seed (0.955) > exp043 mean (0.950). Total dict_size=4608 (+33% params). Promoted BOOST_EXPANSION=2 to train_sae.py.

---

### Current best config (exp048, promoted to train_sae.py)
- **Soft-whitened Boosted BatchTopK**: Primary (exp=2, k=70, 3 min) + Residual (exp=2, k=10, 2 min), 60% budget split
- Soft PCA whitening eps=0.03, combined dict_size=4608, LR=7.54e-4/auto, warmdown=0.3
- Mean (8 seeds, layer 13): alive=1.000±0.000, recovered=0.960±0.002, var=0.987, L0=80.0

### Key insights
1. Dead feature threshold 10M→50K: essential fix for 5-min budget
2. Expansion 16→8→4→3→2: strongest lever for frac_alive (0.008→0.084→0.547→0.973→0.969)
3. LR 2x auto: critical for frac_recovered (0.772→0.858)
4. **BatchTopK is the foundational architecture**: eliminates alive-k tradeoff (0.505→0.868 alive)
5. **Warmdown 0.3: free win** for recovered (+3.4%)
6. **exp=2 vs exp=3**: +0.016 rec, 33% fewer features, better worst case
7. **Boosted SAE**: primary captures major features, residual captures subtle computational features missed by primary. Universal +0.027 to +0.163 improvement across all layers.
8. **PolySAE**: dead end — polynomial decoder models statistical noise, not computational structure
9. **Switch SAE**: routing overhead too costly for 5-min budget
10. Late layer var is fundamental — not fixable by SAE architecture

### Progress from baseline
| Metric | Baseline | Single SAE | Boosted | Whitened Boosted | Whitened + resid exp=2 (4 seeds) |
|--------|----------|-----------|---------|-----------------|----------------------------------|
| frac_alive | 0.008 | 0.969 | 0.992 | 1.000 | **1.000** |
| frac_recovered | 0.620 | 0.885 | 0.933 | 0.950 | **0.961** |
| frac_var | 0.965 | 0.984 | 0.986 | 0.987 | **0.987** |
| L0 | 64 | 78.8 | 79.8 | 80.0 | 80.0 |
| dict_size | 18432 | 2304 | 3456 | 3456 | 4608 |
| Noise band | - | ±0.014 | ±0.008 | ±0.002 | **±0.001** |
