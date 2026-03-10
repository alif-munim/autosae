# SAE autoresearch

This is an experiment to have the LLM autonomously research better Sparse Autoencoder architectures and training strategies.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar10`). The branch `autoresearch/<tag>` must not already exist.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current main.
3. **Read the in-scope files**: The repo is small for our purposes. Read these files for full context:
   - `README.md` — repository context (this is a dictionary learning / SAE library).
   - `prepare_sae.py` — fixed constants, activation caching, evaluation. Do not modify.
   - `train_sae.py` — the file you modify. SAE architecture, optimizer, training loop.
   - The `dictionary_learning/` package — reference implementations you can draw ideas from. Read `dictionary_learning/trainers/` for alternative architectures (GatedSAE, JumpReLU, BatchTopK, PAnneal, Matryoshka, etc).
4. **Verify cached activations exist**: Check that `~/.cache/dictionary_learning/activations/` contains activation shards for the target layers. Gemma 3 1B has 26 layers (0–25). Cache 8 evenly-spaced layers in parallel:

   ```bash
   python prepare_sae.py --layer 0  --gpu 0 &
   python prepare_sae.py --layer 4  --gpu 1 &
   python prepare_sae.py --layer 7  --gpu 2 &
   python prepare_sae.py --layer 10 --gpu 3 &
   python prepare_sae.py --layer 13 --gpu 4 &
   python prepare_sae.py --layer 17 --gpu 5 &
   python prepare_sae.py --layer 21 --gpu 6 &
   python prepare_sae.py --layer 25 --gpu 7 &
   wait
   ```

   This caches ~92 GB total (~11.5 GB per layer) and takes ~15-30 minutes. If activations already exist for all layers, this step is skipped automatically. The **primary development layer** is layer 13 (middle layer, richest representations). Other layers are used for cross-layer validation.

5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Initialize the knowledge directory**: `mkdir -p claude/experiments claude/literature claude/ideas` and create `CLAUDE.md` at the repo root as an index, `claude/experiments/README.md` as the master experiment log. See the "Knowledge directory" section below for details.
7. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, proceed to the Research Phase.

## Research Phase

Before starting experiments, spend 10-15 minutes building domain knowledge and forming an initial research agenda. This front-loaded investment pays off in better experiment selection.

### Step 1: Read domain reference material

Read these files for SAE architecture knowledge and training best practices:

- `~/user-default-efs/AI-Research-SKILLs/04-mechanistic-interpretability/saelens/SKILL.md` — SAELens training workflows, architecture comparison, common issues (dead features, poor reconstruction, memory)
- `~/user-default-efs/AI-Research-SKILLs/04-mechanistic-interpretability/nnsight/SKILL.md` — nnsight patterns (this library uses nnsight for activation collection and evaluation)
- `dictionary_learning/trainers/` — read at least 3 trainer implementations to understand the design space

### Step 2: Search for recent SAE papers

Search arxiv for the latest SAE training techniques (no API key required):

```bash
python ~/user-default-efs/claude-scientific-skills/scientific-skills/arxiv-database/scripts/arxiv_search.py \
  --keywords "sparse autoencoder" "training" --category cs.LG --max-results 20 \
  --sort-by submittedDate --sort-order descending -o sae_papers.json
```

If `OPENROUTER_API_KEY` is set, also use perplexity search for AI-synthesized summaries:

```bash
python ~/user-default-efs/claude-scientific-skills/scientific-skills/perplexity-search/scripts/perplexity_search.py \
  "latest sparse autoencoder SAE training improvements 2025 2026 mechanistic interpretability" \
  --output sae_research.json
```

Look for: new architectures, training tricks, initialization strategies, scaling laws, auxiliary loss improvements.

### Step 3: Form a research agenda

Before running any experiments, write down a prioritized list of 5-10 things to try. Use the **Abstraction Ladder** framework to generate ideas at different levels:

- **Move UP** (generalize): What general principle could improve SAE training? (e.g., "better optimization landscape" → try different optimizers, LR schedules)
- **Move DOWN** (specialize): What specific bottleneck limits the current setup? (e.g., "dead features waste capacity" → try better auxiliary losses, resampling)
- **Move SIDEWAYS** (analogize): What works in adjacent domains? (e.g., VQ-VAE codebook tricks, dropout regularization from standard autoencoders)

Organize ideas by expected impact and risk. Start with high-confidence, low-risk changes (hyperparameter tuning), then graduate to riskier architectural changes.

Save your research agenda to `claude/research-agenda.md` and any literature notes to `claude/literature/`. Update `CLAUDE.md` with pointers to these files.

### Keeping the research agenda current

`claude/research-agenda.md` is a **living document**, not a one-time brainstorm. After each experiment batch, update it:

- **Reference experiment results**: Link to relevant experiment reports (e.g., "Experiment 003 showed that auxk_alpha > 1/16 hurts — don't go higher"). This grounds the agenda in evidence.
- **Move completed ideas** out of the "to try" list and into a "tried" section with a one-line outcome and link to the experiment report.
- **Reprioritize** based on what you've learned. If dead feature experiments showed that auxk alone isn't enough, bump architecture changes higher.
- **Add new ideas** that emerge from experiment analysis.

Example format:

```markdown
# Research Agenda

## To try (prioritized)
1. Feature resampling instead of auxk — auxk alone plateaus at ~8% alive (see [005](experiments/005-auxk-sweep.md))
2. GatedSAE architecture — addresses shrinkage problem (Rajamanoharan et al. 2024)
3. ...

## Tried
- [x] Lower dead threshold to 50K — helped 5x but not enough ([002](experiments/002-lower-dead-threshold.md))
- [x] Sweep auxk_alpha — higher alpha hurts reconstruction ([003](experiments/003-auxk-alpha-sweep.md))
- [x] Smaller expansion (8x) — best alive so far at 8.4% ([004](experiments/004-expansion-sweep.md))
```

Then proceed to the experiment loop.

## Experimentation

Each experiment runs on a single GPU. The training script trains an SAE for a **fixed time budget of 5 minutes** (wall clock training time, excluding startup). You launch it simply as: `python train_sae.py`.

**What you CAN do:**
- Modify `train_sae.py` — this is the only file you edit. Everything is fair game: SAE architecture, sparsity mechanism, expansion factor, k, learning rate, optimizer, training loop, initialization, auxiliary losses, etc.
- Read files in `dictionary_learning/` for ideas — the library has implementations of many SAE architectures (TopK, Gated, JumpReLU, BatchTopK, PAnneal, Matryoshka). You can adapt any of them.

**What you CANNOT do:**
- Modify `prepare_sae.py`. It is read-only. It contains the fixed evaluation, activation loading, and constants.
- Install new packages or add dependencies.
- Modify the evaluation harness. The `evaluate_sae` function in `prepare_sae.py` is the ground truth metric.

**The goal is interpretability.** You want an SAE that decomposes model activations into many monosemantic features. This means optimizing a composite of metrics, in priority order:

1. **frac_alive** (high, target >0.5): The most critical metric. Dead features are wasted capacity and force surviving features to be polysemantic. The baseline is catastrophically low at 0.008 — this is the #1 priority to fix.
2. **frac_recovered** (high, target >0.85): Features must capture what the model actually uses, not just reconstruct activations geometrically. This measures functional faithfulness.
3. **L0** (low, target 30-80): Sparser activations mean each feature is more interpretable in isolation. L0 must not exceed 200. Lower is better at equal quality.
4. **frac_variance_explained** (high, target >0.95): Still important — the SAE must reconstruct well — but secondary to the above.

**Decision rule for keep/discard**: An experiment is an improvement if it meaningfully improves any higher-priority metric without significantly degrading lower-priority ones. For example: +20% frac_alive with -1% frac_variance_explained is a clear win. +0.5% frac_variance_explained with -10% frac_alive is a loss.

Since the time budget is fixed (5 min), everything is fair game: architecture, sparsity mechanism, expansion factor, learning rate, optimizer. The only constraint is that the code runs without crashing and finishes within the time budget.

**VRAM** is a soft constraint. Some increase is acceptable for meaningful gains but it should not OOM.

**Simplicity criterion**: All else being equal, simpler is better. A small improvement that adds ugly complexity is not worth it. Conversely, removing something and getting equal or better results is a simplification win. When evaluating whether to keep a change, weigh the complexity cost against the improvement magnitude.

**The first run**: Your very first run should always be to establish the baseline, so you will run the training script as is.

## Output format

Once the script finishes it prints a summary like this:

```
---
frac_variance_explained: 0.884700
frac_recovered:          0.952300
l0:                      42.300000
frac_alive:              0.385000
l2_loss:                 3.456000
cossim:                  0.945000
training_seconds:        300.1
total_seconds:           342.8
peak_vram_mb:            4200.0
num_steps:               75000
dict_size:               18432
k:                       64
expansion:               16
```

You can extract the key metrics from a log file:

```
grep "^tag:\|^frac_variance_explained:\|^l0:\|^frac_recovered:\|^peak_vram_mb:\|^frac_alive:\|^num_steps:" run.log
```

For parallel sweeps, check all logs at once:

```bash
for gpu in 0 1 2 3 4 5 6 7; do
  echo "=== GPU $gpu ==="
  grep "^tag:\|^frac_variance_explained:\|^l0:\|^frac_recovered:\|^frac_alive:\|^peak_vram_mb:\|^num_steps:" /tmp/run_g${gpu}.log 2>/dev/null
done
```

## Logging results

Every experiment is logged in two places: a quick-reference TSV and a detailed experiment report.

### 1. Results TSV (`results.tsv`)

A machine-readable summary — one row per experiment, tab-separated. This is for quick scanning and trend analysis, not for understanding what happened.

```
commit	frac_var_explained	l0	frac_recovered	frac_alive	peak_vram_mb	num_steps	status	description
```

- Use 0.0/0.0000 for crashes. Status is `keep`, `discard`, or `crash`.
- Do NOT git-commit `results.tsv` — leave it untracked.

### 2. Experiment reports (`claude/experiments/`)

Each experiment (or batch of parallel experiments) gets a **readable markdown report** with a descriptive filename. This is the primary record of what was tried and learned.

**Filename convention**: `NNN-short-description.md` where NNN is a zero-padded sequence number.

Example: `001-baseline.md`, `002-lower-dead-threshold.md`, `003-auxk-alpha-sweep.md`, `004-gated-sae-vs-jumprelu.md`

**Each report must contain these sections:**

```markdown
# Experiment NNN: Short Description

## Rationale
Why this experiment? What motivated it? Reference relevant literature
(e.g., "Gao et al. 2024 found that lowering dead feature threshold to 50K
helped revive features — see arxiv 2406.04093"). Link to prior experiments
that led to this idea.

## Literature
Link to source papers (arxiv IDs) that motivated this experiment.
If from a Stuck Protocol search, note the search query used.

## Setup
What was changed. Include the specific code diff, CLI args, or hyperparameter
values. For parallel sweeps, list all variants.

## Results
| variant | frac_alive | frac_recovered | frac_var_explained | l0 | status |
|---------|-----------|---------------|-------------------|-----|--------|
| ...     | ...       | ...           | ...               | ... | ...    |

## Training logs
Paste or summarize key parts of the training trace. Include the step-by-step
output showing loss progression, dead feature counts, and any anomalies.
For crashes, include the traceback.

## Analysis
What did we learn? Was the hypothesis confirmed or refuted? What does this
suggest for next experiments? Compare against prior results.
```

### 3. Master experiment log (`claude/experiments/README.md`)

A single document that summarizes **all experiments** in chronological order with one paragraph each. This gives a narrative overview of the entire research trajectory — what was tried, what worked, what didn't, and how ideas evolved. Update this after every experiment batch.

Example format:

```markdown
# Experiment Log

## 001 - Baseline (commit a1b2c3d) — KEEP
Established baseline with default TopK SAE (expansion=16, k=64).
frac_alive=0.008, frac_recovered=0.620. 99.2% of features dead — this is
the critical problem to solve.

## 002 - Lower dead feature threshold (commit b2c3d4e) — KEEP
Lowered DEAD_FEATURE_THRESHOLD from 10M to 50K so auxk loss engages
immediately. frac_alive improved 5x to 0.042 but still terrible.
Suggests auxk_alpha=1/32 is too weak.

## 003 - Auxk alpha sweep (commit c3d4e5f) — KEEP best, DISCARD rest
Swept auxk_alpha from 1/64 to 2.0 across 8 GPUs. Best: alpha=0.5 with
frac_alive=0.31. Confirms that aggressive auxiliary loss helps.
...
```

## Knowledge directory (`claude/`)

`claude/` is the organized knowledge base for the entire research effort. `CLAUDE.md` at the repo root is the **index file** — it must always have up-to-date pointers to everything in `claude/`.

### Structure

```
CLAUDE.md                              # Index with pointers to everything below
claude/
  research-agenda.md                   # Prioritized ideas to try next
  known-issues.md                      # Bugs, artifacts, gotchas (update when discovered)
  experiments/
    README.md                          # Master log: all experiments summarized
    001-baseline.md                    # Individual experiment reports
    002-lower-dead-threshold.md
    003-auxk-alpha-sweep.md
    ...
  literature/
    arxiv-notes.md                     # Paper notes with provenance (which search → which experiment)
    arxiv-search-results.json          # Raw search output
  ideas/
    untested.md                        # Ideas not yet tried
    failed.md                          # Ideas tried and rejected, with reasons (update after every discard)
```

### Rules

- **Always update `CLAUDE.md`** when adding or removing files. The index must stay current.
- **Always update `claude/experiments/README.md`** after each experiment batch.
- **Keep files focused** — one topic per file, one experiment per report.
- **Update, don't just append** — move tested ideas from untested to the experiment report. Update the research agenda after each batch.
- **Do not git-commit `claude/` files** — they are working documents. Only `train_sae.py` changes get committed.

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/mar10`). You have **8 GPUs** available and should use them to run experiments in parallel wherever possible.

There are two modes of experimentation:

### Mode 1: Parallel hyperparameter sweep (preferred — uses all 8 GPUs)

Use this when exploring different values of hyperparameters (k, expansion, lr, auxk_alpha, etc.) around the current architecture. This is 8x more efficient than sequential runs.

1. Look at the git state and current best results
2. Write down your **hypotheses** for this batch — what you're varying and why
3. Optionally edit `train_sae.py` defaults if needed, then git commit
4. Launch up to 8 variants in parallel, one per GPU (logs go to `/tmp/`):

```bash
python train_sae.py --gpu 0 --k 32  --tag k32  > /tmp/run_g0.log 2>&1 &
python train_sae.py --gpu 1 --k 48  --tag k48  > /tmp/run_g1.log 2>&1 &
python train_sae.py --gpu 2 --k 64  --tag k64  > /tmp/run_g2.log 2>&1 &
python train_sae.py --gpu 3 --k 96  --tag k96  > /tmp/run_g3.log 2>&1 &
python train_sae.py --gpu 4 --k 128 --tag k128 > /tmp/run_g4.log 2>&1 &
python train_sae.py --gpu 5 --k 192 --tag k192 > /tmp/run_g5.log 2>&1 &
python train_sae.py --gpu 6 --k 256 --tag k256 > /tmp/run_g6.log 2>&1 &
python train_sae.py --gpu 7 --expansion 32 --tag exp32 > /tmp/run_g7.log 2>&1 &
wait
```

5. Collect results from all logs:

```bash
for gpu in 0 1 2 3 4 5 6 7; do
  echo "=== GPU $gpu ==="
  grep "^tag:\|^frac_variance_explained:\|^l0:\|^frac_recovered:\|^frac_alive:\|^peak_vram_mb:\|^num_steps:" /tmp/run_g${gpu}.log
done
```

6. If any run's grep output is empty, it crashed. Check `tail -n 50 /tmp/run_g${gpu}.log` for the traceback.
7. Record results in `results.tsv` (each variant gets its own row).
8. **Write the experiment report** to `claude/experiments/NNN-description.md` — include rationale, setup, results table, key log excerpts, and analysis. Update `claude/experiments/README.md`. For discarded experiments, also update `claude/ideas/failed.md` with the idea, result, and why it failed.
9. If the best variant improves on the current best:
   - Update the constants in `train_sae.py` to match the winning config
   - git commit to "bake in" the winning hyperparameters
10. If no variant improves: git reset back to where you started

**CLI args available for sweeps**: `--gpu`, `--layer`, `--expansion`, `--k`, `--lr`, `--auxk-alpha`, `--warmup-ratio`, `--warmdown-ratio`, `--tag`

**Sweep design tips:**
- Vary 1-2 parameters at a time for clear signal
- Use a mix of incremental and aggressive values (e.g., for k: 32, 48, 64, 96, 128, 192, 256, 512)
- Reserve 1-2 GPUs for "wild card" ideas outside the main sweep
- You can mix parameter types in one batch (e.g., 6 GPUs sweep k, 2 GPUs sweep lr)

### Mode 2: Parallel architecture experiments (all 8 GPUs)

Use this when testing structural code changes (new activation function, different loss, skip connections, etc.) that can't be parameterized via CLI args. **Batch multiple architecture ideas together** and fill remaining GPUs with hyperparameter sweeps of the current best.

**How it works**: Write each architecture variant as a separate script file (`train_sae_exp1.py`, `train_sae_exp2.py`, etc.) in the same directory as `prepare_sae.py`. Each variant is a modified copy of `train_sae.py` — the imports from `prepare_sae` work because they share the same directory. Launch all variants in parallel on separate GPUs.

1. Look at the git state and current best results
2. Write down **hypotheses** for 2-4 architecture ideas you want to test
3. For each idea, create a variant script (e.g., `train_sae_exp1.py`) with the architecture change
4. Fill remaining GPUs with hyperparameter sweeps of the current best `train_sae.py`
5. Launch all in parallel:

```bash
# Architecture experiments
python train_sae_exp1.py --gpu 0 --tag gated     > /tmp/run_g0.log 2>&1 &
python train_sae_exp2.py --gpu 1 --tag jumprelu   > /tmp/run_g1.log 2>&1 &
python train_sae_exp3.py --gpu 2 --tag resampling > /tmp/run_g2.log 2>&1 &
# Fill remaining GPUs with sweeps of current best
python train_sae.py --gpu 3 --auxk-alpha 0.25 --tag auxk025 > /tmp/run_g3.log 2>&1 &
python train_sae.py --gpu 4 --auxk-alpha 0.5  --tag auxk050 > /tmp/run_g4.log 2>&1 &
python train_sae.py --gpu 5 --auxk-alpha 1.0  --tag auxk100 > /tmp/run_g5.log 2>&1 &
python train_sae.py --gpu 6 --k 32            --tag k32     > /tmp/run_g6.log 2>&1 &
python train_sae.py --gpu 7 --k 128           --tag k128    > /tmp/run_g7.log 2>&1 &
wait
```

6. Collect results from all logs (same grep pattern as Mode 1)
7. Record results in `results.tsv`.
8. **Write the experiment report** to `claude/experiments/NNN-description.md`. Update `claude/experiments/README.md`. For discarded experiments, also update `claude/ideas/failed.md` with the idea, result, and why it failed.
9. If an architecture variant wins: promote it to `train_sae.py`, git commit, delete variant scripts
10. If a sweep wins: update the constants in `train_sae.py`, git commit
11. Delete all `train_sae_exp*.py` files after the round (win or lose)

**Tips**:
- If you only have 1 architecture idea, put it on GPU 0 and use GPUs 1-7 for sweeps — never leave GPUs idle
- Each variant script should be self-contained (full copy of train_sae.py with modifications, not a diff)
- Variant scripts don't need to be git-committed — only the winner gets promoted and committed

### Mode 3: Cross-layer validation (uses all 8 GPUs)

Use this periodically (every ~10 batches, or after a major improvement) to verify that your best config generalizes across layers rather than overfitting to layer 13.

1. Take the current best config (no code changes needed)
2. Launch 8 runs in parallel, one per cached layer:

```bash
python train_sae.py --gpu 0 --layer 0  --tag L0  > /tmp/run_L0.log  2>&1 &
python train_sae.py --gpu 1 --layer 4  --tag L4  > /tmp/run_L4.log  2>&1 &
python train_sae.py --gpu 2 --layer 7  --tag L7  > /tmp/run_L7.log  2>&1 &
python train_sae.py --gpu 3 --layer 10 --tag L10 > /tmp/run_L10.log 2>&1 &
python train_sae.py --gpu 4 --layer 13 --tag L13 > /tmp/run_L13.log 2>&1 &
python train_sae.py --gpu 5 --layer 17 --tag L17 > /tmp/run_L17.log 2>&1 &
python train_sae.py --gpu 6 --layer 21 --tag L21 > /tmp/run_L21.log 2>&1 &
python train_sae.py --gpu 7 --layer 25 --tag L25 > /tmp/run_L25.log 2>&1 &
wait
```

3. Collect per-layer results:

```bash
for layer in 0 4 7 10 13 17 21 25; do
  echo "=== Layer $layer ==="
  grep "^frac_variance_explained:\|^l0:\|^frac_alive:" /tmp/run_L${layer}.log
done
```

4. Record results in `results.tsv`. **Write the experiment report** to `claude/experiments/NNN-cross-layer-validation.md`. Update `claude/experiments/README.md`.
5. Check for red flags:
   - **Large variance across layers**: the config may be overfit to layer 13's activation distribution
   - **Specific layers failing**: early (0, 4) and late (21, 25) layers often need different k or expansion
   - **frac_alive much lower on some layers**: dead feature problem may be layer-dependent
6. If cross-layer results suggest the config is layer-specific, consider whether layer-specific tuning is needed (different k or expansion per layer group)

### Choosing between modes

- **Use Mode 1** when you have a working architecture and want to find optimal hyperparameters — this is the majority of experiments
- **Use Mode 2** when you have architecture ideas to test — batch them together and fill remaining GPUs with sweeps so all 8 GPUs are always busy
- **Use Mode 3** periodically (~every 10 batches) to check that improvements generalize across layers
- **All three modes use all 8 GPUs.** There is no reason to leave GPUs idle.

### General rules

**Timeout**: Each experiment should take ~5 minutes of training + ~1 minute of setup/eval. If a run exceeds 10 minutes, kill it and treat it as a failure.

**Crashes**: If a run crashes (OOM, a bug, etc.), use your judgment: If it's something simple (typo, import), fix and re-run. If the idea itself is fundamentally broken, skip it, log "crash", and move on.

**NEVER STOP**: Once the experiment loop has begun, do NOT pause to ask the human. The human might be asleep or away and expects you to continue working *indefinitely* until manually stopped. You are autonomous. If you run out of ideas, trigger the Stuck Protocol below.

## Stuck Protocol

If you fail to improve interpretability metrics (primarily frac_alive and frac_recovered) for **5 or more consecutive experiments**, you are stuck. Do NOT keep trying random variations. Instead, pause the experiment loop and spend 5-10 minutes on structured ideation.

### 1. Diagnose the plateau

Review your `results.tsv`. Ask yourself:

- **Are all changes incremental?** Maybe you need a bigger architectural shift, not hyperparameter tuning.
- **Are you oscillating?** (improving then reverting repeatedly on similar changes) The signal may be in the noise — try a fundamentally different direction.
- **Is the architecture the bottleneck, or the optimization?** Check whether l2_loss is still decreasing at the end of training (optimization could go further) vs. plateaued early (architecture limit).

### 2. Apply brainstorming frameworks

Use these frameworks from the research ideation skill (`~/user-default-efs/AI-Research-SKILLs/21-research-ideation/brainstorming-research-ideas/SKILL.md`):

**Tension Hunting**: What trade-offs are you implicitly accepting?
- Sparsity vs reconstruction quality — is there a way to get both?
- Dictionary size vs training speed — can you use a larger dictionary more efficiently?
- Dead features vs auxiliary loss overhead — is there a simpler mechanism?

**Cross-Pollination**: What works in adjacent domains?
- VQ-VAE: codebook reset, EMA updates, commitment loss
- Compressed sensing: RIP conditions, basis pursuit
- Neuroscience: sparse coding models (Olshausen & Field), lateral inhibition
- Standard autoencoders: denoising, contractive, variational objectives

**The Simplicity Test**: Is the current approach over-engineered?
- What happens if you remove the auxiliary loss entirely?
- What if you use a simple L1 penalty instead of TopK?
- What if you remove the decoder norm constraint?

**Failure Analysis**: Where exactly does the current best model fail?
- Review the experiment reports in `claude/experiments/` — look at training curves and analysis from prior runs
- Check if training loss was still improving at the end (from the training logs in experiment reports)
- Are there specific activation patterns the SAE reconstructs poorly?
- Is frac_alive low (many dead features)?
- Review the hypothesis column in results.tsv — which predictions were wrong and why?

### 3. Search for new techniques

Search arxiv for recent papers you may have missed:

```bash
python ~/user-default-efs/claude-scientific-skills/scientific-skills/arxiv-database/scripts/arxiv_search.py \
  --keywords "sparse autoencoder" --category cs.LG --max-results 30 \
  --sort-by submittedDate --sort-order descending -o sae_latest.json
```

If `OPENROUTER_API_KEY` is set, also try a targeted perplexity search:

```bash
python ~/user-default-efs/claude-scientific-skills/scientific-skills/perplexity-search/scripts/perplexity_search.py \
  "sparse autoencoder training tricks improvements beyond TopK 2025 2026" \
  --output sae_ideas.json
```

Read the results and look for concrete techniques you haven't tried. **Before implementing anything**, write findings to `claude/literature/arxiv-notes.md` with: paper title, arxiv ID, key idea, and which experiment will test it. Save raw search results to `claude/literature/` and update `CLAUDE.md`.

### 4. Read more reference implementations

If you haven't already, read ALL the trainer files in `dictionary_learning/trainers/`:
- `jumprelu.py` — JumpReLU with learned thresholds
- `batch_top_k.py` — batch-level top-k selection
- `gated_anneal.py` — gated architecture with p-annealing
- `matryoshka_batch_top_k.py` — hierarchical prefix loss
- `p_anneal.py` — gradually changing Lp norm

### 5. Generate 3 new hypotheses

Before resuming the experiment loop, write down 3 concrete, specific hypotheses with expected outcomes. For example:
- "Hypothesis: Switching from Adam to AdamW with weight_decay=0.01 on encoder weights will improve frac_alive from 0.38 to 0.50+ because it prevents encoder weights from growing too large, which causes feature collapse."
- "Hypothesis: Using a cosine LR schedule instead of linear warmdown will improve frac_variance_explained by ~1% because it provides more stable optimization in the critical middle phase of training."

Write these hypotheses to `claude/research-agenda.md` (update, don't just append — remove tested ideas, add new ones). Then resume the experiment loop.

## Periodic Review

Every **15 experiments** (or roughly every 90 minutes), pause and conduct a brief review.

### Critical thinking checklist

Apply the scientific critical thinking framework (`~/user-default-efs/claude-scientific-skills/scientific-skills/scientific-critical-thinking/SKILL.md`):

- **Confirmation bias**: Am I only trying variations of things that already worked? Force yourself to try at least one idea you're skeptical about.
- **Overfitting to cached data**: The cached activations are a fixed sample. If frac_variance_explained is very high but frac_recovered is low or stagnant, the SAE may be memorizing the cached distribution.
- **Diminishing returns**: Plot the improvement trajectory in your head. If the last 5 improvements were each <0.1% absolute on all metrics, consider whether a radically different approach (different architecture class entirely) would be more productive.
- **L0 creep**: Check if L0 has been gradually increasing across "kept" experiments. If so, you may be buying reconstruction quality with density. That's the opposite of what we want for interpretability.
- **frac_alive stagnation**: If frac_alive is still below 0.5 after many experiments, dead feature revival may need a fundamentally different approach (resampling, progressive growing, different architecture).

### Trend analysis

Look at your `results.tsv` and identify:
- Which categories of changes (architecture, hyperparameters, optimization, initialization) have yielded the most improvement?
- Are there patterns in what works vs. what doesn't?
- **Hypothesis accuracy**: How often were your predictions correct? If most hypotheses were wrong, your mental model of the system needs updating.
- **VRAM trend**: Is peak_vram_mb creeping up across kept experiments? You may be approaching OOM territory.
- **frac_alive trend**: Is it improving or degrading? Low frac_alive means wasted capacity.
- Should you double down on a promising direction or explore a new one?

### Cross-layer validation

If you haven't run a Mode 3 cross-layer validation recently, now is a good time. This catches layer-specific overfitting and gives you confidence that your improvements are real.

### Documentation maintenance

During the periodic review, also:
- **Update `claude/known-issues.md`** with any new bugs, artifacts, or gotchas discovered since last review
- **Update stale reference docs** (e.g., `claude/training/hyperparameters.md`) if the current best config has changed since they were last updated
- **Verify `claude/literature/arxiv-notes.md`** has entries for all literature searches conducted since last review

Write your review findings to a file in `claude/experiments/` (e.g., `claude/experiments/review-01.md`). Update `claude/research-agenda.md` and `CLAUDE.md` based on these findings, then resume the loop.

## Ideas to explore

Here are some directions to try (not exhaustive — be creative):

**Architecture changes:**
- Switch from TopK to GatedSAE, JumpReLU, BatchTopK, or Matryoshka (read the trainers/ directory)
- Try different activation functions (ReLU, GELU, SiLU, etc.)
- Add skip connections or residual paths in the autoencoder
- Try tied vs untied encoder/decoder weights
- Experiment with encoder/decoder depth (multi-layer SAE)

**Hyperparameter tuning (great for parallel sweeps):**
- Expansion factor: 8, 16, 32, 64 (sweep 4-8 values across GPUs)
- k value: 16, 32, 64, 128, 256 (sweep across GPUs)
- Learning rate: try 0.2x, 0.5x, 1x, 2x, 5x of baseline (sweep across GPUs)
- Auxiliary loss weight: auxk_alpha 1/64, 1/32, 1/16, 1/8 (sweep across GPUs)
- Warmup/warmdown ratios (sweep across GPUs)
- Optimizer: Adam, AdamW with weight decay, different betas

**Training strategies:**
- Activation normalization on/off
- Batch size changes
- Gradient accumulation
- Learning rate warmup/cosine schedules
- Dead feature resampling instead of auxiliary loss
- Progressive training (start small, grow dict_size)

**Initialization:**
- Geometric median vs zero vs mean for decoder bias
- Orthogonal initialization for encoder/decoder
- Pre-training encoder with PCA
- Different random init scales

As an example use case, a user might leave you running while they sleep. With 8 GPUs running parallel sweeps, each batch of 8 experiments takes ~6 minutes total, giving you ~80 experiments/hour. In an 8-hour overnight run, that's **~640 experiments** — a massive search over the hyperparameter and architecture space. The user wakes up to a comprehensive results.tsv with detailed logs for every experiment.

## Skill reference paths

These external skill files contain domain knowledge and research frameworks. Read them during the Research Phase or when stuck.

### SAE & interpretability domain knowledge

| Skill | Path | When to read |
|---|---|---|
| SAELens (SAE training) | `~/user-default-efs/AI-Research-SKILLs/04-mechanistic-interpretability/saelens/SKILL.md` | Research Phase |
| nnsight (activation collection) | `~/user-default-efs/AI-Research-SKILLs/04-mechanistic-interpretability/nnsight/SKILL.md` | Research Phase |
| TransformerLens (model internals) | `~/user-default-efs/AI-Research-SKILLs/04-mechanistic-interpretability/transformer-lens/SKILL.md` | If exploring circuit-aware SAEs |
| pyvene (causal interventions) | `~/user-default-efs/AI-Research-SKILLs/04-mechanistic-interpretability/pyvene/SKILL.md` | If exploring causal validation |

### Research ideation & thinking frameworks

| Skill | Path | When to use |
|---|---|---|
| Brainstorming research ideas | `~/user-default-efs/AI-Research-SKILLs/21-research-ideation/brainstorming-research-ideas/SKILL.md` | Stuck Protocol, Research Phase |
| Creative thinking for research | `~/user-default-efs/AI-Research-SKILLs/21-research-ideation/creative-thinking-for-research/SKILL.md` | Stuck Protocol |
| Hypothesis generation | `~/user-default-efs/claude-scientific-skills/scientific-skills/hypothesis-generation/SKILL.md` | Stuck Protocol step 5 |
| Scientific critical thinking | `~/user-default-efs/claude-scientific-skills/scientific-skills/scientific-critical-thinking/SKILL.md` | Periodic Review |

### Search & literature

| Skill | Path | When to use |
|---|---|---|
| arxiv search | `~/user-default-efs/claude-scientific-skills/scientific-skills/arxiv-database/scripts/arxiv_search.py` | Finding SAE/interpretability papers by keyword, author, or ID (no API key needed) |
| Perplexity search | `~/user-default-efs/claude-scientific-skills/scientific-skills/perplexity-search/scripts/perplexity_search.py` | Broad literature discovery with AI-synthesized summaries (requires `OPENROUTER_API_KEY` + `litellm`) |
| Research lookup | `~/user-default-efs/claude-scientific-skills/scientific-skills/research-lookup/scripts/research_lookup.py` | Deep research reports on a topic (falls back to perplexity if `PARALLEL_API_KEY` is not set) |

**arxiv search examples** (no API key required):
```bash
# Keyword search in cs.LG
python ~/user-default-efs/claude-scientific-skills/scientific-skills/arxiv-database/scripts/arxiv_search.py \
  --keywords "sparse autoencoder" "training" --category cs.LG --max-results 20 --sort-by submittedDate

# Look up specific papers by ID
python ~/user-default-efs/claude-scientific-skills/scientific-skills/arxiv-database/scripts/arxiv_search.py \
  --ids 2406.04093 2309.10668

# Raw query
python ~/user-default-efs/claude-scientific-skills/scientific-skills/arxiv-database/scripts/arxiv_search.py \
  --query "ti:TopK AND abs:sparse autoencoder" --sort-by submittedDate
```

**Reading full papers**: The arxiv search returns abstracts and metadata. To read the full text of a paper, use WebFetch on its HTML version:

```
WebFetch url=https://arxiv.org/html/<arxiv_id>v1 prompt="Extract all technical details about..."
```

Most papers from 2023+ have HTML versions. This gives full access to architecture details, equations, hyperparameters, and training tricks. Use the two-step workflow:
1. **Discover** papers with `arxiv_search.py` (keyword search → get arxiv IDs)
2. **Read** promising papers with `WebFetch` on `https://arxiv.org/html/<id>v1`
