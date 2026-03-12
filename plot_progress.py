"""Plot autoresearch progress: experiment # vs frac_recovered, with kept/discarded markers.

Groups parallel GPU runs into experiments based on consecutive rows with the same commit.
Each experiment's best run is plotted. ~48 experiments total.
"""

import csv
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# Parse results.tsv
rows = []
with open("results.tsv") as f:
    reader = csv.DictReader(f, delimiter="\t")
    for row in reader:
        rows.append(row)

# Group consecutive rows with same commit into experiments (each = one 8-GPU batch)
# But some commits span multiple experiments, so also split on large description changes.
experiments = []  # list of lists of rows
current_group = []
prev_commit = None

for row in rows:
    commit = row.get("commit", "").strip()
    if commit != prev_commit and current_group:
        experiments.append(current_group)
        current_group = []
    current_group.append(row)
    prev_commit = commit

if current_group:
    experiments.append(current_group)

# Each commit group may contain multiple experiments (multiple 8-GPU sweeps).
# Split large groups into sub-experiments of ~8 runs each.
final_experiments = []
for group in experiments:
    if len(group) <= 10:
        final_experiments.append(group)
    else:
        # Split into chunks of 8
        for i in range(0, len(group), 8):
            chunk = group[i:i+8]
            if chunk:
                final_experiments.append(chunk)

# For each experiment, get best rec and whether any run was "keep"
# Skip exp 001 (misconfigured baseline with dead_threshold=10M — auxk never activates).
# Start from exp 002 (dead threshold fix) as the fair baseline.
# Exp 002 is special: it contains both the pure threshold fix (expansion=16, rec=0.680)
# and expansion=8 (rec=0.729) in one commit. We inject the pure fix as a separate baseline.
exp_data = []  # (exp_idx, best_rec, is_kept)

# Inject the pure dead-threshold-fix baseline (expansion=16, dead_thresh=50K)
# as experiment 0, before any hyperparameter tuning
exp_data.append((0, 0.680, True))

for i, group in enumerate(final_experiments):
    if i < 1:  # skip misconfigured baseline only
        continue
    best_rec = -1
    best_kept_rec = -1
    has_keep = False
    for row in group:
        try:
            rec = float(row["frac_recovered"])
        except (ValueError, TypeError):
            continue
        status = row.get("status", "").strip().lower()
        if rec > best_rec:
            best_rec = rec
        if status == "keep":
            has_keep = True
            if rec > best_kept_rec:
                best_kept_rec = rec
    # Use best kept run if available, otherwise best overall
    display_rec = best_kept_rec if best_kept_rec > 0 else best_rec
    if display_rec > 0:
        exp_data.append((i + 1, display_rec, has_keep))  # +1 since exp 0 is injected baseline

kept_x = [e for e, r, k in exp_data if k]
kept_y = [r for e, r, k in exp_data if k]
discarded_x = [e for e, r, k in exp_data if not k]
discarded_y = [r for e, r, k in exp_data if not k]

# Running best from kept
running_best_x = []
running_best_y = []
best_so_far = -1
for x, y in sorted(zip(kept_x, kept_y)):
    if y > best_so_far:
        best_so_far = y
        running_best_x.append(x)
        running_best_y.append(y)

# Breakthrough annotations — match to closest running best point
breakthrough_labels = [
    (0.680, "dead threshold fix"),
    (0.838, "expansion=4, k=64"),
    (0.858, "LR 2x auto"),
    (0.874, "BatchTopK k=80"),
    (0.908, "warmdown=0.3"),
    (0.933, "Boosted SAE"),
    (0.950, "soft whitening"),
    (0.960, "residual exp=2"),
]

label_points = []
used = set()
for target_rec, label in breakthrough_labels:
    best_idx = None
    best_dist = float('inf')
    for j, (bx, by) in enumerate(zip(running_best_x, running_best_y)):
        if j in used:
            continue
        dist = abs(by - target_rec)
        if dist < best_dist:
            best_dist = dist
            best_idx = j
    if best_idx is not None and best_dist < 0.04:
        used.add(best_idx)
        label_points.append((running_best_x[best_idx], running_best_y[best_idx], label))

# Plot
fig, ax = plt.subplots(figsize=(14, 7))

# Discarded (faded gray)
ax.scatter(discarded_x, discarded_y, c='#cccccc', s=30, alpha=0.5, zorder=2, label='Discarded')

# Kept (green)
ax.scatter(kept_x, kept_y, c='#2ecc71', s=55, zorder=3, label='Kept', edgecolors='white', linewidth=0.5)

# Running best step line
max_x = max(e for e, _, _ in exp_data)
for i in range(len(running_best_x)):
    x_end = running_best_x[i + 1] if i + 1 < len(running_best_x) else max_x
    ax.plot([running_best_x[i], x_end], [running_best_y[i], running_best_y[i]],
            c='#2ecc71', linewidth=2, zorder=2.5)
    if i + 1 < len(running_best_x):
        ax.plot([x_end, x_end], [running_best_y[i], running_best_y[i + 1]],
                c='#2ecc71', linewidth=2, zorder=2.5)

# Running best dots (larger, highlighted)
ax.scatter(running_best_x, running_best_y, c='#2ecc71', s=90, zorder=4,
           edgecolors='#1a9c4e', linewidth=1.5)

# Annotations with manual offsets
label_style = {
    "dead threshold fix": (12, -20, 30),
    "expansion=4, k=64": (12, -20, 30),
    "LR 2x auto": (12, 10, 30),
    "BatchTopK k=80": (12, 10, 30),
    "warmdown=0.3": (12, -20, 30),
    "Boosted SAE": (-30, -28, 30),
    "soft whitening": (12, 12, 30),
    "residual exp=2": (12, -22, 30),
}

for px, py, label in label_points:
    ox, oy, rot = label_style.get(label, (10, 12, 30))
    ax.annotate(label, (px, py), textcoords="offset points",
                xytext=(ox, oy), fontsize=9, color='#444444', rotation=rot,
                fontstyle='italic',
                arrowprops=dict(arrowstyle='-', color='#999999', lw=0.6))

# Formatting
n_total = len(exp_data)
n_improvements = len(running_best_x)
ax.set_title(f'Gemma3-1B SAE Loss Recovery: {n_total} Experiments, {n_improvements} Kept Improvements',
             fontsize=14, fontweight='bold')
ax.set_xlabel('Experiment #', fontsize=12)
ax.set_ylabel('Loss Recovered (higher is better)', fontsize=12)
ax.legend(loc='lower right', fontsize=10, framealpha=0.9)
ax.grid(True, alpha=0.15)

valid_y = [r for _, r, _ in exp_data if r > 0]
ax.set_ylim(bottom=max(0, min(valid_y) - 0.05), top=1.02)
ax.set_xlim(left=-1, right=max_x + 2)

plt.tight_layout()
plt.savefig('progress.png', dpi=150, bbox_inches='tight')
print(f"Saved progress.png ({n_total} experiments, {n_improvements} improvements)")
