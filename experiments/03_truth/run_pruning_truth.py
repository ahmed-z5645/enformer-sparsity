"""Overnight TRUE-ACCURACY pruning sweep (vs measured experimental targets).

Same machinery as run_pruning_testset.py, but scores predictions against the ground-truth human
target tracks (yangyz1230/space h5 mirror) instead of the full-model fidelity proxy. Passing
ref_pred = {"human": targets} into the existing sweep makes every reported pearson_human a real
Pearson-vs-truth; at sparsity 0 it is the full model's real accuracy.

Phase 1: unstructured global magnitude pruning (attention / mlp / both), 0->95% in 5% steps.
Phase 2: structured pruning (whole attention heads / mlp channels), same grid.
Each phase saves figures + summary + json incrementally so partial results survive interruption.

Usage: python experiments/03_truth/run_pruning_truth.py [N_TEST=256] [OUT=experiments/03_truth/results]
"""
import json
import os
import sys

import numpy as np
import torch

import enformer_pruning as ep
from enformer_capacity import log, pick_device, load_enformer, encode_windows

torch.set_grad_enabled(False)

N_TEST = int(sys.argv[1]) if len(sys.argv) > 1 else 256
OUT = sys.argv[2] if len(sys.argv) > 2 else "experiments/03_truth/results"
FASTA = "data/hg38.fa"
GRID = [round(x, 2) for x in np.arange(0.0, 0.96, 0.05)]
EVAL_SET = f"official held-out Enformer test intervals (n={N_TEST}), truth = space h5 targets"
os.makedirs(OUT, exist_ok=True)

log(f"TRUE-ACCURACY sweep: N_TEST={N_TEST}  OUT={OUT}")
log(f"grid: {GRID}")
device = pick_device("mps")
log(f"device: {device}")

# ---- data + model ----
windows, targets = ep.load_h5_test_windows(FASTA, n=N_TEST, seed=0)
types = ep.load_target_types()
log(f"windows={len(windows)}  targets={targets.shape}")
model = load_enformer()
encoded = encode_windows(windows)

# ---- full-model baseline (real accuracy) ----
log("predicting full model (baseline accuracy vs truth)...")
full_pred = ep.predict_all(model, encoded, device)
by_type = ep.accuracy_by_type(full_pred["human"], targets, types)
baseline = by_type["overall"]
log(f"FULL-MODEL accuracy vs truth = {baseline:.4f}  "
    + "  ".join(f"{k}={by_type[k]:.3f}" for k in by_type if k not in ("overall", "n_tracks")))

ref_truth = {"human": targets}    # scoring against truth instead of the full model

# ---- Phase 1: unstructured ----
log("### PHASE 1: unstructured magnitude pruning vs truth ###")
res = ep.run_sparsity_sweep(model, encoded, device, ref_truth,
                            levels=GRID, targets=("attention", "mlp", "both"),
                            layermap_level=0.5)
res["eval_set"] = EVAL_SET
res["baseline_human"] = baseline
res["baseline_by_type"] = by_type
ep.make_truth_figures(res, OUT)
ep.write_truth_summary(res, OUT)
ep.save_results(res, OUT, "truth_metrics.json")
log(f"phase 1 done -> {OUT}/01_accuracy_vs_sparsity.png, summary.txt, truth_metrics.json")

# ---- Phase 2: structured ----
log("### PHASE 2: structured pruning (heads / channels) vs truth ###")
sres = ep.run_structured_sweep(model, encoded, device, ref_truth, fracs=GRID)
sres["eval_set"] = EVAL_SET
sres["baseline_human"] = baseline
ep.save_results(sres, OUT, "structured_truth_metrics.json")

# combined accuracy figure: unstructured (solid) vs structured (dashed) vs truth
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7.5, 5))
pairs = [("attention", "attention_heads", "tab:blue", "attention"),
         ("mlp", "mlp_channels", "tab:orange", "mlp")]
for ukey, skey, color, lbl in pairs:
    xu = res["realized_sparsity"][ukey]
    yu = [m["pearson_human"] for m in res["metrics"][ukey]]
    ax.plot(xu, yu, marker="o", color=color, label=f"{lbl} unstructured")
    xs = sres["realized_sparsity"][skey]
    ys = [m["pearson_human"] for m in sres["metrics"][skey]]
    ax.plot(xs, ys, marker="s", ls="--", color=color, alpha=0.7, label=f"{lbl} structured")
ax.axhline(baseline, color="crimson", ls=":", lw=1.2, label=f"full model = {baseline:.3f}")
ax.set_xlabel("realized weight sparsity")
ax.set_ylabel("Pearson r vs ground truth (human)")
ax.set_title("Structured vs unstructured pruning — true accuracy")
ax.grid(alpha=0.3); ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(f"{OUT}/04_structured_vs_unstructured_truth.png", dpi=150)
plt.close(fig)

# structured summary
slines = [f"STRUCTURED PRUNING vs TRUTH (full model = {baseline:.4f})"]
for tgt in sres["targets"]:
    slines.append(f"\n[{tgt}]  sparsity -> Pearson(vs truth) / drop")
    for real, m in zip(sres["realized_sparsity"][tgt], sres["metrics"][tgt]):
        slines.append(f"    sparsity={real:5.3f}  r={m['pearson_human']:.4f}  "
                      f"drop={baseline - m['pearson_human']:+.4f}")
with open(f"{OUT}/summary_structured.txt", "w") as f:
    f.write("\n".join(slines) + "\n")

log(f"phase 2 done -> {OUT}/04_structured_vs_unstructured_truth.png, summary_structured.txt")
log("ALL DONE")
