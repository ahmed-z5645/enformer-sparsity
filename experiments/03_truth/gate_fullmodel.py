"""Gate: prove the ground-truth pipeline before committing to the overnight sweep.

Loads the full (unpruned) model, predicts on a small set of official test intervals, and scores
the predictions against the MEASURED experimental targets (the yangyz1230/space h5 mirror). If
the pipeline (interval->input padding, 896-bin alignment, track ordering) is correct, the mean
Pearson r vs truth should land near Enformer's published ~0.6 (CAGE/DNASE high, ChIP lower).
A misaligned pipeline collapses to ~0. Writes experiments/03_truth/results/GATE.json with a pass/fail flag.

Usage: python gate_fullmodel.py [N_GATE=24]
"""
import json
import os
import sys

import torch

import enformer_pruning as ep
from enformer_capacity import log, pick_device, load_enformer, encode_windows

torch.set_grad_enabled(False)

N_GATE = int(sys.argv[1]) if len(sys.argv) > 1 else 24
FASTA = "data/hg38.fa"
OUT = "experiments/03_truth/results"
PASS_THRESHOLD = 0.45            # healthy alignment lands ~0.55-0.65; misalignment ~0.0
os.makedirs(OUT, exist_ok=True)

log(f"GATE: validating ground-truth pipeline on {N_GATE} test intervals")
device = pick_device("mps")
log(f"device: {device}")

windows, targets = ep.load_h5_test_windows(FASTA, n=N_GATE, seed=0)
types = ep.load_target_types()
log(f"windows={len(windows)}  targets={targets.shape}  types={types.shape}")

model = load_enformer()
encoded = encode_windows(windows)

log("predicting full model...")
pred = ep.predict_all(model, encoded, device)
log(f"pred human {pred['human'].shape}")

by_type = ep.accuracy_by_type(pred["human"], targets, types)
overall = by_type["overall"]

log("=" * 60)
log(f"FULL-MODEL accuracy vs truth (n={N_GATE}): mean Pearson r = {overall:.4f}")
for k in ("CAGE", "DNASE", "ATAC", "Histone ChIP-seq", "TF ChIP-seq"):
    if k in by_type:
        log(f"    {k:18s} r = {by_type[k]:.4f}")
log("=" * 60)

passed = overall >= PASS_THRESHOLD
verdict = "PASS" if passed else "FAIL"
log(f"GATE {verdict}  (threshold {PASS_THRESHOLD}; published Enformer ~0.6)")
if not passed:
    log("FAIL likely = track-order or bin-alignment mismatch; NOT launching overnight run.")

with open(f"{OUT}/GATE.json", "w") as f:
    json.dump({"n_gate": N_GATE, "overall": overall, "by_type": by_type,
               "threshold": PASS_THRESHOLD, "pass": bool(passed)}, f, indent=2)
log(f"wrote {OUT}/GATE.json")
sys.exit(0 if passed else 1)
