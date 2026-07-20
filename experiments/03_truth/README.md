# Phase 3 — Magnitude pruning vs true accuracy

The ground-truth upgrade of phase 2. The same 0→95% sparsity sweep is scored against **measured
experimental target tracks** (the `yangyz1230/space` H5 mirror of the Basenji2/Enformer test data,
human head: 5313 tracks × 896 bins) instead of the full-model fidelity proxy. So sparsity-0 is the
model's *actual* Pearson correlation with experiment, and each curve shows how real accuracy degrades.

**Headline finding:** ~90% of the MLP weights can be removed with essentially no loss of real
accuracy, while the attention weights genuinely matter.

Requires `data/space/human_test.h5` (see the top-level README for how to fetch it). Machinery lives in
`src/enformer_pruning.py`.

## Run (from the repo root)

```bash
python experiments/03_truth/gate_fullmodel.py [N_GATE=24]         # validate the ground-truth pipeline FIRST
python experiments/03_truth/run_pruning_truth.py [N_TEST=256] [OUT]
```

The gate scores the full unpruned model against truth and writes a pass/fail flag (`GATE.json`); a
misaligned pipeline collapses toward 0, so run it before the overnight sweep. Published Enformer sits
around r ≈ 0.6.

## Outputs → `results/`

`01_accuracy_vs_sparsity.png`, `02_mse_vs_truth.png`, `03_sparsity_by_layer.png`,
`04_structured_vs_unstructured_truth.png`, `truth_metrics.json`, `structured_truth_metrics.json`,
`GATE.json`, `summary.txt`. Narrative writeups: `RESULTS.md`, `EXPLAINER.md`, `SLIDES.md`.
