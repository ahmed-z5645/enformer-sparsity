# Phase 2 — Magnitude pruning vs full-model fidelity

Global L1 magnitude pruning swept from 0→95% sparsity across {attention, MLP, both}, plus structured
head/channel pruning. **Caveat:** no experimental target tracks are used here, so "accuracy" means
agreement with the *unpruned model's own output* (fidelity), not ground truth. Phase 3 repeats the
sweep against real measured signal.

Pruning machinery lives in `src/enformer_pruning.py`.

## Run (from the repo root)

```bash
python experiments/02_pruning/run_pruning_testset.py [N_TEST=256] [OUT]   # official held-out test intervals
python experiments/02_pruning/run_pruning.py [N=16]                       # random hg38 windows (quicker)
```

Results are saved incrementally so a late failure keeps partial output.

## Outputs → `results/`

`01_fidelity_vs_sparsity.png`, `02_mse_vs_sparsity.png`, `03_sparsity_by_layer.png`,
`04_structured_vs_unstructured.png`, `pruning_metrics.json`, `structured_metrics.json`,
`summary.txt`. Narrative writeups: `RESULTS.md`, `SLIDES.md`.
