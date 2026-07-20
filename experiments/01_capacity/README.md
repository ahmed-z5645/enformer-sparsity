# Phase 1 — Capacity utilization (measurement)

Map where the pretrained Enformer under-uses its capacity, to identify pruning candidates. **No
weights are modified** — this phase only installs forward hooks and measures activations on 64 real
hg38 windows: attention entropy, dead MLP-channel rate, residual-stream norm, and attention sparsity.

All measurement and figure code lives in `src/enformer_capacity.py` (the shared hub for every phase).

## Run (from the repo root)

```bash
python experiments/01_capacity/step1_sanity.py            # CPU vs MPS agreement gate (fast, ~1 model load)
python experiments/01_capacity/run_analysis.py [N=64] [BATCH=1]
```

- `investigate_divergence.py` — one-off diagnostic that localizes CPU-vs-MPS numerical drift
  layer-by-layer (logs only, no results written).

## Outputs → `results/`

`01_attention_entropy.png`, `02_dead_channels.png`, `03_residual_norm.png`,
`04_attention_sparsity.png`, `summary.txt`, and `stats.npz` (the per-window activation stats, reused
as the drift-gate reference by phase 4). Narrative writeups: `RESULTS.md`, `EXPLAINER.md`, `SLIDES.md`.
