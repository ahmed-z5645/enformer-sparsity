# Phase 4 — Attention focus, locality, and ablation

Characterize *how* Enformer uses attention and which components carry the signal. Three sub-phases
(selectable via the `PHASES` argument):

- **a** — focus + locality: effective attention span (~180 of 1536 keys on average) and how much mass
  falls outside the scored crop (attention distance ~25.8 kb).
- **b** — block-attention geometry.
- **c** — head/MLP ablation breakdown (per-head and per-MLP importance).

Machinery lives in `src/enformer_focus.py`, which reuses the attention-capture hooks from
`src/enformer_capacity.py`. Sub-phase **a** cross-checks its re-implemented forward against phase 1's
`experiments/01_capacity/results/stats.npz` as a drift gate — **run phase 1 first** so that file exists.

## Run (from the repo root)

```bash
python experiments/04_focus/run_focus.py [N=64] [OUT] [PHASES=abc]
```

## Outputs → `results/`

`01_focus.png`, `02_locality.png`, `03_block_attention.png`, `04_head_importance.png`,
`05_mechanism_breakdown.png`, plus `geometry.json`, `block_metrics.json`, `ablation_metrics.json`,
and `summary.txt`.

> Note: unlike the other phases, this folder has no `RESULTS.md`/`EXPLAINER.md` narrative yet, and its
> figures are not yet cited in `paper/`. The findings are summarized in `results/summary.txt`.
