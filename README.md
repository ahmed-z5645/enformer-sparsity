# Sparsifying Enformer

Capacity analysis and magnitude pruning of **Enformer**, a genomic foundation model, to find where
the pretrained network keeps its predictive capacity and how much of it can be removed without losing
real accuracy. All experiments use `EleutherAI/enformer-official-rough` (251.2M params) as-is — **no
fine-tuning** — in fp32 on Apple Silicon (MPS), with `torch.set_grad_enabled(False)`.

The study runs in four phases, each in its own folder under `experiments/`:

| Phase | Folder | Question it answers |
|-------|--------|---------------------|
| 1. Capacity | `experiments/01_capacity/` | Where does the pretrained model under-use its capacity (dead MLP channels, diffuse attention)? Measurement only — no weights changed. |
| 2. Pruning (fidelity) | `experiments/02_pruning/` | Under magnitude pruning, how far can we go before the output diverges from the **full model**? (No labels used — agreement with the unpruned model.) |
| 3. Pruning (true accuracy) | `experiments/03_truth/` | The same sweep scored against **measured experimental tracks** — how does *real* accuracy degrade with sparsity? Headline: ~90% of MLP weights are removable with almost no loss; attention weights genuinely matter. |
| 4. Focus / ablation | `experiments/04_focus/` | How local is Enformer's attention, and which heads/MLPs matter? Effective attention span, locality, and head/MLP importance. |

Each phase folder has its own `README.md`, its runner script(s), and a `results/` directory holding
the figures, JSON metrics, and prose writeups (`RESULTS.md`, `EXPLAINER.md`, `SLIDES.md`).

## Repository layout

```
src/                     shared library modules (installed as top-level imports)
  enformer_capacity.py     model/data loading, forward hooks, capacity figures  (the hub)
  enformer_pruning.py      magnitude-pruning + true-accuracy machinery
  enformer_focus.py        attention-geometry / block-attention / ablation machinery
experiments/
  01_capacity/  02_pruning/  03_truth/  04_focus/   runners + per-phase results/
paper/                   manuscript "Sparsifying Enformer" (LaTeX; build on Overleaf)
viz/                     exploratory browser data payloads — INCOMPLETE (no viewer page yet)
data/                    large genomic inputs — git-ignored, downloaded separately (see below)
enformer_capacity.ipynb  original exploratory notebook (superseded by the src/ modules)
```

## Setup

Python ≥ 3.11 (developed on 3.13). From the repo root:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .                 # exposes enformer_capacity / _pruning / _focus as importable modules
# or, to reproduce the exact figure-generating environment:
pip install -r requirements.txt
```

The editable install (`pip install -e .`) is what lets the runner scripts under `experiments/` import
the shared modules from `src/` regardless of where they sit — **so no import lines change and every
script is still launched from the repo root.**

## Data

The large inputs live under `data/` and are **git-ignored** (~19 GB total). Fetch them once:

- **`data/hg38.fa`** — hg38 human reference genome (+`.fai` index), from UCSC. Used as the sequence
  source for all phases.
- **`data/human_intervals.tsv`** — the official Enformer held-out test intervals.
- **`data/space/human_test.h5`** — measured experimental target tracks (the `yangyz1230/space` H5
  mirror of the Basenji2/Enformer test data — free, no GCP). Needed only for phase 3 (true accuracy).
  See `data/space/README.md` for the source and reconstruction notes.

## Running the experiments

Always run **from the repo root** (paths like `data/hg38.fa` and `experiments/**/results/` are
relative to it). Each runner takes optional positional arguments; see the per-phase README for details.

```bash
python experiments/01_capacity/step1_sanity.py                 # quick CPU/MPS agreement gate
python experiments/01_capacity/run_analysis.py 64 1            # capacity measurement (N windows, batch)
python experiments/02_pruning/run_pruning_testset.py 256       # fidelity sweep on held-out test set
python experiments/03_truth/gate_fullmodel.py                  # validate the ground-truth pipeline first
python experiments/03_truth/run_pruning_truth.py 256           # true-accuracy sweep
python experiments/04_focus/run_focus.py 64                    # focus / locality / ablation
```

Outputs (figures, JSON, summaries) are written into that phase's `results/` folder.

## Paper

`paper/` holds the manuscript draft. See `paper/README.md`; build on Overleaf or with `pdflatex`
(run twice). Figures are copied from the phase `results/` folders into `paper/figures/`.
