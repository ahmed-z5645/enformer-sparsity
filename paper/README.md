# Manuscript: Sparsifying Enformer

**Target:** SuperComputing (Chicago) — undergraduate stream. Deadline Aug 1.

## Build
No LaTeX is installed locally. Compile on Overleaf (upload this `paper/` folder)
or with a TeX distribution:

```bash
cd paper
pdflatex main.tex && pdflatex main.tex   # twice, to resolve refs
```

Uses only standard packages (graphicx, booktabs, siunitx, authblk, subcaption,
hyperref). `\documentclass[11pt]{article}` is a portable default — swap for the
required SC style (`acmart` / `IEEEtran`) once confirmed; the body is
style-agnostic.

## Figures
`figures/` holds the 8 real result PNGs (copied from `../results/` capacity study
and `../results_truth/` pruning study). All are referenced and present.

## Outstanding before submission
- **Figure 1 (architecture schematic)** is a `\figplaceholder` — needs a vector
  diagram of the Enformer data flow (conv tower → 11 Transformer blocks → heads).
- **Author affiliation** placeholder in the title block.
- Confirm the required conference **document class**; port `\documentclass` and
  the title/author macros accordingly.
- Optional: regenerate result PNGs at higher DPI / with larger fonts for print.
