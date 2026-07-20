# Enformer Capacity-Utilization — Results Summary

**Notebook:** `enformer_capacity.ipynb`  •  **Model:** `EleutherAI/enformer-official-rough` (251.2M params)
**Setup:** fp32, MPS (Apple Silicon), forward hooks only (architecture untouched), `torch.set_grad_enabled(False)`
**Data:** 64 real hg38 windows of 196,608 bp each (N-heavy regions filtered)
**Geometry:** 11 transformer blocks × 8 heads; MLP intermediate width 3072; attention over 1536 target positions

This is the **measurement phase** of a sparsification study. Goal: map where the pretrained model
under-uses its capacity, to identify prune candidates. No weights are modified. All collection and
figure code lives in `enformer_capacity.py` so the same pipeline can be repointed at Borzoi later via a
new `ModelSpec`.

---

## Step 1 — Load + CPU/MPS sanity check (CHECKPOINT)

**Result — PASSED.** The MPS fp32 forward pass reproduces the CPU reference to within
**~1e-5 relative-to-peak error** end-to-end.

| head  | shape          | max\|cpu−mps\| | rel-to-peak | within rtol=5e-5 |
|-------|----------------|---------------|-------------|------------------|
| human | (1, 896, 5313) | 5.63e-04      | 5.13e-06    | ✅ |
| mouse | (1, 896, 1643) | 4.08e-04      | 1.01e-05    | ✅ |

Layer-by-layer localization (`investigate_divergence.py`) shows relative drift first appearing at the
conv tower (3.78e-5) and then staying **flat or slightly decreasing** across all 11 transformer blocks —
no single op jumps. `corr(|diff|, |output|) = 0.51`.

**Interpretation.** The agreement criterion is deliberately *relative to peak output*, not absolute
diff: absolute diff scales with signal magnitude, so the benign mid-trunk diffs (~0.14) and the
output-head diffs (~5e-4) are the *same* relative drift at different scales. The pattern — `mean|d|`
growing monotonically with depth while relative-to-peak stays constant — is classic fp32
accumulation, **not a backend bug**. A sudden jump at one boundary would have signalled a broken/
unsupported MPS kernel; we see the opposite.

**Why it matters.** Every downstream statistic is collected on MPS. This checkpoint certifies the
backend is trustworthy, so the activity distributions reflect the *model*, not the hardware.

**Carry-forward caveat.** At the MLP activation sites, backend disagreement (`mean|d|≈5e-7`) is the
same order as the dead-channel cutoff (`1e-6`). This is safe **only because** dead channels are
detected from the bimodal point-mass-at-exactly-zero structure of ReLU (truly dead channels read ~0 on
both backends). Revisit this if the dead criterion is ever changed to a percentile/soft cutoff.

**Next step.** None required — checkpoint cleared. Re-run `step1_sanity.py` if the torch/MPS version
changes. (Full write-up: `step1_cpu_mps_agreement.md`.)

---

## Step 2 — Real hg38 windows

**Result.** 64 windows of shape (4, 196608) sampled genome-wide with `seed=0`, N-heavy regions
filtered out.

**Interpretation.** Real sequence is used deliberately — synthetic ACGT produces misleading
dead-channel rates (lesson carried over from the Caduceus work). 64 windows is a modest but adequate
sample for aggregate activity statistics in this measurement phase.

**Next step.** If any per-head/per-channel statistic looks borderline, increase `N_WINDOWS` and confirm
the rates are stable rather than sample-driven.

---

## Step 3 — Hooks + attention capture

**Result.** Module paths resolved automatically: MLP intermediate = `blk[1].fn[3]` (post-ReLU, 3072-d),
attention = `blk[0].fn[1]`, residual = whole block output. Because enformer-pytorch does **not** expose
attention weights, `install_attn_capture` **monkey-patches** `Attention.forward` per-instance to stash
post-softmax weights.

**Interpretation.** Hooks + a localized monkey-patch let us read internal activity without touching the
architecture or weights. The spec abstraction is what makes Borzoi reuse a matter of writing one new
function.

**Next step.** Write `build_borzoi_spec(model)` (new module paths + attention installer) to reuse the
identical collection/figure code.

---

## Step 4 — Activity collection

**Result.** Forward pass over all 64 windows at `batch_size=1`, producing four arrays:

| stat             | shape      | min / mean / max         |
|------------------|------------|--------------------------|
| `attn_entropy`   | (11, 8)    | 2.76 / 4.81 / 6.77 nats  |
| `attn_mass_frac` | (11, 8)    | 0.021 / 0.176 / 0.577    |
| `mlp_abs_mean`   | (11, 3072) | 0.0 / 0.017 / 1.37       |
| `resid_norm`     | (11,)      | 5068.6 / 5419.6 / 6550.9 |

**Interpretation.** Memory is bounded by reducing per-head attention entropy and 90%-mass fraction
*inside* the loop (on CPU fp64 for numerically stable stats); no full attention matrices are retained.
Saved to `results/stats.npz`.

**Next step.** Raise `batch_size` to 2 if memory headroom allows, to speed up larger sweeps.

---

## Step 5 — Figures

Four figures written to `results/` (`make_figures`, `dead_thresh=1e-6`).

### 01 — Attention entropy heatmap (`01_attention_entropy.png`)
**Result.** Entropy rises clearly with depth: layers 0–3 hold the most concentrated heads
(L0 H0 is the global minimum), while layers 9–10 are almost uniformly high-entropy (L10 H5 = 6.78 nats,
near the ~7.34-nat uniform ceiling over 1536 positions).
**Interpretation.** Early layers do specialized, localized attention; late layers attend diffusely —
candidates for being the least information-dense.

### 02 — Dead MLP channels per layer (`02_dead_channels.png`)
**Result.** Fraction of channels with `mean|act| < 1e-6`, by layer:

| layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|-------|---|---|---|---|---|---|---|---|---|---|----|
| dead %|14.8|14.7|9.1|7.3|5.8|4.3|3.4|2.3|0.6|0.1|0.6|

Mean across layers ≈ **5.7%**.
**Interpretation.** Dead channels concentrate in the *early* MLPs (L0/L1 ≈ 15%) and vanish by the deep
layers. Overall MLP width is well-used (only 5.7% dead on average), so the main width-pruning headroom
is in the first three blocks.

### 03 — Residual-stream norm by layer (`03_residual_norm.png`)
**Result.** Monotonic growth with depth: 5068.6 (L0) → 6550.9 (L10), range ≈ 1482.
**Interpretation.** The residual stream accumulates magnitude through the stack — expected, and a useful
baseline for spotting any layer that contributes anomalously little.

### 04 — Attention sparsity / diffuseness (`04_attention_sparsity.png`)
**Result.** Fraction of key positions needed to reach 90% of attention mass (low = concentrated).
Mirrors the entropy map: early heads are tight (L0 H0 = 0.021), late layers spread mass widely
(L10 H5 = 0.577, L10 H2 = 0.570).
**Interpretation.** Diffuseness and entropy agree, cross-validating the "late layers are diffuse"
finding via an independent metric.

**Next step.** None — figures are the deliverable for the supervisor. Regenerate after any data/threshold change.

---

## Step 6 — Interpretation / prune candidates (`summary.txt`)

**Result — combined prune shortlist.**
- **Attention (heads):** 19 heads are top-quartile on *both* entropy and diffuseness — concentrated in
  **L7–L10** (e.g. L10 H5: 6.78 nats / 0.577 frac; L10 H2: 6.74 / 0.570; L9 H3: 6.65 / 0.538). These are
  the per-head pruning candidates. Whole-layer attention-pruning candidates: **L10, L9, L8**.
- **Most specialized head (keep):** L0 H0 (mass-frac 0.021).
- **MLP width:** highest dead-channel layers are **L0 (15%), L1 (15%), L2 (9%)** — the width-pruning
  candidates. Mean 5.7% dead ⇒ width is otherwise well-utilized.
- **Residual norm:** grows smoothly with depth (no anomalous layer).

**Interpretation.** Two distinct, non-overlapping capacity stories: under-utilized **attention** lives
in the **deep** layers (diffuse, high-entropy heads), while under-utilized **MLP width** lives in the
**early** layers (dead channels). A sparsification plan should therefore target *different layers for the
two mechanisms*, not a single global sparsity setting.

**Next step.**
1. **Validate with ablations** — zero the 19 candidate heads / early-layer dead channels and measure the
   change in the human & mouse prediction heads to confirm they are genuinely low-value, not just diffuse.
2. **Borzoi replication** — run the identical pipeline on Borzoi (`build_borzoi_spec`) and check whether
   the early-MLP-dead / late-attention-diffuse split is architecture-general or Enformer-specific.
3. Consider widening the window sample if any candidate sits near a quartile boundary.

---

## Reusing this pipeline for Borzoi
Write `build_borzoi_spec(model)` returning a `ModelSpec` with Borzoi's module paths + attention-capture
installer, then call the **same** `collect_activations` / `make_figures` / `write_summary`.

## Artifacts
`results/stats.npz` (raw arrays) · `results/01–04_*.png` (figures) · `results/summary.txt` (auto prune
shortlist) · `results/step1_cpu_mps_agreement.md` (sanity write-up)
