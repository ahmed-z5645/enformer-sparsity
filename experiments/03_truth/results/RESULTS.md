# Magnitude Pruning vs TRUE Accuracy — Results Summary

**Notebook/driver:** `run_pruning_truth.py` • **Gate:** `gate_fullmodel.py` • **Module:** `enformer_pruning.py`
**Model:** `EleutherAI/enformer-official-rough` (251.2M), fp32, MPS, **no fine-tuning**
**Eval set:** **256 official held-out Enformer test intervals** (196,608 bp each), seed 0
**Ground truth:** **measured experimental target tracks** (`yangyz1230/space` H5 mirror of the
Basenji2/Enformer test data — free, no GCP), human head, 5313 tracks × 896 bins.
**Sweep:** 0→95% sparsity in 5% steps × {attention, MLP, both}, plus structured head/channel pruning.

This is the **true-accuracy** upgrade of the earlier fidelity study (`../../02_pruning/results/`). There
"accuracy" was agreement with the full model (no labels available). Here we score against the
**real measured signal**, so sparsity-0 is the model's *actual* correlation with experiment and
every curve shows how that real accuracy degrades under pruning.

---

## Q1 — What dataset did you use?

The **hg38** reference genome for sequence, evaluated on the **official Enformer held-out test
intervals** (Basenji2 test split; 1,937 regions, we use a seeded **256-region subset**), each
exactly **196,608 bp**. For the **labels**, we use the measured experimental target tracks from
the open **`yangyz1230/space`** Hugging Face mirror (H5, released with the original Basenji
authors' permission) — the `896 × 5313` human signal matrix per interval. This removes the prior
blocker (targets were behind a requester-pays GCS bucket); no GCP billing is needed.

**Alignment was proven before scoring:** our hg38 extraction of each interval matches the mirror's
stored one-hot sequences **bit-for-bit**, and the full-model gate reproduces Enformer's known
per-assay accuracy pattern (below) — so interval padding, the 896-bin crop, and track ordering are
all correct.

---

## Pipeline validation — the full model reproduces Enformer's real accuracy

Full (unpruned) model, Pearson r vs measured targets over the 896 bins, averaged across tracks:

| overall | DNASE | ATAC | CAGE | TF ChIP-seq | Histone ChIP-seq |
|---|---|---|---|---|---|
| **0.518** | 0.699 | 0.502 | 0.497 | 0.501 | 0.483 |

This is the expected Enformer signature (DNASE highest, ChIP lowest). A misaligned pipeline would
collapse to ~0. *Estimator note:* r is computed **within each window across the 896 bins** (the
same axis the pruning sweep uses, so baseline and pruned curves are directly comparable). The
paper's headline ~0.62 uses an across-all-positions estimator that runs slightly higher; the
absolute baseline differs by estimator, but every pruning conclusion below is relative to 0.518.

---

## Headline result — the MLP is essentially free to delete; attention is where accuracy lives

Unstructured global magnitude pruning, human-head Pearson r **vs ground truth** (full model = 0.518):

| sparsity | attention | MLP | both |
|---|---|---|---|
| 0%  | 0.5184 | 0.5184 | 0.5184 |
| 30% | 0.5158 | 0.5185 | 0.5174 |
| 40% | 0.5111 | 0.5186 | 0.5142 |
| 50% | 0.4986 | 0.5187 | 0.5052 |
| 60% | 0.4815 | 0.5186 | 0.4895 |
| 70% | 0.4660 | 0.5183 | 0.4752 |
| 80% | 0.4533 | 0.5177 | 0.4635 |
| 90% | 0.4491 | 0.5167 | 0.4592 |
| 95% | 0.4499 | 0.5156 | 0.4568 |

- **MLP — no measurable cost, anywhere.** Even at **90% sparsity true accuracy is 0.5167 vs 0.5184**
  (drop 0.0017); at 95% it is 0.5156. Between ~30–55% sparsity it is, if anything, a hair *higher*
  than the full model (0.5187) — mild over-parameterization. **Real accuracy never drops by 0.01,
  even at 95%.**
- **Attention — real degradation.** Drops by 0.01 at **45%**, by 0.05 at **70%**, bottoming at
  ~0.449 (a **~13% relative** loss of accuracy).
- **Both — attention is the bottleneck.** The "both" curve tracks attention, not the MLP.

Figures: `01_accuracy_vs_sparsity.png`, `02_mse_vs_truth.png`. Raw: `truth_metrics.json`, `summary.txt`.

**Drop thresholds (unstructured):**

| | accuracy drops >0.01 | >0.02 | >0.05 |
|---|---|---|---|
| **attention** | 45% | 55% | 70% |
| **MLP**       | never | never | never |
| **both**      | 50% | 55% | 80% |

---

## Where the pruning lands (ties to the capacity study)

`03_sparsity_by_layer.png`: at a 50% global budget, magnitude pruning removes the most from the
**early-layer MLPs** — L0–L2 at **0.61–0.64** realized sparsity, falling to ≈0.44 in the deep
layers — while attention is pruned almost uniformly (≈0.44–0.47). Those early MLP layers are
exactly the **dead-channel** layers the capacity study flagged. Now the link is even tighter: not
only does global pruning *target* those layers, but deleting them costs **zero real accuracy** —
two independent methods agreeing that this capacity is genuinely unused.

---

## Structured vs unstructured pruning (`04_structured_vs_unstructured_truth.png`)

Removing whole heads / channels by magnitude, vs zeroing individual weights, scored on true accuracy:

- **MLP:** unstructured wins **everywhere** (95%: 0.516 unstructured vs 0.492 structured channels) —
  individual-weight pruning has more freedom, and the MLP barely cares either way until ~85%.
- **Attention:** the two **cross at ~55–60% sparsity**. Below it, unstructured is slightly better;
  **above it, structured head-removal degrades more gracefully** (95%: 0.468 structured heads vs
  0.450 unstructured). Removing whole low-magnitude heads is the cleaner cut at aggressive budgets.

**Honest reading (unchanged from the fidelity study, now on real data):** structured pruning is
**not** more accurate in the practical regime. Its real advantage is orthogonal to these curves —
whole-unit removal yields **actual speed/memory savings on ordinary hardware**, whereas unstructured
zeros need specialized sparse kernels to pay off.

---

## Bottom line for the supervisor

1. **You can delete ~90% of the MLP weights with no loss of real accuracy** (0.5167 vs 0.5184) — and
   ~50% with a slight *gain*. The MLP is massively over-parameterized for this task.
2. **Attention carries the accuracy.** Pruning it costs real correlation from ~45% sparsity, ~13%
   relative by 90%. A single global sparsity setting is wrong: the two machines have opposite budgets.
3. **This is now ground-truth, not a proxy** — the fidelity study's conclusions hold against the
   measured experimental signal, and the MLP-redundancy claim is actually *stronger* on real data.
4. **Cross-validates the capacity study** directly: the early-MLP layers it flagged as dead are
   exactly where pruning concentrates and exactly where deletion is free.

---

## Caveats & next steps

- **No fine-tuning** — one-shot prune-and-evaluate; fine-tuning would only lift the attention curve.
- **256 of 1,937 test regions** — baseline is stable (24-interval gate 0.5175 vs 256-set 0.5184);
  scaling to the full set should move numbers marginally.
- **Within-window estimator** — comparable across the sweep; to match the paper's exact 0.62, switch
  to an across-all-positions correlation (cheap post-hoc recompute from cached predictions).
- **Next:** fine-tuning recovery after pruning; mouse head (`mouse_test.h5`, 5 GB, same pipeline);
  per-assay accuracy-vs-sparsity (do CAGE/DNASE tolerate pruning differently?).

## Artifacts
`01_accuracy_vs_sparsity.png` · `02_mse_vs_truth.png` · `03_sparsity_by_layer.png` ·
`04_structured_vs_unstructured_truth.png` · `summary.txt` + `summary_structured.txt` ·
`truth_metrics.json` + `structured_truth_metrics.json` · `GATE.json` · `overnight_truth.log` ·
pipeline in `enformer_pruning.py`, driver `run_pruning_truth.py`, gate `gate_fullmodel.py`.
