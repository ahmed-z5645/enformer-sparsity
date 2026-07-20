"""Driver for the focus / block-sparse-attention / mechanism-breakdown phase.

  python experiments/04_focus/run_focus.py [N=64] [OUT=experiments/04_focus/results] [PHASES=abc]

Phases (each checkpoints its JSON, so a crashed run resumes by dropping the finished letters):
  a  focus + locality        -- item 1
  b  block-sparse attention  -- item 2
  c  head / MLP ablation     -- item 3

Gates run first, always. If the masking path is not bit-faithful to the stock forward, every
number downstream is meaningless, so a failure here aborts rather than warns.

All accuracy is Pearson r against the MEASURED experimental tracks (yangyz1230/space H5), on
the official held-out Enformer test intervals. Every masked/ablated number is compared against
the same-N unmasked baseline computed in this run -- never against the N=256 r=0.518 figure.
"""
import os
import sys

import numpy as np
import torch

import enformer_focus as ef
import enformer_pruning as ep
from enformer_capacity import (_enformer_attn_modules, _install_enformer_attn_capture,
                               encode_windows, load_enformer, log, pick_device,
                               sample_hg38_windows)

torch.set_grad_enabled(False)

N = int(sys.argv[1]) if len(sys.argv) > 1 else 64
OUT = sys.argv[2] if len(sys.argv) > 2 else "experiments/04_focus/results"
PHASES = (sys.argv[3] if len(sys.argv) > 3 else "abc").lower()
FASTA = "data/hg38.fa"
BLOCK = 64
# The hg38 set must be the capacity phase's 64 windows for the drift gate to mean anything;
# only a smoke test should ever shrink it.
HG_N = int(os.environ.get("HG_N", 64))
os.makedirs(OUT, exist_ok=True)


# --------------------------------------------------------------------------------------
def gates(model, encoded, device):
    """1-2: the masking path must be faithful, and must not produce NaN rows."""
    log("=== GATES ===")
    x = encoded[:2]
    ref = ep.predict_all(model, x, device)["human"]          # stock, unpatched forward

    for name, mf in (("identity (patched, no mask)", None),
                     ("top-k k=1536 (== no-op)", ef.make_topk_mask(ef.TX_POSITIONS)),
                     ("band w=1535 (== no-op)", ef.make_band_mask(ef.TX_POSITIONS - 1))):
        got = ef.predict_masked(model, x, device, (lambda i, m=mf: m))["human"]
        rel = float(np.abs(got - ref).max() / (np.abs(ref).max() + 1e-12))
        log(f"  {name:32s} rel.max.diff = {rel:.3e}")
        assert rel < 1e-5, f"MASKING PATH NOT FAITHFUL ({name}) -- aborting"

    # An aggressive mask must still leave every row a valid distribution.
    un = _install_enformer_attn_capture(model, mask_fn=ef.make_topk_mask(4), capture=True)
    try:
        model.to(device)(x[0].unsqueeze(0).to(device))
        for li, mod in _enformer_attn_modules(model):
            a = mod._cap_attn
            assert torch.isfinite(a).all(), f"NaN/Inf in masked attention at layer {li}"
            err = float((a.sum(-1) - 1).abs().max())
            nnz = float((a > 1e-8).float().sum(-1).mean())
            assert err < 1e-4, f"masked rows do not sum to 1 at layer {li} (err {err:.2e})"
            if li == 0:
                log(f"  top-k(4) rows sum to 1 (err {err:.1e}), mean nnz/row = {nnz:.1f}")
    finally:
        un()
    log("  gates PASSED")


def score(pred_human, targets, types):
    return ep.accuracy_by_type(pred_human, targets, types)


# --------------------------------------------------------------------------------------
def phase_a(model, encoded, targets, device):
    """Item 1: focus + locality.

    Collected twice, deliberately:
      - hg38 windows (seed 0, the capacity-phase set): drift gate against the capacity
        stats.npz, and the source of the adaptive band widths. Using an INDEPENDENT set to
        choose the widths keeps the 'focus predicts prunability' claim from being circular.
      - the eval windows: per-key mass, paired with each window's own targets, for the
        signal-alignment correlation.
    """
    log("=== PHASE A: focus + locality ===")
    hg = sample_hg38_windows(FASTA, HG_N, seed=0)
    geom_hg = ef.collect_attention_geometry(model, encode_windows(hg), device)

    if HG_N == 64:
        CAP_STATS = "experiments/01_capacity/results/stats.npz"
        ref = np.load(CAP_STATS)["attn_entropy"]
        drift = float(np.abs(geom_hg["attn_entropy"] - ref).max())
        log(f"  entropy drift vs {CAP_STATS}: max |diff| = {drift:.3e}")
        if drift > 1e-3:
            log("  WARNING: re-implemented forward has drifted from the phase-1 capture")

    geom_ev = ef.collect_attention_geometry(model, encoded, device, keep_per_window=True)

    # Does attention mass land on the sparse high-signal bins? (the professor's hypothesis)
    km = geom_ev.pop("key_mass_per_window")               # (n_win, L, 1536)
    lo, hi = ef.CROP_OFFSET, ef.CROP_OFFSET + ef.TARGET_BINS
    rng = np.random.default_rng(0)
    rho = np.zeros((len(encoded), geom_ev["n_layers"]))
    rho_shuf = np.zeros_like(rho)
    for w in range(len(encoded)):
        sig = ef.window_bin_signal(targets[w])            # (896,)
        shuf = rng.permutation(sig)
        for li in range(geom_ev["n_layers"]):
            rho[w, li] = ef.spearman(km[w, li, lo:hi], sig)
            rho_shuf[w, li] = ef.spearman(km[w, li, lo:hi], shuf)
    geom_ev["signal_spearman_by_layer"] = rho.mean(0)
    geom_ev["signal_spearman_shuffled"] = rho_shuf.mean(0)
    geom_ev["signal_spearman_mean"] = float(rho.mean())
    log(f"  Spearman(key mass, target signal) = {rho.mean():+.3f} "
        f"(shuffled control {rho_shuf.mean():+.3f})")
    log(f"  attention mass outside the scored crop: "
        f"{np.asarray(geom_ev['flank_mass']).mean() * 100:.1f}%")

    ef.save_json({"hg38": geom_hg, "eval": geom_ev}, OUT, "geometry.json")
    ef.fig_focus(geom_ev, OUT)
    ef.fig_locality(geom_ev, OUT)
    return {"hg38": geom_hg, "eval": geom_ev}


# --------------------------------------------------------------------------------------
def phase_b(model, encoded, targets, types, geom, device):
    """Item 2: sparsify the attention MAP."""
    log("=== PHASE B: block-sparse attention ===")
    n = ef.TX_POSITIONS
    res = {"arms": {k: [] for k in ("topk", "band", "adaptive", "blocks_signal",
                                    "blocks_random")}}

    base = score(ef.predict_masked(model, encoded, device, None)["human"], targets, types)
    res["baseline"] = base
    log(f"  baseline (no mask): r = {base['overall']:.4f}")

    def run(arm, label, density, mask_for_window, extra=None):
        acc = score(ef.predict_masked(model, encoded, device, mask_for_window)["human"],
                    targets, types)
        rec = {"label": label, "density": density, **acc}
        if extra:
            rec.update(extra)
        res["arms"][arm].append(rec)
        log(f"  [{arm}] {label:28s} density={density*100:5.1f}%  "
            f"r={acc['overall']:.4f}  drop={base['overall'] - acc['overall']:+.4f}")

    # --- top-k per query: how much of the dense map is load-bearing at all?
    for k in (2, 4, 8, 16, 24, 32, 48, 64, 128, 256, 512):
        run("topk", f"top-k k={k}", k / n, (lambda i, k=k: ef.make_topk_mask(k)))

    # --- uniform band: the structural control (and the matched-budget comparator).
    # Same densities as the top-k grid where possible, so the two are directly comparable.
    for w in (8, 16, 32, 64, 128, 256, 512):
        run("band", f"band w=+/-{w}", ef.band_density(n, w),
            (lambda i, w=w: ef.make_band_mask(w)))

    # --- focus-adaptive band: width per layer from the MEASURED span (hg38 set)
    span = np.asarray(geom["hg38"]["span"]).mean(1)       # (L,) keys
    for c in (0.5, 1.0, 2.0):
        widths = [int(round(c * s)) for s in span]
        dens = float(np.mean([ef.band_density(n, w) for w in widths]))
        run("adaptive", f"adaptive c={c}", dens,
            (lambda i, ws=widths: ef.make_adaptive_band_mask(ws)),
            extra={"widths": widths})
        # matched-budget uniform band -- without this the adaptive arm claims nothing
        wm = ef.match_uniform_width(dens, n)
        run("band", f"band w=+/-{wm} (matched c={c})", ef.band_density(n, wm),
            (lambda i, w=wm: ef.make_band_mask(w)))

    # --- signal-aligned blocks vs random control (the input-sparsity test).
    # ORACLE PROBE: block selection uses the labels. It answers "is the context Enformer needs
    # the sparse high-signal context?" -- it is NOT a deployable fast-attention method.
    rng = np.random.default_rng(0)
    ranked = [ef.signal_blocks(targets[w], BLOCK) for w in range(len(encoded))]
    for p in (0.1, 0.2, 0.3, 0.5, 1.0):
        n_keep = max(1, int(round(p * len(ranked[0][1]))))
        sig_sets = [r[0][:n_keep] for r in ranked]
        rnd_sets = [list(rng.choice(r[1], size=n_keep, replace=False)) for r in ranked]
        dens = float(ef.block_keep(n, sig_sets[0], BLOCK, "cpu").float().mean())
        tag = "(flanks dropped only)" if p == 1.0 else ""
        run("blocks_signal", f"signal top-{int(p*100)}% {tag}", dens,
            (lambda i, s=sig_sets: ef.make_block_mask(s[i], BLOCK)))
        run("blocks_random", f"random {int(p*100)}%", dens,
            (lambda i, s=rnd_sets: ef.make_block_mask(s[i], BLOCK)))

    ef.save_json(res, OUT, "block_metrics.json")
    ef.fig_block(res, OUT)
    return res


# --------------------------------------------------------------------------------------
def phase_c(model, encoded, targets, types, geom, device):
    """Item 3: per-head causal ablation + per-layer MLP ablation + exact accounting."""
    log("=== PHASE C: mechanism breakdown ===")
    abl = ef.Ablator(model)
    L, H = abl.n_layers, abl.heads

    base = score(ep.predict_all(model, encoded, device)["human"], targets, types)
    log(f"  baseline: r = {base['overall']:.4f}")

    head_imp = np.zeros((L, H))
    head_acc = np.zeros((L, H))
    for li in range(L):
        for h in range(H):
            tok = abl.ablate_head(li, h)
            acc = score(ep.predict_all(model, encoded, device)["human"], targets, types)
            abl.restore(tok)
            head_acc[li, h] = acc["overall"]
            head_imp[li, h] = base["overall"] - acc["overall"]
            log(f"  head L{li}H{h}: r={acc['overall']:.4f}  importance={head_imp[li, h]:+.4f}")

    mlp_imp = np.zeros(L)
    for li in range(L):
        tok = abl.ablate_mlp(li)
        acc = score(ep.predict_all(model, encoded, device)["human"], targets, types)
        abl.restore(tok)
        mlp_imp[li] = base["overall"] - acc["overall"]
        log(f"  MLP L{li}: r={acc['overall']:.4f}  importance={mlp_imp[li]:+.4f}")

    brk = ef.flops_params_breakdown(model)
    res = {"baseline": base, "head_importance": head_imp, "head_accuracy": head_acc,
           "mlp_importance": mlp_imp, "breakdown": brk}
    ef.save_json(res, OUT, "ablation_metrics.json")
    ef.fig_breakdown(res, geom["eval"], brk, OUT)
    return res


# --------------------------------------------------------------------------------------
def main():
    log(f"FOCUS / BLOCK-ATTENTION / BREAKDOWN   N={N}  OUT={OUT}  PHASES={PHASES}")
    device = pick_device("mps")
    windows, targets = ep.load_h5_test_windows(FASTA, n=N, seed=0)
    types = ep.load_target_types()
    model = load_enformer()
    encoded = encode_windows(windows)

    gates(model, encoded, device)

    geom = None
    if "a" in PHASES:
        geom = phase_a(model, encoded, targets, device)
    else:
        import json
        with open(os.path.join(OUT, "geometry.json")) as f:
            geom = json.load(f)
        log("  loaded geometry.json from a previous run")

    import json
    block = (phase_b(model, encoded, targets, types, geom, device) if "b" in PHASES
             else json.load(open(os.path.join(OUT, "block_metrics.json"))))
    abl = (phase_c(model, encoded, targets, types, geom, device) if "c" in PHASES
           else json.load(open(os.path.join(OUT, "ablation_metrics.json"))))

    print()
    print(ef.write_focus_summary(geom, block, abl, OUT))
    log("ALL DONE")


if __name__ == "__main__":
    main()
