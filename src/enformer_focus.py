"""Enformer focus, block-sparse attention, and mechanism breakdown.

Third phase of the sparsification study. The first two phases *measured* under-used capacity
and then *pruned weights*; this phase asks what the attention block is actually doing:

  1. FOCUS      -- how concentrated is each head, and over what genomic distance?
  2. BLOCK      -- can the attention MAP be sparsified (not the weights) without losing
                   accuracy? Motivated by the sparsity of the input data: the experimental
                   target tracks are peaky and regulatory elements occupy a small fraction of
                   the 196 kb window, so a dense 1536x1536 attention map may be unnecessary.
  3. BREAKDOWN  -- per-head causal ablation of all 88 heads + per-layer MLP ablation, plus an
                   exact params/FLOPs accounting of the two mechanisms.

CRITICAL GEOMETRY. The transformer runs at **1,536 positions**, not 896. Enformer's trunk is
[stem, conv_tower, transformer, crop_final, ...]: the conv tower downsamples 196,608 bp by
2**7 = 128x -> 1,536 bins of 128 bp, the transformer attends over all of them, and only THEN
does TargetLengthCrop cut to the central 896 output bins. So:
  - the entropy ceiling is ln(1536) = 7.337 nats (not ln(896) = 6.798);
  - key p in [320, 1216) maps to target bin p-320, and the outer 640 keys have NO target bin
    at all -- attention mass landing there is spent on context the model is never scored on.

fp32 throughout. Real hg38 / held-out test sequence only, never synthetic ACGT.
Reuses enformer_capacity (forward, attention patch) and enformer_pruning (data, scoring).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import torch

import enformer_pruning as ep
from enformer_capacity import (TARGET_BINS, _enformer_attn_modules, _install_enformer_attn_capture,
                               _reduce_attention, forward_human_mouse, log)

# --------------------------------------------------------------------------------------
# Geometry of the transformer stack (see module docstring).
# --------------------------------------------------------------------------------------
TX_POSITIONS = 1536                                   # keys/queries the transformer sees
BP_PER_BIN = 128                                      # 196,608 / 1,536
CROP_OFFSET = (TX_POSITIONS - TARGET_BINS) // 2       # 320: first key with a target bin
ENTROPY_CEILING = math.log(TX_POSITIONS)              # 7.337 nats

# log-spaced |i-j| edges for the mass-vs-distance profile, in bins
DIST_EDGES = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, TX_POSITIONS], dtype=np.int64)


def focus_score(entropy: np.ndarray, n_keys: int = TX_POSITIONS) -> np.ndarray:
    """1 - H/ln(N).  0 = uniform over all keys, 1 = all mass on a single key."""
    return 1.0 - entropy / math.log(n_keys)


def effective_span(entropy: np.ndarray) -> np.ndarray:
    """exp(H) -- the perplexity of the attention distribution, i.e. the number of keys the
    head effectively spreads its mass over."""
    return np.exp(entropy)


# --------------------------------------------------------------------------------------
# Attention masks. All four kinds are expressed as a mask on the PRE-SOFTMAX logits, applied
# at the single injection point in _install_enformer_attn_capture. Softmax is monotone, so
# masking logits == keeping the surviving post-softmax weights and renormalizing them.
#
# Masked entries are set to finfo.min, NOT -inf: a fully-masked row would softmax to NaN.
# Every mask here keeps at least the query's own position, so no row can empty out.
# --------------------------------------------------------------------------------------
_keep_cache: dict = {}


def _apply_keep(logits: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~keep, torch.finfo(logits.dtype).min)


def band_keep(n: int, w: int, device) -> torch.Tensor:
    """(n, n) bool: keep |i - j| <= w."""
    key = ("band", n, int(w), str(device))
    if key not in _keep_cache:
        i = torch.arange(n, device=device)
        _keep_cache[key] = (i[:, None] - i[None, :]).abs() <= int(w)
    return _keep_cache[key]


def block_keep(n: int, keep_blocks, block: int, device) -> torch.Tensor:
    """(n, n) bool: keep key-blocks listed in `keep_blocks`, plus always the query's OWN
    block (the diagonal), so every query retains local context and no row is empty."""
    kb = tuple(sorted(int(b) for b in keep_blocks))
    key = ("block", n, kb, int(block), str(device))
    if key not in _keep_cache:
        i = torch.arange(n, device=device)
        col = torch.zeros(n, dtype=torch.bool, device=device)
        for b in kb:
            col[b * block:(b + 1) * block] = True
        keep = col[None, :].expand(n, n).clone()
        keep |= (i[:, None] // block) == (i[None, :] // block)   # diagonal block
        _keep_cache[key] = keep
    return _keep_cache[key]


def band_density(n: int, w: int) -> float:
    """Fraction of the (n, n) map kept by a +/-w band (exact, incl. edge truncation)."""
    i = np.arange(n)
    return float((np.abs(i[:, None] - i[None, :]) <= int(w)).mean())


def make_band_mask(w: int):
    """Uniform +/-w band on every layer. The control arm for the adaptive band."""
    def fn(logits, layer):
        n = logits.shape[-1]
        if w >= n - 1:
            return logits
        return _apply_keep(logits, band_keep(n, w, logits.device))
    return fn


def make_adaptive_band_mask(widths):
    """Per-layer band width -- w_l set from that layer's MEASURED effective span. This is the
    arm that tests whether the focus metric is *predictive*, not merely descriptive."""
    def fn(logits, layer):
        n = logits.shape[-1]
        w = int(widths[layer])
        if w >= n - 1:
            return logits
        return _apply_keep(logits, band_keep(n, w, logits.device))
    return fn


def make_topk_mask(k: int):
    """Keep only the k largest logits per query row (data-dependent sparsity). Measures how
    much of the dense map is load-bearing at all."""
    def fn(logits, layer):
        n = logits.shape[-1]
        if k >= n:
            return logits
        kth = logits.topk(int(k), dim=-1).values[..., -1:]     # (b, h, i, 1)
        return logits.masked_fill(logits < kth, torch.finfo(logits.dtype).min)
    return fn


def make_block_mask(keep_blocks, block: int = 64):
    """Block-sparse map: keep only the listed key-blocks (+ the diagonal block)."""
    def fn(logits, layer):
        n = logits.shape[-1]
        return _apply_keep(logits, block_keep(n, keep_blocks, block, logits.device))
    return fn


def match_uniform_width(target_density: float, n: int = TX_POSITIONS) -> int:
    """Smallest uniform band width whose density >= target_density. Used to compare the
    adaptive band against a uniform band at a MATCHED budget -- without this the adaptive
    result is not a claim about anything."""
    for w in range(0, n):
        if band_density(n, w) >= target_density:
            return w
    return n - 1


# --------------------------------------------------------------------------------------
# Masked prediction. `mask_for_window(i) -> mask_fn or None` lets the mask depend on the
# window (needed for the signal-aligned arm, where block selection follows that window's
# target signal). The patch is installed once and dispatches through a mutable holder.
# --------------------------------------------------------------------------------------
@torch.no_grad()
def predict_masked(model, encoded_seqs, device, mask_for_window=None):
    """Forward all windows under an attention mask. Returns {head: (n, 896, tracks)}."""
    holder = {"fn": None}

    def dispatch(logits, layer):
        fn = holder["fn"]
        return logits if fn is None else fn(logits, layer)

    uninstall = _install_enformer_attn_capture(model, mask_fn=dispatch, capture=False)
    try:
        heads: dict = {}
        n = len(encoded_seqs)
        for i, x in enumerate(encoded_seqs):
            holder["fn"] = None if mask_for_window is None else mask_for_window(i)
            out = forward_human_mouse(model, x.unsqueeze(0), device)
            for k, v in out.items():
                heads.setdefault(k, []).append(v.squeeze(0).numpy())
            if (i + 1) % 8 == 0 or i + 1 == n:
                log(f"    predicted {i + 1}/{n} windows")
    finally:
        uninstall()
    return {k: np.stack(v, axis=0) for k, v in heads.items()}


# --------------------------------------------------------------------------------------
# Item 1: focus + locality collection.
#
# Entropy is delegated to enformer_capacity._reduce_attention (CPU float64) so the numbers
# are bit-comparable with the existing results/stats.npz -- that equality is the drift gate
# on the re-implemented forward. The geometry reductions (distance, per-key mass, profile)
# are sums of non-negative terms, so they run on-device in fp32. Full maps are never kept.
# --------------------------------------------------------------------------------------
@torch.no_grad()
def collect_attention_geometry(model, encoded_seqs, device, mass: float = 0.90,
                               keep_per_window: bool = False):
    """`keep_per_window` also returns per-window key mass summed over heads, (n_seqs, L, n),
    which is what the signal-alignment correlation needs (each window has its own targets)."""
    model = model.to(device).eval()
    attn_mods = dict(_enformer_attn_modules(model))
    L, H = len(attn_mods), attn_mods[0].heads
    n = TX_POSITIONS
    nb = len(DIST_EDGES) - 1
    per_window = np.zeros((len(encoded_seqs), L, n)) if keep_per_window else None

    i_idx = torch.arange(n, device=device)
    dist = (i_idx[:, None] - i_idx[None, :]).abs()                       # (n, n) int
    bucket = torch.bucketize(dist.flatten(),
                             torch.tensor(DIST_EDGES[1:-1], device=device)).long()   # (n*n,)
    distf = dist.float()
    in_crop = (i_idx >= CROP_OFFSET) & (i_idx < CROP_OFFSET + TARGET_BINS)

    ent_s = np.zeros((L, H)); frac_s = np.zeros((L, H))
    dist_s = np.zeros((L, H)); flank_s = np.zeros((L, H))
    prof_s = np.zeros((L, H, nb)); keym_s = np.zeros((L, H, n))
    seen = 0

    uninstall = _install_enformer_attn_capture(model, capture=True)
    try:
        for w, x in enumerate(encoded_seqs):
            _ = model(x.unsqueeze(0).to(device))
            for li in range(L):
                a = attn_mods[li]._cap_attn                              # (1, H, n, n) on device
                assert a.shape[-1] == n, f"expected {n} keys, got {a.shape[-1]}"

                ent_h, frac_h = _reduce_attention(a.to("cpu"), mass)     # identical to phase 1
                ent_s[li] += ent_h.numpy(); frac_s[li] += frac_h.numpy()

                ah = a[0].float()                                        # (H, n, n)
                dist_s[li] += (ah * distf).sum(-1).mean(-1).cpu().numpy()
                keym = ah.mean(dim=1)                                    # (H, n) mean over queries
                keym_s[li] += keym.cpu().numpy()
                flank_s[li] += keym[:, ~in_crop].sum(-1).cpu().numpy()
                if per_window is not None:
                    per_window[w, li] = keym.sum(0).cpu().numpy()        # summed over heads
                prof = torch.zeros(H, nb, device=device)
                prof.scatter_add_(1, bucket.expand(H, -1), ah.reshape(H, -1))
                prof_s[li] += (prof / n).cpu().numpy()                   # mean over queries
                del attn_mods[li]._cap_attn                              # free 75 MB/layer
            seen += 1
            if seen % 8 == 0 or seen == len(encoded_seqs):
                log(f"    geometry {seen}/{len(encoded_seqs)} windows")
    finally:
        uninstall()

    ent = ent_s / seen
    out = {
        "n_layers": L, "n_heads": H, "n_seqs": seen, "n_keys": n,
        "attn_entropy": ent,                             # (L, H)
        "attn_mass_frac": frac_s / seen,                 # (L, H)
        "focus": focus_score(ent),                       # (L, H)
        "span": effective_span(ent),                     # (L, H) keys
        "mean_distance_bins": dist_s / seen,             # (L, H)
        "mean_distance_kb": dist_s / seen * BP_PER_BIN / 1000.0,
        "flank_mass": flank_s / seen,                    # (L, H) mass outside the 896 crop
        "dist_profile": prof_s / seen,                   # (L, H, nb)
        "key_mass": keym_s / seen,                       # (L, H, n)
        "dist_edges": DIST_EDGES,
    }
    if per_window is not None:
        out["key_mass_per_window"] = per_window          # (n_seqs, L, n), summed over heads
    return out


# --------------------------------------------------------------------------------------
# Item 2 support: the input-sparsity link.
# --------------------------------------------------------------------------------------
def window_bin_signal(targets_w: np.ndarray) -> np.ndarray:
    """Per-bin experimental signal for one window: (896, tracks) -> (896,). log1p first, so a
    few enormous CAGE peaks don't define the whole profile."""
    return np.log1p(targets_w.astype(np.float64)).mean(axis=1)


def signal_blocks(targets_w: np.ndarray, block: int = 64):
    """Rank the IN-CROP key-blocks by target signal for one window.

    Only the 14 blocks inside [320, 1216) have target bins at all; the 10 flank blocks have
    none, so they cannot be scored and are excluded from the ranking (both the signal arm and
    the random control then draw from the same 14-block pool -- otherwise 'high signal' would
    silently mean 'in the crop' and the comparison would be confounded).
    """
    sig = window_bin_signal(targets_w)                            # (896,)
    first = CROP_OFFSET // block                                  # 5
    last = (CROP_OFFSET + TARGET_BINS) // block                   # 19
    pool = list(range(first, last))                               # blocks 5..18 -> 14 blocks
    score = {}
    for b in pool:
        lo, hi = b * block - CROP_OFFSET, (b + 1) * block - CROP_OFFSET
        score[b] = float(sig[max(lo, 0):min(hi, TARGET_BINS)].mean())
    ranked = sorted(pool, key=lambda b: -score[b])
    return ranked, pool, score


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation without a scipy dependency."""
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    ra -= ra.mean(); rb -= rb.mean()
    d = math.sqrt(float((ra ** 2).sum()) * float((rb ** 2).sum()))
    return float((ra * rb).sum() / d) if d > 0 else float("nan")


# --------------------------------------------------------------------------------------
# Item 3: causal ablation of single units, and the exact params/FLOPs accounting.
#
# Restore touches only the affected weight slices. Round-tripping a 251M-param state_dict 88
# times (once per head) would dominate the runtime for no reason.
# --------------------------------------------------------------------------------------
class Ablator:
    def __init__(self, model):
        self.heads, self.dh, self.attn_blocks = ep._attn_head_geometry(model)
        self.mlp_pairs = ep._mlp_channel_linears(model)
        self.n_layers = len(self.attn_blocks)

    def ablate_head(self, layer: int, head: int):
        q, k, v, o = self.attn_blocks[layer]
        s = slice(head * self.dh, (head + 1) * self.dh)
        saved = []
        for lin in (q, k, v):
            saved.append((lin.weight.data[s].clone(),
                          lin.bias.data[s].clone() if lin.bias is not None else None))
            lin.weight.data[s] = 0
            if lin.bias is not None:
                lin.bias.data[s] = 0
        saved.append(o.weight.data[:, s].clone())
        o.weight.data[:, s] = 0                       # kill the head's output pathway too
        return ("head", layer, head, saved)

    def ablate_mlp(self, layer: int):
        _, lin_out = self.mlp_pairs[layer]
        saved = (lin_out.weight.data.clone(),
                 lin_out.bias.data.clone() if lin_out.bias is not None else None)
        lin_out.weight.data.zero_()                   # block contributes 0; residual passes through
        if lin_out.bias is not None:
            lin_out.bias.data.zero_()
        return ("mlp", layer, None, saved)

    def restore(self, token):
        kind, layer, head, saved = token
        if kind == "head":
            q, k, v, o = self.attn_blocks[layer]
            s = slice(head * self.dh, (head + 1) * self.dh)
            for lin, (w, b) in zip((q, k, v), saved[:3]):
                lin.weight.data[s] = w
                if b is not None:
                    lin.bias.data[s] = b
            o.weight.data[:, s] = saved[3]
        else:
            _, lin_out = self.mlp_pairs[layer]
            w, b = saved
            lin_out.weight.data.copy_(w)
            if b is not None:
                lin_out.bias.data.copy_(b)


def flops_params_breakdown(model, n: int = TX_POSITIONS) -> dict:
    """Exact params + forward FLOPs per transformer layer, MLP vs attention.

    Evaluated at the TRUE transformer length n=1,536 (an earlier scratch pass used 896 -- the
    output-crop length -- which understates the quadratic terms by (1536/896)^2 = 2.9x and
    thereby understates how much of attention's cost the score/context matmuls carry).
    A Linear(in, out) over n tokens costs 2*n*in*out FLOPs (multiply + add).
    """
    blk = model.transformer[0]
    att = blk[0].fn[1]
    lins = [m for m in blk[1].fn.modules() if isinstance(m, torch.nn.Linear)]
    lin_in = max(lins, key=lambda m: m.weight.shape[0])
    lin_out = max(lins, key=lambda m: m.weight.shape[1])
    L = len(model.transformer)

    def p(mod):
        return sum(x.numel() for x in mod.parameters())

    d = att.to_q.weight.shape[1]
    inner_k = att.to_q.weight.shape[0]              # heads * dim_key   = 512
    inner_v = att.to_v.weight.shape[0]              # heads * dim_value = 1536
    out_lin = next(m for m in att.to_out.modules() if isinstance(m, torch.nn.Linear)) \
        if not isinstance(att.to_out, torch.nn.Linear) else att.to_out

    mlp_params = p(lin_in) + p(lin_out)
    attn_params = p(att)                            # incl. to_rel_k + the two rel biases

    mlp_flops = 2 * n * (lin_in.weight.numel() + lin_out.weight.numel())

    # Projections: q/k/v/out over n tokens, plus to_rel_k over the (2n-1) relative positions.
    n_rel = 2 * n - 1
    proj_flops = (2 * n * (att.to_q.weight.numel() + att.to_k.weight.numel()
                           + att.to_v.weight.numel() + out_lin.weight.numel())
                  + 2 * n_rel * att.to_rel_k.weight.numel())

    # Quadratic terms -- the ONLY part a block-sparse attention map can remove.
    score_flops = 2 * n * n * inner_k               # content logits: q . k^T
    rel_flops = 2 * n * n_rel * inner_k             # rel logits: q . rel_k^T, before relative_shift
    ctx_flops = 2 * n * n * inner_v                 # context: attn . v
    quad_flops = score_flops + rel_flops + ctx_flops
    attn_flops = proj_flops + quad_flops

    return {
        "n_positions": n, "n_layers": L, "dim": d, "heads": att.heads,
        "inner_key": inner_k, "inner_value": inner_v,
        "mlp_params": mlp_params * L, "attn_params": attn_params * L,
        "transformer_params": (mlp_params + attn_params) * L,
        "total_params": sum(x.numel() for x in model.parameters()),
        "mlp_gflops": mlp_flops / 1e9,
        "attn_gflops": attn_flops / 1e9,
        "attn_proj_gflops": proj_flops / 1e9,
        "attn_quadratic_gflops": quad_flops / 1e9,
        "quadratic_frac_of_attn": quad_flops / attn_flops,
        "quadratic_frac_of_layer": quad_flops / (attn_flops + mlp_flops),
        "mlp_attn_param_ratio": mlp_params / attn_params,
        "mlp_attn_flop_ratio": mlp_flops / attn_flops,
    }


# --------------------------------------------------------------------------------------
# Figures. One per phase, so a partial run still yields usable plots.
# --------------------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def fig_focus(geom: dict, outdir: str = "results_focus"):
    """Item 1: per-head focus, and how far each layer looks."""
    plt = _plt()
    os.makedirs(outdir, exist_ok=True)
    focus, span = np.asarray(geom["focus"]), np.asarray(geom["span"])
    dist_kb = np.asarray(geom["mean_distance_kb"])
    L, H = focus.shape

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    im = ax[0].imshow(focus, aspect="auto", cmap="viridis", origin="lower")
    ax[0].set(xlabel="head", ylabel="layer", title=f"Focus  $1-H/\\ln({TX_POSITIONS})$")
    fig.colorbar(im, ax=ax[0])

    im = ax[1].imshow(dist_kb, aspect="auto", cmap="magma", origin="lower")
    ax[1].set(xlabel="head", ylabel="layer", title="Mean attention distance $E|i-j|$ (kb)")
    fig.colorbar(im, ax=ax[1])

    ax[2].plot(range(L), span.mean(1), "o-", label="effective span exp(H)")
    ax[2].fill_between(range(L), span.min(1), span.max(1), alpha=.2)
    ax[2].axhline(TX_POSITIONS, ls="--", c="r", lw=1, label=f"all {TX_POSITIONS} keys (uniform)")
    ax[2].axhline(TARGET_BINS, ls=":", c="gray", lw=1, label=f"{TARGET_BINS}-bin output crop")
    ax[2].set(xlabel="layer", ylabel="keys", yscale="log",
              title="Attention spreads out with depth")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    p = os.path.join(outdir, "01_focus.png")
    fig.savefig(p, dpi=150); plt.close(fig)
    log(f"wrote {p}")


def fig_locality(geom: dict, outdir: str = "results_focus"):
    """Item 1: where the attention mass actually sits, by distance and by key."""
    plt = _plt()
    prof = np.asarray(geom["dist_profile"])              # (L, H, nb)
    edges = np.asarray(geom["dist_edges"])
    key_mass = np.asarray(geom["key_mass"])              # (L, H, n)
    flank = np.asarray(geom["flank_mass"])
    L = prof.shape[0]

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    centers = (edges[:-1] + edges[1:]) / 2 * BP_PER_BIN / 1000.0
    cmap = plt.get_cmap("viridis")
    for li in range(L):
        ax[0].plot(centers, prof[li].mean(0), "o-", ms=3, color=cmap(li / (L - 1)),
                   label=f"L{li}" if li in (0, 5, 10) else None)
    ax[0].set(xscale="log", yscale="log", xlabel="|i-j| distance (kb)",
              ylabel="attention mass", title="Mass vs. genomic distance")
    ax[0].legend(fontsize=8)

    km = key_mass.sum(1)                                  # (L, n) summed over heads
    for li in range(L):
        ax[1].plot(np.arange(TX_POSITIONS) * BP_PER_BIN / 1000.0, km[li] / km[li].sum(),
                   color=cmap(li / (L - 1)), lw=.8)
    for x in (CROP_OFFSET, CROP_OFFSET + TARGET_BINS):
        ax[1].axvline(x * BP_PER_BIN / 1000.0, ls="--", c="r", lw=1)
    ax[1].set(xlabel="key position (kb into the 196 kb window)", ylabel="normalized mass",
              title="Per-key mass (red = 896-bin output crop)")

    ax[2].bar(range(L), flank.mean(1) * 100, color="tab:red", alpha=.8)
    ax[2].set(xlabel="layer", ylabel="% of attention mass",
              title="Mass spent OUTSIDE the scored crop")
    fig.tight_layout()
    p = os.path.join(outdir, "02_locality.png")
    fig.savefig(p, dpi=150); plt.close(fig)
    log(f"wrote {p}")


def fig_block(res: dict, outdir: str = "results_focus"):
    """Item 2: accuracy vs. how much of the attention map survives."""
    plt = _plt()
    base = res["baseline"]["overall"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))

    def curve(a, arm, **kw):
        pts = sorted(res["arms"][arm], key=lambda d: d["density"])
        a.plot([p["density"] * 100 for p in pts], [p["overall"] for p in pts], **kw)

    for arm, kw in (("topk", dict(marker="o", label="top-k per query (data-dependent)")),
                    ("band", dict(marker="s", label="uniform band (structural)")),
                    ("adaptive", dict(marker="^", ls="--", lw=2,
                                      label="focus-adaptive band (per-layer)"))):
        if res["arms"].get(arm):
            curve(ax[0], arm, **kw)
    ax[0].axhline(base, ls=":", c="k", lw=1, label=f"full model r={base:.4f}")
    ax[0].set(xscale="log", xlabel="% of attention map kept", ylabel="Pearson r vs. experiment",
              title="Block-sparse attention: accuracy vs. density")
    ax[0].legend(fontsize=8)

    for arm, kw in (("blocks_signal", dict(marker="o", c="tab:green",
                                           label="signal-aligned blocks (ORACLE)")),
                    ("blocks_random", dict(marker="x", c="tab:gray", ls="--",
                                           label="random blocks (control)"))):
        if res["arms"].get(arm):
            curve(ax[1], arm, **kw)
    ax[1].axhline(base, ls=":", c="k", lw=1, label=f"full model r={base:.4f}")
    ax[1].set(xlabel="% of attention map kept", ylabel="Pearson r vs. experiment",
              title="Is the needed context the high-signal context?")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(outdir, "03_block_attention.png")
    fig.savefig(p, dpi=150); plt.close(fig)
    log(f"wrote {p}")


def fig_breakdown(abl: dict, geom: dict, brk: dict, outdir: str = "results_focus"):
    """Item 3: which heads matter, and how the two mechanisms compare."""
    plt = _plt()
    base = abl["baseline"]["overall"]
    imp = np.asarray(abl["head_importance"])              # (L, H) = base - r_ablated
    mlp = np.asarray(abl["mlp_importance"])               # (L,)
    focus = np.asarray(geom["focus"])
    L, H = imp.shape

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    v = np.abs(imp).max()
    im = ax[0].imshow(imp, aspect="auto", cmap="RdBu_r", origin="lower", vmin=-v, vmax=v)
    ax[0].set(xlabel="head", ylabel="layer", title="Head importance (drop in r when ablated)")
    fig.colorbar(im, ax=ax[0])

    ax[1].scatter(focus.ravel(), imp.ravel(), c=np.repeat(np.arange(L), H),
                  cmap="viridis", s=28)
    r = spearman(focus.ravel(), imp.ravel())
    ax[1].axhline(0, c="k", lw=.5)
    ax[1].set(xlabel=f"focus  $1-H/\\ln({TX_POSITIONS})$", ylabel="importance",
              title=f"Does a focused head matter more?  Spearman={r:+.2f}")

    x = np.arange(L)
    ax[2].bar(x - .2, imp.sum(1), .4, label="attention (layer total)")
    ax[2].bar(x + .2, mlp, .4, label="MLP block")
    ax[2].set(xlabel="layer", ylabel="drop in r when ablated",
              title="Attention vs. MLP, by layer")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(outdir, "04_head_importance.png")
    fig.savefig(p, dpi=150); plt.close(fig)
    log(f"wrote {p}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].bar(["MLP", "attention"], [brk["mlp_params"] / 1e6, brk["attn_params"] / 1e6],
              color=["tab:blue", "tab:orange"])
    ax[0].set(ylabel="params (M)", title=f"Parameters  ({brk['mlp_attn_param_ratio']:.2f}:1)")
    ax[1].bar(["MLP"], [brk["mlp_gflops"]], color="tab:blue")
    ax[1].bar(["attention"], [brk["attn_proj_gflops"]], color="tab:orange", label="projections")
    ax[1].bar(["attention"], [brk["attn_quadratic_gflops"]], bottom=[brk["attn_proj_gflops"]],
              color="tab:red", label="quadratic (maskable)")
    ax[1].set(ylabel="GFLOP / layer",
              title=f"Compute at n={brk['n_positions']}  ({brk['mlp_attn_flop_ratio']:.2f}:1)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(outdir, "05_mechanism_breakdown.png")
    fig.savefig(p, dpi=150); plt.close(fig)
    log(f"wrote {p}")


def write_focus_summary(geom: dict, block: dict, abl: dict, outdir: str = "results_focus"):
    """Plain-text summary of all three items. Numbers only -- interpretation lives in RESULTS.md."""
    os.makedirs(outdir, exist_ok=True)
    L = geom["eval"]["n_layers"]
    focus = np.asarray(geom["eval"]["focus"])
    span = np.asarray(geom["eval"]["span"])
    dkb = np.asarray(geom["eval"]["mean_distance_kb"])
    flank = np.asarray(geom["eval"]["flank_mass"])
    lines = []
    A = lines.append

    A("=" * 78)
    A("FOCUS / BLOCK-SPARSE ATTENTION / MECHANISM BREAKDOWN")
    A(f"N={geom['eval']['n_seqs']} held-out test windows; accuracy = Pearson r vs measured tracks")
    A("=" * 78)

    A("\n[1] FOCUS  (entropy ceiling ln(1536) = 7.337 nats; the transformer attends over 1,536")
    A("    positions -- the crop to 896 happens AFTER it)")
    A(f"  mean focus 1-H/lnN : {focus.mean():.3f}")
    A(f"  mean effective span: {span.mean():.0f} of {TX_POSITIONS} keys "
      f"({100 * span.mean() / TX_POSITIONS:.0f}% of context)")
    A(f"  mean attn distance : {dkb.mean():.1f} kb")
    A(f"  mass outside the scored 896-bin crop: {100 * flank.mean():.1f}%")
    li, hi = np.unravel_index(focus.argmax(), focus.shape)
    A(f"  most focused head  : L{li}H{hi}  span {span[li, hi]:.0f} keys, focus {focus[li, hi]:.3f}")
    li, hi = np.unravel_index(focus.argmin(), focus.shape)
    A(f"  most diffuse head  : L{li}H{hi}  span {span[li, hi]:.0f} keys, focus {focus[li, hi]:.3f}")
    A("  by layer:")
    A("    layer " + " ".join(f"{i:6d}" for i in range(L)))
    A("    span  " + " ".join(f"{s:6.0f}" for s in span.mean(1)))
    A("    focus " + " ".join(f"{f:6.2f}" for f in focus.mean(1)))
    A("    dist  " + " ".join(f"{d:6.1f}" for d in dkb.mean(1)) + "   (kb)")
    A(f"  Spearman(per-key attention mass, target signal) = "
      f"{geom['eval']['signal_spearman_mean']:+.3f}  "
      f"(shuffled control {np.mean(geom['eval']['signal_spearman_shuffled']):+.3f})")

    A("\n[2] BLOCK-SPARSE ATTENTION  (masking the MAP, not the weights)")
    b = block["baseline"]["overall"]
    A(f"  baseline (dense attention): r = {b:.4f}")
    for arm, title in (("topk", "top-k per query  [data-dependent]"),
                       ("band", "uniform band     [structural]"),
                       ("adaptive", "focus-adaptive band [per-layer, from measured span]"),
                       ("blocks_signal", "signal-aligned blocks [ORACLE -- uses labels]"),
                       ("blocks_random", "random blocks    [control]")):
        if not block["arms"].get(arm):
            continue
        A(f"  {title}")
        for p in sorted(block["arms"][arm], key=lambda d: d["density"]):
            A(f"    {p['label']:34s} density={p['density'] * 100:5.1f}%  "
              f"r={p['overall']:.4f}  drop={b - p['overall']:+.4f}")

    A("\n[3] MECHANISM BREAKDOWN")
    brk = abl["breakdown"]
    imp = np.asarray(abl["head_importance"])
    mlp = np.asarray(abl["mlp_importance"])
    A(f"  params : MLP {brk['mlp_params'] / 1e6:.1f}M  attention {brk['attn_params'] / 1e6:.1f}M"
      f"   ({brk['mlp_attn_param_ratio']:.2f}:1)")
    A(f"  GFLOP/layer at n={brk['n_positions']}: MLP {brk['mlp_gflops']:.1f}  "
      f"attention {brk['attn_gflops']:.1f}  ({brk['mlp_attn_flop_ratio']:.2f}:1)")
    A(f"    attention = {brk['attn_proj_gflops']:.1f} projections + "
      f"{brk['attn_quadratic_gflops']:.1f} quadratic")
    A(f"    the quadratic part -- all a block-sparse map can remove -- is "
      f"{100 * brk['quadratic_frac_of_attn']:.0f}% of attention, "
      f"{100 * brk['quadratic_frac_of_layer']:.0f}% of the layer")
    A(f"  single-head ablation: mean drop {imp.mean():+.5f}, max {imp.max():+.5f} "
      f"(L{np.unravel_index(imp.argmax(), imp.shape)[0]}"
      f"H{np.unravel_index(imp.argmax(), imp.shape)[1]})")
    A(f"  MLP-block ablation  : mean drop {mlp.mean():+.5f}, max {mlp.max():+.5f} (L{mlp.argmax()})")
    A(f"  Spearman(head focus, head importance) = "
      f"{spearman(np.asarray(geom['eval']['focus']).ravel(), imp.ravel()):+.3f}")
    A("  head importance by layer (sum over its 8 heads) vs MLP block:")
    A("    layer " + " ".join(f"{i:7d}" for i in range(L)))
    A("    attn  " + " ".join(f"{v:+7.4f}" for v in imp.sum(1)))
    A("    mlp   " + " ".join(f"{v:+7.4f}" for v in mlp))

    path = os.path.join(outdir, "summary.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    log(f"wrote {path}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Serialization
# --------------------------------------------------------------------------------------
def save_json(obj: dict, outdir: str, fname: str):
    os.makedirs(outdir, exist_ok=True)

    def enc(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))

    path = os.path.join(outdir, fname)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=enc)
    log(f"wrote {path}")
    return path
