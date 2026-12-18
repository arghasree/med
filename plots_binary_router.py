#!/usr/bin/env python
"""Figures for binary_router.py. Reads what that script wrote and refits
nothing. Runs nothing, submits nothing.

Every figure covers all four variants present in the run (A hard/no-emb,
B hard/emb, C soft/no-emb, D soft/emb); colour follows the variant in that
fixed order, references are neutral ink.

Headline
  br_mae_ladder       every system's test MAE, mean ± sd over folds
  br_ablation         2x2 grid (target x embeddings) of tournament MAE, and
                      the four contrasts of Section 6 (C-A, D-B, B-A, D-C) as
                      per-fold MAE differences
  br_paired           per-fold MAE of base / best fixed head / logit_x router
                      / A-D / oracle, one line per fold
Training
  br_dynamics         train BCE, inner-val pairwise accuracy, inner-val
                      tournament MAE, inner-val antisymmetry per epoch
Is the pairwise model right?
  br_calibration      reliability of p_ij against the observed 1[L_i < L_j],
                      with ECE; histogram of p_ij
  br_acc_vs_gap       pairwise accuracy and the probability given to the
                      better head, by |L_i - L_j| (the near-tie question the
                      soft target is about)
  br_antisymmetry     p_ji against p_ij: positional bias shows as distance
                      from the line p_ji = 1 - p_ij
  br_pair_heatmap     mean p_ij per ordered head pair, next to the empirical
                      win rate of H_i over H_j
Does the tournament pick the right head?
  br_selection        selected head vs oracle head (row-normalised), with the
                      logit_scores_x router as reference
  br_regret           ECDF of L_selected - L_oracle (days) per router
  br_order            order sensitivity: tournament vs reversed tournament vs
                      round-robin, disagreement rate and MAE
  br_pred_vs_true     tournament prediction against true GA
  br_ga_by_selected   true GA of the test rows sent to each head
Representation
  br_embeddings       cosine similarity of the learned e_k (B, D)
  br_soft_target      q(dL) for the run's T and neighbours, against the
                      distribution of dL on the training pairs
Across runs (pass several --dirs, e.g. a temperature sweep)
  br_temperature      tournament MAE and pairwise accuracy against T

Heads are ranked within each fold by mean training prediction (head 0 = the
lowest-GA head), so pooling "head k" across folds pools the k-th ranked head.

  python plots_binary_router.py --dirs results/binary_router --theme both
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgba
from matplotlib.patches import Patch
from scipy.special import expit

import viz_style as vs

VARIANTS = ("A", "B", "C", "D")
LABEL = {"A": "A  hard, no emb", "B": "B  hard, emb",
         "C": "C  soft, no emb", "D": "D  soft, emb"}
FIGS = {}


def fig(name):
    def deco(fn):
        FIGS[name] = fn
        return fn
    return deco


def vcolor(t, v):
    """Variant -> fixed palette slot; logistic router secondary; the rest
    muted. Accepts a bare variant or a system name."""
    for i, key in enumerate(VARIANTS):
        if v == key or v.startswith(f"router_{key}_"):
            return t["series"][i]
    if v.startswith("wta_routed"):
        return t["secondary"]
    return t["muted"]


def hcolor(t, h):
    return t["series"][h % len(t["series"])]


def load(d):
    out = {}
    for n in ("systems", "systems_summary", "training_dynamics",
              "test_predictions", "test_pairs", "router_diagnostics",
              "references", "train_losses", "embeddings", "fold_summary"):
        p = d / f"{n}.csv"
        out[n] = pd.read_csv(p) if p.exists() else None
    cfg = d / "config.json"
    out["config"] = json.loads(cfg.read_text()) if cfg.exists() else {}
    return out


def tag(D):
    c = D["config"]
    return (f"K = {c.get('heads', '?')}, T = {c.get('temperature', '?')} d, "
            f"emb dim {c.get('emb_dim', '?')}, router "
            f"{c.get('router_hidden', '?')}x{c.get('router_depth', '?')}, "
            f"select {c.get('select', '?')}, "
            f"flip {'off' if c.get('no_flip') else 'on'}")


def finish(fig_, t, title, sub, out, name, table=None):
    fig_.tight_layout(rect=(0, 0, 1, 0.88))
    fig_.text(0.008, 0.99, title, ha="left", va="top", fontsize=12,
              fontweight="semibold")
    fig_.text(0.008, 0.935, sub, ha="left", va="top", fontsize=8.8,
              color=t["muted"], wrap=True)
    vs.save(fig_, out, name, table=table)


def present(D, key="test_predictions"):
    p = D[key]
    return [v for v in VARIANTS if p is not None and (p["variant"] == v).any()]


def n_heads(D):
    return int(D["config"].get("heads", 4))


def diverging(t):
    """Two poles + neutral midpoint: p < 0.5 -> j preferred, > 0.5 -> i."""
    return LinearSegmentedColormap.from_list(
        "div", [t["series"][1], t["grid"], t["series"][0]])


def annotate_cells(ax, A, t, fmt="{:.2f}", lo=0.0, hi=1.0, dark_mid=False):
    for (r, c), val in np.ndenumerate(A):
        if not np.isfinite(val):
            continue
        u = (val - lo) / (hi - lo) if hi > lo else 0.5
        strong = abs(u - 0.5) > 0.3 if dark_mid else u > 0.55
        ax.text(c, r, fmt.format(val), ha="center", va="center", fontsize=8,
                color="#ffffff" if strong else t["primary"])


# ------------------------------------------------------------ ladder --
@fig("mae_ladder")
def f_ladder(D, t, out, a):
    s = D["systems"]
    if s is None:
        return
    g = s.groupby("system")["mae"].agg(["mean", "std", "size"]).sort_values(
        "mean")
    fig_, ax = plt.subplots(figsize=(9, 0.34 * len(g) + 1.8))
    y = np.arange(len(g))
    cols = [to_rgba(vcolor(t, nm), 0.5 if nm.endswith("_roundrobin") else 1)
            for nm in g.index]
    ax.barh(y, g["mean"], xerr=g["std"], height=0.7, color=cols,
            error_kw={"ecolor": t["muted"], "lw": 0.9})
    for yi, m in zip(y, g["mean"]):
        ax.text(m + 0.3, yi, f"{m:.1f}", va="center", fontsize=7.5,
                color=t["secondary"])
    ax.set_yticks(y)
    ax.set_yticklabels(g.index, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("test MAE (days), mean ± sd over folds")
    for v in VARIANTS:
        ax.barh([], [], color=vcolor(t, v), label=LABEL[v])
    ax.barh([], [], color=t["secondary"], label="logistic router (reference)")
    ax.barh([], [], color=t["muted"], label="other reference")
    ax.legend(fontsize=8, loc="lower right")
    finish(fig_, t, "Test MAE: pairwise routers vs references",
           f"{tag(D)}.  *_tournament = Algorithm 2 (the system); "
           "*_roundrobin (faded) = order-free diagnostic. wta_oracle picks "
           "the head nearest the true GA -- a ceiling, not a system.",
           out, "br_mae_ladder", g.reset_index())


# ---------------------------------------------------------- ablation --
@fig("ablation")
def f_ablation(D, t, out, a):
    s = D["systems"]
    if s is None:
        return
    w = s[s["system"].str.match(r"^router_[ABCD]_tournament$")].pivot(
        index="fold", columns="system", values="mae")
    w.columns = [c.split("_")[1] for c in w.columns]
    if w.empty:
        return
    fig_, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.5, 4.4),
                                    gridspec_kw={"width_ratios": [1, 1.7]})
    grid = np.full((2, 2), np.nan)
    sd = np.full((2, 2), np.nan)
    for v, (r, c) in zip(VARIANTS, ((0, 0), (0, 1), (1, 0), (1, 1))):
        if v in w:
            grid[r, c], sd[r, c] = w[v].mean(), w[v].std()
    lo, hi = np.nanmin(grid), np.nanmax(grid)
    ax0.imshow(grid, cmap=vs.CMAP_SEQ, vmin=lo - 0.5, vmax=hi + 0.5)
    for (r, c), m in np.ndenumerate(grid):
        if np.isfinite(m):
            v = VARIANTS[2 * r + c]
            strong = (m - lo + 0.5) / (hi - lo + 1.0) > 0.55
            ax0.text(c, r, f"{v}\n{m:.2f}\n± {sd[r, c]:.2f}", ha="center",
                     va="center", fontsize=9,
                     color="#ffffff" if strong else t["primary"])
    ax0.set_xticks([0, 1])
    ax0.set_xticklabels(["no head\nembedding", "head\nembedding"])
    ax0.set_yticks([0, 1])
    ax0.set_yticklabels(["hard 0/1", "soft q"])
    ax0.grid(False)
    ax0.set_title("tournament MAE (d), mean ± sd", fontsize=10)

    contrasts = (("C", "A", "C − A\nsoft vs hard\n(no emb)"),
                 ("D", "B", "D − B\nsoft vs hard\n(emb)"),
                 ("B", "A", "B − A\nemb vs none\n(hard)"),
                 ("D", "C", "D − C\nemb vs none\n(soft)"))
    rows, xi = [], 0
    labels = []
    for p, q, lab in contrasts:
        if p not in w or q not in w:
            continue
        d = (w[p] - w[q]).dropna()
        jit = np.random.default_rng(xi).uniform(-0.1, 0.1, len(d))
        ax1.scatter(xi + jit, d, s=26, color=t["muted"], zorder=3)
        ax1.errorbar(xi + 0.25, d.mean(), yerr=d.std(), fmt="o", ms=8,
                     color=vcolor(t, p), ecolor=t["muted"], elinewidth=1,
                     mec=t["surface"], mew=2, zorder=4)
        ax1.text(xi + 0.36, d.mean(), f"{d.mean():+.2f}\n"
                 f"{int((d < 0).sum())}/{len(d)} folds < 0", fontsize=7.5,
                 va="center", color=t["secondary"])
        rows += [{"contrast": f"{p}-{q}", "fold": f, "delta_mae": x}
                 for f, x in d.items()]
        labels.append(lab)
        xi += 1
    ax1.axhline(0, color=t["primary"], lw=0.9)
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_xlim(-0.5, len(labels) - 0.2)
    ax1.set_ylabel("Δ test MAE (days); < 0 = first is better")
    ax1.set_title("the four ablation contrasts, per fold", fontsize=10)
    finish(fig_, t, "Ablation: soft vs hard targets, with and without head "
                    "embeddings",
           f"{tag(D)}.  Grey dots = folds; coloured dot = mean ± sd, coloured "
           "by the first variant of the contrast.", out, "br_ablation",
           pd.DataFrame(rows))


# ------------------------------------------------------------ paired --
@fig("paired")
def f_paired(D, t, out, a):
    s = D["systems"]
    if s is None:
        return
    cols = (["base", "best_fixed_head", "wta_routed_logit_scores_x"]
            + [f"router_{v}_tournament" for v in VARIANTS] + ["wta_oracle"])
    cols = [c for c in cols if (s["system"] == c).any()]
    w = s.pivot(index="fold", columns="system", values="mae")[cols]
    fig_, ax = plt.subplots(figsize=(1.3 * len(cols) + 2, 4.6))
    x = np.arange(len(cols))
    for fo, r in w.iterrows():
        ax.plot(x, r.to_numpy(), color=t["muted"], lw=1.1, alpha=0.8,
                marker="o", ms=5)
        ax.text(x[-1] + 0.08, r.iloc[-1], f"f{fo}", fontsize=7.5,
                va="center", color=t["muted"])
    m = w.mean()
    ax.scatter(x, m, s=70, zorder=5, color=[vcolor(t, c) for c in cols],
               edgecolors=t["surface"], linewidths=2)
    for xi, v in zip(x, m):
        ax.text(xi, v, f"  {v:.1f}", fontsize=8, va="center",
                color=t["primary"])
    short = {"wta_routed_logit_scores_x": "logit_x\nrouter",
             "best_fixed_head": "best\nfixed head",
             "wta_oracle": "oracle\n(ceiling)"}
    ax.set_xticks(x)
    ax.set_xticklabels([short.get(c, c.replace("router_", "")
                                  .replace("_tournament", "\ntournament"))
                        for c in cols], fontsize=8.5)
    ax.set_ylabel("test MAE (days)")
    finish(fig_, t, "Per fold: pairwise routers against the references",
           f"{tag(D)}.  Grey lines join one fold's systems; large dots are "
           "the fold means.", out, "br_paired", w.reset_index())


# ---------------------------------------------------------- dynamics --
@fig("dynamics")
def f_dynamics(D, t, out, a):
    dy = D["training_dynamics"]
    if dy is None:
        return
    vs_ = present(D, "training_dynamics")
    rows = [("train_loss", "train BCE\n(own target)"),
            ("val_pair_acc", "inner-val\npairwise accuracy"),
            ("val_tournament_mae", "inner-val\ntournament MAE (d)"),
            ("val_antisym", "inner-val\n|p_ij + p_ji − 1|")]
    fig_, axes = plt.subplots(len(rows), len(vs_),
                              figsize=(3.3 * len(vs_) + 1, 2.2 * len(rows) + 1),
                              sharex=True, sharey="row", squeeze=False)
    dg = D["router_diagnostics"]
    for c, v in enumerate(vs_):
        g0 = dy[dy["variant"] == v]
        for r, (col, lab) in enumerate(rows):
            ax = axes[r, c]
            for fo, g in g0.groupby("fold"):
                ax.plot(g["epoch"], g[col], lw=1.1, alpha=0.7,
                        color=vcolor(t, v))
                if dg is not None:
                    be = dg[(dg["variant"] == v) & (dg["fold"] == fo)]
                    if len(be):
                        e = int(be["best_epoch"].iloc[0])
                        yv = g.loc[g["epoch"] == e, col]
                        if len(yv):
                            ax.scatter([e], yv, s=18, color=t["primary"],
                                       zorder=4)
            if r == 0:
                ax.set_title(LABEL[v], fontsize=10)
            if c == 0:
                ax.set_ylabel(lab, fontsize=8.5)
        axes[-1, c].set_xlabel("epoch")
    finish(fig_, t, "Router training dynamics per variant",
           f"{tag(D)}.  One line per fold; black dot = the checkpointed "
           "epoch. Train BCE is against each variant's own target, so it "
           "is not comparable between hard (A, B) and soft (C, D).",
           out, "br_dynamics")


# ------------------------------------------------------- calibration --
@fig("calibration")
def f_calib(D, t, out, a):
    pr = D["test_pairs"]
    if pr is None:
        return
    vs_ = present(D, "test_pairs")
    edges = np.linspace(0, 1, 11)
    fig_, (ax0, ax1) = plt.subplots(2, 1, figsize=(6.4, 7.2), sharex=True,
                                    gridspec_kw={"height_ratios": [2.2, 1]})
    ax0.plot([0, 1], [0, 1], color=t["muted"], lw=0.9)
    rows = []
    for v in vs_:
        g = pr[(pr["variant"] == v) & (pr["L_i_days"] != pr["L_j_days"])]
        p = g["p_ij"].to_numpy()
        o = (g["L_i_days"] < g["L_j_days"]).to_numpy(float)
        b = np.clip(np.digitize(p, edges) - 1, 0, len(edges) - 2)
        conf, freq, cnt = [], [], []
        for k in range(len(edges) - 1):
            m = b == k
            conf.append(p[m].mean() if m.any() else np.nan)
            freq.append(o[m].mean() if m.any() else np.nan)
            cnt.append(int(m.sum()))
        conf, freq, cnt = map(np.asarray, (conf, freq, cnt))
        ok = cnt > 0
        ece = float(np.sum(cnt[ok] / cnt.sum() * np.abs(freq[ok] - conf[ok])))
        ax0.plot(conf[ok], freq[ok], marker="o", ms=5, color=vcolor(t, v),
                 label=f"{LABEL[v]}  (ECE {ece:.3f})")
        ax1.hist(p, bins=edges, histtype="step", lw=1.6, color=vcolor(t, v))
        rows += [{"variant": v, "bin_lo": edges[k], "bin_hi": edges[k + 1],
                  "mean_p": conf[k], "frac_i_better": freq[k], "n": cnt[k],
                  "ece": ece} for k in range(len(edges) - 1)]
    ax0.set_ylabel("observed fraction with L_i < L_j")
    ax0.legend(fontsize=8, loc="upper left")
    ax1.set_xlabel("router p_ij (test, all ordered pairs, folds pooled)")
    ax1.set_ylabel("pairs")
    finish(fig_, t, "Calibration of the pairwise preference",
           f"{tag(D)}.  On the identity line p_ij means what it says. Hard "
           "targets (A, B) are expected to push p toward 0 and 1; soft "
           "targets (C, D) to keep near-ties near 0.5.", out,
           "br_calibration", pd.DataFrame(rows))


# ------------------------------------------------------- acc vs gap --
@fig("acc_vs_gap")
def f_gap(D, t, out, a):
    pr = D["test_pairs"]
    if pr is None:
        return
    T = float(D["config"].get("temperature", 5.0))
    vs_ = present(D, "test_pairs")
    edges = np.array([0, 1, 2, 5, 10, 20, 40, np.inf])
    labs = [f"{edges[k]:g}–{edges[k + 1]:g}" if np.isfinite(edges[k + 1])
            else f"≥{edges[k]:g}" for k in range(len(edges) - 1)]
    fig_, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4.3), sharex=True)
    x = np.arange(len(labs))
    rows = []
    q_ref = None
    for v in vs_:
        g = pr[(pr["variant"] == v) & (pr["i"] < pr["j"])
               & (pr["L_i_days"] != pr["L_j_days"])]
        gap = (g["L_i_days"] - g["L_j_days"]).abs().to_numpy()
        ib = (g["L_i_days"] < g["L_j_days"]).to_numpy()
        p = g["p_ij"].to_numpy()
        p_best = np.where(ib, p, 1 - p)       # prob. given to the better head
        b = np.digitize(gap, edges) - 1
        accs, pb, cnt = [], [], []
        for k in range(len(labs)):
            m = b == k
            cnt.append(int(m.sum()))
            accs.append(np.mean(p_best[m] > 0.5) if m.any() else np.nan)
            pb.append(p_best[m].mean() if m.any() else np.nan)
            rows.append({"variant": v, "gap_bin_days": labs[k], "n": cnt[-1],
                         "pair_acc": accs[-1], "mean_p_better": pb[-1]})
        ax0.plot(x, accs, marker="o", ms=6, color=vcolor(t, v), label=LABEL[v])
        ax1.plot(x, pb, marker="o", ms=6, color=vcolor(t, v))
        if q_ref is None:
            q_ref = [expit(gap[b == k] / T).mean() if (b == k).any()
                     else np.nan for k in range(len(labs))]
            for xi, n in zip(x, cnt):
                ax0.text(xi, 0.02, f"n={n}", ha="center", fontsize=7,
                         color=t["muted"], transform=ax0.get_xaxis_transform())
    ax1.plot(x, q_ref, color=t["primary"], lw=1.2, ls="--",
             label=f"soft target σ(|ΔL| / {T:g})")
    for ax in (ax0, ax1):
        ax.axhline(0.5, color=t["muted"], lw=0.9, ls=":")
        ax.set_xticks(x)
        ax.set_xticklabels(labs, fontsize=8)
        ax.set_xlabel("|L_i − L_j| (days), test pairs")
    ax0.set_ylabel("pairwise accuracy")
    ax1.set_ylabel("mean probability given to the better head")
    ax0.legend(fontsize=8, loc="lower right")
    ax1.legend(fontsize=8, loc="lower right")
    ax0.set_title("is the better head identified?", fontsize=10)
    ax1.set_title("how confident is the router about it?", fontsize=10)
    finish(fig_, t, "Pairwise decisions by how far apart the two heads are",
           f"{tag(D)}.  Unordered test pairs, folds pooled, exact ties "
           "dropped. Left of the axis are near-ties, where a soft target asks "
           "for ~0.5 and a hard target still asks for 0 or 1.", out,
           "br_acc_vs_gap", pd.DataFrame(rows))


# ------------------------------------------------------ antisymmetry --
@fig("antisymmetry")
def f_antisym(D, t, out, a):
    pr = D["test_pairs"]
    if pr is None:
        return
    vs_ = present(D, "test_pairs")
    fig_, axes = plt.subplots(1, len(vs_), figsize=(3.4 * len(vs_) + 0.6, 3.8),
                              sharex=True, sharey=True, squeeze=False)
    rows = []
    for ax, v in zip(axes[0], vs_):
        g = pr[(pr["variant"] == v) & (pr["i"] < pr["j"])]
        err = (g["p_ij"] + g["p_ji"] - 1).abs()
        ax.plot([0, 1], [1, 0], color=t["muted"], lw=0.9)
        ax.scatter(g["p_ij"], g["p_ji"], s=9, alpha=0.4, color=vcolor(t, v),
                   linewidths=0)
        ax.set_title(f"{LABEL[v]}\nmean |p_ij + p_ji − 1| = {err.mean():.3f}",
                     fontsize=9.5)
        ax.set_xlabel("p_ij  (H_i presented first)")
        rows.append({"variant": v, "mean_abs_err": err.mean(),
                     "p95_abs_err": err.quantile(0.95),
                     "mean_signed_first_bias": float(
                         (g["p_ij"] + g["p_ji"] - 1).mean())})
    axes[0, 0].set_ylabel("p_ji  (same pair, reversed)")
    finish(fig_, t, "Positional bias: does reversing the pair reverse the "
                    "answer?",
           f"{tag(D)}.  Test rows, unordered pairs, folds pooled. On the grey "
           "line the router is order-consistent; above it, it favours "
           "whichever head is presented first.", out, "br_antisymmetry",
           pd.DataFrame(rows))


# ------------------------------------------------------ pair heatmap --
@fig("pair_heatmap")
def f_pair_heat(D, t, out, a):
    pr = D["test_pairs"]
    if pr is None:
        return
    vs_ = present(D, "test_pairs")
    K = n_heads(D)
    g0 = pr[pr["variant"] == vs_[0]]
    emp = np.full((K, K), np.nan)
    for (i, j), g in g0.groupby(["i", "j"]):
        emp[i, j] = (g["L_i_days"] < g["L_j_days"]).mean()
    mats = [("empirical\nP(L_i < L_j)", emp)]
    for v in vs_:
        M = np.full((K, K), np.nan)
        for (i, j), g in pr[pr["variant"] == v].groupby(["i", "j"]):
            M[i, j] = g["p_ij"].mean()
        mats.append((f"{LABEL[v]}\nmean p_ij", M))
    cm = diverging(t)
    fig_, axes = plt.subplots(1, len(mats), figsize=(2.9 * len(mats) + 1, 3.6),
                              squeeze=False)
    rows = []
    for ax, (nm, M) in zip(axes[0], mats):
        im = ax.imshow(M, cmap=cm, vmin=0, vmax=1)
        annotate_cells(ax, M, t, dark_mid=True)
        ax.set_xticks(range(K))
        ax.set_xticklabels([f"h{h}" for h in range(K)])
        ax.set_yticks(range(K))
        ax.set_yticklabels([f"h{h}" for h in range(K)])
        ax.set_xlabel("j (second)")
        ax.grid(False)
        ax.set_title(nm, fontsize=9.5)
        rows += [{"panel": nm.replace("\n", " "), "i": i, "j": j,
                  "value": M[i, j]} for i in range(K) for j in range(K)
                 if i != j]
    axes[0, 0].set_ylabel("i (first)")
    fig_.colorbar(im, ax=axes[0].tolist(), fraction=0.02, pad=0.02,
                  label="> 0.5: H_i preferred")
    finish(fig_, t, "Average pairwise preference per head pair (test)",
           f"{tag(D)}.  Folds pooled; heads ranked by mean training "
           "prediction. A good router reproduces the empirical panel; cell "
           "(i, j) and (j, i) should sum to 1.", out, "br_pair_heatmap",
           pd.DataFrame(rows))


# --------------------------------------------------------- selection --
@fig("selection")
def f_selection(D, t, out, a):
    p, ref = D["test_predictions"], D["references"]
    if p is None:
        return
    K = n_heads(D)
    panels = []
    if ref is not None and "logit_scores_x_head" in ref:
        panels.append(("logit_scores_x\n(reference)",
                       ref["oracle_head"].to_numpy(),
                       ref["logit_scores_x_head"].to_numpy()))
    for v in present(D):
        g = p[p["variant"] == v]
        panels.append((LABEL[v], g["oracle_head"].to_numpy(),
                       g["sel_tournament"].to_numpy()))
    fig_, axes = plt.subplots(1, len(panels),
                              figsize=(2.9 * len(panels) + 0.8, 3.6),
                              squeeze=False)
    rows = []
    for ax, (nm, o, s) in zip(axes[0], panels):
        C = np.zeros((K, K))
        np.add.at(C, (o, s), 1)
        R = C / np.clip(C.sum(1, keepdims=True), 1, None)
        ax.imshow(R, cmap=vs.CMAP_SEQ, vmin=0, vmax=1)
        for (r, c), n in np.ndenumerate(C):
            ax.text(c, r, f"{int(n)}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if R[r, c] > 0.55 else t["primary"])
        ax.set_xticks(range(K))
        ax.set_xticklabels([f"h{h}" for h in range(K)])
        ax.set_yticks(range(K))
        ax.set_yticklabels([f"h{h}" for h in range(K)])
        ax.set_xlabel("selected head")
        ax.grid(False)
        ax.set_title(f"{nm}\ntop-1 = oracle: {np.mean(o == s):.2f}",
                     fontsize=9.5)
        rows += [{"router": nm.replace("\n", " "), "oracle_head": r,
                  "selected_head": c, "n": int(C[r, c])}
                 for r in range(K) for c in range(K)]
    axes[0, 0].set_ylabel("oracle head (nearest true GA)")
    finish(fig_, t, "Which head is selected vs which head was best",
           f"{tag(D)}.  Test rows, folds pooled. Counts; shading is the "
           "row-normalised rate. A diagonal is a router that recovers the "
           "oracle; a single column is a router that always names one head.",
           out, "br_selection", pd.DataFrame(rows))


# ------------------------------------------------------------ regret --
@fig("regret")
def f_regret(D, t, out, a):
    p, ref = D["test_predictions"], D["references"]
    if p is None:
        return
    K = n_heads(D)
    curves = []
    if ref is not None:
        L = ref[[f"L_h{h}_days" for h in range(K)]].to_numpy()
        rr = np.arange(len(ref))
        for col, nm in (("best_fixed_head", "best fixed head"),
                        ("logit_scores_head", "logit_scores"),
                        ("logit_scores_x_head", "logit_scores_x")):
            if col in ref:
                sel = ref[col].to_numpy(int)
                curves.append((nm, L[rr, sel] - L.min(1),
                               t["secondary"] if "logit" in nm
                               else t["muted"],
                               ":" if nm == "logit_scores" else "--"))
    for v in present(D):
        curves.append((LABEL[v], p.loc[p["variant"] == v, "regret_days"]
                       .to_numpy(), vcolor(t, v), "-"))
    fig_, ax = plt.subplots(figsize=(7.4, 4.4))
    rows = []
    for nm, r, c, ls in curves:
        r = np.sort(r)
        ax.step(r, np.arange(1, len(r) + 1) / len(r), where="post", color=c,
                ls=ls, lw=1.8,
                label=f"{nm}  (mean {r.mean():.2f} d, "
                      f"{np.mean(r == 0):.0%} exact)")
        rows.append({"router": nm, "mean_regret": r.mean(),
                     "median_regret": float(np.median(r)),
                     "frac_zero": float(np.mean(r == 0)),
                     "p90_regret": float(np.quantile(r, 0.9))})
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel("regret = L_selected − L_oracle (days, symlog)")
    ax.set_ylabel("fraction of test rows ≤ x")
    ax.legend(fontsize=8, loc="lower right")
    finish(fig_, t, "Selection regret: how much worse than the best head",
           f"{tag(D)}.  Test rows, folds pooled. Higher and further left is "
           "better; the intercept at 0 is the share of rows where the router "
           "picked the oracle head.", out, "br_regret", pd.DataFrame(rows))


# ------------------------------------------------------------- order --
@fig("order")
def f_order(D, t, out, a):
    p = D["test_predictions"]
    if p is None:
        return
    vs_ = present(D)
    rows = []
    for v in vs_:
        g = p[p["variant"] == v]
        r = {"variant": v,
             "fwd_ne_reverse": float((g["sel_tournament"]
                                      != g["sel_reverse"]).mean()),
             "fwd_ne_roundrobin": float((g["sel_tournament"]
                                         != g["sel_roundrobin"]).mean())}
        for kind in ("tournament", "reverse", "roundrobin"):
            m = g.assign(e=(g[f"pred_{kind}_days"] - g["y_true_days"]).abs()) \
                .groupby("fold")["e"].mean()
            r[f"mae_{kind}"], r[f"mae_{kind}_sd"] = m.mean(), m.std()
        rows.append(r)
    tb = pd.DataFrame(rows)
    fig_, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(vs_))
    for i, (col, lab, alpha) in enumerate(
            (("fwd_ne_reverse", "vs reversed tournament", 1.0),
             ("fwd_ne_roundrobin", "vs round-robin", 0.5))):
        xs = x + (i - 0.5) * 0.38
        ax0.bar(xs, tb[col], 0.36,
                color=[to_rgba(vcolor(t, v), alpha) for v in vs_], label=lab)
        for xi, m in zip(xs, tb[col]):
            ax0.text(xi, m + 0.005, f"{m:.0%}", ha="center", fontsize=7.5,
                     color=t["secondary"])
    ax0.set_ylabel("share of test rows with a different head")
    ax0.set_title("selection changes with the comparison order", fontsize=10)
    ax0.legend(handles=[Patch(color=to_rgba(t["secondary"], al), label=lb)
                        for lb, al in (("vs reversed tournament", 1.0),
                                       ("vs round-robin", 0.5))],
               fontsize=8, loc="upper left")
    for i, (kind, alpha) in enumerate((("tournament", 1.0), ("reverse", 0.7),
                                       ("roundrobin", 0.4))):
        xs = x + (i - 1) * 0.27
        ax1.bar(xs, tb[f"mae_{kind}"], 0.25, yerr=tb[f"mae_{kind}_sd"],
                color=[to_rgba(vcolor(t, v), alpha) for v in vs_],
                error_kw={"ecolor": t["muted"], "lw": 0.8}, label=kind)
        for xi, m in zip(xs, tb[f"mae_{kind}"]):
            ax1.text(xi, m + 0.3, f"{m:.1f}", ha="center", fontsize=7,
                     color=t["secondary"])
    ax1.set_ylabel("test MAE (days), mean ± sd over folds")
    ax1.set_title("does the order cost accuracy?", fontsize=10)
    ax1.legend(handles=[Patch(color=to_rgba(t["secondary"], al), label=lb)
                        for lb, al in (("tournament", 1.0), ("reverse", 0.7),
                                       ("round-robin", 0.4))],
               fontsize=8, loc="lower left")
    for ax in (ax0, ax1):
        ax.set_xticks(x)
        ax.set_xticklabels([LABEL[v] for v in vs_], fontsize=8.5)
    finish(fig_, t, "Order sensitivity of the sequential tournament",
           f"{tag(D)}.  tournament = Algorithm 2 (H_1 first); reverse = same "
           "router, H_K first; round-robin = argmax of mean symmetrised win "
           "probability. Equal answers mean the preferences are transitive.",
           out, "br_order", tb)


# ------------------------------------------------------ pred vs true --
@fig("pred_vs_true")
def f_pvt(D, t, out, a):
    p = D["test_predictions"]
    if p is None:
        return
    vs_ = present(D)
    g0 = p[p["variant"] == vs_[0]]
    panels = [("base", g0["pred_base_days"], g0["y_true_days"],
               t["secondary"])]
    panels += [(LABEL[v], p.loc[p["variant"] == v, "pred_tournament_days"],
                p.loc[p["variant"] == v, "y_true_days"], vcolor(t, v))
               for v in vs_]
    fig_, axes = plt.subplots(1, len(panels),
                              figsize=(3.4 * len(panels) + 0.5, 3.9),
                              sharex=True, sharey=True, squeeze=False)
    lo = float(p["y_true_days"].min()) - 5
    hi = float(p["y_true_days"].max()) + 5
    for ax, (nm, pr, yt, col) in zip(axes[0], panels):
        pr, yt = pr.to_numpy(float), yt.to_numpy(float)
        pre = yt < a.tau
        ax.scatter(yt[pre], pr[pre], marker="^", s=22, color=col,
                   label="preterm")
        ax.scatter(yt[~pre], pr[~pre], marker="o", s=16, facecolors="none",
                   edgecolors=col, label="term")
        ax.plot([lo, hi], [lo, hi], color=t["muted"], lw=0.9)
        ax.axvline(a.tau, color=t["primary"], lw=0.8, ls=":")
        ax.axhline(a.tau, color=t["primary"], lw=0.8, ls=":")
        ax.set_title(f"{nm}\nMAE {np.mean(np.abs(pr - yt)):.1f} d",
                     fontsize=9.5)
        ax.set_xlabel("true GA (days)")
    axes[0, 0].set_ylabel("predicted GA (days)")
    axes[0, 0].legend(fontsize=8, loc="upper left")
    finish(fig_, t, "Tournament-selected prediction vs true GA",
           f"{tag(D)}.  All folds pooled; grey = identity, dotted = tau. "
           "Points in the off-diagonal quadrants are misclassified.",
           out, "br_pred_vs_true")


# ----------------------------------------------------- GA by selected --
@fig("ga_by_selected")
def f_ga_sel(D, t, out, a):
    p = D["test_predictions"]
    if p is None:
        return
    vs_ = present(D)
    K = n_heads(D)
    g0 = p[p["variant"] == vs_[0]]
    panels = [("oracle head\n(nearest true GA)", g0["y_true_days"],
               g0["oracle_head"])]
    panels += [(f"{LABEL[v]}\ntournament pick",
                p.loc[p["variant"] == v, "y_true_days"],
                p.loc[p["variant"] == v, "sel_tournament"]) for v in vs_]
    fig_, axes = plt.subplots(1, len(panels),
                              figsize=(1.2 * K * len(panels) + 1.5, 4.2),
                              sharey=True, squeeze=False)
    tbl = []
    for ax, (nm, y, w) in zip(axes[0], panels):
        y, w = y.to_numpy(float), w.to_numpy(int)
        hs = [h for h in range(K) if (w == h).any()]
        data = [y[w == h] for h in hs]
        if hs:
            bp = ax.boxplot(data, positions=hs, widths=0.6, patch_artist=True,
                            medianprops={"color": t["primary"],
                                         "linewidth": 1.4})
            for b, h in zip(bp["boxes"], hs):
                b.set_facecolor(hcolor(t, h)); b.set_alpha(0.7)
                b.set_edgecolor(t["surface"]); b.set_linewidth(0.9)
        for v_, h in zip(data, hs):
            ax.scatter(h + np.random.default_rng(h).uniform(-0.12, 0.12,
                                                            len(v_)),
                       v_, s=12, color=t["secondary"], alpha=0.5, zorder=3)
            ax.text(h, v_.max(), f"n={len(v_)}", ha="center", va="bottom",
                    fontsize=8, color=t["secondary"])
        for h in range(K):
            v_ = y[w == h]
            tbl.append({"panel": nm.replace("\n", " "), "head": h,
                        "n": len(v_),
                        "ga_median": np.median(v_) if len(v_) else np.nan})
        ax.axhline(a.tau, color=t["primary"], lw=1.2, ls=":")
        ax.set_xlim(-0.6, K - 0.4)
        ax.set_xticks(range(K))
        ax.set_xticklabels([f"h{h}" for h in range(K)], fontsize=8.5)
        ax.set_title(nm, fontsize=9.5)
    axes[0, 0].set_ylabel("true GA (days)")
    finish(fig_, t, "True GA of the test rows each head receives",
           f"{tag(D)}.  All folds pooled; dotted = tau. A router that has "
           "learned the oracle's assignment reproduces the first panel.",
           out, "br_ga_by_selected", pd.DataFrame(tbl))


# -------------------------------------------------------- embeddings --
@fig("embeddings")
def f_emb(D, t, out, a):
    e = D["embeddings"]
    if e is None or e.empty:
        print("  skipped embeddings: no embedding variant in this run")
        return
    K = n_heads(D)
    vs_ = [v for v in VARIANTS if (e["variant"] == v).any()]
    ecols = [c for c in e.columns if c.startswith("e") and c[1:].isdigit()]
    fig_, axes = plt.subplots(1, len(vs_), figsize=(3.6 * len(vs_) + 1, 3.6),
                              squeeze=False)
    rows = []
    for ax, v in zip(axes[0], vs_):
        Cs = []
        for _, g in e[e["variant"] == v].groupby("fold"):
            E = g.sort_values("head")[ecols].to_numpy()
            En = E / np.clip(np.linalg.norm(E, axis=1, keepdims=True), 1e-12,
                             None)
            Cs.append(En @ En.T)
        C = np.mean(Cs, 0)
        ax.imshow(C, cmap=diverging(t), vmin=-1, vmax=1)
        annotate_cells(ax, C, t, lo=-1, hi=1, dark_mid=True)
        ax.set_xticks(range(K))
        ax.set_xticklabels([f"e{h}" for h in range(K)])
        ax.set_yticks(range(K))
        ax.set_yticklabels([f"e{h}" for h in range(K)])
        ax.grid(False)
        ax.set_title(f"{LABEL[v]}  ({len(Cs)} folds)", fontsize=9.5)
        rows += [{"variant": v, "head_a": i, "head_b": j, "cos": C[i, j]}
                 for i in range(K) for j in range(K)]
    finish(fig_, t, "Learned head-identity embeddings: cosine similarity",
           f"{tag(D)}.  Mean over folds. Embeddings start random, so "
           "similarity near 0 can mean 'unused' as well as 'distinct'. Read "
           "with br_ablation (B − A, D − C).", out, "br_embeddings",
           pd.DataFrame(rows))


# ------------------------------------------------------- soft target --
@fig("soft_target")
def f_soft(D, t, out, a):
    tl = D["train_losses"]
    T = float(D["config"].get("temperature", 5.0))
    K = n_heads(D)
    fig_, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4.0))
    dl = np.linspace(-4 * max(T, 1), 4 * max(T, 1), 400)
    ax0.step(dl, (dl > 0).astype(float), where="mid", color=t["muted"],
             lw=1.6, label="hard 1[L_i < L_j]")
    for k, (Tk, ls) in enumerate(((T / 2, ":"), (T, "-"), (2 * T, "--"))):
        ax0.plot(dl, expit(dl / Tk), color=t["series"][2], ls=ls,
                 lw=2.2 if Tk == T else 1.3, label=f"soft, T = {Tk:g} d"
                 + ("  (this run)" if Tk == T else ""))
    ax0.set_xlabel("L_j − L_i (days)  (> 0: H_i better)")
    ax0.set_ylabel("target q_ij")
    ax0.legend(fontsize=8, loc="upper left")
    ax0.set_title("target as a function of the loss gap", fontsize=10)
    rows = []
    if tl is not None:
        L = tl[[f"L_h{h}_days" for h in range(K)]].to_numpy()
        i, j = np.triu_indices(K, 1)
        gap = (L[:, j] - L[:, i]).reshape(-1)
        ag = np.abs(gap)
        lim = np.quantile(ag, 0.98)
        ax1.hist(gap[np.abs(gap) <= lim], bins=60, color=t["series"][0],
                 alpha=0.85)
        ax1.axvspan(-T, T, color=t["series"][2], alpha=0.15, lw=0)
        frac = float(np.mean(ag < T))
        ax1.text(0.02, 0.95, f"{frac:.0%} of training pairs have |ΔL| < T"
                 f"\n(soft target in [{expit(-1):.2f}, {expit(1):.2f}])",
                 transform=ax1.transAxes, va="top", fontsize=8.5,
                 color=t["secondary"])
        ax1.set_xlabel("L_j − L_i (days), training pairs i < j, folds pooled")
        ax1.set_ylabel("pairs")
        ax1.set_title("how often the two heads are near-tied", fontsize=10)
        rows = [{"quantile": q, "abs_gap_days": float(np.quantile(ag, q))}
                for q in (0.1, 0.25, 0.5, 0.75, 0.9)]
        rows.append({"quantile": "frac_below_T", "abs_gap_days": frac})
    finish(fig_, t, "What the soft target encodes",
           f"{tag(D)}.  The shaded band on the right is where the soft "
           "target is between 0.27 and 0.73; outside it soft and hard "
           "targets nearly agree.", out, "br_soft_target", pd.DataFrame(rows))


# ------------------------------------------------------- temperature --
@fig("temperature")
def f_temp(D, t, out, a):
    if len(a.all_data) < 2:
        print("  skipped temperature: pass more than one --dirs")
        return
    rows = []
    for d, Dd in a.all_data:
        s, dg = Dd["systems"], Dd["router_diagnostics"]
        if s is None:
            continue
        T = float(Dd["config"].get("temperature", np.nan))
        for v in VARIANTS:
            m = s[s["system"] == f"router_{v}_tournament"]["mae"]
            if m.empty:
                continue
            pa = dg[dg["variant"] == v]["test_pair_acc"] if dg is not None \
                else pd.Series(dtype=float)
            rows.append({"run": d.name, "T": T, "variant": v,
                         "mae": m.mean(), "mae_sd": m.std(),
                         "pair_acc": pa.mean(), "pair_acc_sd": pa.std()})
    tb = pd.DataFrame(rows)
    if tb.empty:
        return
    fig_, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for ax, col, lab in ((ax0, "mae", "tournament test MAE (days)"),
                         (ax1, "pair_acc", "test pairwise accuracy")):
        for v in VARIANTS:
            g = tb[tb["variant"] == v].sort_values("T")
            if g.empty:
                continue
            if VARIANTS.index(v) < 2:       # hard targets do not use T
                ax.axhline(g[col].mean(), color=vcolor(t, v), lw=1.2,
                           ls="--", label=f"{LABEL[v]} (no T)")
                continue
            ax.errorbar(g["T"], g[col], yerr=g[f"{col}_sd"], marker="o",
                        ms=7, color=vcolor(t, v), ecolor=t["muted"],
                        elinewidth=0.8, capsize=0, label=LABEL[v])
            for x_, y_ in zip(g["T"], g[col]):
                ax.text(x_, y_, f"  {y_:.2f}", fontsize=7.5, va="bottom",
                        color=t["secondary"])
        ax.set_xscale("log")
        ax.set_xlabel("temperature T (days, log)")
        ax.set_ylabel(lab + ", mean ± sd over folds")
    ax0.legend(fontsize=8, loc="best")
    finish(fig_, t, "Soft-target temperature sweep",
           "T -> 0 recovers the hard target; large T flattens every target "
           "toward 0.5. Dashed = the hard variants, which have no T.",
           out, "br_temperature", tb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=["results/binary_router"],
                    help="first one gets every figure; all of them feed "
                         "br_temperature")
    ap.add_argument("--out", default=None, help="default: <dirs[0]>/figures")
    ap.add_argument("--theme", default="light",
                    choices=["light", "dark", "both"])
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--only", nargs="+", default=None, choices=sorted(FIGS))
    a = ap.parse_args()

    dirs = [Path(d) for d in a.dirs]
    for d in dirs:
        if not d.exists():
            raise SystemExit(f"no such results directory: {d}")
    a.all_data = [(d, load(d)) for d in dirs]
    D = a.all_data[0][1]
    if a.tau is None:
        a.tau = float(D["config"].get("tau", 259.0))
    themes = ["light", "dark"] if a.theme == "both" else [a.theme]
    for theme in themes:
        t = vs.apply(theme)
        out = Path(a.out) if a.out else dirs[0] / (
            "figures_dark" if theme == "dark" else "figures")
        print(f"[{theme}] -> {out}")
        for name in (a.only or sorted(FIGS)):
            try:
                FIGS[name](D, t, out, a)
            except Exception as e:
                print(f"  skipped {name}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
