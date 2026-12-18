"""Diagnostic plots P1-P11. Inputs are only the files a run writes -- no retraining needed:
per_sample_<mode>_seed<s>.csv, logs.json, summary.csv.

    python -m cascade_router.plots --run_dir runs/<run> --plot_dir plots/<run> [--mode rloo --seed 0]
"""
import argparse
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

TAU = 259.0
HEADS = (0, 1, 2)
HEAD_COLORS = {0: "#808080", 1: "#1f77b4", 2: "#ff7f0e"}
HEAD_LABELS = {0: "head 0 (base)", 1: "head 1", 2: "head 2"}
MODE_COLORS = {"rloo": "#2ca02c", "exact": "#9467bd", "supervised": "#8c564b",
               "rloo_explore": "#e377c2", "exact_entropy": "#bcbd22"}
OK_COLORS = {True: "#2ca02c", False: "#d62728"}
METHOD_ORDER = ("base", "head1", "head2", "oracle", "supervised", "rloo", "exact", "rloo_explore", "exact_entropy")
METHOD_LABELS = {"base": "base (head 0)", "head1": "head 1", "head2": "head 2", "oracle": "oracle",
                 "supervised": "supervised seq. router", "rloo": "RLOO router", "exact": "exact router",
                 "rloo_explore": "RLOO-explore router", "exact_entropy": "exact-entropy router"}
EXPLORE_MODES = ("rloo_explore", "exact_entropy")
EPS_COLOR = "#d62728"
METHOD_COLORS = {"base": HEAD_COLORS[0], "head1": HEAD_COLORS[1], "head2": HEAD_COLORS[2],
                 "oracle": "#222222", **MODE_COLORS}
GA_BINS = ((-np.inf, 224, "<224"), (224, 259, "224-258"), (259, 274, "259-273"), (274, np.inf, ">273"))
SPLITS = ("train", "test")


def _save(fig, out_dir, name):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.png", out_dir / f"{name}.pdf"]
    fig.savefig(paths[0], dpi=150, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    plt.close(fig)
    return paths


def _tau(ax, axis="x"):
    (ax.axvline if axis == "x" else ax.axhline)(TAU, ls="--", color="k", lw=0.8, alpha=0.7)


def _stacked_bars(ax, groups, bins):
    """groups: [(values, color, label)] -> stacked histogram (safe with empty groups)."""
    bottom = np.zeros(len(bins) - 1)
    for vals, color, label in groups:
        h, _ = np.histogram(vals, bins=bins)
        ax.bar(bins[:-1], h, width=np.diff(bins), bottom=bottom, align="edge", color=color,
               edgecolor="white", linewidth=0.3, label=label)
        bottom += h


def _split(df, split):
    return df[df["split"] == split].reset_index(drop=True)


def _yhat(d):
    return d[[f"yhat_{k}" for k in HEADS]].to_numpy(float)


# ---------------------------------------------------------------- P1

def plot_learning_curves(logs, out_dir):
    keys = (("train_exp_mae", "train expected MAE"), ("val_greedy_mae", "val greedy MAE"),
            ("val_exp_mae", "val expected MAE"))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    for mode, per_seed in logs.get("router", {}).items():
        runs = [r for r in per_seed.values() if r]
        if not runs:
            continue
        L = max(len(r) for r in runs)
        for ax, (k, title) in zip(axes, keys):
            A = np.full((len(runs), L), np.nan)
            for j, r in enumerate(runs):
                A[j, :len(r)] = [row[k] for row in r]
            m, s, x = np.nanmean(A, 0), np.nanstd(A, 0), np.arange(1, L + 1)
            c = MODE_COLORS.get(mode)
            ax.plot(x, m, color=c, label=f"{mode} ({len(runs)} seeds)")
            ax.fill_between(x, m - s, m + s, color=c, alpha=0.2, linewidth=0)
            ax.set_title(title)
            ax.set_xlabel("epoch")
    axes[0].set_ylabel("MAE (days)")
    axes[0].legend()
    fig.suptitle("Router learning curves (mean +/- sd over seeds; runs end at early stopping)")
    return _save(fig, out_dir, "P1_learning_curves")


# ---------------------------------------------------------------- P2

def plot_gradcheck(logs, out_dir):
    gc = logs.get("gradcheck") or {}
    if not gc:
        return []
    seed = sorted(gc)[0]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    tag_colors = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b", "#17becf")
    for tag, c in zip(gc[seed], tag_colors):  # init, IS variants at init, trained
        r = gc[seed][tag]
        M = [x["M"] for x in r["rows"]]
        a1.plot(M, [x["cos"] for x in r["rows"]], "-o", color=c, label=f"{tag}: mean of reps")
        a1.plot(M, [x["single_cos"] for x in r["rows"]], ":", marker="x", color=c, label=f"{tag}: single estimate")
        rel = [x["rel_err"] for x in r["rows"]]
        a2.plot(M, rel, "-o", color=c, label=f"{tag} (slope {r['slope']:.2f}, {'PASS' if r['passed'] else 'FAIL'})")
    a1.legend(fontsize=7)
    first = gc[seed].get("init", next(iter(gc[seed].values())))["rows"]
    M0, e0 = first[0]["M"], first[0]["rel_err"]
    Ms = np.array([x["M"] for x in first], float)
    a2.plot(Ms, e0 * np.sqrt(M0 / Ms), "k--", lw=0.8, label="1/sqrt(M) reference")
    a1.axhline(0.99, color="k", ls="--", lw=0.8)
    a1.set_xscale("log"); a1.set_xlabel("M (rollouts per sample)"); a1.set_ylabel("cosine to exact gradient")
    a2.set_xscale("log"); a2.set_yscale("log"); a2.set_xlabel("M"); a2.set_ylabel("relative error")
    a2.legend(fontsize=7)
    fig.suptitle(f"Gradient check: RLOO vs exact (seed {seed})")
    return _save(fig, out_dir, "P2_gradcheck")


# ---------------------------------------------------------------- P3

def plot_who_goes_where(df, split, out_dir, router_name="RL router"):
    d = _split(df, split)
    y = d["Y"].to_numpy(float)
    jit = np.random.default_rng(0).uniform(0, 1, len(d))
    bins = np.linspace(y.min(), y.max() + 1e-6, 31)
    panels = (("wta_assign", "(a) WTA assignment (head training)"), ("oracle_head", "(b) oracle"),
              ("router_head", f"(c) {router_name}"))
    fig = plt.figure(figsize=(16, 6.5))
    gs = fig.add_gridspec(2, 3, height_ratios=(1, 2.2), hspace=0.05, wspace=0.06)
    h0 = s0 = None
    for c, (col, title) in enumerate(panels):
        ah = fig.add_subplot(gs[0, c], sharey=h0)
        a_s = fig.add_subplot(gs[1, c], sharex=ah, sharey=s0)
        h0 = ah if h0 is None else h0
        s0 = a_s if s0 is None else s0
        a = d[col].to_numpy(int) if col in d else np.full(len(d), -1)
        ah.set_title(title)
        if (a < 0).all():
            a_s.text(0.5, 0.5, "not available for this split\n(WTA assignment exists for train rows only)",
                     ha="center", va="center", transform=a_s.transAxes)
        else:
            _stacked_bars(ah, [(y[a == k], HEAD_COLORS[k], f"{HEAD_LABELS[k]} (n={(a == k).sum()})") for k in HEADS], bins)
            for k in HEADS:
                m = a == k
                a_s.scatter(y[m], jit[m], s=6, alpha=0.6, color=HEAD_COLORS[k], linewidths=0)
            ah.legend(fontsize=7, loc="upper left")
        for ax in (ah, a_s):
            _tau(ax)
        a_s.set_xlim(bins[0], bins[-1])
        plt.setp(ah.get_xticklabels(), visible=False)
        a_s.set_xlabel("true GA (days)")
        a_s.set_yticks([])
        if c:
            plt.setp(ah.get_yticklabels(), visible=False)
    h0.set_ylabel("count")
    s0.set_ylabel("jitter")
    fig.suptitle(f"Who goes where -- {split} (n={len(d)})")
    return _save(fig, out_dir, f"P3_who_goes_where_{split}")


# ---------------------------------------------------------------- P4

def _confusion(ax, o, r, title):
    C = np.zeros((3, 3), int)
    np.add.at(C, (o, r), 1)
    Rn = C / np.maximum(C.sum(1, keepdims=True), 1)
    ax.imshow(Rn, cmap="Blues", vmin=0, vmax=1)
    for i in HEADS:
        for j in HEADS:
            ax.text(j, i, f"{Rn[i, j]:.2f}\n(n={C[i, j]})", ha="center", va="center", fontsize=9,
                    color="white" if Rn[i, j] > 0.55 else "black")
    ax.set_xticks(HEADS); ax.set_xticklabels([HEAD_LABELS[k] for k in HEADS], fontsize=8)
    ax.set_yticks(HEADS); ax.set_yticklabels([HEAD_LABELS[k] for k in HEADS], fontsize=8)
    for t, k in zip(ax.get_xticklabels(), HEADS):
        t.set_color(HEAD_COLORS[k])
    for t, k in zip(ax.get_yticklabels(), HEADS):
        t.set_color(HEAD_COLORS[k])
    ax.set_xlabel("router head"); ax.set_ylabel("oracle head")
    ax.set_title(f"{title} (n={C.sum()}, agree {np.trace(C) / max(C.sum(), 1):.1%})", fontsize=10)


def plot_confusion(df, split, out_dir):
    d = _split(df, split)
    o, r, y = d["oracle_head"].to_numpy(int), d["router_head"].to_numpy(int), d["Y"].to_numpy(float)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    _confusion(ax, o, r, f"{split}: oracle vs router")
    out = _save(fig, out_dir, f"P4_confusion_{split}")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    pre = y < TAU
    _confusion(axes[0], o[pre], r[pre], f"{split}: preterm (<{TAU:.0f})")
    _confusion(axes[1], o[~pre], r[~pre], f"{split}: term (>={TAU:.0f})")
    return out + _save(fig, out_dir, f"P4_confusion_by_class_{split}")


# ---------------------------------------------------------------- P5

def plot_pred_vs_true(df, split, out_dir, router_name="RL router"):
    d = _split(df, split)
    y, yh, ar = d["Y"].to_numpy(float), _yhat(d), np.arange(len(d))
    o, r = d["oracle_head"].to_numpy(int), d["router_head"].to_numpy(int)
    panels = (("base (head 0)", yh[:, 0], np.zeros(len(d), int)), ("head 1 alone", yh[:, 1], np.ones(len(d), int)),
              ("oracle", yh[ar, o], o), (router_name, yh[ar, r], r))
    lo, hi = min(y.min(), yh.min()) - 5, max(y.max(), yh.max()) + 5
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6), sharex=True, sharey=True)
    for ax, (name, p, who) in zip(axes, panels):
        for k in HEADS:
            m = who == k
            if m.any():
                ax.scatter(y[m], p[m], s=6, alpha=0.6, color=HEAD_COLORS[k], linewidths=0, label=HEAD_LABELS[k])
        ax.plot([lo, hi], [lo, hi], color="k", lw=0.8)
        _tau(ax, "x"); _tau(ax, "y")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_title(f"{name}: MAE {np.abs(p - y).mean():.2f} d", fontsize=10)
        ax.set_xlabel("true GA (days)")
    axes[0].set_ylabel("predicted GA (days)")
    axes[-1].legend(fontsize=8, loc="upper left")
    fig.suptitle(f"Predicted vs true GA -- {split}")
    return _save(fig, out_dir, f"P5_pred_vs_true_{split}")


# ---------------------------------------------------------------- P6

def plot_router_confidence(df, split, out_dir):
    d = _split(df, split)
    y, yh, ar = d["Y"].to_numpy(float), _yhat(d), np.arange(len(d))
    e = np.abs(yh - y[:, None])
    p1, p2 = d["p_match1"].to_numpy(float), d["p_match2"].to_numpy(float)
    champ1 = np.where(p1 > 0.5, 1, 0)                      # greedy champion entering match 2
    right1 = e[:, 1] < e[:, 0]                             # switching was the right move
    right2 = e[:, 2] < e[ar, champ1]
    ok1, ok2 = (p1 > 0.5) == right1, (p2 > 0.5) == right2
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    bins = np.linspace(0, 1, 21)
    for ax, p, ok, name in ((axes[0], p1, ok1, "match 1: head 0 vs head 1"),
                            (axes[1], p2, ok2, "match 2: winner vs head 2")):
        _stacked_bars(ax, [(p[ok], OK_COLORS[True], f"greedy = best move (n={ok.sum()})"),
                           (p[~ok], OK_COLORS[False], f"greedy != best move (n={(~ok).sum()})")], bins)
        ax.axvline(0.5, color="k", lw=0.8, ls=":")
        ax.set_title(name); ax.set_xlabel("p_switch"); ax.legend(fontsize=8)
    axes[0].set_ylabel("count")
    ax = axes[2]
    edges = np.linspace(0, 1, 11)
    for p, right, name, mk in ((p1, right1, "match 1", "o"), (p2, right2, "match 2", "s")):
        b = np.clip(np.digitize(p, edges) - 1, 0, 9)
        xs, ys = [], []
        for j in range(10):
            m = b == j
            if m.any():
                xs.append(p[m].mean()); ys.append(right[m].mean())
        ax.plot(xs, ys, marker=mk, color="#444444", ls="-" if mk == "o" else "--", label=name)
    ax.plot([0, 1], [0, 1], ls=":", color="grey")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("binned p_switch"); ax.set_ylabel("empirical rate switching was right")
    ax.set_title("reliability"); ax.legend(fontsize=8)
    fig.suptitle(f"Router confidence -- {split}")
    return _save(fig, out_dir, f"P6_router_confidence_{split}")


# ---------------------------------------------------------------- P7

def plot_regret(df, split, out_dir):
    d = _split(df, split)
    y, r = d["Y"].to_numpy(float), d["router_head"].to_numpy(int)
    panels = (("router_err - oracle_err (regret)", d["router_err"] - d["oracle_err"]),
              ("router_err - base_err (< 0: router helped)", d["router_err"] - d["base_err"]))
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.3), sharex=True)
    for ax, (name, v) in zip(axes, panels):
        v = v.to_numpy(float)
        for k in HEADS:
            m = r == k
            ax.scatter(y[m], v[m], s=6, alpha=0.6, color=HEAD_COLORS[k], linewidths=0, label=f"router -> {HEAD_LABELS[k]}")
        ax.axhline(0, color="k", lw=0.8)
        _tau(ax)
        ax.set_title(f"{name}; mean {v.mean():.2f} d", fontsize=10)
        ax.set_xlabel("true GA (days)"); ax.set_ylabel("days")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Per-sample regret -- {split}")
    return _save(fig, out_dir, f"P7_regret_{split}")


# ---------------------------------------------------------------- P8

def plot_summary_bars(summary, split, out_dir):
    s = summary[summary["split"] == split]
    methods = [m for m in METHOD_ORDER if m in set(s["method"])]
    cols = (("mae_all", "overall"), ("mae_pre", f"preterm (<{TAU:.0f})"), ("mae_term", f"term (>={TAU:.0f})"))
    width = 0.8 / max(len(methods), 1)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for j, m in enumerate(methods):
        sub = s[s["method"] == m]
        mean = [sub[c].mean() for c, _ in cols]
        sd = [0.0 if len(sub) < 2 else sub[c].std() for c, _ in cols]
        x = np.arange(len(cols)) + (j - (len(methods) - 1) / 2) * width
        ax.bar(x, mean, width, yerr=sd, capsize=2, color=METHOD_COLORS[m], label=f"{METHOD_LABELS[m]} (n={len(sub)})")
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([n for _, n in cols])
    ax.set_ylabel("MAE (days), mean +/- sd over seeds")
    ax.legend(fontsize=8, ncol=2)
    ax.set_title(f"Summary -- {split}")
    return _save(fig, out_dir, f"P8_summary_{split}")


# ---------------------------------------------------------------- P9

def _pca_fit(Ztr):
    mu, sd = Ztr.mean(0), Ztr.std(0)
    sd[sd < 1e-8] = 1.0
    _, _, Vt = np.linalg.svd((Ztr - mu) / sd, full_matrices=False)
    W = Vt[:2].T
    if W.shape[1] < 2:
        W = np.pad(W, ((0, 0), (0, 2 - W.shape[1])))
    return mu, sd, W


def plot_embedding(df, split, out_dir, router_name="router"):
    """Caveat: train rows carry OOF Z from per-fold backbones, so their coordinates are not strictly comparable."""
    zc = sorted((c for c in df.columns if c.startswith("z_")), key=lambda c: int(c[2:]))
    if not zc:
        return []
    mu, sd, W = _pca_fit(df.loc[df["split"] == "train", zc].to_numpy(float))
    d = _split(df, split)
    P = ((d[zc].to_numpy(float) - mu) / sd) @ W
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, col, title in ((axes[0], "oracle_head", "oracle head"), (axes[1], "router_head", f"{router_name} head")):
        a = d[col].to_numpy(int)
        for k in HEADS:
            m = a == k
            ax.scatter(P[m, 0], P[m, 1], s=6, alpha=0.6, color=HEAD_COLORS[k], linewidths=0, label=HEAD_LABELS[k])
        ax.set_title(title); ax.legend(fontsize=8)
    sc = axes[2].scatter(P[:, 0], P[:, 1], c=d["Y"].to_numpy(float), cmap="viridis", s=6, linewidths=0)
    cb = fig.colorbar(sc, ax=axes[2])
    cb.set_label("true GA (days)")
    cb.ax.axhline(TAU, ls="--", color="k", lw=1)
    axes[2].set_title("true GA")
    for ax in axes:
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    fig.suptitle(f"PCA of Z (fit on train) -- {split}")
    return _save(fig, out_dir, f"P9_embedding_{split}")


# ---------------------------------------------------------------- P10

def plot_wta_dynamics(logs, out_dir):
    runs = [np.asarray(v, float) for v in (logs.get("stageB") or {}).values() if len(v)]
    if not runs:
        return []
    L = max(len(r) for r in runs)
    F = np.stack([np.vstack([r, np.repeat(r[-1:], L - len(r), 0)]) for r in runs]).mean(0)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.stackplot(np.arange(1, L + 1), F.T, colors=[HEAD_COLORS[k] for k in HEADS],
                 labels=[HEAD_LABELS[k] for k in HEADS])
    flags = [f"head {k} never won >2%" for k in (1, 2) if F[:, k].max() < 0.02]
    flags += [f"head {k} collapsed (final {F[-1, k]:.1%})" for k in (1, 2) if F[:, k].max() >= 0.02 and F[-1, k] < 0.02]
    if F[-1, 0] > 0.9:
        flags.append(f"head 0 still wins {F[-1, 0]:.0%}")
    ax.set_xlim(1, L); ax.set_ylim(0, 1)
    ax.set_xlabel("Stage B epoch"); ax.set_ylabel("fraction of samples won")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"WTA dynamics (full-train Stage B, mean of {len(runs)} seeds)"
                 + (f"\nFLAG: {'; '.join(flags)}" if flags else ""), color="#b00000" if flags else "black")
    return _save(fig, out_dir, "P10_wta_dynamics")


# ---------------------------------------------------------------- P11

def plot_choice_by_ga_bin(df, split, out_dir, router_name="router"):
    d = _split(df, split)
    y, o, r = d["Y"].to_numpy(float), d["oracle_head"].to_numpy(int), d["router_head"].to_numpy(int)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    w = 0.38
    for b, (lo, hi, _) in enumerate(GA_BINS):
        m = (y >= lo) & (y < hi)
        for off, a, hatch in ((-w / 2 - 0.01, o, None), (w / 2 + 0.01, r, "//")):
            bottom = 0.0
            for k in HEADS:
                f = float((a[m] == k).mean()) if m.any() else 0.0
                ax.bar(b + off, f, w, bottom=bottom, color=HEAD_COLORS[k], hatch=hatch, edgecolor="white")
                bottom += f
        ax.text(b, 1.02, f"n={m.sum()}", ha="center", fontsize=8)
    ax.axvline(1.5, ls="--", color="k", lw=0.8)  # the 259-day boundary sits between bins 2 and 3
    ax.set_xticks(range(len(GA_BINS)))
    ax.set_xticklabels([f"{name} d\noracle | {router_name}" for _, _, name in GA_BINS])
    ax.set_ylim(0, 1.1); ax.set_ylabel("fraction routed to head")
    handles = [Patch(color=HEAD_COLORS[k], label=HEAD_LABELS[k]) for k in HEADS]
    handles += [Patch(facecolor="white", edgecolor="k", label="oracle"),
                Patch(facecolor="white", edgecolor="k", hatch="//", label=router_name)]
    ax.legend(handles=handles, fontsize=8, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.32))
    ax.set_title(f"Head choice by GA bin -- {split}")
    return _save(fig, out_dir, f"P11_choice_by_ga_bin_{split}")


# ---------------------------------------------------------------- exploration plots (P12-P14)

def _runs(logs, mode):
    return [r for r in (logs.get("router", {}).get(mode) or {}).values() if r]


def _seed_matrix(runs, key):
    """[n_seeds, L] of a per-epoch log key, NaN-padded after early stopping."""
    L = max(len(r) for r in runs)
    A = np.full((len(runs), L), np.nan)
    for j, r in enumerate(runs):
        A[j, :len(r)] = [np.nan if row.get(key) is None else row[key] for row in r]
    return A


def _nanstat(A, fn):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return fn(A, 0)


def _shade_explore(ax, runs):
    hold, end = runs[0][0].get("hold_end", 0.0), runs[0][0].get("explore_end", 0.0)
    if end > 0:
        ax.axvspan(0.5, end + 0.5, color="black", alpha=0.07, linewidth=0, label="exploration window")
    if hold > 0:
        ax.axvline(hold + 0.5, color="black", ls=":", lw=0.8)


def plot_choice_vs_epoch(logs, out_dir, mode="rloo_explore"):
    runs = _runs(logs, mode)
    if not runs:
        return []
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.3), sharey=True)
    for ax, prefix, title in ((axes[0], "beh_frac_", "sampled behaviour policy (train rollouts)"),
                              (axes[1], "val_frac_", "greedy pi_theta (val)")):
        F = np.stack([_nanstat(_seed_matrix(runs, f"{prefix}{k}"), np.nanmean) for k in HEADS])
        x = np.arange(1, F.shape[1] + 1)
        ax.stackplot(x, np.nan_to_num(F), colors=[HEAD_COLORS[k] for k in HEADS],
                     labels=[HEAD_LABELS[k] for k in HEADS])
        _shade_explore(ax, runs)
        ax.set_xlim(1, x[-1]); ax.set_ylim(0, 1)
        ax.set_xlabel("epoch"); ax.set_title(title)
        ax2 = ax.twinx()
        ax2.plot(x, _nanstat(_seed_matrix(runs, "eps"), np.nanmean), color=EPS_COLOR, ls="--", lw=1.5, label="eps")
        ax2.set_ylim(0, 1.05); ax2.set_ylabel("eps", color=EPS_COLOR)
    axes[0].set_ylabel("fraction of samples per head")
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle(f"Head choice vs epoch -- {mode} (mean of {len(runs)} seeds)")
    return _save(fig, out_dir, "P12_choice_vs_epoch")


def plot_entropy_mae(logs, out_dir):
    router = logs.get("router", {})
    modes = [m for m in router if _runs(logs, m)]
    if not modes:
        return []
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.3))
    for m in modes:
        runs = _runs(logs, m)
        for ax, key in ((a1, "val_path_entropy"), (a2, "val_greedy_mae")):
            A = _seed_matrix(runs, key)
            mu, sd = _nanstat(A, np.nanmean), _nanstat(A, np.nanstd)
            x = np.arange(1, len(mu) + 1)
            ax.plot(x, mu, color=MODE_COLORS.get(m), label=m)
            ax.fill_between(x, mu - sd, mu + sd, color=MODE_COLORS.get(m), alpha=0.15, linewidth=0)
    shade = next((_runs(logs, m) for m in EXPLORE_MODES if m in modes), None)
    for ax in (a1, a2):
        if shade:
            _shade_explore(ax, shade)
        ax.set_xlabel("epoch")
    a1.axhline(np.log(4), color="grey", ls=":", lw=0.8)  # max path entropy: uniform over the 4 paths
    a1.set_ylabel("val path entropy (nats)"); a1.set_title("policy entropy (exact, over the 4 paths)")
    a2.set_ylabel("val greedy MAE (days)"); a2.set_title("val greedy MAE")
    a1.legend(fontsize=8)
    fig.suptitle("Entropy and val MAE vs epoch (mean +/- sd over seeds)")
    return _save(fig, out_dir, "P13_entropy_mae")


def plot_importance_weights(logs, out_dir, mode="rloo_explore"):
    runs = _runs(logs, mode)
    if not runs:
        return []
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.3))
    for ax, key, label in ((a1, "rho_mean", "mean rho"), (a2, "ess_frac", "ESS / (B M)")):
        A = _seed_matrix(runs, key)
        mu, sd = _nanstat(A, np.nanmean), _nanstat(A, np.nanstd)
        x = np.arange(1, len(mu) + 1)
        ax.plot(x, mu, color=MODE_COLORS[mode], label=label)
        ax.fill_between(x, mu - sd, mu + sd, color=MODE_COLORS[mode], alpha=0.2, linewidth=0)
        _shade_explore(ax, runs)
        ax.set_xlabel("epoch"); ax.set_ylabel(label)
    a1.plot(np.arange(1, A.shape[1] + 1), _nanstat(_seed_matrix(runs, "rho_max"), np.nanmax), color="k", ls=":",
            lw=0.8, label="max rho (over seeds)")
    a1.axhline(1.0, color="grey", lw=0.8)
    a1.set_yscale("log"); a1.legend(fontsize=8)
    a2.set_ylim(0, 1.05)
    fig.suptitle(f"Importance weights -- {mode}")
    return _save(fig, out_dir, "P14_importance_weights")


# ---------------------------------------------------------------- driver

def expected_names(splits=SPLITS):
    names = ["P1_learning_curves", "P2_gradcheck", "P10_wta_dynamics",
             "P12_choice_vs_epoch", "P13_entropy_mae", "P14_importance_weights"]
    for s in splits:
        names += [f"P3_who_goes_where_{s}", f"P4_confusion_{s}", f"P4_confusion_by_class_{s}",
                  f"P5_pred_vs_true_{s}", f"P6_router_confidence_{s}", f"P7_regret_{s}", f"P8_summary_{s}",
                  f"P9_embedding_{s}", f"P11_choice_by_ga_bin_{s}"]
    return names


def make_all(run_dir, plot_dir, mode="rloo", seed=0, splits=SPLITS):
    run_dir, plot_dir = Path(run_dir), Path(plot_dir)
    logs = json.loads((run_dir / "logs.json").read_text()) if (run_dir / "logs.json").exists() else {}
    df = pd.read_csv(run_dir / f"per_sample_{mode}_seed{seed}.csv")
    summary = pd.read_csv(run_dir / "summary.csv") if (run_dir / "summary.csv").exists() else None
    name = f"{mode} router"
    written = []
    if logs.get("router"):
        written += plot_learning_curves(logs, plot_dir)
    written += plot_gradcheck(logs, plot_dir)
    written += plot_wta_dynamics(logs, plot_dir)
    written += plot_choice_vs_epoch(logs, plot_dir)
    written += plot_entropy_mae(logs, plot_dir)
    written += plot_importance_weights(logs, plot_dir)
    for s in splits:
        if not (df["split"] == s).any():
            continue
        written += plot_who_goes_where(df, s, plot_dir, name)
        written += plot_confusion(df, s, plot_dir)
        written += plot_pred_vs_true(df, s, plot_dir, name)
        written += plot_router_confidence(df, s, plot_dir)
        written += plot_regret(df, s, plot_dir)
        written += plot_embedding(df, s, plot_dir, name)
        written += plot_choice_by_ga_bin(df, s, plot_dir, name)
        if summary is not None:
            written += plot_summary_bars(summary, s, plot_dir)
    return written


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--plot_dir", required=True)
    ap.add_argument("--mode", default="rloo")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print(f"wrote {len(make_all(a.run_dir, a.plot_dir, a.mode, a.seed))} files to {a.plot_dir}")
