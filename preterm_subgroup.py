#!/usr/bin/env python
"""Per-fold scores restricted to the PRETERM validation rows.

The headline CV table scores every validation row. That number is dominated by
the term births, which are ~everything. This script rescores the SAME saved
predictions (results/cv/preds/*.npz - nothing is refit) on the preterm subset
only, so "how wrong is the model on the cases we actually care about" gets its
own answer.

Preterm = gestational age < 37*7 = 259 days, the same rule the CV folds were
stratified on (data_preprocess.make_preterm_label).

One point per (model, seed, fold), like fig1_fold_distribution, but the metric
is computed over that fold's preterm rows alone. Folds with fewer than --min-n
preterm rows are dropped rather than contributing a noisy point.

With every model shown, identity-colour is out: 17 categories blow past the
8-slot validated palette. Colour instead encodes DEPTH (1/2/4 hidden layers),
which is 3 slots and is the thing the ranking is actually about; the constant
baselines are muted grey with a dashed reference rule. Rank is carried by
position, which reads better than 17 hues ever would.

Usage:
  python preterm_subgroup.py --dir results/cv [--metric mae] [--theme light]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

import viz_style as vs

try:
    from data_preprocess import PRETERM_THRESHOLD_DAYS
except Exception:                       # keep the script standalone
    PRETERM_THRESHOLD_DAYS = 37 * 7

LOWER_IS_BETTER = {"rmse", "mae", "medae", "abs_bias"}
BASELINES = ("mean", "median")
DEPTH_SLOT = {1: 0, 2: 1, 4: 3}         # skip slot 2 (green): 1/2/4 stay far apart


# ------------------------------------------------------------- scoring --
def score(y, p):
    """Same definitions as cv_mlp.score_days, on whatever subset is handed in."""
    e = p - y
    return {"mae":   float(np.mean(np.abs(e))),
            "rmse":  float(np.sqrt(np.mean(e ** 2))),
            "medae": float(np.median(np.abs(e))),
            "bias":  float(np.mean(e))}


def collect(preds_dir, threshold, min_n):
    """Rescore every saved (model, seed, fold) prediction on its preterm rows.

    R^2 is deliberately absent: on a subgroup selected by the target it is not
    interpretable (the within-subgroup variance is truncated by construction).
    """
    rows = []
    files = sorted(preds_dir.glob("*_s*_f*.npz"))
    if not files:
        raise SystemExit(f"no *.npz under {preds_dir} - run cv_mlp.py first")
    for f in files:
        model, s, k = f.stem.rsplit("_", 2)          # <model>_s<seed>_f<fold>
        d = np.load(f)
        y, p = d["y_true"], d["y_pred"]
        m = y < threshold
        n = int(m.sum())
        if n < min_n:
            continue
        rows.append({"model": model, "seed": int(s[1:]), "fold": int(k[1:]),
                     "n_preterm": n, "n_val": int(len(y)),
                     "preterm_share": n / len(y), **score(y[m], p[m])})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"no fold had >= {min_n} preterm rows (threshold "
                         f"{threshold} days)")
    return df.sort_values(["model", "seed", "fold"]).reset_index(drop=True)


def order_models(df, metric):
    """Best first, averaged fold -> seed -> model."""
    per_seed = df.groupby(["model", "seed"], as_index=False)[metric].mean()
    return (per_seed.groupby("model")[metric].mean()
            .sort_values(ascending=metric in LOWER_IS_BETTER).index.tolist())


def depth_of(model):
    """mlp_<width>x<depth> -> depth; None for the constant baselines."""
    if model in BASELINES:
        return None
    try:
        return int(model.split("x")[-1])
    except ValueError:
        return None


# ---------------------------------------------------------------- figure --
def box_stats(v):
    """Matplotlib's default box: quartiles, whiskers to the furthest point
    still within 1.5 IQR. Drawn by hand so the same code serves both
    orientations without depending on the deprecated `vert=` kwarg."""
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    iqr = q3 - q1
    lo = v[v >= q1 - 1.5 * iqr].min()
    hi = v[v <= q3 + 1.5 * iqr].max()
    return q1, med, q3, lo, hi


def draw_box(ax, pos, v, color, t, horizontal, width=0.6):
    q1, med, q3, lo, hi = box_stats(v)
    cap = width * 0.42
    if horizontal:
        ax.add_patch(Rectangle((q1, pos - width / 2), q3 - q1, width,
                               facecolor=color, edgecolor=t["surface"],
                               lw=2, zorder=2))
        ax.plot([med, med], [pos - width / 2, pos + width / 2],
                color=t["surface"], lw=2, zorder=3, solid_capstyle="butt")
        ax.plot([lo, q1], [pos, pos], color=color, lw=1.5, zorder=1)
        ax.plot([q3, hi], [pos, pos], color=color, lw=1.5, zorder=1)
        for x in (lo, hi):
            ax.plot([x, x], [pos - cap, pos + cap], color=color, lw=1.5, zorder=1)
    else:
        ax.add_patch(Rectangle((pos - width / 2, q1), width, q3 - q1,
                               facecolor=color, edgecolor=t["surface"],
                               lw=2, zorder=2))
        ax.plot([pos - width / 2, pos + width / 2], [med, med],
                color=t["surface"], lw=2, zorder=3, solid_capstyle="butt")
        ax.plot([pos, pos], [lo, q1], color=color, lw=1.5, zorder=1)
        ax.plot([pos, pos], [q3, hi], color=color, lw=1.5, zorder=1)
        for y in (lo, hi):
            ax.plot([pos - cap, pos + cap], [y, y], color=color, lw=1.5, zorder=1)


def fig_fold_distribution(df, models, metric, t, out, name, threshold, horizontal):
    n = len(models)
    colors = [t["muted"] if m in BASELINES
              else t["series"][DEPTH_SLOT.get(depth_of(m), 0)] for m in models]
    if horizontal:
        fig, ax = plt.subplots(figsize=(8.6, 0.42 * n + 2.2))
    else:
        fig, ax = plt.subplots(figsize=(1.05 * n + 2.5, 4.8))
    rng = np.random.default_rng(0)

    for i, (m, c) in enumerate(zip(models, colors)):
        v = df.loc[df.model == m, metric].dropna().values
        draw_box(ax, i, v, c, t, horizontal)
        j = i + rng.uniform(-0.15, 0.15, len(v))
        ax.scatter(v if horizontal else j, j if horizontal else v, s=16, zorder=4,
                   color=c, edgecolors=t["surface"], linewidths=1.0, alpha=0.9)
        if horizontal:
            ax.text(0.995, i, f"{v.mean():.2f}", ha="right", va="center",
                    fontsize=9, color=t["secondary"], zorder=5,
                    transform=ax.get_yaxis_transform())
        else:
            ax.text(i, 0.01, f"{v.mean():.2f}", ha="center", va="bottom",
                    fontsize=9, color=t["secondary"],
                    transform=ax.get_xaxis_transform())

    # the best constant baseline as a reference rule - it is not a competitor
    best_base = min((m for m in models if m in BASELINES),
                    key=lambda m: df.loc[df.model == m, metric].mean(), default=None)
    if best_base is not None:
        ref = df.loc[df.model == best_base, metric].mean()
        (ax.axvline if horizontal else ax.axhline)(
            ref, ls="--", lw=1.3, color=t["muted"], zorder=0)

    labels = [f"{m}  (baseline)" if m in BASELINES else m for m in models]
    unit = f"{metric} (days, preterm rows only)"
    if horizontal:
        ax.set_yticks(range(n)); ax.set_yticklabels(labels)
        ax.set_xlabel(unit)
        ax.set_ylim(n - 0.4, -0.6)              # best model on top
        ax.grid(axis="y", visible=False)
    else:
        ax.set_xticks(range(n))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylabel(unit)
        ax.set_xlim(-0.6, n - 0.4)
        ax.grid(axis="x", visible=False)

    arrow = "lower is better" if metric in LOWER_IS_BETTER else "higher is better"
    npt = df.groupby(["seed", "fold"]).n_preterm.first()
    ax.text(0, 1.008,
            f"every point is one validation fold ({df.seed.nunique()} seeds x "
            f"{df.fold.nunique()} folds), scored on that fold's preterm rows "
            f"only\n(GA < {threshold:.0f} d; median {npt.median():.0f} of "
            f"{df.n_val.median():.0f} rows per fold); {arrow}; "
            f"label is the mean; dashed = best constant baseline",
            transform=ax.transAxes, fontsize=9, color=t["muted"], va="bottom")

    depths = sorted({d for d in (depth_of(m) for m in models) if d is not None})
    handles = [Line2D([], [], marker="s", ls="", markersize=9,
                      markerfacecolor=t["series"][DEPTH_SLOT.get(d, 0)],
                      markeredgecolor=t["surface"],
                      label=f"{d} hidden layer" + ("s" if d > 1 else ""))
               for d in depths]
    if any(m in BASELINES for m in models):
        handles.append(Line2D([], [], marker="s", ls="", markersize=9,
                              markerfacecolor=t["muted"],
                              markeredgecolor=t["surface"], label="constant baseline"))
    # legend on top, caption under it, plot below - nothing to collide with
    ax.legend(handles=handles, ncol=len(handles), loc="lower left",
              bbox_to_anchor=(0, 1.055 if horizontal else 1.10), fontsize=9)

    vs.save(fig, out, name,
            df[["model", "seed", "fold", "n_preterm", "n_val", metric]])


# ------------------------------------------------------------------ main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/cv")
    ap.add_argument("--metric", default="mae")
    ap.add_argument("--theme", default="light", choices=["light", "dark"])
    ap.add_argument("--out", default=None, help="default: <dir>/figures")
    ap.add_argument("--threshold", type=float, default=PRETERM_THRESHOLD_DAYS,
                    help="preterm cutoff in days (default 37 weeks = 259)")
    ap.add_argument("--min-n", type=int, default=3,
                    help="drop a fold with fewer preterm rows than this")
    ap.add_argument("--top", type=int, default=0,
                    help="show only the best N models; 0 = all")
    ap.add_argument("--orient", default="auto", choices=["auto", "h", "v"],
                    help="auto = horizontal once there are more than 8 models")
    a = ap.parse_args()

    d = Path(a.dir)
    out = Path(a.out) if a.out else d / "figures"
    t = vs.apply(a.theme)

    df = collect(d / "preds", a.threshold, a.min_n)
    if a.metric not in df.columns:
        raise SystemExit(f"metric {a.metric!r} not computed; have "
                         f"{[c for c in df.columns if c not in ('model','seed','fold')]}")

    ranked = order_models(df, a.metric)
    models = ranked[:a.top] if a.top else ranked
    horizontal = a.orient == "h" or (a.orient == "auto" and len(models) > 8)

    summ = (df.groupby(["model", "seed"], as_index=False)[a.metric].mean()
              .groupby("model")[a.metric].agg(["mean", "std"])
              .rename(columns={"mean": f"{a.metric}_mean",
                               "std": f"{a.metric}_sd_across_seeds"}))
    summ["n_folds"] = df.groupby("model").size()
    summ = summ.loc[ranked]

    print(f"preterm cutoff: GA < {a.threshold:.0f} days")
    print(f"folds kept: {df.groupby('model').size().min()}-"
          f"{df.groupby('model').size().max()} per model; "
          f"preterm rows per fold: median {df.n_preterm.median():.0f}, "
          f"range [{df.n_preterm.min()}, {df.n_preterm.max()}]\n")
    print(summ.round(3).to_string())
    print(f"\ndrawing {len(models)} models, "
          f"{'horizontal' if horizontal else 'vertical'}")

    fig_fold_distribution(df, models, a.metric, t, out,
                          "fig1_fold_distribution_preterm", a.threshold, horizontal)
    out.mkdir(parents=True, exist_ok=True)
    summ.to_csv(out / "preterm_summary.csv")
    df.to_csv(out / "preterm_per_fold.csv", index=False)
    print("  wrote preterm_summary.csv / preterm_per_fold.csv")
    print(f"\nfigures -> {out}")


if __name__ == "__main__":
    main()
