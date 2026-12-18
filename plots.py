#!/usr/bin/env python
"""Comparison figures for the regression CV run. Reads what run_cv.py wrote;
refits nothing.

  1. fold_distribution - per-fold score by model (box + every fold as a point)
  2. seed_stability    - per-seed mean; does the ranking survive reseeding?
  3. vs_baseline       - per-fold difference, model minus best constant baseline
  4. pred_vs_actual    - pooled predictions per model, identity line
  5. error_by_decile   - MAE across the target range; where does skill actually live?
  6. capacity          - width x depth vs the constant baseline

Usage:
  python plots.py --dir results/cv [--metric rmse] [--theme light|dark]
"""
import argparse, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import viz_style as vs

LOWER_IS_BETTER = {"rmse", "mae", "medae", "abs_bias"}
BASELINES = ("mean", "median")


def load_results(d):
    files = sorted(d.glob("cv_results_*.csv"))
    if not files:
        raise SystemExit(f"no cv_results_*.csv under {d} - run run_cv.py first")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df.drop_duplicates(subset=["model", "seed", "fold"])


def order_models(df, metric):
    """Best first. Color follows the entity via this fixed order - never recomputed."""
    per_seed = df.groupby(["model", "seed"], as_index=False)[metric].mean()
    return (per_seed.groupby("model")[metric].mean()
            .sort_values(ascending=metric in LOWER_IS_BETTER).index.tolist())


def load_preds(preds_dir, model):
    files = sorted(preds_dir.glob(f"{model}_s*_f*.npz"))
    if not files:
        return None, None
    a = [np.load(f) for f in files]
    return (np.concatenate([x["y_true"] for x in a]),
            np.concatenate([x["y_pred"] for x in a]))


def style_baseline(ax, models, colors, t):
    """Constant baselines get a dashed rule in the legend's stead - they are a
    reference, not a competitor."""
    return


# ------------------------------------------------------------------ FIG 1 --
def fig_fold_distribution(df, models, colors, metric, t, out):
    fig, ax = plt.subplots(figsize=(1.6 * len(models) + 2.5, 4.6))
    rng = np.random.default_rng(0)
    for i, m in enumerate(models):
        v = df.loc[df.model == m, metric].dropna().values
        ax.boxplot([v], positions=[i], widths=0.5, patch_artist=True,
                   showfliers=False, medianprops=dict(color=t["surface"], lw=2),
                   whiskerprops=dict(color=colors[i], lw=1.5),
                   capprops=dict(color=colors[i], lw=1.5),
                   boxprops=dict(facecolor=colors[i], edgecolor=t["surface"], lw=2))
        ax.scatter(i + rng.uniform(-0.13, 0.13, len(v)), v, s=22, zorder=3,
                   color=colors[i], edgecolors=t["surface"], linewidths=1.2, alpha=0.9)
        ax.text(i, 0.01, f"{v.mean():.3f}", ha="center", va="bottom", fontsize=9,
                color=t["secondary"], transform=ax.get_xaxis_transform())
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([f"{m}\n(baseline)" if m in BASELINES else m for m in models])
    ax.set_ylabel(metric)
    ax.set_title(f"Per-fold {metric} by model", loc="left")
    arrow = "lower is better" if metric in LOWER_IS_BETTER else "higher is better"
    ax.text(0, 1.02, f"every point is one validation fold "
                     f"({df.seed.nunique()} seeds x {df.fold.nunique()} folds); "
                     f"{arrow}; label is the mean",
            transform=ax.transAxes, fontsize=9, color=t["muted"], va="bottom")
    ax.set_xlim(-0.6, len(models) - 0.4)
    vs.save(fig, out, "fig1_fold_distribution", df[["model", "seed", "fold", metric]])


# ------------------------------------------------------------------ FIG 2 --
def fig_seed_stability(df, models, colors, metric, t, out):
    per_seed = df.groupby(["model", "seed"], as_index=False)[metric].mean()
    seeds = sorted(per_seed.seed.unique())
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for i, m in enumerate(models):
        s = per_seed[per_seed.model == m].sort_values("seed")
        ls = "--" if m in BASELINES else "-"      # secondary encoding, not colour alone
        ax.plot(s.seed, s[metric], ls, marker="o", color=colors[i], label=m,
                markeredgecolor=t["surface"], markeredgewidth=1.5, zorder=3)
        ax.text(s.seed.iloc[-1] + 0.08, s[metric].iloc[-1], f" {m}", color=colors[i],
                fontsize=9, va="center", fontweight="semibold")
    ax.set_xticks(seeds)
    ax.set_xlabel("seed"); ax.set_ylabel(f"{metric} (mean over folds)")
    ax.set_title("Seed stability", loc="left")
    ax.text(0, 1.02, "dashed = constant baseline; crossing lines mean the ranking "
                     "depends on the seed",
            transform=ax.transAxes, fontsize=9, color=t["muted"], va="bottom")
    ax.legend(ncol=min(len(models), 4), loc="lower left",
              bbox_to_anchor=(0, -0.28), fontsize=9)
    ax.set_xlim(min(seeds) - 0.2, max(seeds) + 0.75)
    vs.save(fig, out, "fig2_seed_stability", per_seed)


# ------------------------------------------------------------------ FIG 3 --
def fig_vs_baseline(df, models, colors, metric, t, out):
    cand = [m for m in models if m not in BASELINES]
    base = [m for m in models if m in BASELINES]
    if not cand or not base:
        print("  (need one model and one baseline - skipping fig3)")
        return
    A = cand[0]
    piv = df.pivot_table(index=["seed", "fold"], columns="model", values=metric)
    B = min(base, key=lambda b: piv[b].mean() if metric in LOWER_IS_BETTER
            else -piv[b].mean())                       # the harder baseline
    pair = piv[[A, B]].dropna()
    # positive = the model is better, whichever direction the metric runs
    diff = ((pair[B] - pair[A]) if metric in LOWER_IS_BETTER
            else (pair[A] - pair[B])).sort_values().reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    pos = diff >= 0
    ax.bar(np.arange(len(diff))[pos.values], diff[pos].values, width=0.75,
           color=colors[0], edgecolor=t["surface"], linewidth=1.0)
    ax.bar(np.arange(len(diff))[~pos.values], diff[~pos].values, width=0.75,
           color=colors[min(3, len(colors) - 1)], edgecolor=t["surface"], linewidth=1.0)
    ax.axhline(0, color=t["primary"], lw=1.2, zorder=4)
    md = diff.mean()
    ax.axhline(md, color=t["secondary"], lw=1.5, ls="--", zorder=4)
    ax.text(len(diff) - 0.5, md, f"  mean {md:+.4f}", color=t["secondary"],
            fontsize=9, va="center")
    ax.set_xticks([])
    ax.set_xlabel("validation folds, sorted")
    ax.set_ylabel(f"{metric} improvement over {B}")
    ax.set_title(f"{A} vs the {B} baseline", loc="left")
    ax.text(0, 1.02, f"above zero = {A} beats the baseline on that fold "
                     f"({int(pos.sum())}/{len(diff)}). Paired on identical folds.",
            transform=ax.transAxes, fontsize=9, color=t["muted"], va="bottom")
    vs.save(fig, out, "fig3_vs_baseline",
            diff.rename(f"improvement_over_{B}").reset_index(names="rank"))


# ------------------------------------------------------------------ FIG 4 --
def fig_pred_vs_actual(models, colors, t, out, preds_dir):
    have = [(m, *load_preds(preds_dir, m)) for m in models]
    have = [(m, a, b) for m, a, b in have if a is not None]
    if not have:
        print("  (no preds/*.npz - skipping fig4)")
        return
    n = len(have)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.5), squeeze=False, sharex=True,
                             sharey=True)
    lo = min(a.min() for _, a, _ in have); hi = max(a.max() for _, a, _ in have)
    rows = []
    for i, (ax, (m, yt, yp)) in enumerate(zip(axes[0], have)):
        ax.plot([lo, hi], [lo, hi], color=t["muted"], lw=1, ls=":", zorder=1)
        ax.scatter(yt, yp, s=8, alpha=0.25, color=colors[i],
                   edgecolors="none", zorder=2)
        rmse = float(np.sqrt(np.mean((yp - yt) ** 2)))
        ax.set_title(f"{m}   rmse {rmse:.3f}", loc="left", fontsize=10)
        ax.set_xlabel("actual")
        if i == 0:
            ax.set_ylabel("predicted")
        rows.append({"model": m, "rmse_pooled": rmse,
                     "pred_sd": float(yp.std()), "actual_sd": float(yt.std())})
    fig.suptitle("Predicted vs actual, pooled over folds and seeds",
                 x=0.02, ha="left", fontsize=12, fontweight="semibold")
    fig.text(0.02, 0.0, "a constant baseline collapses to a horizontal line - "
                        "pred_sd near zero. Watch for regression toward the mean "
                        "in the real models.",
             fontsize=9, color=t["muted"], va="top")
    fig.tight_layout(rect=[0, 0.02, 1, 0.90])
    vs.save(fig, out, "fig4_pred_vs_actual", pd.DataFrame(rows))


# ------------------------------------------------------------------ FIG 5 --
def fig_error_by_decile(models, colors, t, out, preds_dir, n_bins=10):
    """Where in the target range does the model actually beat the baseline?
    On a skewed target the answer is usually 'not in the tail', and a single
    aggregate RMSE hides that completely."""
    have = [(m, *load_preds(preds_dir, m)) for m in models]
    have = [(m, a, b) for m, a, b in have if a is not None]
    if not have:
        print("  (no preds/*.npz - skipping fig5)")
        return
    ref = have[0][1]
    edges = np.quantile(ref, np.linspace(0, 1, n_bins + 1))
    edges = np.unique(edges)
    centers = (edges[:-1] + edges[1:]) / 2

    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    rows = []
    for i, (m, yt, yp) in enumerate(have):
        idx = np.clip(np.digitize(yt, edges[1:-1]), 0, len(centers) - 1)
        mae = np.array([np.mean(np.abs(yp[idx == b] - yt[idx == b]))
                        if (idx == b).any() else np.nan for b in range(len(centers))])
        ls = "--" if m in BASELINES else "-"
        ax.plot(centers, mae, ls, marker="o", color=colors[i], label=m,
                markeredgecolor=t["surface"], markeredgewidth=1.5, zorder=3)
        rows += [{"model": m, "bin_center": c, "mae": v, "n": int((idx == b).sum())}
                 for b, (c, v) in enumerate(zip(centers, mae))]
    ax.set_xlabel("target value (quantile bin centre)")
    ax.set_ylabel("MAE within bin")
    ax.set_title("Error across the target range", loc="left")
    ax.text(0, 1.02, "dashed = constant baseline. A model that only beats the "
                     "baseline in the dense middle has not learned the tail.",
            transform=ax.transAxes, fontsize=9, color=t["muted"], va="bottom")
    ax.legend(ncol=min(len(have), 4), loc="lower left",
              bbox_to_anchor=(0, -0.30), fontsize=9)
    vs.save(fig, out, "fig5_error_by_decile", pd.DataFrame(rows))


# ------------------------------------------------------------------ FIG 6 --
def fig_capacity(df, colors, metric, t, out):
    """MAE vs width, one line per depth, against the constant baseline.
    This is the width x depth comparison: does any capacity setting actually
    buy anything over predicting a constant?"""
    grid = df.dropna(subset=["width", "depth"])
    if grid.empty or "width" not in df.columns:
        print("  (no width/depth columns - skipping fig6)")
        return
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    widths = sorted(grid.width.unique())
    xs = np.arange(len(widths))
    rows = []
    for i, depth in enumerate(sorted(grid.depth.unique())):
        g = grid[grid.depth == depth].groupby("width")[metric].agg(["mean", "std"])
        g = g.reindex(widths)
        mu, sd = g["mean"].values, np.nan_to_num(g["std"].values)
        ax.fill_between(xs, mu - sd, mu + sd, color=colors[i], alpha=0.13, lw=0)
        ax.plot(xs, mu, "-o", color=colors[i], label=f"depth {int(depth)}",
                markeredgecolor=t["surface"], markeredgewidth=1.5, zorder=3)
        ax.text(xs[-1] + 0.1, mu[-1], f" depth {int(depth)}", color=colors[i],
                fontsize=9, va="center", fontweight="semibold")
        rows += [{"depth": int(depth), "width": int(w), "mean": m, "sd": s}
                 for w, m, s in zip(widths, mu, sd)]

    base = df[df.model.isin(BASELINES)]
    if not base.empty:
        bi = min(len(colors) - 1, len(sorted(grid.depth.unique())))
        best = base.groupby("model")[metric].mean()
        ref = best.min() if metric in LOWER_IS_BETTER else best.max()
        bname = best.idxmin() if metric in LOWER_IS_BETTER else best.idxmax()
        ax.axhline(ref, color=colors[bi], lw=2, ls="--", zorder=2)
        ax.text(xs[0] - 0.35, ref, f"{bname} baseline {ref:.2f}", color=colors[bi],
                fontsize=9, va="bottom", fontweight="semibold")

    ax.set_xticks(xs); ax.set_xticklabels([int(w) for w in widths])
    ax.set_xlabel("hidden width")
    ax.set_ylabel(f"{metric} (days)")
    ax.set_xlim(xs[0] - 0.45, xs[-1] + 0.95)
    ax.set_title("Capacity sweep - width x depth vs the constant baseline",
                 loc="left")
    ax.text(0, 1.02, "bands are +/-1 SD over folds and seeds; anything above the "
                     "dashed line is worse than predicting a constant",
            transform=ax.transAxes, fontsize=9, color=t["muted"], va="bottom")
    ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, -0.30), fontsize=9)
    vs.save(fig, out, "fig6_capacity", pd.DataFrame(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/cv")
    ap.add_argument("--metric", default="rmse")
    ap.add_argument("--theme", default="light", choices=["light", "dark"])
    ap.add_argument("--out", default=None, help="default: <dir>/figures")
    a = ap.parse_args()

    d = Path(a.dir)
    out = Path(a.out) if a.out else d / "figures"
    t = vs.apply(a.theme)

    df = load_results(d)
    if a.metric not in df.columns:
        raise SystemExit(f"metric {a.metric!r} not in results; have "
                         f"{[c for c in df.columns if c not in ('model','seed','fold')]}")

    models = order_models(df, a.metric)
    if len(models) > 8:
        warnings.warn("palette is validated to 8 slots; folding the tail")
        models = models[:8]
    colors = t["series"][:len(models)]

    print(f"models (best first): {models}")
    fig_fold_distribution(df, models, colors, a.metric, t, out)
    fig_seed_stability(df, models, colors, a.metric, t, out)
    fig_vs_baseline(df, models, colors, a.metric, t, out)
    fig_pred_vs_actual(models, colors, t, out, d / "preds")
    fig_error_by_decile(models, colors, t, out, d / "preds")
    fig_capacity(df, t["series"], a.metric, t, out)
    print(f"\nfigures -> {out}")


if __name__ == "__main__":
    main()
