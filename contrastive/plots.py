#!/usr/bin/env python
"""Figures for the contrastive experiment. Reads what run_full.py wrote;
refits nothing.

The analysis is about the SPREAD across 55 folds, not about seven means, so
every figure here draws the per-fold distribution and puts the mean on top of
it rather than in place of it.

  c1 design_compare      MAE overall / preterm / term for every design, with the
                         55-fold spread. The headline, and the only figure that
                         shows all three metrics side by side
  c2 paired_vs_d0        the core: per-fold paired differences against D0, one
                         panel per design x metric. Negative = better. A mean
                         that sits inside its own scatter is a null result and
                         this is where you see that
  c3 criterion           the pre-registered criterion drawn as its own accept
                         region: term worsening on x, preterm gain in units of
                         its own SD on y. A design either lands in the box or
                         it does not
  c4 router_quality      AUC, balanced accuracy, sensitivity, specificity per
                         design. The router is half the system and fails
                         differently from the heads
  c5 router_value        soft vs hard vs the single ridge with no router, per
                         design, against the constant and group-mean baselines.
                         Does the router earn its place on this representation?
  c6 heads_vs_groupmean  the head-only check: each ridge head against its
                         regime's training mean, on true-regime rows. If a head
                         cannot beat a constant it carries no within-regime
                         signal
  c7 collapse            embedding diagnostics: PCA components for 95% variance
                         and near-zero dimensions, per design and component

Designs are FACETED, not coloured: there are seven of them and viz_style's
palette is validated for four series. Colour is only ever used inside a panel,
for at most three categories.

Usage:
  python -m contrastive.plots --dir results/contrastive [--theme light]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import viz_style as vs  # noqa: E402

DESIGN_ORDER = ["D0", "D1_aug", "D1_noaug", "D2_aug", "D2_noaug",
                "D3_aug", "D3_noaug"]
HEADLINE = "soft"
JITTER = 0.14


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def subtitle(ax, text):
    ax.text(0.0, 1.02, text, transform=ax.transAxes, fontsize=9,
            color=plt.rcParams["axes.labelcolor"], va="bottom", ha="left")


def order_designs(names):
    known = [d for d in DESIGN_ORDER if d in set(names)]
    return known + sorted(set(names) - set(known))


def mean_sd(ax, x, values, t, color, horizontal=False, label_fmt="{:.2f}"):
    """Mean with a +/- 1 SD bar, drawn on top of the points, with the value."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return np.nan, np.nan
    m = float(v.mean())
    s = float(v.std(ddof=1)) if len(v) > 1 else 0.0
    ring = dict(zorder=5, color=color)
    if horizontal:
        ax.plot([m - s, m + s], [x, x], lw=2.0, solid_capstyle="round", **ring)
        ax.plot([m], [x], marker="o", ms=9, mec=t["surface"], mew=2.0, **ring)
    else:
        ax.plot([x, x], [m - s, m + s], lw=2.0, solid_capstyle="round", **ring)
        ax.plot([x], [m], marker="o", ms=9, mec=t["surface"], mew=2.0, **ring)
    return m, s


def paired_differences(fold_means, pred_type=HEADLINE,
                       metrics=("mae_overall", "mae_preterm", "mae_term",
                                "router_auc")):
    """Per-fold (design - D0) differences. The unit is one outer fold."""
    fm = fold_means[fold_means["pred_type"] == pred_type]
    base = fm[fm["design"] == "D0"]
    if base.empty:
        return pd.DataFrame()
    cols = ["partition", "fold"] + [m for m in metrics if m in fm.columns]
    out = []
    for design, grp in fm.groupby("design"):
        if design == "D0":
            continue
        m = grp[cols].merge(base[cols], on=["partition", "fold"],
                            suffixes=("", "_d0"))
        for metric in metrics:
            if metric not in fm.columns:
                continue
            d = m[metric] - m[f"{metric}_d0"]
            out.append(pd.DataFrame({"design": design, "metric": metric,
                                     "partition": m["partition"],
                                     "fold": m["fold"], "diff": d}))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


# --------------------------------------------------------------------------
# c1  design_compare
# --------------------------------------------------------------------------

def fig_design_compare(fold_means, t, out):
    fm = fold_means[fold_means["pred_type"] == HEADLINE]
    designs = order_designs(fm["design"].unique())
    metrics = [("mae_overall", "MAE, all test rows"),
               ("mae_preterm", "MAE, preterm rows"),
               ("mae_term", "MAE, term rows")]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8), sharey=True)
    rng = np.random.default_rng(0)
    rows = []
    for ax, (metric, title) in zip(axes, metrics):
        d0 = fm[(fm["design"] == "D0")][metric].mean()
        ax.axvline(d0, color=t["muted"], lw=1.5, ls=(0, (4, 3)), zorder=1)
        for i, design in enumerate(designs):
            v = fm[fm["design"] == design][metric]
            colour = t["series"][0] if design != "D0" else t["secondary"]
            val = np.asarray(v, float)
            val = val[~np.isnan(val)]
            if len(val):
                ax.scatter(val, i + rng.uniform(-JITTER, JITTER, len(val)),
                           s=14, color=t["muted"], alpha=0.30, linewidths=0.0,
                           zorder=2)
            m, s = mean_sd(ax, i, v, t, colour, horizontal=True)
            ax.annotate(f"{m:.1f}", (m, i), textcoords="offset points",
                        xytext=(0, 11), ha="center", fontsize=9,
                        color=t["primary"], zorder=6)
            rows.append({"design": design, "metric": metric,
                         "mean": m, "sd": s, "n_folds": int(len(val))})
        ax.set_title(title)
        ax.set_xlabel("days")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(designs)))
    axes[0].set_yticklabels(designs)
    axes[0].invert_yaxis()
    subtitle(axes[0], f"one point per outer fold; bar is mean +/- 1 SD; "
                      f"dashed line is D0. {HEADLINE} blend")
    fig.suptitle("Every design, the three MAEs, and the fold-to-fold spread",
                 x=0.005, ha="left", fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    vs.save(fig, out, "c1_design_compare", pd.DataFrame(rows))


# --------------------------------------------------------------------------
# c2  paired_vs_d0
# --------------------------------------------------------------------------

def fig_paired_vs_d0(fold_means, t, out):
    diffs = paired_differences(fold_means)
    if diffs.empty:
        print("  skipped c2: no D0 rows to pair against")
        return
    metrics = [("mae_preterm", "d MAE preterm (days)"),
               ("mae_term", "d MAE term (days)"),
               ("mae_overall", "d MAE overall (days)")]
    designs = [d for d in order_designs(diffs["design"].unique()) if d != "D0"]

    fig, axes = plt.subplots(len(designs), 3, sharex="col",
                             figsize=(12.0, 1.55 * len(designs) + 1.8))
    axes = np.atleast_2d(axes)
    rng = np.random.default_rng(1)
    rows = []
    for r, design in enumerate(designs):
        for c, (metric, xlabel) in enumerate(metrics):
            ax = axes[r, c]
            d = diffs[(diffs["design"] == design) & (diffs["metric"] == metric)]["diff"]
            v = np.asarray(d, float)
            v = v[~np.isnan(v)]
            ax.axvline(0.0, color=t["secondary"], lw=1.5, zorder=1)
            if len(v):
                ax.scatter(v, rng.uniform(-JITTER, JITTER, len(v)), s=16,
                           color=t["muted"], alpha=0.35, linewidths=0.0, zorder=2)
                m, s = mean_sd(ax, 0.0, v, t, t["series"][0], horizontal=True)
                won = float((v < 0).mean())
                ax.annotate(f"{m:+.2f} +/- {s:.2f}   won {won:.0%}",
                            (0.98, 0.86), xycoords="axes fraction", ha="right",
                            fontsize=9, color=t["primary"])
                rows.append({"design": design, "metric": metric, "mean": m,
                             "sd": s, "frac_won": won, "n_folds": int(len(v))})
            ax.set_ylim(-0.5, 0.5)
            ax.set_yticks([])
            ax.grid(axis="y", visible=False)
            if c == 0:
                ax.set_ylabel(design, rotation=0, ha="right", va="center",
                              fontsize=10, color=t["primary"], labelpad=12)
            if r == 0:
                ax.set_title(xlabel, fontsize=10)
            if r == len(designs) - 1:
                ax.set_xlabel("negative = better than D0")
    subtitle(axes[0, 0], "one point per outer fold, paired on the same fold")
    fig.suptitle("Paired per-fold differences against D0",
                 x=0.005, ha="left", fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    vs.save(fig, out, "c2_paired_vs_d0", pd.DataFrame(rows))


# --------------------------------------------------------------------------
# c3  criterion
# --------------------------------------------------------------------------

def fig_criterion(summary, t, out, criterion):
    s = summary[(summary["pred_type"] == HEADLINE)
                & (summary["design"] != "D0")].copy()
    need = {"d_mae_preterm_mean", "d_mae_preterm_sd", "d_mae_term_mean"}
    if s.empty or not need.issubset(s.columns):
        print("  skipped c3: summary has no paired columns")
        return
    limit = float(criterion.get("term_mae_max_worsening_days", 2.0))
    s["gain_in_sd"] = s["d_mae_preterm_mean"] / s["d_mae_preterm_sd"]

    fig, ax = plt.subplots(figsize=(8.6, 6.0))
    xlo = min(-1.0, float(s["d_mae_term_mean"].min()) - 0.8)
    xhi = max(limit + 1.0, float(s["d_mae_term_mean"].max()) + 0.8)
    ylo = min(-2.0, float(s["gain_in_sd"].min()) - 0.4)
    yhi = max(1.0, float(s["gain_in_sd"].max()) + 0.4)

    # The accept region: term worsening at most `limit`, preterm gain steeper
    # than one SD of its own paired differences.
    ax.add_patch(plt.Rectangle((xlo, ylo), limit - xlo, -1.0 - ylo,
                               facecolor=t["series"][2], alpha=0.10,
                               edgecolor="none", zorder=0))
    ax.axvline(limit, color=t["muted"], lw=1.5, ls=(0, (4, 3)), zorder=1)
    ax.axhline(-1.0, color=t["muted"], lw=1.5, ls=(0, (4, 3)), zorder=1)
    ax.axhline(0.0, color=t["secondary"], lw=1.2, zorder=1)

    rows = []
    for _, r in s.iterrows():
        met = bool(r.get("meets_criterion", False))
        colour = t["series"][5] if met else t["series"][7]
        ax.plot([r["d_mae_term_mean"]], [r["gain_in_sd"]],
                marker="o" if met else "X", ms=11, color=colour,
                mec=t["surface"], mew=2.0, zorder=4)
        ax.annotate(f"  {r['design']} ({'MET' if met else 'not met'})",
                    (r["d_mae_term_mean"], r["gain_in_sd"]), fontsize=9,
                    color=t["primary"], va="center", zorder=5)
        rows.append({"design": r["design"],
                     "d_mae_term_mean": r["d_mae_term_mean"],
                     "d_mae_preterm_mean": r["d_mae_preterm_mean"],
                     "d_mae_preterm_sd": r["d_mae_preterm_sd"],
                     "gain_in_sd": r["gain_in_sd"], "meets_criterion": met})

    ax.text(xlo + 0.15, ylo + 0.12, "accept region", fontsize=9,
            color=t["secondary"])
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.set_xlabel(f"mean paired d MAE term (days)   ->  worse; limit +{limit:g}")
    ax.set_ylabel("mean paired preterm gain, in units of its own SD\n"
                  "->  better (must be steeper than -1)")
    ax.set_title("The pre-registered criterion, drawn")
    subtitle(ax, criterion.get("text", ""))
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=9,
                              color=t["series"][5], label="criterion MET"),
                       Line2D([], [], marker="X", ls="", ms=9,
                              color=t["series"][7], label="not met")],
              loc="upper right")
    fig.tight_layout()
    vs.save(fig, out, "c3_criterion", pd.DataFrame(rows))


# --------------------------------------------------------------------------
# c4  router_quality
# --------------------------------------------------------------------------

def fig_router_quality(fold_means, t, out):
    fm = fold_means[fold_means["pred_type"] == HEADLINE]
    metrics = [("router_auc", "AUC"), ("router_balacc", "balanced accuracy"),
               ("router_sens", "sensitivity"), ("router_spec", "specificity")]
    metrics = [(m, lab) for m, lab in metrics if m in fm.columns]
    if not metrics:
        print("  skipped c4: no router columns")
        return
    designs = order_designs(fm["design"].unique())

    fig, axes = plt.subplots(1, len(metrics), figsize=(3.4 * len(metrics), 4.8),
                             sharey=True)
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(2)
    rows = []
    for ax, (metric, label) in zip(axes, metrics):
        ax.axvline(0.5, color=t["muted"], lw=1.5, ls=(0, (4, 3)), zorder=1)
        for i, design in enumerate(designs):
            v = np.asarray(fm[fm["design"] == design][metric], float)
            v = v[~np.isnan(v)]
            if len(v):
                ax.scatter(v, i + rng.uniform(-JITTER, JITTER, len(v)), s=14,
                           color=t["muted"], alpha=0.30, linewidths=0.0, zorder=2)
            m, s = mean_sd(ax, i, v, t, t["series"][0], horizontal=True)
            ax.annotate(f"{m:.2f}", (m, i), textcoords="offset points",
                        xytext=(0, 11), ha="center", fontsize=9,
                        color=t["primary"], zorder=6)
            rows.append({"design": design, "metric": metric, "mean": m, "sd": s})
        ax.set_title(label)
        ax.set_xlim(0.0, 1.0)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(designs)))
    axes[0].set_yticklabels(designs)
    axes[0].invert_yaxis()
    subtitle(axes[0], "one point per outer fold; dashed line is chance")
    fig.suptitle("Router quality by representation", x=0.005, ha="left",
                 fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    vs.save(fig, out, "c4_router_quality", pd.DataFrame(rows))


# --------------------------------------------------------------------------
# c5  router_value
# --------------------------------------------------------------------------

def fig_router_value(fold_means, t, out):
    want = ["soft", "hard", "single_ridge"]
    fm = fold_means[fold_means["pred_type"].isin(want)]
    if fm.empty:
        print("  skipped c5: no prediction types to compare")
        return
    designs = order_designs(fm["design"].unique())
    const = fold_means[fold_means["pred_type"] == "constant"]["mae_overall"].mean()
    gm = fold_means[fold_means["pred_type"] == "groupmean_soft"]["mae_overall"].mean()

    fig, ax = plt.subplots(figsize=(11.0, 5.4))
    width = 0.26
    rows = []
    for j, ptype in enumerate(want):
        colour = t["series"][j]
        for i, design in enumerate(designs):
            v = np.asarray(fm[(fm["design"] == design)
                              & (fm["pred_type"] == ptype)]["mae_overall"], float)
            v = v[~np.isnan(v)]
            if not len(v):
                continue
            x = i + (j - 1) * width
            m, s = mean_sd(ax, x, v, t, colour)
            rows.append({"design": design, "pred_type": ptype, "mean": m,
                         "sd": s, "n_folds": int(len(v))})

    if not np.isnan(const):
        ax.axhline(const, color=t["muted"], lw=1.5, ls=(0, (4, 3)), zorder=1)
        ax.annotate(f"constant baseline {const:.1f} d", (len(designs) - 0.4, const),
                    textcoords="offset points", xytext=(0, 5), ha="right",
                    fontsize=9, color=t["secondary"])
    if not np.isnan(gm):
        ax.axhline(gm, color=t["muted"], lw=1.5, ls=(0, (1, 3)), zorder=1)
        ax.annotate(f"group-mean heads {gm:.1f} d", (len(designs) - 0.4, gm),
                    textcoords="offset points", xytext=(0, 5), ha="right",
                    fontsize=9, color=t["secondary"])

    ax.set_xticks(range(len(designs)))
    ax.set_xticklabels(designs)
    ax.set_ylabel("MAE, all test rows (days)")
    ax.set_title("Does the router earn its place on this representation?")
    subtitle(ax, "mean +/- 1 SD over outer folds; single ridge uses no router")
    ax.legend(handles=[Line2D([], [], marker="o", ls="-", lw=2, ms=9,
                              color=t["series"][j], label=p)
                       for j, p in enumerate(want)], loc="best")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    vs.save(fig, out, "c5_router_value", pd.DataFrame(rows))


# --------------------------------------------------------------------------
# c6  heads_vs_groupmean
# --------------------------------------------------------------------------

def fig_heads_vs_groupmean(fold_means, t, out):
    fm = fold_means[fold_means["pred_type"] == HEADLINE]
    pairs = [("mae_head_preterm_on_preterm", "mae_groupmean_preterm_on_preterm",
              "preterm head, on true preterm rows"),
             ("mae_head_term_on_term", "mae_groupmean_term_on_term",
              "term head, on true term rows")]
    pairs = [p for p in pairs if p[0] in fm.columns and p[1] in fm.columns]
    if not pairs:
        print("  skipped c6: no head-only columns")
        return
    designs = order_designs(fm["design"].unique())

    fig, axes = plt.subplots(1, len(pairs), figsize=(6.4 * len(pairs), 5.2),
                             sharey=True)
    axes = np.atleast_1d(axes)
    width = 0.19
    rows = []
    for ax, (head_col, gm_col, title) in zip(axes, pairs):
        for i, design in enumerate(designs):
            for j, (col, lab) in enumerate(((head_col, "ridge head"),
                                            (gm_col, "group mean"))):
                v = np.asarray(fm[fm["design"] == design][col], float)
                v = v[~np.isnan(v)]
                if not len(v):
                    continue
                m, s = mean_sd(ax, i + (j - 0.5) * 2 * width, v, t, t["series"][j])
                rows.append({"design": design, "panel": title, "series": lab,
                             "mean": m, "sd": s})
        ax.set_xticks(range(len(designs)))
        ax.set_xticklabels(designs, rotation=30, ha="right")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("MAE (days)")
    axes[0].legend(handles=[Line2D([], [], marker="o", ls="-", lw=2, ms=9,
                                   color=t["series"][j], label=lab)
                            for j, lab in enumerate(("ridge head", "group mean"))],
                   loc="best")
    subtitle(axes[0], "mean +/- 1 SD over outer folds; a head below its group "
                      "mean carries within-regime signal")
    fig.suptitle("Head-only check: does either head beat a constant?",
                 x=0.005, ha="left", fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    vs.save(fig, out, "c6_heads_vs_groupmean", pd.DataFrame(rows))


# --------------------------------------------------------------------------
# c7  collapse
# --------------------------------------------------------------------------

def fig_collapse(diags, t, out):
    if diags is None or diags.empty:
        print("  skipped c7: no collapse diagnostics")
        return
    diags = diags.copy()
    diags["label"] = np.where(diags["component"] == "shared", diags["design"],
                              diags["design"] + " / " + diags["component"])
    labels = sorted(diags["label"].unique())
    metrics = [("n_pca_components_95", "PCA components for 95% variance", (0, 17)),
               ("n_dims_std_below_rel", "near-zero embedding dims (of 16)", (0, 17))]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 0.36 * len(labels) + 3.0),
                             sharey=True)
    rng = np.random.default_rng(3)
    rows = []
    for ax, (metric, title, xlim) in zip(axes, metrics):
        if metric == "n_pca_components_95":
            ax.axvspan(0, 2.5, color=t["series"][7], alpha=0.08, zorder=0)
            ax.annotate("1-2 components dominate", (0.2, len(labels) - 0.4),
                        fontsize=9, color=t["secondary"])
        for i, lab in enumerate(labels):
            v = np.asarray(diags[diags["label"] == lab][metric], float)
            v = v[~np.isnan(v)]
            if len(v):
                ax.scatter(v + rng.uniform(-0.18, 0.18, len(v)),
                           i + rng.uniform(-JITTER, JITTER, len(v)), s=12,
                           color=t["muted"], alpha=0.22, linewidths=0.0, zorder=2)
            m, s = mean_sd(ax, i, v, t, t["series"][0], horizontal=True)
            rows.append({"label": lab, "metric": metric, "mean": m, "sd": s})
        ax.set_title(title)
        ax.set_xlim(*xlim)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(labels)))
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    subtitle(axes[0], "one point per fold x seed; bar is mean +/- 1 SD")
    fig.suptitle("Is the embedding actually 16-dimensional?", x=0.005, ha="left",
                 fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    vs.save(fig, out, "c7_collapse", pd.DataFrame(rows))


# --------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="results/contrastive")
    ap.add_argument("--out", default=None, help="default: <dir>/figures")
    ap.add_argument("--theme", choices=("light", "dark"), default="light")
    args = ap.parse_args(argv)

    d = Path(args.dir)
    out = Path(args.out) if args.out else d / "figures"
    missing = [f for f in ("fold_means.csv", "summary.csv") if not (d / f).exists()]
    if missing:
        raise SystemExit(
            f"{missing} not found in {d}. Run `python -m contrastive.run_full "
            f"--out {d}` first -- this script draws, it does not fit.")

    fold_means = pd.read_csv(d / "fold_means.csv")
    summary = pd.read_csv(d / "summary.csv")
    diags = (pd.read_csv(d / "collapse_diagnostics.csv")
             if (d / "collapse_diagnostics.csv").exists() else pd.DataFrame())
    criterion = {}
    if (d / "config.json").exists():
        with open(d / "config.json") as fh:
            criterion = json.load(fh).get("criterion", {})

    t = vs.apply(args.theme)
    print(f"drawing from {d} -> {out}  (theme {args.theme})")
    fig_design_compare(fold_means, t, out)
    fig_paired_vs_d0(fold_means, t, out)
    fig_criterion(summary, t, out, criterion)
    fig_router_quality(fold_means, t, out)
    fig_router_value(fold_means, t, out)
    fig_heads_vs_groupmean(fold_means, t, out)
    fig_collapse(diags, t, out)
    print(f"done -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
