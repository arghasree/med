#!/usr/bin/env python
"""Figures for the weighted-loss grid search. Reads what cv_weighted.py wrote;
refits nothing.

  w1 pareto        MAE_preterm vs MAE_term, one point per cell + the frontier
  w2 heatmaps      omega x R grids of preterm / term MAE, faceted by s
  w3 skill_vs_cstar the degenerate check - did the weighting teach anything?
  w4 bias_shift    measured bias vs the shift the q-quantile alone predicts
  w5 threshold     sensitivity / specificity as the knobs turn
  w6 weight_shapes w(y) for each (omega, s), over the actual GA distribution
  w7 fold_spread   per-fold preterm MAE for the cells worth keeping
  w8 pred_vs_true  neutral vs chosen cell, predictions against truth

Usage:
  python plots_weighted.py --dir results/weighted [--theme light]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import viz_style as vs
from preterm_subgroup import draw_box
from preterm_loss import preterm_weights_np, q_from_ratio

MARKERS = {1.0: "o", 1.5: "s", 2.0: "^", 3.0: "D"}


def omega_colors(t, omegas):
    """One palette slot per omega level. Four levels, four validated slots."""
    return {om: t["series"][i % len(t["series"])] for i, om in enumerate(omegas)}


def marker_for(R):
    return MARKERS.get(float(R), "v")


def pareto_mask(x, y):
    """True where no other point is <= on both axes and < on at least one.

    Both axes are errors, so the frontier is the lower-left staircase. Anything
    behind it is strictly worse on both subgroups and there is no trade-off
    argument for keeping it.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.ones(len(x), bool)
    for i in range(len(x)):
        dominated = (x <= x[i]) & (y <= y[i]) & ((x < x[i]) | (y < y[i]))
        keep[i] = not dominated.any()
    return keep


# the theme is process-wide anyway - vs.apply() sets rcParams globally - so the
# caption helper reads it from here rather than threading it through every call
_T = vs.THEMES["light"]


def subtitle(ax, text):
    """Caption under the legend, above the axes. Every figure carries one."""
    ax.text(0, 1.01, text, transform=ax.transAxes, fontsize=9,
            color=_T["muted"], va="bottom")


# ------------------------------------------------------------------ W1 --
def fig_pareto(s, t, out):
    omegas = sorted(s.omega.unique())
    cols = omega_colors(t, omegas)
    fig, ax = plt.subplots(figsize=(7.4, 5.6))

    front = pareto_mask(s.mae_term, s.mae_preterm)
    f = s[front].sort_values("mae_term")
    ax.plot(f.mae_term, f.mae_preterm, "-", color=t["muted"], lw=1.4, zorder=1)

    for _, r in s.iterrows():
        on = bool(front[s.index.get_loc(r.name)])
        ax.scatter(r.mae_term, r.mae_preterm, marker=marker_for(r.ratio),
                   s=105 if on else 55, color=cols[r.omega], zorder=3,
                   edgecolors=t["primary"] if on else t["surface"],
                   linewidths=1.4 if on else 1.0, alpha=1.0 if on else 0.55)

    neu = s[(s.omega == 1) & (s.ratio == 1)]
    if len(neu):
        n0 = neu.iloc[0]
        ax.scatter(n0.mae_term, n0.mae_preterm, s=230, facecolors="none",
                   edgecolors=t["primary"], lw=1.8, zorder=4)
        ax.annotate("plain MAE\n(omega=1, R=1)", (n0.mae_term, n0.mae_preterm),
                    textcoords="offset points", xytext=(10, 10), fontsize=9,
                    color=t["primary"])

    # the constant baseline, so the frontier can be read against "no model"
    ax.scatter(s.cstar_mae_term.mean(), s.cstar_mae_preterm.mean(), marker="x",
               s=90, color=t["muted"], zorder=3, lw=2)
    ax.annotate("mean c* baseline", (s.cstar_mae_term.mean(), s.cstar_mae_preterm.mean()),
                textcoords="offset points", xytext=(8, -14), fontsize=9,
                color=t["muted"])

    ax.set_xlabel("MAE on term rows (days)")
    ax.set_ylabel("MAE on preterm rows (days)")
    subtitle(ax, "one point per grid cell; both axes are errors, so down-left is "
                 "better\nfilled ring = Pareto frontier; everything behind it is "
                 "strictly worse on both subgroups")
    h = [Line2D([], [], ls="", marker="o", markersize=9, markerfacecolor=cols[o],
                markeredgecolor=t["surface"], label=f"omega = {o:g}") for o in omegas]
    h += [Line2D([], [], ls="", marker=marker_for(R), markersize=8,
                 markerfacecolor=t["muted"], markeredgecolor=t["surface"],
                 label=f"R = {R:g}") for R in sorted(s.ratio.unique())]
    ax.legend(handles=h, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.13),
              fontsize=9)
    vs.save(fig, out, "w1_pareto", s.assign(on_frontier=front)[
        ["cell", "omega", "ratio", "softness", "mae_preterm", "mae_term",
         "on_frontier"]])
    return front


# ------------------------------------------------------------------ W2 --
def fig_heatmaps(s, t, out, metrics=("mae_preterm", "mae_term")):
    """omega x R grids, one column per s, one row block per metric.

    omega = 1 is drawn once per metric and shared across the s columns: with the
    severity weight off, s cannot do anything, and pretending otherwise would
    invent structure.
    """
    ss = sorted(s.softness.unique())
    om = sorted(s.omega.unique())
    Rs = sorted(s.ratio.unique())
    nrow, ncol = len(metrics), len(ss)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol + 1.6, 3.0 * nrow + 1.4),
                             squeeze=False)

    for ri, metric in enumerate(metrics):
        lo, hi = s[metric].min(), s[metric].max()
        for ci, sv in enumerate(ss):
            ax = axes[ri][ci]
            M = np.full((len(om), len(Rs)), np.nan)
            for i, o in enumerate(om):
                for j, R in enumerate(Rs):
                    sel = s[(s.omega == o) & (s.ratio == R) &
                            ((s.softness == sv) | (s.omega == 1))]
                    if len(sel):
                        M[i, j] = sel[metric].mean()
            im = ax.imshow(M, cmap=vs.CMAP_SEQ, vmin=lo, vmax=hi,
                           aspect="auto", origin="lower")
            for i in range(len(om)):
                for j in range(len(Rs)):
                    if np.isnan(M[i, j]):
                        continue
                    rel = (M[i, j] - lo) / (hi - lo + 1e-12)
                    ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center",
                            fontsize=9, color="#ffffff" if rel > 0.55 else t["primary"])
            ax.set_xticks(range(len(Rs))); ax.set_xticklabels([f"{r:g}" for r in Rs])
            ax.set_yticks(range(len(om))); ax.set_yticklabels([f"{o:g}" for o in om])
            ax.grid(False)
            if ri == nrow - 1:
                ax.set_xlabel("R = a/b")
            if ci == 0:
                ax.set_ylabel(f"{metric}\n\nomega")
            ax.set_title(f"s = {sv:g} d", fontsize=10, color=t["secondary"])
        fig.colorbar(im, ax=axes[ri], fraction=0.025, pad=0.02,
                     label=f"{metric} (days)")

    fig.suptitle("Grid response: mean CV error by (omega, R), faceted by s",
                 x=0.008, ha="left", fontsize=12, fontweight="semibold")
    fig.text(0.008, 0.945, "darker = larger error; the omega = 1 row is shared "
                           "across facets because s is inert when the severity "
                           "weight is off",
             fontsize=9, color=t["muted"])
    vs.save(fig, out, "w2_heatmaps",
            s[["cell", "omega", "ratio", "softness", *metrics]])


# ------------------------------------------------------------------ W3 --
def fig_skill_vs_cstar(s, t, out):
    """The check that decides whether any of this meant anything.

    Increasing omega or R always improves preterm MAE for a while, because
    shifting every prediction down improves it. c* is the best pure shift, so
    only the part of the improvement that clears c* is attributable to the model
    having learned something about preterm patients.
    """
    d = s.sort_values("skill_vs_cstar_preterm")
    cols = omega_colors(t, sorted(s.omega.unique()))
    fig, ax = plt.subplots(figsize=(8.0, 0.30 * len(d) + 2.4))
    ypos = np.arange(len(d))
    for i, (_, r) in enumerate(d.iterrows()):
        ax.plot([0, r.skill_vs_cstar_preterm], [i, i], color=cols[r.omega], lw=2.2,
                zorder=2, solid_capstyle="butt")
        ax.scatter(r.skill_vs_cstar_preterm, i, s=52, color=cols[r.omega],
                   edgecolors=t["surface"], linewidths=1.1, zorder=3)
    ax.axvline(0, color=t["primary"], lw=1.4, zorder=1)
    ax.set_yticks(ypos)
    ax.set_yticklabels(d.cell, fontsize=8)
    ax.set_ylim(-0.7, len(d) - 0.3)
    ax.set_xlabel("c* preterm MAE  -  model preterm MAE   (days; positive = model wins)")
    ax.grid(axis="y", visible=False)
    subtitle(ax, "each cell against ITS OWN optimal constant c*, the weighted "
                 "q-quantile of the training targets\nleft of the line: the "
                 "weighting bought a constant shift and a shifted baseline "
                 "would have served just as well")
    vs.save(fig, out, "w3_skill_vs_cstar",
            d[["cell", "omega", "ratio", "softness", "mae_preterm",
               "cstar_mae_preterm", "skill_vs_cstar_preterm", "beats_cstar_preterm"]])


# ------------------------------------------------------------------ W4 --
def fig_bias_shift(s, t, out):
    """Directional asymmetry is supposed to bias predictions low, by design.

    The dashed curve is what R alone buys: the gap in days between the plain
    median of the training targets and the q-quantile they get pulled to. Points
    tracking it mean the model did exactly the shift and nothing else.
    """
    cols = omega_colors(t, sorted(s.omega.unique()))
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for _, r in s.iterrows():
        ax.scatter(r.ratio, r.bias, marker=marker_for(r.ratio), s=70,
                   color=cols[r.omega], edgecolors=t["surface"], linewidths=1.1,
                   zorder=3, alpha=0.9)
    shift = (s.assign(shift=s.cstar_const - s.median_const)
               .groupby("ratio")["shift"].mean())
    ax.plot(shift.index, shift.values, "--", color=t["muted"], lw=1.6, zorder=2,
            label="c* - median: the shift R alone buys")
    ax.axhline(0, color=t["primary"], lw=1.2, zorder=1)
    ax.set_xlabel("R = a/b   (over-prediction penalty relative to under-)")
    ax.set_ylabel("mean prediction bias (days)")
    ax.set_xticks(sorted(s.ratio.unique()))
    qs = [f"R={R:g} -> q={q_from_ratio(R):.2f}" for R in sorted(s.ratio.unique())]
    subtitle(ax, "negative bias is the intent, not a bug: asymmetry turns the "
                 "regressor into a q-quantile estimator\n" + ";  ".join(qs))
    ax.legend(loc="lower left", bbox_to_anchor=(0, -0.30), fontsize=9)
    vs.save(fig, out, "w4_bias_shift",
            s[["cell", "omega", "ratio", "softness", "bias", "bias_preterm",
               "bias_term", "cstar_const", "median_const"]])


# ------------------------------------------------------------------ W5 --
def fig_threshold(s, t, out):
    cols = omega_colors(t, sorted(s.omega.unique()))
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    for _, r in s.iterrows():
        ax.scatter(1 - r.specificity, r.sensitivity, marker=marker_for(r.ratio),
                   s=80, color=cols[r.omega], edgecolors=t["surface"],
                   linewidths=1.1, zorder=3, alpha=0.9)
    neu = s[(s.omega == 1) & (s.ratio == 1)]
    if len(neu):
        n0 = neu.iloc[0]
        ax.scatter(1 - n0.specificity, n0.sensitivity, s=230, facecolors="none",
                   edgecolors=t["primary"], lw=1.8, zorder=4)
        ax.annotate("plain MAE", (1 - n0.specificity, n0.sensitivity),
                    textcoords="offset points", xytext=(10, -4), fontsize=9)
    ax.plot([0, 1], [0, 1], "--", color=t["muted"], lw=1.2, zorder=1)
    ax.set_xlabel("1 - specificity  (false-alarm rate on term births)")
    ax.set_ylabel("sensitivity  (preterm births caught)")
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.03, 1.03)
    subtitle(ax, "the regressor used as a classifier: predicted GA thresholded "
                 "at tau = 259 d\nnot an ROC - each point is a different "
                 "objective at one fixed threshold, not one model swept")
    h = [Line2D([], [], ls="", marker="o", markersize=9, markerfacecolor=c,
                markeredgecolor=t["surface"], label=f"omega = {o:g}")
         for o, c in cols.items()]
    ax.legend(handles=h, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.13),
              fontsize=9)
    vs.save(fig, out, "w5_threshold",
            s[["cell", "omega", "ratio", "softness", "sensitivity", "specificity",
               "tp", "fp", "tn", "fn"]])


# ------------------------------------------------------------------ W6 --
def fig_weight_shapes(s, t, out, y_days, tau):
    """What the knobs actually do to each patient, over the real GA histogram."""
    omegas = [o for o in sorted(s.omega.unique()) if o > 1]
    softs = sorted(s.softness.unique())
    cols = omega_colors(t, sorted(s.omega.unique()))
    fig, axes = plt.subplots(1, len(softs), figsize=(3.5 * len(softs) + 1.0, 4.2),
                             sharey=True, squeeze=False)
    grid = np.linspace(min(y_days.min(), tau - 60), y_days.max(), 600)
    for ci, sv in enumerate(softs):
        ax = axes[0][ci]
        ax.hist(y_days, bins=28, color=t["grid"], zorder=0)
        ax2 = ax.twinx()
        for o in omegas:
            ax2.plot(grid, preterm_weights_np(grid, o, sv, tau), color=cols[o],
                     lw=2.0, zorder=3, label=f"omega = {o:g}")
        ax2.axhline(1.0, color=t["muted"], lw=1.0, ls=":", zorder=1)
        ax.axvline(tau, color=t["primary"], lw=1.3, ls="--", zorder=2)
        ax.set_title(f"s = {sv:g} d", fontsize=10, color=t["secondary"])
        ax.set_xlabel("gestational age (days)")
        ax2.set_ylim(0.8, max(omegas) + 0.3)
        ax.grid(False); ax2.grid(False)
        if ci == 0:
            ax.set_ylabel("patients (histogram)")
        if ci == len(softs) - 1:
            ax2.set_ylabel("loss weight w(y)")
            ax2.legend(fontsize=9, loc="upper right")
    fig.suptitle("What the severity weight does to each patient",
                 x=0.008, ha="left", fontsize=12, fontweight="semibold")
    fig.text(0.008, 0.93, f"dashed vertical = tau = {tau:.0f} d; w depends on the "
                          f"TRUE target only, which is what keeps the loss convex "
                          f"in the prediction",
             fontsize=9, color=t["muted"])
    tab = pd.DataFrame([{"omega": o, "s": sv, "y_days": float(g),
                         "w": float(preterm_weights_np([g], o, sv, tau)[0])}
                        for o in omegas for sv in softs
                        for g in np.arange(190, 300, 5)])
    vs.save(fig, out, "w6_weight_shapes", tab)


# ------------------------------------------------------------------ W7 --
def fig_fold_spread(df, s, t, out, k=6):
    """Per-fold preterm MAE for the cells worth arguing about.

    With 5 folds a cell is 5 points. The spread is wide enough that adjacent
    cells in the ranking are not distinguishable - which is the point of showing
    it rather than the cell means alone.
    """
    keep = list(s.sort_values("mae_preterm").cell.head(k))
    neutral = s[(s.omega == 1) & (s.ratio == 1)].cell.tolist()
    for c in neutral:
        if c not in keep:
            keep.append(c)
    cols = omega_colors(t, sorted(s.omega.unique()))
    order = s[s.cell.isin(keep)].sort_values("mae_preterm").cell.tolist()

    fig, ax = plt.subplots(figsize=(8.2, 0.55 * len(order) + 2.4))
    rng = np.random.default_rng(0)
    for i, c in enumerate(order):
        v = df.loc[df.cell == c, "mae_preterm"].dropna().values
        om = s.loc[s.cell == c, "omega"].iloc[0]
        draw_box(ax, i, v, cols[om], t, horizontal=True, width=0.55)
        ax.scatter(v, i + rng.uniform(-0.13, 0.13, len(v)), s=24, zorder=4,
                   color=cols[om], edgecolors=t["surface"], linewidths=1.0)
        cs = df.loc[df.cell == c, "cstar_mae_preterm"].mean()
        ax.scatter(cs, i, marker="|", s=260, color=t["primary"], zorder=5, lw=2)
        ax.text(0.995, i, f"{v.mean():.2f}", ha="right", va="center", fontsize=9,
                color=t["secondary"], transform=ax.get_yaxis_transform(), zorder=6)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order, fontsize=9)
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.set_xlabel("preterm MAE (days)")
    ax.grid(axis="y", visible=False)
    subtitle(ax, "one point per validation fold (5 folds, 1 seed); label is the "
                 "mean\nvertical tick = that cell's own c* constant baseline; "
                 "boxes overlapping it are not evidence of learning")
    vs.save(fig, out, "w7_fold_spread",
            df[df.cell.isin(order)][["cell", "fold", "mae_preterm",
                                     "cstar_mae_preterm"]])


# ------------------------------------------------------------------ W8 --
def fig_pred_vs_true(s, t, out, preds_dir, tau):
    """Where the shift actually lands, patient by patient."""
    best = s.sort_values("mae_preterm").iloc[0]
    neu = s[(s.omega == 1) & (s.ratio == 1)]
    panels = ([(neu.iloc[0].cell, "plain MAE (omega=1, R=1)")] if len(neu) else [])
    panels.append((best.cell, f"best preterm MAE: {best.cell}"))

    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels) + 0.8, 4.8),
                             sharex=True, sharey=True, squeeze=False)
    for ci, (cell, label) in enumerate(panels):
        ax = axes[0][ci]
        files = sorted(preds_dir.glob(f"{cell}_f*.npz"))
        yt = np.concatenate([np.load(f)["y_true"] for f in files])
        yp = np.concatenate([np.load(f)["y_pred"] for f in files])
        pt = yt < tau
        lim = [min(yt.min(), yp.min()) - 4, max(yt.max(), yp.max()) + 4]
        ax.plot(lim, lim, "--", color=t["muted"], lw=1.2, zorder=1)
        ax.axvline(tau, color=t["primary"], lw=1.0, ls=":", zorder=1)
        ax.axhline(tau, color=t["primary"], lw=1.0, ls=":", zorder=1)
        ax.scatter(yt[~pt], yp[~pt], s=30, color=t["series"][0], alpha=0.75,
                   edgecolors=t["surface"], linewidths=0.8, zorder=3, label="term")
        ax.scatter(yt[pt], yp[pt], s=34, color=t["series"][1], alpha=0.9,
                   edgecolors=t["surface"], linewidths=0.8, zorder=4, label="preterm")
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_title(label, fontsize=10, color=t["secondary"])
        ax.set_xlabel("true GA (days)")
        if ci == 0:
            ax.set_ylabel("predicted GA (days)")
            ax.legend(fontsize=9, loc="upper left")
    fig.suptitle("Predictions against truth, pooled over the 5 folds",
                 x=0.008, ha="left", fontsize=12, fontweight="semibold")
    fig.text(0.008, 0.925, f"dotted lines are tau = {tau:.0f} d: the lower-right "
                           f"quadrant is missed preterm births, the ones the "
                           f"asymmetry is meant to move",
             fontsize=9, color=t["muted"])
    vs.save(fig, out, "w8_pred_vs_true", None)


# ----------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/weighted")
    ap.add_argument("--theme", default="light", choices=["light", "dark"])
    ap.add_argument("--out", default=None, help="default: <dir>/figures")
    a = ap.parse_args()

    d = Path(a.dir)
    out = Path(a.out) if a.out else d / "figures"
    global _T
    t = _T = vs.apply(a.theme)

    df = pd.read_csv(d / "cv_weighted_folds.csv")
    s = pd.read_csv(d / "cv_weighted_cells.csv")
    tau = float(df.tau.iloc[0])

    files = sorted((d / "preds").glob("*_f*.npz"))
    y_all = np.concatenate([np.load(f)["y_true"] for f in files[:5]])

    print(f"{len(s)} cells x {df.fold.nunique()} folds, tau = {tau:.0f} d")
    front = fig_pareto(s, t, out)
    fig_heatmaps(s, t, out)
    fig_skill_vs_cstar(s, t, out)
    fig_bias_shift(s, t, out)
    fig_threshold(s, t, out)
    fig_weight_shapes(s, t, out, y_all, tau)
    fig_fold_spread(df, s, t, out)
    fig_pred_vs_true(s, t, out, d / "preds", tau)

    won = s[s.skill_vs_cstar_preterm > 0]
    print(f"\ncells on the Pareto frontier: {int(front.sum())} of {len(s)}")
    print(f"cells beating their own c* on preterm MAE: {len(won)} of {len(s)}")
    if len(won):
        print(won.sort_values("skill_vs_cstar_preterm", ascending=False)
                 [["cell", "mae_preterm", "cstar_mae_preterm",
                   "skill_vs_cstar_preterm"]].head(8).round(3).to_string(index=False))
    else:
        print("  none - on this data the weighting bought a constant shift "
              "and nothing more (doc section 9's degenerate case)")
    print(f"\nfigures -> {out}")


if __name__ == "__main__":
    main()
