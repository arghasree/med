#!/usr/bin/env python
"""Figures for the logistic-regression soft router. Reads what logreg_router.py
wrote; refits nothing.

    yhat = (1 - p) * f_base + p * f_head1,   p = P(term | x)

  l1 system_compare     every system side by side - MAE, weighted loss and
                        accuracy - with the per-fold spread and both ceilings
  l2 router_quality     is p any good? Held-out ROC and the reliability curve.
                        The blend can only be as good as this
  l3 weight_dist        where p actually lands: its distribution by true class,
                        and against true GA. Tells you whether the router is
                        blending or effectively selecting
  l4 blend_anatomy      the blend drawn per row: the segment from f_base to
                        f_head1, the blended answer on it, and the truth
  l5 pred_vs_true       the three predictions against the truth, with the tau
                        quadrants counted - where the accuracy comes from
  l6 temperature        the (C, T) sensitivity surface. T -> 0 is `hard`, T = 1
                        is `soft`, T -> inf is `avg`: one axis, all three systems
  l7 gain_decomposition per-row change in error against the base model, and the
                        rows the blend rescued or broke at tau
  l8 coefficients       what the router reads: the logistic coefficients, with
                        the fold-to-fold spread
  l9 latent_map         p drawn on the latent plane, with head 1's training rows
                        marked - does the router's probability follow the
                        geometry the other routers used?
  l10 subgroup          preterm and term scored separately, plus sensitivity and
                        specificity. The objective is asymmetric, so the pooled
                        numbers in l1 are not the whole result

Usage:
  python plots_logreg.py --dir results/logreg [--fold 0] [--theme light]
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from sklearn.metrics import roc_auc_score, roc_curve

import viz_style as vs

# components first, then the controls, then the system, then the references,
# then the two ceilings. The order IS the argument.
ORDER = ["base", "head1", "avg", "hard", "soft", "soft_alt", "p_flipped",
         "margin", "routed", "class_oracle", "oracle"]
LABEL = {"base": "f_base  (base model)", "head1": "f_head1  (head 1)",
         "avg": "avg  (p = 0.5, control)",
         "hard": "hard switch  (p > 0.5 -> head 1)",
         "soft": "soft blend  (new)", "soft_alt": "soft, other feature space",
         "p_flipped": "p on the other model (check)",
         "margin": "margin router", "routed": "trust region",
         "class_oracle": "true-label blend (ceiling)",
         "oracle": "best head per row (ceiling)"}
CEILINGS = ("class_oracle", "oracle")
_T = vs.THEMES["light"]


def subtitle(ax, text):
    """Caption under the title, above the axes. Every figure carries one."""
    ax.text(0, 1.01, text, transform=ax.transAxes, fontsize=9,
            color=_T["muted"], va="bottom")


def sys_color(t, name):
    """One hue for the new system, one for its two components, one for the
    ceilings; every reference and control is grey. Bars of the same measure are
    not a categorical scale and must not be painted like one."""
    return {"soft": t["series"][0], "soft_alt": t["series"][4],
            "base": t["series"][6], "head1": t["series"][1],
            "class_oracle": t["series"][2], "oracle": t["series"][2],
            }.get(name, t["muted"])


def present(df, col="system"):
    return [s for s in ORDER if s in set(df[col])]


# ------------------------------------------------------------------ L1 --
def fig_system_compare(folds, t, out):
    """Every system on the same three axes, with the folds it is made of.

    The bar is the mean over the 5 held-out folds and the dots are the folds.
    With 27 test rows a fold, the dots are the honest part of this picture: a
    bar whose dots straddle another bar's has not beaten it. The two ceilings
    are hatched, because they are not systems - they were computed with the
    answer in hand.
    """
    systems = present(folds)
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 0.46 * len(systems) + 2.8))
    rows = []
    for ax, (metric, label, lower) in zip(
            axes, [("mae", "MAE (days)", True),
                   ("wloss", "weighted pinball loss", True),
                   ("accuracy", "preterm accuracy at tau", False)]):
        ys = np.arange(len(systems))[::-1]
        for y, s in zip(ys, systems):
            v = folds[folds.system == s][metric].to_numpy(dtype=float)
            m = float(np.mean(v))
            ax.barh(y, m, height=0.6, color=sys_color(t, s), zorder=2,
                    edgecolor=t["surface"], linewidth=2,
                    hatch="///" if s in CEILINGS else None)
            ax.plot(v, np.full_like(v, y), "o", ms=4.5, color=t["surface"],
                    mec=t["primary"], mew=1.1, zorder=4, clip_on=False)
            ax.text(m, y, f"  {m:.2f}" if metric == "accuracy" else f"  {m:.1f}",
                    va="center", ha="left", fontsize=8.5, color=t["primary"],
                    zorder=5)
            rows.append({"system": s, "metric": metric, "mean": m,
                         "min_fold": float(v.min()), "max_fold": float(v.max()),
                         "sd": float(v.std(ddof=1)) if len(v) > 1 else np.nan})
        for ref, lab in [("base", "f_base"), ("avg", "avg")]:
            if ref in systems:
                x = float(folds[folds.system == ref][metric].mean())
                ax.axvline(x, color=t["muted"], lw=1.1,
                           ls=(0, (4, 3)) if ref == "base" else (0, (1, 2)),
                           zorder=1)
                ax.text(x, len(systems) - 0.3, f" {lab}", color=t["muted"],
                        fontsize=8, ha="left", va="bottom")
        ax.set_yticks(ys, [LABEL[s] for s in systems] if ax is axes[0]
                      else [""] * len(systems))
        ax.set_xlabel(label)
        ax.set_xlim(0, float(folds[metric].max()) * 1.24)
        ax.grid(axis="y", visible=False)
        ax.set_title("Error — lower is better" if lower
                     else "Correct side of tau — higher is better")
    subtitle(axes[0], "bar = mean of 5 held-out folds; dots = the folds")
    subtitle(axes[2], "hatched = ceiling, computed with the answer in hand")
    fig.tight_layout()
    vs.save(fig, out, "l1_system_compare", pd.DataFrame(rows))


# ------------------------------------------------------------------ L2 --
def fig_router_quality(routing, t, out, space):
    """Is p worth anything, and does it mean what it says?

    Left: the ROC of the logistic regression on the held-out rows. The blend is
    a weighted average with p as the weight, so a router at AUC 0.5 cannot help
    no matter how good the two models are - it would just be `avg` with noise.
    Right: the reliability curve. AUC only asks whether p ORDERS the rows; the
    blend uses its VALUE, so a router that is well-ordered but overconfident
    blends too hard and one that is underconfident never leaves `avg`. This is
    the panel that tells the two apart.
    """
    R = routing.copy()
    R["p_preterm"] = 1.0 - R.p_term
    y = R.preterm.astype(int).to_numpy()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.1))

    for k, g in R.groupby("fold"):
        yy = g.preterm.astype(int).to_numpy()
        if 0 < yy.sum() < len(yy):
            fpr, tpr, _ = roc_curve(yy, g.p_preterm)
            ax.plot(fpr, tpr, lw=1.1, color=t["muted"], alpha=0.75, zorder=2)
    fpr, tpr, _ = roc_curve(y, R.p_preterm)
    auc = float(roc_auc_score(y, R.p_preterm))
    ax.plot(fpr, tpr, lw=2.6, color=t["series"][0], zorder=4,
            label=f"pooled, AUC {auc:.3f}")
    ax.plot([0, 1], [0, 1], color=t["muted"], lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.001)
    ax.set_title("The router as a preterm classifier")
    ax.legend(loc="lower right", fontsize=9,
              handles=[Line2D([], [], color=t["series"][0], lw=2.6,
                              label=f"pooled, AUC {auc:.3f}"),
                       Line2D([], [], color=t["muted"], lw=1.1,
                              label="each held-out fold")])
    per = np.array([roc_auc_score(g.preterm.astype(int), g.p_preterm)
                    if 0 < g.preterm.sum() < len(g) else np.nan
                    for _, g in R.groupby("fold")], dtype=float)
    subtitle(ax, f"{space} features, {len(R)} held-out rows; per-fold AUC "
                 f"{np.nanmin(per):.2f}-{np.nanmax(per):.2f}")

    # reliability, quantile bins so every point carries the same weight
    nb = 5
    R["bin"] = pd.qcut(R.p_preterm, nb, labels=False, duplicates="drop")
    b = R.groupby("bin").agg(pred=("p_preterm", "mean"),
                             obs=("preterm", "mean"), n=("preterm", "size"))
    ax2.plot([0, 1], [0, 1], color=t["muted"], lw=1.2, ls=(0, (4, 3)), zorder=1,
             label="perfectly calibrated")
    ax2.plot(b.pred, b.obs, "-o", color=t["series"][0], zorder=3,
             mec=t["surface"], mew=1.4, label="observed")
    for _, r in b.iterrows():
        ax2.annotate(f"n={int(r.n)}", (r.pred, r.obs), textcoords="offset points",
                     xytext=(6, -11), fontsize=8, color=t["muted"])
    brier = float(np.mean((R.p_preterm - y) ** 2))
    ax2.set_xlabel("predicted P(preterm)"); ax2.set_ylabel("observed frequency")
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1)
    ax2.set_title("Does p mean what it says?")
    ax2.legend(loc="upper left", fontsize=9)
    subtitle(ax2, f"{nb} equal-count bins; Brier {brier:.3f}, base rate "
                  f"{y.mean():.2f}. Above the line = underconfident, "
                  f"below = overconfident")
    fig.tight_layout()
    tbl = b.reset_index().assign(auc=auc, brier=brier, space=space)
    vs.save(fig, out, "l2_router_quality", tbl)


# ------------------------------------------------------------------ L3 --
def fig_weight_dist(routing, t, out, tau):
    """Where p actually lands.

    Left: the distribution of p by true class. Two separated humps mean the
    blend is close to a selection rule in practice; one hump piled at 0.5 means
    it is close to `avg` and the l1 gap over `avg` has to be small.
    Right: p against true GA. p is a statement about which side of tau the row
    is on, so the orange points are the rows the classifier calls wrongly - a
    term birth given a low p, or a preterm birth given a high one. Under this
    orientation a low p sends the row to the base model and a high p sends it
    to head 1, so whether a wrong call actually costs anything depends on which
    model was better for that row: l7 is where that shows up in days.
    """
    R = routing
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9))
    bins = np.linspace(0, 1, 21)
    for m, lab, c in [(~R.preterm.astype(bool), "term (y >= tau)", t["series"][0]),
                      (R.preterm.astype(bool), "preterm (y < tau)", t["series"][1])]:
        ax.hist(R.p_term[m], bins=bins, color=c, alpha=0.72, zorder=2, label=lab)
    ax.axvline(0.5, color=t["muted"], lw=1.2, ls=(0, (4, 3)), zorder=3)
    ax.text(0.5, ax.get_ylim()[1], " p = 0.5: the row gets the plain average",
            fontsize=8, color=t["muted"], ha="left", va="top")
    ax.set_xlabel("p = P(term), the weight on f_head1")
    ax.set_ylabel("held-out rows")
    ax.set_title("How much blending actually happens")
    ax.legend(loc="upper center", fontsize=9)
    share = float(np.mean((R.p_term > 0.2) & (R.p_term < 0.8)))
    subtitle(ax, f"{share:.0%} of rows sit in 0.2 < p < 0.8, i.e. genuinely "
                 f"mixed rather than effectively selected")

    ax2.axhline(0.5, color=t["muted"], lw=1.0, ls=(0, (1, 2)), zorder=1)
    ax2.axvline(tau, color=t["muted"], lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax2.text(tau, 1.0, " tau", fontsize=8, color=t["muted"], va="top")
    wrong = ((R.y_true_days < tau) & (R.p_term > 0.5)) | \
            ((R.y_true_days >= tau) & (R.p_term <= 0.5))
    for m, lab, c in [(~wrong, "p calls the class correctly", t["series"][0]),
                      (wrong, "p calls the class wrongly", t["series"][7])]:
        ax2.plot(R.y_true_days[m], R.p_term[m], "o", ms=6, alpha=0.8, ls="none",
                 color=c, mec=t["surface"], mew=0.9, zorder=3, label=lab)
    ax2.set_xlabel("true gestational age (days)")
    ax2.set_ylabel("p = P(term)")
    ax2.set_ylim(-0.02, 1.02)
    ax2.set_title("The weight against the truth")
    ax2.legend(loc="lower right", fontsize=9)
    subtitle(ax2, f"{int(wrong.sum())} of {len(R)} rows get a weight built on "
                  f"the wrong class call; low p -> base, high p -> head 1")
    fig.tight_layout()
    vs.save(fig, out, "l3_weight_dist",
            R[["fold", "row", "y_true_days", "preterm", "p_term", "p_term_alt",
               "p_term_latent", "p_term_raw"]])


# ------------------------------------------------------------------ L4 --
def fig_blend_anatomy(routing, t, out, tau):
    """The blend itself, drawn one row at a time.

    Each vertical segment spans the two models' predictions for one held-out
    subject: f_base at one end, f_head1 at the other. The filled dot is where p
    put the answer on that segment, and the cross is the truth. Rows are sorted
    by p, so the answer should slide from the f_base end on the left (p ~ 0) to
    the f_head1 end on the right (p ~ 1) - that motion IS the router, and if the
    dots do not slide, p is not doing anything.

    The tau line is the decision boundary: a segment that straddles it is a row
    where the blend weight decides the classification outright.
    """
    R = routing.sort_values("p_term").reset_index(drop=True)
    x = np.arange(len(R))
    fig, ax = plt.subplots(figsize=(13.4, 5.6))
    straddle = ((R.f_base_days < tau) != (R.f_head1_days < tau))

    ax.vlines(x, np.minimum(R.f_base_days, R.f_head1_days),
              np.maximum(R.f_base_days, R.f_head1_days),
              color=np.where(straddle, t["series"][3], t["grid"]),
              lw=2.2, zorder=1)
    ax.plot(x, R.f_base_days, "_", ms=7, color=t["series"][6], zorder=3,
            ls="none", label="f_base (base)")
    ax.plot(x, R.f_head1_days, "_", ms=7, color=t["series"][1], zorder=3,
            ls="none", label="f_head1 (head 1)")
    ax.plot(x, R.soft_days, "o", ms=5.5, color=t["series"][0], zorder=5,
            mec=t["surface"], mew=0.8, ls="none",
            label="(1-p) f_base + p f_head1")
    ax.plot(x, R.y_true_days, "x", ms=6, color=t["primary"], alpha=0.75,
            zorder=4, ls="none", mew=1.3, label="true GA")
    ax.axhline(tau, color=t["muted"], lw=1.3, ls=(0, (4, 3)), zorder=2)
    ax.text(len(R) - 0.5, tau, f" tau = {tau:.0f} d", fontsize=8,
            color=t["muted"], va="bottom", ha="right")

    ax.set_xlim(-1, len(R))
    ax.set_xlabel("held-out subject, sorted by p — f_base end (p ~ 0) on the "
                  "left, f_head1 end (p ~ 1) on the right")
    ax.set_ylabel("gestational age (days)")
    ax.set_xticks([])
    ax.set_title("What the blend does to every row")
    ax.legend(ncol=4, loc="upper left", fontsize=9)
    top = ax.secondary_xaxis("top")
    ticks = np.linspace(0, len(R) - 1, 6).astype(int)
    top.set_xticks(ticks, [f"{R.p_term.iloc[i]:.2f}" for i in ticks], fontsize=8)
    top.set_xlabel("p at that position", fontsize=9)
    subtitle(ax, f"{int(straddle.sum())} of {len(R)} segments straddle tau "
                 f"(highlighted): on those rows p decides the classification, "
                 f"not the models")
    fig.tight_layout()
    vs.save(fig, out, "l4_blend_anatomy",
            R[["fold", "row", "p_term", "f_base_days", "f_head1_days",
               "soft_days", "y_true_days", "shift_days"]])


# ------------------------------------------------------------------ L5 --
def fig_pred_vs_true(routing, t, out, tau):
    """The three predictions against the truth, with the tau quadrants counted.

    Same axes three times so the panels can be read against each other. The two
    grey quadrants are the errors that matter clinically: bottom-right is a
    term birth called preterm (a false alarm), top-left is a preterm birth
    called term (a miss, the expensive one). The counts in the corners are the
    confusion matrix the accuracy column in l1 summarises.
    """
    cols = [("f_base_days", "f_base: the base model", t["series"][6]),
            ("f_head1_days", "f_head1: head 1", t["series"][1]),
            ("soft_days", "the blend", t["series"][0])]
    R = routing
    lo = float(min(R.y_true_days.min(), R[[c for c, _, _ in cols]].min().min()))
    hi = float(max(R.y_true_days.max(), R[[c for c, _, _ in cols]].max().max()))
    pad = (hi - lo) * 0.06
    lim = (lo - pad, hi + pad)
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.2), sharex=True, sharey=True)
    rows = []
    for ax, (col, title, c) in zip(axes, cols):
        ax.add_patch(Rectangle((lim[0], lim[0]), tau - lim[0], tau - lim[0],
                               color=t["grid"], alpha=0.45, zorder=0))
        ax.add_patch(Rectangle((tau, tau), lim[1] - tau, lim[1] - tau,
                               color=t["grid"], alpha=0.45, zorder=0))
        ax.plot(lim, lim, color=t["muted"], lw=1.2, zorder=1)
        ax.axvline(tau, color=t["muted"], lw=1.1, ls=(0, (4, 3)), zorder=1)
        ax.axhline(tau, color=t["muted"], lw=1.1, ls=(0, (4, 3)), zorder=1)
        ok = (R[col] < tau) == (R.y_true_days < tau)
        ax.plot(R.y_true_days[ok], R[col][ok], "o", ms=6, alpha=0.8, ls="none",
                color=c, mec=t["surface"], mew=0.9, zorder=3)
        ax.plot(R.y_true_days[~ok], R[col][~ok], "o", ms=6.5, alpha=0.95,
                ls="none", color=t["series"][7], mec=t["surface"], mew=0.9,
                zorder=4)
        tp = int(((R.y_true_days < tau) & (R[col] < tau)).sum())
        fn = int(((R.y_true_days < tau) & (R[col] >= tau)).sum())
        tn = int(((R.y_true_days >= tau) & (R[col] >= tau)).sum())
        fp = int(((R.y_true_days >= tau) & (R[col] < tau)).sum())
        for (xx, yy, n, lab, ha, va) in [
                (lim[0], lim[0], tp, "preterm caught", "left", "bottom"),
                (lim[0], lim[1], fn, "MISSED preterm", "left", "top"),
                (lim[1], lim[1], tn, "term correct", "right", "top"),
                (lim[1], lim[0], fp, "false alarm", "right", "bottom")]:
            ax.text(xx, yy, f" {n} {lab} ", fontsize=8.5, ha=ha, va=va,
                    color=(t["primary"] if lab.startswith("MISSED")
                           else t["muted"]),
                    fontweight="semibold" if lab.startswith("MISSED") else "normal")
        ax.set_xlim(*lim); ax.set_ylim(*lim)
        ax.set_xlabel("true GA (days)")
        ax.set_title(title)
        rows.append({"model": col, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                     "accuracy": (tp + tn) / len(R),
                     "mae": float(np.abs(R[col] - R.y_true_days).mean())})
    axes[0].set_ylabel("predicted GA (days)")
    subtitle(axes[0], "orange = wrong side of tau; grey quadrants are the errors")
    subtitle(axes[2], "all 5 held-out folds pooled")
    fig.tight_layout()
    vs.save(fig, out, "l5_pred_vs_true", pd.DataFrame(rows))


# ------------------------------------------------------------------ L6 --
def fig_temperature(sweep, folds, t, out, cfg):
    """The temperature axis, which contains all three systems.

    p_T = sigmoid(logit(p) / T): T -> 0 is the hard switch, T = 1 is the blend
    that was run, T -> inf is the plain average. So the left panels answer the
    only interesting question about softness - whether T = 1 sits at a minimum,
    on a slope, or on a plateau - without anyone having to re-run anything.

    A SENSITIVITY DISPLAY. Every cell was scored on the same held-out folds as
    the headline, so the best cell is not a result and must not be reported as
    one.
    """
    S = sweep.copy()
    Chead = float(cfg.get("C", 1.0))
    Cs = sorted(S.C.unique())
    Cpick = min(Cs, key=lambda c: abs(c - Chead))
    finite = S[np.isfinite(S["T"]) & (S["T"] > 0)]

    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9))
    for ax, (metric, label, lower) in zip(
            axes[:2], [("mae", "MAE (days)", True),
                       ("accuracy", "accuracy at tau", False)]):
        g = (finite[finite.C == Cpick].groupby("T")[metric]
             .agg(["mean", "min", "max"]).reset_index())
        ax.fill_between(g["T"], g["min"], g["max"], color=t["series"][0],
                        alpha=0.16, zorder=1)
        ax.plot(g["T"], g["mean"], "-o", color=t["series"][0], zorder=3,
                mec=t["surface"], mew=1.2, label=f"blend at C = {Cpick:g}")
        for lim, lab, ls in [(0.0, "hard switch", (0, (1, 2))),
                             (np.inf, "avg (p = 0.5)", (0, (4, 3)))]:
            v = S[(S.C == Cpick) & ((S["T"] <= 0) if lim == 0
                                    else ~np.isfinite(S["T"]))][metric]
            if len(v):
                ax.axhline(float(v.mean()), color=t["muted"], lw=1.2, ls=ls,
                           zorder=2)
                ax.text(g["T"].min(), float(v.mean()), f" {lab}", fontsize=8,
                        color=t["muted"], va="bottom")
        base = float(folds[folds.system == "base"][metric].mean())
        ax.axhline(base, color=t["series"][6], lw=1.2, ls=(0, (6, 2)), zorder=2)
        ax.text(g["T"].max(), base, "f_base ", fontsize=8, ha="right",
                color=t["series"][6], va="bottom")
        ax.axvline(1.0, color=t["series"][1], lw=1.4, zorder=2)
        ax.text(1.0, ax.get_ylim()[1], " T = 1, the reported system", fontsize=8,
                color=t["series"][1], va="top")
        ax.set_xscale("log")
        ax.set_xlabel("temperature T   (left = harder, right = softer)")
        ax.set_ylabel(label)
        ax.set_title("Error — lower is better" if lower
                     else "Correct side of tau — higher is better")
    subtitle(axes[0], "line = mean of 5 folds, band = fold min-max")
    subtitle(axes[1], "a sensitivity display; the best cell is NOT a result")

    # the (C, T) surface, on the weighted loss the models were trained under
    ax = axes[2]
    M = (S.groupby(["C", "T"]).wloss.mean().reset_index()
         .pivot(index="C", columns="T", values="wloss"))
    im = ax.imshow(M.to_numpy(), aspect="auto", cmap=vs.CMAP_SEQ,
                   origin="lower", interpolation="nearest")
    ax.set_xticks(range(M.shape[1]),
                  ["hard" if c <= 0 else "avg" if not np.isfinite(c) else f"{c:g}"
                   for c in M.columns], fontsize=8, rotation=45)
    ax.set_yticks(range(M.shape[0]), [f"{c:g}" for c in M.index], fontsize=8)
    ax.set_xlabel("temperature T"); ax.set_ylabel("logistic C")
    ax.grid(False)
    ax.set_title("Weighted loss over the whole grid")
    j = list(M.columns).index(1.0) if 1.0 in list(M.columns) else None
    i = list(M.index).index(Cpick)
    if j is not None:
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                               edgecolor=t["primary"], lw=2.0, zorder=3))
    fig.colorbar(im, ax=ax, label="weighted pinball loss")
    subtitle(ax, "box = the reported cell, fixed before the run")
    fig.tight_layout()
    vs.save(fig, out, "l6_temperature", S)


# ------------------------------------------------------------------ L7 --
def fig_gain(routing, t, out, tau):
    """What the blend bought, row by row.

    Left: the change in absolute error against the base model, every held-out
    row, sorted. Bars below zero are rows the blend improved. A router that
    helps on average by hurting a few rows badly is a different object from one
    that helps a little everywhere, and only this panel tells them apart.
    Right: the same rows counted at tau - rescued (base wrong, blend right),
    broken (base right, blend wrong), and the two agreements. The diagonal is
    what the blend did not touch.
    """
    R = routing.copy()
    R["delta"] = R.soft_abs_err - R.f_base_abs_err
    S = R.sort_values("delta").reset_index(drop=True)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0),
                                  gridspec_kw={"width_ratios": [1.5, 1]})
    c = np.where(S.preterm.astype(bool), t["series"][1], t["series"][0])
    ax.bar(np.arange(len(S)), S.delta, color=c, width=1.0, zorder=2)
    ax.axhline(0, color=t["primary"], lw=1.0, zorder=3)
    ax.set_xlabel("held-out subject, sorted by the change")
    ax.set_ylabel("blend |error| − f_base |error|  (days)")
    ax.set_xticks([])
    ax.set_title("Row-level change against the base model")
    ax.legend(handles=[Line2D([], [], color=t["series"][1], lw=6, label="preterm"),
                       Line2D([], [], color=t["series"][0], lw=6, label="term")],
              loc="upper left", fontsize=9)
    better = float((S.delta < 0).mean())
    subtitle(ax, f"{better:.0%} of rows improved; mean "
                 f"{float(S.delta.mean()):+.2f} d, median "
                 f"{float(S.delta.median()):+.2f} d, worst "
                 f"{float(S.delta.max()):+.1f} d")

    cells = [[int((~R.base_correct & R.soft_correct).sum()),
              int((R.base_correct & R.soft_correct).sum())],
             [int((~R.base_correct & ~R.soft_correct).sum()),
              int((R.base_correct & ~R.soft_correct).sum())]]
    names = [["rescued", "both right"], ["both wrong", "broken"]]
    M = np.array(cells, dtype=float)
    ax2.imshow(M, cmap=vs.CMAP_SEQ, vmin=0, vmax=M.max() * 1.35, zorder=1)
    for i in range(2):
        for j in range(2):
            good = names[i][j] in ("rescued", "both right")
            ax2.text(j, i, f"{names[i][j]}\n{cells[i][j]}", ha="center",
                     va="center", fontsize=11,
                     color=t["primary"] if M[i, j] < M.max() * 0.6 else "#ffffff",
                     fontweight="semibold" if good else "normal")
    ax2.set_xticks([0, 1], ["f_base wrong", "f_base right"])
    ax2.set_yticks([0, 1], ["blend right", "blend wrong"])
    ax2.grid(False)
    ax2.set_title("Rows moved across tau")
    net = cells[0][0] - cells[1][1]
    subtitle(ax2, f"net {net:+d} rows over {len(R)}; the accuracy gap in l1 is "
                  f"exactly this number divided by {len(R)}")
    fig.tight_layout()
    tbl = pd.DataFrame([{"cell": names[i][j], "n": cells[i][j]}
                        for i in range(2) for j in range(2)])
    vs.save(fig, out, "l7_gain_decomposition", tbl)


# ------------------------------------------------------------------ L8 --
def fig_coefficients(coef, t, out, space):
    """What the router reads.

    One bar per feature: the mean logistic coefficient over the 5 folds, with
    the fold-to-fold range behind it. Positive pushes P(preterm) up, i.e. pushes
    p = P(term) DOWN, i.e. hands the row to f_base. A coefficient whose range
    crosses zero is not a finding at ~108 training rows, and the range is drawn
    precisely so that is visible rather than argued about.
    """
    C = coef[coef.space == space]
    g = (C.groupby("feature").coef.agg(["mean", "min", "max", "std"])
         .reset_index().sort_values("mean"))
    fig, ax = plt.subplots(figsize=(9.4, 0.32 * len(g) + 2.4))
    y = np.arange(len(g))
    stable = (np.sign(g["min"]) == np.sign(g["max"]))
    ax.hlines(y, g["min"], g["max"], color=t["grid"], lw=5, zorder=1)
    ax.barh(y, g["mean"], height=0.44, zorder=2, edgecolor=t["surface"], lw=1.5,
            color=np.where(stable, t["series"][0], t["muted"]))
    ax.axvline(0, color=t["primary"], lw=1.0, zorder=3)
    ax.set_yticks(y, g.feature, fontsize=8.5)
    ax.set_xlabel("logistic coefficient on P(preterm)  "
                  "→ positive sends the row to f_base")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"What the router reads — {space} features")
    subtitle(ax, "bar = mean of 5 folds, grey = fold min-max; grey bars have a "
                 "range that crosses zero and are not findings")
    fig.tight_layout()
    vs.save(fig, out, "l8_coefficients", g)


# ------------------------------------------------------------------ L9 --
def fig_latent_map(latent_dir, t, out, fold, tau):
    """p drawn on the latent plane the other routers measured distances in.

    Two panels of the same PCA projection of the standardised latent, fit on
    the training fold. Left: colour is p, so the router's probability field is
    visible as geometry - a good router shows a gradient across the plane
    rather than a wash. Right: colour is the truth, and the rows head 1 was
    trained on are ringed. Head 1 is reached by the HIGH-p rows here, so if the
    high-p region does not sit on top of those rings, the router is sending rows
    to a correction fitted somewhere else in the latent - exactly the failure
    the trust-region router was built to prevent.
    """
    f = np.load(Path(latent_dir) / f"fold{fold}.npz", allow_pickle=False)
    G_tr, G_te, p = f["G_tr"], f["G_te"], f["p_term"]
    y_te, y_tr = f["y_test"], f["y_train"]
    mu = G_tr.mean(axis=0)
    U, S, Vt = np.linalg.svd(G_tr - mu, full_matrices=False)
    proj = lambda A: (A - mu) @ Vt[:2].T
    A_tr, A_te = proj(G_tr), proj(G_te)
    var = (S ** 2 / (S ** 2).sum())[:2]
    dom = f["domain_pos_0"] if "domain_pos_0" in f.files else np.array([], int)

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.4), sharex=True,
                                  sharey=True)
    ax.plot(A_tr[:, 0], A_tr[:, 1], "o", ms=4, color=t["grid"], ls="none",
            zorder=1, label="training rows")
    sc = ax.scatter(A_te[:, 0], A_te[:, 1], c=p, cmap=vs.CMAP_SEQ, vmin=0, vmax=1,
                    s=62, zorder=3, edgecolor=t["surface"], linewidth=0.9)
    fig.colorbar(sc, ax=ax, label="p = P(term), the weight on f_head1")
    ax.set_title(f"Fold {fold}: the router's probability field")
    ax.set_xlabel(f"latent PC1 ({var[0]:.0%} of variance)")
    ax.set_ylabel(f"latent PC2 ({var[1]:.0%})")
    ax.legend(loc="upper left", fontsize=9)
    subtitle(ax, "dark = sent to f_head1 (head 1), light = sent to f_base")

    if len(dom):
        ax2.plot(A_tr[dom, 0], A_tr[dom, 1], "o", ms=11, mfc="none",
                 mec=t["series"][1], mew=1.6, ls="none", zorder=2,
                 label="head 1's training rows")
    ax2.plot(A_tr[:, 0], A_tr[:, 1], "o", ms=4, color=t["grid"], ls="none",
             zorder=1)
    for m, lab, c in [(y_te >= tau, "term", t["series"][0]),
                      (y_te < tau, "preterm", t["series"][1])]:
        ax2.plot(A_te[m, 0], A_te[m, 1], "o", ms=7.5, color=c, ls="none",
                 mec=t["surface"], mew=1.0, zorder=3, label=f"held-out {lab}")
    ax2.set_title("The truth, and what head 1 was trained on")
    ax2.set_xlabel(f"latent PC1 ({var[0]:.0%} of variance)")
    ax2.legend(loc="upper left", fontsize=9)
    subtitle(ax2, f"{len(dom)} of {len(A_tr)} training rows fed head 1 "
                  f"(the rows the base model got wrong)")
    fig.tight_layout()
    tbl = pd.DataFrame({"pc1": A_te[:, 0], "pc2": A_te[:, 1], "p_term": p,
                        "y_true_days": y_te, "fold": fold})
    vs.save(fig, out, "l9_latent_map", tbl)


# ----------------------------------------------------------------- L10 --
def fig_subgroup(folds, t, out):
    """The two subgroups, scored separately, plus the two clinical rates.

    The objective is deliberately asymmetric - preterm rows carry weight omega -
    so a pooled MAE is not the result. This is where a system that improves the
    headline by trading preterm accuracy for term accuracy is caught: it shows
    as a green bar going up while the orange one goes down, and the l1 panels
    would have hidden it.
    """
    systems = present(folds)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13.6,
                                                 0.46 * len(systems) + 2.8))
    rows = []
    for axis, pair, xlabel in [
            (ax, [("mae_preterm", "preterm rows", t["series"][1]),
                  ("mae_term", "term rows", t["series"][0])], "MAE (days)"),
            (ax2, [("sensitivity", "sensitivity (preterm caught)", t["series"][1]),
                   ("specificity", "specificity (term correct)", t["series"][0])],
             "rate")]:
        ys = np.arange(len(systems))[::-1]
        for ci, (metric, lab, c) in enumerate(pair):
            off = (ci - 0.5) * 0.36
            v = [float(folds[folds.system == s][metric].mean()) for s in systems]
            axis.barh(ys + off, v, height=0.33, color=c, zorder=2,
                      edgecolor=t["surface"], linewidth=1.4, label=lab)
            for yy, vv in zip(ys + off, v):
                axis.text(vv, yy, f" {vv:.2f}", va="center", fontsize=8,
                          color=t["primary"])
            rows += [{"system": s, "metric": metric, "mean": m}
                     for s, m in zip(systems, v)]
        axis.set_yticks(ys, [LABEL[s] for s in systems] if axis is ax
                        else [""] * len(systems))
        axis.set_xlabel(xlabel)
        axis.grid(axis="y", visible=False)
        axis.legend(loc="lower right", fontsize=9)
    ax.set_title("Error, split by the true class")
    ax2.set_title("The two rates at tau")
    subtitle(ax, "mean of 5 held-out folds; the preterm bar is the one the "
                 "objective weights")
    subtitle(ax2, "a system that lifts one rate by dropping the other has not "
                  "improved anything")
    fig.tight_layout()
    vs.save(fig, out, "l10_subgroup", pd.DataFrame(rows))


# ----------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/logreg")
    ap.add_argument("--fold", type=int, default=0, help="which fold l9 draws")
    ap.add_argument("--theme", default="light", choices=["light", "dark"])
    a = ap.parse_args()

    d = Path(a.dir)
    out = d / "figures"
    t = vs.apply(a.theme)
    globals()["_T"] = t

    cfg = json.loads((d / "config.json").read_text())
    tau = float(cfg["tau_days"])
    space = cfg.get("features", "latent")
    folds = pd.read_csv(d / "logreg_folds.csv")
    routing = pd.read_csv(d / "logreg_routing.csv")
    coef = pd.read_csv(d / "logreg_coef.csv")
    scored = folds[folds.system.isin(ORDER)]

    fig_system_compare(scored, t, out)
    fig_router_quality(routing, t, out, space)
    fig_weight_dist(routing, t, out, tau)
    fig_blend_anatomy(routing, t, out, tau)
    fig_pred_vs_true(routing, t, out, tau)
    if (d / "logreg_sweep.csv").exists():
        fig_temperature(pd.read_csv(d / "logreg_sweep.csv"), scored, t, out, cfg)
    else:
        print("  (no logreg_sweep.csv - rerun logreg_router.py with --sweep "
              "for l6)")
    fig_gain(routing, t, out, tau)
    fig_coefficients(coef, t, out, space)
    if (d / "latent" / f"fold{a.fold}.npz").exists():
        fig_latent_map(d / "latent", t, out, a.fold, tau)
    else:
        print(f"  (no latent/fold{a.fold}.npz - l9 skipped)")
    fig_subgroup(scored, t, out)

    m = scored.groupby("system")[["mae", "accuracy"]].mean()
    order = [s for s in ORDER if s in m.index]
    print("\nheld-out mean of 5 folds:")
    for s in order:
        print(f"  {LABEL[s]:<34} MAE {m.mae[s]:6.2f} d   "
              f"accuracy {m.accuracy[s]:.3f}")
    print(f"\nrouter AUC {scored.router_auc.mean():.3f}   "
          f"figures -> {out}")


if __name__ == "__main__":
    main()
