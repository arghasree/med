#!/usr/bin/env python
"""The ten figures for disagree_heads.py. Reads what that script wrote and
refits nothing. Runs nothing, submits nothing.

Every figure is a test of the same null hypothesis: that K heads which look
like an ensemble are really a 1-D quantisation of the GA axis. Panels 2, 4, 5
and 10 are the ones that would expose it.

Figure 10 is drawn once per router - centroid, logistic on the head scores, and
logistic on the head scores plus the input features - as dh_mae_ladder.png,
dh_mae_ladder_logit_scores.png and dh_mae_ladder_logit_scores_x.png. Each ladder
carries the systems that router decides, so nothing is compared across routers.

  python plots_disagree.py --dir results/disagree_frozen
  python plots_disagree.py --dir results/disagree_trunk --theme dark
"""
import argparse
import re
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import viz_style as vs

# lambda for "one figure", so a missing input skips that figure instead of
# killing the whole run
FIGS = {}


def fig(name):
    def deco(fn):
        FIGS[name] = fn
        return fn
    return deco


def hcolor(t, h):
    """Head k always wears slot k. Colour follows the head, never its rank -
    a filter that drops a head must not repaint the survivors."""
    return t["series"][h % len(t["series"])]


def load(d):
    """Every table disagree_heads.py writes, missing ones as None."""
    names = ["head_stats", "kmedians_baseline", "per_head_winners",
             "specialisation", "ga_overlap", "input_dependence", "systems",
             "test_predictions", "training_dynamics", "fold_summary",
             "systems_summary", "router_diagnostics", "router_summary"]
    out = {}
    for n in names:
        p = d / f"{n}.csv"
        out[n] = pd.read_csv(p) if p.exists() else None
    cfg = d / "config.json"
    out["config"] = json.loads(cfg.read_text()) if cfg.exists() else {}
    return out


HEAD_COL = re.compile(r"^pred_head(\d+)_days$")


def head_cols(preds):
    """The per-head prediction columns, in head order.

    Matched on the digits, not on prefix+suffix: `pred_heads_avg_days` is the
    ensemble mean, not a head, and it satisfies both startswith("pred_head")
    and endswith("_days") -- trimming the ends of that one leaves "s_avg" and
    int() raises on it.
    """
    hits = [(int(m.group(1)), c) for c in preds.columns
            if (m := HEAD_COL.match(c))]
    return [c for _, c in sorted(hits)]


def finish(fig_, t, title, sub, out, name, table=None):
    fig_.tight_layout(rect=(0, 0, 1, 0.9))
    fig_.text(0.008, 0.985, title, ha="left", va="top", fontsize=12,
              fontweight="semibold")
    fig_.text(0.008, 0.935, sub, ha="left", va="top", fontsize=9,
              color=t["muted"])
    vs.save(fig_, out, name, table=table)


# ------------------------------------------------------------ figure 1 --
@fig("ga_centers")
def f_centers(D, t, out, tau):
    """GA histogram with k-medians centers and learned head means/medians."""
    preds, km = D["test_predictions"], D["kmedians_baseline"]
    if preds is None or km is None:
        return
    ga = preds["y_true_days"].to_numpy(float)
    centers = np.mean([json.loads(r) for r in km["kmedians_centers"]], axis=0)
    hmeans = np.mean([json.loads(r) for r in km["head_pred_means"]], axis=0)
    hmed = np.mean([json.loads(r) for r in km["head_pred_medians"]], axis=0)

    f, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.hist(ga, bins=18, color=t["series"][0], edgecolor=t["surface"],
            linewidth=0.9, alpha=0.75, zorder=2, label="true GA (test rows)")
    ax.axvline(tau, color=t["primary"], lw=1.2, ls=":", zorder=5)
    for i, c in enumerate(centers):
        ax.axvline(c, color=t["secondary"], lw=1.6, ls="--", zorder=4,
                   label="target-only k-medians center" if i == 0 else None)
    for i, (m, md) in enumerate(zip(hmeans, hmed)):
        ax.axvline(m, color=hcolor(t, i), lw=2.0, zorder=6,
                   label=f"head {i} mean pred")
        ax.plot([md], [ax.get_ylim()[1] * 0.04], marker="v", ms=8,
                color=hcolor(t, i), zorder=7)
    ax.set_xlabel("gestational age (days)"); ax.set_ylabel("rows")
    ax.legend(fontsize=8.5, loc="upper left", ncol=2)
    tbl = pd.DataFrame({"kmedians_center": centers, "head_pred_mean": hmeans,
                        "head_pred_median": hmed})
    finish(f, t, "Head predictions against the target's own k-medians centers",
           "If the coloured lines sit on the dashed ones, the heads learned the "
           "marginal distribution of GA, not a function of the inputs. "
           "Triangles are head medians; dotted line is tau.",
           out, "dh_ga_centers", tbl)


# ------------------------------------------------------------ figure 2 --
@fig("pred_dist")
def f_pred_dist(D, t, out, tau):
    """Violin of each head's predictions: the collapse test, drawn."""
    preds = D["test_predictions"]
    if preds is None:
        return
    cols = head_cols(preds)
    data = [preds[c].to_numpy(float) for c in cols]
    f, ax = plt.subplots(figsize=(1.55 * len(cols) + 3.2, 4.8))
    parts = ax.violinplot(data, showmedians=True, widths=0.8)
    for i, b in enumerate(parts["bodies"]):
        b.set_facecolor(hcolor(t, i)); b.set_edgecolor(t["surface"])
        b.set_alpha(0.75); b.set_linewidth(0.9)
    for key in ("cbars", "cmins", "cmaxes", "cmedians"):
        if key in parts:
            parts[key].set_color(t["secondary"]); parts[key].set_linewidth(1.2)
    ax.axhline(tau, color=t["primary"], lw=1.2, ls=":")
    for i, v in enumerate(data):
        ax.text(i + 1, v.max(), f"SD {v.std(ddof=1):.1f} d", ha="center",
                va="bottom", fontsize=8.5, color=t["secondary"])
    ax.set_xticks(range(1, len(cols) + 1))
    ax.set_xticklabels([f"head {i}" for i in range(len(cols))])
    ax.set_ylabel("predicted GA (days)")
    tbl = pd.DataFrame({"head": range(len(cols)),
                        "sd_days": [v.std(ddof=1) for v in data],
                        "median_days": [np.median(v) for v in data]})
    finish(f, t, "Distribution of each head's predictions",
           "A narrow violin is a head that has collapsed to a constant - it "
           "would score like a median baseline no matter what the input is.",
           out, "dh_pred_distributions", tbl)


# ------------------------------------------------------------ figure 3 --
@fig("scatter")
def f_scatter(D, t, out, tau):
    """True GA vs prediction, one panel per head, with y = x."""
    preds = D["test_predictions"]
    if preds is None:
        return
    cols = head_cols(preds)
    y = preds["y_true_days"].to_numpy(float)
    allv = np.concatenate([y] + [preds[c].to_numpy(float) for c in cols])
    lim = [allv.min() - 4, allv.max() + 4]
    f, axes = plt.subplots(1, len(cols), figsize=(3.4 * len(cols) + 0.8, 4.0),
                           sharex=True, sharey=True, squeeze=False)
    for i, (ax, c) in enumerate(zip(axes[0], cols)):
        p = preds[c].to_numpy(float)
        ax.plot(lim, lim, "--", color=t["muted"], lw=1.2, zorder=1)
        ax.axvline(tau, color=t["primary"], lw=1.0, ls=":", zorder=1)
        ax.axhline(tau, color=t["primary"], lw=1.0, ls=":", zorder=1)
        ax.scatter(y, p, s=30, color=hcolor(t, i), alpha=0.85,
                   edgecolors=t["surface"], linewidths=0.8, zorder=3)
        r = np.corrcoef(y, p)[0, 1] if np.ptp(p) > 0 else float("nan")
        ax.set_title(f"head {i}", fontsize=10, color=t["secondary"])
        ax.set_xlabel("true GA (days)")
        ax.text(0.03, 0.03, f"r = {r:.2f}\nMAE {np.abs(p - y).mean():.1f} d",
                transform=ax.transAxes, fontsize=8.5, va="bottom",
                color=t["secondary"])
        ax.set_xlim(lim); ax.set_ylim(lim)
    axes[0][0].set_ylabel("predicted GA (days)")
    finish(f, t, "Predictions against truth, per head",
           "A flat horizontal band is a constant head. Only a cloud that "
           "tracks y = x is a head doing regression.",
           out, "dh_scatter_per_head")


# ------------------------------------------------------------ figure 4 --
@fig("winner_vs_ga")
def f_winner(D, t, out, tau):
    """True GA vs winning head: do the heads just cut the GA axis?"""
    preds, spec = D["test_predictions"], D["specialisation"]
    if preds is None:
        return
    y = preds["y_true_days"].to_numpy(float)
    w = preds["winner_head"].to_numpy(int)
    rng = np.random.default_rng(0)
    f, ax = plt.subplots(figsize=(8.6, 4.2))
    for h in np.unique(w):
        m = w == h
        ax.scatter(y[m], h + rng.uniform(-0.16, 0.16, m.sum()), s=34,
                   color=hcolor(t, h), alpha=0.85, edgecolors=t["surface"],
                   linewidths=0.8, label=f"head {h}")
    ax.axvline(tau, color=t["primary"], lw=1.2, ls=":")
    ax.set_yticks(sorted(np.unique(w)))
    ax.set_xlabel("true GA (days)"); ax.set_ylabel("winning head")
    ax.legend(fontsize=9, loc="upper left", ncol=len(np.unique(w)))
    s = ""
    if spec is not None and "winner_from_ga_threshold_acc_test" in spec:
        s = (f"A single GA threshold reproduces the winner "
             f"{spec['winner_from_ga_threshold_acc_test'].mean():.0%} of the "
             f"time. ")
    finish(f, t, "Which head wins, against true GA",
           s + "Clean horizontal bands mean the heads partition the target "
               "axis; interleaved points mean the split is driven by the input.",
           out, "dh_winner_vs_ga")


# ------------------------------------------------------------ figure 5 --
@fig("ga_by_winner")
def f_ga_by_winner(D, t, out, tau):
    """GA distribution of the rows each head wins."""
    preds = D["test_predictions"]
    if preds is None:
        return
    y = preds["y_true_days"].to_numpy(float)
    w = preds["winner_head"].to_numpy(int)
    hs = sorted(np.unique(w))
    data = [y[w == h] for h in hs]
    f, ax = plt.subplots(figsize=(1.55 * len(hs) + 3.2, 4.6))
    bp = ax.boxplot(data, widths=0.6, patch_artist=True, medianprops={
        "color": t["primary"], "linewidth": 1.4})
    for i, (b, h) in enumerate(zip(bp["boxes"], hs)):
        b.set_facecolor(hcolor(t, h)); b.set_alpha(0.7)
        b.set_edgecolor(t["surface"]); b.set_linewidth(0.9)
    for i, (v, h) in enumerate(zip(data, hs)):
        ax.scatter(np.full(len(v), i + 1) + np.random.default_rng(h).uniform(
            -0.12, 0.12, len(v)), v, s=16, color=t["secondary"], alpha=0.5,
            zorder=3)
        ax.text(i + 1, v.max(), f"n={len(v)}", ha="center", va="bottom",
                fontsize=8.5, color=t["secondary"])
    ax.axhline(tau, color=t["primary"], lw=1.2, ls=":")
    ax.set_xticklabels([f"head {h}" for h in hs])
    ax.set_ylabel("true GA (days)")
    tbl = pd.DataFrame({"head": hs, "n": [len(v) for v in data],
                        "ga_median": [np.median(v) for v in data],
                        "ga_min": [v.min() for v in data],
                        "ga_max": [v.max() for v in data]})
    finish(f, t, "True GA of the rows each head wins",
           "Overlapping boxes mean the heads are not simply splitting GA into "
           "bands. Disjoint boxes mean they are.",
           out, "dh_ga_by_winner", tbl)


# ------------------------------------------------------------ figure 6 --
@fig("all_heads")
def f_all_heads(D, t, out, tau):
    """Every head's prediction for every subject, ordered by true GA."""
    preds = D["test_predictions"]
    if preds is None:
        return
    cols = head_cols(preds)
    o = np.argsort(preds["y_true_days"].to_numpy(float))
    y = preds["y_true_days"].to_numpy(float)[o]
    x = np.arange(len(y))
    f, ax = plt.subplots(figsize=(9.2, 4.8))
    ax.plot(x, y, color=t["primary"], lw=1.6, zorder=5, label="true GA")
    for i, c in enumerate(cols):
        ax.plot(x, preds[c].to_numpy(float)[o], lw=1.6, alpha=0.9,
                color=hcolor(t, i), zorder=3, label=f"head {i}")
    ax.axhline(tau, color=t["primary"], lw=1.0, ls=":")
    ax.set_xlabel("test subjects, sorted by true GA")
    ax.set_ylabel("GA (days)")
    ax.legend(fontsize=9, ncol=len(cols) + 1, loc="upper left")
    finish(f, t, "Every head's prediction for every subject",
           "Flat coloured lines are constant heads. Vertical gaps between them "
           "are the disagreement the loss is paying for.",
           out, "dh_all_heads")


# ------------------------------------------------------------ figure 7 --
@fig("disagreement")
def f_disagreement(D, t, out, tau):
    """Pairwise head disagreement against true GA."""
    preds = D["test_predictions"]
    if preds is None:
        return
    cols = head_cols(preds)
    if len(cols) < 2:
        return
    P = preds[cols].to_numpy(float)
    y = preds["y_true_days"].to_numpy(float)
    f, ax = plt.subplots(figsize=(8.6, 4.4))
    n = 0
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            ax.scatter(y, np.abs(P[:, i] - P[:, j]), s=26,
                       color=hcolor(t, n), alpha=0.75,
                       edgecolors=t["surface"], linewidths=0.7,
                       label=f"heads {i}-{j}")
            n += 1
    spread = np.abs(P[:, :, None] - P[:, None, :])
    iu = np.triu_indices(len(cols), 1)
    ax.plot(np.sort(y), pd.Series(spread[:, iu[0], iu[1]].mean(1))
            .iloc[np.argsort(y)].rolling(7, min_periods=1, center=True).mean(),
            color=t["primary"], lw=1.8, zorder=6, label="mean (smoothed)")
    ax.axvline(tau, color=t["primary"], lw=1.0, ls=":")
    ax.set_xlabel("true GA (days)")
    ax.set_ylabel("|pred_i - pred_j| (days)")
    ax.legend(fontsize=8.5, ncol=2, loc="upper left")
    finish(f, t, "Pairwise disagreement against true GA",
           "Disagreement concentrated near tau is useful - that is where the "
           "classification decision is made. Flat disagreement everywhere is "
           "the loss being satisfied without buying anything.",
           out, "dh_disagreement_vs_ga")


# ------------------------------------------------------------ figure 8 --
@fig("dynamics")
def f_dynamics(D, t, out, tau):
    """Per-head mean prediction and prediction SD over epochs."""
    dyn = D["training_dynamics"]
    if dyn is None:
        return
    g = dyn.groupby(["head", "epoch"], as_index=False)[
        ["mean_pred_days", "sd_pred_days"]].mean()
    f, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    for h in sorted(g["head"].unique()):
        s = g[g["head"] == h]
        axes[0].plot(s["epoch"], s["mean_pred_days"], color=hcolor(t, h),
                     lw=1.8, label=f"head {h}")
        axes[1].plot(s["epoch"], s["sd_pred_days"], color=hcolor(t, h), lw=1.8)
    axes[0].axhline(tau, color=t["primary"], lw=1.0, ls=":")
    axes[0].set_ylabel("mean prediction (days)")
    axes[1].set_ylabel("prediction SD (days)")
    for ax in axes:
        ax.set_xlabel("epoch")
    axes[0].legend(fontsize=9, ncol=2, loc="best")
    finish(f, t, "Training dynamics per head",
           "SD collapsing toward zero on the right panel is a head becoming a "
           "constant, whatever the left panel does. Averaged over folds.",
           out, "dh_training_dynamics", g)


# ------------------------------------------------------------ figure 9 --
@fig("winners")
def f_winners(D, t, out, tau):
    """Winning-sample count per head over epochs."""
    dyn = D["training_dynamics"]
    if dyn is None:
        return
    g = dyn.groupby(["head", "epoch"], as_index=False)["n_win"].mean()
    f, ax = plt.subplots(figsize=(8.8, 4.2))
    for h in sorted(g["head"].unique()):
        s = g[g["head"] == h]
        ax.plot(s["epoch"], s["n_win"], color=hcolor(t, h), lw=1.8,
                label=f"head {h}")
    ax.set_xlabel("epoch"); ax.set_ylabel("training rows won (mean over folds)")
    ax.legend(fontsize=9, ncol=2)
    finish(f, t, "Winning-sample count per head over epochs",
           "A head whose count falls to zero and stays there is dead - the "
           "eps leak in the WTA weights is what gives it a way back.",
           out, "dh_winner_counts", g)


# ----------------------------------------------------------- figure 10 --
# one ladder per router: the shared baselines plus the two systems that router
# decides (the heads it routes to, and the constant-per-head control routed the
# same way). Suffix "" is what disagree_heads.py writes for the centroid router.
LADDERS = [
    ("", "dh_mae_ladder", "nearest-centroid router in latent space"),
    ("_logit_scores", "dh_mae_ladder_logit_scores",
     "logistic router on the K head scores"),
    ("_logit_scores_x", "dh_mae_ladder_logit_scores_x",
     "logistic router on the K head scores + the input features"),
]


def _ladder(s, t, out, suf, name, router):
    order = ["global_median", "kmedians_oracle", f"routed_constants{suf}",
             "bias_only_avg", "bias_only_oracle", "base", "heads_avg",
             f"heads_routed{suf}", "heads_oracle"]
    have = set(s["system"])
    if f"heads_routed{suf}" not in have:     # results predate this router
        return
    s = s.set_index("system").reindex([o for o in order
                                       if o in have]).reset_index()
    ceiling = {"kmedians_oracle", "heads_oracle", "bias_only_oracle"}
    routed = {f"heads_routed{suf}"}
    colors = [t["muted"] if r in ceiling else
              t["series"][1] if r in routed else t["series"][0]
              for r in s["system"]]
    f, ax = plt.subplots(figsize=(9.4, 4.4))
    b = ax.barh(s["system"], s["mae"], color=colors, edgecolor=t["surface"],
                linewidth=0.9, height=0.7)
    for rect, v in zip(b, s["mae"]):
        ax.text(v + 0.15, rect.get_y() + rect.get_height() / 2, f"{v:.1f}",
                va="center", fontsize=9, color=t["secondary"])
    ax.invert_yaxis()
    ax.set_xlabel("MAE (days), mean over folds")
    finish(f, t, f"Every baseline on the same test rows - {router}",
           "Grey bars are ceilings, not systems - they pick the best answer "
           "with the truth in hand. Orange is this router's ensemble; it has "
           f"to beat routed_constants{suf}, which this same router decides.",
           out, name, s)


@fig("mae_bars")
def f_mae(D, t, out, tau):
    """The baseline ladder, once per router: constant, k-medians oracle, routed
    constants, learned heads, and the bias-only control."""
    s = D["systems_summary"]
    if s is None:
        return
    for suf, name, router in LADDERS:
        _ladder(s, t, out, suf, name, router)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/disagree")
    ap.add_argument("--out", default=None, help="default: <dir>/figures")
    ap.add_argument("--theme", default="light", choices=["light", "dark", "both"])
    ap.add_argument("--tau", type=float, default=259.0)
    ap.add_argument("--only", nargs="+", default=None,
                    choices=sorted(FIGS), help="draw a subset")
    a = ap.parse_args()

    d = Path(a.dir)
    if not d.exists():
        raise SystemExit(f"no such results directory: {d}")
    D = load(d)
    tau = float(D["config"].get("tau", a.tau))
    themes = ["light", "dark"] if a.theme == "both" else [a.theme]
    wanted = a.only or sorted(FIGS)

    for theme in themes:
        t = vs.apply(theme)
        out = Path(a.out) if a.out else d / ("figures_dark" if theme == "dark"
                                             else "figures")
        print(f"[{theme}] -> {out}")
        for name in wanted:
            try:
                FIGS[name](D, t, out, tau)
            except Exception as e:      # one bad table must not lose the rest
                print(f"  skipped {name}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
