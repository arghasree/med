#!/usr/bin/env python
"""Figures for joint_heads.py. Reads what that script wrote and refits
nothing. Runs nothing, submits nothing.

  jh_mae_ladder     every system's test MAE, mean ± sd over folds, coloured by
                    variant (the headline: post-hoc router vs gate_only vs joint)
  jh_paired         per-fold soft MAE of base / gate_only / joint_warm /
                    joint_cold, one line per fold (5 folds -- the pairing is
                    what is informative, not the means)
  jh_dynamics       train loss, inner-val soft MAE and gate entropy per epoch,
                    one column per variant, one line per fold
  jh_gate_usage     mean gate weight per head, preterm vs term test rows
  jh_gate_vs_ga     each head's gate weight on each test row against true GA
  jh_pred_vs_true   soft mixture prediction against true GA, per variant
  jh_ga_by_winner   true GA of the test rows each head wins (nearest the truth)
                    and of the rows the gate routes to it, per variant
  jh_mix_compare    with several --dirs (e.g. output / expected / nll / wta /
                    all): soft
                    and hard MAE per variant per run
  jh_model_size     with several --dirs from a --width / --depth sweep: test
                    MAE against trunk width, one line per depth, one panel per
                    system (run_joint_nll_size.sh)

Heads are ranked within each fold by mean training prediction (head 0 = the
lowest-GA head), so pooling "head k" across folds pools the k-th ranked head,
not the same function.

  python plots_joint_heads.py --dirs results/joint_output \
      results/joint_expected results/joint_nll --theme both
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import viz_style as vs

VARIANTS = ("gate_only", "joint_warm", "joint_cold")
W_COL = re.compile(r"^w_h(\d+)$")
FIGS = {}


def fig(name):
    def deco(fn):
        FIGS[name] = fn
        return fn
    return deco


def vcolor(t, v):
    """Colour follows the variant, fixed order; references are muted."""
    slot = {"wta": 0, "gate_only": 1, "joint_warm": 2, "joint_cold": 3}
    for key, i in slot.items():
        if v.startswith(key):
            return t["series"][i]
    return t["muted"]


def hcolor(t, h):
    return t["series"][h % len(t["series"])]


def load(d):
    out = {}
    for n in ("systems", "systems_summary", "training_dynamics",
              "test_predictions", "gate_summary", "router_diagnostics",
              "fold_summary"):
        p = d / f"{n}.csv"
        out[n] = pd.read_csv(p) if p.exists() else None
    cfg = d / "config.json"
    out["config"] = json.loads(cfg.read_text()) if cfg.exists() else {}
    return out


def tag(D):
    c = D["config"]
    return (f"mix = {c.get('mix', '?')}, gate on {c.get('gate_input', '?')}, "
            f"beta = {c.get('balance', float('nan')):g}, "
            f"trunk {c.get('trunk', '?')}")


def finish(fig_, t, title, sub, out, name, table=None):
    fig_.tight_layout(rect=(0, 0, 1, 0.88))
    fig_.text(0.008, 0.99, title, ha="left", va="top", fontsize=12,
              fontweight="semibold")
    fig_.text(0.008, 0.935, sub, ha="left", va="top", fontsize=8.8,
              color=t["muted"], wrap=True)
    vs.save(fig_, out, name, table=table)


def present(D):
    p = D["test_predictions"]
    return [v for v in VARIANTS if p is not None and (p["variant"] == v).any()]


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
    cols = [vcolor(t, nm) for nm in g.index]
    ax.barh(y, g["mean"], xerr=g["std"], height=0.7, color=cols,
            error_kw={"ecolor": t["muted"], "lw": 0.9})
    for yi, m in zip(y, g["mean"]):
        ax.text(m + 0.3, yi, f"{m:.1f}", va="center", fontsize=7.5,
                color=t["secondary"])
    ax.set_yticks(y)
    ax.set_yticklabels(g.index, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("test MAE (days), mean ± sd over folds")
    for key, lab in (("wta", "WTA heads, post-hoc router"),
                     ("gate_only", "gate only (heads frozen)"),
                     ("joint_warm", "joint, from WTA heads"),
                     ("joint_cold", "joint, from scratch"),
                     ("ref", "reference")):
        ax.barh([], [], color=vcolor(t, key), label=lab)
    ax.legend(fontsize=8, loc="lower right")
    finish(fig_, t, "Test MAE: post-hoc routing vs jointly trained gate",
           f"{tag(D)}.  *_oracle picks the head nearest the true GA -- a "
           "ceiling, not a system. *_soft = sum w_k p_k, *_hard = top-1 head.",
           out, "jh_mae_ladder", g.reset_index())


# ------------------------------------------------------------ paired --
@fig("paired")
def f_paired(D, t, out, a):
    s = D["systems"]
    if s is None:
        return
    cols = ["base", "wta_routed_logit_scores_x"] + [f"{v}_soft"
                                                    for v in VARIANTS]
    cols = [c for c in cols if (s["system"] == c).any()]
    w = s.pivot(index="fold", columns="system", values="mae")[cols]
    fig_, ax = plt.subplots(figsize=(1.6 * len(cols) + 2, 4.6))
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
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_soft", "\n(soft)")
                        .replace("wta_routed_logit_scores_x",
                                 "WTA +\nlogit_x router") for c in cols],
                       fontsize=8.5)
    ax.set_ylabel("test MAE (days)")
    finish(fig_, t, "Per fold: does joint training beat the frozen-head gate?",
           f"{tag(D)}.  Grey lines join one fold's systems; large dots are "
           "the fold means.", out, "jh_paired", w.reset_index())


# ---------------------------------------------------------- dynamics --
@fig("dynamics")
def f_dynamics(D, t, out, a):
    dy = D["training_dynamics"]
    if dy is None:
        return
    vs_ = [v for v in VARIANTS if (dy["variant"] == v).any()]
    rows = [("loss", "training loss (scaled)"),
            ("val_soft_mae", "inner-val soft MAE (d)"),
            ("train_entropy", "gate entropy, train (0 hard, 1 uniform)")]
    fig_, axes = plt.subplots(len(rows), len(vs_),
                              figsize=(3.4 * len(vs_) + 1, 2.4 * len(rows) + 1),
                              sharex=True, sharey="row", squeeze=False)
    for c, v in enumerate(vs_):
        g0 = dy[dy["variant"] == v]
        for r, (col, lab) in enumerate(rows):
            ax = axes[r, c]
            for fo, g in g0.groupby("fold"):
                ax.plot(g["epoch"], g[col], lw=1.1, alpha=0.7,
                        color=vcolor(t, v))
            if r == 0:
                ax.set_title(v, fontsize=10)
            if c == 0:
                ax.set_ylabel(lab, fontsize=8.5)
        axes[-1, c].set_xlabel("epoch")
    finish(fig_, t, "Training dynamics per variant",
           f"{tag(D)}.  One line per fold. The checkpoint is the epoch with "
           "the lowest inner-val soft MAE.", out, "jh_dynamics")


# -------------------------------------------------------- gate usage --
@fig("gate_usage")
def f_usage(D, t, out, a):
    gs = D["gate_summary"]
    if gs is None:
        return
    vs_ = [v for v in VARIANTS if (gs["variant"] == v).any()]
    K = int(gs["head"].max()) + 1
    fig_, axes = plt.subplots(1, len(vs_), figsize=(3.6 * len(vs_) + 1, 3.8),
                              sharey=True, squeeze=False)
    rows = []
    for c, v in enumerate(vs_):
        ax = axes[0, c]
        g = gs[gs["variant"] == v].groupby("head")[
            ["usage_test_preterm", "usage_test_term"]].agg(["mean", "std"])
        x = np.arange(K)
        for i, (col, lab) in enumerate((("usage_test_preterm", "preterm"),
                                        ("usage_test_term", "term"))):
            m, sd = g[(col, "mean")].to_numpy(), g[(col, "std")].to_numpy()
            ax.bar(x + (i - 0.5) * 0.38, m, 0.36, yerr=sd,
                   color=t["series"][1 - i], label=lab,
                   error_kw={"ecolor": t["muted"], "lw": 0.8})
            for xi, mi in zip(x, m):
                ax.text(xi + (i - 0.5) * 0.38, mi + 0.01, f"{mi:.2f}",
                        ha="center", va="bottom", fontsize=7,
                        color=t["secondary"])
            rows += [{"variant": v, "head": h, "group": lab, "mean": mi,
                      "sd": si} for h, mi, si in zip(x, m, sd)]
        ax.axhline(1 / K, color=t["muted"], lw=0.9, ls=":")
        ax.set_xticks(x)
        ax.set_xticklabels([f"h{h}" for h in x])
        ax.set_title(v, fontsize=10)
        ax.set_xlabel("head (ranked by mean prediction, low → high GA)")
    axes[0, 0].set_ylabel("mean gate weight on test rows")
    axes[0, 0].legend(fontsize=8)
    finish(fig_, t, "Where the gate sends preterm and term subjects",
           f"{tag(D)}.  Mean ± sd over folds; dotted = uniform 1/K. A gate "
           "that specialises puts preterm and term on different heads.",
           out, "jh_gate_usage", pd.DataFrame(rows))


# ------------------------------------------------------ gate vs GA --
@fig("gate_vs_ga")
def f_gate_ga(D, t, out, a):
    p = D["test_predictions"]
    if p is None:
        return
    vs_ = present(D)
    wc = sorted(((int(m.group(1)), c) for c in p.columns
                 if (m := W_COL.match(c))))
    fig_, axes = plt.subplots(1, len(vs_), figsize=(3.8 * len(vs_) + 1, 3.9),
                              sharey=True, squeeze=False)
    for c, v in enumerate(vs_):
        ax = axes[0, c]
        g = p[p["variant"] == v]
        for h, col in wc:
            ax.scatter(g["y_true_days"], g[col], s=14, alpha=0.75,
                       color=hcolor(t, h), label=f"h{h}",
                       edgecolors=t["surface"], linewidths=0.5)
        ax.axvline(a.tau, color=t["primary"], lw=0.9, ls=":")
        ax.set_title(v, fontsize=10)
        ax.set_xlabel("true GA (days)")
    axes[0, 0].set_ylabel("gate weight")
    axes[0, 0].legend(fontsize=8, ncol=2, loc="upper left")
    finish(fig_, t, "Gate weight of each head against true GA (test rows)",
           f"{tag(D)}.  All folds pooled; dotted = tau. Flat clouds = the "
           "gate ignores GA-relevant structure; a crossover near tau = it "
           "routes on preterm status.", out, "jh_gate_vs_ga")


# ---------------------------------------------------- GA by winner --
@fig("ga_by_winner")
def f_ga_winner(D, t, out, a):
    """True GA of the rows each head wins (oracle = head nearest the truth,
    as dh_ga_by_winner), and of the rows the gate sends to it (top-1)."""
    p = D["test_predictions"]
    if p is None:
        return
    vs_ = present(D)
    K = len([c for c in p.columns if W_COL.match(c)])
    rows = (("oracle_head", "winning head\n(nearest true GA)"),
            ("top1_head", "gate's top-1 head"))
    fig_, axes = plt.subplots(len(rows), len(vs_),
                              figsize=(1.3 * K * len(vs_) + 2, 4.0 * len(rows)
                                       + 0.6),
                              sharey=True, squeeze=False)
    tbl = []
    for c, v in enumerate(vs_):
        g = p[p["variant"] == v]
        y = g["y_true_days"].to_numpy(float)
        for r, (col, lab) in enumerate(rows):
            ax = axes[r, c]
            w = g[col].to_numpy(int)
            hs = [h for h in range(K) if (w == h).any()]
            data = [y[w == h] for h in hs]
            if hs:
                bp = ax.boxplot(data, positions=hs, widths=0.6,
                                patch_artist=True, medianprops={
                                    "color": t["primary"], "linewidth": 1.4})
                for b, h in zip(bp["boxes"], hs):
                    b.set_facecolor(hcolor(t, h)); b.set_alpha(0.7)
                    b.set_edgecolor(t["surface"]); b.set_linewidth(0.9)
            for v_, h in zip(data, hs):
                ax.scatter(h + np.random.default_rng(h).uniform(
                    -0.12, 0.12, len(v_)), v_, s=12, color=t["secondary"],
                    alpha=0.5, zorder=3)
                ax.text(h, v_.max(), f"n={len(v_)}", ha="center",
                        va="bottom", fontsize=8, color=t["secondary"])
            for h in range(K):
                v_ = y[w == h]
                tbl.append({"variant": v, "by": col, "head": h,
                            "n": len(v_),
                            "ga_median": np.median(v_) if len(v_) else np.nan,
                            "ga_min": v_.min() if len(v_) else np.nan,
                            "ga_max": v_.max() if len(v_) else np.nan})
            ax.axhline(a.tau, color=t["primary"], lw=1.2, ls=":")
            ax.set_xlim(-0.6, K - 0.4)
            ax.set_xticks(range(K))
            ax.set_xticklabels([f"head {h}" for h in range(K)], fontsize=8.5)
            if r == 0:
                ax.set_title(v, fontsize=10)
            if c == 0:
                ax.set_ylabel(f"true GA (days)\n{lab}", fontsize=9)
    finish(fig_, t, "True GA of the rows each head wins",
           f"{tag(D)}.  All folds pooled; heads ranked per fold by mean "
           "training prediction; dotted = tau. Overlapping boxes mean the "
           "heads are not simply splitting GA into bands. Disjoint boxes "
           "mean they are.", out, "jh_ga_by_winner", pd.DataFrame(tbl))


# ---------------------------------------------------- pred vs true --
@fig("pred_vs_true")
def f_pvt(D, t, out, a):
    p = D["test_predictions"]
    if p is None:
        return
    vs_ = present(D)
    fig_, axes = plt.subplots(1, len(vs_) + 1,
                              figsize=(3.6 * (len(vs_) + 1) + 0.5, 3.9),
                              sharex=True, sharey=True, squeeze=False)
    g0 = p[p["variant"] == vs_[0]]
    panels = [("base", g0["pred_base_days"], g0["y_true_days"],
               t["secondary"])]
    panels += [(v, p.loc[p["variant"] == v, "pred_soft_days"],
                p.loc[p["variant"] == v, "y_true_days"], vcolor(t, v))
               for v in vs_]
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
        ax.set_title(f"{nm}  (MAE {np.mean(np.abs(pr - yt)):.1f} d)",
                     fontsize=9.5)
        ax.set_xlabel("true GA (days)")
    axes[0, 0].set_ylabel("predicted GA (days)")
    axes[0, 0].legend(fontsize=8, loc="upper left")
    finish(fig_, t, "Soft mixture prediction vs true GA",
           f"{tag(D)}.  All folds pooled; grey = identity, dotted = tau. "
           "Points in the off-diagonal quadrants are misclassified.",
           out, "jh_pred_vs_true")


# ------------------------------------------------------ mix compare --
@fig("mix_compare")
def f_mix(D, t, out, a):
    if len(a.all_data) < 2:
        print("  skipped mix_compare: pass more than one --dirs")
        return
    rows = []
    for d, Dd in a.all_data:
        s = Dd["systems"]
        if s is None:
            continue
        g = s.groupby("system")["mae"].agg(["mean", "std"])
        for v in VARIANTS:
            for kind in ("soft", "hard"):
                nm = f"{v}_{kind}"
                if nm in g.index:
                    rows.append({"run": Dd["config"].get("mix", d.name),
                                 "variant": v, "kind": kind,
                                 "mae_mean": g.loc[nm, "mean"],
                                 "mae_sd": g.loc[nm, "std"]})
        ref = g.loc["wta_routed_logit_scores_x", "mean"] \
            if "wta_routed_logit_scores_x" in g.index else np.nan
        base = g.loc["base", "mean"] if "base" in g.index else np.nan
    tb = pd.DataFrame(rows)
    if tb.empty:
        return
    runs = list(dict.fromkeys(tb["run"]))
    fig_, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, kind in zip(axes, ("soft", "hard")):
        x = np.arange(len(runs))
        w = 0.8 / len(VARIANTS)
        for i, v in enumerate(VARIANTS):
            g = tb[(tb["variant"] == v) & (tb["kind"] == kind)] \
                .set_index("run").reindex(runs)
            xs = x + (i - 1) * w
            ax.bar(xs, g["mae_mean"], w * 0.92, yerr=g["mae_sd"],
                   color=vcolor(t, v), label=v,
                   error_kw={"ecolor": t["muted"], "lw": 0.8})
            for xi, m in zip(xs, g["mae_mean"]):
                if np.isfinite(m):
                    ax.text(xi, m + 0.3, f"{m:.1f}", ha="center", fontsize=7,
                            color=t["secondary"])
        ax.axhline(base, color=t["secondary"], lw=1, ls="--")
        ax.axhline(ref, color=t["series"][0], lw=1, ls=":")
        ax.set_xticks(x)
        ax.set_xticklabels(runs)
        ax.set_title(f"{kind} routing", fontsize=10)
        ax.set_xlabel("--mix")
    axes[0].set_ylabel("test MAE (days), mean ± sd over folds")
    axes[0].legend(fontsize=8, loc="lower left")
    finish(fig_, t, "Mixing rule: cooperative (output), competitive "
                    "(expected, nll), gate-free head loss (wta, all)",
           "Dashed = base model; dotted = WTA heads + logit_scores_x router "
           "(last run's values). soft = sum w p, hard = top-1 head.",
           out, "jh_mix_compare", tb)


# ------------------------------------------------------- model size --
@fig("model_size")
def f_size(D, t, out, a):
    """Trunk width x depth sweep: test MAE against width, one line per depth,
    one panel per system. Width and depth are read from each run's
    config.json, so --dirs can be in any order."""
    if len(a.all_data) < 2:
        print("  skipped model_size: pass more than one --dirs")
        return
    systems = ["base"] + [f"{v}_{k}" for k in ("soft", "hard")
                          for v in VARIANTS]
    rows = []
    for d, Dd in a.all_data:
        s, c = Dd["systems"], Dd["config"]
        if s is None or "width" not in c:
            continue
        g = s.groupby("system")["mae"].agg(["mean", "std"])
        for nm in systems:
            if nm in g.index:
                rows.append({"width": int(c["width"]), "depth": int(c["depth"]),
                             "system": nm, "mae_mean": g.loc[nm, "mean"],
                             "mae_sd": g.loc[nm, "std"], "dir": str(d)})
    tb = pd.DataFrame(rows)
    if tb.empty:
        return
    systems = [nm for nm in systems if (tb["system"] == nm).any()]
    widths = sorted(tb["width"].unique())
    depths = sorted(tb["depth"].unique())
    ncol = 4
    nrow = int(np.ceil(len(systems) / ncol))
    fig_, axes = plt.subplots(nrow, ncol, figsize=(3.3 * ncol + 0.6,
                                                   3.0 * nrow + 0.8),
                              sharex=True, sharey=True, squeeze=False)
    for ax, nm in zip(axes.flat, systems):
        g0 = tb[tb["system"] == nm]
        for i, dp in enumerate(depths):
            g = g0[g0["depth"] == dp].sort_values("width")
            col = t["series"][i % len(t["series"])]
            ax.fill_between(g["width"], g["mae_mean"] - g["mae_sd"],
                            g["mae_mean"] + g["mae_sd"], color=col,
                            alpha=0.12, lw=0)
            ax.plot(g["width"], g["mae_mean"], color=col, lw=1.5,
                    marker="o", ms=4, label=f"depth {dp}")
        best = g0.loc[g0["mae_mean"].idxmin()]
        ax.set_title(f"{nm}  (best {best['mae_mean']:.1f} d at "
                     f"{best['width']}x{best['depth']})", fontsize=8.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks(widths)
        ax.set_xticklabels([str(w) for w in widths])
    for ax in axes.flat[len(systems):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("trunk width")
    for ax in axes[:, 0]:
        ax.set_ylabel("test MAE (days)")
    axes[0, 0].legend(fontsize=7.5, loc="upper right")
    c0 = D["config"]
    finish(fig_, t, "Test MAE against trunk size (width x depth)",
           f"mix = {c0.get('mix', '?')}, gate on {c0.get('gate_input', '?')}, "
           f"beta = {c0.get('balance', float('nan')):g}, "
           f"trunk {c0.get('trunk', '?')}.  Mean over folds, band = ± sd. "
           "soft = sum w p, hard = top-1 head.",
           out, "jh_model_size", tb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=["results/joint_output"],
                    help="first one gets every figure; all of them feed "
                         "jh_mix_compare")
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
