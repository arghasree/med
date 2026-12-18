#!/usr/bin/env python
"""Figures for cascade_heads.py. Reads what that script wrote and refits
nothing. Runs nothing, submits nothing.

Unlike disagree_heads.py, a head index MEANS the same thing in every fold here:
head k is stage k of the chain. So pooling head k over folds is allowed in
this file (dh_all_heads), where it was not for the WTA heads.

  ch_stage_funnel      rows handed to each stage and how many it fixed,
                       train and (truth in hand) test
  ch_stage_mae         on each stage's own rows: the previous stage's MAE
                       against this head's, train and test
  ch_dynamics          fit MAE and disagreement per epoch, per stage
  ch_mae_ladder        every system's test MAE; with --ablation the lambda = 0
                       run beside it
  dh_all_heads         every head's prediction for every test subject, sorted
                       by true GA, preterm and term marked apart
  dhs_head_similarity  cosine between heads' SHAP vectors per subject, preterm
                       and term in different colours (needs --shap in the run)

  python plots_cascade_heads.py --dir results/cascade_heads \
      --ablation results/cascade_heads_lambda0 --theme both
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import viz_style as vs
from plots_disagree_shap import load as load_shap, f_similarity

HEAD_COL = re.compile(r"^pred_head(\d+)_days$")
FIGS = {}


def fig(name):
    def deco(fn):
        FIGS[name] = fn
        return fn
    return deco


def hcolor(t, h):
    return t["series"][h % len(t["series"])]


def load(d):
    out = {}
    for n in ("cascade_stages", "training_dynamics", "systems",
              "systems_summary", "test_predictions", "fold_summary"):
        p = d / f"{n}.csv"
        out[n] = pd.read_csv(p) if p.exists() else None
    cfg = d / "config.json"
    out["config"] = json.loads(cfg.read_text()) if cfg.exists() else {}
    return out


def lam(D):
    return D["config"].get("disagree", float("nan"))


def finish(fig_, t, title, sub, out, name, table=None):
    fig_.tight_layout(rect=(0, 0, 1, 0.88))
    fig_.text(0.008, 0.99, title, ha="left", va="top", fontsize=12,
              fontweight="semibold")
    fig_.text(0.008, 0.935, sub, ha="left", va="top", fontsize=8.8,
              color=t["muted"], wrap=True)
    vs.save(fig_, out, name, table=table)


# ------------------------------------------------------------ funnel --
@fig("stage_funnel")
def f_funnel(D, t, out, a):
    st = D["cascade_stages"]
    if st is None:
        return
    folds = sorted(st["fold"].unique())
    fig_, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=False)
    for ax, split in zip(axes, ("train", "test")):
        s = st[st["split"] == split]
        stages = sorted(s["stage"].unique())
        w = 0.8 / len(folds)
        for i, fo in enumerate(folds):
            sf = s[s["fold"] == fo].set_index("stage").reindex(stages)
            x = np.arange(len(stages)) + (i - (len(folds) - 1) / 2) * w
            col = t["series"][i % len(t["series"])]
            ax.bar(x, sf["n_rows"], width=w * 0.9, color=col, alpha=0.3,
                   label=f"fold {fo}")
            ax.bar(x, sf["n_fixed"], width=w * 0.9, color=col)
            for xi, n in zip(x, sf["n_rows"]):
                if np.isfinite(n):
                    ax.text(xi, n + 0.3, f"{int(n)}", ha="center", fontsize=6.5,
                            color=t["secondary"])
        ax.set_xticks(range(len(stages)))
        ax.set_xticklabels([f"head {k}" for k in stages])
        ax.set_title(f"{split} rows" + ("  (reached with the truth in hand)"
                                        if split == "test" else ""),
                     fontsize=10.5)
        ax.set_ylabel("rows")
    axes[0].legend(fontsize=8, ncol=len(folds))
    finish(fig_, t, f"The cascade, stage by stage  (lambda = {lam(D):g})",
           "Pale bar: rows handed to the stage (those the previous stage "
           "misclassified). Solid bar: rows this head puts on the right side "
           "of tau. The test panel follows the same chain on the held-out "
           "fold; it is a diagnostic, not a system.",
           out, "ch_stage_funnel", st)


# -------------------------------------------------------- stage MAE --
@fig("stage_mae")
def f_stage_mae(D, t, out, a):
    st = D["cascade_stages"]
    if st is None:
        return
    fig_, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    rng = np.random.default_rng(0)
    for ax, split in zip(axes, ("train", "test")):
        s = st[st["split"] == split]
        stages = sorted(s["stage"].unique())
        for x, k in enumerate(stages):
            sk = s[s["stage"] == k]
            for off, colname, col, lab in (
                    (-0.17, "mae_prev_on_rows", t["secondary"], "previous stage"),
                    (0.17, "mae_head_on_rows", hcolor(t, k), None)):
                v = sk[colname].to_numpy(float)
                ax.scatter(x + off + rng.uniform(-0.05, 0.05, len(v)), v, s=22,
                           color=col, alpha=0.8, zorder=4,
                           label=lab if x == 0 else None)
                m = np.nanmean(v)
                ax.plot([x + off - 0.12, x + off + 0.12], [m, m], color=col,
                        lw=2.4)
                ax.text(x + off, m, f" {m:.1f}", fontsize=7.5, va="bottom",
                        color=col)
        ax.set_xticks(range(len(stages)))
        ax.set_xticklabels([f"head {k}" for k in stages])
        ax.set_title(f"{split}: on each stage's own rows", fontsize=10.5)
    axes[0].set_ylabel("MAE (days)")
    axes[0].legend(fontsize=8, loc="upper left")
    finish(fig_, t, f"Does each head improve on what it was handed?  "
                    f"(lambda = {lam(D):g})",
           "Grey: the previous stage (base for head 0) on the rows passed to "
           "this head. Coloured: this head on the same rows. One dot per fold, "
           "bar = mean. Train falling while test does not = the head memorised "
           "its handful of rows.",
           out, "ch_stage_mae")


# ---------------------------------------------------------- dynamics --
@fig("dynamics")
def f_dynamics(D, t, out, a):
    dy = D["training_dynamics"]
    if dy is None:
        return
    stages = sorted(dy["stage"].unique())
    fig_, axes = plt.subplots(2, len(stages), figsize=(3.2 * len(stages) + 1,
                                                       5.6),
                              sharex=True, squeeze=False)
    for c, k in enumerate(stages):
        for fo, g in dy[dy["stage"] == k].groupby("fold"):
            axes[0, c].plot(g["epoch"], g["fit_mae_days"], lw=1.2,
                            color=hcolor(t, k), alpha=0.6)
            axes[1, c].plot(g["epoch"], g["disagree_days"], lw=1.2,
                            color=hcolor(t, k), alpha=0.6)
        axes[0, c].set_title(f"head {k}", fontsize=10, color=hcolor(t, k))
        axes[1, c].set_xlabel("epoch")
    axes[0, 0].set_ylabel("fit MAE on stage rows (d)")
    axes[1, 0].set_ylabel("capped disagreement (d)")
    finish(fig_, t, f"Training, per stage  (lambda = {lam(D):g}, "
                    f"cap = {D['config'].get('disagree_cap', float('nan')):g} d)",
           "One line per fold. The disagreement is measured against the base "
           "and every earlier head on this stage's rows; it is logged at "
           "lambda = 0 too, where it is not optimised.",
           out, "ch_dynamics")


# ------------------------------------------------------------ ladder --
@fig("mae_ladder")
def f_ladder(D, t, out, a):
    s = D["systems"]
    if s is None:
        return
    runs = [(f"lambda = {lam(D):g}", s)]
    if a.ablation_data is not None and a.ablation_data["systems"] is not None:
        runs.append((f"lambda = {lam(a.ablation_data):g}",
                     a.ablation_data["systems"]))
    order = (s.groupby("system")["mae"].mean().sort_values().index.tolist())
    fig_, ax = plt.subplots(figsize=(9.5, 0.36 * len(order) + 1.8))
    h = 0.8 / len(runs)
    rows = []
    for i, (lab, sd) in enumerate(runs):
        g = sd.groupby("system")["mae"].agg(["mean", "std"]).reindex(order)
        y = np.arange(len(order)) + (i - (len(runs) - 1) / 2) * h
        ax.barh(y, g["mean"], xerr=g["std"], height=h * 0.9,
                color=t["series"][i], alpha=0.9, label=lab,
                error_kw={"ecolor": t["muted"], "lw": 0.9})
        for yi, m in zip(y, g["mean"]):
            ax.text(m + 0.3, yi, f"{m:.1f}", va="center", fontsize=7.5)
        rows += [{"run": lab, "system": sy, "mae_mean": r["mean"],
                  "mae_sd": r["std"]} for sy, r in g.iterrows()]
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("test MAE (days), mean ± sd over folds")
    ax.legend(fontsize=8.5, loc="lower right")
    finish(fig_, t, "Every system, cascade with and without disagreement",
           "heads_oracle and cascade_oracle need the true GA -- ceilings, not "
           "systems. heads_routed* are the deployable routers; "
           "routed_constants* route the same way to a constant per head.",
           out, "ch_mae_ladder", pd.DataFrame(rows))


# --------------------------------------------------------- all heads --
@fig("all_heads")
def f_all_heads(D, t, out, a):
    p = D["test_predictions"]
    if p is None:
        return
    cols = sorted(((int(m.group(1)), c) for c in p.columns
                   if (m := HEAD_COL.match(c))))
    p = p.sort_values("y_true_days").reset_index(drop=True)
    y = p["y_true_days"].to_numpy(float)
    x = np.arange(len(y))
    pre = y < a.tau
    fig_, ax = plt.subplots(figsize=(10, 5))
    if pre.any():
        ax.axvspan(-0.5, x[pre].max() + 0.5, color=t["muted"], alpha=0.12,
                   lw=0)
        ax.text(x[pre].max() / 2, 0.98, f"preterm (n = {int(pre.sum())})",
                transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=9, color=t["secondary"])
        ax.text((x[pre].max() + len(x)) / 2, 0.98,
                f"term (n = {int((~pre).sum())})",
                transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=9, color=t["secondary"])
    ax.plot(x, p["pred_base_days"], color=t["secondary"], lw=1.2, ls="--",
            label="base")
    for h, c in cols:
        ax.plot(x, p[c], lw=1.5, alpha=0.9, color=hcolor(t, h),
                label=f"head {h}")
    ax.scatter(x[pre], y[pre], marker="^", s=22, color=t["primary"], zorder=5,
               label="true GA, preterm")
    ax.scatter(x[~pre], y[~pre], marker="o", s=14, facecolors="none",
               edgecolors=t["primary"], zorder=5, label="true GA, term")
    ax.axhline(a.tau, color=t["primary"], lw=0.9, ls=":")
    ax.set_xlabel("test subjects, all folds, sorted by true GA")
    ax.set_ylabel("GA (days)")
    ax.legend(fontsize=8, ncol=4, loc="lower right")
    finish(fig_, t, f"Every cascade head on every test subject  "
                    f"(lambda = {lam(D):g})",
           "Head k is stage k in every fold, so pooling over folds is fair "
           "here. A head missing from a fold (the chain stopped early) leaves "
           "a gap. Shaded = preterm; dotted = tau.",
           out, "dh_all_heads", p)


@fig("similarity")
def f_sim(D, t, out, a):
    folds = load_shap(a.dir_path)
    if not folds:
        print("  skipped similarity: no shap/*.npz (run with --shap)")
        return
    f_similarity(folds, t, out, a.router, a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/cascade_heads")
    ap.add_argument("--ablation", default=None,
                    help="the lambda = 0 run, drawn beside this one in the "
                         "MAE ladder")
    ap.add_argument("--out", default=None, help="default: <dir>/figures")
    ap.add_argument("--theme", default="light", choices=["light", "dark", "both"])
    ap.add_argument("--router", default="centroid",
                    choices=["centroid", "logit_scores", "logit_scores_x"])
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--only", nargs="+", default=None, choices=sorted(FIGS))
    a = ap.parse_args()

    a.dir_path = Path(a.dir)
    if not a.dir_path.exists():
        raise SystemExit(f"no such results directory: {a.dir_path}")
    D = load(a.dir_path)
    a.ablation_data = load(Path(a.ablation)) if a.ablation else None
    if a.tau is None:
        a.tau = float(D["config"].get("tau", 259.0))
    themes = ["light", "dark"] if a.theme == "both" else [a.theme]
    for theme in themes:
        t = vs.apply(theme)
        out = Path(a.out) if a.out else a.dir_path / (
            "figures_dark" if theme == "dark" else "figures")
        print(f"[{theme}] -> {out}")
        for name in (a.only or sorted(FIGS)):
            try:
                FIGS[name](D, t, out, a)
            except Exception as e:
                print(f"  skipped {name}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
