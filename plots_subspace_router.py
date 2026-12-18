#!/usr/bin/env python
"""Figures for subspace_router.py. Reads what that script wrote and refits
nothing. Runs nothing, submits nothing.

Head 0 is the base readout (retrained in WTA) and is drawn in neutral ink;
the new heads 1..K take palette slots 3..; preterm / term are slots 2 / 1
everywhere.

  sr_mae_ladder      every system's test MAE on all / preterm / term rows,
                     mean ± sd over folds
  sr_classify        sensitivity and specificity at tau, pooled test rows
  sr_subset_sweep    THE tuning figure: routed MAE and top-1 accuracy vs the
                     subset size m (tuning score and test score), and which
                     m each fold chose
  sr_draw_spread     per m, the spread of test MAE across subset draws: how
                     much the luck of the feature draw matters
  sr_vote_patterns   unanimous / majority / tie rates vs m, and how often
                     each pattern routes to the oracle head at m*
  sr_members         top-1 vs oracle per fold: each member, the vote, the
                     soft vote, the all-feature model, the majority class
  sr_feature_usage   which features the chosen members use, and the change
                     in tuning MAE when a feature is in a draw vs not
  sr_head_dynamics   rows won by each head per WTA epoch, mean prediction,
                     and head 0's error on the rows the base got right
  sr_head_traffic    rows each head receives: WTA set, oracle, router labels,
                     the vote on train and test
  sr_head_mae        each head's test MAE by class next to the original base
  sr_head0_shift     what training the base's last layer did: original base
                     vs retrained head 0 on the test rows
  sr_selection       oracle head vs voted / all-feature head, test rows
  sr_pred_vs_true    original base, retrained head 0 and the vote against
                     true GA, coloured by the head that served the row

  python plots_subspace_router.py --dir results/subspace_router --theme both
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba

import viz_style as vs

FIGS = {}
TABLES = ("systems", "systems_summary", "systems_pooled", "rows", "sweep",
          "subsets", "head_traffic", "head_dynamics", "head_stats",
          "router_diagnostics", "fold_summary")
PATTERNS = ("unanimous", "majority", "tie")


def fig(name):
    def deco(fn):
        FIGS[name] = fn
        return fn
    return deco


def load(d):
    out = {}
    for n in TABLES:
        p = d / f"{n}.csv"
        out[n] = pd.read_csv(p) if p.exists() else None
    cfg = d / "config.json"
    out["config"] = json.loads(cfg.read_text()) if cfg.exists() else {}
    return out


def tag(D):
    c = D["config"]
    anc = c.get("head0_anchor", 0)
    return (f"base loss {c.get('base_loss', '?')}; head 0 = base readout "
            f"({c.get('head0', '?')}{f', anchor {anc}' if anc else ''}) + "
            f"{c.get('heads', '?')} WTA heads on the {c.get('head_rows', '?')}"
            f" rows; router = mode of {c.get('n_models', '?')} "
            f"{c.get('router_model', '?')} on random feature subsets, m tuned "
            f"by {c.get('tune_on', '?')} ({c.get('tune_metric', '?')})")


def n_heads(D):
    return int(D["config"].get("heads", 2)) + 1


def n_models(D):
    return int(D["config"].get("n_models", 3))


def hcolor(t, h):
    return t["secondary"] if h == 0 else t["series"][(h + 1) % 8]


def hlabel(h):
    return "head 0 (base, retrained)" if h == 0 else f"head {h}"


def scolor(t, nm):
    if nm == "router_vote":
        return t["series"][0]
    if nm == "router_soft_vote":
        return t["series"][1]
    if nm == "router_full_features":
        return t["series"][2]
    if nm.startswith("router_member"):
        return to_rgba(t["series"][0], 0.45)
    if nm == "base_original":
        return t["primary"]
    if nm == "head0_trained":
        return t["secondary"]
    return t["muted"]


def finish(fig_, t, title, sub, out, name, table=None):
    fig_.tight_layout(rect=(0, 0, 1, 0.88))
    fig_.text(0.008, 0.99, title, ha="left", va="top", fontsize=12,
              fontweight="semibold")
    fig_.text(0.008, 0.935, sub, ha="left", va="top", fontsize=8.8,
              color=t["muted"], wrap=True)
    vs.save(fig_, out, name, table=table)


def sys_mean(D, nm, col="mae"):
    s = D["systems"]
    v = s.loc[s["system"] == nm, col]
    return float(v.mean()) if len(v) else np.nan


# ------------------------------------------------------------- ladder --
@fig("mae_ladder")
def f_ladder(D, t, out, a):
    s = D["systems"]
    if s is None:
        return
    cols = [("mae", "all test rows"), ("mae_preterm", "preterm rows"),
            ("mae_term", "term rows")]
    g = s.groupby("system")[[c for c, _ in cols]].agg(["mean", "std"])
    g = g.sort_values(("mae", "mean"))
    fig_, axes = plt.subplots(1, 3, figsize=(13, 0.36 * len(g) + 2.0),
                              sharey=True)
    y = np.arange(len(g))
    bar = [scolor(t, nm) for nm in g.index]
    for ax, (c, lab) in zip(axes, cols):
        ax.barh(y, g[(c, "mean")], xerr=g[(c, "std")], height=0.7, color=bar,
                error_kw={"ecolor": t["muted"], "lw": 0.9})
        for yi, m in zip(y, g[(c, "mean")]):
            ax.text(m + 0.4, yi, f"{m:.1f}", va="center", fontsize=7.5,
                    color=t["secondary"])
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("test MAE (days)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(g.index, fontsize=8.5)
    axes[0].invert_yaxis()
    tbl = g.copy()
    tbl.columns = [f"{c}_{st}" for c, st in tbl.columns]
    finish(fig_, t, "Test MAE ladder, split by true class",
           f"{tag(D)}.  Mean ± sd over folds, systems ordered by overall MAE."
           " router_vote = the tuned subspace vote; base_original = the "
           "class-balanced base before head training; oracle = nearest head "
           "to the truth (a ceiling, not a system).",
           out, "sr_mae_ladder", tbl.reset_index())


# ----------------------------------------------------------- classify --
@fig("classify")
def f_classify(D, t, out, a):
    p = D["systems_pooled"]
    if p is None:
        return
    p = p.sort_values("mae").reset_index(drop=True)
    fig_, ax = plt.subplots(figsize=(8.5, 0.36 * len(p) + 2.0))
    y = np.arange(len(p))
    for yi, r in p.iterrows():
        ax.plot([r["sensitivity"], r["specificity"]], [yi, yi],
                color=t["grid"], lw=2, zorder=1)
    ax.scatter(p["sensitivity"], y, s=46, color=t["series"][1], zorder=3,
               label="sensitivity (preterm rows called preterm)")
    ax.scatter(p["specificity"], y, s=46, color=t["series"][0], zorder=3,
               label="specificity (term rows called term)")
    for yi, r in p.iterrows():
        ax.text(1.03, yi, f"{r['sensitivity']:.2f} / {r['specificity']:.2f}",
                va="center", fontsize=7.5, color=t["secondary"])
    ax.set_yticks(y)
    ax.set_yticklabels(p["system"], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(-0.02, 1.2)
    ax.set_xlabel(f"rate at tau = {a.tau:.0f} d, pooled test rows")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.12),
              ncol=2)
    finish(fig_, t, "Prediction thresholded at tau: who gets called preterm",
           f"{tag(D)}.  One confusion matrix per system over all pooled test "
           "rows; systems ordered by pooled MAE.", out, "sr_classify",
           p[["system", "mae", "mae_preterm", "mae_term", "tp", "fp", "tn",
              "fn", "sensitivity", "specificity", "accuracy"]])


# -------------------------------------------------------- subset sweep --
def per_m(sw, cols):
    """Mean over draws within each fold, then mean / sd over folds."""
    f = sw.groupby(["fold", "m"])[cols].mean().reset_index()
    return f.groupby("m")[cols].agg(["mean", "std"])


@fig("subset_sweep")
def f_sweep(D, t, out, a):
    sw, fs = D["sweep"], D["fold_summary"]
    if sw is None:
        return
    g = per_m(sw, ["tune_mae", "test_mae", "tune_acc", "test_acc",
                   "test_mae_preterm", "test_mae_term"])
    m = g.index.to_numpy()
    fig_, axes = plt.subplots(1, 3, figsize=(15, 4.4),
                              gridspec_kw={"width_ratios": [1.2, 1.2, 0.8]})
    ax = axes[0]
    for c, lab, col, ls in (("tune_mae", "tuning (no test rows)",
                             t["series"][0], "--"),
                            ("test_mae", "test (diagnostic only)",
                             t["series"][0], "-"),
                            ("test_mae_preterm", "test, preterm rows",
                             t["series"][1], ":"),
                            ("test_mae_term", "test, term rows",
                             t["series"][2], ":")):
        mu, sd = g[(c, "mean")], g[(c, "std")]
        ax.plot(m, mu, marker="o", ms=5, color=col, ls=ls, label=lab)
        if c in ("tune_mae", "test_mae"):
            ax.fill_between(m, mu - sd, mu + sd, color=col, alpha=0.12, lw=0)
    for nm, lab in (("base_original", "base"), ("head0_trained", "head 0"),
                    ("best_fixed_head", "best fixed"), ("oracle", "oracle")):
        v = sys_mean(D, nm)
        if np.isfinite(v):
            ax.axhline(v, color=t["muted"], lw=0.9, ls="-.")
            ax.text(m.max(), v, f" {lab} {v:.1f}", fontsize=7, va="bottom",
                    ha="right", color=t["secondary"])
    ax.set_xscale("log", base=2)
    ax.set_xticks(m); ax.set_xticklabels(m)
    ax.set_xlabel("features per member, m")
    ax.set_ylabel("routed MAE (d)")
    ax.set_title("MAE of the 3-member vote", fontsize=10)
    ax.legend(fontsize=7.5)

    ax = axes[1]
    for c, lab, ls in (("tune_acc", "tuning", "--"), ("test_acc", "test", "-")):
        mu, sd = g[(c, "mean")], g[(c, "std")]
        ax.plot(m, mu, marker="o", ms=5, color=t["series"][0], ls=ls,
                label=lab)
        ax.fill_between(m, mu - sd, mu + sd, color=t["series"][0], alpha=0.12,
                        lw=0)
    rd = D["router_diagnostics"]
    if rd is not None:
        v = rd["majority_class_rate_test"].mean()
        ax.axhline(v, color=t["primary"], lw=1, ls="--")
        ax.text(m.max(), v, f" majority class {v:.2f}", fontsize=7,
                va="bottom", ha="right", color=t["secondary"])
        ax.axhline(1 / n_heads(D), color=t["muted"], lw=0.9, ls=":")
    ax.set_xscale("log", base=2)
    ax.set_xticks(m); ax.set_xticklabels(m)
    ax.set_xlabel("features per member, m")
    ax.set_ylabel("top-1 agreement with the oracle head")
    ax.set_title("Routing accuracy", fontsize=10)
    ax.legend(fontsize=7.5)

    ax = axes[2]
    if fs is not None and "m_star" in fs:
        cnt = fs["m_star"].dropna().astype(int).value_counts() \
            .reindex(m, fill_value=0)
        ax.bar(np.arange(len(m)), cnt.values, color=t["series"][0], width=0.7)
        for xi, c in enumerate(cnt.values):
            if c:
                ax.text(xi, c + 0.05, str(c), ha="center", fontsize=8,
                        color=t["secondary"])
        ax.set_xticks(np.arange(len(m))); ax.set_xticklabels(m)
        ax.set_xlabel("m* chosen")
        ax.set_ylabel("folds")
        ax.set_title("Selected subset size", fontsize=10)
    tbl = g.copy()
    tbl.columns = [f"{c}_{st}" for c, st in tbl.columns]
    finish(fig_, t, "How small should each router member's feature subset be?",
           f"{tag(D)}.  Mean over subset draws within a fold, then mean ± sd "
           "over folds. m* is picked on the dashed (tuning) curve only; the "
           "solid test curve is shown to judge that choice, not to make it. "
           "Dotted line in the middle = chance (1 / H).",
           out, "sr_subset_sweep", tbl.reset_index())


@fig("draw_spread")
def f_spread(D, t, out, a):
    sw = D["sweep"]
    if sw is None:
        return
    ms = sorted(sw["m"].unique())
    fig_, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharex=True)
    rng = np.random.default_rng(0)
    for ax, c, lab in ((axes[0], "tune_mae", "tuning MAE (d)"),
                       (axes[1], "test_mae", "test MAE (d)")):
        data = [sw.loc[sw["m"] == m, c].to_numpy() for m in ms]
        ax.boxplot(data, positions=np.arange(len(ms)), widths=0.55,
                   showfliers=False,
                   medianprops={"color": t["primary"]},
                   boxprops={"color": t["secondary"]},
                   whiskerprops={"color": t["secondary"]},
                   capprops={"color": t["secondary"]})
        for xi, v in enumerate(data):
            ax.scatter(xi + rng.uniform(-0.18, 0.18, len(v)), v, s=9,
                       color=t["series"][0], alpha=0.35, lw=0)
        sel = sw[sw["selected"]]
        for _, r in sel.iterrows():
            ax.scatter(ms.index(r["m"]), r[c], s=60, marker="*",
                       color=t["series"][1], zorder=4)
        ax.set_xticks(np.arange(len(ms))); ax.set_xticklabels(ms)
        ax.set_xlabel("features per member, m")
        ax.set_ylabel(lab)
    axes[0].set_title("every (fold, draw) on the tuning rows", fontsize=10)
    axes[1].set_title("the same routers on the test fold", fontsize=10)
    tbl = sw.groupby("m")[["tune_mae", "test_mae"]].describe()
    tbl.columns = [f"{c}_{st}" for c, st in tbl.columns]
    finish(fig_, t, "How much the luck of the feature draw matters",
           f"{tag(D)}.  One dot per fold x draw; stars = the deployed (m*, "
           "draw) of each fold. A wide box at m* means the result depends "
           "on which features happened to be drawn.",
           out, "sr_draw_spread", tbl.reset_index())


# -------------------------------------------------------- vote patterns --
@fig("vote_patterns")
def f_patterns(D, t, out, a):
    sw, r = D["sweep"], D["rows"]
    if sw is None:
        return
    cols = [f"test_{p}_rate" for p in PATTERNS]
    g = sw.groupby("m")[cols].mean()
    ms = g.index.to_numpy()
    fig_, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    ax = axes[0]
    bottom = np.zeros(len(g))
    pcol = [t["series"][2], t["series"][0], t["series"][1]]
    for c, p, col in zip(cols, PATTERNS, pcol):
        ax.bar(np.arange(len(g)), g[c], bottom=bottom, color=col, width=0.7,
               label=p)
        bottom += g[c].to_numpy()
    ax.set_xticks(np.arange(len(g))); ax.set_xticklabels(ms)
    ax.set_xlabel("features per member, m")
    ax.set_ylabel("share of test rows")
    ax.set_title("How the 3 members agree", fontsize=10)
    ax.legend(fontsize=8)
    tbl = g.reset_index()

    ax = axes[1]
    if r is not None:
        te = r[r["split"] == "test"]
        rows = []
        for p in PATTERNS:
            m = te["vote_pattern"] == p
            for cls, cm in (("preterm", te["is_preterm"]),
                            ("term", ~te["is_preterm"])):
                mm = m & cm
                rows.append({"pattern": p, "class": cls, "n": int(mm.sum()),
                             "top1": float((te.loc[mm, "sel_vote"] ==
                                            te.loc[mm, "oracle_head"]).mean())
                             if mm.any() else np.nan})
        pt = pd.DataFrame(rows)
        x = np.arange(len(PATTERNS)); w = 0.38
        for i, (cls, col) in enumerate((("preterm", t["series"][1]),
                                        ("term", t["series"][0]))):
            d = pt[pt["class"] == cls].set_index("pattern").reindex(PATTERNS)
            ax.bar(x + (i - 0.5) * w, d["top1"].fillna(0), w, color=col,
                   label=cls)
            for xi, (v, n) in enumerate(zip(d["top1"], d["n"])):
                ax.text(xi + (i - 0.5) * w, (0 if np.isnan(v) else v) + 0.02,
                        f"n={int(n)}", ha="center", fontsize=7,
                        color=t["secondary"])
        ax.set_xticks(x); ax.set_xticklabels(PATTERNS)
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("vote = oracle head")
        ax.set_title("At m*: is a unanimous vote more often right?",
                     fontsize=10)
        ax.legend(fontsize=8)
        tbl = pd.concat(
            [tbl, pt], axis=0, ignore_index=True)
    finish(fig_, t, "Vote structure: agreement between the members",
           f"{tag(D)}.  Left: mean over folds and draws. Right: deployed "
           "routers, test rows pooled over folds. tie = all members name a "
           f"different head, settled by --tie-break "
           f"{D['config'].get('tie_break', '?')}.",
           out, "sr_vote_patterns", tbl)


# ------------------------------------------------------------- members --
@fig("members")
def f_members(D, t, out, a):
    rd = D["router_diagnostics"]
    if rd is None:
        return
    nm = n_models(D)
    cols = ([(f"member{j + 1}_top1_acc", f"member {j + 1}") for j in range(nm)]
            + [("vote_top1_acc", "vote (mode)"),
               ("soft_top1_acc", "soft vote"),
               ("full_top1_acc", "all features"),
               ("majority_class_rate_test", "majority class")])
    cols = [(c, l) for c, l in cols if c in rd]
    fig_, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(cols))
    rng = np.random.default_rng(1)
    for xi, (c, l) in enumerate(cols):
        v = rd[c].to_numpy()
        col = (t["series"][0] if c == "vote_top1_acc" else
               t["series"][1] if c == "soft_top1_acc" else
               t["series"][2] if c == "full_top1_acc" else
               t["primary"] if c.startswith("majority") else
               to_rgba(t["series"][0], 0.45))
        ax.bar(xi, v.mean(), 0.6, color=col)
        ax.scatter(xi + rng.uniform(-0.15, 0.15, len(v)), v, s=14,
                   color=t["primary"], zorder=3, lw=0)
        ax.text(xi, v.mean() + 0.02, f"{v.mean():.2f}", ha="center",
                fontsize=8, color=t["secondary"])
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in cols], fontsize=8.5)
    ax.set_ylabel("top-1 agreement with the oracle head, test")
    ax.set_ylim(0, 1.05)
    finish(fig_, t, "Does voting beat its members?",
           f"{tag(D)}.  Bars = mean over folds, dots = folds. The vote helps "
           "only if it beats every member AND the majority-class router "
           "(always name the most common head).",
           out, "sr_members",
           rd[["fold"] + [c for c, _ in cols]])


# ------------------------------------------------------- feature usage --
@fig("feature_usage")
def f_features(D, t, out, a):
    sb, sw = D["subsets"], D["sweep"]
    names = D["config"].get("feature_names")
    if sb is None or sw is None or not names:
        return
    nf = len(names)
    # (a) chosen members: how often each feature appears
    sel = sb[sb["selected"]]
    cnt = np.zeros(nf)
    for s in sel["features"]:
        for i in str(s).split(";"):
            if i != "":
                cnt[int(i)] += 1
    # (b) inclusion effect on tuning MAE, within (fold, m), m < nf
    key = ["fold", "m", "draw"]
    inc = {}
    for kk, g in sb.groupby(key):
        fs = set()
        for s in g["features"]:
            fs |= {int(i) for i in str(s).split(";") if i != ""}
        inc[kk] = fs
    sw2 = sw[sw["m"] < nf].copy()
    eff = np.full(nf, np.nan)
    for f in range(nf):
        diffs = []
        sw2["has"] = [f in inc.get((r.fold, r.m, r.draw), set())
                      for r in sw2.itertuples()]
        for _, g in sw2.groupby(["fold", "m"]):
            if g["has"].any() and (~g["has"]).any():
                diffs.append(g.loc[g["has"], "tune_mae"].mean()
                             - g.loc[~g["has"], "tune_mae"].mean())
        if diffs:
            eff[f] = float(np.mean(diffs))
    order = np.argsort(np.nan_to_num(eff, nan=0.0))
    fig_, axes = plt.subplots(1, 2, figsize=(13, 0.28 * nf + 2.2),
                              sharey=True)
    y = np.arange(nf)
    axes[0].barh(y, cnt[order], color=t["series"][0], height=0.7)
    for yi, c in zip(y, cnt[order]):
        if c:
            axes[0].text(c + 0.05, yi, f"{int(c)}", va="center", fontsize=7,
                         color=t["secondary"])
    axes[0].set_xlabel("times in a deployed member (all folds)")
    axes[0].set_title("Features the chosen members use", fontsize=10)
    e = eff[order]
    axes[1].barh(y, np.nan_to_num(e), height=0.7,
                 color=[t["series"][2] if v < 0 else t["series"][1]
                        for v in np.nan_to_num(e)])
    axes[1].axvline(0, color=t["muted"], lw=0.9)
    axes[1].set_xlabel("tuning MAE with the feature − without (d)")
    axes[1].set_title("Effect of drawing the feature (negative = helps)",
                      fontsize=10)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([names[i] for i in order], fontsize=8)
    axes[0].invert_yaxis()
    finish(fig_, t, "Which input features carry the routing signal",
           f"{tag(D)}.  Right: within each fold and m < all features, mean "
           "tuning MAE of the draws whose members include the feature minus "
           "those that do not, averaged. Tuning rows only -- no test rows.",
           out, "sr_feature_usage",
           pd.DataFrame({"feature": names, "n_in_deployed_members": cnt,
                         "tune_mae_effect_days": eff}))


# ------------------------------------------------------------ dynamics --
@fig("head_dynamics")
def f_dynamics(D, t, out, a):
    dy = D["head_dynamics"]
    if dy is None:
        return
    g = dy.groupby(["epoch", "head"], as_index=False)[
        ["n_win_preterm", "n_win_term", "mean_pred_days",
         "head0_mae_anchor_rows_days"]].mean()
    rows = [("n_win_preterm", "preterm rows won"),
            ("n_win_term", "term rows won"),
            ("mean_pred_days", "mean prediction on WTA rows (d)")]
    fig_, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, (c, lab) in zip(axes, rows):
        for h, d in g.groupby("head"):
            ax.plot(d["epoch"], d[c], color=hcolor(t, h), lw=1.8,
                    ls="--" if h == 0 else "-", label=hlabel(h))
            ax.text(d["epoch"].iloc[-1] * 1.01, d[c].iloc[-1], f"{h}",
                    fontsize=8, va="center", color=hcolor(t, h))
        ax.set_xlabel("WTA epoch")
        ax.set_title(lab, fontsize=10)
    axes[2].axhline(a.tau, color=t["muted"], lw=0.9, ls=":")
    axes[0].legend(fontsize=8)
    d0 = g[g["head"] == 0]
    axes[3].plot(d0["epoch"], d0["head0_mae_anchor_rows_days"],
                 color=hcolor(t, 0), lw=1.8)
    axes[3].set_xlabel("WTA epoch")
    axes[3].set_ylabel("MAE (d)")
    axes[3].set_title("head 0 on the rows the base got RIGHT", fontsize=10)
    if len(d0) and np.isfinite(d0["head0_mae_anchor_rows_days"].iloc[0]):
        axes[3].axhline(d0["head0_mae_anchor_rows_days"].iloc[0],
                        color=t["muted"], lw=0.9, ls=":")
    finish(fig_, t, "WTA training: which head wins which rows",
           f"{tag(D)}.  Mean over folds per epoch, on the WTA rows. Head 0 "
           "(dashed) is the base readout and is trained here too. Right: "
           "head 0's error on the correctly classified training rows, which "
           "it is not trained on unless the anchor is on -- a rising curve is "
           "the base forgetting. Dotted = its value after epoch 1.",
           out, "sr_head_dynamics", g)


# ------------------------------------------------------------- traffic --
@fig("head_traffic")
def f_traffic(D, t, out, a):
    tf = D["head_traffic"]
    if tf is None:
        return
    stages = [("wta_train", "WTA rows\n(final winner)"),
              ("train_oracle", "training rows\noracle"),
              ("router_labels", "router rows\n(labels)"),
              ("train_vote", "training rows\nvote"),
              ("test_oracle", "test rows\noracle"),
              ("test_vote", "test rows\nvote"),
              ("test_full_features", "test rows\nall-feature model")]
    stages = [(s, l) for s, l in stages if (tf["stage"] == s).any()]
    g = tf.groupby(["stage", "head"], as_index=False)[
        ["n_preterm", "n_term", "n"]].sum()
    H = n_heads(D)
    fig_, axes = plt.subplots(1, len(stages), squeeze=False,
                              figsize=(2.2 * len(stages) + 0.8, 4.4))
    x = np.arange(H)
    for ax, (st, lab) in zip(axes[0], stages):
        d = g[g["stage"] == st].set_index("head").reindex(x).fillna(0)
        ax.bar(x, d["n_term"], color=t["series"][0], width=0.72,
               label="term")
        ax.bar(x, d["n_preterm"], bottom=d["n_term"], color=t["series"][1],
               width=0.72, label="preterm")
        tot = max(d["n"].sum(), 1)
        for xi in x:
            ax.text(xi, d["n"][xi] + 0.012 * tot,
                    f"{int(d['n_preterm'][xi])}+{int(d['n_term'][xi])}",
                    ha="center", va="bottom", fontsize=7,
                    color=t["secondary"])
        ax.set_xticks(x)
        ax.set_xticklabels(["0\nbase"] + [str(h) for h in x[1:]], fontsize=8)
        ax.set_title(lab, fontsize=8.8)
        ax.margins(y=0.12)
    axes[0, 0].set_ylabel("rows, summed over folds")
    axes[0, 0].legend(fontsize=8, loc="upper right")
    finish(fig_, t, "Rows each head receives: training, oracle, router",
           f"{tag(D)}.  Labels are preterm+term counts. Router rows = the "
           "rows the members are fit on, labelled by their oracle head.",
           out, "sr_head_traffic", g)


# ------------------------------------------------------------ head mae --
@fig("head_mae")
def f_head_mae(D, t, out, a):
    hs, s = D["head_stats"], D["systems"]
    if hs is None or s is None:
        return
    g = hs[hs["split"] == "test"].groupby("head")[
        ["mae", "mae_preterm", "mae_term", "pred_mean_days", "pred_sd_days",
         "mean_abs_shift_vs_base_days"]].mean()
    b = s[s["system"] == "base_original"][["mae", "mae_preterm",
                                          "mae_term"]].mean()
    labels = ["base (original)"] + [hlabel(h) for h in g.index]
    pre = [b["mae_preterm"]] + list(g["mae_preterm"])
    trm = [b["mae_term"]] + list(g["mae_term"])
    fig_, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(labels)); w = 0.38
    ax.bar(x - w / 2, pre, w, color=t["series"][1], label="preterm rows")
    ax.bar(x + w / 2, trm, w, color=t["series"][0], label="term rows")
    for xi, (p, q) in enumerate(zip(pre, trm)):
        ax.text(xi - w / 2, p + 0.5, f"{p:.0f}", ha="center", fontsize=8,
                color=t["secondary"])
        ax.text(xi + w / 2, q + 0.5, f"{q:.0f}", ha="center", fontsize=8,
                color=t["secondary"])
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("test MAE if it served every row (d)")
    ax.legend(fontsize=8)
    hx = np.arange(len(g))
    ax2.bar(hx, g["pred_mean_days"], yerr=g["pred_sd_days"], width=0.6,
            color=[hcolor(t, h) for h in g.index],
            error_kw={"ecolor": t["muted"], "lw": 0.9})
    ax2.axhline(a.tau, color=t["muted"], lw=0.9, ls=":")
    ax2.set_ylim(g["pred_mean_days"].min() - 40, g["pred_mean_days"].max() + 25)
    for xi, (m, sh) in enumerate(zip(g["pred_mean_days"],
                                     g["mean_abs_shift_vs_base_days"])):
        ax2.text(xi, ax2.get_ylim()[0] + 3, f"{m:.0f} d\n|Δbase| {sh:.1f}",
                 ha="center", va="bottom", fontsize=7.5, color=t["surface"])
    ax2.set_xticks(hx); ax2.set_xticklabels([str(h) for h in g.index])
    ax2.set_ylabel("test prediction, mean ± sd across rows (d)")
    finish(fig_, t, "What each head is: its level and its error by class",
           f"{tag(D)}.  Mean over folds. Right-panel labels: mean level and "
           "the mean |head − original base| per row. Dotted line = tau.",
           out, "sr_head_mae", g.reset_index())


# --------------------------------------------------------- head 0 shift --
@fig("head0_shift")
def f_shift(D, t, out, a):
    r = D["rows"]
    if r is None:
        return
    te = r[r["split"] == "test"]
    b, h0, y = (te["pred_base_original_days"].to_numpy(),
                te["pred_h0_days"].to_numpy(), te["y_true_days"].to_numpy())
    pt = te["is_preterm"].to_numpy(bool)
    fig_, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    lim = (min(b.min(), h0.min()) - 5, max(b.max(), h0.max()) + 5)
    for m, col, lab in ((~pt, t["series"][0], "term"),
                        (pt, t["series"][1], "preterm")):
        ax.scatter(b[m], h0[m], s=22, color=col, alpha=0.85, label=lab)
    ax.plot(lim, lim, color=t["muted"], lw=0.9)
    ax.axvline(a.tau, color=t["muted"], lw=0.9, ls=":")
    ax.axhline(a.tau, color=t["muted"], lw=0.9, ls=":")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("original base prediction (d)")
    ax.set_ylabel("head 0 after WTA (d)")
    ax.set_title("Same row, before and after retraining the last layer",
                 fontsize=9.5)
    ax.legend(fontsize=8)
    ax = axes[1]
    eb, eh = np.abs(b - y), np.abs(h0 - y)
    for m, col, lab in ((~pt, t["series"][0], "term"),
                        (pt, t["series"][1], "preterm")):
        ax.scatter(eb[m], eh[m], s=22, color=col, alpha=0.85, label=lab)
    mx = max(eb.max(), eh.max()) + 3
    ax.plot([0, mx], [0, mx], color=t["muted"], lw=0.9)
    ax.set_xlim(0, mx); ax.set_ylim(0, mx)
    ax.set_xlabel("|error| original base (d)")
    ax.set_ylabel("|error| head 0 after WTA (d)")
    better = float(np.mean(eh < eb))
    ax.set_title(f"Below the line = retraining helped ({better:.0%} of rows)",
                 fontsize=9.5)
    tbl = pd.DataFrame({"class": ["preterm", "term", "all"],
                        "mae_base": [eb[pt].mean(), eb[~pt].mean(), eb.mean()],
                        "mae_head0": [eh[pt].mean(), eh[~pt].mean(),
                                      eh.mean()],
                        "mean_shift_days": [(h0 - b)[pt].mean(),
                                            (h0 - b)[~pt].mean(),
                                            (h0 - b).mean()]})
    finish(fig_, t, "What training the base's last layer in WTA did",
           f"{tag(D)}.  Test rows pooled over folds. Head 0 is fit only on the "
           "misclassified training rows it wins (plus the anchor rows, when "
           "on), so it may drift on the rows the base already got right.",
           out, "sr_head0_shift", tbl)


# ----------------------------------------------------------- selection --
@fig("selection")
def f_selection(D, t, out, a):
    r = D["rows"]
    if r is None:
        return
    r = r[r["split"] == "test"]
    H = n_heads(D)
    rules = [("sel_vote", "vote"), ("sel_full_features", "all features")]
    groups = [("preterm", r["is_preterm"]), ("term", ~r["is_preterm"])]
    fig_, axes = plt.subplots(2, 2, figsize=(9, 8))
    tbl = []
    for i, (gn, m) in enumerate(groups):
        for j, (col, rn) in enumerate(rules):
            ax = axes[i, j]
            C = np.zeros((H, H))
            for o, s_ in zip(r.loc[m, "oracle_head"], r.loc[m, col]):
                C[int(o), int(s_)] += 1
            ax.imshow(C, cmap=vs.CMAP_SEQ, vmin=0, vmax=max(C.max(), 1))
            for o in range(H):
                for s_ in range(H):
                    if C[o, s_]:
                        ax.text(s_, o, int(C[o, s_]), ha="center",
                                va="center", fontsize=9,
                                color="#ffffff" if C[o, s_] > 0.55 * C.max()
                                else "#0b0b0b")
                    tbl.append({"class": gn, "rule": rn, "oracle_head": o,
                                "routed_head": s_, "n": int(C[o, s_])})
            hit = np.trace(C) / max(C.sum(), 1)
            ax.set_title(f"{gn} rows, {rn}: {hit:.0%} on the oracle head",
                         fontsize=9.5)
            ax.set_xticks(range(H)); ax.set_yticks(range(H))
            ax.set_xlabel("head the router picked")
            ax.set_ylabel("oracle head")
            ax.grid(False)
    finish(fig_, t, "Oracle head against routed head, test rows",
           f"{tag(D)}.  Counts pooled over folds; the diagonal is a correct "
           "route. Head 0 = the base readout.", out, "sr_selection",
           pd.DataFrame(tbl))


# -------------------------------------------------------- pred vs true --
@fig("pred_vs_true")
def f_pvt(D, t, out, a):
    r = D["rows"]
    if r is None:
        return
    r = r[r["split"] == "test"].reset_index(drop=True)
    H = n_heads(D)
    P = r[[f"pred_h{h}_days" for h in range(H)]].to_numpy()
    y = r["y_true_days"].to_numpy()
    b = r["pred_base_original_days"].to_numpy()
    panels = [("original base", b, None),
              ("head 0 after WTA", P[:, 0], np.zeros(len(r), int)),
              ("subspace vote", None, r["sel_vote"].to_numpy())]
    fig_, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), sharex=True,
                              sharey=True)
    lim = (min(y.min(), P.min(), b.min()) - 5,
           max(y.max(), P.max(), b.max()) + 5)
    pt = y < a.tau
    for ax, (lab, p, sel) in zip(axes, panels):
        if p is None:
            p = P[np.arange(len(r)), sel]
        if sel is None:
            ax.scatter(y, p, s=22, color=t["primary"], alpha=0.8,
                       label=f"base (n = {len(r)})")
        else:
            for h in range(H):
                m = sel == h
                if m.any():
                    ax.scatter(y[m], p[m], s=22, color=hcolor(t, h),
                               alpha=0.85,
                               label=f"{hlabel(h)} (n = {int(m.sum())})")
        ax.plot(lim, lim, color=t["muted"], lw=0.9)
        ax.axvline(a.tau, color=t["muted"], lw=0.9, ls=":")
        ax.axhline(a.tau, color=t["muted"], lw=0.9, ls=":")
        e = np.abs(p - y)
        ax.set_title(f"{lab}: MAE {e.mean():.1f} d  (preterm "
                     f"{e[pt].mean():.1f}, term {e[~pt].mean():.1f})",
                     fontsize=9)
        ax.set_xlabel("true GA (d)")
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.legend(fontsize=7, loc="upper left")
    axes[0].set_ylabel("prediction (d)")
    finish(fig_, t, "Prediction against true GA, test rows",
           f"{tag(D)}.  Pooled over folds; colour = the head that served the "
           "row. Dotted lines = tau: off-diagonal quadrants are "
           "misclassified rows.", out, "sr_pred_vs_true")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/subspace_router")
    ap.add_argument("--out", default=None, help="default: <dir>/figures")
    ap.add_argument("--theme", default="light",
                    choices=["light", "dark", "both"])
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--only", nargs="+", default=None, choices=sorted(FIGS))
    a = ap.parse_args()

    d = Path(a.dir)
    if not d.exists():
        raise SystemExit(f"no such results directory: {d}")
    D = load(d)
    if a.tau is None:
        a.tau = float(D["config"].get("tau", 259.0))
    themes = ["light", "dark"] if a.theme == "both" else [a.theme]
    for theme in themes:
        t = vs.apply(theme)
        out = Path(a.out) if a.out else d / (
            "figures_dark" if theme == "dark" else "figures")
        print(f"[{theme}] -> {out}")
        for name in (a.only or sorted(FIGS)):
            try:
                FIGS[name](D, t, out, a)
            except Exception as e:
                print(f"  skipped {name}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
