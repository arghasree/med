#!/usr/bin/env python
"""Figures for base_head_router.py. Reads what that script wrote and refits
nothing. Runs nothing, submits nothing.

Head 0 is the original model's readout and is drawn in neutral ink; the
trained heads 1..K (ranked by mean training prediction, 1 = lowest GA) take
palette slots 1..K. Preterm / term are slots 2 / 1 everywhere.

  bh_mae_ladder     every system's test MAE on all / preterm / term rows,
                    mean ± sd over folds, one shared system order
  bh_classify       sensitivity and specificity at tau per system, from the
                    pooled test rows
  bh_head_traffic   rows each head receives, preterm + term stacked: WTA
                    training set, oracle on train and test, then the router's
                    sequential and round-robin picks on train and test
  bh_head_dynamics  rows won by each head per WTA epoch (preterm, term)
  bh_selection      oracle head vs routed head on the test rows, sequential
                    and round robin, split preterm / term
  bh_head_mae       each head's own test MAE on preterm and term rows, next
                    to the GA level it predicts
  bh_pred_vs_true   routed prediction against true GA, coloured by the head
                    the router picked
  bh_router_diag    per variant: pairwise accuracy, top-1 vs oracle, regret,
                    share of rows kept on head 0

Per-head figures follow one router variant (--variant, default D, the
proposed soft/emb router; falls back to the first one in the run).

  python plots_base_head_router.py --dir results/base_head_router --theme both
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
TABLES = ("systems", "systems_summary", "systems_pooled", "rows",
          "head_traffic", "head_dynamics", "head_stats", "router_dynamics",
          "router_diagnostics", "fold_summary")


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
    loss = c.get("base_loss", "?")
    if loss == "weighted":
        loss = (f"weighted (omega = {c.get('base_omega', '?')}, R = "
                f"{c.get('base_ratio', '?')})")
    return (f"base loss {loss}, head 0 = base readout + "
            f"{c.get('heads', '?')} WTA heads on the {c.get('head_rows', '?')}"
            f" training rows, lambda = {c.get('disagree', '?')}, router T = "
            f"{c.get('temperature', '?')} d")


def n_heads(D):
    return int(D["config"].get("heads", 4)) + 1


def hcolor(t, h):
    return t["secondary"] if h == 0 else t["series"][(h - 1) % 8]


def hlabel(h):
    return "head 0 (base)" if h == 0 else f"head {h}"


def scolor(t, nm):
    """System -> colour: routers by variant slot, head 0 in primary ink,
    everything else muted."""
    for i, v in enumerate("ABCD"):
        if nm.startswith(f"router_{v}_"):
            return t["series"][i]
    return t["primary"] if nm == "head0_base" else t["muted"]


def finish(fig_, t, title, sub, out, name, table=None):
    fig_.tight_layout(rect=(0, 0, 1, 0.88))
    fig_.text(0.008, 0.99, title, ha="left", va="top", fontsize=12,
              fontweight="semibold")
    fig_.text(0.008, 0.935, sub, ha="left", va="top", fontsize=8.8,
              color=t["muted"], wrap=True)
    vs.save(fig_, out, name, table=table)


def variant(D, a):
    r = D["router_diagnostics"]
    have = sorted(r["variant"].unique()) if r is not None else []
    return a.variant if a.variant in have else (have[0] if have else None)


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
    bar = [to_rgba(scolor(t, nm), 0.5 if nm.endswith("_roundrobin") else 1)
           for nm in g.index]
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
           f"{tag(D)}.  Mean ± sd over folds; systems ordered by overall "
           "MAE in all three panels. *_sequential = Algorithm 2 starting at "
           "head 0; *_roundrobin faded. oracle picks the head nearest the "
           "true GA -- a ceiling, not a system.",
           out, "bh_mae_ladder", tbl.reset_index())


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
           "rows; systems ordered by pooled MAE. Labels: sensitivity / "
           "specificity.", out, "bh_classify",
           p[["system", "mae", "mae_preterm", "mae_term", "tp", "fp", "tn",
              "fn", "sensitivity", "specificity", "accuracy"]])


# ------------------------------------------------------------ traffic --
@fig("head_traffic")
def f_traffic(D, t, out, a):
    tf = D["head_traffic"]
    v = variant(D, a)
    if tf is None:
        return
    stages = [("wta_train", "WTA training rows\n(final winner)"),
              ("train_oracle", "all training rows\noracle winner"),
              (f"train_sequential_{v}", f"training rows\nrouter {v} sequential"),
              (f"train_roundrobin_{v}", f"training rows\nrouter {v} round robin"),
              ("test_oracle", "test rows\noracle winner"),
              (f"test_sequential_{v}", f"test rows\nrouter {v} sequential"),
              (f"test_roundrobin_{v}", f"test rows\nrouter {v} round robin")]
    stages = [(s, l) for s, l in stages if (tf["stage"] == s).any()]
    g = tf.groupby(["stage", "head"], as_index=False)[
        ["n_preterm", "n_term", "n"]].sum()
    H = n_heads(D)
    fig_, axes = plt.subplots(1, len(stages), squeeze=False,
                              figsize=(2.35 * len(stages) + 0.8, 4.4))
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
           f"{tag(D)}.  Labels are preterm+term counts. Left: the rows the "
           "WTA loss handed each head. Oracle = head nearest the true GA. "
           "The router panels are what is deployed.",
           out, "bh_head_traffic", g)


# ----------------------------------------------------------- dynamics --
@fig("head_dynamics")
def f_dynamics(D, t, out, a):
    dy = D["head_dynamics"]
    if dy is None:
        return
    g = dy.groupby(["epoch", "head"], as_index=False)[
        ["n_win_preterm", "n_win_term", "mean_pred_days"]].mean()
    rows = [("n_win_preterm", "preterm rows won"),
            ("n_win_term", "term rows won"),
            ("mean_pred_days", "mean prediction (d)")]
    fig_, axes = plt.subplots(1, 3, figsize=(13, 4.2))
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
    finish(fig_, t, "WTA training: which head wins which rows",
           f"{tag(D)}.  Mean over folds of the per-epoch count on the WTA "
           "training rows. Head 0 (dashed) is frozen: rows it wins train no "
           "one beyond the eps leak. Dotted line = tau.",
           out, "bh_head_dynamics", g)


# ---------------------------------------------------------- selection --
@fig("selection")
def f_selection(D, t, out, a):
    r = D["rows"]
    v = variant(D, a)
    if r is None or v is None:
        return
    r = r[r["split"] == "test"]
    H = n_heads(D)
    rules = [(f"sel_sequential_{v}", "sequential"),
             (f"sel_roundrobin_{v}", "round robin")]
    groups = [("preterm", r["is_preterm"]), ("term", ~r["is_preterm"])]
    fig_, axes = plt.subplots(2, 2, figsize=(9.5, 8.2))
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
    finish(fig_, t, f"Router {v}: oracle head against routed head, test rows",
           f"{tag(D)}.  Counts pooled over folds; the diagonal is a correct "
           "route. Head 0 = the base readout.", out, "bh_selection",
           pd.DataFrame(tbl))


# ----------------------------------------------------------- head mae --
@fig("head_mae")
def f_head_mae(D, t, out, a):
    hs = D["head_stats"]
    if hs is None:
        return
    g = hs[hs["split"] == "test"].groupby("head")[
        ["mae", "mae_preterm", "mae_term", "pred_mean_days", "pred_sd_days",
         "nonbias_sd_vs_head0_days", "mean_offset_vs_head0_days"]].mean()
    fig_, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(g)); w = 0.38
    ax.bar(x - w / 2, g["mae_preterm"], w, color=t["series"][1],
           label="preterm rows")
    ax.bar(x + w / 2, g["mae_term"], w, color=t["series"][0],
           label="term rows")
    for xi, (p, q) in enumerate(zip(g["mae_preterm"], g["mae_term"])):
        ax.text(xi - w / 2, p + 0.5, f"{p:.0f}", ha="center", fontsize=8,
                color=t["secondary"])
        ax.text(xi + w / 2, q + 0.5, f"{q:.0f}", ha="center", fontsize=8,
                color=t["secondary"])
    ax.set_xticks(x); ax.set_xticklabels([hlabel(h) for h in g.index],
                                         fontsize=8.5)
    ax.set_ylabel("test MAE if this head served every row (d)")
    ax.legend(fontsize=8)
    ax2.bar(x, g["pred_mean_days"], yerr=g["pred_sd_days"], width=0.6,
            color=[hcolor(t, h) for h in g.index],
            error_kw={"ecolor": t["muted"], "lw": 0.9})
    ax2.axhline(a.tau, color=t["muted"], lw=0.9, ls=":")
    ax2.set_ylim(g["pred_mean_days"].min() - 40, g["pred_mean_days"].max() + 25)
    for xi, (m, nb) in enumerate(zip(g["pred_mean_days"],
                                     g["nonbias_sd_vs_head0_days"])):
        ax2.text(xi, ax2.get_ylim()[0] + 3, f"{m:.0f} d\n±{nb:.1f}",
                 ha="center", va="bottom", fontsize=7.5, color=t["surface"])
    ax2.set_xticks(x); ax2.set_xticklabels([str(h) for h in g.index])
    ax2.set_ylabel("test prediction, mean ± sd across rows (d)")
    finish(fig_, t, "What each head is: its level and its error by class",
           f"{tag(D)}.  Mean over folds. Right-panel labels: mean level and "
           "the sd of (head − head 0) across rows -- 0 would be a pure bias "
           "shift of the base. Dotted line = tau.",
           out, "bh_head_mae", g.reset_index())


# ------------------------------------------------------- pred vs true --
@fig("pred_vs_true")
def f_pvt(D, t, out, a):
    r = D["rows"]
    v = variant(D, a)
    if r is None or v is None:
        return
    r = r[r["split"] == "test"].reset_index(drop=True)
    H = n_heads(D)
    P = r[[f"pred_h{h}_days" for h in range(H)]].to_numpy()
    rules = [("base", None), (f"router {v} sequential", f"sel_sequential_{v}"),
             (f"router {v} round robin", f"sel_roundrobin_{v}")]
    fig_, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), sharex=True,
                              sharey=True)
    y = r["y_true_days"].to_numpy()
    lim = (min(y.min(), P.min()) - 5, max(y.max(), P.max()) + 5)
    for ax, (lab, col) in zip(axes, rules):
        sel = np.zeros(len(r), int) if col is None else r[col].to_numpy()
        p = P[np.arange(len(r)), sel]
        for h in range(H):
            m = sel == h
            if m.any():
                ax.scatter(y[m], p[m], s=22, color=hcolor(t, h), alpha=0.85,
                           label=f"{hlabel(h)} (n = {int(m.sum())})")
        ax.plot(lim, lim, color=t["muted"], lw=0.9)
        ax.axvline(a.tau, color=t["muted"], lw=0.9, ls=":")
        ax.axhline(a.tau, color=t["muted"], lw=0.9, ls=":")
        pt = y < a.tau
        ax.set_title(f"{lab}: MAE {np.abs(p - y).mean():.1f} d  (preterm "
                     f"{np.abs(p - y)[pt].mean():.1f}, term "
                     f"{np.abs(p - y)[~pt].mean():.1f})", fontsize=9)
        ax.set_xlabel("true GA (d)")
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.legend(fontsize=7, loc="upper left")
    axes[0].set_ylabel("prediction (d)")
    finish(fig_, t, "Routed prediction against true GA, test rows",
           f"{tag(D)}.  Pooled over folds; colour = the head that served the "
           "row. Dotted lines = tau: off-diagonal quadrants are "
           "misclassified rows.", out, "bh_pred_vs_true")


# -------------------------------------------------------- router diag --
@fig("router_diag")
def f_diag(D, t, out, a):
    d = D["router_diagnostics"]
    if d is None:
        return
    panels = [("test_pair_acc", None, "pairwise accuracy", None),
              ("seq_top1_acc_vs_oracle", "rr_top1_acc_vs_oracle",
               "top-1 vs oracle head", "majority_rate_test"),
              ("seq_mean_regret_days", "rr_mean_regret_days",
               "regret vs oracle (d)", None),
              ("seq_keeps_head0", "rr_keeps_head0",
               "share of rows left on head 0", "oracle_is_head0")]
    g = d.groupby("variant").mean(numeric_only=True)
    sd = d.groupby("variant").std(numeric_only=True)
    fig_, axes = plt.subplots(1, 4, figsize=(14, 3.9))
    x = np.arange(len(g)); w = 0.38
    col = [t["series"]["ABCD".index(v)] for v in g.index]
    for ax, (c1, c2, lab, ref) in zip(axes, panels):
        if c2 is None:
            ax.bar(x, g[c1], 0.6, yerr=sd[c1], color=col,
                   error_kw={"ecolor": t["muted"], "lw": 0.9})
        else:
            ax.bar(x - w / 2, g[c1], w, yerr=sd[c1], color=col,
                   error_kw={"ecolor": t["muted"], "lw": 0.9})
            ax.bar(x + w / 2, g[c2], w, yerr=sd[c2],
                   color=[to_rgba(c, 0.5) for c in col],
                   error_kw={"ecolor": t["muted"], "lw": 0.9})
        if ref is not None:
            ax.axhline(g[ref].mean(), color=t["primary"], lw=1, ls="--")
            ax.text(len(g) - 0.5, g[ref].mean(), f" {ref}", fontsize=7,
                    va="bottom", ha="right", color=t["secondary"])
        ax.set_xticks(x); ax.set_xticklabels(g.index)
        ax.set_title(lab, fontsize=10)
    finish(fig_, t, "Router quality per variant",
           f"{tag(D)}.  Mean ± sd over folds; solid = sequential, faded = "
           "round robin. A hard/no-emb, B hard/emb, C soft/no-emb, D "
           "soft/emb. Dashed = the no-router reference named on the line.",
           out, "bh_router_diag", g.reset_index())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/base_head_router")
    ap.add_argument("--out", default=None, help="default: <dir>/figures")
    ap.add_argument("--theme", default="light",
                    choices=["light", "dark", "both"])
    ap.add_argument("--variant", default="D", choices=list("ABCD"),
                    help="router variant the per-head figures follow")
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
