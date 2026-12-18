#!/usr/bin/env python
"""Figures and a written analysis for vae_router_heads.py. Reads what that
script wrote and refits nothing. Runs nothing, submits nothing.

Head 0 (the base model, trainable) is drawn in neutral ink; heads 1 / 2 take
palette slots 1 / 2. Preterm / term are slots 2 / 1 wherever a bar is split
by true class.

  vr_architecture    the whole construction: base -> 3 heads, which training
                     rows feed which head, the preterm-only VAE + classifier,
                     the test-time routing rule
  vr_train_rows      TRAINING: which rows each head trained on (easy rows ->
                     head 0, hard rows -> final WTA winner), the hard rows
                     alone, and the oracle on all training rows
  vr_head_dynamics   hard rows won by each head per WTA epoch, preterm / term
  vr_test_traffic    TEST: rows each head receives if the oracle chose, under
                     the actual VAE router, and under a perfect classifier
  vr_oracle_vs_routed oracle head x routed head on the test rows, 3 x 3,
                     preterm and term rows separately
  vr_router          the VAE: 2-D latent of train / test rows, p(term) by
                     true class with the threshold, pooled test confusion
  vr_vae_dynamics    VAE ELBO and classifier BCE per epoch, train / inner-val
  vr_mae_ladder      every system's test MAE, all / preterm / term rows
  vr_decomposition   oracle -> perfect classifier + best of 1/2 -> ... ->
                     the system: where the MAE is lost
  vr_draws           spread of the system's MAE over the coin flips
  vr_head_mae        each head's own test MAE by class and on the rows the
                     base got wrong / right
  vr_pred_vs_true    routed prediction against true GA, by routed head,
                     ringed where the router missed the oracle head
  vr_error_by_ga     |error| against true GA, binned: base, head 0, system,
                     oracle
  report             analysis.md: the numbers behind every figure, in prose

  python plots_vae_router_heads.py --dir results/vae_router_heads --theme both
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

import viz_style as vs

FIGS = {}
TABLES = ("systems", "systems_summary", "systems_pooled", "rows",
          "head_traffic", "head_dynamics", "head_stats", "vae_dynamics",
          "router_metrics", "draws", "fold_summary")
H = 3
KEY = ["base", "head0", "head1", "head2", "heads_avg", "random3",
       "vae_router", "vae_router_avg12", "vae_router_best12",
       "trueclass_router", "trueclass_best12", "oracle", "global_median"]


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
    flip = c.get("flip_routing", False)
    return (f"base loss {c.get('base_loss', '?')}; heads 0-2 on the frozen "
            f"trunk, WTA on the base model's misclassified rows, head 0 also "
            f"on the {'easy' if c.get('head0_rows') == 'all' else 'no other'} "
            f"rows; VAE {c.get('vae_hidden', '?')}->{c.get('vae_latent', '?')}"
            f" on preterm training rows, p(term) < "
            f"{c.get('router_threshold', 0.5)} -> head "
            f"{'1/2' if flip else '0'}")


def hcolor(t, h):
    return t["secondary"] if h == 0 else t["series"][h - 1]


def hlabel(h):
    return "head 0 (base)" if h == 0 else f"head {h}"


PT, TM = 1, 0                     # palette slots: preterm orange, term blue


def scolor(t, nm):
    if nm == "vae_router":
        return t["series"][2]
    if nm.startswith("vae_router"):
        return t["series"][2]
    if nm.startswith("trueclass"):
        return t["series"][3]
    if nm in ("head1", "head2"):
        return hcolor(t, int(nm[-1]))
    if nm in ("base", "head0"):
        return t["primary"]
    return t["muted"]


def finish(fig_, t, title, sub, out, name, table=None):
    fig_.tight_layout(rect=(0, 0, 1, 0.88))
    fig_.text(0.008, 0.99, title, ha="left", va="top", fontsize=12,
              fontweight="semibold")
    fig_.text(0.008, 0.935, sub, ha="left", va="top", fontsize=8.8,
              color=t["muted"], wrap=True)
    vs.save(fig_, out, name, table=table)


def stacked_heads(ax, t, g, title):
    """Bars per head, preterm stacked on term, counts labelled."""
    g = g.set_index("head").reindex(range(H), fill_value=0)
    x = np.arange(H)
    ax.bar(x, g["n_term"], color=t["series"][TM], width=0.65, label="term")
    ax.bar(x, g["n_preterm"], bottom=g["n_term"], color=t["series"][PT],
           width=0.65, label="preterm")
    top = (g["n_term"] + g["n_preterm"]).max()
    for xi, (nt, npt) in enumerate(zip(g["n_term"], g["n_preterm"])):
        ax.text(xi, nt + npt + 0.02 * max(top, 1), f"{npt} pt + {nt} t",
                ha="center", fontsize=7.8, color=t["secondary"])
    ax.set_xticks(x)
    ax.set_xticklabels([hlabel(h) for h in range(H)], fontsize=8.5)
    for xl, h in zip(ax.get_xticklabels(), range(H)):
        xl.set_color(hcolor(t, h))
    ax.set_ylim(0, max(top, 1) * 1.18)
    ax.set_title(title, fontsize=9.5)
    ax.set_ylabel("rows, summed over folds")


def traffic_sum(D):
    tf = D["head_traffic"]
    return tf.groupby(["stage", "head"], as_index=False)[
        ["n_preterm", "n_term", "n"]].sum()


# -------------------------------------------------------- architecture --
@fig("architecture")
def f_arch(D, t, out, a):
    c = D["config"]
    flip = c.get("flip_routing", False)
    fig_, ax = plt.subplots(figsize=(13, 7.2))
    ax.set_xlim(0, 13); ax.set_ylim(0, 7.6); ax.axis("off")
    ax.grid(False)

    def box(x, y, w, h, txt, col, fs=8.6, fill=0.13):
        from matplotlib.colors import to_rgba
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                                    boxstyle="round,pad=0.03,rounding_size=0.12",
                                    fc=to_rgba(col, fill), ec=col, lw=1.4))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center",
                fontsize=fs, color=t["primary"])

    def arrow(x0, y0, x1, y1, col=None, txt=None, dash=False, off=(0, 0.12)):
        col = col or t["secondary"]
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1),
                                     arrowstyle="-|>", mutation_scale=12,
                                     color=col, lw=1.3,
                                     linestyle="--" if dash else "-"))
        if txt:
            ax.text((x0 + x1) / 2 + off[0], (y0 + y1) / 2 + off[1], txt,
                    ha="center", fontsize=7.4, color=t["secondary"])

    ax.text(0.1, 7.35, "TRAINING (per outer fold, training rows only)",
            fontsize=10, fontweight="semibold", color=t["primary"])
    box(0.1, 5.3, 1.6, 1.0, "training rows\nx", t["muted"])
    box(2.2, 5.3, 1.9, 1.0, f"trunk z(x)\nmlp_{c.get('width', 8)}x"
        f"{c.get('depth', 2)}\nFROZEN", t["muted"], fill=0.25)
    arrow(1.7, 5.8, 2.2, 5.8)
    box(4.7, 6.35, 2.3, 0.8, "original readout (w0, b0)\n-> right / wrong at tau",
        t["muted"])
    arrow(4.1, 6.0, 4.7, 6.6)
    box(4.7, 4.9, 2.3, 1.1, "split rows ONCE\neasy = base right\nhard = base wrong",
        t["muted"])
    arrow(5.85, 6.35, 5.85, 6.0)
    box(7.7, 6.25, 2.4, 0.9, "head 0 (trainable)\nw0+dw0, b0+db0", hcolor(t, 0))
    box(7.7, 5.05, 2.4, 0.9, "head 1\nw0+dw1, b0+db1", hcolor(t, 1))
    box(7.7, 3.85, 2.4, 0.9, "head 2\nw0+dw2, b0+db2", hcolor(t, 2))
    arrow(7.0, 5.7, 7.7, 6.6, txt="easy rows:\nhead 0 only" if
          c.get("head0_rows", "all") == "all" else None, off=(-0.25, 0.15))
    for yy in (6.6, 5.5, 4.3):
        arrow(7.0, 5.2, 7.7, yy, col=t["series"][4], dash=True)
    ax.text(7.3, 4.25, "hard rows:\nWTA over 0,1,2", fontsize=7.4,
            color=t["series"][4], ha="center")
    box(10.6, 4.6, 2.3, 2.1,
        "WTA loss on hard rows\n(1-eps) |e| of nearest head\n+ eps/3 to each"
        "\n\n|e_0| on easy rows", t["series"][4])

    box(0.1, 2.6, 1.6, 1.0, "PRETERM\ntraining rows", t["series"][PT])
    box(2.2, 2.6, 2.3, 1.0, f"VAE {c.get('vae_hidden', 16)} -> "
        f"{c.get('vae_latent', 2)}-D\nELBO, preterm only", t["series"][2])
    arrow(1.7, 3.1, 2.2, 3.1)
    box(5.1, 2.6, 2.6, 1.0, "classifier on\nmu(x)"
        + (" + recon err + KL" if c.get("clf_features") != "latent" else "")
        + "\nALL training rows", t["series"][2])
    arrow(4.5, 3.1, 5.1, 3.1, txt="encoder " + (
        "fine-tuned" if c.get("vae_finetune") else "frozen"))
    ax.text(8.0, 3.0, "label 0 = preterm, 1 = term\nclass-balanced BCE",
            fontsize=7.6, color=t["secondary"], va="center")

    ax.plot([0.1, 12.9], [2.2, 2.2], color=t["grid"], lw=1.2)
    ax.text(0.1, 1.85, "TEST", fontsize=10, fontweight="semibold",
            color=t["primary"])
    box(0.1, 0.4, 1.6, 1.0, "test row x", t["muted"])
    box(2.2, 0.4, 2.4, 1.0, "VAE classifier\np(term | x)", t["series"][2])
    arrow(1.7, 0.9, 2.2, 0.9)
    thr = c.get("router_threshold", 0.5)
    to0, to12 = ("p(term) >= ", "p(term) < ") if flip else \
        ("p(term) < ", "p(term) >= ")
    box(5.6, 1.15, 2.2, 0.75, hlabel(0), hcolor(t, 0))
    box(5.6, 0.05, 2.2, 0.75, "coin flip:\nhead 1 or head 2", t["series"][0])
    arrow(4.6, 1.05, 5.6, 1.5, txt=f"{to0}{thr:g}", off=(0, 0.2))
    arrow(4.6, 0.75, 5.6, 0.45, txt=f"{to12}{thr:g}", off=(0, -0.3))
    box(8.6, 0.4, 4.3, 1.1,
        "references on the same rows: oracle (best of 3), perfect classifier\n"
        "(true label) + coin, VAE + best of 1/2 (no coin), VAE + mean of 1/2,"
        "\nbase, each head alone, random of 3", t["muted"], fs=7.8)
    finish(fig_, t, "VAE-routed three-head model",
           tag(D), out, "vr_architecture")


# ----------------------------------------------------------- training --
@fig("train_rows")
def f_train_rows(D, t, out, a):
    g = traffic_sum(D)
    stages = [("train_assign", "rows each head TRAINED on\n(easy -> head 0, "
               "hard -> final WTA winner)"),
              ("train_assign_hard", "hard rows only (base wrong):\nfinal "
               "WTA winner"),
              ("train_oracle", "all training rows:\noracle (nearest head) "
               "after training"),
              ("train_vae", "all training rows:\nactual VAE router")]
    stages = [(s, l) for s, l in stages if (g["stage"] == s).any()]
    fig_, axes = plt.subplots(1, len(stages), figsize=(4.0 * len(stages), 4.4),
                              sharey=False)
    for ax, (s, lab) in zip(np.atleast_1d(axes), stages):
        stacked_heads(ax, t, g[g["stage"] == s], lab)
    np.atleast_1d(axes)[0].legend(fontsize=8, loc="upper right")
    fs = D["fold_summary"]
    sub = tag(D)
    if fs is not None:
        sub += (f".  Hard training rows per fold: "
                f"{fs['n_hard_train'].mean():.1f} "
                f"({fs['n_hard_train_preterm'].mean():.1f} preterm, "
                f"{fs['n_hard_train_term'].mean():.1f} term) of "
                f"{fs['n_train'].mean():.0f}.")
    finish(fig_, t, "Training phase: which rows go to which head", sub,
           out, "vr_train_rows", g[g["stage"].isin([s for s, _ in stages])])


@fig("head_dynamics")
def f_dyn(D, t, out, a):
    d = D["head_dynamics"]
    if d is None:
        return
    g = d.groupby(["epoch", "head"], as_index=False)[
        ["n_win_hard_preterm", "n_win_hard_term", "mae_easy_days",
         "loss"]].agg({"n_win_hard_preterm": "sum", "n_win_hard_term": "sum",
                       "mae_easy_days": "mean", "loss": "mean"})
    fig_, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, c, lab in ((axes[0], "n_win_hard_preterm", "preterm hard rows won"),
                       (axes[1], "n_win_hard_term", "term hard rows won")):
        for h in range(H):
            gh = g[g["head"] == h]
            ax.plot(gh["epoch"], gh[c], color=hcolor(t, h), label=hlabel(h))
            ax.text(gh["epoch"].iloc[-1], gh[c].iloc[-1], f" {gh[c].iloc[-1]}",
                    fontsize=7.5, color=hcolor(t, h), va="center")
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("WTA epoch")
        ax.set_ylabel("rows, summed over folds")
    axes[0].legend(fontsize=8)
    g0 = g[g["head"] == 0]
    axes[2].plot(g0["epoch"], g0["mae_easy_days"], color=hcolor(t, 0),
                 label="head 0 MAE on easy rows")
    ax2 = axes[2].twinx()
    ax2.plot(g0["epoch"], g0["loss"], color=t["series"][4], lw=1.4,
             label="training objective")
    ax2.grid(False)
    axes[2].set_title("head 0 on the rows the base got right", fontsize=10)
    axes[2].set_xlabel("WTA epoch"); axes[2].set_ylabel("MAE (days)")
    ax2.set_ylabel("objective (scaled units)", color=t["series"][4])
    axes[2].legend(fontsize=8, loc="upper right")
    best = D["fold_summary"]["head_best_epoch"] if D["fold_summary"] is not \
        None else None
    sub = tag(D)
    if best is not None:
        sub += (f".  Selected epoch per fold: "
                f"{', '.join(str(int(b)) for b in best)}.")
    finish(fig_, t, "WTA training: who wins the hard rows, epoch by epoch",
           sub, out, "vr_head_dynamics", g)


# --------------------------------------------------------------- test --
@fig("test_traffic")
def f_test(D, t, out, a):
    g = traffic_sum(D)
    stages = [("test_oracle", "IF THE ORACLE CHOSE\n(head nearest the true GA)"),
              ("test_vae", "WHAT ACTUALLY HAPPENS\n(VAE router + coin flip)"),
              ("test_trueclass", "perfect classifier\n(true label + coin flip)")]
    fig_, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharey=True)
    for ax, (s, lab) in zip(axes, stages):
        stacked_heads(ax, t, g[g["stage"] == s], lab)
    axes[0].legend(fontsize=8, loc="upper right")
    finish(fig_, t, "Test phase: which rows go to which head",
           f"{tag(D)}.  Pooled over folds; bars split by TRUE class.", out,
           "vr_test_traffic", g[g["stage"].isin([s for s, _ in stages])])


@fig("oracle_vs_routed")
def f_ovr(D, t, out, a):
    r = D["rows"]
    r = r[r["split"] == "test"]
    fig_, axes = plt.subplots(1, 3, figsize=(13, 4.3))
    tbl = []
    for ax, (nm, m) in zip(axes, (("all test rows", np.ones(len(r), bool)),
                                  ("preterm rows", r["is_preterm"].values),
                                  ("term rows", ~r["is_preterm"].values))):
        M = pd.crosstab(r["oracle_head"][m], r["sel_vae"][m]).reindex(
            index=range(H), columns=range(H), fill_value=0).values
        ax.imshow(M, cmap=vs.CMAP_SEQ, vmin=0, vmax=max(M.max(), 1))
        ax.grid(False)
        for i in range(H):
            for j in range(H):
                ax.text(j, i, M[i, j], ha="center", va="center", fontsize=10,
                        color="white" if M[i, j] > 0.55 * M.max() else
                        t["primary"])
        agree = np.trace(M) / max(M.sum(), 1)
        ax.set_title(f"{nm}: routed = oracle on {agree:.0%}", fontsize=10)
        ax.set_xticks(range(H)); ax.set_yticks(range(H))
        ax.set_xticklabels([hlabel(h) for h in range(H)], fontsize=8)
        ax.set_yticklabels([hlabel(h) for h in range(H)], fontsize=8)
        ax.set_xlabel("head the VAE router sent the row to")
        ax.set_ylabel("oracle head")
        for i in range(H):
            for j in range(H):
                tbl.append({"subset": nm, "oracle_head": i, "routed_head": j,
                            "n": int(M[i, j])})
    finish(fig_, t, "Oracle head vs routed head, test rows", tag(D) +
           ".  Diagonal = the router picked the best head.", out,
           "vr_oracle_vs_routed", pd.DataFrame(tbl))


# ------------------------------------------------------------- router --
@fig("router")
def f_router(D, t, out, a):
    r = D["rows"]
    thr = D["config"].get("router_threshold", 0.5)
    fig_, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    ax = axes[0]
    if "vae_mu1" in r:
        fold0 = r[r["fold"] == r["fold"].min()]
        for s, mk in (("train", "o"), ("test", "^")):
            q = fold0[fold0["split"] == s]
            for pt_, slot, nm in ((True, PT, "preterm"), (False, TM, "term")):
                qq = q[q["is_preterm"] == pt_]
                ax.scatter(qq["vae_mu0"], qq["vae_mu1"], marker=mk, s=30,
                           color=t["series"][slot] if s == "train" else "none",
                           edgecolor=t["series"][slot], lw=1.2,
                           label=f"{s} {nm}")
        ax.set_xlabel("mu_0"); ax.set_ylabel("mu_1")
        ax.set_title(f"VAE latent, fold {int(fold0['fold'].iloc[0])} "
                     "(filled = train, hollow = test)", fontsize=9.5)
        ax.legend(fontsize=7)
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "latent is 1-D: see p(term) panel", ha="center")
    ax = axes[1]
    q = r[r["split"] == "test"]
    rng = np.random.default_rng(0)
    for i, (pt_, slot, nm) in enumerate(((True, PT, "preterm"),
                                         (False, TM, "term"))):
        qq = q[q["is_preterm"] == pt_]
        ax.scatter(qq["vae_p_term"], i + rng.uniform(-0.25, 0.25, len(qq)),
                   s=18, color=t["series"][slot], alpha=0.8)
    ax.axvline(thr, color=t["primary"], lw=1.2, ls="--")
    ax.text(thr, 1.45, f" threshold {thr:g}", fontsize=8,
            color=t["secondary"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["true preterm", "true term"])
    ax.set_xlabel("p(term | x), pooled test rows")
    ax.set_title("left of the line -> head 0", fontsize=9.5)
    ax = axes[2]
    M = pd.crosstab(q["is_preterm"].map({True: 0, False: 1}),
                    q["vae_routes_preterm"].map({True: 0, False: 1})).reindex(
        index=[0, 1], columns=[0, 1], fill_value=0).values
    ax.imshow(M, cmap=vs.CMAP_SEQ); ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, M[i, j], ha="center", va="center", fontsize=12,
                    color="white" if M[i, j] > 0.55 * M.max() else
                    t["primary"])
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["VAE: preterm", "VAE: term"])
    ax.set_yticklabels(["true preterm", "true term"])
    rm = D["router_metrics"]
    if rm is not None:
        m = rm[rm["split"] == "test"].mean(numeric_only=True)
        ax.set_title(f"bal-acc {m['balanced_accuracy']:.2f}, AUC "
                     f"{m['auc']:.2f} (fold mean)", fontsize=9.5)
    finish(fig_, t, "The VAE router (trained on preterm rows only)", tag(D),
           out, "vr_router", rm)


@fig("vae_dynamics")
def f_vdyn(D, t, out, a):
    d = D["vae_dynamics"]
    if d is None:
        return
    g = d.groupby(["stage", "epoch"], as_index=False)[
        ["train_loss", "val_loss"]].mean()
    fig_, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, st, lab in ((axes[0], "vae", "VAE: negative ELBO (preterm rows)"),
                        (axes[1], "clf", "classifier: balanced BCE")):
        q = g[g["stage"] == st]
        ax.plot(q["epoch"], q["train_loss"], color=t["series"][0],
                label="train")
        ax.plot(q["epoch"], q["val_loss"], color=t["series"][1],
                label="inner-val")
        ax.set_title(lab, fontsize=10); ax.set_xlabel("epoch")
        ax.set_yscale("log" if st == "vae" else "linear")
    axes[0].legend(fontsize=8)
    finish(fig_, t, "Router training curves (mean over folds)", tag(D), out,
           "vr_vae_dynamics", g)


# ------------------------------------------------------------ systems --
@fig("mae_ladder")
def f_ladder(D, t, out, a):
    s = D["systems"]
    cols = [("mae", "all test rows"), ("mae_preterm", "preterm rows"),
            ("mae_term", "term rows")]
    g = s.groupby("system")[[c for c, _ in cols]].agg(["mean", "std"])
    g = g.sort_values(("mae", "mean"))
    fig_, axes = plt.subplots(1, 3, figsize=(13, 0.36 * len(g) + 2.2),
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
    for yl in axes[0].get_yticklabels():
        if yl.get_text() == "vae_router":
            yl.set_fontweight("bold")
    axes[0].invert_yaxis()
    tbl = g.copy()
    tbl.columns = [f"{c}_{st}" for c, st in tbl.columns]
    finish(fig_, t, "Test MAE ladder, split by true class",
           f"{tag(D)}.  Mean ± sd over folds. vae_router (bold) is the "
           "system; oracle / trueclass_* / *_best12 are ceilings.", out,
           "vr_mae_ladder", tbl.reset_index())


@fig("decomposition")
def f_decomp(D, t, out, a):
    p = D["systems_pooled"].set_index("system")
    chain = [("oracle", "oracle: best of 3 per row"),
             ("trueclass_best12", "true label + best of 1/2"),
             ("trueclass_router", "true label + coin flip"),
             ("vae_router_best12", "VAE label + best of 1/2"),
             ("vae_router", "VAE label + coin flip  (THE SYSTEM)"),
             ("vae_router_avg12", "VAE label + mean of 1/2"),
             ("head0", "head 0 alone"), ("base", "original model")]
    chain = [(k, l) for k, l in chain if k in p.index]
    fig_, axes = plt.subplots(1, 3, figsize=(14, 0.42 * len(chain) + 2.2),
                              sharey=True)
    y = np.arange(len(chain))
    for ax, c, lab in zip(axes, ("mae", "mae_preterm", "mae_term"),
                          ("all", "preterm", "term")):
        v = [p.loc[k, c] for k, _ in chain]
        ax.barh(y, v, color=[scolor(t, k) for k, _ in chain], height=0.65)
        for yi, vi in zip(y, v):
            ax.text(vi + 0.3, yi, f"{vi:.1f}", va="center", fontsize=8,
                    color=t["secondary"])
        ax.set_title(f"pooled test MAE, {lab} rows", fontsize=10)
        ax.set_xlabel("days")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([l for _, l in chain], fontsize=8.5)
    axes[0].invert_yaxis()
    pm = p["mae"]
    msg = ""
    if {"trueclass_router", "trueclass_best12", "vae_router",
            "vae_router_best12", "oracle"} <= set(pm.index):
        msg = (f".  Gap system - oracle = "
               f"{pm['vae_router'] - pm['oracle']:.1f} d: classifier error "
               f"{pm['vae_router'] - pm['trueclass_router']:+.1f} d (VAE vs "
               f"true label, both with the coin), coin flip "
               f"{pm['vae_router'] - pm['vae_router_best12']:+.1f} d (vs best "
               f"of 1/2), routing rule itself "
               f"{pm['trueclass_best12'] - pm['oracle']:+.1f} d (class "
               f"-> head 0 / {{1,2}} vs free choice).")
    finish(fig_, t, "Where the MAE is lost between the oracle and the system",
           tag(D) + msg, out, "vr_decomposition",
           p.loc[[k for k, _ in chain]].reset_index())


@fig("draws")
def f_draws(D, t, out, a):
    d = D["draws"]
    if d is None:
        return
    g = d.groupby(["system", "draw"])["mae"].mean().reset_index()
    s = D["systems"].groupby("system")["mae"].mean()
    fig_, ax = plt.subplots(figsize=(9, 4))
    for nm, col in (("vae_router", t["series"][2]),
                    ("trueclass_router", t["series"][3])):
        v = g[g["system"] == nm]["mae"]
        ax.hist(v, bins=30, color=col, alpha=0.7,
                label=f"{nm}: {v.mean():.2f} ± {v.std():.2f}")
    for nm, ls in (("base", "-"), ("head0", "--"), ("vae_router_best12", ":"),
                   ("vae_router_avg12", "-.")):
        if nm in s:
            ax.axvline(s[nm], color=t["primary"], ls=ls, lw=1.1)
            ax.text(s[nm], ax.get_ylim()[1] * 0.95, f" {nm}", rotation=90,
                    va="top", fontsize=7.5, color=t["secondary"])
    ax.set_xlabel("test MAE (days), mean over folds, one value per draw")
    ax.set_ylabel("draws")
    ax.legend(fontsize=8)
    finish(fig_, t, "How much the coin flip between heads 1 and 2 matters",
           tag(D), out, "vr_draws", g)


@fig("head_mae")
def f_head_mae(D, t, out, a):
    hs = D["head_stats"]
    s = D["systems"].groupby("system")[["mae_preterm", "mae_term"]].mean()
    q = hs[hs["split"] == "test"].groupby("head")[
        ["mae_preterm", "mae_term", "mae_on_base_wrong", "mae_on_base_right",
         "pred_mean_days", "dw_norm", "db_days"]].mean()
    fig_, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(H)
    w = 0.38
    for ax, cols, labs in (
            (axes[0], ("mae_preterm", "mae_term"), ("preterm", "term")),
            (axes[1], ("mae_on_base_wrong", "mae_on_base_right"),
             ("base wrong", "base right"))):
        for i, (c, lab) in enumerate(zip(cols, labs)):
            v = q[c].values
            ax.bar(x + (i - 0.5) * w, v, w,
                   color=t["series"][PT if i == 0 else TM], label=lab)
            for xi, vi in zip(x, v):
                ax.text(xi + (i - 0.5) * w, vi + 0.3, f"{vi:.1f}",
                        ha="center", fontsize=7.5, color=t["secondary"])
        ax.set_xticks(x)
        ax.set_xticklabels([f"{hlabel(h)}\nmean pred "
                            f"{q.loc[h, 'pred_mean_days']:.0f} d"
                            for h in range(H)], fontsize=8)
        ax.set_ylabel("test MAE (days)")
        ax.legend(fontsize=8)
    if "base" in s.index:
        axes[0].axhline(s.loc["base", "mae_preterm"], color=t["series"][PT],
                        ls=":", lw=1)
        axes[0].axhline(s.loc["base", "mae_term"], color=t["series"][TM],
                        ls=":", lw=1)
    axes[0].set_title("by true class (dotted = original model)", fontsize=10)
    axes[1].set_title("by whether the original model was right", fontsize=10)
    finish(fig_, t, "Each head on its own, test rows", tag(D), out,
           "vr_head_mae", q.reset_index())


@fig("pred_vs_true")
def f_pvt(D, t, out, a):
    r = D["rows"]
    r = r[r["split"] == "test"].copy()
    P = r[[f"pred_h{h}_days" for h in range(H)]].values
    r["routed_pred"] = P[np.arange(len(r)), r["sel_vae"].values]
    fig_, ax = plt.subplots(figsize=(7.5, 6))
    for h in range(H):
        q = r[r["sel_vae"] == h]
        ax.scatter(q["y_true_days"], q["routed_pred"], s=26,
                   color=hcolor(t, h), label=f"routed to {hlabel(h)}",
                   zorder=3)
    miss = r[r["sel_vae"] != r["oracle_head"]]
    ax.scatter(miss["y_true_days"], miss["routed_pred"], s=80,
               facecolor="none", edgecolor=t["series"][7], lw=1,
               label="router != oracle", zorder=2)
    lo = min(r["y_true_days"].min(), r["routed_pred"].min()) - 5
    hi = max(r["y_true_days"].max(), r["routed_pred"].max()) + 5
    ax.plot([lo, hi], [lo, hi], color=t["muted"], lw=1)
    ax.axvline(a.tau, color=t["grid"], lw=1.2)
    ax.axhline(a.tau, color=t["grid"], lw=1.2)
    ax.set_xlabel("true GA (days)"); ax.set_ylabel("system prediction (days)")
    ax.legend(fontsize=8, loc="upper left")
    finish(fig_, t, "System prediction vs truth, pooled test rows",
           tag(D) + f".  Grey lines at tau = {a.tau:.0f} d.", out,
           "vr_pred_vs_true", r)


@fig("error_by_ga")
def f_ebg(D, t, out, a):
    r = D["rows"]
    r = r[r["split"] == "test"].copy()
    P = r[[f"pred_h{h}_days" for h in range(H)]].values
    n = np.arange(len(r))
    y = r["y_true_days"].values
    E = {"original model": np.abs(r["pred_base_days"].values - y),
         "head 0": np.abs(P[:, 0] - y),
         "system (vae_router)": np.abs(P[n, r["sel_vae"].values] - y),
         "oracle": np.abs(P[n, r["oracle_head"].values] - y)}
    edges = np.unique(np.quantile(y, np.linspace(0, 1, 8)))
    b = np.clip(np.digitize(y, edges[1:-1]), 0, len(edges) - 2)
    mid = [(edges[i] + edges[i + 1]) / 2 for i in range(len(edges) - 1)]
    cols = [t["primary"], t["secondary"], t["series"][2], t["muted"]]
    fig_, ax = plt.subplots(figsize=(9, 4.2))
    tbl = []
    for (nm, e), c in zip(E.items(), cols):
        m = [e[b == i].mean() if (b == i).any() else np.nan
             for i in range(len(mid))]
        ax.plot(mid, m, marker="o", color=c, label=nm,
                ls="--" if nm == "oracle" else "-")
        tbl += [{"curve": nm, "bin_mid_days": mi, "mae": v}
                for mi, v in zip(mid, m)]
    ax.axvline(a.tau, color=t["grid"], lw=1.5)
    ax.text(a.tau, ax.get_ylim()[1] * 0.95, " tau", fontsize=8,
            color=t["secondary"])
    ax.set_xlabel("true GA (days), septile bins of pooled test rows")
    ax.set_ylabel("mean |error| (days)")
    ax.legend(fontsize=8)
    finish(fig_, t, "Error against true GA", tag(D), out, "vr_error_by_ga",
           pd.DataFrame(tbl))


# ------------------------------------------------------------- report --
@fig("report")
def f_report(D, t, out, a):
    p = D["systems_pooled"].set_index("system")
    sm = D["systems_summary"].set_index("system")
    g = traffic_sum(D)
    rm = D["router_metrics"].groupby("split").mean(numeric_only=True)
    fs = D["fold_summary"]
    r = D["rows"]
    te = r[r["split"] == "test"]

    def cnt(stage):
        q = g[g["stage"] == stage].set_index("head").reindex(range(H),
                                                             fill_value=0)
        return ", ".join(f"head {h}: {int(q.loc[h, 'n_preterm'])} preterm + "
                         f"{int(q.loc[h, 'n_term'])} term" for h in range(H))

    def row(nm):
        if nm not in p.index:
            return ""
        x, s_ = p.loc[nm], sm.loc[nm] if nm in sm.index else None
        sd = f" ± {s_['mae_sd']:.1f}" if s_ is not None else ""
        return (f"| {nm} | {x['mae']:.2f}{sd} | {x['mae_preterm']:.2f} | "
                f"{x['mae_term']:.2f} | {x['bias']:+.1f} | "
                f"{x['sensitivity']:.2f} | {x['specificity']:.2f} |")

    pm = p["mae"]
    agree = float((te["sel_vae"] == te["oracle_head"]).mean())
    agree_tc = float((te["sel_trueclass"] == te["oracle_head"]).mean())
    o0 = te["oracle_head"] == 0
    pt_ = te["is_preterm"].astype(bool)
    dr = D["draws"].groupby(["system", "draw"])["mae"].mean().groupby(
        "system").agg(["mean", "std"])
    flip = D["config"].get("flip_routing", False)
    L = []
    L.append(f"# VAE-routed three-head model: analysis\n\n{tag(D)}.\n")
    L.append("## Training phase\n")
    L.append(f"- Hard rows (original model wrong at tau) per fold: "
             f"{fs['n_hard_train'].mean():.1f} of {fs['n_train'].mean():.0f} "
             f"training rows, {fs['n_hard_train_preterm'].mean():.1f} preterm "
             f"and {fs['n_hard_train_term'].mean():.1f} term.")
    L.append(f"- Rows each head trained on (summed over folds): {cnt('train_assign')}.")
    L.append(f"- The hard rows alone, by final WTA winner: "
             f"{cnt('train_assign_hard')}.")
    L.append(f"- Heads alive at the end (won >= 1 training row): "
             f"{', '.join(str(int(v)) for v in fs['n_heads_live_train'])} "
             f"per fold. A head stuck at 0 rows means WTA collapsed onto the "
             f"others (raise --init-noise or --wta-eps).")
    L.append(f"- Head 0 moved from the original model by "
             f"{fs['head0_drift_test_mean_abs_days'].mean():.2f} d on average "
             f"on the test rows.\n")
    L.append("## Router\n")
    for s in ("train", "val", "test"):
        if s in rm.index:
            x = rm.loc[s]
            L.append(f"- {s}: accuracy {x['accuracy']:.3f}, preterm recall "
                     f"{x['preterm_recall']:.3f}, term recall "
                     f"{x['term_recall']:.3f}, balanced {x['balanced_accuracy']:.3f}"
                     f", AUC {x['auc']:.3f}")
    L.append("\nA large train-vs-test gap here means the classifier "
             "overfit the ~30 preterm rows per fold.\n")
    L.append("## Test phase: who goes where\n")
    L.append(f"- Oracle: {cnt('test_oracle')}.")
    L.append(f"- Actual (VAE + coin): {cnt('test_vae')}.")
    L.append(f"- Perfect classifier + coin: {cnt('test_trueclass')}.")
    L.append(f"- The routed head equals the oracle head on {agree:.1%} of "
             f"test rows ({agree_tc:.1%} with the true label). Chance with 3 "
             f"heads is ~33%.")
    L.append(f"- The oracle picks head 0 for {o0[pt_].mean():.1%} of preterm "
             f"and {o0[~pt_].mean():.1%} of term test rows. The rule "
             f"sends {'term' if flip else 'preterm'} rows to head 0; if the "
             f"oracle prefers head 0 more for the "
             f"{'preterm' if flip else 'term'} rows, the routing direction "
             f"is the wrong way round for these heads "
             f"(try --flip-routing).\n")
    L.append("## Systems (pooled test rows; ± = sd of the per-fold MAE)\n")
    L.append("| system | MAE | MAE preterm | MAE term | bias | sens | spec |")
    L.append("|---|---|---|---|---|---|---|")
    for nm in sorted(p.index, key=lambda k: pm[k]):
        L.append(row(nm))
    L.append("")
    need = {"oracle", "trueclass_best12", "trueclass_router", "vae_router",
            "vae_router_best12", "base", "head0"}
    if need <= set(pm.index):
        L.append("## Where the gap goes\n")
        L.append(f"- System vs original model: "
                 f"{pm['vae_router'] - pm['base']:+.2f} d "
                 f"(vs head 0 alone {pm['vae_router'] - pm['head0']:+.2f} d).")
        L.append(f"- System vs oracle: {pm['vae_router'] - pm['oracle']:+.2f} d.")
        L.append(f"  - routing rule (class -> head 0 / best of 1,2 vs free "
                 f"choice of 3): {pm['trueclass_best12'] - pm['oracle']:+.2f} d")
        L.append(f"  - coin flip, given the true label: "
                 f"{pm['trueclass_router'] - pm['trueclass_best12']:+.2f} d")
        L.append(f"  - VAE classifier errors, given the coin: "
                 f"{pm['vae_router'] - pm['trueclass_router']:+.2f} d")
        L.append(f"- Coin flip spread over draws: vae_router "
                 f"{dr.loc['vae_router', 'mean']:.2f} ± "
                 f"{dr.loc['vae_router', 'std']:.2f} d; replacing the coin by "
                 f"the mean of heads 1, 2 gives "
                 f"{pm.get('vae_router_avg12', np.nan):.2f} d.\n")
    L.append("## Reading guide\n")
    L.append("- If `head0` beats `base`, training head 0 jointly helped on "
             "its own; if `vae_router` does not beat `head0`, the extra heads "
             "+ router add nothing over the retrained base.")
    L.append("- If heads 1 and 2 win mostly preterm hard rows in training "
             "but the rule sends VAE-term rows to them, they are being used on "
             "the population they were not trained on.")
    L.append("- 135 rows, 5 folds: differences under ~1 sd of the per-fold "
             "MAE are not distinguishable from fold noise.")
    d = Path(out); d.mkdir(parents=True, exist_ok=True)
    (d / "analysis.md").write_text("\n".join(L) + "\n")
    print("  wrote analysis.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/vae_router_heads")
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
