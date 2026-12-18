#!/usr/bin/env python
"""What each disagreeing head is looking at: SHAP per head, per test subject.

Reads the shap/<variant>_f<k>.npz files `disagree_heads.py --shap` writes and
refits nothing. Runs nothing, submits nothing.

Every value is in DAYS on the raw questionnaire answers, relative to that
output's mean prediction over a training-fold background. Positive = pushed
this head's prediction later, negative = earlier (toward preterm). All K heads
and the base were explained from the same orderings and the same background
rows, so a difference between two heads' bars is a difference between the
heads, not Monte-Carlo noise.

Head k in fold 0 and head k in fold 1 are UNRELATED networks -- the heads are
refit from zero every fold and their indices carry no meaning across folds.
Nothing below pools heads over folds; every head-level figure is per fold, and
each head column is labelled with its mean test prediction so a reader can
see what kind of head it is.

"Routed" is the head the router picked for that subject (--router; centroid by
default, the script's `routed_head`). "Oracle" is the head closest to the true
GA -- it needs the answer, so it is a reference, not a system.

Figures (per theme, into <dir>/figures[_dark]/):

  dhs_importance          per fold: features x (heads, base), mean |SHAP|
  dhs_importance_delta    per fold: features x heads, mean |SHAP_head - SHAP_base|
                          -- what each head attributes DIFFERENTLY from the base
                          model it was grafted onto. A head that is only a bias
                          shift is a blank column here.
  dhs_overview_f<k>       one fold, every test subject: all head predictions
                          (routed one ringed) beside per-head SHAP heatmaps,
                          the routed head's row boxed in its own panel
  dhs_head_similarity     per fold: cosine similarity between heads' SHAP
                          vectors (raw and minus-base) for the same subject
  shap_samples/...        one card per test subject: every head's prediction,
                          the routed head highlighted, and every head's SHAP
                          on that subject's top features. Also collected into
                          dhs_samples_f<k>.pdf

  python plots_disagree_shap.py --dir results/disagree_frozen
  python plots_disagree_shap.py --dir results/disagree_trunk --router logit_scores_x --theme both
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

import viz_style as vs

SHAP_CMAP = "RdBu_r"        # the convention shap_analysis.py uses
ROUTERS = ("centroid", "logit_scores", "logit_scores_x")


def hcolor(t, h):
    """Head k always wears slot k, as in plots_disagree.py."""
    return t["series"][h % len(t["series"])]


def short(name, width=30):
    return name if len(name) <= width else name[:width - 1] + "…"


def fmt_val(v):
    return f"{v:g}" if float(v).is_integer() else f"{v:.2f}"


def load(d):
    folds = []
    for p in sorted((d / "shap").glob("*_f*.npz"),
                    key=lambda p: int(p.stem.rsplit("_f", 1)[1])):
        z = np.load(p, allow_pickle=False)
        f = {k: z[k] for k in z.files}
        f["fold"] = int(p.stem.rsplit("_f", 1)[1])
        f["variant"] = p.stem.rsplit("_f", 1)[0]
        f["feature_names"] = [str(s) for s in f["feature_names"]]
        f["K"] = f["values"].shape[1] - 1
        folds.append(f)
    return folds


def route_of(f, router):
    key = f"route_{router}"
    if key not in f:
        raise SystemExit(f"fold {f['fold']}: no {key} in the npz "
                         f"(have {[k for k in f if k.startswith('route_')]})")
    return f[key].astype(int)


def delta_values(f):
    """(n, K, M): each head's SHAP minus the base model's, same subject."""
    return f["values"][:, :-1, :] - f["values"][:, -1:, :]


def col_labels(f, route):
    """'h2  247 d  routed 9' -- which head, what it predicts, how often used."""
    K = f["K"]
    labs = []
    for h in range(K):
        labs.append(f"h{h}\n{f['preds'][:, h].mean():.0f} d\n"
                    f"routed {int((route == h).sum())}")
    return labs + [f"base\n{f['preds'][:, -1].mean():.0f} d\n"]


def finish(fig_, t, title, sub, out, name, table=None, top=0.9):
    fig_.tight_layout(rect=(0, 0, 1, top))
    fig_.text(0.008, 0.995, title, ha="left", va="top", fontsize=12,
              fontweight="semibold")
    fig_.text(0.008, 0.995 - (1 - top) * 0.45, sub, ha="left", va="top",
              fontsize=9, color=t["muted"], wrap=True)
    vs.save(fig_, out, name, table=table)


def feature_order(folds):
    """Rows in every heatmap: by the base model's mean |SHAP|, averaged over
    folds -- the base is the one output that means the same thing in every
    fold, so it is the only fair shared ordering."""
    imp = np.mean([np.abs(f["values"][:, -1, :]).mean(0) for f in folds], 0)
    return np.argsort(-imp)


# ---------------------------------------------------------- importance --
def _importance_fig(folds, t, out, router, delta):
    order = feature_order(folds)
    names = [short(folds[0]["feature_names"][j]) for j in order]
    nF = len(folds)
    K = folds[0]["K"]
    ncol = K if delta else K + 1
    mats, rows = [], []
    for f in folds:
        v = delta_values(f) if delta else f["values"]
        m = np.abs(v).mean(0).T[order]                # (M, ncol)
        mats.append(m)
        outs = [f"head{h}" for h in range(K)] + ([] if delta else ["base"])
        for j, fj in enumerate(order):
            for c, o in enumerate(outs):
                rows.append({"fold": f["fold"], "output": o,
                             "feature": f["feature_names"][fj],
                             "mean_abs": float(m[j, c]),
                             "mean_signed": float(
                                 (v[:, c, fj]).mean())})
    vmax = max(float(np.nanmax(m)) for m in mats) or 1.0

    fig_, axes = plt.subplots(1, nF, figsize=(2.0 + 1.9 * nF * ncol / 5 + 1.6,
                                              0.3 * len(names) + 2.6),
                              sharey=True, squeeze=False)
    for ax, f, m in zip(axes[0], folds, mats):
        im = ax.imshow(m, aspect="auto", cmap=vs.CMAP_SEQ, vmin=0, vmax=vmax)
        route = route_of(f, router)
        ax.set_xticks(range(ncol))
        ax.set_xticklabels(col_labels(f, route)[:ncol], fontsize=7.5)
        ax.xaxis.tick_top()
        for tick, h in zip(ax.get_xticklabels(), range(ncol)):
            if h < K:
                tick.set_color(hcolor(t, h))
                if not (route == h).any():
                    tick.set_alpha(0.45)      # a head no subject is routed to
        ax.set_title(f"fold {f['fold']}", fontsize=10, pad=34)
        ax.grid(False)
        for (i, j), val in np.ndenumerate(m):
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=6,
                    color="white" if val > 0.55 * vmax else t["primary"])
    axes[0, 0].set_yticks(range(len(names)))
    axes[0, 0].set_yticklabels(names, fontsize=8)
    cb = fig_.colorbar(im, ax=axes[0].tolist(), fraction=0.02, pad=0.01)
    cb.set_label("mean |SHAP| (days)" if not delta
                 else "mean |SHAP_head - SHAP_base| (days)")
    if delta:
        title = "Where each head departs from the base model, per fold"
        sub = ("SHAP of the head minus SHAP of the base, same subject, same "
               "orderings. A blank column is a head that only shifts the "
               "base's output; a head reading different features lights up "
               "different rows. Head indices are unrelated across folds.")
        name = "dhs_importance_delta"
    else:
        title = "Which inputs each head uses, per fold (test rows)"
        sub = ("Mean |SHAP| in days. Column label: head, mean test "
               f"prediction, test subjects routed to it ({router}); faded = "
               "never routed. Rows ordered by the base model's importance. "
               "Head indices are unrelated across folds.")
        name = "dhs_importance"
    fig_.subplots_adjust(top=0.8)
    fig_.text(0.008, 0.995, title, ha="left", va="top", fontsize=12,
              fontweight="semibold")
    fig_.text(0.008, 0.965, sub, ha="left", va="top", fontsize=8.5,
              color=t["muted"], wrap=True)
    vs.save(fig_, out, name, table=pd.DataFrame(rows))


def f_importance(folds, t, out, router, args):
    _importance_fig(folds, t, out, router, delta=False)
    _importance_fig(folds, t, out, router, delta=True)


# ------------------------------------------------------------ overview --
def f_overview(folds, t, out, router, args):
    tau = args.tau
    for f in folds:
        K, vals = f["K"], f["values"]
        route, win = route_of(f, router), f["winner"].astype(int)
        y = f["y_true"]
        o = np.argsort(y)                                  # rows by true GA
        n = len(o)
        # columns: this fold's top features over every output
        top = np.argsort(-np.abs(vals).mean((0, 1)))[:args.top_features]
        names = [short(f["feature_names"][j], 22) for j in top]
        lim = float(np.percentile(np.abs(vals[:, :, top]), 98)) or 1.0

        fig_ = plt.figure(figsize=(3.4 + 2.5 * (K + 1),
                                   0.23 * n + 3.4))
        gs = fig_.add_gridspec(1, K + 3, width_ratios=[1.5] + [1] * (K + 1)
                               + [0.06], wspace=0.08)
        axp = fig_.add_subplot(gs[0])
        yy = np.arange(n)
        for h in range(K):
            axp.scatter(f["preds"][o, h], yy, s=16, color=hcolor(t, h),
                        alpha=0.55, zorder=3, label=f"head {h}")
        r_o = route[o]
        axp.scatter(f["preds"][o, r_o], yy, s=70, facecolors="none",
                    edgecolors=t["primary"], linewidths=1.4, zorder=4,
                    label=f"routed ({router})")
        axp.scatter(f["preds"][o, -1], yy, s=22, marker="|",
                    color=t["secondary"], zorder=3, label="base")
        axp.scatter(y[o], yy, s=30, marker="x", color=t["primary"], zorder=5,
                    label="true GA")
        axp.axvline(tau, color=t["primary"], lw=0.9, ls=":")
        axp.set_ylim(n - 0.5, -0.5)
        axp.set_yticks(yy)
        axp.set_yticklabels([f"{int(f['idx'][i])}" for i in o], fontsize=6.5)
        axp.set_ylabel("test subject (row idx), sorted by true GA")
        axp.set_xlabel("prediction (days)")
        axp.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.06),
                   ncol=2)

        for c in range(K + 1):
            ax = fig_.add_subplot(gs[c + 1], sharey=axp)
            im = ax.imshow(vals[o][:, c][:, top], aspect="auto", cmap=SHAP_CMAP,
                           vmin=-lim, vmax=lim)
            ax.grid(False)
            ax.set_xticks(range(len(top)))
            ax.set_xticklabels(names, rotation=70, ha="right", fontsize=6.5)
            ax.tick_params(axis="y", labelleft=False, length=0)
            if c < K:
                nr = int((route == c).sum())
                ax.set_title(f"head {c}  ·  routed {nr}", fontsize=9.5,
                             color=hcolor(t, c))
                for i in np.flatnonzero(r_o == c):
                    ax.add_patch(Rectangle((-0.5, i - 0.5), len(top), 1,
                                           fill=False, lw=1.3,
                                           edgecolor=t["primary"], zorder=5))
                for i in np.flatnonzero(win[o] == c):
                    ax.plot(len(top) - 0.5, i, marker="<", ms=4,
                            color=t["primary"], clip_on=False, zorder=6)
            else:
                ax.set_title("base model", fontsize=9.5,
                             color=t["secondary"])
        cax = fig_.add_subplot(gs[-1])
        fig_.colorbar(im, cax=cax).set_label("SHAP (days)")
        tbl = pd.DataFrame({"row_idx": f["idx"], "y_true_days": y,
                            "routed_head": route, "oracle_head": win,
                            **{f"pred_head{h}_days": f["preds"][:, h]
                               for h in range(K)},
                            "pred_base_days": f["preds"][:, -1]})
        finish(fig_, t,
               f"Fold {f['fold']}: every test subject, every head",
               f"Left: all head predictions, routed head ringed ({router}), "
               "x = true GA, dotted = tau. Right: each head's SHAP on the "
               f"fold's top {len(top)} features; box = the head this subject "
               "was routed to, ◂ = oracle head. Red pushes the prediction "
               "later, blue earlier.",
               out, f"dhs_overview_f{f['fold']}", tbl,
               top=1 - 1.1 / (0.23 * n + 3.4))


# ---------------------------------------------------------- similarity --
def _cos(A):
    """(n, K, M) -> (n, pairs) cosine between head vectors of the same row."""
    K = A.shape[1]
    nrm = np.linalg.norm(A, axis=2)
    out, pairs = [], []
    for i in range(K):
        for j in range(i + 1, K):
            den = nrm[:, i] * nrm[:, j]
            with np.errstate(invalid="ignore", divide="ignore"):
                out.append(np.where(den > 1e-9,
                                    (A[:, i] * A[:, j]).sum(1) / den, np.nan))
            pairs.append((i, j))
    if not out:                        # one head: no pairs (a short cascade)
        return np.zeros((A.shape[0], 0)), pairs
    return np.stack(out, 1), pairs


def f_similarity(folds, t, out, router, args):
    """Preterm (true GA < tau) and term subjects are drawn side by side in each
    fold, in their own colours, each with its own median -- so a difference in
    how the heads split their attention between the two groups is visible
    instead of being averaged away."""
    fig_, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    rows = []
    rng = np.random.default_rng(0)
    groups = [("preterm", True, t["series"][1], -0.2),
              ("term", False, t["series"][0], 0.2)]
    for ax, (label, getter) in zip(axes, [
            ("raw SHAP", lambda f: f["values"][:, :-1, :]),
            ("SHAP minus base", delta_values)]):
        for x, f in enumerate(folds):
            C, pairs = _cos(getter(f))
            route = route_of(f, router)
            pre = f["y_true"] < args.tau
            for gname, gval, col, off in groups:
                m = pre == gval
                c = C[m].ravel()
                if c.size == 0:
                    continue
                ax.scatter(x + off + rng.uniform(-0.13, 0.13, c.size), c, s=9,
                           color=col, alpha=0.45, linewidths=0,
                           label=gname if x == 0 else None)
                med = np.nanmedian(c)
                ax.plot([x + off - 0.16, x + off + 0.16], [med, med],
                        color=col, lw=2.4, zorder=5)
                ax.plot([x + off - 0.16, x + off + 0.16], [med, med],
                        color=t["primary"], lw=0.8, zorder=6)
                ax.text(x + off, 1.02, f"{med:.2f}", ha="center", va="bottom",
                        fontsize=7, color=col)
            for p, (i, j) in enumerate(pairs):
                c = C[:, p]
                routed_pair = (route == i) | (route == j)
                for r in range(len(c)):
                    rows.append({"kind": label, "fold": f["fold"],
                                 "row_idx": int(f["idx"][r]),
                                 "y_true_days": float(f["y_true"][r]),
                                 "preterm": bool(pre[r]),
                                 "head_i": i, "head_j": j,
                                 "cosine": float(c[r]),
                                 "pred_gap_days": float(abs(
                                     f["preds"][r, i] - f["preds"][r, j])),
                                 "pair_contains_routed": bool(routed_pair[r])})
        ax.axhline(0, color=t["muted"], lw=0.9, ls=":")
        ax.set_xticks(range(len(folds)))
        ax.set_xticklabels([f"fold {f['fold']}\n"
                            f"{int((f['y_true'] < args.tau).sum())} pre / "
                            f"{int((f['y_true'] >= args.tau).sum())} term"
                            for f in folds], fontsize=8)
        ax.set_title(label, fontsize=10.5, pad=16)
        ax.set_ylim(-1.05, 1.12)
    axes[0].set_ylabel("cosine between two heads, same subject")
    axes[0].legend(fontsize=8.5, loc="lower left", markerscale=2)
    finish(fig_, t, "Do the heads look at the same inputs?",
           f"One dot per (test subject, head pair); preterm = true GA < "
           f"{args.tau:.0f} d. Bar and number above = that group's median. "
           "Near +1 on the left: the heads use the same features the same way. "
           "On the right, near +1 means the heads' departures from the base "
           "all point one way; near -1, they push the same features in "
           "opposite directions. Spread toward 0 = different features.",
           out, "dhs_head_similarity", pd.DataFrame(rows))


# --------------------------------------------------------------- cards --
def card(f, r, t, router, args):
    K, M = f["K"], f["values"].shape[2]
    route = route_of(f, router)
    rh, wh = int(route[r]), int(f["winner"][r])
    v = f["values"][r]                                  # (K+1, M)
    pr = f["preds"][r]
    y = float(f["y_true"][r])
    top = np.argsort(-np.abs(v).max(0))[:args.card_features][::-1]

    fig_ = plt.figure(figsize=(12.5, 0.36 * len(top) * 1 + 2.8))
    gs = fig_.add_gridspec(1, 2, width_ratios=[1, 2.4], wspace=0.35)

    # predictions
    ax = fig_.add_subplot(gs[0])
    labels = [f"head {h}" for h in range(K)] + ["base"]
    yy = np.arange(K + 1)[::-1]
    for h in range(K + 1):
        is_r = h == rh
        col = hcolor(t, h) if h < K else t["secondary"]
        ax.plot([f["base_values"][h], pr[h]], [yy[h], yy[h]], color=col,
                lw=3.2 if is_r else 1.6, alpha=1 if is_r else 0.5,
                solid_capstyle="butt")
        ax.scatter(pr[h], yy[h], s=110 if is_r else 45, color=col, zorder=4,
                   edgecolors=t["primary"] if is_r else "none",
                   linewidths=1.6)
        tag = ("routed" if is_r else "") + (" · oracle" if h == wh else "")
        ax.text(pr[h], yy[h] + 0.28, f"{pr[h]:.0f} d  {tag}".rstrip(),
                ha="center", fontsize=8,
                fontweight="semibold" if is_r else "normal",
                color=t["primary"] if is_r else t["secondary"])
    ax.axvline(y, color=t["primary"], lw=1.4, label=f"true GA {y:.0f} d")
    ax.axvline(args.tau, color=t["primary"], lw=0.9, ls=":", label="tau")
    ax.set_yticks(yy)
    ax.set_yticklabels(labels)
    for tick, h in zip(ax.get_yticklabels(), range(K + 1)):
        tick.set_color(hcolor(t, h) if h < K else t["secondary"])
        if h == rh:
            tick.set_fontweight("bold")
    ax.set_ylim(-0.6, K + 0.8)
    ax.set_xlabel("days  (line: base value → prediction)")
    ax.legend(fontsize=7.5, loc="lower right")

    # SHAP bars, grouped by feature
    ax = fig_.add_subplot(gs[1])
    bw = 0.8 / K
    for h in range(K):
        is_r = h == rh
        pos = np.arange(len(top)) + (h - (K - 1) / 2) * bw
        ax.barh(pos, v[h, top], height=bw * 0.92, color=hcolor(t, h),
                alpha=1 if is_r else 0.35,
                edgecolor=t["primary"] if is_r else "none",
                linewidth=1.0, label=f"head {h}" + (" (routed)" if is_r else ""))
    ax.scatter(v[K, top], np.arange(len(top)), marker="|", s=260,
               color=t["primary"], zorder=5, label="base")
    ax.axvline(0, color=t["muted"], lw=0.9)
    ax.set_yticks(np.arange(len(top)))
    ax.set_yticklabels([f"{short(f['feature_names'][j], 34)} = "
                        f"{fmt_val(f['X_raw'][r, j])}" for j in top],
                       fontsize=8)
    ax.set_xlabel("SHAP (days)   ← earlier · later →")
    ax.legend(fontsize=7.5, loc="lower right", ncol=2)

    idx = int(f["idx"][r])
    title = (f"{f['variant']} · fold {f['fold']} · row {idx} · true GA {y:.0f} d"
             f" · routed head {rh} ({router}) → {pr[rh]:.0f} d · "
             f"oracle head {wh} → {pr[wh]:.0f} d")
    sub = (f"Top {len(top)} features by largest |SHAP| over the heads. "
           "Bold outline = routed head; faded = the heads the router did not "
           "pick; black tick = base model. Each head's SHAP plus its base "
           "value sums to its prediction.")
    fig_.tight_layout(rect=(0, 0, 1, 0.86))
    fig_.text(0.008, 0.99, title, ha="left", va="top", fontsize=11,
              fontweight="semibold")
    fig_.text(0.008, 0.935, sub, ha="left", va="top", fontsize=8.5,
              color=t["muted"])
    return fig_


def f_cards(folds, t, out, router, args):
    d = out / "shap_samples"
    d.mkdir(parents=True, exist_ok=True)
    for f in folds:
        with PdfPages(out / f"dhs_samples_f{f['fold']}.pdf") as pdf:
            o = np.argsort(f["y_true"])
            for r in o:
                fig_ = card(f, r, t, router, args)
                pdf.savefig(fig_, bbox_inches="tight")
                if not args.no_card_png:
                    fig_.savefig(d / f"{f['variant']}_f{f['fold']}_row"
                                      f"{int(f['idx'][r])}.png",
                                 bbox_inches="tight")
                plt.close(fig_)
        print(f"  wrote dhs_samples_f{f['fold']}.pdf ({len(o)} cards)")


FIGS = {"importance": f_importance, "overview": f_overview,
        "similarity": f_similarity, "cards": f_cards}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/disagree_frozen")
    ap.add_argument("--out", default=None, help="default: <dir>/figures")
    ap.add_argument("--theme", default="light", choices=["light", "dark", "both"])
    ap.add_argument("--router", default="centroid", choices=ROUTERS,
                    help="whose pick is highlighted as the routed head")
    ap.add_argument("--tau", type=float, default=None,
                    help="default: the run's config.json")
    ap.add_argument("--top-features", type=int, default=12,
                    help="heatmap columns in the per-fold overview")
    ap.add_argument("--card-features", type=int, default=10,
                    help="features on each per-subject card")
    ap.add_argument("--no-card-png", action="store_true",
                    help="cards only in the per-fold PDFs")
    ap.add_argument("--only", nargs="+", default=None, choices=sorted(FIGS))
    a = ap.parse_args()

    d = Path(a.dir)
    folds = load(d)
    if not folds:
        raise SystemExit(f"no {d}/shap/*.npz -- rerun disagree_heads.py "
                         "with --shap")
    cfg = d / "config.json"
    if a.tau is None:
        a.tau = float(json.loads(cfg.read_text()).get("tau", 259.0)) \
            if cfg.exists() else 259.0
    themes = ["light", "dark"] if a.theme == "both" else [a.theme]
    for theme in themes:
        t = vs.apply(theme)
        out = Path(a.out) if a.out else d / ("figures_dark" if theme == "dark"
                                             else "figures")
        out.mkdir(parents=True, exist_ok=True)
        print(f"[{theme}] -> {out}  (routed = {a.router})")
        for name in (a.only or sorted(FIGS)):
            try:
                FIGS[name](folds, t, out, a.router, a)
            except Exception as e:      # one bad figure must not lose the rest
                print(f"  skipped {name}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
