#!/usr/bin/env python
"""Figures for the local-error router. Reads what knn_router.py wrote; refits
nothing.

  k1 system_compare      every router side by side, MAE and accuracy, with the
                         per-fold spread and the oracle ceiling
  k2 local_error_map     the decision table itself: E_h(z) per test row and
                         head, with the argmin marked
  k3 router_agreement    where each router sends its rows, and what the rows the
                         routers disagree about cost in days
  k4 estimate_quality    does E_h(z) predict anything? The router's believed
                         error against the realised one, and its believed gain
                         over the base against the realised gain
  k5 k_sigma             the (K, sigma) surface. A SENSITIVITY DISPLAY - the
                         best cell is not a result, it was read off the test folds
  k6 oof_vs_insample     what an in-sample calibration table does to the router
                         (only drawn if knn_router.py was run with
                          --calibrate oof train)

Usage:
  python plots_knn.py --dir results/knn [--fold 0] [--theme light]
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import viz_style as vs

# order is the argument: the two old routers, then the locality-free control,
# then the new router, then the ceiling
ORDER = ["base", "margin", "routed", "knn_global", "knn", "knn_insample", "oracle"]
LABEL = {"base": "base model", "margin": "margin router",
         "routed": "trust region", "knn_global": "global error (no locality)",
         "knn": "local error (new)", "knn_insample": "local error, in-sample cal.",
         "oracle": "oracle (ceiling)"}
_T = vs.THEMES["light"]


def subtitle(ax, text):
    """Caption under the legend, above the axes. Every figure carries one."""
    ax.text(0, 1.01, text, transform=ax.transAxes, fontsize=9,
            color=_T["muted"], va="bottom")


def sys_color(t, name):
    """One hue for the new router, one for the ceiling, one for the leaky
    variant; every reference system is grey. Bars of the same measure are not a
    categorical scale and must not be painted like one."""
    return {"knn": t["series"][0], "oracle": t["series"][2],
            "knn_insample": t["series"][1]}.get(name, t["muted"])


def present(df, col="system"):
    return [s for s in ORDER if s in set(df[col])]


# ------------------------------------------------------------------ K1 --
def fig_system_compare(folds, t, out):
    """Every router on the same two axes, with the folds it is made of.

    The bar is the mean over the 5 held-out folds and the dots are the folds
    themselves. With 27 test rows a fold, the dots are the honest part of this
    picture: a bar whose dots straddle another bar's has not beaten it.
    """
    systems = present(folds)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 0.52 * len(systems) + 2.6))
    rows = []
    for ax, (metric, label, lower_better) in zip(
            axes, [("mae", "MAE (days)", True),
                   ("accuracy", "preterm accuracy at tau", False)]):
        ys = np.arange(len(systems))[::-1]
        for y, s in zip(ys, systems):
            v = folds[folds.system == s][metric].to_numpy(dtype=float)
            m, c = float(np.mean(v)), sys_color(t, s)
            ax.barh(y, m, height=0.55, color=c, zorder=2,
                    edgecolor=t["surface"], linewidth=2)
            ax.plot(v, np.full_like(v, y), "o", ms=5, color=t["surface"],
                    mec=t["primary"], mew=1.2, zorder=4, clip_on=False)
            ax.text(m, y, f"  {m:.2f}" if metric == "accuracy" else f"  {m:.1f}",
                    va="center", ha="left", fontsize=9, color=t["primary"],
                    zorder=5)
            rows.append({"system": s, "metric": metric, "mean": m,
                         "min_fold": float(v.min()), "max_fold": float(v.max()),
                         "sd": float(v.std(ddof=1)) if len(v) > 1 else np.nan})
        base = float(folds[folds.system == "base"][metric].mean())
        ax.axvline(base, color=t["muted"], lw=1.2, ls=(0, (4, 3)), zorder=1)
        ax.text(base, len(systems) - 0.35, " base", color=t["muted"], fontsize=8,
                ha="left", va="bottom")
        ax.set_yticks(ys, [LABEL[s] for s in systems])
        ax.set_xlabel(label)
        ax.set_xlim(0, float(folds[metric].max()) * 1.22)
        ax.grid(axis="y", visible=False)
        ax.set_title(("Error — lower is better" if lower_better
                      else "Correct side of tau — higher is better"))
    subtitle(axes[0], "bar = mean of 5 held-out folds; dots = the folds")
    subtitle(axes[1], "oracle is a ceiling, not a system")
    fig.tight_layout()
    vs.save(fig, out, "k1_system_compare", pd.DataFrame(rows))


# ------------------------------------------------------------------ K2 --
def fig_local_error_map(local, routing, t, out, fold):
    """The router's decision table for one fold, drawn.

    One row per test subject, one column per head, the cell is E_h(z) - the
    weighted local MAE the router estimated for that head at that point in
    latent space. The ring is the argmin, i.e. the head that answered. Read a
    row left to right and you see exactly what the router saw.
    """
    L = local[local.fold == fold]
    R = routing[routing.fold == fold].set_index("row")
    rows = sorted(L.row.unique(), key=lambda r: R.loc[r, "y_true_days"])
    heads = sorted(L["head"].unique())      # L.head is the DataFrame method
    M = (L.pivot(index="row", columns="head", values="E_days")
         .reindex(index=rows, columns=heads).to_numpy(dtype=float))
    finite = np.isfinite(M)

    fig, (ax, cax) = plt.subplots(
        1, 2, figsize=(1.05 * len(heads) + 5.2, 0.19 * len(rows) + 2.9),
        gridspec_kw={"width_ratios": [len(heads) + 1.6, 0.22]})
    vmax = float(np.nanpercentile(M[finite], 95)) if finite.any() else 1.0
    im = ax.imshow(np.where(finite, M, np.nan), aspect="auto", cmap=vs.CMAP_SEQ,
                   vmin=0, vmax=vmax, interpolation="nearest")
    ax.set_facecolor(t["grid"])          # inf cells: no evidence about that head

    for i, r in enumerate(rows):
        h = int(R.loc[r, "knn_head"])
        j = heads.index(h)
        ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                               edgecolor=t["primary"], lw=1.8, zorder=3))
    # true GA on the right, so a band of preterm rows preferring one head is
    # visible rather than inferred
    ax.set_yticks(range(len(rows)),
                  [f"{R.loc[r, 'y_true_days']:.0f}" for r in rows], fontsize=7)
    ax.set_ylabel("test subject, ordered by true GA (days)")
    ax.set_xticks(range(len(heads)),
                  ["base" if h == 0 else f"head {h}" for h in heads])
    ax.set_xlabel("head")
    ax.grid(False)
    ax.set_title(f"Fold {fold}: estimated local error of every head, E_h(z)")
    subtitle(ax, "ring = argmin, the head that answered; grey = too few "
                 "calibration neighbours to judge that head")
    fig.colorbar(im, cax=cax, label="E_h(z), weighted local MAE (days)")
    fig.tight_layout()
    tbl = L[["fold", "row", "head", "E_days", "n_valid", "pred_days",
             "abs_err_days", "chosen"]].copy()
    vs.save(fig, out, "k2_local_error_map", tbl)


# ------------------------------------------------------------------ K3 --
def fig_router_agreement(routing, t, out):
    """Where each router sends its rows, and what disagreeing costs.

    Left: the share of test rows each router hands to each head. A router that
    is a constant is visible immediately as a single full bar.
    Right: only the rows where the new router and the trust region chose
    differently - the whole comparison lives in these rows and nowhere else.
    """
    # grey for the base (a constant, and the default everyone falls back to),
    # then one hue each for the three routers - reused in the right-hand panel so
    # a colour means the same router across the whole figure
    cols = [("base_head", "base", t["muted"]),
            ("margin_head", "margin router", t["series"][0]),
            ("routed_head", "trust region", t["series"][1]),
            ("knn_head", "local error (new)", t["series"][2])]
    R = routing.copy()
    R["base_head"] = 0
    heads = sorted(set(R[[c for c, _, _ in cols]].to_numpy().ravel().tolist()))

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))
    width = 0.8 / len(cols)
    rows = []
    for ci, (col, name, c) in enumerate(cols):
        share = [float((R[col] == h).mean()) for h in heads]
        x = np.arange(len(heads)) + (ci - (len(cols) - 1) / 2) * width
        ax.bar(x, share, width=width * 0.9, color=c, zorder=2,
               edgecolor=t["surface"], linewidth=2, label=name)
        for xi, v in zip(x, share):
            if v > 0.04:
                ax.text(xi, v, f"{v:.0%}", ha="center", va="bottom", fontsize=8,
                        color=t["primary"])
        rows += [{"router": name, "head": h, "share": s}
                 for h, s in zip(heads, share)]
    ax.set_xticks(range(len(heads)),
                  ["base" if h == 0 else f"head {h}" for h in heads])
    ax.set_ylabel("share of test rows")
    ax.set_title("Who answers")
    ax.legend(ncol=2, loc="upper right", fontsize=9)
    ax.grid(axis="x", visible=False)
    subtitle(ax, "all 5 folds pooled, 135 rows")

    dis = R[R.knn_head != R.routed_head]
    lim = float(max(dis.knn_abs_err.max(), dis.routed_abs_err.max(), 1)) * 1.08
    ax2.plot([0, lim], [0, lim], color=t["muted"], lw=1.2, zorder=1)
    win = dis.knn_abs_err < dis.routed_abs_err
    for m, lab, c in [(win, "local error closer", t["series"][2]),
                      (~win, "trust region closer", t["series"][1])]:
        ax2.plot(dis.routed_abs_err[m], dis.knn_abs_err[m], "o", ms=7, alpha=0.85,
                 color=c, mec=t["surface"], mew=1.2, ls="none", label=lab,
                 zorder=3)
    ax2.set_xlim(0, lim); ax2.set_ylim(0, lim)
    ax2.set_xlabel("trust-region |error| (days)")
    ax2.set_ylabel("local-error router |error| (days)")
    ax2.set_title(f"The {len(dis)} rows the two routers disagree about")
    ax2.legend(loc="upper left", fontsize=9)
    d_med = float((dis.routed_abs_err - dis.knn_abs_err).median())
    subtitle(ax2, f"below the line the new router is closer ({win.mean():.0%} "
                  f"of them); median gain {d_med:+.1f} d")
    fig.tight_layout()
    vs.save(fig, out, "k3_router_agreement", pd.DataFrame(rows))


# ------------------------------------------------------------------ K4 --
def fig_estimate_quality(routing, t, out):
    """Is E_h(z) worth anything?

    Left: what the router believed the chosen head's error would be, against
    what it turned out to be. A router whose estimate carries no information
    gives a flat cloud here, and every gap in K1 would then be luck.
    Right: the harder question. The router only leaves the base model when it
    believes the specialist is better by `gain` days. Does that gain arrive?
    """
    R = routing[np.isfinite(routing.E_chosen)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9))

    ax.plot(R.E_chosen, R.knn_abs_err, "o", ms=6, alpha=0.6,
            color=t["series"][0], mec=t["surface"], mew=0.8, ls="none", zorder=2)
    lim = float(max(R.E_chosen.max(), R.knn_abs_err.max())) * 1.08
    ax.plot([0, lim], [0, lim], color=t["muted"], lw=1.2, zorder=1)
    # binned median: the trend without asking the reader to average by eye
    q = pd.qcut(R.E_chosen, min(6, R.E_chosen.nunique()), duplicates="drop")
    b = R.groupby(q, observed=True).agg(x=("E_chosen", "median"),
                                        y=("knn_abs_err", "median"),
                                        n=("knn_abs_err", "size")).dropna()
    ax.plot(b.x, b.y, "-o", color=t["series"][1], zorder=4, mec=t["surface"],
            mew=1.4, label="binned median")
    rho = float(R[["E_chosen", "knn_abs_err"]].corr(method="spearman").iloc[0, 1])
    ax.set_xlabel("E_h*(z), the error the router expected (days)")
    ax.set_ylabel("realised |error| (days)")
    ax.set_title("Believed error against realised error")
    ax.legend(loc="upper left", fontsize=9)
    subtitle(ax, f"Spearman rho = {rho:+.2f} over {len(R)} test rows; "
                 f"grey line is y = x")

    moved = R[R.knn_head > 0]
    realised = moved.base_abs_err - moved.knn_abs_err
    ax2.axhline(0, color=t["muted"], lw=1.2, zorder=1)
    ax2.axvline(0, color=t["muted"], lw=1.2, zorder=1)
    ax2.plot(moved.gain_days, realised, "o", ms=6, alpha=0.6,
             color=t["series"][2], mec=t["surface"], mew=0.8, ls="none", zorder=2)
    rho2 = (float(moved[["gain_days"]].assign(r=realised)
                  .corr(method="spearman").iloc[0, 1]) if len(moved) > 2 else np.nan)
    ax2.set_xlabel("believed gain over the base, E_0 - E_h* (days)")
    ax2.set_ylabel("realised gain, |err base| - |err routed| (days)")
    ax2.set_title(f"The {len(moved)} rows taken off the base model")
    subtitle(ax2, f"above zero the move paid off ({(realised > 0).mean():.0%} "
                  f"of them); Spearman rho = {rho2:+.2f}")
    fig.tight_layout()
    tbl = R[["fold", "row", "y_true_days", "knn_head", "E_chosen", "E_base",
             "gain_days", "knn_abs_err", "base_abs_err", "n_eff",
             "sigma"]].copy()
    tbl["realised_gain_days"] = R.base_abs_err - R.knn_abs_err
    vs.save(fig, out, "k4_estimate_quality", tbl)


# ------------------------------------------------------------------ K5 --
def fig_k_sigma(sweep, folds, t, out, cfg):
    """Test MAE over the (K, sigma) grid.

    Every cell re-routes the SAME held-out folds, so this is a picture of how
    much the answer depends on two numbers nobody derived - not a menu to pick
    from. The cell the headline used is outlined; reading the best cell off this
    grid and reporting it would be selection on the test folds.
    """
    g = sweep.groupby(["k", "sigma"], as_index=False)["mae"].mean()
    ks = sorted(g.k.unique())
    sgs = [s for s in ["0.25", "0.5", "1.0", "2.0", "auto", "inf"]
           if s in set(g.sigma.astype(str))] or sorted(g.sigma.astype(str).unique())
    M = (g.assign(sigma=g.sigma.astype(str)).pivot(index="k", columns="sigma",
                                                   values="mae")
         .reindex(index=ks, columns=sgs).to_numpy(dtype=float))

    fig, (ax, cax) = plt.subplots(1, 2, figsize=(1.15 * len(sgs) + 4.4,
                                                 0.52 * len(ks) + 3.0),
                                  gridspec_kw={"width_ratios":
                                               [len(sgs) + 1.4, 0.2]})
    im = ax.imshow(M, aspect="auto", cmap=vs.CMAP_SEQ, interpolation="nearest")
    hi = np.nanpercentile(M, 55)
    for i in range(len(ks)):
        for j in range(len(sgs)):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center",
                        fontsize=9,
                        color=t["surface"] if M[i, j] > hi else t["primary"])
    if cfg.get("k") in ks and str(cfg.get("sigma")) in sgs:
        ax.add_patch(Rectangle((sgs.index(str(cfg["sigma"])) - 0.5,
                                ks.index(cfg["k"]) - 0.5), 1, 1, fill=False,
                               edgecolor=t["series"][1], lw=2.6, zorder=3))
    ax.set_xticks(range(len(sgs)), sgs)
    ax.set_yticks(range(len(ks)), [str(k) for k in ks])
    ax.set_xlabel("sigma (standardised latent units)")
    ax.set_ylabel("K, neighbourhood size")
    ax.grid(False)
    ax.set_title("Held-out MAE of the local-error router across (K, sigma)")
    base = float(folds[folds.system == "base"].mae.mean())
    tr = float(folds[folds.system == "routed"].mae.mean())
    subtitle(ax, f"orange box = the setting reported in k1; base {base:.1f} d, "
                 f"trust region {tr:.1f} d. Sensitivity, not selection.")
    fig.colorbar(im, cax=cax, label="MAE (days)")
    fig.tight_layout()
    vs.save(fig, out, "k5_k_sigma", g)


# ------------------------------------------------------------------ K6 --
def fig_oof_vs_insample(folds, routing, t, out):
    """What an in-sample calibration table does.

    The specialists in this cascade are trained until they get their own rows
    right, so an in-sample table reports near-zero error for them and the router
    hands them everything. Left: it does. Right: what that costs on held-out
    rows. This is the figure that justifies paying for the nested refits.
    """
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6))
    shares = [("out-of-fold table", float((routing.knn_head > 0).mean()),
               t["series"][0]),
              ("in-sample table", float((routing.insample_head > 0).mean()),
               t["series"][1])]
    for i, (name, v, c) in enumerate(shares):
        ax.bar(i, v, width=0.55, color=c, zorder=2, edgecolor=t["surface"], lw=2)
        ax.text(i, v, f" {v:.0%}", ha="center", va="bottom", fontsize=10,
                color=t["primary"])
    ax.set_xticks(range(len(shares)), [s[0] for s in shares])
    ax.set_ylabel("share of rows taken off the base model")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="x", visible=False)
    ax.set_title("How often the router trusts a specialist")
    subtitle(ax, "same heads, same rows, same kernel - only the table differs")

    systems = ["base", "knn", "knn_insample"]
    fl = sorted(folds.fold.unique())
    for i, s in enumerate(systems):
        v = [float(folds[(folds.system == s) & (folds.fold == k)].mae.iloc[0])
             for k in fl]
        ax2.plot(fl, v, "-o", color=sys_color(t, s), label=LABEL[s],
                 mec=t["surface"], mew=1.4, zorder=3 - i)
    ax2.set_xticks(fl, [f"fold {k}" for k in fl])
    ax2.set_ylabel("held-out MAE (days)")
    ax2.set_title("What it costs on rows it has never seen")
    ax2.legend(fontsize=9)
    ax2.grid(axis="x", visible=False)
    d = (folds[folds.system == "knn_insample"].mae.mean()
         - folds[folds.system == "knn"].mae.mean())
    subtitle(ax2, f"the in-sample table is {d:+.1f} d of MAE, on average")
    fig.tight_layout()
    tbl = folds[folds.system.isin(systems)][["fold", "system", "mae",
                                             "mae_preterm", "mae_term",
                                             "accuracy"]]
    vs.save(fig, out, "k6_oof_vs_insample", tbl)


# ----------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/knn")
    ap.add_argument("--fold", type=int, default=0, help="which fold k2 draws")
    ap.add_argument("--theme", default="light", choices=["light", "dark"])
    a = ap.parse_args()

    d = Path(a.dir)
    out = d / "figures"
    t = vs.apply(a.theme)
    globals()["_T"] = t

    cfg = json.loads((d / "config.json").read_text())
    folds = pd.read_csv(d / "knn_folds.csv")
    routing = pd.read_csv(d / "knn_routing.csv")
    local = pd.read_csv(d / "knn_local_error.csv")
    scored = folds[folds.system.isin(ORDER)]

    fig_system_compare(scored, t, out)
    fig_local_error_map(local, routing, t, out, a.fold)
    fig_router_agreement(routing, t, out)
    fig_estimate_quality(routing, t, out)
    if (d / "knn_sweep.csv").exists():
        fig_k_sigma(pd.read_csv(d / "knn_sweep.csv"), scored, t, out, cfg)
    else:
        print("  (no knn_sweep.csv - rerun knn_router.py with --sweep for k5)")
    if "insample_head" in routing.columns:
        fig_oof_vs_insample(scored, routing, t, out)
    else:
        print("  (no in-sample calibration run - "
              "rerun with --calibrate oof train for k6)")

    m = scored.groupby("system").mae.mean()
    order = [s for s in ORDER if s in m.index]
    print("\nheld-out MAE, mean of 5 folds: " +
          ", ".join(f"{LABEL[s]} {m[s]:.1f}" for s in order))
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
