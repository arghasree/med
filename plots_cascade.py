#!/usr/bin/env python
"""Figures for the cascading last-layer run. Reads what cascade_last_layer.py
wrote; refits nothing.

  c1 stage_funnel      how many rows each stage was handed, fixed, passed on -
                       and how big a correction it took to do it
  c2 trust_regions     d/r per specialist against the eligibility line, and
                       what fraction of the test fold any specialist would take
  c3 router_choice     trust region against the old margin router, row by row,
                       and what the difference costs in days
  c4 latent_domains    the geometry itself: each head's domain and radius drawn
                       in the PCA plane of the fold's latent space

Usage:
  python plots_cascade.py --dir results/cascade [--theme light]
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from sklearn.decomposition import PCA

import viz_style as vs
from preterm_subgroup import draw_box

SYSTEMS = ["base", "routed", "margin", "oracle"]
_T = vs.THEMES["light"]


def subtitle(ax, text):
    """Caption under the legend, above the axes. Every figure carries one."""
    ax.text(0, 1.01, text, transform=ax.transAxes, fontsize=9,
            color=_T["muted"], va="bottom")


def head_color(t, j):
    """Stage j's colour. Stage 0 is the base model and is deliberately grey:
    it is the default, not a specialist."""
    return t["muted"] if j == 0 else t["series"][(j - 1) % len(t["series"])]


# ------------------------------------------------------------------ C1 --
def fig_stage_funnel(stages, t, out):
    """Rows still misclassified after each stage, one line per fold.

    The line starts at the number of training rows the base model got on the
    wrong side of tau and steps down as stages take bites out of it. Where it
    flattens above zero, no affine correction of the frozen latent could
    separate what was left - that is the honest end of this construction, not a
    tuning failure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.6))
    ax, ax2 = axes
    folds = sorted(stages.fold.unique())
    for i, k in enumerate(folds):
        s = stages[stages.fold == k].sort_values("stage")
        x = np.concatenate([[0], s.stage.values])
        y = np.concatenate([[s.n_target.iloc[0]], s.n_remaining_after.values])
        c = t["series"][i % len(t["series"])]
        ax.step(x, y, where="post", color=c, lw=2.0, zorder=3, label=f"fold {k}")
        ax.scatter(x, y, s=34, color=c, edgecolors=t["surface"], linewidths=1.0,
                   zorder=4)
        ax.text(x[-1] + 0.06, y[-1], f"{int(y[-1])} left "
                f"({s.stopped_reason.iloc[-1]})", fontsize=8, va="center",
                color=t["secondary"])
        ax2.plot(s.stage, s.db_days, "-o", color=c, lw=1.6, ms=5, zorder=3)
        ax2.plot(s.stage, s.dw_norm, "--s", color=c, lw=1.4, ms=4, alpha=0.7,
                 zorder=3)

    ax.set_xlabel("stage (0 = base model)")
    ax.set_ylabel("training rows still on the wrong side of tau")
    ax.set_xticks(range(int(stages.stage.max()) + 1))
    ax.set_ylim(bottom=-0.5)
    ax.legend(ncol=len(folds), fontsize=9, loc="lower left",
              bbox_to_anchor=(0, 1.13))
    subtitle(ax, "each step is one head, trained only on what the step before "
                 "it still got wrong\na line that flattens above zero has hit "
                 "rows no affine readout of this latent can separate")
    ax2.set_xlabel("stage")
    ax2.set_ylabel("size of the correction")
    ax2.set_xticks(sorted(stages.stage.unique()))
    ax2.legend(handles=[
        Line2D([], [], color=t["muted"], marker="o", label="|db| (scaled bias shift)"),
        Line2D([], [], color=t["muted"], marker="s", ls="--", label="||dw||")],
        fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.13))
    subtitle(ax2, "a head whose correction is nearly all bias is buying the same "
                  "constant shift\nc* already buys - rerun with --delta weight to "
                  "see what survives without it")

    fig.suptitle("The cascade, stage by stage", x=0.008, ha="left", fontsize=12,
                 fontweight="semibold")
    vs.save(fig, out, "c1_stage_funnel",
            stages[["fold", "stage", "n_target", "n_fixed", "n_remaining_after",
                    "n_domain", "radius", "epochs_run", "converged", "dw_norm",
                    "db_days", "stopped_reason"]])


# ------------------------------------------------------------------ C2 --
def fig_trust_regions(elig, routing, t, out):
    """Is the eligibility rule doing anything, and to whom.

    Left: every (test row, specialist) pair, as d/r. Below 1 the specialist is
    eligible. This is the rule, drawn - not a summary of it.
    Right: coverage. How much of the test fold has any trustworthy specialist
    at all, and how much actually left the base model.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8),
                             gridspec_kw={"width_ratios": [1.5, 1]})
    ax, ax2 = axes

    heads = sorted(elig["head"].unique())      # .head is a DataFrame METHOD
    rng = np.random.default_rng(0)
    for i, h in enumerate(heads):
        v = elig.loc[elig["head"] == h, "d_over_r"].values
        c = head_color(t, h)
        draw_box(ax, i, v, c, t, horizontal=True, width=0.55)
        ax.scatter(v, i + rng.uniform(-0.14, 0.14, len(v)), s=18, zorder=4,
                   color=c, edgecolors=t["surface"], linewidths=0.7, alpha=0.75)
        n_el = int((v < 1).sum())
        ax.text(0.995, i, f"{n_el}/{len(v)} eligible", ha="right", va="center",
                fontsize=9, color=t["secondary"],
                transform=ax.get_yaxis_transform(), zorder=6)
    ax.axvline(1.0, color=t["primary"], lw=1.6, zorder=5)
    ax.set_xscale("log")
    ax.set_yticks(range(len(heads)))
    ax.set_yticklabels([f"head {h}" for h in heads], fontsize=9)
    ax.set_ylim(len(heads) - 0.4, -0.6)
    ax.set_xlabel("d(z) / r   (log scale; < 1 = inside the trust region)")
    ax.grid(axis="y", visible=False)
    subtitle(ax, "one point per (test row, specialist), pooled over folds\n"
                 "the vertical line IS the rule: everything right of it is a "
                 "specialist the router refuses to consult")

    cov = (routing.groupby("fold")
           .agg(covered=("n_eligible", lambda s: float((s > 0).mean())),
                left_base=("fell_back_to_base", lambda s: float((~s).mean())))
           .reset_index())
    w = 0.38
    ax2.bar(cov.fold - w / 2, cov.covered, w, color=t["series"][0],
            label="has an eligible specialist")
    ax2.bar(cov.fold + w / 2, cov.left_base, w, color=t["series"][1],
            label="actually routed off base")
    for _, r in cov.iterrows():
        ax2.text(r.fold - w / 2, r.covered + 0.02, f"{r.covered:.0%}", ha="center",
                 fontsize=8, color=t["secondary"])
        ax2.text(r.fold + w / 2, r.left_base + 0.02, f"{r.left_base:.0%}",
                 ha="center", fontsize=8, color=t["secondary"])
    ax2.set_xticks(cov.fold)
    ax2.set_ylim(0, 1.08)
    ax2.set_xlabel("fold")
    ax2.set_ylabel("share of the test fold")
    ax2.legend(fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.13))
    subtitle(ax2, "low coverage is not a bug: it is the base model keeping rows "
                  "no specialist\nhas seen anything like. Read it with the left "
                  "panel, not on its own")

    fig.suptitle("Trust regions: who is allowed to answer", x=0.008, ha="left",
                 fontsize=12, fontweight="semibold")
    vs.save(fig, out, "c2_trust_regions", elig)


# ------------------------------------------------------------------ C3 --
def fig_router_choice(routing, folds_df, t, out, tau):
    """What the trust region changed, relative to routing on confidence alone.

    Left panel is the argument in one picture: rows where the two routers
    disagree, absolute error in days under each. Above the diagonal the trust
    region wins that row; the far upper-left is the failure it exists to
    prevent - a confident specialist answering for a row it never saw.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.8),
                             gridspec_kw={"width_ratios": [1.5, 1, 1]})
    ax, ax2, ax3 = axes

    e_r = (routing.routed_pred_days - routing.y_true_days).abs()
    e_m = (routing.margin_pred_days - routing.y_true_days).abs()
    diff = routing.chosen_head.values != routing.margin_head.values
    lim = [0, float(max(e_r.max(), e_m.max())) * 1.06 + 1]
    ax.plot(lim, lim, "--", color=t["muted"], lw=1.2, zorder=1)
    ax.scatter(e_m[~diff], e_r[~diff], s=26, color=t["grid"], zorder=3,
               label="same head chosen")
    ax.scatter(e_m[diff], e_r[diff], s=44, color=t["series"][1], alpha=0.9,
               edgecolors=t["surface"], linewidths=0.8, zorder=4,
               label="routers disagree")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("|error| under the margin router (days)")
    ax.set_ylabel("|error| under the trust region (days)")
    won = int((e_r[diff] < e_m[diff]).sum())
    ax.text(0.97, 0.05, f"{int(diff.sum())} rows disagree\n"
                        f"trust region better on {won}",
            transform=ax.transAxes, ha="right", fontsize=9, color=t["secondary"])
    ax.legend(fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.13), ncol=2)
    subtitle(ax, "one point per test row, pooled over folds; below the diagonal "
                 "the margin router\nwas right and the trust region cost "
                 "something - both directions are shown")

    for axx, metric, label in ((ax2, "accuracy", f"accuracy at tau = {tau:.0f} d"),
                               (ax3, "mae_preterm", "preterm MAE (days)")):
        s = folds_df[folds_df.system.isin(SYSTEMS)]
        means = s.groupby("system")[metric].mean().reindex(SYSTEMS)
        for i, name in enumerate(SYSTEMS):
            c = t["series"][i % len(t["series"])]
            axx.bar(i, means[name], 0.62, color=c, alpha=0.85, zorder=2)
            v = s.loc[s.system == name, metric].values
            axx.scatter(np.full(len(v), i), v, s=26, color=t["primary"],
                        zorder=4, alpha=0.7)
            axx.text(i, means[name], f"{means[name]:.3f}", ha="center",
                     va="bottom", fontsize=9, color=t["secondary"])
        axx.set_xticks(range(len(SYSTEMS)))
        axx.set_xticklabels(SYSTEMS, fontsize=9)
        axx.set_ylabel(label)
        axx.grid(axis="x", visible=False)
    subtitle(ax2, "bars are the mean over folds, dots are the folds\n"
                  "'oracle' is a CEILING - best head per row, chosen with the "
                  "answer in hand")
    subtitle(ax3, "the cascade is aimed at preterm rows, so this is\nthe column "
                  "that has to move for any of it to have been worth doing")

    fig.suptitle("Trust region against the margin router", x=0.008, ha="left",
                 fontsize=12, fontweight="semibold")
    tab = routing.assign(abs_err_routed=e_r, abs_err_margin=e_m,
                         routers_disagree=diff)
    vs.save(fig, out, "c3_router_choice", tab)


# ------------------------------------------------------------------ C4 --
def fig_latent_domains(latent_dir, t, out, radius_pct):
    """The geometry the router actually measures, projected to two dimensions.

    Each specialist's domain is drawn as the union of balls of its own radius
    around its training rows - which is exactly what d_k(z) < r_k means for a
    nearest-neighbour distance.

    Read the circles one way only. The picture is a 2-D projection of an 8-D
    test, and projection can only SHRINK distances, so a test row drawn outside
    every circle is genuinely outside every trust region, while one drawn inside
    a circle may still be outside it in the space the router works in.
    """
    files = sorted(latent_dir.glob("fold*.npz"))
    if not files:
        print(f"  no per-fold latents in {latent_dir} - skipping c4")
        return
    n = len(files)
    fig, axes = plt.subplots(1, n, figsize=(4.0 * n + 0.8, 4.6), squeeze=False)
    rows = []
    for ci, f in enumerate(files):
        z = np.load(f)
        ax = axes[0][ci]
        G_tr, G_te = z["G_tr"], z["G_te"]
        radii, chosen = z["radii"], z["chosen"]
        pca = PCA(n_components=2, random_state=0).fit(G_tr)
        A, B = pca.transform(G_tr), pca.transform(G_te)

        ax.scatter(A[:, 0], A[:, 1], s=16, color=t["grid"], zorder=2,
                   label="training rows")
        for j, r in enumerate(radii):
            pos = z[f"domain_pos_{j}"]
            c = head_color(t, j + 1)
            for p in A[pos]:
                ax.add_patch(Circle(p, r, facecolor=c, alpha=0.10, lw=0,
                                    zorder=1))
                ax.add_patch(Circle(p, r, facecolor="none", edgecolor=c,
                                    lw=0.8, alpha=0.55, zorder=3))
            ax.scatter(A[pos, 0], A[pos, 1], s=42, marker="s", color=c,
                       edgecolors=t["surface"], linewidths=0.8, zorder=5,
                       label=f"head {j + 1} domain (n={len(pos)})")

        fell = chosen == 0
        ax.scatter(B[fell, 0], B[fell, 1], s=34, marker="^", color=t["surface"],
                   edgecolors=t["primary"], linewidths=1.1, zorder=6,
                   label="test -> base (default)")
        for j in (np.unique(chosen[~fell]) if (~fell).any()
                  else np.array([], dtype=int)):
            m = chosen == j
            ax.scatter(B[m, 0], B[m, 1], s=44, marker="^", color=head_color(t, j),
                       edgecolors=t["surface"], linewidths=0.8, zorder=7,
                       label=f"test -> head {j}")
        ax.set_title(f.stem, fontsize=10, color=t["secondary"])
        ax.set_xlabel("PC1 of the standardised latent")
        if ci == 0:
            ax.set_ylabel("PC2")
            ax.legend(fontsize=7.5, loc="upper left")
        ax.set_aspect("equal", adjustable="datalim")

        for j, r in enumerate(radii):
            rows.append({"fold": f.stem, "head": j + 1, "radius": float(r),
                         "n_domain": int(len(z[f"domain_pos_{j}"])),
                         "n_test_routed": int((chosen == j + 1).sum())})
        rows.append({"fold": f.stem, "head": 0, "radius": np.nan,
                     "n_domain": int(len(G_tr)), "n_test_routed": int(fell.sum())})

    fig.suptitle("Where each specialist is trusted", x=0.008, ha="left",
                 fontsize=12, fontweight="semibold")
    fig.text(0.008, 0.925,
             f"circles are each head's own radius (p{radius_pct:g} of its "
             f"within-domain distances) around each of its training rows\n"
             f"the projection can only shrink distances: outside every circle "
             f"is genuinely outside every trust region, inside one is not proof "
             f"of eligibility",
             fontsize=9, color=t["muted"])
    vs.save(fig, out, "c4_latent_domains", pd.DataFrame(rows))


# ----------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/cascade")
    ap.add_argument("--out", default=None, help="default: <dir>/figures")
    ap.add_argument("--theme", default="light", choices=["light", "dark"])
    a = ap.parse_args()

    d = Path(a.dir)
    out = Path(a.out) if a.out else d / "figures"
    global _T
    t = _T = vs.apply(a.theme)

    cfg = json.loads((d / "config.json").read_text())
    tau = float(cfg["tau_days"])
    folds_df = pd.read_csv(d / "cascade_folds.csv")
    routing = pd.read_csv(d / "cascade_routing.csv")
    stages = pd.read_csv(d / "cascade_stages.csv")
    elig_path = d / "cascade_eligibility.csv"

    print(f"{routing.fold.nunique()} folds, {len(stages)} stages, "
          f"tau = {tau:.0f} d, radius = p{cfg['radius_pct']:g} of "
          f"{cfg['distance']} distances")

    if len(stages):
        fig_stage_funnel(stages, t, out)
    else:
        print("  no stages: the base model misclassified nothing to cascade on")
    if elig_path.exists():
        fig_trust_regions(pd.read_csv(elig_path), routing, t, out)
    else:
        print("  no eligibility table - skipping c2")
    fig_router_choice(routing, folds_df, t, out, tau)
    fig_latent_domains(d / "latent", t, out, cfg["radius_pct"])

    cov = float((routing.n_eligible > 0).mean())
    moved = float((~routing.fell_back_to_base).mean())
    dis = int((routing.chosen_head != routing.margin_head).sum())
    print(f"\ncoverage {cov:.0%} of test rows, {moved:.0%} routed off base, "
          f"{dis} rows where the two routers disagree")
    print(f"figures -> {out}")


if __name__ == "__main__":
    main()
