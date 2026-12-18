#!/usr/bin/env python
"""Per-row absolute error, preterm vs term, in each of the four disagree_heads
settings (frozen, trunk, lambda0, weightonly). One figure, one table.

Reads each setting's test_predictions.csv (every row is tested exactly once
over the 5 outer folds, so each setting has 135 rows: 43 preterm, 92 term) and
refits nothing.

Systems are the four that every setting writes per row:
  base          the mlp_8x2 the heads were grafted onto
  heads_avg     mean of the K heads
  heads_routed  the head the centroid router picks
  heads_oracle  the head closest to the truth -- uses y, so it is a ceiling,
                not a deployable system
The logit-score routers exist only in disagree_frozen, so they are left out to
keep the four panels comparable.

  python plot_disagree_mae_split.py --theme both
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import viz_style as vs

SETTINGS = [("frozen", "trunk frozen"),
            ("trunk", "trunk trainable"),
            ("lambda0", "ablation: no disagreement (lambda = 0)"),
            ("weightonly", "ablation: weight-only deltas")]
SYSTEMS = [("base", "base"), ("heads_avg", "heads avg"),
           ("heads_routed", "routed\n(centroid)"),
           ("heads_oracle", "oracle\n(uses truth)")]
GROUPS = [("preterm", 1), ("term", 0)]   # series slot per group


def abs_errors(p):
    """Long table: one row per (test row, system) with its absolute error."""
    y = p["y_true_days"].to_numpy(float)
    heads = p[sorted(c for c in p.columns
                     if c.startswith("pred_head") and c[9:-5].isdigit())]
    H = heads.to_numpy(float)
    rows = np.arange(len(p))
    pred = {
        "base": p["pred_base_days"].to_numpy(float),
        "heads_avg": p["pred_heads_avg_days"].to_numpy(float),
        "heads_routed": H[rows, p["routed_head"].to_numpy(int)],
        "heads_oracle": H[rows, p["winner_head"].to_numpy(int)],
    }
    out = []
    for s, v in pred.items():
        out.append(pd.DataFrame({"row_idx": p["row_idx"], "fold": p["fold"],
                                 "y_true_days": y, "system": s,
                                 "abs_err": np.abs(v - y)}))
    return pd.concat(out, ignore_index=True)


def load_all(root, tau):
    frames = []
    for key, _ in SETTINGS:
        f = root / f"disagree_{key}" / "test_predictions.csv"
        if not f.exists():
            print(f"  missing {f}, skipping that setting")
            continue
        p = pd.read_csv(f)
        assert p["row_idx"].is_unique, f"{f}: a row is tested twice"
        e = abs_errors(p)
        e["setting"] = key
        frames.append(e)
    E = pd.concat(frames, ignore_index=True)
    E["group"] = np.where(E["y_true_days"] < tau, "preterm", "term")
    return E


def summarise(E):
    g = E.groupby(["setting", "system", "group"])["abs_err"]
    S = g.agg(n="size", mae="mean", median="median", sd="std",
              q25=lambda x: x.quantile(0.25), q75=lambda x: x.quantile(0.75),
              p90=lambda x: x.quantile(0.90), max="max").reset_index()
    order = {k: i for i, (k, _) in enumerate(SETTINGS)}
    sorder = {k: i for i, (k, _) in enumerate(SYSTEMS)}
    return S.sort_values(["setting", "system", "group"],
                         key=lambda c: c.map(order) if c.name == "setting"
                         else c.map(sorder) if c.name == "system" else c)


def draw(E, S, t, out, name):
    present = [s for s in SETTINGS if s[0] in set(E["setting"])]
    f, axes = plt.subplots(2, 2, figsize=(12, 8.4), sharey=True)
    axes = axes.ravel()
    rng = np.random.default_rng(0)
    w = 0.34
    ymax = E["abs_err"].max()
    for ax, (key, label) in zip(axes, present):
        for gi, (grp, slot) in enumerate(GROUPS):
            col = t["series"][slot]
            off = (gi - 0.5) * (w + 0.06)
            for si, (sys_, _) in enumerate(SYSTEMS):
                v = E.loc[(E.setting == key) & (E.system == sys_)
                          & (E.group == grp), "abs_err"].to_numpy()
                x = si + off
                bp = ax.boxplot(v, positions=[x], widths=w, whis=(5, 95),
                                showfliers=False, patch_artist=True,
                                medianprops=dict(color=t["primary"], lw=1.4),
                                whiskerprops=dict(color=col, lw=1.2),
                                capprops=dict(color=col, lw=1.2),
                                boxprops=dict(facecolor=col, edgecolor=col,
                                              alpha=0.28, lw=1.2))
                ax.scatter(x + rng.uniform(-w * 0.32, w * 0.32, len(v)), v,
                           s=7, color=col, alpha=0.55, lw=0, zorder=3)
                m = v.mean()
                ax.scatter([x], [m], marker="D", s=28, color=col,
                           edgecolor=t["surface"], lw=0.8, zorder=5)
                ax.text(x, ymax * 1.03, f"{m:.1f}", ha="center", va="bottom",
                        fontsize=7.5, color=col, fontweight="semibold")
        ax.set_xticks(range(len(SYSTEMS)))
        ax.set_xticklabels([s[1] for s in SYSTEMS], fontsize=8.5)
        ax.set_title(label, fontsize=10.5)
        ax.set_ylim(0, ymax * 1.12)
        ax.grid(axis="x", visible=False)
    for ax in axes[len(present):]:
        ax.set_visible(False)
    for ax in axes[::2]:
        ax.set_ylabel("|prediction - true GA| (days)")
    handles = [plt.Line2D([], [], marker="s", ls="", ms=9,
                          color=t["series"][slot], alpha=0.7,
                          label=f"{grp} (n={int((E.group == grp).sum() / (len(SYSTEMS) * len(present)))})")
               for grp, slot in GROUPS]
    handles.append(plt.Line2D([], [], marker="D", ls="", ms=5,
                              color=t["secondary"], label="mean (value above)"))
    f.legend(handles=handles, loc="upper right", ncol=3, fontsize=8.5,
             bbox_to_anchor=(0.995, 0.955))
    f.tight_layout(rect=(0, 0, 1, 0.9))
    f.text(0.008, 0.985, "Absolute error by regime in each disagree-heads "
           "setting", ha="left", va="top", fontsize=12, fontweight="semibold")
    f.text(0.008, 0.945, "Each point is one test row (pooled over the 5 outer "
           "folds). Box = IQR, line = median, whiskers = 5th-95th pct. "
           "Numbers above are the group MAE.", ha="left", va="top",
           fontsize=9, color=t["muted"])
    vs.save(f, out, name, table=S)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--out", default="results/disagree_mae_split")
    ap.add_argument("--theme", default="light", choices=["light", "dark", "both"])
    ap.add_argument("--tau", type=float, default=259.0)
    a = ap.parse_args()

    E = load_all(Path(a.root), a.tau)
    S = summarise(E)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    E.to_csv(out / "abs_errors_long.csv", index=False)
    with pd.option_context("display.width", 140, "display.max_rows", 200):
        print(S.round(2).to_string(index=False))

    themes = ["light", "dark"] if a.theme == "both" else [a.theme]
    for theme in themes:
        t = vs.apply(theme)
        draw(E, S, t, out, "mae_split" + ("_dark" if theme == "dark" else ""))


if __name__ == "__main__":
    main()
