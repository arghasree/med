#!/usr/bin/env python
"""Head-width sweep figures (run_head_width_joint.sh /
run_head_width_router.sh). Reads what joint_heads.py /
binary_router.py wrote with --head-hidden H and refits nothing. Runs nothing,
submits nothing.

  hw_joint    (--kind joint)  test MAE against head width for the jointly
              trained gate + heads: soft / hard / oracle panels, one line per
              variant (gate_only, joint_warm, joint_cold) plus the WTA heads +
              logit_scores_x post-hoc router
  hw_router   (--kind router) test MAE against head width for the pairwise
              router: sequential tournament / round robin panels, one line per
              router variant (A-D), plus a panel of the references on the same
              heads (logistic router, best fixed head, heads' mean, oracle)

Head width is read from each run's config.json (head_hidden), so --dirs can
be in any order. H = 0 is the affine head of every earlier run and is drawn
as the leftmost point, labelled "affine". The base model does not depend on
H; it is the dashed line.

  python plots_head_width.py --kind joint --dirs results/head_width/joint_h* \
      --out results/head_width/figures
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import viz_style as vs

# kind -> [(panel title, [(system, label), ...])], at most 4 series a panel
PANELS = {
    "joint": [
        ("soft  (sum w p)", [("wta_routed_logit_scores_x", "WTA + logit_x"),
                             ("gate_only_soft", "gate_only"),
                             ("joint_warm_soft", "joint_warm"),
                             ("joint_cold_soft", "joint_cold")]),
        ("hard  (top-1 head)", [("wta_routed_logit_scores_x", "WTA + logit_x"),
                                ("gate_only_hard", "gate_only"),
                                ("joint_warm_hard", "joint_warm"),
                                ("joint_cold_hard", "joint_cold")]),
        ("oracle  (ceiling, needs y)", [("wta_oracle", "WTA heads"),
                                        ("gate_only_oracle", "gate_only"),
                                        ("joint_warm_oracle", "joint_warm"),
                                        ("joint_cold_oracle", "joint_cold")]),
    ],
    "router": [
        ("sequential tournament", [(f"router_{v}_tournament", lab) for v, lab in
                                   (("A", "A hard"), ("B", "B hard+emb"),
                                    ("C", "C soft"), ("D", "D soft+emb"))]),
        ("round robin", [(f"router_{v}_roundrobin", lab) for v, lab in
                         (("A", "A hard"), ("B", "B hard+emb"),
                          ("C", "C soft"), ("D", "D soft+emb"))]),
        ("references, same heads", [("wta_routed_logit_scores_x",
                                     "logit_x router"),
                                    ("best_fixed_head", "best fixed head"),
                                    ("wta_heads_avg", "heads' mean"),
                                    ("wta_oracle", "oracle (ceiling)")]),
    ],
}
TITLE = {"joint": "Jointly trained gate + heads: test MAE against head width",
         "router": "Pairwise router: test MAE against head width"}


def load(dirs):
    rows = []
    for d in dirs:
        s, c = d / "systems.csv", d / "config.json"
        if not (s.exists() and c.exists()):
            print(f"  skipped {d}: no systems.csv / config.json")
            continue
        cfg = json.loads(c.read_text())
        g = pd.read_csv(s).groupby("system")["mae"].agg(["mean", "std"])
        for nm, r in g.iterrows():
            rows.append({"head_hidden": int(cfg.get("head_hidden", 0)),
                         "system": nm, "mae_mean": r["mean"],
                         "mae_sd": r["std"], "dir": str(d)})
    return pd.DataFrame(rows), cfg


def sub(kind, cfg):
    if kind == "joint":
        head = (f"mix = {cfg.get('mix', '?')}, gate on "
                f"{cfg.get('gate_input', '?')}, beta = "
                f"{cfg.get('balance', float('nan')):g}")
    else:
        head = (f"T = {cfg.get('temperature', float('nan')):g} d, router MLP "
                f"{cfg.get('router_hidden', '?')}x{cfg.get('router_depth', '?')}"
                f", select {cfg.get('select', '?')}")
    return (f"Trunk mlp_{cfg.get('width', '?')}x{cfg.get('depth', '?')} "
            f"frozen, K = {cfg.get('heads', '?')}, {head}.  Mean over folds, "
            "band = ± sd; dashed = base model.")


def plot(tb, cfg, kind, t, out):
    Hs = sorted(tb["head_hidden"].unique())
    x = np.arange(len(Hs))
    xl = ["affine" if h == 0 else str(h) for h in Hs]
    base = tb[tb["system"] == "base"]["mae_mean"]
    base = float(base.mean()) if len(base) else np.nan
    panels = PANELS[kind]
    fig_, axes = plt.subplots(1, len(panels),
                              figsize=(3.9 * len(panels) + 0.6, 4.0),
                              sharey=True, squeeze=False)
    for ax, (title, series) in zip(axes[0], panels):
        for i, (nm, lab) in enumerate(series):
            g = tb[tb["system"] == nm].set_index("head_hidden").reindex(Hs)
            if g["mae_mean"].isna().all():
                continue
            col = t["series"][i]
            m, sd = g["mae_mean"].to_numpy(), g["mae_sd"].to_numpy()
            ax.fill_between(x, m - sd, m + sd, color=col, alpha=0.12, lw=0)
            ax.plot(x, m, color=col, lw=1.6, marker="o", ms=4.5, label=lab)
            j = np.nanargmin(m)
            ax.text(x[j], m[j], f"{m[j]:.1f}", fontsize=7.5, ha="center",
                    va="top", color=col)
        if np.isfinite(base):
            ax.axhline(base, color=t["secondary"], lw=1, ls="--")
        ax.set_title(title, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(xl)
        ax.set_xlabel("head hidden width")
        ax.legend(fontsize=7.5, loc="upper right")
    axes[0, 0].set_ylabel("test MAE (days)")
    fig_.tight_layout(rect=(0, 0, 1, 0.86))
    fig_.text(0.008, 0.99, TITLE[kind], ha="left", va="top", fontsize=12,
              fontweight="semibold")
    fig_.text(0.008, 0.935, sub(kind, cfg), ha="left", va="top", fontsize=8.8,
              color=t["muted"], wrap=True)
    keep = {nm for _, s in panels for nm, _ in s} | {"base"}
    vs.save(fig_, out, f"hw_{kind}",
            tb[tb["system"].isin(keep)].sort_values(["system", "head_hidden"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", required=True, choices=sorted(PANELS))
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--theme", default="light",
                    choices=["light", "dark", "both"])
    a = ap.parse_args()

    tb, cfg = load([Path(d) for d in a.dirs])
    if tb.empty:
        raise SystemExit("no results to plot")
    for theme in (["light", "dark"] if a.theme == "both" else [a.theme]):
        t = vs.apply(theme)
        out = Path(a.out) / ("figures_dark" if theme == "dark" else "")
        print(f"[{theme}] -> {out}")
        plot(tb, cfg, a.kind, t, out)


if __name__ == "__main__":
    main()
