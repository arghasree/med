#!/usr/bin/env python
"""The logistic router that routes on the K head scores (`logit_scores`), and
where its loss comes from, split preterm vs term. One figure, three panels:

  a  per-row |error| for base, heads routed by the router, and the oracle
  b  the loss breakup. For every row
         |routed - y| = |oracle - y|  +  (|routed - y| - |oracle - y|)
     The first term is what the heads cannot do even with the right route;
     the second is the routing penalty, non-zero only on misrouted rows.
     Averaged over a group this splits that group's MAE exactly in two.
  c  routed head vs winning head, counts as preterm | term

Reads test_predictions.csv only; refits nothing. Only disagree_frozen carries
the logit routers -- the other three settings predate them.

The routed-constants control (16.3 d in systems_summary.csv) cannot be drawn
per row: its per-head constants come from the training winners, which the run
did not save.

  python plot_logit_router_breakup.py --theme both
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import viz_style as vs

GROUPS = [("preterm", 1), ("term", 0)]   # series slot per group, as mae_split


def head_matrix(p):
    cols = sorted((c for c in p.columns
                   if c.startswith("pred_head") and c[9:-5].isdigit()),
                  key=lambda c: int(c[9:-5]))
    return p[cols].to_numpy(float)


def per_row(p, router, tau):
    col = f"routed_head_{router}"
    if col not in p.columns:
        raise SystemExit(f"{col} not in test_predictions.csv -- this setting "
                         "was run before the logit routers existed")
    y = p["y_true_days"].to_numpy(float)
    H = head_matrix(p)
    rows = np.arange(len(p))
    r, w = p[col].to_numpy(int), p["winner_head"].to_numpy(int)
    e_or = np.abs(H[rows, w] - y)
    e_rt = np.abs(H[rows, r] - y)
    return pd.DataFrame({
        "row_idx": p["row_idx"], "fold": p["fold"], "y_true_days": y,
        "group": np.where(y < tau, "preterm", "term"),
        "routed_head": r, "winner_head": w, "correct_route": r == w,
        "err_base": np.abs(p["pred_base_days"].to_numpy(float) - y),
        "err_routed": e_rt, "err_oracle": e_or,
        "routing_penalty": e_rt - e_or}), H


def breakup(R):
    out = []
    for grp, g in list(R.groupby("group")) + [("all", R)]:
        out.append({"group": grp, "n": len(g),
                    "route_acc": g["correct_route"].mean(),
                    "n_misrouted": int((~g["correct_route"]).sum()),
                    "mae_base": g["err_base"].mean(),
                    "mae_routed": g["err_routed"].mean(),
                    "mae_oracle": g["err_oracle"].mean(),
                    "routing_penalty": g["routing_penalty"].mean(),
                    "penalty_per_misrouted_row":
                        g.loc[~g["correct_route"], "routing_penalty"].mean()})
    B = pd.DataFrame(out)
    assert np.allclose(B["mae_oracle"] + B["routing_penalty"], B["mae_routed"])
    return B


def draw(R, B, H, t, out, name, router):
    f, (a1, a2, a3) = plt.subplots(
        1, 3, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    rng = np.random.default_rng(0)
    K = H.shape[1]

    # ---- a: error distributions
    systems = [("err_base", "base"), ("err_routed", f"heads routed\n({router})"),
               ("err_oracle", "oracle\n(uses truth)")]
    w = 0.34
    ymax = R[[s for s, _ in systems]].to_numpy().max()
    for gi, (grp, slot) in enumerate(GROUPS):
        col = t["series"][slot]
        off = (gi - 0.5) * (w + 0.06)
        for si, (s, _) in enumerate(systems):
            v = R.loc[R.group == grp, s].to_numpy()
            x = si + off
            a1.boxplot(v, positions=[x], widths=w, whis=(5, 95),
                       showfliers=False, patch_artist=True,
                       medianprops=dict(color=t["primary"], lw=1.4),
                       whiskerprops=dict(color=col, lw=1.2),
                       capprops=dict(color=col, lw=1.2),
                       boxprops=dict(facecolor=col, edgecolor=col, alpha=0.28,
                                     lw=1.2))
            a1.scatter(x + rng.uniform(-w * 0.32, w * 0.32, len(v)), v, s=7,
                       color=col, alpha=0.55, lw=0, zorder=3)
            a1.scatter([x], [v.mean()], marker="D", s=28, color=col,
                       edgecolor=t["surface"], lw=0.8, zorder=5)
            a1.text(x, ymax * 1.03, f"{v.mean():.1f}", ha="center",
                    va="bottom", fontsize=7.5, color=col, fontweight="semibold")
    a1.set_xticks(range(len(systems)))
    a1.set_xticklabels([s[1] for s in systems], fontsize=8.5)
    a1.set_ylim(0, ymax * 1.12)
    a1.set_ylabel("|prediction - true GA| (days)")
    a1.grid(axis="x", visible=False)
    a1.set_title("a  Error by regime", fontsize=10.5)

    # ---- b: loss breakup, oracle part + routing penalty
    labels = ["preterm", "term", "all"]
    Bi = B.set_index("group").loc[labels]
    cols = [t["series"][1], t["series"][0], t["secondary"]]
    y_ = np.arange(len(labels))[::-1]
    a2.barh(y_, Bi["mae_oracle"], color=cols, height=0.55, zorder=2)
    a2.barh(y_, Bi["routing_penalty"], left=Bi["mae_oracle"], color=cols,
            alpha=0.35, height=0.55, hatch="///", edgecolor=t["surface"],
            zorder=2)
    for yy, (g, r) in zip(y_, Bi.iterrows()):
        a2.text(r["mae_oracle"] / 2, yy, f"{r['mae_oracle']:.1f}",
                ha="center", va="center", fontsize=8.5, color=t["surface"],
                fontweight="semibold", zorder=4)
        a2.text(r["mae_oracle"] + r["routing_penalty"] / 2, yy,
                f"+{r['routing_penalty']:.1f}", ha="center", va="center",
                fontsize=8.5, color=t["primary"], zorder=4)
        a2.text(r["mae_routed"] + 0.4, yy,
                f"= {r['mae_routed']:.1f}\nroute acc {r['route_acc']:.0%} "
                f"(n={int(r['n'])})", ha="left", va="center", fontsize=8,
                color=t["secondary"])
        a2.plot([r["mae_base"]] * 2, [yy - 0.34, yy + 0.34],
                color=t["primary"], lw=1.3, ls=":", zorder=5)
    a2.set_yticks(y_)
    a2.set_yticklabels(labels)
    a2.set_xlim(0, max(Bi["mae_routed"].max(), Bi["mae_base"].max()) * 1.55)
    a2.set_xlabel("MAE (days)")
    a2.grid(axis="y", visible=False)
    a2.legend(handles=[
        plt.Rectangle((0, 0), 1, 1, color=t["muted"], label="oracle error"),
        plt.Rectangle((0, 0), 1, 1, facecolor=t["muted"], alpha=0.35,
                      hatch="///", edgecolor=t["surface"],
                      label="routing penalty"),
        plt.Line2D([], [], color=t["primary"], ls=":", label="base MAE")],
        fontsize=8, loc="lower right")
    a2.set_title("b  Loss breakup: routed = oracle + penalty", fontsize=10.5)

    # ---- c: routed vs winner, preterm | term counts
    C = {g: np.zeros((K, K), int) for g, _ in GROUPS}
    for g, _ in GROUPS:
        s = R[R.group == g]
        np.add.at(C[g], (s["winner_head"], s["routed_head"]), 1)
    tot = C["preterm"] + C["term"]
    a3.imshow(tot, cmap=vs.CMAP_SEQ, vmin=0, aspect="auto")
    for i in range(K):
        for j in range(K):
            if tot[i, j] == 0:
                continue
            dark = tot[i, j] > tot.max() * 0.55
            a3.text(j, i, f"{C['preterm'][i, j]} | {C['term'][i, j]}",
                    ha="center", va="center", fontsize=8.5,
                    color="#ffffff" if dark else "#0b0b0b")
            if i == j:
                a3.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False,
                                           ec=t["primary"], lw=1.2))
    hm = H.mean(axis=0)
    tick = [f"h{k}\n~{hm[k]:.0f} d" for k in range(K)]
    a3.set_xticks(range(K)); a3.set_xticklabels(tick, fontsize=8)
    a3.set_yticks(range(K)); a3.set_yticklabels(tick, fontsize=8)
    a3.set_xlabel("head the router picked")
    a3.set_ylabel("winning head (closest to truth)")
    a3.grid(False)
    a3.set_title("c  Routed vs winning head (preterm | term)", fontsize=10.5)

    handles = [plt.Line2D([], [], marker="s", ls="", ms=9, alpha=0.7,
                          color=t["series"][slot],
                          label=f"{g} (n={int((R.group == g).sum())})")
               for g, slot in GROUPS]
    f.legend(handles=handles, loc="upper right", ncol=2, fontsize=8.5,
             bbox_to_anchor=(0.995, 0.965))
    f.tight_layout(rect=(0, 0, 1, 0.88))
    f.text(0.008, 0.985, f"Logistic router on the head scores ({router}), "
           "trunk frozen", ha="left", va="top", fontsize=12,
           fontweight="semibold")
    f.text(0.008, 0.935, "Each point is one test row, pooled over the 5 outer "
           "folds. In b, the hatched part is what picking the wrong head "
           "costs; the solid part remains even with a perfect router. "
           "Diagonal in c = correct route.", ha="left", va="top", fontsize=9,
           color=t["muted"])
    vs.save(f, out, name, table=B)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/disagree_frozen")
    ap.add_argument("--router", default="logit_scores",
                    choices=["logit_scores", "logit_scores_x", "centroid"])
    ap.add_argument("--out", default="results/disagree_mae_split")
    ap.add_argument("--theme", default="light", choices=["light", "dark", "both"])
    ap.add_argument("--tau", type=float, default=259.0)
    a = ap.parse_args()

    p = pd.read_csv(Path(a.dir) / "test_predictions.csv")
    assert p["row_idx"].is_unique, "a row is tested twice"
    R, H = per_row(p, a.router, a.tau)
    B = breakup(R)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R.to_csv(out / f"router_{a.router}_rows.csv", index=False)
    print(B.round(2).to_string(index=False))

    for theme in (["light", "dark"] if a.theme == "both" else [a.theme]):
        t = vs.apply(theme)
        draw(R, B, H, t, out, f"router_{a.router}_breakup"
             + ("_dark" if theme == "dark" else ""), a.router)


if __name__ == "__main__":
    main()
