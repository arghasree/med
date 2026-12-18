#!/usr/bin/env python
"""w8-style pred-vs-true for named grid cells. Reads what cv_weighted.py wrote;
refits nothing, and needs nothing but numpy/matplotlib (no pandas).

  python plot_w8_cell.py --cells om1.5_R1.5_s3 om1.5_R1.5_s7 om1.5_R1.5_s14
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import viz_style as vs

NEUTRAL = "om1_R1_s3_neutral"


def label_for(cell):
    """Grid cells get their knobs spelled out; anything else keeps its name -
    results/cascade writes preds called base, routed and oracle."""
    if cell == NEUTRAL:
        return "plain MAE (omega=1, R=1)"
    try:
        om, R, s = cell.split("_")
        return f"omega = {om[2:]}, R = {R[1:]}, s = {s[1:]} d"
    except ValueError:
        return cell


def load(preds_dir, cell):
    files = sorted(preds_dir.glob(f"{cell}_f*.npz"))
    if not files:
        raise SystemExit(f"no prediction files for cell {cell!r} in {preds_dir}")
    yt = np.concatenate([np.load(f)["y_true"] for f in files])
    yp = np.concatenate([np.load(f)["y_pred"] for f in files])
    return yt, yp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/weighted")
    ap.add_argument("--cells", nargs="+", required=True)
    ap.add_argument("--no-neutral", action="store_true",
                    help="drop the plain-MAE reference panel")
    ap.add_argument("--name", default=None, help="output stem")
    ap.add_argument("--theme", default="light", choices=["light", "dark"])
    ap.add_argument("--out", default=None, help="default: <dir>/figures")
    a = ap.parse_args()

    d = Path(a.dir)
    out = Path(a.out) if a.out else d / "figures"
    t = vs.apply(a.theme)
    tau = float(json.loads((d / "config.json").read_text())["tau_days"])
    preds = d / "preds"

    cells = list(a.cells) if a.no_neutral else [NEUTRAL] + list(a.cells)
    name = a.name or ("w8_" + "_".join(a.cells) + "_pred_vs_true")

    data = [(c, *load(preds, c)) for c in cells]
    allv = np.concatenate([v for _, yt, yp in data for v in (yt, yp)])
    lim = [allv.min() - 4, allv.max() + 4]

    fig, axes = plt.subplots(1, len(data), figsize=(4.0 * len(data) + 0.8, 4.6),
                             sharex=True, sharey=True, squeeze=False)
    rows = []
    for ax, (cell, yt, yp) in zip(axes[0], data):
        pt = yt < tau
        mae_pt = np.abs(yp[pt] - yt[pt]).mean()
        mae_tm = np.abs(yp[~pt] - yt[~pt]).mean()
        # missed preterm: true preterm predicted at or above tau (lower right)
        missed = int((pt & (yp >= tau)).sum())
        rows.append((cell, mae_pt, mae_tm, missed, int(pt.sum())))

        ax.plot(lim, lim, "--", color=t["muted"], lw=1.2, zorder=1)
        ax.axvline(tau, color=t["primary"], lw=1.0, ls=":", zorder=1)
        ax.axhline(tau, color=t["primary"], lw=1.0, ls=":", zorder=1)
        ax.scatter(yt[~pt], yp[~pt], s=30, color=t["series"][0], alpha=0.75,
                   edgecolors=t["surface"], linewidths=0.8, zorder=3, label="term")
        ax.scatter(yt[pt], yp[pt], s=34, color=t["series"][1], alpha=0.9,
                   edgecolors=t["surface"], linewidths=0.8, zorder=4, label="preterm")
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_title(label_for(cell), fontsize=10, color=t["secondary"])
        ax.set_xlabel("true GA (days)")
        ax.text(0.03, 0.03,
                f"preterm MAE {mae_pt:.1f} d\nterm MAE {mae_tm:.1f} d\n"
                f"missed preterm {missed}/{int(pt.sum())}",
                transform=ax.transAxes, fontsize=8.5, va="bottom",
                color=t["secondary"])
    axes[0][0].set_ylabel("predicted GA (days)")
    axes[0][0].legend(fontsize=9, loc="upper left")

    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.text(0.008, 0.975, "Predictions against truth, pooled over the 5 folds",
             ha="left", va="top", fontsize=12, fontweight="semibold")
    fig.text(0.008, 0.925, f"dotted lines are tau = {tau:.0f} d: the lower-right "
                           f"quadrant is missed preterm births, the ones the "
                           f"asymmetry is meant to move",
             ha="left", va="top", fontsize=9, color=t["muted"])

    hdr = "cell,mae_preterm,mae_term,missed_preterm,n_preterm\n"
    body = "".join(f"{c},{p:.4f},{m:.4f},{k},{n}\n" for c, p, m, k, n in rows)
    (out).mkdir(parents=True, exist_ok=True)
    (out / f"{name}.csv").write_text(hdr + body)
    fig.savefig(out / f"{name}.png", bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {name}.png / .pdf / .csv -> {out}")


if __name__ == "__main__":
    main()
