#!/usr/bin/env python
"""Histogram of the continuous target -- gestational age in days -- over the
whole dataset (all 135 records, NPTB + PTB, before any train/val/test split).

Reads the raw CSVs through `data_preprocess.load_raw`, so the row count, the
column-name alignment and the range checks are the same ones the training
pipeline uses. Nothing is refit and nothing is scaled: these are raw days.

Bins are one week wide and anchored so that tau = 259 d (37w0d, the preterm
threshold) falls on a bin edge rather than being sliced through the middle of
one -- the preterm/term boundary is then a real gap in the figure.

  python plot_ga_hist.py                      # single distribution, both themes
  python plot_ga_hist.py --by-cohort          # stacked NPTB vs PTB
  python plot_ga_hist.py --bin-days 3 --theme light
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import viz_style as vs
from data_preprocess import (
    DEFAULT_DATA_DIR,
    PRETERM_THRESHOLD_DAYS,
    TARGET_COLUMN,
    load_raw,
)


def week_edges(values, bin_days, anchor=PRETERM_THRESHOLD_DAYS):
    """Bin edges of width `bin_days`, anchored so `anchor` is always an edge and
    the range covers every observation."""
    lo, hi = float(values.min()), float(values.max())
    first = anchor - bin_days * np.ceil((anchor - lo) / bin_days)
    n = int(np.ceil((hi - first) / bin_days)) + 1
    return first + bin_days * np.arange(n + 1)


def label_bars(ax, counts, edges, color):
    """Direct value labels -- the relief rule: every figure carries them and a
    companion CSV, because the palette WARNs on contrast in light mode."""
    centers = 0.5 * (edges[:-1] + edges[1:])
    top = counts.max()
    for x, c in zip(centers, counts):
        if c:
            ax.text(x, c + top * 0.02, str(int(c)), ha="center", va="bottom",
                    fontsize=8.5, color=color)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--bin-days", type=float, default=7.0,
                    help="bin width in days (default: 7, one gestational week)")
    ap.add_argument("--by-cohort", action="store_true",
                    help="stack the bars by source file (NPTB vs PTB)")
    ap.add_argument("--theme", default="both",
                    choices=["light", "dark", "both"])
    ap.add_argument("--name", default=None, help="output stem")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()

    combined, origin = load_raw(a.data_dir)
    ga = combined[TARGET_COLUMN].to_numpy(dtype=float)
    is_ptb = (origin == "PTB").to_numpy()

    tau = PRETERM_THRESHOLD_DAYS
    edges = week_edges(ga, a.bin_days)
    counts, _ = np.histogram(ga, bins=edges)
    c_ptb, _ = np.histogram(ga[is_ptb], bins=edges)
    c_nptb, _ = np.histogram(ga[~is_ptb], bins=edges)

    n = ga.size
    n_preterm = int((ga < tau).sum())
    stem = a.name or ("ga_hist_by_cohort" if a.by_cohort else "ga_hist")
    themes = ["light", "dark"] if a.theme == "both" else [a.theme]

    # one row per bin: the table view that stands in for the figure
    hdr = ("bin_start_days,bin_end_days,bin_start_weeks,count,share,"
           "count_nptb,count_ptb\n")
    body = "".join(
        f"{e0:.0f},{e1:.0f},{e0 / 7:.1f},{k},{k / n:.4f},{kn},{kp}\n"
        for e0, e1, k, kn, kp in zip(edges[:-1], edges[1:], counts, c_nptb, c_ptb)
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{stem}.csv").write_text(hdr + body)

    for theme in themes:
        t = vs.apply(theme)
        suffix = "_dark" if theme == "dark" else ""
        fig, ax = plt.subplots(figsize=(8.4, 4.8))

        # the preterm side of tau, shaded in surface ink so it reads as a region
        # rather than as a fifth series
        ax.axvspan(edges[0], tau, color=t["grid"], alpha=0.55, zorder=0)

        if a.by_cohort:
            # 2px surface gap between stacked segments == an edge in surface ink
            ax.hist([ga[~is_ptb], ga[is_ptb]], bins=edges, stacked=True,
                    color=[t["series"][0], t["series"][1]],
                    edgecolor=t["surface"], linewidth=0.9, zorder=2,
                    label=["NPTB file", "PTB file"])
            ax.legend(fontsize=9, loc="upper left")
        else:
            ax.hist(ga, bins=edges, color=t["series"][0],
                    edgecolor=t["surface"], linewidth=0.9, zorder=2)

        ax.axvline(tau, color=t["primary"], lw=1.2, ls=":", zorder=4)
        label_bars(ax, counts, edges, t["secondary"])

        ax.set_xlabel("gestational age at delivery (days)")
        ax.set_ylabel("births")
        ax.set_xlim(edges[0] - 1, edges[-1] + 1)
        ax.margins(y=0.12)
        ax.autoscale_view()

        # placed after the y-limit is final, so the label tracks the axis top
        ax.text(tau - 1.5, ax.get_ylim()[1] * 0.97,
                f"tau = {tau} d (37w0d)", rotation=90, ha="right", va="top",
                fontsize=8.5, color=t["secondary"])

        # a second axis of the same measure in weeks -- a unit relabel of the
        # one x-scale, not a second scale
        wk = ax.secondary_xaxis("top", functions=(lambda d: d / 7,
                                                  lambda w: w * 7))
        wk.set_xlabel("completed weeks", fontsize=9, color=t["muted"])

        fig.tight_layout(rect=(0, 0, 1, 0.88))
        fig.text(0.008, 0.985, "Gestational age at delivery, whole dataset",
                 ha="left", va="top", fontsize=12, fontweight="semibold")
        fig.text(0.008, 0.935,
                 f"n = {n} births, {ga.min():.0f}-{ga.max():.0f} d; "
                 f"median {np.median(ga):.0f} d, mean {ga.mean():.1f} d "
                 f"(SD {ga.std(ddof=1):.1f}); "
                 f"{n_preterm} preterm ({n_preterm / n:.0%}) left of tau. "
                 f"Bins are {a.bin_days:.0f} d wide, anchored on tau.",
                 ha="left", va="top", fontsize=9, color=t["muted"])

        fig.savefig(out / f"{stem}{suffix}.png", bbox_inches="tight")
        fig.savefig(out / f"{stem}{suffix}.pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"  wrote {stem}{suffix}.png / .pdf -> {out}")
    print(f"  wrote {stem}.csv -> {out}")


if __name__ == "__main__":
    main()
