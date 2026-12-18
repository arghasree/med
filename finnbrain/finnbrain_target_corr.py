#!/usr/bin/env python
"""
Per-variable correlation with the target (RVKOT_YHD, gestational age) for the
week-14, week-24 and week-34 datasets, with one figure per variable.

Dataset for week W = background variables (per5, per19_8, ABMI, smoking one-hot)
+ every item of the GW<W> questionnaire (same definition as finnbrain_eda_week14.py).

Rows: women who answered the GW<W> questionnaire (>= 50% of its items), were
still pregnant at week W (GA > W), and are NOT in the lock-box test split used
by finnbrain_xgb.py (test women are never looked at).

Per variable: n, Spearman rho + p, Pearson r + p, Benjamini-Hochberg q (Spearman).
Plot per variable: GA by response level (<= 10 distinct values: box + mean) or
scatter + least-squares line (continuous).

    python finnbrain_target_corr.py --weeks 14 24 34 [--min-ga 32]

Outputs: results_corr/week<W>[_ga32plus]/
    correlation_with_target.csv, figures/correlation_ranked.png,
    per_variable/<rank>_<feature>.png
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from finnbrain_xgb import (PRETERM_WEEKS, TARGET, WAVE_ANSWERED_MIN,  # noqa: E402
                           baseline_features, load)
import viz_style as vs                                                 # noqa: E402
import matplotlib.pyplot as plt                                        # noqa: E402

MAX_LEVELS = 10      # <= this many distinct values -> treat as ordinal/categorical
MIN_N = 30


def safe(name):
    return re.sub(r"[^A-Za-z0-9_.=-]+", "_", name)


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    q = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(q, 1)
    return out


def correlate(X, y):
    rows = []
    for c in X.columns:
        d = pd.concat([X[c], y], axis=1).dropna()
        n, k = len(d), d[c].nunique()
        r = dict(feature=c, n=n, n_unique=k, spearman=np.nan, spearman_p=np.nan,
                 pearson=np.nan, pearson_p=np.nan)
        if n >= MIN_N and k > 1:
            r["spearman"], r["spearman_p"] = stats.spearmanr(d[c], d[TARGET])
            r["pearson"], r["pearson_p"] = stats.pearsonr(d[c], d[TARGET])
        rows.append(r)
    tab = pd.DataFrame(rows)
    ok = tab.spearman_p.notna()
    tab["spearman_q_bh"] = np.nan
    tab.loc[ok, "spearman_q_bh"] = bh(tab.loc[ok, "spearman_p"])
    tab = tab.reindex(tab.spearman.abs().sort_values(ascending=False, na_position="last").index)
    tab.insert(0, "rank", np.arange(1, len(tab) + 1))
    return tab


def fmt_p(p):
    return "n/a" if pd.isna(p) else (f"{p:.1e}" if p < 1e-3 else f"{p:.3f}")


def plot_variable(x, y, row, week, cohort, fig_dir, t):
    d = pd.concat([x, y], axis=1).dropna()
    c = x.name
    fig, ax = plt.subplots(figsize=(6, 4.2))
    if row.n_unique <= MAX_LEVELS:
        levels = np.sort(d[c].unique())
        groups = [d.loc[d[c] == v, TARGET].to_numpy() for v in levels]
        bp = ax.boxplot(groups, positions=range(len(levels)), widths=0.5, patch_artist=True,
                        showfliers=True, medianprops=dict(color=t["primary"], lw=1.2),
                        flierprops=dict(marker="o", ms=2.5, mfc=t["muted"], mec="none", alpha=0.5),
                        whiskerprops=dict(color=t["secondary"], lw=0.8),
                        capprops=dict(color=t["secondary"], lw=0.8),
                        boxprops=dict(edgecolor=t["secondary"], lw=0.8))
        for b in bp["boxes"]:
            b.set_facecolor(vs.SEQ_BLUE[0])
        means = [g.mean() for g in groups]
        ax.plot(range(len(levels)), means, "o-", color=t["series"][0], ms=6, lw=1.5,
                label="mean GA", markeredgecolor=t["surface"], markeredgewidth=1.5)
        ax.set_xticks(range(len(levels)), [f"{v:g}\nn={len(g)}" for v, g in zip(levels, groups)],
                      fontsize=7.5)
        ax.legend(fontsize=7.5, loc="lower right")
        ax.grid(axis="x", visible=False)
        table = pd.DataFrame({"level": levels, "n": [len(g) for g in groups],
                              "mean_ga": means, "median_ga": [np.median(g) for g in groups]})
    else:
        ax.scatter(d[c], d[TARGET], s=9, alpha=0.35, color=t["series"][0], linewidths=0)
        b, a = np.polyfit(d[c], d[TARGET], 1)
        xs = np.linspace(d[c].min(), d[c].max(), 50)
        ax.plot(xs, a + b * xs, color=t["series"][1], lw=2, label=f"linear fit (slope {b:+.3f})")
        ax.legend(fontsize=7.5, loc="lower right")
        table = d.rename(columns={TARGET: "ga"})
    ax.axhline(PRETERM_WEEKS, color=t["muted"], lw=0.8, ls="--")
    ax.text(ax.get_xlim()[0], PRETERM_WEEKS, " 37 wk (preterm cut-off)", fontsize=7,
            color=t["secondary"], va="bottom")
    ax.set_xlabel(c)
    ax.set_ylabel("gestational age at birth (weeks)")
    ax.set_title(f"Week {week}{cohort}: {c}\n"
                 f"Spearman rho = {row.spearman:+.3f} (p = {fmt_p(row.spearman_p)}, "
                 f"BH q = {fmt_p(row.spearman_q_bh)}), Pearson r = {row.pearson:+.3f}, "
                 f"n = {row.n}", fontsize=9)
    vs.save(fig, fig_dir, f"{int(row['rank']):03d}_{safe(c)}", table)


def plot_ranked(tab, week, cohort, fig_dir, t):
    s = tab.dropna(subset=["spearman"]).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.16 * len(s) + 1.6))
    colors = [t["series"][0] if v < 0 else t["series"][7] for v in s.spearman]
    ax.barh(range(len(s)), s.spearman, color=colors, height=0.72)
    ax.set_yticks(range(len(s)),
                  [f"{f}{' *' if q < 0.05 else ''}" for f, q in zip(s.feature, s.spearman_q_bh)],
                  fontsize=6)
    ax.set_ylim(-0.7, len(s) - 0.3)
    ax.axvline(0, color=t["muted"], lw=0.8)
    for i, v in enumerate(s.spearman):
        ax.text(v + (0.002 if v >= 0 else -0.002), i, f"{v:+.3f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=5.5, color=t["secondary"])
    lim = max(0.05, 1.3 * s.spearman.abs().max())
    ax.set_xlim(-lim, lim)
    ax.set_xlabel(f"Spearman correlation with {TARGET} (gestational age)")
    ax.set_title(f"Week {week}{cohort}: all {len(s)} variables vs gestational age\n"
                 "blue = higher value, shorter pregnancy; red = longer; * = BH q < 0.05",
                 fontsize=10)
    ax.grid(axis="y", visible=False)
    vs.save(fig, fig_dir, "correlation_ranked", s.iloc[::-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(HERE.parent / "data" / "FinnBrain_data"))
    ap.add_argument("--out-root", default=str(HERE / "results_corr"))
    ap.add_argument("--weeks", type=int, nargs="+", default=[14, 24, 34])
    ap.add_argument("--min-ga", type=float, default=None)
    ap.add_argument("--groups", nargs="+", default=["all", "preterm", "term"],
                    choices=["all", "preterm", "term"],
                    help="all women, preterm only (GA < 37) and/or term only (GA >= 37)")
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t = vs.apply("light")

    other, waves = load(a.data_dir)
    y_all = other[TARGET]
    base = baseline_features(other, include_uncertain=False)
    pre_all = (y_all < PRETERM_WEEKS).astype(int)
    _, test_ids = train_test_split(other.index.to_numpy(), test_size=a.test_size,
                                   stratify=pre_all, random_state=a.seed)
    not_test = ~other.index.isin(test_ids)
    cohort = "" if a.min_ga is None else f" (GA >= {a.min_ga:g} wk)"
    ga_ok = np.ones(len(y_all), bool) if a.min_ga is None else (y_all >= a.min_ga).to_numpy()

    group_mask = {"all": np.ones(len(y_all), bool),
                  "preterm": (y_all < PRETERM_WEEKS).to_numpy(),
                  "term": (y_all >= PRETERM_WEEKS).to_numpy()}
    group_label = {"all": "", "preterm": ", preterm only (<37 wk)", "term": ", term only (>=37 wk)"}

    for w in a.weeks:
        W = waves[f"GW{w}"]
        X = pd.concat([base, W], axis=1)
        answered = W.notna().mean(1) >= WAVE_ANSWERED_MIN
        for g in a.groups:
            rows = answered & not_test & (y_all > w) & ga_ok & group_mask[g]
            Xd, yd = X[rows], y_all[rows]
            name = f"week{w}" + ("" if g == "all" else f"_{g}") \
                + ("" if a.min_ga is None else f"_ga{a.min_ga:g}plus")
            out = Path(a.out_root) / name
            fig_dir, var_dir = out / "figures", out / "figures" / "per_variable"
            print(f"\n=== week {w}, {g}: {int(rows.sum())} women "
                  f"({int((yd < PRETERM_WEEKS).sum())} preterm), {X.shape[1]} variables -> {out}")
            tab = correlate(Xd, yd)
            out.mkdir(parents=True, exist_ok=True)
            tab.to_csv(out / "correlation_with_target.csv", index=False)
            lab = cohort + group_label[g]
            plot_ranked(tab, w, lab, fig_dir, t)
            for _, r in tab.iterrows():
                if pd.notna(r.spearman):
                    plot_variable(Xd[r.feature], yd, r, w, lab, var_dir, t)
            print(tab.head(15).round(4).to_string(index=False))
            print(f"variables with BH q < 0.05: {int((tab.spearman_q_bh < 0.05).sum())}; "
                  f"skipped (n < {MIN_N} or constant): {int(tab.spearman.isna().sum())}")

if __name__ == "__main__":
    main()
