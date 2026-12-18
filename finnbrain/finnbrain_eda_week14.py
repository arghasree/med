#!/usr/bin/env python
"""
FinnBrain week-14 dataset: missingness, correlation and PCA.

Features = background variables known by week 14 (per5, per19_8, ABMI, smoking
one-hot) + every item of the GW14 questionnaire.  Target = RVKOT_YHD.

Rows
----
* Missingness: all 3,691 women, and separately the women who answered the
  week-14 questionnaire (>= 50% of its items), i.e. the week-14 model's cohort.
* Correlation and PCA: the week-14 cohort, development rows only.  The lock-box
  test women (same split as finnbrain_xgb.py) are never looked at.

Outputs: results_eda/week14/  (CSV tables + figures/*.png|pdf|csv)

    python finnbrain_eda_week14.py --data-dir ../data/FinnBrain_data

Optional --min-ga W keeps only women with gestational age >= W (term births all
kept; preterm restricted to W..<37, e.g. --min-ga 32 = moderate/late preterm).
The lock-box split is still drawn on the full cohort, so the held-out test
women are identical to the unfiltered run; the GA filter is applied afterwards.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from finnbrain_xgb import (MAX_MISSING_TRAIN, PRETERM_WEEKS, TARGET,  # noqa: E402
                           WAVE_ANSWERED_MIN, baseline_features, load)
from finnbrain_logreg_week14 import SCALES, scale_scores                # noqa: E402
import viz_style as vs                                                 # noqa: E402
import matplotlib.pyplot as plt                                        # noqa: E402
from matplotlib.colors import LinearSegmentedColormap                  # noqa: E402

# diverging blue <-> gray <-> red (two poles, neutral midpoint)
COHORT = ""
PRE_LABEL = ""   # appended to figure titles when a GA filter is active

CMAP_DIV = LinearSegmentedColormap.from_list(
    "div", ["#0d366b", "#3987e5", "#cde2fb", "#f0efec", "#f8c9c4", "#e34948", "#8f1f1f"])


def instrument(col):
    if col == TARGET:
        return "target"
    if col.startswith("tupakointi"):
        return "smoking"
    m = re.match(r"[A-Za-z]+", col)
    return m.group(0) if m else col


# --------------------------------------------------------------------------
# 1. Missingness
# --------------------------------------------------------------------------

def missingness(X_all, answered, out, fig_dir, t):
    Xa = X_all[answered]
    tab = pd.DataFrame({
        "feature": X_all.columns,
        "instrument": [instrument(c) for c in X_all.columns],
        "n_missing_all": X_all.isna().sum().to_numpy(),
        "pct_missing_all": (100 * X_all.isna().mean()).round(2).to_numpy(),
        "n_missing_answerers": Xa.isna().sum().to_numpy(),
        "pct_missing_answerers": (100 * Xa.isna().mean()).round(2).to_numpy(),
    })
    tab["over_50pct_answerers"] = tab.pct_missing_answerers > 100 * MAX_MISSING_TRAIN
    tab = tab.sort_values("pct_missing_answerers", ascending=False)
    tab.to_csv(out / "missing_per_feature.csv", index=False)

    # per woman: how many week-14 features are missing
    per_woman = X_all.isna().sum(1)
    pw = per_woman.value_counts().sort_index().rename_axis("n_features_missing") \
                  .reset_index(name="n_women")
    pw.to_csv(out / "missing_per_woman.csv", index=False)

    # figure: % missing per feature (answerers), sorted
    s = tab.sort_values("pct_missing_answerers")
    fig, ax = plt.subplots(figsize=(7.5, 0.13 * len(s) + 1.5))
    ax.barh(range(len(s)), s.pct_missing_answerers, color=t["series"][0], height=0.75)
    ax.set_yticks(range(len(s)), s.feature, fontsize=5.5)
    ax.set_ylim(-0.7, len(s) - 0.3)
    ax.axvline(100 * MAX_MISSING_TRAIN, color=t["muted"], lw=0.8, ls="--")
    ax.text(100 * MAX_MISSING_TRAIN, len(s) - 0.5, " 50% drop rule", fontsize=7,
            color=t["secondary"], va="top")
    for i, v in enumerate(s.pct_missing_answerers):
        if v >= 5:
            ax.text(v + 0.3, i, f"{v:.0f}%", va="center", fontsize=5.5, color=t["secondary"])
    ax.set_xlabel("% missing among women who answered the week-14 questionnaire")
    ax.set_title(f"Week 14{COHORT}: missing values per feature (n = {int(answered.sum())} women)")
    ax.grid(axis="y", visible=False)
    vs.save(fig, fig_dir, "missing_per_feature", tab)
    return tab, pw


# --------------------------------------------------------------------------
# 2. Correlation
# --------------------------------------------------------------------------

def correlation(D, out, fig_dir, t):
    """Spearman (items are ordinal), pairwise-complete rows."""
    cols = [TARGET] + [c for c in D.columns if c != TARGET]
    C = D[cols].corr(method="spearman", min_periods=30)
    C.to_csv(out / "correlation_spearman.csv")

    n = len(cols)
    side = min(17, 3 + 0.12 * n)
    fs = min(8, 4.8 * 117 / n)
    fig, ax = plt.subplots(figsize=(side + 1, side))
    im = ax.imshow(C.to_numpy(), cmap=CMAP_DIV, vmin=-1, vmax=1, interpolation="nearest")
    ax.set_xticks(range(n), cols, rotation=90, fontsize=fs)
    ax.set_yticks(range(n), cols, fontsize=fs)
    ax.grid(False)
    # outline instrument blocks so the within-scale structure is visible
    inst = [instrument(c) for c in cols]
    edges = [i for i in range(1, n) if inst[i] != inst[i - 1]]
    for e in edges:
        ax.axhline(e - 0.5, color=t["primary"], lw=0.35)
        ax.axvline(e - 0.5, color=t["primary"], lw=0.35)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Spearman correlation")
    ax.set_title(f"Week 14{COHORT}: Spearman correlation between features and the target "
                 f"(first row/column = {TARGET}); n = {len(D)} dev women", fontsize=12)
    vs.save(fig, fig_dir, "correlation_heatmap", C.reset_index().rename(columns={"index": "feature"}))

    # correlation with the target, ranked
    tgt = C[TARGET].drop(TARGET).dropna()
    tgt_tab = pd.DataFrame({"feature": tgt.index, "instrument": [instrument(c) for c in tgt.index],
                            "spearman_with_target": tgt.values,
                            "n_pairs": [int(D[[c, TARGET]].dropna().shape[0]) for c in tgt.index]})
    tgt_tab = tgt_tab.reindex(tgt_tab.spearman_with_target.abs().sort_values(ascending=False).index)
    tgt_tab.to_csv(out / "correlation_with_target.csv", index=False)

    top = tgt_tab.head(25).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 7.5))
    colors = [t["series"][0] if v < 0 else t["series"][7] for v in top.spearman_with_target]
    ax.barh(range(len(top)), top.spearman_with_target, color=colors, height=0.7)
    ax.set_yticks(range(len(top)), top.feature, fontsize=7.5)
    ax.axvline(0, color=t["muted"], lw=0.8)
    for i, v in enumerate(top.spearman_with_target):
        ax.text(v + (0.002 if v >= 0 else -0.002), i, f"{v:+.3f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=6.5, color=t["secondary"])
    lim = max(0.05, 1.25 * top.spearman_with_target.abs().max())
    ax.set_xlim(-lim, lim)
    ax.set_xlabel(f"Spearman correlation with {TARGET} (gestational age)")
    ax.set_title(f"Week 14{COHORT}: 25 features most correlated with gestational age\n"
                 "(blue = higher value, shorter pregnancy; red = longer)", fontsize=10)
    ax.grid(axis="y", visible=False)
    vs.save(fig, fig_dir, "correlation_with_target", top.iloc[::-1])

    # highly redundant feature pairs
    iu = np.triu_indices(n, 1)
    pairs = pd.DataFrame({"a": [cols[i] for i in iu[0]], "b": [cols[j] for j in iu[1]],
                          "spearman": C.to_numpy()[iu]}).dropna()
    pairs = pairs[(pairs.a != TARGET) & (pairs.spearman.abs() >= 0.7)] \
        .sort_values("spearman", key=np.abs, ascending=False)
    pairs.to_csv(out / "correlated_pairs_abs_ge_0.7.csv", index=False)
    return tgt_tab, pairs


# --------------------------------------------------------------------------
# 3. PCA
# --------------------------------------------------------------------------

def pca_analysis(X, y, out, fig_dir, t):
    miss = X.isna().mean()
    keep = X.columns[(miss <= MAX_MISSING_TRAIN) & (X.nunique() > 1)]
    Xk = X[keep]
    Z = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(Xk))
    p = PCA(random_state=0).fit(Z)
    scores = p.transform(Z)
    evr = p.explained_variance_ratio_
    cum = np.cumsum(evr)
    k = {f"n_pc_{int(q * 100)}pct": int(np.searchsorted(cum, q) + 1) for q in (0.5, 0.8, 0.9, 0.95)}
    k["n_pc_eigenvalue_gt_1"] = int((p.explained_variance_ > 1).sum())

    var_tab = pd.DataFrame({"pc": np.arange(1, len(evr) + 1), "eigenvalue": p.explained_variance_,
                            "explained_var": evr, "cumulative": cum})
    pre = (y < PRETERM_WEEKS)
    var_tab["spearman_with_target"] = [pd.Series(scores[:, i]).corr(pd.Series(y), method="spearman")
                                       for i in range(len(evr))]
    var_tab.to_csv(out / "pca_variance.csv", index=False)

    load_ = pd.DataFrame(p.components_.T, index=keep,
                         columns=[f"PC{i + 1}" for i in range(len(evr))])
    load_.iloc[:, :10].to_csv(out / "pca_loadings_pc1_10.csv")
    top_load = []
    for pc in [f"PC{i}" for i in range(1, 6)]:
        s = load_[pc].reindex(load_[pc].abs().sort_values(ascending=False).index).head(10)
        top_load += [{"pc": pc, "rank": r + 1, "feature": f, "instrument": instrument(f),
                      "loading": v} for r, (f, v) in enumerate(s.items())]
    top_load = pd.DataFrame(top_load)
    top_load.to_csv(out / "pca_top_loadings_pc1_5.csv", index=False)

    # figure 1: scree + cumulative (two panels, one y-axis each)
    m = min(40, len(evr))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.bar(np.arange(1, m + 1), 100 * evr[:m], color=t["series"][0], width=0.75)
    a1.set_xlabel("principal component"); a1.set_ylabel("% of variance")
    a1.set_title(f"Variance per component (first {m} of {len(evr)})", fontsize=10)
    for i in range(3):
        a1.text(i + 1, 100 * evr[i], f"{100 * evr[i]:.1f}", ha="center", va="bottom",
                fontsize=7, color=t["secondary"])
    a1.grid(axis="x", visible=False)
    a2.plot(np.arange(1, len(evr) + 1), 100 * cum, color=t["series"][0])
    for q, c in [(80, k["n_pc_80pct"]), (90, k["n_pc_90pct"]), (95, k["n_pc_95pct"])]:
        a2.axhline(q, color=t["muted"], lw=0.6, ls="--")
        a2.plot([c], [100 * cum[c - 1]], "o", color=t["series"][0], ms=5)
        a2.annotate(f"{q}%: {c} PCs", (c, 100 * cum[c - 1]), xytext=(6, -10),
                    textcoords="offset points", fontsize=7.5, color=t["secondary"])
    a2.set_xlabel("number of components"); a2.set_ylabel("cumulative % of variance")
    a2.set_ylim(0, 102)
    a2.set_title(f"Cumulative variance ({len(keep)} standardized features)", fontsize=10)
    fig.tight_layout()
    vs.save(fig, fig_dir, "pca_scree", var_tab)

    # figure 2: PC1 vs PC2, term vs preterm
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    ax.scatter(scores[~pre, 0], scores[~pre, 1], s=8, alpha=0.35, color=t["series"][0],
               label=f"term (n={int((~pre).sum())})", linewidths=0)
    ax.scatter(scores[pre, 0], scores[pre, 1], s=26, marker="^", color=t["series"][1],
               edgecolors=t["surface"], linewidths=0.6, label=f"preterm{PRE_LABEL} (n={int(pre.sum())})")
    ax.set_xlabel(f"PC1 ({100 * evr[0]:.1f}% of variance)")
    ax.set_ylabel(f"PC2 ({100 * evr[1]:.1f}% of variance)")
    ax.set_title(f"Week 14{COHORT}: women on the first two principal components", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    vs.save(fig, fig_dir, "pca_pc1_pc2",
            pd.DataFrame({"PC1": scores[:, 0], "PC2": scores[:, 1], "ga": y,
                          "preterm": pre.astype(int)}))

    # figure 3: top loadings PC1..PC3
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, pc in zip(axes, ["PC1", "PC2", "PC3"]):
        s = top_load[top_load.pc == pc].iloc[::-1]
        ax.barh(range(len(s)), s.loading,
                color=[t["series"][0] if v < 0 else t["series"][7] for v in s.loading], height=0.7)
        ax.set_yticks(range(len(s)), s.feature, fontsize=7.5)
        ax.axvline(0, color=t["muted"], lw=0.8)
        i = int(pc[2:]) - 1
        ax.set_title(f"{pc}: {100 * evr[i]:.1f}% var, rho with GA "
                     f"{var_tab.spearman_with_target[i]:+.3f}", fontsize=9.5)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("loading")
    fig.tight_layout()
    vs.save(fig, fig_dir, "pca_top_loadings", top_load[top_load.pc.isin(["PC1", "PC2", "PC3"])])

    return {"n_rows": len(y), "n_features_in_pca": len(keep),
            "dropped_for_missing_or_constant": sorted(set(X.columns) - set(keep)),
            **k, "pc1_3_explained": [round(float(v), 4) for v in evr[:3]],
            "pcs_most_correlated_with_ga": var_tab.reindex(
                var_tab.spearman_with_target.abs().sort_values(ascending=False).index)
            .head(5)[["pc", "explained_var", "spearman_with_target"]].round(4).to_dict("records")}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", default=str(HERE.parent / "data" / "FinnBrain_data"))
    ap.add_argument("--out", default=str(HERE / "results_eda" / "week14"))
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", choices=["items", "scores"], default="items",
                    help="scores = published scale scores replace their items "
                         "(same scoring as finnbrain_logreg_week14.py)")
    ap.add_argument("--min-answered", type=float, default=0.8)
    ap.add_argument("--min-ga", type=float, default=None,
                    help="keep only women with GA >= this (weeks); term births unaffected")
    a = ap.parse_args()
    global COHORT, PRE_LABEL
    if a.min_ga is not None:
        COHORT = f" (GA >= {a.min_ga:g} wk)"
        PRE_LABEL = f" {a.min_ga:g}-<{PRETERM_WEEKS:g} wk"
    if a.features == "scores":
        COHORT += ", scale scores"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"
    t = vs.apply("light")

    other, waves = load(a.data_dir)
    W14 = waves["GW14"] if a.features == "items" else scale_scores(waves["GW14"], a.min_answered)
    X_all = pd.concat([baseline_features(other, include_uncertain=False), W14], axis=1)
    y_all = other[TARGET]
    answered = waves["GW14"].notna().mean(1) >= WAVE_ANSWERED_MIN

    # same lock-box split as finnbrain_xgb.py
    pre_all = (y_all < PRETERM_WEEKS).astype(int)
    _, test_ids = train_test_split(other.index.to_numpy(), test_size=a.test_size,
                                   stratify=pre_all, random_state=a.seed)
    dev = answered & ~other.index.isin(test_ids) & (y_all > 14)

    ga_filter = {}
    if a.min_ga is not None:
        keep = (y_all >= a.min_ga).to_numpy()
        ga_filter = {
            "min_ga": a.min_ga,
            "n_dropped_ga_below_min": int((y_all < a.min_ga).sum()),
            "n_dropped_ga_missing": int(y_all.isna().sum()),
            "n_kept": int(keep.sum()),
            "n_kept_preterm": int(((y_all >= a.min_ga) & (y_all < PRETERM_WEEKS)).sum()),
            "n_kept_term": int((y_all >= PRETERM_WEEKS).sum()),
        }
        X_all, y_all, other = X_all[keep], y_all[keep], other[keep]
        waves = {k: v[keep] for k, v in waves.items()}
        answered, dev = answered[keep], dev[keep]
        print(f"GA filter >= {a.min_ga:g}: {ga_filter}")
        n_pre_dev = int((dev & (y_all < PRETERM_WEEKS)).sum())
        ga_filter["n_dev_preterm"] = n_pre_dev
        ga_filter["n_dev_term"] = int(dev.sum()) - n_pre_dev

    print(f"women {len(X_all)}, answered week 14 {int(answered.sum())}, "
          f"dev cohort used for correlation/PCA {int(dev.sum())}; features {X_all.shape[1]}")

    miss_tab, per_woman = missingness(X_all, answered, out, fig_dir, t)
    D = pd.concat([y_all, X_all], axis=1)[dev]
    tgt_tab, pairs = correlation(D, out, fig_dir, t)
    pca_res = pca_analysis(X_all[dev], y_all[dev].to_numpy(), out, fig_dir, t)

    summary = {
        "features": a.features,
        "ga_filter": ga_filter or None,
        "n_women": len(X_all), "n_answered_week14": int(answered.sum()),
        "n_dev_cohort": int(dev.sum()), "n_features": X_all.shape[1],
        "missing": {
            "features_with_any_missing_answerers": int((miss_tab.n_missing_answerers > 0).sum()),
            "features_over_50pct_answerers": miss_tab[miss_tab.over_50pct_answerers].feature.tolist(),
            "median_pct_missing_answerers": float(miss_tab.pct_missing_answerers.median()),
            "top10_pct_missing_answerers": miss_tab.head(10)[["feature", "pct_missing_answerers"]]
            .to_dict("records"),
            "women_missing_all_week14_items": int((waves["GW14"].isna().all(1)).sum()),
        },
        "correlation": {
            "top15_with_target": tgt_tab.head(15)[["feature", "spearman_with_target"]]
            .round(4).to_dict("records"),
            "n_pairs_abs_ge_0.7": len(pairs),
            "top10_pairs": pairs.head(10).round(3).to_dict("records"),
        },
        "pca": pca_res,
    }
    (out / "eda_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
