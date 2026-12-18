#!/usr/bin/env python
"""Roll up regression CV results and compare models against the mean/median baselines.

Two levels of aggregation, deliberately kept separate:
  1. fold -> seed : one estimate per (model, seed). Averaging per-fold metrics is
     correct; pooling all predictions into one metric is a different quantity and
     has no meaningful variance.
  2. seed -> model: mean +/- std ACROSS seeds. This is the headline number, and it
     measures stability of the whole protocol (split luck + training noise).

Also reports the within-seed fold spread. If that dwarfs the gap between two
baselines, you do not have a result.
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd

CANDIDATE_METRICS = ["rmse", "mae", "medae", "r2", "bias", "abs_bias"]
LOWER_IS_BETTER = {"rmse", "mae", "medae", "abs_bias"}


def nadeau_bengio_t(diff, n_train, n_val):
    """Corrected resampled t-test (Nadeau & Bengio 2003).

    A plain paired t-test over k-fold scores is badly anti-conservative: any two
    training folds share (k-2)/(k-1) of their data, so the scores are correlated
    and the naive variance underestimates the true one. The correction inflates
    the variance by n_val/n_train to account for it.
    """
    from scipy import stats
    d = np.asarray(diff, dtype=float)
    n = len(d)
    if n < 2:
        return np.nan, np.nan
    var = d.var(ddof=1)
    if var == 0:
        return np.nan, np.nan
    t = d.mean() / np.sqrt(var * (1.0 / n + n_val / n_train))
    p = 2 * (1 - stats.t.cdf(abs(t), df=n - 1))
    return t, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/cv", help="directory holding cv_results_*.csv")
    ap.add_argument("--metric", default="rmse", help="metric for pairwise comparison")
    a = ap.parse_args()

    d = Path(a.dir)
    files = sorted(d.glob("cv_results_*.csv"))
    if not files:
        raise SystemExit(f"no cv_results_*.csv under {d}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.drop_duplicates(subset=["model", "seed", "fold"])
    print(f"loaded {len(df)} rows from {len(files)} file(s): "
          f"{df.model.nunique()} models x {df.seed.nunique()} seeds x "
          f"{df.fold.nunique()} folds\n")

    metrics = [m for m in CANDIDATE_METRICS if m in df.columns and df[m].notna().any()]
    if a.metric not in metrics:
        raise SystemExit(f"metric {a.metric!r} not in results; have {metrics}")

    # ---- level 1: fold -> seed --------------------------------------------
    per_seed = df.groupby(["model", "seed"], as_index=False)[metrics].mean()
    per_seed.to_csv(d / "per_seed.csv", index=False)

    # ---- level 2: seed -> model (headline) ---------------------------------
    summary = per_seed.groupby("model")[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    lower_better = a.metric in LOWER_IS_BETTER
    summary = summary.sort_values(f"{a.metric}_mean", ascending=lower_better).round(4)
    summary.to_csv(d / "summary.csv")

    # ---- within-seed fold spread (sampling variance of the estimate) -------
    fold_sd = (df.groupby(["model", "seed"])[metrics].std()
                 .groupby("model").mean().round(4))
    fold_sd.to_csv(d / "fold_spread.csv")

    print("=== headline: mean +/- std ACROSS seeds (folds averaged within seed) ===")
    for model, r in summary.iterrows():
        parts = [f"{m}={r[f'{m}_mean']:.4f}+/-{r[f'{m}_std']:.4f}" for m in metrics]
        print(f"  {model:>10s}  " + "  ".join(parts))

    print(f"\n=== mean within-seed fold SD ({a.metric}) ===")
    for model, v in fold_sd[a.metric].items():
        print(f"  {model:>10s}  {v:.4f}")

    # ---- pairwise, paired on identical folds -------------------------------
    piv = df.pivot_table(index=["seed", "fold"], columns="model", values=a.metric)
    n_train = float(df.n_train.median())
    n_val = float(df.n_val.median())
    models = list(summary.index)

    cmp_rows = []
    for i, A in enumerate(models):
        for B in models[i + 1:]:
            if A not in piv or B not in piv:
                continue
            pair = piv[[A, B]].dropna()
            diff = pair[A] - pair[B]
            t, p = nadeau_bengio_t(diff, n_train, n_val)
            cmp_rows.append({
                "model_a": A, "model_b": B, "n_paired": len(diff),
                "mean_diff": round(diff.mean(), 4),
                "sd_diff": round(diff.std(ddof=1), 4),
                "a_wins": int((diff > 0).sum()),
                "b_wins": int((diff < 0).sum()),
                "t_corrected": None if np.isnan(t) else round(t, 3),
                "p_corrected": None if np.isnan(p) else round(p, 4),
            })
    cmp = pd.DataFrame(cmp_rows)
    if not cmp.empty:
        cmp = cmp.sort_values("mean_diff", key=abs, ascending=False)
        cmp.to_csv(d / "pairwise.csv", index=False)
        better = "lower is better" if lower_better else "higher is better"
        print(f"\n=== pairwise on {a.metric} ({better}; paired on identical "
              f"folds, Nadeau-Bengio corrected) ===")
        print(cmp.to_string(index=False))
        print("\nNote: p-values are corrected for overlapping training sets but "
              "are NOT adjusted for multiple comparisons across pairs.")

    # ---- headline: how much does each model beat the constant baselines? ----
    base = [b for b in ("mean", "median") if b in models]
    if base and a.metric in ("rmse", "mae", "medae"):
        ref = summary.loc[base, f"{a.metric}_mean"].min()   # the harder baseline
        skill = ((ref - summary[f"{a.metric}_mean"]) / ref * 100).round(2)
        print(f"\n=== skill vs best constant baseline ({a.metric}, "
              f"reference {ref:.4f}) ===")
        for m, v in skill.sort_values(ascending=False).items():
            tag = "  <- baseline" if m in base else ""
            print(f"  {m:>12s}  {v:+6.2f}% reduction{tag}")
        skill.rename("pct_reduction_vs_baseline").to_csv(d / "skill_vs_baseline.csv")

    (d / "aggregate_meta.json").write_text(json.dumps({
        "n_rows": int(len(df)), "models": models, "metrics": metrics,
        "seeds": sorted(df.seed.unique().tolist()),
        "n_folds": int(df.fold.nunique()),
        "comparison_metric": a.metric, "lower_is_better": lower_better,
        "task": "regression",
        "n_train_median": n_train, "n_val_median": n_val,
    }, indent=2))

    print(f"\nwrote summary.csv, per_seed.csv, fold_spread.csv, pairwise.csv -> {d}")


if __name__ == "__main__":
    main()
