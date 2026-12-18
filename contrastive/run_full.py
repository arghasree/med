#!/usr/bin/env python
"""The full experiment: all designs, augment on and off, 11 partitions x 5 folds.

Run the smoke tests first (`python -m contrastive.run_smoke`) and read them.

Writes into --out:
  per_fold.csv               one row per partition x fold x seed x design x pred type
  fold_means.csv             seeds averaged within each fold (the 55 units of analysis)
  summary.csv                paired comparisons against D0, with the spread
  collapse_diagnostics.csv   embedding std and PCA-95 per fitted encoder
  config.json                every grid, seed, and the fold source

Usage:
  python -m contrastive.run_full --out results/contrastive --augment both --n-jobs 8
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from joblib import Parallel, delayed

from . import encoders as E
from . import pipeline as P
from .data import (FOLD_SOURCE_CANDIDATES, describe, feature_matrix,
                   load_dataset, load_partitions, outer_splits)

# --------------------------------------------------------------------------
# Pre-registered success criterion. Fixed before the run; do not edit after
# seeing results.
# --------------------------------------------------------------------------

CRITERION = {
    "headline_pred_type": "soft",
    "preterm_mae_must_improve": True,        # mean paired d(preterm MAE) < 0
    "term_mae_max_worsening_days": 2.0,      # mean paired d(term MAE) <= +2 d
    "gain_must_exceed_one_sd": True,         # |mean d| > SD(d) on preterm MAE
    "text": ("A design succeeds if, against D0 on the same folds: preterm MAE "
             "improves, term MAE worsens by no more than 2 days, and the mean "
             "paired preterm gain is larger than one SD of the paired "
             "differences."),
}

METRIC_COLS = ["mae_overall", "mae_preterm", "mae_term",
               "router_auc", "router_balacc", "router_sens", "router_spec",
               "threshold", "frac_routed_preterm",
               "mae_head_preterm_on_preterm", "mae_head_term_on_term",
               "mae_groupmean_preterm_on_preterm", "mae_groupmean_term_on_term",
               "inner_soft_mae", "inner_router_auc"]

DIFF_COLS = ["mae_overall", "mae_preterm", "mae_term", "router_auc"]


# --------------------------------------------------------------------------

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/contrastive")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--folds-from", default=None,
                    help="config.json to reuse partitions from; default searches "
                         + ", ".join(FOLD_SOURCE_CANDIDATES))
    ap.add_argument("--augment", choices=("on", "off", "both"), default="both",
                    help="augmentation is an experimental factor, never tuned")
    ap.add_argument("--designs", nargs="+", default=list(P.DESIGNS))
    ap.add_argument("--partitions", nargs="+", default=None,
                    help="subset of partition names; default all")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(P.SEEDS))
    ap.add_argument("--n-inner", type=int, default=P.N_INNER)
    ap.add_argument("--corrupt-mode", choices=("bernoulli", "fixed_k"),
                    default=E.CORRUPT_MODE)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--max-folds", type=int, default=None,
                    help="stop after this many outer folds (debug only)")
    return ap.parse_args(argv)


def augment_settings(flag):
    return {"on": [True], "off": [False], "both": [True, False]}[flag]


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------

def average_seeds(per_fold):
    """Seeds averaged within each fold. These 55 folds are the unit of analysis."""
    keys = ["partition", "fold", "design", "pred_type"]
    cols = [c for c in METRIC_COLS if c in per_fold.columns]
    out = per_fold.groupby(keys, as_index=False)[cols].mean()
    n = per_fold.groupby(keys, as_index=False).size().rename(columns={"size": "n_seeds"})
    return out.merge(n, on=keys)


def summarize(fold_means, criterion=CRITERION):
    """Per-design summary plus paired per-fold differences against D0."""
    base = fold_means[fold_means["design"] == "D0"]
    rows = []
    for (design, ptype), grp in fold_means.groupby(["design", "pred_type"]):
        row = {"design": design, "pred_type": ptype, "n_folds": int(len(grp))}
        for c in METRIC_COLS:
            if c in grp.columns:
                row[f"{c}_mean"] = float(grp[c].mean())
                row[f"{c}_sd"] = float(grp[c].std(ddof=1)) if len(grp) > 1 else np.nan

        ref = base[base["pred_type"] == ptype]
        if design == "D0" or ref.empty:
            rows.append(row)
            continue

        m = grp.merge(ref, on=["partition", "fold"], suffixes=("", "_d0"))
        row["n_paired_folds"] = int(len(m))
        for c in DIFF_COLS:
            if c not in grp.columns:
                continue
            d = (m[c] - m[f"{c}_d0"]).dropna()
            if d.empty:
                continue
            sd = float(d.std(ddof=1)) if len(d) > 1 else np.nan
            row[f"d_{c}_mean"] = float(d.mean())
            row[f"d_{c}_sd"] = sd
            # "won" = better. Lower is better for MAE, higher for AUC.
            row[f"d_{c}_frac_won"] = float((d > 0).mean() if c == "router_auc"
                                           else (d < 0).mean())
            row[f"d_{c}_p25"] = float(d.quantile(0.25))
            row[f"d_{c}_median"] = float(d.median())
            row[f"d_{c}_p75"] = float(d.quantile(0.75))

        dp, sp = row.get("d_mae_preterm_mean"), row.get("d_mae_preterm_sd")
        dt = row.get("d_mae_term_mean")
        c1 = dp is not None and dp < 0
        c2 = dt is not None and dt <= criterion["term_mae_max_worsening_days"]
        c3 = (dp is not None and sp is not None and not np.isnan(sp)
              and abs(dp) > sp and dp < 0)
        row["crit_preterm_improves"] = bool(c1)
        row["crit_term_within_2d"] = bool(c2)
        row["crit_gain_exceeds_sd"] = bool(c3)
        row["meets_criterion"] = bool(c1 and c2 and c3)
        row["is_headline"] = ptype == criterion["headline_pred_type"]
        rows.append(row)

    df = pd.DataFrame(rows)
    order = {name: i for i, name in enumerate(P.PRED_TYPES + ("constant",))}
    df["_o"] = df["pred_type"].map(order).fillna(99).astype(float)
    return (df.sort_values(["_o", "design"])
              .drop(columns="_o")
              .reset_index(drop=True))


def print_report(fold_means, summary, criterion=CRITERION):
    head = criterion["headline_pred_type"]
    print("\n" + "=" * 78)
    print(f"HEADLINE: {head} blend, seeds averaged within each fold, "
          f"{fold_means['partition'].nunique()} partitions x 5 folds")
    print("=" * 78)
    s = summary[summary["pred_type"] == head].sort_values("design")
    print(f"{'design':<12}{'MAE all':>16}{'MAE preterm':>18}{'MAE term':>16}"
          f"{'router AUC':>14}")
    for _, r in s.iterrows():
        print(f"{r['design']:<12}"
              f"{r['mae_overall_mean']:>9.2f} +/-{r['mae_overall_sd']:>5.2f}"
              f"{r['mae_preterm_mean']:>11.2f} +/-{r['mae_preterm_sd']:>5.2f}"
              f"{r['mae_term_mean']:>9.2f} +/-{r['mae_term_sd']:>5.2f}"
              f"{r['router_auc_mean']:>9.3f} +/-{r['router_auc_sd']:>4.3f}")

    print(f"\nPAIRED vs D0 (per fold, {head}; negative MAE difference = better)")
    print(f"{'design':<12}{'d MAE all':>20}{'won':>7}{'d MAE preterm':>22}{'won':>7}"
          f"{'d MAE term':>20}{'won':>7}  criterion")
    for _, r in s.iterrows():
        if r["design"] == "D0" or pd.isna(r.get("d_mae_overall_mean", np.nan)):
            continue
        verdict = "MET" if r.get("meets_criterion") else "not met"
        why = []
        if not r.get("crit_preterm_improves"):
            why.append("preterm MAE not improved")
        if not r.get("crit_term_within_2d"):
            why.append("term MAE worse by >2 d")
        if not r.get("crit_gain_exceeds_sd"):
            why.append("gain <= 1 SD")
        print(f"{r['design']:<12}"
              f"{r['d_mae_overall_mean']:>12.2f} +/-{r['d_mae_overall_sd']:>5.2f}"
              f"{r['d_mae_overall_frac_won']:>7.2f}"
              f"{r['d_mae_preterm_mean']:>14.2f} +/-{r['d_mae_preterm_sd']:>5.2f}"
              f"{r['d_mae_preterm_frac_won']:>7.2f}"
              f"{r['d_mae_term_mean']:>12.2f} +/-{r['d_mae_term_sd']:>5.2f}"
              f"{r['d_mae_term_frac_won']:>7.2f}  {verdict}"
              + (f" ({'; '.join(why)})" if why else ""))

    print("\nREFERENCE BASELINES and the head-only check")
    ref = summary[summary["pred_type"].isin(["constant", "groupmean_soft",
                                             "groupmean_hard", "single_ridge"])]
    for _, r in ref.sort_values(["pred_type", "design"]).iterrows():
        print(f"  {r['design']:<12} {r['pred_type']:<16} "
              f"MAE all {r['mae_overall_mean']:6.2f} +/-{r['mae_overall_sd']:4.2f}  "
              f"preterm {r['mae_preterm_mean']:6.2f}  term {r['mae_term_mean']:6.2f}")

    hd = fold_means[fold_means["pred_type"] == head]
    print("\n  do the heads carry within-regime signal? (ridge head vs group mean, "
          "on true-regime test rows)")
    for design, g in hd.groupby("design"):
        print(f"  {design:<12} preterm head {g['mae_head_preterm_on_preterm'].mean():6.2f} "
              f"vs group mean {g['mae_groupmean_preterm_on_preterm'].mean():6.2f}   |   "
              f"term head {g['mae_head_term_on_term'].mean():6.2f} "
              f"vs group mean {g['mae_groupmean_term_on_term'].mean():6.2f}")
    print()


# --------------------------------------------------------------------------

def main(argv=None):
    args = parse_args(argv)
    t0 = time.time()

    df, meta = load_dataset(args.data_dir)
    print(describe(meta))
    X, ga, z = feature_matrix(df, meta["feature_cols"])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    parts, prov = load_partitions(z, folds_from=args.folds_from,
                                  save_to=out / "partitions.json")
    if args.partitions:
        missing = set(args.partitions) - set(parts)
        if missing:
            raise SystemExit(f"unknown partition(s): {sorted(missing)}")
        parts = {k: parts[k] for k in args.partitions}
    print(f"partitions: {len(parts)} ({prov})")

    augments = augment_settings(args.augment)
    grids = P.default_grids()
    opts = {"corrupt_mode": args.corrupt_mode}

    jobs = list(outer_splits(parts, len(z)))
    if args.max_folds:
        jobs = jobs[: args.max_folds]

    # Encoder fits per outer fold per seed: every grid point is fitted on each
    # inner split, and the CHOSEN one is refitted once on the outer-training
    # rows -- the refit is per fold, not per grid point. D0 fits no encoder.
    def _n_enc(d, a):
        k = 0 if d == "D0" else (3 if d == "D3" else 1)
        g = len(P.encoder_grid(d, a, grids["epochs"], grids["tau"],
                               grids["corrupt_c"]))
        return g * args.n_inner * k + k

    n_enc = sum(_n_enc(d, a) for d in args.designs
                for a in ([False] if d == "D0" else augments))
    print(f"designs {args.designs} x augment {augments} x {len(args.seeds)} seeds "
          f"x {len(jobs)} outer folds")
    print(f"~{n_enc * len(args.seeds)} encoder fits per outer fold, "
          f"~{n_enc * len(args.seeds) * len(jobs)} in total, n_jobs={args.n_jobs}\n",
          flush=True)

    results = Parallel(n_jobs=args.n_jobs, verbose=10)(
        delayed(P.run_fold)(X, ga, z, tr, te, name, k, args.designs, augments,
                            args.seeds, grids, opts, args.n_inner)
        for name, k, tr, te in jobs)

    per_fold = pd.DataFrame([r for rows, _ in results for r in rows])
    diags = pd.DataFrame([d for _, ds in results for d in ds])
    per_fold.to_csv(out / "per_fold.csv", index=False)
    diags.to_csv(out / "collapse_diagnostics.csv", index=False)

    scored = per_fold[per_fold["design"] != "REF_constant"]
    fold_means = average_seeds(scored)
    const = per_fold[per_fold["design"] == "REF_constant"].copy()
    const["n_seeds"] = 1
    fold_means = pd.concat(
        [fold_means, const[["partition", "fold", "design", "pred_type",
                            "mae_overall", "mae_preterm", "mae_term", "n_seeds"]]],
        ignore_index=True)
    fold_means.to_csv(out / "fold_means.csv", index=False)

    summary = summarize(fold_means)
    summary.to_csv(out / "summary.csv", index=False)

    config = {
        "task": "contrastive representations for a preterm router + per-regime GA heads",
        "designs": {
            "D0": "no encoder; downstream models on standardised raw features",
            "D1": "one SupCon encoder on all training rows; router and both heads read it",
            "D2": "one RnC encoder on all training rows; router and both heads read it",
            "D3": "SupCon router encoder on all training rows; RnC preterm-head encoder "
                  "on preterm training rows; RnC term-head encoder on term training rows. "
                  "Both head encoders are applied to every test row, since the regime is "
                  "unknown at test time. The no-router single ridge reads the router "
                  "encoder, the only D3 encoder fitted on all training rows.",
        },
        "augment": {
            "setting": args.augment,
            "run": [bool(a) for a in augments],
            "role": "experimental factor, run both ways, never selected in the inner loop",
            "true": "two SCARF-style views per row; a random fraction c of features "
                    "replaced by a value resampled from that feature's training column",
            "false": "one view per row, the original standardised features; positives "
                     "are the other rows (self-pairs excluded); the c grid is skipped",
            "corrupt_mode": args.corrupt_mode,
        },
        "encoder": {"arch": "23 -> 32 -> 16 ReLU", "embed_dim": E.EMBED_DIM,
                    "hidden_dim": E.HIDDEN_DIM, "proj": "16 -> 8 then L2-normalise",
                    "proj_dim": E.PROJ_DIM, "embed_activation": E.EMBED_ACTIVATION,
                    "optimizer": "Adam", "lr": E.LR, "weight_decay": E.WEIGHT_DECAY,
                    "batching": "full batch",
                    "loss_reads": "projection", "downstream_reads": "embedding"},
        "downstream": {
            "router": "L2 logistic regression, class_weight=balanced",
            "heads": "ridge per regime; preterm head on preterm training rows, "
                     "term head on term training rows",
            "soft_blend": "p * f_preterm + (1 - p) * f_term",
            "hard_route": "threshold on p, chosen on inner out-of-fold probabilities "
                          "to maximise balanced accuracy; ties go to the lower threshold",
            "single_ridge": "one ridge on the embedding, no router",
        },
        "reference_baselines": {"constant": "training median GA",
                                "group_mean_heads": "router + each regime's training mean"},
        "grids": grids,
        "seeds": list(args.seeds),
        "n_inner": args.n_inner,
        "cv": "outer folds reused from disk; inner stratified 3-fold on the outer "
              "training rows; scaler, encoder(s), router, heads and threshold all "
              "fitted on outer-training rows only",
        "selection_rule": ("per encoder config: router C by inner AUC, each head's "
                           "alpha by inner MAE on its own regime, single-ridge alpha by "
                           "inner overall MAE; the encoder config is then chosen by "
                           "inner soft-blend MAE"),
        "criterion": CRITERION,
        "data": {k: v for k, v in meta.items() if k != "feature_cols"},
        "feature_cols": meta["feature_cols"],
        "target": "ga", "diagnostic_only_column": "source_file",
        "fold_source": prov,
        "partitions": {k: [list(map(int, f)) for f in v] for k, v in parts.items()},
        "n_outer_folds_run": len(jobs),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "sklearn": sklearn.__version__,
                     "torch": torch.__version__},
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(out / "config.json", "w") as fh:
        json.dump(config, fh, indent=2, default=float)

    print_report(fold_means, summary)
    print(f"wrote per_fold.csv ({len(per_fold)} rows), fold_means.csv "
          f"({len(fold_means)}), summary.csv ({len(summary)}), "
          f"collapse_diagnostics.csv ({len(diags)}), config.json -> {out}")
    print(f"total {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
