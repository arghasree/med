#!/usr/bin/env python
"""Smoke tests. Run these, read them, and only then run the full experiment.

Six checks, on ONE outer fold (main partition, fold 0) with ONE seed:

  1. loss decreases            SupCon and RnC, augment on and off
  2. collapse check            per-dim std of the 16-d embedding, PCA-95 count
  3. planted signal            a synthetic feature = standardised ga + noise must
                               make RnC + ridge clearly better. If it does not,
                               the pipeline is broken and nothing else matters.
  4. shuffled labels           permute ga in training: router AUC ~ 0.5 and MAE
                               ~ the constant baseline
  5. leakage asserts           disjoint indices; scaler and encoder never see a
                               test row
  6. loss unit tests           SupCon and RnC against a slow loop on a tiny
                               hand-made batch, 1 view and 2 views

Nothing here is tuned and nothing here is a result. It is a set of alarms.

Usage:
  python -m contrastive.run_smoke --out results/contrastive/smoke
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import pipeline as P
from .data import (assert_disjoint, describe, feature_matrix, load_dataset,
                   load_partitions, outer_splits)
from .encoders import collapse_stats, embed, train_encoder
from .losses import rnc_loss, rnc_loss_slow, supcon_loss, supcon_loss_slow
from .pipeline import fit_ridge, run_design_on_fold
from sklearn.preprocessing import StandardScaler

# What "clearly lower" means in test 3, fixed before the run.
PLANTED_MAX_RATIO = 0.80          # planted MAE must be <= 80% of the control
PLANTED_MIN_DROP_DAYS = 2.0       # and at least 2 days better
AUC_NEAR_HALF = 0.15              # test 4: |AUC - 0.5| must be within this
MAE_NEAR_CONST = 0.25             # test 4: MAE within 25% of the constant baseline

SMOKE_TAU = 0.2
SMOKE_EPOCHS = 300
SMOKE_C = 0.2


class Report:
    def __init__(self):
        self.results = []

    def add(self, name, passed, detail, payload=None):
        self.results.append({"test": name, "pass": bool(passed),
                             "detail": detail, "payload": payload or {}})
        mark = "PASS" if passed else "FAIL"
        print(f"[{mark}] {name}: {detail}", flush=True)

    @property
    def ok(self):
        return all(r["pass"] for r in self.results)


# --------------------------------------------------------------------------
# 6. loss unit tests
# --------------------------------------------------------------------------

def test_losses(rep, tol=1e-6):
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)

    cases = []
    # one view, 6 rows
    z6 = torch.nn.functional.normalize(torch.randn(6, 3, generator=g).double(), dim=1)
    lab6 = torch.tensor([0, 0, 1, 1, 0, 1])
    ga6 = torch.tensor([250.0, 260.0, 270.0, 280.0, 290.0, 300.0], dtype=torch.float64)
    cases.append(("1 view", z6, lab6, ga6))

    # two views of 3 rows: metadata tiled, exactly as train_encoder tiles it
    z3 = torch.nn.functional.normalize(torch.randn(6, 3, generator=g).double(), dim=1)
    lab3 = torch.tensor([0, 1, 1]).repeat(2)
    ga3 = torch.tensor([255.0, 270.0, 285.0], dtype=torch.float64).repeat(2)
    cases.append(("2 views", z3, lab3, ga3))

    # a tie in ga, so the >= in S_ij actually gets exercised
    z4 = torch.nn.functional.normalize(torch.randn(4, 3, generator=g).double(), dim=1)
    lab4 = torch.tensor([0, 0, 1, 1])
    ga4 = torch.tensor([260.0, 270.0, 270.0, 280.0], dtype=torch.float64)
    cases.append(("tied ga", z4, lab4, ga4))

    worst = 0.0
    detail = []
    for name, zz, lab, ga in cases:
        for tau in (0.1, 0.5):
            fast_s = float(supcon_loss(zz, lab, tau))
            slow_s = float(supcon_loss_slow(zz, lab, tau))
            fast_r = float(rnc_loss(zz, ga, tau, chunk=2))
            slow_r = float(rnc_loss_slow(zz, ga, tau))
            ds, dr = abs(fast_s - slow_s), abs(fast_r - slow_r)
            worst = max(worst, ds, dr)
            detail.append(
                f"{name} tau={tau}: supcon {fast_s:.9f} vs {slow_s:.9f} (d={ds:.2e}); "
                f"rnc {fast_r:.9f} vs {slow_r:.9f} (d={dr:.2e})")

    # SupCon's stabiliser subtracts the row max, so agreement is up to float
    # noise, not exact. tol is on the absolute loss value.
    rep.add("6. loss unit tests", worst < tol,
            f"max |vectorised - slow loop| = {worst:.2e} (tol {tol:.0e})",
            {"comparisons": detail})


# --------------------------------------------------------------------------
# 5. leakage asserts
# --------------------------------------------------------------------------

def test_leakage(rep, X, ga, z, parts, train_idx, test_idx, grids, opts):
    n = len(z)
    n_folds = 0
    for _, _, tr, te in outer_splits(parts, n):
        assert_disjoint(tr, te, n)
        n_folds += 1

    sc = StandardScaler().fit(X[train_idx])
    seen_ok = int(sc.n_samples_seen_) == len(train_idx)

    # Record how many rows every encoder is trained on during a real fold.
    seen_rows = []
    real_train_encoder = P.train_encoder

    def spy(Xin, *a, **kw):
        seen_rows.append(int(np.asarray(Xin).shape[0]))
        return real_train_encoder(Xin, *a, **kw)

    P.train_encoder = spy
    try:
        run_design_on_fold("D3", True, X, ga, z, train_idx, test_idx,
                           "main", 0, 0, grids, opts, n_inner=3)
    finally:
        P.train_encoder = real_train_encoder

    max_rows = max(seen_rows) if seen_rows else 0
    enc_ok = max_rows <= len(train_idx)

    passed = seen_ok and enc_ok and n_folds > 0
    rep.add("5. leakage asserts", passed,
            f"{n_folds} outer folds all disjoint; scaler saw {int(sc.n_samples_seen_)} "
            f"of {len(train_idx)} train rows; largest encoder input was {max_rows} rows "
            f"(<= {len(train_idx)} train rows, {len(seen_rows)} encoder fits watched)",
            {"n_folds": n_folds, "scaler_rows": int(sc.n_samples_seen_),
             "train_rows": len(train_idx), "max_encoder_rows": max_rows,
             "n_encoder_fits": len(seen_rows)})


# --------------------------------------------------------------------------
# 1 + 2. loss decreases, collapse check
# --------------------------------------------------------------------------

def test_loss_and_collapse(rep, X_tr, ga_tr, z_tr, seed=0):
    curves, collapses = {}, {}
    all_down = True
    flagged = []

    for kind, meta in (("supcon", z_tr), ("rnc", ga_tr)):
        for augment in (True, False):
            tag = f"{kind}_{'aug' if augment else 'noaug'}"
            enc, hist = train_encoder(
                X_tr, meta, kind, tau=SMOKE_TAU, epochs=SMOKE_EPOCHS,
                augment=augment, c=SMOKE_C, seed=seed, record_loss=True)
            head, tail = float(np.mean(hist[:10])), float(np.mean(hist[-10:]))
            down = tail < head
            all_down = all_down and down
            curves[tag] = {"first": hist[0], "last": hist[-1], "min": min(hist),
                           "mean_first10": head, "mean_last10": tail,
                           "decreased": down}
            print(f"    {tag:14s} first {hist[0]:.4f}  last {hist[-1]:.4f}  "
                  f"min {min(hist):.4f}  mean10 {head:.4f} -> {tail:.4f}"
                  f"{'' if down else '   <-- NOT DECREASING'}", flush=True)

            st = collapse_stats(embed(enc, X_tr))
            collapses[tag] = st
            if st["flag_dominant"]:
                flagged.append(tag)
            print(f"    {tag:14s} std [{st['std_min']:.4f}, {st['std_max']:.4f}] "
                  f"median {st['std_median']:.4f}  "
                  f"near-zero dims {st['n_dims_std_below_abs']}/16 abs, "
                  f"{st['n_dims_std_below_rel']}/16 rel  "
                  f"PCA-95 {st['n_pca_components_95']} comps "
                  f"(pc1 {st['pc1_var_ratio']:.3f})"
                  f"{'   <-- 1-2 COMPONENTS DOMINATE' if st['flag_dominant'] else ''}",
                  flush=True)

    rep.add("1. loss decreases", all_down,
            "all four runs decreased" if all_down else
            "at least one run did not decrease -- see the curve summary above",
            curves)
    rep.add("2. collapse check", True,
            ("no run is 1-2 dimensional" if not flagged else
             f"1-2 components dominate in: {', '.join(flagged)} (diagnostic, not a failure)"),
            collapses)


# --------------------------------------------------------------------------
# 3. planted signal
# --------------------------------------------------------------------------

def test_planted_signal(rep, X, ga, train_idx, test_idx, seed=0, noise=0.1):
    rng = np.random.default_rng(seed)
    mu, sd = float(ga[train_idx].mean()), float(ga[train_idx].std(ddof=0))
    planted = (ga - mu) / sd + rng.normal(0.0, noise, size=len(ga))
    X_plus = np.column_stack([X, planted])

    def rnc_ridge_mae(Xall):
        sc = StandardScaler().fit(Xall[train_idx])
        Xtr, Xte = sc.transform(Xall[train_idx]), sc.transform(Xall[test_idx])
        enc, _ = train_encoder(Xtr, ga[train_idx], "rnc", tau=SMOKE_TAU,
                               epochs=SMOKE_EPOCHS, augment=False, c=None, seed=seed)
        m = fit_ridge(embed(enc, Xtr), ga[train_idx], 1.0)
        return float(np.mean(np.abs(m.predict(embed(enc, Xte)) - ga[test_idx])))

    control = rnc_ridge_mae(X)
    with_signal = rnc_ridge_mae(X_plus)
    drop = control - with_signal
    ratio = with_signal / control if control > 0 else np.inf
    passed = (ratio <= PLANTED_MAX_RATIO) and (drop >= PLANTED_MIN_DROP_DAYS)

    rep.add("3. planted signal", passed,
            f"RnC+ridge MAE {control:.2f} d -> {with_signal:.2f} d with the planted "
            f"feature (drop {drop:.2f} d, ratio {ratio:.3f}; needs ratio <= "
            f"{PLANTED_MAX_RATIO} and drop >= {PLANTED_MIN_DROP_DAYS} d)",
            {"mae_control": control, "mae_planted": with_signal,
             "drop_days": drop, "ratio": ratio, "noise_sd": noise})


# --------------------------------------------------------------------------
# 4. shuffled labels
# --------------------------------------------------------------------------

def test_shuffled_labels(rep, X, ga, z, train_idx, test_idx, threshold,
                         grids, opts, seed=0):
    rng = np.random.default_rng(seed)
    ga_s = ga.copy()
    ga_s[train_idx] = rng.permutation(ga[train_idx])
    z_s = (ga_s < threshold).astype(int)
    # Test rows keep their true ga and label, so the metrics below are honest
    # measurements of a model that learned from noise.
    assert np.array_equal(ga_s[test_idx], ga[test_idx])
    assert np.array_equal(z_s[test_idx], z[test_idx])

    small = dict(grids)
    small["epochs"], small["tau"], small["corrupt_c"] = [100], [SMOKE_TAU], [SMOKE_C]

    rows, _ = run_design_on_fold("D2", False, X, ga_s, z_s, train_idx, test_idx,
                                 "main", 0, seed, small, opts, n_inner=3)
    soft = next(r for r in rows if r["pred_type"] == "soft")
    const = float(np.median(ga_s[train_idx]))
    const_mae = float(np.mean(np.abs(ga[test_idx] - const)))

    auc = soft["router_auc"]
    mae = soft["mae_overall"]
    auc_ok = abs(auc - 0.5) <= AUC_NEAR_HALF
    mae_ok = abs(mae - const_mae) / const_mae <= MAE_NEAR_CONST
    rep.add("4. shuffled labels", auc_ok and mae_ok,
            f"router AUC {auc:.3f} (want 0.5 +/- {AUC_NEAR_HALF}); soft MAE {mae:.2f} d "
            f"vs constant {const_mae:.2f} d "
            f"(rel diff {abs(mae - const_mae) / const_mae:.3f}, want <= {MAE_NEAR_CONST})",
            {"router_auc": auc, "mae_overall": mae, "constant_mae": const_mae,
             "router_balacc": soft["router_balacc"]})


# --------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/contrastive/smoke")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--folds-from", default=None)
    ap.add_argument("--partition", default="main")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    t0 = time.time()
    df, meta = load_dataset(args.data_dir)
    print(describe(meta))
    X, ga, z = feature_matrix(df, meta["feature_cols"])
    parts, prov = load_partitions(z, folds_from=args.folds_from)
    print(f"partitions: {len(parts)} ({prov})")

    if args.partition not in parts:
        raise SystemExit(f"partition {args.partition!r} not in {sorted(parts)}")
    test_idx = np.asarray(sorted(parts[args.partition][args.fold]), dtype=int)
    train_idx = np.setdiff1d(np.arange(len(z)), test_idx)
    print(f"smoke fold: partition {args.partition} fold {args.fold}, "
          f"{len(train_idx)} train / {len(test_idx)} test "
          f"({int(z[test_idx].sum())} preterm in test), seed {args.seed}\n")

    grids = P.default_grids()
    opts = {}

    sc = StandardScaler().fit(X[train_idx])
    X_tr = sc.transform(X[train_idx])

    rep = Report()
    test_losses(rep)
    test_leakage(rep, X, ga, z, parts, train_idx, test_idx, grids, opts)
    print()
    test_loss_and_collapse(rep, X_tr, ga[train_idx], z[train_idx], args.seed)
    print()
    test_planted_signal(rep, X, ga, train_idx, test_idx, args.seed)
    test_shuffled_labels(rep, X, ga, z, train_idx, test_idx,
                         meta["preterm_threshold"], grids, opts, args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "data": {k: v for k, v in meta.items() if k != "feature_cols"},
        "partition": args.partition, "fold": args.fold, "seed": args.seed,
        "fold_source": prov,
        "n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
        "smoke_settings": {"tau": SMOKE_TAU, "epochs": SMOKE_EPOCHS, "c": SMOKE_C},
        "criteria": {"planted_max_ratio": PLANTED_MAX_RATIO,
                     "planted_min_drop_days": PLANTED_MIN_DROP_DAYS,
                     "auc_near_half": AUC_NEAR_HALF,
                     "mae_near_const": MAE_NEAR_CONST},
        "results": rep.results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(out / "smoke_results.json", "w") as fh:
        json.dump(payload, fh, indent=2, default=float)

    n_fail = sum(1 for r in rep.results if not r["pass"])
    print(f"\n{'ALL SMOKE TESTS PASSED' if rep.ok else f'{n_fail} SMOKE TEST(S) FAILED'}"
          f"  ({time.time() - t0:.0f}s)  -> {out / 'smoke_results.json'}")
    print("\nSTOP HERE. Read the numbers above before running run_full.py.")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
