#!/usr/bin/env python
"""Grid search over the weighted-loss knobs for the mlp_8x2 regressor.

Fixed by decision, not swept:
  * architecture  mlp_8x2 (width 8, 2 hidden layers) - the preterm-MAE winner
  * tau           259 days, the clinical 37-week definition
  * seed          one seed; this sweep is about (omega, R, s), not seed spread

Swept (doc section 9, widened on s and R):
  * omega  in {1, 1.5, 2, 3}     severity: how much more a preterm error counts
  * R=a/b  in {1, 1.5, 2, 3}     direction: how much worse over-prediction is
  * s      in {3, 7, 14} days    width of the preterm/term transition

omega = 1 switches the severity weight off entirely, which makes s inert, so
those cells are de-duplicated to a single s rather than fitted three times.

Protocol, per cell:
  5-fold StratifiedKFold on the preterm label (same splits every cell, so cells
  are compared on identical data), an inner 15% split of each training fold for
  early stopping, train on L_w, select the best epoch on val L_w.

Scored per fold, all in days and all UNWEIGHTED except where named:
  mae / mae_preterm / mae_term / bias, sensitivity + specificity at tau, and
  the three constant baselines - train mean, train median, and c*, the weighted
  q-quantile that is the optimal constant under this cell's own objective.

c* is the one that matters. Doc section 9: increasing omega or R always improves
preterm MAE for a while, because shifting EVERY prediction down improves it.
The model has only learned something about preterm patients if it beats c* at
the same (omega, R, s). Otherwise the weighting bought a constant shift and a
shifted baseline would have done the job.

Usage:
  python cv_weighted.py --out results/weighted
  python cv_weighted.py --omegas 1 2 --ratios 1 2 --softness 7 --out results/wq
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

from data_preprocess import (load_raw, make_preterm_label, _fit_scale,
                             _apply_features, _apply_target,
                             inverse_transform_gestational_age,
                             TARGET_COLUMN, DEFAULT_DATA_DIR)
from train import GestationalAgeMLP, train as train_model, set_seed, predict_scaled
from preterm_loss import (PRETERM_TAU_DAYS, ab_from_ratio, q_from_ratio,
                          preterm_weights, preterm_weights_np, weighted_pinball_np,
                          make_objective, weighted_quantile, n_eff)


# ------------------------------------------------------------- scoring --
def subgroup_scores(y_true, y_pred, tau, prefix=""):
    """Unweighted errors in days, split by the true preterm label.

    The pair (mae_preterm, mae_term) is the real result - doc section 7. Pooled
    MAE stops being the headline the moment the objective is re-weighted,
    because the objective is no longer the thing pooled MAE measures.
    """
    y, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = p - y
    pt = y < tau
    out = {f"{prefix}mae": float(np.abs(err).mean()),
           f"{prefix}rmse": float(np.sqrt((err ** 2).mean())),
           f"{prefix}bias": float(err.mean()),
           f"{prefix}mae_preterm": float(np.abs(err[pt]).mean()) if pt.any() else np.nan,
           f"{prefix}mae_term": float(np.abs(err[~pt]).mean()) if (~pt).any() else np.nan,
           f"{prefix}bias_preterm": float(err[pt].mean()) if pt.any() else np.nan,
           f"{prefix}bias_term": float(err[~pt].mean()) if (~pt).any() else np.nan}

    # How the regressor behaves if you use it as a preterm classifier by
    # thresholding its output at tau - same construction as train.fold_stats.
    pred_pt = p < tau
    tp = int((pt & pred_pt).sum()); fn = int((pt & ~pred_pt).sum())
    tn = int((~pt & ~pred_pt).sum()); fp = int((~pt & pred_pt).sum())
    out.update({f"{prefix}tp": tp, f"{prefix}fp": fp,
                f"{prefix}tn": tn, f"{prefix}fn": fn,
                f"{prefix}sensitivity": tp / (tp + fn) if tp + fn else np.nan,
                f"{prefix}specificity": tn / (tn + fp) if tn + fp else np.nan})
    return out


# ------------------------------------------------------------------ fit --
def fit_one(X, y_days, tr, inner_val, va, cfg, device, seed, objective, tau,
            omega, s):
    """Train one fold under one cell's objective; return val predictions in days.

    Weights are built in DAYS from the true targets, then attached to the fold
    tensors whose residuals live in SCALED units. That is deliberate and
    consistent: w is a unitless multiplier, so tau and s stay readable in days
    while the optimiser keeps working on the scaled target (doc sections 1, 8).
    """
    scalers = _fit_scale(X[tr], y_days[tr], single_scaler=False,
                         scale_target=True, n_features=X.shape[1])[2]
    nf = X.shape[1]

    def prep(idx):
        return (torch.tensor(_apply_features(X[idx], scalers, nf), dtype=torch.float32,
                             device=device),
                torch.tensor(_apply_target(y_days[idx], scalers, True),
                             dtype=torch.float32, device=device))

    Xtr, ytr = prep(tr)
    Xiv, yiv = prep(inner_val)
    tensors = {"X_train": Xtr, "y_train": ytr, "X_val": Xiv, "y_val": yiv}
    if objective is not None:
        tensors["w_train"] = preterm_weights(
            torch.tensor(y_days[tr], dtype=torch.float32, device=device), omega, s, tau)
        tensors["w_val"] = preterm_weights(
            torch.tensor(y_days[inner_val], dtype=torch.float32, device=device),
            omega, s, tau)

    set_seed(seed)
    model = GestationalAgeMLP(nf, hidden=cfg["width"], n_layers=cfg["depth"],
                              dropout=cfg["dropout"]).to(device)
    _, info = train_model(model, tensors, device,
                          epochs=cfg["epochs"], batch_size=cfg["batch_size"],
                          lr=cfg["lr"], patience=cfg["patience"],
                          lr_patience=cfg["lr_patience"],
                          early_stop=cfg["early_stop"], seed=seed,
                          verbose_every=0, objective=objective)

    Xva = torch.tensor(_apply_features(X[va], scalers, nf), dtype=torch.float32,
                       device=device)
    pred_days = inverse_transform_gestational_age(
        predict_scaled(model, Xva, device), scalers["target_scaler"])
    return np.asarray(pred_days, float).ravel(), info


# ------------------------------------------------------------------ main --
def build_grid(omegas, ratios, softness):
    """Cartesian product, minus the cells that are duplicates by construction.

    omega = 1 makes w identically 1, so s cannot change anything; keeping three
    identical fits would inflate the grid and, worse, make the heatmaps look
    like s has an effect at omega = 1 when it structurally cannot.
    """
    cells, seen = [], set()
    for om in omegas:
        for R in ratios:
            for s in softness:
                key = (om, R, s if om != 1.0 else None)
                if key in seen:
                    continue
                seen.add(key)
                cells.append({"omega": float(om), "ratio": float(R),
                              "softness": float(s)})
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", default="results/weighted")
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0, help="ONE seed, by decision")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--omegas", type=float, nargs="+", default=[1, 1.5, 2, 3])
    ap.add_argument("--ratios", type=float, nargs="+", default=[1, 1.5, 2, 3],
                    help="R = a/b, the over/under-prediction ratio")
    ap.add_argument("--softness", type=float, nargs="+", default=[3, 7, 14],
                    help="s, transition width in days")
    ap.add_argument("--tau", type=float, default=PRETERM_TAU_DAYS,
                    help="clinical, fixed; exposed only for sensitivity checks")
    ap.add_argument("--inner-val", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--lr-patience", type=int, default=40)
    ap.add_argument("--no-early-stop", action="store_true")
    ap.add_argument("--device", default="cpu",
                    help="cpu is faster here: batch 16 on a 23-feature MLP is "
                         "launch-latency bound on a GPU")
    a = ap.parse_args()

    device = torch.device(a.device)
    out = Path(a.out); (out / "preds").mkdir(parents=True, exist_ok=True)
    cfg = {"width": a.width, "depth": a.depth, "epochs": a.epochs,
           "batch_size": a.batch_size, "lr": a.lr, "dropout": a.dropout,
           "patience": a.patience, "lr_patience": a.lr_patience,
           "early_stop": not a.no_early_stop}
    tau = a.tau

    combined, _ = load_raw(a.data_dir)
    feature_names = [c for c in combined.columns if c != TARGET_COLUMN]
    X = combined[feature_names].to_numpy(dtype=float)
    y_days = combined[TARGET_COLUMN].to_numpy(dtype=float)
    is_preterm = make_preterm_label(y_days)

    cells = build_grid(a.omegas, a.ratios, a.softness)
    print(f"n={len(y_days)}  features={X.shape[1]}  "
          f"preterm share={is_preterm.mean():.3f}  tau={tau:.0f} d")
    print(f"model: mlp_{a.width}x{a.depth}   seed: {a.seed}   folds: {a.n_folds}")
    print(f"grid: {len(cells)} cells x {a.n_folds} folds = "
          f"{len(cells) * a.n_folds} fits\n", flush=True)

    # One partition, reused by every cell. Cells differ only in the objective,
    # so any difference between them is the objective and not split luck.
    skf = StratifiedKFold(n_splits=a.n_folds, shuffle=True, random_state=a.seed)
    folds = list(skf.split(X, is_preterm))

    rows = []
    t_start = time.perf_counter()
    for ci, cell in enumerate(cells):
        om, R, s = cell["omega"], cell["ratio"], cell["softness"]
        aa, bb = ab_from_ratio(R)
        q = q_from_ratio(R)
        neutral = (om == 1.0 and R == 1.0)
        # the neutral cell IS plain MAE; run it through the unweighted path so
        # it reproduces the existing mlp_8x2 numbers exactly rather than
        # approximately
        objective = None if neutral else make_objective(aa, bb)
        name = f"om{om:g}_R{R:g}_s{s:g}" + ("_neutral" if neutral else "")

        for k, (tr_outer, va) in enumerate(folds):
            if cfg["early_stop"]:
                tr, inner_val = train_test_split(
                    tr_outer, test_size=a.inner_val, random_state=a.seed,
                    stratify=is_preterm[tr_outer])
            else:
                tr, inner_val = tr_outer, np.array([], dtype=int)

            t0 = time.perf_counter()
            pred, info = fit_one(X, y_days, tr, inner_val, va, cfg, device,
                                 a.seed, objective, tau, om, s)
            fit_s = time.perf_counter() - t0

            # ---- the three constant baselines, from the SAME rows ----
            w_tr = preterm_weights_np(y_days[tr], om, s, tau)
            consts = {"mean":   float(np.mean(y_days[tr])),
                      "median": float(np.median(y_days[tr])),
                      "cstar":  weighted_quantile(y_days[tr], q, w_tr)}

            w_va = preterm_weights_np(y_days[va], om, s, tau)
            rec = {"cell": name, "omega": om, "ratio": R, "softness": s,
                   "a": aa, "b": bb, "q": q, "tau": tau,
                   "seed": a.seed, "fold": k,
                   "n_train": len(tr), "n_val": len(va),
                   "n_preterm_val": int(is_preterm[va].sum()),
                   "n_eff_train": n_eff(w_tr),
                   "best_epoch": info.get("best_epoch", np.nan),
                   "monitored": info.get("monitored", ""),
                   "fit_seconds": round(fit_s, 2),
                   # the weighted objective on the val fold, same weights
                   "wloss": weighted_pinball_np(pred, y_days[va], w_va, aa, bb),
                   **subgroup_scores(y_days[va], pred, tau)}

            for bname, c in consts.items():
                cpred = np.full(len(va), c)
                rec[f"{bname}_const"] = c
                rec[f"{bname}_wloss"] = weighted_pinball_np(
                    cpred, y_days[va], w_va, aa, bb)
                rec.update(subgroup_scores(y_days[va], cpred, tau, prefix=f"{bname}_"))

            # the degenerate check of doc section 9, as a column not a footnote
            rec["skill_vs_cstar_preterm"] = rec["cstar_mae_preterm"] - rec["mae_preterm"]
            rec["skill_vs_cstar_wloss"] = rec["cstar_wloss"] - rec["wloss"]
            rec["beats_cstar_preterm"] = bool(rec["mae_preterm"] < rec["cstar_mae_preterm"])
            rec["beats_cstar_wloss"] = bool(rec["wloss"] < rec["cstar_wloss"])
            rows.append(rec)

            np.savez_compressed(out / "preds" / f"{name}_f{k}.npz",
                                idx=va, y_true=y_days[va], y_pred=pred,
                                w_val=w_va, cstar=consts["cstar"])

        done = [r for r in rows if r["cell"] == name]
        print(f"[{ci + 1:>2}/{len(cells)}] {name:<22s} "
              f"mae={np.mean([r['mae'] for r in done]):6.2f}  "
              f"pt={np.mean([r['mae_preterm'] for r in done]):6.2f}  "
              f"term={np.mean([r['mae_term'] for r in done]):6.2f}  "
              f"bias={np.mean([r['bias'] for r in done]):+6.2f}  "
              f"c*={np.mean([r['cstar_const'] for r in done]):6.1f}d  "
              f"vs c*={np.mean([r['skill_vs_cstar_preterm'] for r in done]):+6.2f}",
              flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "cv_weighted_folds.csv", index=False)

    # mean over the 5 folds. numeric_only keeps the bool skill flags (they
    # average to "fraction of folds that beat c*") and drops the string columns.
    summ = df.groupby(["cell", "omega", "ratio", "softness"],
                      as_index=False).mean(numeric_only=True)
    summ.to_csv(out / "cv_weighted_cells.csv", index=False)

    (out / "config.json").write_text(json.dumps({
        "task": "regression, weighted loss (severity x direction)",
        "objective": "L_w = sum_i w_i (a r_i^+ + b r_i^-) / sum_i w_i",
        "weights": "w_i = 1 + (omega-1) sigmoid((tau - y_i)/s), from y only",
        "gauge": "a + b = 2, a >= b; R = a/b; q = b/(a+b) = 1/(1+R)",
        "target": TARGET_COLUMN, "units": "days", "tau_days": tau,
        "arch": f"mlp_{a.width}x{a.depth}", "seed": a.seed, "n_folds": a.n_folds,
        "omegas": a.omegas, "ratios": a.ratios, "softness": a.softness,
        "n_cells": len(cells), "n_rows": int(len(y_days)),
        "fold_val_idx": [va.tolist() for _, va in folds], **cfg}, indent=2))

    print(f"\ntotal {time.perf_counter() - t_start:.0f}s -> {out}")
    print("\nbest 8 cells by mean preterm MAE:")
    cols = ["cell", "mae", "mae_preterm", "mae_term", "bias",
            "sensitivity", "specificity", "skill_vs_cstar_preterm"]
    print(summ.sort_values("mae_preterm")[cols].head(8).round(3).to_string(index=False))
    print("\nnext: python plots_weighted.py --dir", out)


if __name__ == "__main__":
    main()
