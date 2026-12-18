#!/usr/bin/env python
"""Stratified repeated k-fold CV over the width x depth grid, against the
constant-prediction baselines.

This drives the real training loop from train.py -- it does not reimplement it.
What it adds over compare_models.py is that every number comes from k folds x
several seeds instead of one split of 135 rows.

Three things this is careful about, all of which matter at n=135:

  * Stratification is on the PRETERM FLAG, matching data_preprocess.preprocess.
    With a ~31% base rate, an unstratified fold can swing the preterm share a
    long way and the fold scores move with it.
  * Scalers are refit inside every fold, on the inner-training rows only. The
    saved feature_scaler.pkl was fit on one particular split -- reusing it here
    would leak that split's statistics into every fold.
  * Early stopping needs a validation set that is NOT the fold being scored, so
    each outer fold carves an inner train/val split out of its own training
    rows. Scoring on the same fold that chose the epoch is leakage, and at this
    sample size it is not a small effect.

Metrics are reported in DAYS, not scaled units.

  python cv_mlp.py --widths 8 16 64 128 --layers 1 2 --seeds 0 1 2 3 4
"""
import argparse, json, time, sys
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


def score_days(y_true, y_pred):
    """All errors in days. r2 is against the validation fold's own mean, so the
    'mean' baseline lands slightly below 0 -- that is correct, not a bug."""
    err = np.asarray(y_pred, float) - np.asarray(y_true, float)
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return {"rmse": float(np.sqrt(np.mean(err ** 2))),
            "mae": float(np.mean(np.abs(err))),
            "medae": float(np.median(np.abs(err))),
            "bias": float(np.mean(err)),
            "abs_bias": float(abs(np.mean(err))),
            "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")}


def fit_one(X, y_days, tr, inner_val, va, hidden, layers, cfg, device, seed):
    """Scale on inner-train, fit, return validation predictions in days."""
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

    set_seed(seed)
    model = GestationalAgeMLP(nf, hidden=hidden, n_layers=layers,
                              dropout=cfg["dropout"]).to(device)
    _, info = train_model(model, tensors, device,
                          epochs=cfg["epochs"], batch_size=cfg["batch_size"],
                          lr=cfg["lr"], patience=cfg["patience"],
                          lr_patience=cfg["lr_patience"],
                          early_stop=cfg["early_stop"], seed=seed, verbose_every=0)

    Xva = torch.tensor(_apply_features(X[va], scalers, nf), dtype=torch.float32,
                       device=device)
    pred_scaled = predict_scaled(model, Xva, device)
    pred_days = inverse_transform_gestational_age(pred_scaled, scalers["target_scaler"])
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return np.asarray(pred_days, float).ravel(), info, n_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", default="results/cv")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--widths", type=int, nargs="+", default=[8, 16, 64, 128])
    ap.add_argument("--layers", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--inner-val", type=float, default=0.15,
                    help="share of each outer training fold held out for early stopping")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--lr-patience", type=int, default=40)
    ap.add_argument("--no-early-stop", action="store_true",
                    help="train the full --epochs and skip the inner split; "
                         "gives the model ~15%% more training rows but no "
                         "principled stopping point")
    ap.add_argument("--device", default="cpu",
                    help="cpu is genuinely faster here: batch 16 on a 23-feature "
                         "MLP is launch-latency bound on a GPU")
    ap.add_argument("--tag", default="all")
    a = ap.parse_args()

    device = torch.device(a.device)
    out = Path(a.out); (out / "preds").mkdir(parents=True, exist_ok=True)
    cfg = {"epochs": a.epochs, "batch_size": a.batch_size, "lr": a.lr,
           "dropout": a.dropout, "patience": a.patience,
           "lr_patience": a.lr_patience, "early_stop": not a.no_early_stop}

    combined, _ = load_raw(a.data_dir)
    feature_names = [c for c in combined.columns if c != TARGET_COLUMN]
    X = combined[feature_names].to_numpy(dtype=float)
    y_days = combined[TARGET_COLUMN].to_numpy(dtype=float)
    is_preterm = make_preterm_label(y_days)

    print(f"n={len(y_days)}  features={X.shape[1]}  "
          f"preterm share={is_preterm.mean():.3f}")
    print(f"y days: mean={y_days.mean():.1f} sd={y_days.std():.1f} "
          f"range=[{y_days.min():.0f}, {y_days.max():.0f}]")
    grid = [(w, l) for l in a.layers for w in a.widths]
    print(f"grid: {len(grid)} architectures x {len(a.seeds)} seeds x "
          f"{a.n_folds} folds = {len(grid) * len(a.seeds) * a.n_folds} fits\n",
          flush=True)

    rows, fold_log = [], {}
    for seed in a.seeds:
        # stratified on the preterm flag, matching data_preprocess.preprocess
        skf = StratifiedKFold(n_splits=a.n_folds, shuffle=True, random_state=seed)
        folds = list(skf.split(X, is_preterm))
        fold_log[str(seed)] = [va.tolist() for _, va in folds]

        for k, (tr_outer, va) in enumerate(folds):
            if cfg["early_stop"]:
                tr, inner_val = train_test_split(
                    tr_outer, test_size=a.inner_val, random_state=seed,
                    stratify=is_preterm[tr_outer])
            else:
                tr, inner_val = tr_outer, np.array([], dtype=int)

            # ---- constant baselines, from the SAME rows the models fit on ----
            for bname, const in (("mean", float(np.mean(y_days[tr]))),
                                 ("median", float(np.median(y_days[tr])))):
                pred = np.full(len(va), const)
                np.savez_compressed(out / "preds" / f"{bname}_s{seed}_f{k}.npz",
                                    idx=va, y_true=y_days[va], y_pred=pred)
                rows.append({"model": bname, "width": np.nan, "depth": np.nan,
                             "n_params": 0, "seed": seed, "fold": k,
                             "n_train": len(tr), "n_val": len(va),
                             "fit_seconds": 0.0, "best_epoch": np.nan,
                             **score_days(y_days[va], pred)})

            # ---- the width x depth grid ----
            for (w, l) in grid:
                name = f"mlp_{w}x{l}"
                t0 = time.perf_counter()
                pred, info, n_params = fit_one(X, y_days, tr, inner_val, va,
                                               w, l, cfg, device, seed)
                fit_s = time.perf_counter() - t0
                np.savez_compressed(out / "preds" / f"{name}_s{seed}_f{k}.npz",
                                    idx=va, y_true=y_days[va], y_pred=pred)
                rec = {"model": name, "width": w, "depth": l, "n_params": n_params,
                       "seed": seed, "fold": k, "n_train": len(tr), "n_val": len(va),
                       "fit_seconds": round(fit_s, 2),
                       "best_epoch": info.get("best_epoch", np.nan),
                       **score_days(y_days[va], pred)}
                rows.append(rec)
                print(f"  s{seed} f{k} {name:>12s}  mae={rec['mae']:6.2f}d  "
                      f"rmse={rec['rmse']:6.2f}d  r2={rec['r2']:+.3f}  "
                      f"({fit_s:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / f"cv_results_{a.tag}.csv", index=False)
    (out / f"folds_{a.tag}.json").write_text(json.dumps(fold_log))
    (out / f"config_{a.tag}.json").write_text(json.dumps({
        "task": "regression", "target": TARGET_COLUMN, "units": "days",
        "n_samples": int(len(y_days)), "n_features": int(X.shape[1]),
        "stratified_on": "preterm_flag", "preterm_share": float(is_preterm.mean()),
        "seeds": a.seeds, "n_folds": a.n_folds, "inner_val": a.inner_val,
        "widths": a.widths, "layers": a.layers, **cfg,
        "device": str(device), "torch": torch.__version__,
        "python": sys.version.split()[0],
    }, indent=2))

    print(f"\nwrote {len(rows)} rows -> {out}/cv_results_{a.tag}.csv")
    best = (df.groupby("model")["mae"].mean().sort_values())
    print("\nmean MAE (days) over all folds and seeds:")
    for m, v in best.items():
        print(f"  {m:>12s}  {v:6.2f}")


if __name__ == "__main__":
    main()
