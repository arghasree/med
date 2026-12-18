#!/usr/bin/env python
"""
Train a dense MLP to regress gestational age from the PTB / NPTB questionnaire.

Runs on the output of `data_preprocess.py`, so the rows this sees are already
split (stratified on the preterm flag) and min-max scaled with a scaler fitted
on the training fold only.

The architecture requested
--------------------------
    4 hidden layers x 512 units, ReLU, dropout 0.3 after each,
    single linear output (regression), MAE loss.

    Linear(23 -> 512) ReLU Dropout(0.3)
    Linear(512 -> 512) ReLU Dropout(0.3)      x3
    Linear(512 -> 1)                          no activation

That is ~800k parameters fitted to 87 training rows -- roughly 9,000
parameters per example. The dropout is what keeps it from simply memorising
the fold, and the figures this script writes are built to show whether it
succeeded: `training_curves.png` plots the train/val gap epoch by epoch, and
`baseline.png` puts the model next to the constant predictors from
`data_preprocess.py`. A model that cannot beat "always predict the training
median" has learned nothing, no matter how low its training loss went.

Two numbers per fold, and why
-----------------------------
The loss is MAE on the SCALED target, which is what the optimiser minimises.
Every reported figure is also given in DAYS, obtained by multiplying by
`days_per_scaled_unit` (101.0 here). The two are the same number in different
units because min-max scaling is linear -- if they ever disagree, something
upstream has changed.

Training loss is recorded twice per epoch:
  * `train_loss`     -- the running average over the epoch with dropout ON,
                        which is what the gradients actually saw.
  * `train_mae`      -- a second pass in eval mode, dropout OFF.
The second is the one comparable to the validation number. Plotting only the
first makes dropout look like underfitting.

Model selection
---------------
The best epoch is always the one that gets saved: the weights from the best
monitored epoch are restored before anything is saved or scored, so the test
fold is touched exactly once, at the end. With a validation fold the monitored
quantity is the validation MAE and early stopping is available. Without one
(`--val-size 0`) there is nothing held out, so selection falls back to the
training MAE -- still the best epoch rather than the last, but chosen on data
the model was fit to; the report says which was used.

Outputs
-------
    models/mlp_gestational_age.pt   weights + architecture + scaler constants
    models/history.csv              per-epoch losses and learning rate
    models/metrics.json             every statistic in the printed report
    models/predictions.csv          per-row predictions in days, all folds
    figures/overview.png            one-page summary; start here
    figures/training_curves.png     loss, learning rate, train/val gap
    figures/predictions.png         predicted vs actual, per fold
    figures/residuals.png           residual structure and error distribution
    figures/baseline.png            model vs the constant-prediction baselines

Running it
----------
    python train.py
    python train.py --epochs 1000 --patience 100
    python train.py --val-size 0 --no-early-stop     # notebook-style, no val

    from train import load_model, predict_days
    model, meta = load_model("models/mlp_gestational_age.pt")
    predict_days(model, X_scaled, meta)

On a cluster this belongs in a job rather than on the login node; see
`run_train.sh`.
"""

import argparse
import json
import os
import random
import sys
import time

# 87 rows and 800k parameters: threaded BLAS buys nothing here, and the
# cluster's libblis aborts outright when it cannot get the thread count it
# asked for on a shared login node. Must precede the numpy/torch import.
# An explicit setting from the caller is left alone.
for _var in ("OMP_NUM_THREADS", "BLIS_NUM_THREADS", "MKL_NUM_THREADS",
             "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

import matplotlib
matplotlib.use("Agg")          # no display on a compute node; must precede pyplot
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from data_preprocess import (
    preprocess,
    inverse_transform_gestational_age,
    days_per_scaled_unit,
    DEFAULT_DATA_DIR,
    DEFAULT_SEED,
    DEFAULT_TEST_SIZE,
    PRETERM_THRESHOLD_DAYS,
)

# --------------------------------------------------------------------------
# Defaults -- the requested architecture
# --------------------------------------------------------------------------

HIDDEN_UNITS = 512
N_HIDDEN_LAYERS = 4
DROPOUT = 0.3
DEFAULT_EPOCHS = 100
DEFAULT_BATCH_SIZE = 16
DEFAULT_LR = 1e-3
DEFAULT_PATIENCE = 100         # early-stopping patience, in epochs
DEFAULT_LR_PATIENCE = 40       # ReduceLROnPlateau patience
DEFAULT_VAL_SIZE = 0.15
MIN_LR = 1e-6

FOLDS = ("train", "val", "test")

# --------------------------------------------------------------------------
# Appearance -- matches visualize.py
# --------------------------------------------------------------------------

COLOR_TRAIN = "#0072B2"     # blue
COLOR_VAL = "#E69F00"       # orange
COLOR_TEST = "#D55E00"      # vermillion
COLOR_ACCENT = "#009E73"    # green, for reference lines
COLOR_MUTED = "#999999"
COLOR_PRETERM = "#D55E00"
COLOR_TERM = "#0072B2"

FOLD_COLOR = {"train": COLOR_TRAIN, "val": COLOR_VAL, "test": COLOR_TEST}
FOLD_MARKER = {"train": "o", "val": "s", "test": "X"}
FOLD_ALPHA = {"train": 0.45, "val": 0.75, "test": 0.95}
FOLD_SIZE = {"train": 40, "val": 52, "test": 85}

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "axes.axisbelow": True,
    "legend.frameon": False,
})


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

class GestationalAgeMLP(nn.Module):
    """
    Dense regressor: `n_layers` hidden blocks of (Linear -> ReLU -> Dropout),
    then one linear unit. No output activation -- the target is a scaled
    continuous value and squashing it would cap the reachable range.
    """

    def __init__(self, n_features, hidden=HIDDEN_UNITS,
                 n_layers=N_HIDDEN_LAYERS, dropout=DROPOUT):
        super().__init__()
        layers = []
        in_dim = n_features
        for _ in range(n_layers):
            layers += [nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout)]
            in_dim = hidden
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def set_seed(seed):
    """Seed every generator the run touches, so a rerun reproduces the report."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def _batches(n, batch_size, generator):
    """Shuffled index batches for one epoch."""
    order = torch.randperm(n, generator=generator)
    for start in range(0, n, batch_size):
        yield order[start:start + batch_size]


@torch.no_grad()
def evaluate(model, X, y, loss_fn):
    """MAE on the scaled target with dropout OFF. Returns nan for an empty fold."""
    if len(X) == 0:
        return float("nan")
    was_training = model.training
    model.eval()
    value = float(loss_fn(model(X), y).item())
    if was_training:
        model.train()
    return value


@torch.no_grad()
def evaluate_weighted(model, X, y, w, objective):
    """The weighted objective on a fold, dropout OFF. nan for an empty fold."""
    if len(X) == 0:
        return float("nan")
    was_training = model.training
    model.eval()
    value = float(objective(model(X), y, w).item())
    if was_training:
        model.train()
    return value


def train(model, tensors, device, epochs, batch_size, lr, patience,
          lr_patience, early_stop, seed, verbose_every=25, objective=None):
    """
    Fit the model, monitoring the validation fold when there is one and the
    training MAE otherwise.

    Returns (history, info). `history` has one entry per epoch;
    `info` records which epoch was kept and why training stopped.
    The model is left holding the BEST weights, not the last ones.

    `objective` is optional. Left None, this is exactly the original
    unweighted-MAE trainer and every existing caller is unaffected. Passed a
    callable `(pred, target, weight) -> scalar` (see preterm_loss.make_objective)
    together with `w_train` / `w_val` in `tensors`, the loop trains on that
    objective AND selects the best epoch on it. Those two must move together:
    training on L_w while selecting on unweighted MAE would select against the
    very objective being optimised (doc section 7). Unweighted MAE keeps being
    computed and recorded either way, so `history` and every downstream report
    still carry plain MAE in days.
    """
    X_train, y_train = tensors["X_train"], tensors["y_train"]
    X_val, y_val = tensors["X_val"], tensors["y_val"]
    has_val = len(X_val) > 0

    weighted = objective is not None
    if weighted:
        w_train, w_val = tensors["w_train"], tensors["w_val"]

    loss_fn = nn.L1Loss()                     # MAE, as requested
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=lr_patience, min_lr=MIN_LR
    )

    generator = torch.Generator(device="cpu").manual_seed(seed)

    history = {k: [] for k in ("epoch", "train_loss", "train_mae", "val_mae", "lr")}
    if weighted:
        history["train_obj"], history["val_obj"] = [], []
    best_score = float("inf")
    best_epoch = -1
    best_state = None
    since_best = 0
    stopped_early = False

    n = len(X_train)
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for idx in _batches(n, batch_size, generator):
            idx = idx.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(X_train[idx])
            loss = (objective(pred, y_train[idx], w_train[idx]) if weighted
                    else loss_fn(pred, y_train[idx]))
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * len(idx)
            seen += len(idx)

        train_loss = running / max(seen, 1)              # dropout ON
        train_mae = evaluate(model, X_train, y_train, loss_fn)   # dropout OFF
        val_mae = evaluate(model, X_val, y_val, loss_fn) if has_val else float("nan")

        # Selection monitors the validation fold when one exists; otherwise
        # it falls back to the training MAE, which is weaker evidence but still
        # picks a best epoch rather than blindly keeping the last one.
        # Under a weighted objective the same rule applies to L_w instead --
        # selecting on unweighted MAE would fight the objective.
        if weighted:
            train_obj = evaluate_weighted(model, X_train, y_train, w_train, objective)
            val_obj = (evaluate_weighted(model, X_val, y_val, w_val, objective)
                       if has_val else float("nan"))
            monitored = val_obj if has_val else train_obj
        else:
            monitored = val_mae if has_val else train_mae
        scheduler.step(monitored)

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_mae"].append(train_mae)
        history["val_mae"].append(val_mae)
        history["lr"].append(optimizer.param_groups[0]["lr"])
        if weighted:
            history["train_obj"].append(train_obj)
            history["val_obj"].append(val_obj)

        if monitored < best_score - 1e-6:
            best_score, best_epoch, since_best = monitored, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            since_best += 1

        if verbose_every and (epoch % verbose_every == 0 or epoch == 1):
            msg = (f"  epoch {epoch:>4}/{epochs}  "
                   f"train(dropout) {train_loss:.4f}  train {train_mae:.4f}")
            if has_val:
                msg += f"  val {val_mae:.4f}"
            msg += f"  lr {optimizer.param_groups[0]['lr']:.2e}"
            print(msg, flush=True)

        if early_stop and has_val and since_best >= patience:
            stopped_early = True
            print(f"  early stop at epoch {epoch}: no validation improvement "
                  f"for {patience} epochs (best was epoch {best_epoch})")
            break

    elapsed = time.time() - t0

    restored = False
    if best_state is not None:
        model.load_state_dict(best_state)
        restored = True

    info = {
        "epochs_run": len(history["epoch"]),
        "epochs_requested": epochs,
        "best_epoch": best_epoch,
        "best_monitored_scaled": best_score,
        "monitored": (("val_obj" if has_val else "train_obj") if weighted
                      else ("val_mae" if has_val else "train_mae")),
        "weighted_objective": weighted,
        "restored_best_weights": restored,
        "stopped_early": stopped_early,
        "seconds": elapsed,
        "final_lr": history["lr"][-1] if history["lr"] else lr,
    }
    return history, info


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------

@torch.no_grad()
def predict_scaled(model, X, device):
    if len(X) == 0:
        return np.array([])
    model.eval()
    X_t = torch.as_tensor(np.asarray(X, dtype=np.float32), device=device)
    return model(X_t).cpu().numpy().ravel()


def fold_stats(y_true_days, y_pred_days, train_mean, train_median, span):
    """
    Every number the report quotes for one fold.

    Errors are given in days. `mae_scaled` is the same quantity divided by the
    day-span, i.e. the loss the optimiser actually saw.
    """
    err = y_pred_days - y_true_days
    abs_err = np.abs(err)
    mae = float(abs_err.mean())
    ss_res = float((err ** 2).sum())
    ss_tot = float(((y_true_days - y_true_days.mean()) ** 2).sum())

    # Correlation is undefined if a fold's predictions are constant, which is a
    # real failure mode here: a collapsed network predicts the same day for all.
    if y_pred_days.std() > 1e-9 and y_true_days.std() > 1e-9:
        pearson = float(np.corrcoef(y_true_days, y_pred_days)[0, 1])
    else:
        pearson = float("nan")

    mae_mean = float(np.abs(y_true_days - train_mean).mean())
    mae_median = float(np.abs(y_true_days - train_median).mean())

    # The preterm label is a threshold on the regression output, not a separate
    # head; this is how the regressor would behave if used as a classifier.
    true_pt = y_true_days < PRETERM_THRESHOLD_DAYS
    pred_pt = y_pred_days < PRETERM_THRESHOLD_DAYS
    tp = int((true_pt & pred_pt).sum())
    tn = int((~true_pt & ~pred_pt).sum())
    fp = int((~true_pt & pred_pt).sum())
    fn = int((true_pt & ~pred_pt).sum())

    return {
        "n": int(len(y_true_days)),
        "mae_days": mae,
        "mae_scaled": mae / span,
        "rmse_days": float(np.sqrt((err ** 2).mean())),
        "medae_days": float(np.median(abs_err)),
        "max_abs_err_days": float(abs_err.max()),
        "bias_days": float(err.mean()),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "pearson_r": pearson,
        "within_7_days": float((abs_err <= 7).mean()),
        "within_14_days": float((abs_err <= 14).mean()),
        "pred_min_days": float(y_pred_days.min()),
        "pred_max_days": float(y_pred_days.max()),
        "pred_std_days": float(y_pred_days.std()),
        "true_std_days": float(y_true_days.std()),
        "baseline_mean_mae_days": mae_mean,
        "baseline_median_mae_days": mae_median,
        "beats_mean_baseline": bool(mae < mae_mean),
        "beats_median_baseline": bool(mae < mae_median),
        "improvement_over_median_pct": float(100.0 * (mae_median - mae) / mae_median),
        "preterm_accuracy": float((true_pt == pred_pt).mean()),
        "preterm_sensitivity": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "preterm_specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "preterm_confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def collect_results(model, d, device):
    """Predictions in days plus the full statistic set, per fold."""
    span = days_per_scaled_unit(d["target_scaler"])
    train_mean = float(d["y_train_days"].mean())
    train_median = float(np.median(d["y_train_days"]))

    results = {}
    for fold in FOLDS:
        X = d[f"X_{fold}"]
        if len(X) == 0:
            continue
        pred_scaled = predict_scaled(model, X, device)
        pred_days = (inverse_transform_gestational_age(pred_scaled, d["target_scaler"])
                     if d["scale_target"] else pred_scaled)
        true_days = np.asarray(d[f"y_{fold}_days"], dtype=float)
        results[fold] = {
            "pred_scaled": pred_scaled,
            "pred_days": pred_days,
            "true_days": true_days,
            "preterm": np.asarray(d[f"preterm_{fold}"], dtype=int),
            "stats": fold_stats(true_days, pred_days, train_mean, train_median, span),
        }
    return results, {"train_mean_days": train_mean, "train_median_days": train_median,
                     "days_per_scaled_unit": span}


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def summarize(results, baselines, info, arch, cfg):
    lines = []
    span = baselines["days_per_scaled_unit"]

    lines.append("=== Model ===")
    lines.append(f"  architecture      : {arch['n_layers']} hidden layers x "
                 f"{arch['hidden']} units, ReLU, dropout {arch['dropout']}")
    lines.append(f"  output            : 1 linear unit (regression)")
    lines.append(f"  loss              : MAE (L1) on the scaled target")
    lines.append(f"  parameters        : {arch['n_parameters']:,} "
                 f"({arch['n_parameters'] / max(arch['n_train'], 1):,.0f} per training row)")
    lines.append(f"  optimiser         : Adam, lr {cfg['lr']:g} -> {info['final_lr']:.2e} "
                 f"(ReduceLROnPlateau)")
    lines.append(f"  batch size        : {cfg['batch_size']}")
    lines.append(f"  device            : {cfg['device']}")

    lines.append("")
    lines.append("=== Training ===")
    lines.append(f"  epochs run        : {info['epochs_run']} of {info['epochs_requested']}"
                 f"{'  (stopped early)' if info['stopped_early'] else ''}")
    lines.append(f"  monitored         : {info['monitored']}")
    if info["restored_best_weights"]:
        fold = "validation fold" if info["monitored"] == "val_mae" else "training fold"
        lines.append(f"  weights kept      : best epoch {info['best_epoch']} "
                     f"({info['best_monitored_scaled'] * span:.2f} days on the "
                     f"{fold})")
    else:
        lines.append("  weights kept      : final epoch (no epoch scored better)")
    lines.append(f"  wall time         : {info['seconds']:.1f} s")

    lines.append("")
    lines.append("=== Accuracy (gestational age in days) ===")
    lines.append(f"  {'fold':<8}{'n':>5}{'MAE':>9}{'scaled':>9}{'RMSE':>9}"
                 f"{'MedAE':>9}{'max':>8}{'bias':>8}{'R2':>8}{'r':>7}")
    for fold in FOLDS:
        if fold not in results:
            continue
        s = results[fold]["stats"]
        lines.append(
            f"  {fold:<8}{s['n']:>5}{s['mae_days']:>9.2f}{s['mae_scaled']:>9.4f}"
            f"{s['rmse_days']:>9.2f}{s['medae_days']:>9.2f}{s['max_abs_err_days']:>8.1f}"
            f"{s['bias_days']:>+8.2f}{s['r2']:>8.3f}{s['pearson_r']:>7.3f}"
        )
    lines.append("  MAE and scaled are the same number; scaled = MAE / "
                 f"{span:.1f} days per unit.")

    lines.append("")
    lines.append("=== Against the constant-prediction baselines ===")
    lines.append(f"  {'fold':<8}{'model MAE':>11}{'mean':>9}{'median':>9}"
                 f"{'vs median':>12}{'verdict':>12}")
    for fold in FOLDS:
        if fold not in results:
            continue
        s = results[fold]["stats"]
        verdict = "better" if s["beats_median_baseline"] else "NO BETTER"
        lines.append(
            f"  {fold:<8}{s['mae_days']:>11.2f}{s['baseline_mean_mae_days']:>9.2f}"
            f"{s['baseline_median_mae_days']:>9.2f}"
            f"{s['improvement_over_median_pct']:>+11.1f}%{verdict:>12}"
        )
    lines.append(f"  baselines predict {baselines['train_mean_days']:.1f} d (mean) / "
                 f"{baselines['train_median_days']:.1f} d (median) for every row.")

    lines.append("")
    lines.append("=== Error distribution ===")
    lines.append(f"  {'fold':<8}{'within 7 d':>12}{'within 14 d':>13}"
                 f"{'pred spread':>13}{'true spread':>13}")
    for fold in FOLDS:
        if fold not in results:
            continue
        s = results[fold]["stats"]
        lines.append(
            f"  {fold:<8}{100 * s['within_7_days']:>11.0f}%"
            f"{100 * s['within_14_days']:>12.0f}%"
            f"{s['pred_std_days']:>12.1f}d{s['true_std_days']:>12.1f}d"
        )
    lines.append("  A predicted spread far below the true spread means the network "
                 "is hedging toward the mean.")

    lines.append("")
    lines.append(f"=== As a preterm classifier (threshold {PRETERM_THRESHOLD_DAYS} days) ===")
    lines.append(f"  {'fold':<8}{'accuracy':>10}{'sensitivity':>13}{'specificity':>13}"
                 f"{'tp':>5}{'fp':>5}{'tn':>5}{'fn':>5}")
    for fold in FOLDS:
        if fold not in results:
            continue
        s = results[fold]["stats"]
        c = s["preterm_confusion"]
        lines.append(
            f"  {fold:<8}{100 * s['preterm_accuracy']:>9.1f}%"
            f"{100 * s['preterm_sensitivity']:>12.1f}%"
            f"{100 * s['preterm_specificity']:>12.1f}%"
            f"{c['tp']:>5}{c['fp']:>5}{c['tn']:>5}{c['fn']:>5}"
        )
    lines.append("  This is the regression output thresholded, not a trained "
                 "classifier; it is here because the cohort is defined that way.")

    # The headline reading, so the report does not need interpreting.
    lines.append("")
    lines.append("=== Reading ===")
    if "test" in results:
        s = results["test"]["stats"]
        gap = (results["test"]["stats"]["mae_days"]
               - results["train"]["stats"]["mae_days"])
        lines.append(f"  test MAE {s['mae_days']:.2f} days vs "
                     f"{s['baseline_median_mae_days']:.2f} for the median baseline "
                     f"({s['improvement_over_median_pct']:+.1f}%).")
        lines.append(f"  train-to-test gap: {gap:+.2f} days "
                     f"({'overfitting' if gap > 3 else 'no large gap'}).")
        if not s["beats_median_baseline"]:
            lines.append("  The model does not beat a constant prediction on the test "
                         "fold. With 87 training rows and 23 questionnaire items that "
                         "is the expected outcome, not a bug in this script -- see the "
                         "PCA report from visualize.py.")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def _days_axis(ax, span, label="days"):
    """Mirror a scaled-loss axis in days on the right-hand side."""
    sec = ax.secondary_yaxis("right", functions=(lambda v: v * span,
                                                 lambda v: v / span))
    sec.set_ylabel(label)
    return sec


def panel_loss(ax, history, info, span, log=True):
    """The training curve: what the optimiser saw, and what it generalised to."""
    ep = history["epoch"]
    ax.plot(ep, history["train_loss"], color=COLOR_TRAIN, alpha=0.35, lw=1.2,
            label="train (dropout on)")
    ax.plot(ep, history["train_mae"], color=COLOR_TRAIN, lw=1.8,
            label="train (dropout off)")
    if np.isfinite(history["val_mae"]).any():
        ax.plot(ep, history["val_mae"], color=COLOR_VAL, lw=1.8, label="validation")
    if info["best_epoch"] > 0:
        ax.axvline(info["best_epoch"], color=COLOR_ACCENT, ls="--", lw=1.2,
                   label=f"best epoch ({info['best_epoch']})")
    ax.set_xlabel("epoch")
    ax.set_ylabel("MAE (scaled target)")
    if log:
        ax.set_yscale("log")
    ax.set_title("Loss")
    ax.legend(fontsize=8, loc="upper right")
    _days_axis(ax, span, "MAE (days)")


def panel_gap(ax, history, info, span):
    """Validation minus training MAE. Rising = memorising the training fold."""
    ep = np.asarray(history["epoch"])
    train = np.asarray(history["train_mae"]) * span
    val = np.asarray(history["val_mae"]) * span
    if not np.isfinite(val).any():
        ax.text(0.5, 0.5, "no validation fold\n(--val-size 0)", ha="center",
                va="center", transform=ax.transAxes, color=COLOR_MUTED)
        ax.set_title("Generalisation gap")
        return
    gap = val - train
    ax.plot(ep, gap, color=COLOR_TEST, lw=1.6)
    ax.axhline(0, color=COLOR_MUTED, lw=1)
    ax.fill_between(ep, 0, gap, where=gap > 0, color=COLOR_TEST, alpha=0.15)
    if info["best_epoch"] > 0:
        ax.axvline(info["best_epoch"], color=COLOR_ACCENT, ls="--", lw=1.2)
    ax.set_xlabel("epoch")
    ax.set_ylabel("val MAE - train MAE (days)")
    ax.set_title("Generalisation gap")


def panel_lr(ax, history):
    ax.plot(history["epoch"], history["lr"], color=COLOR_ACCENT, lw=1.6,
            drawstyle="steps-post")
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("learning rate")
    ax.set_title("Learning rate (ReduceLROnPlateau)")


def panel_pred_vs_actual(ax, results, folds=FOLDS, title="Predicted vs actual"):
    lo = min(min(results[f]["true_days"].min(), results[f]["pred_days"].min())
             for f in folds if f in results)
    hi = max(max(results[f]["true_days"].max(), results[f]["pred_days"].max())
             for f in folds if f in results)
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad

    ax.plot([lo, hi], [lo, hi], color=COLOR_MUTED, lw=1, zorder=1)
    ax.fill_between([lo, hi], [lo - 7, hi - 7], [lo + 7, hi + 7],
                    color=COLOR_MUTED, alpha=0.12, zorder=0, label="+/- 7 days")
    ax.axvline(PRETERM_THRESHOLD_DAYS, color=COLOR_PRETERM, ls=":", lw=1)
    ax.axhline(PRETERM_THRESHOLD_DAYS, color=COLOR_PRETERM, ls=":", lw=1)

    for fold in folds:
        if fold not in results:
            continue
        r = results[fold]
        ax.scatter(r["true_days"], r["pred_days"], s=FOLD_SIZE[fold],
                   marker=FOLD_MARKER[fold], alpha=FOLD_ALPHA[fold],
                   color=FOLD_COLOR[fold], edgecolor="white", linewidth=0.5,
                   label=f"{fold} (MAE {r['stats']['mae_days']:.1f} d)", zorder=3)

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("actual gestational age (days)")
    ax.set_ylabel("predicted (days)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper left")


def panel_residual_vs_true(ax, results):
    for fold in FOLDS:
        if fold not in results:
            continue
        r = results[fold]
        ax.scatter(r["true_days"], r["pred_days"] - r["true_days"],
                   s=FOLD_SIZE[fold], marker=FOLD_MARKER[fold],
                   alpha=FOLD_ALPHA[fold], color=FOLD_COLOR[fold],
                   edgecolor="white", linewidth=0.5, label=fold)
    ax.axhline(0, color=COLOR_MUTED, lw=1)
    ax.axvline(PRETERM_THRESHOLD_DAYS, color=COLOR_PRETERM, ls=":", lw=1,
               label=f"preterm ({PRETERM_THRESHOLD_DAYS} d)")
    ax.set_xlabel("actual gestational age (days)")
    ax.set_ylabel("residual: predicted - actual (days)")
    ax.set_title("Residuals against the truth")
    ax.legend(fontsize=8)


def panel_residual_hist(ax, results):
    data = [(f, results[f]["pred_days"] - results[f]["true_days"])
            for f in FOLDS if f in results]
    all_res = np.concatenate([r for _, r in data])
    bins = np.histogram_bin_edges(all_res, bins=18)
    for fold, res in data:
        ax.hist(res, bins=bins, alpha=0.55, color=FOLD_COLOR[fold], label=fold,
                density=True)
    ax.axvline(0, color=COLOR_MUTED, lw=1)
    ax.set_xlabel("residual (days)")
    ax.set_ylabel("density")
    ax.set_title("Residual distribution")
    ax.legend(fontsize=8)


def panel_error_ecdf(ax, results):
    """Share of rows predicted within N days -- the clinically legible view."""
    for fold in FOLDS:
        if fold not in results:
            continue
        err = np.sort(np.abs(results[fold]["pred_days"] - results[fold]["true_days"]))
        y = np.arange(1, len(err) + 1) / len(err)
        ax.step(err, 100 * y, where="post", color=FOLD_COLOR[fold], lw=1.8,
                label=fold)
    ax.axvline(7, color=COLOR_MUTED, ls="--", lw=1)
    ax.axvline(14, color=COLOR_MUTED, ls=":", lw=1)
    ax.text(7, 4, " 1 week", fontsize=8, color=COLOR_MUTED)
    ax.text(14, 12, " 2 weeks", fontsize=8, color=COLOR_MUTED)
    ax.set_xlabel("absolute error (days)")
    ax.set_ylabel("% of rows within")
    ax.set_ylim(0, 101)
    ax.set_title("How often the prediction is close")
    ax.legend(fontsize=8, loc="lower right")


def panel_baseline(ax, results):
    """The only comparison that decides whether the model is worth anything."""
    folds = [f for f in FOLDS if f in results]
    x = np.arange(len(folds))
    width = 0.26
    model = [results[f]["stats"]["mae_days"] for f in folds]
    mean = [results[f]["stats"]["baseline_mean_mae_days"] for f in folds]
    median = [results[f]["stats"]["baseline_median_mae_days"] for f in folds]

    ax.bar(x - width, model, width, color=COLOR_TRAIN, label="MLP")
    ax.bar(x, mean, width, color=COLOR_MUTED, label="always train mean")
    ax.bar(x + width, median, width, color=COLOR_ACCENT, alpha=0.8,
           label="always train median")
    for xi, v in zip(x - width, model):
        ax.text(xi, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(folds)
    ax.set_ylabel("MAE (days)")
    ax.set_title("Model vs constant predictions")
    ax.legend(fontsize=8)


def caption(fig, text):
    fig.text(0.5, -0.02, text, ha="center", va="top", fontsize=8, color="#555555")


def save(fig, outdir, name):
    path = os.path.join(outdir, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def make_figures(history, info, results, baselines, arch, cfg, figdir):
    os.makedirs(figdir, exist_ok=True)
    span = baselines["days_per_scaled_unit"]
    note = (f"{arch['n_layers']}x{arch['hidden']} ReLU MLP, dropout {arch['dropout']}, "
            f"MAE loss, Adam lr {cfg['lr']:g}, batch {cfg['batch_size']}, "
            f"seed {cfg['seed']} | {arch['n_train']} train / "
            f"{results.get('val', {}).get('stats', {}).get('n', 0)} val / "
            f"{results.get('test', {}).get('stats', {}).get('n', 0)} test rows")
    written = []

    # 1. Training process
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    panel_loss(axes[0], history, info, span)
    panel_gap(axes[1], history, info, span)
    panel_lr(axes[2], history)
    fig.suptitle("Training process", fontsize=13, y=1.02)
    fig.tight_layout()
    caption(fig, note)
    written.append(save(fig, figdir, "training_curves.png"))

    # 2. Predictions
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    panel_pred_vs_actual(axes[0], results)
    panel_error_ecdf(axes[1], results)
    fig.suptitle("Predictions", fontsize=13, y=1.02)
    fig.tight_layout()
    caption(fig, note)
    written.append(save(fig, figdir, "predictions.png"))

    # 3. Residuals
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    panel_residual_vs_true(axes[0], results)
    panel_residual_hist(axes[1], results)
    fig.suptitle("Residual structure", fontsize=13, y=1.02)
    fig.tight_layout()
    caption(fig, note)
    written.append(save(fig, figdir, "residuals.png"))

    # 4. Baseline comparison
    fig, ax = plt.subplots(figsize=(7, 5))
    panel_baseline(ax, results)
    fig.tight_layout()
    caption(fig, note)
    written.append(save(fig, figdir, "baseline.png"))

    # 5. One-page overview
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    panel_loss(axes[0, 0], history, info, span)
    panel_gap(axes[0, 1], history, info, span)
    panel_baseline(axes[0, 2], results)
    panel_pred_vs_actual(axes[1, 0], results)
    panel_residual_hist(axes[1, 1], results)
    panel_error_ecdf(axes[1, 2], results)
    fig.suptitle("Gestational-age MLP -- training and test performance",
                 fontsize=14, y=1.00)
    fig.tight_layout()
    caption(fig, note)
    written.append(save(fig, figdir, "overview.png"))

    return written


# --------------------------------------------------------------------------
# Saving and loading
# --------------------------------------------------------------------------

def save_outputs(model, history, info, results, baselines, arch, cfg,
                 d, outdir):
    os.makedirs(outdir, exist_ok=True)

    model_path = os.path.join(outdir, "mlp_gestational_age.pt")
    torch.save({
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "architecture": arch,
        "config": cfg,
        "feature_names": list(d["feature_names"]),
        # Enough to go from a scaled prediction back to days without re-running
        # the split; the .pkl scalers from data_preprocess.py stay the source
        # of truth for the feature side.
        "target_min_days": float(d["target_scaler"].data_min_[0]),
        "target_max_days": float(d["target_scaler"].data_max_[0]),
        "days_per_scaled_unit": baselines["days_per_scaled_unit"],
        "scale_target": bool(d["scale_target"]),
        "metrics": {f: results[f]["stats"] for f in results},
        "training_info": info,
    }, model_path)

    # History as CSV so it can be replotted without rerunning training.
    hist_path = os.path.join(outdir, "history.csv")
    with open(hist_path, "w") as fh:
        fh.write("epoch,train_loss_dropout_on,train_mae,val_mae,lr,"
                 "train_mae_days,val_mae_days\n")
        span = baselines["days_per_scaled_unit"]
        for i, ep in enumerate(history["epoch"]):
            fh.write(f"{ep},{history['train_loss'][i]:.6f},"
                     f"{history['train_mae'][i]:.6f},{history['val_mae'][i]:.6f},"
                     f"{history['lr'][i]:.8f},"
                     f"{history['train_mae'][i] * span:.4f},"
                     f"{history['val_mae'][i] * span:.4f}\n")

    metrics_path = os.path.join(outdir, "metrics.json")
    with open(metrics_path, "w") as fh:
        json.dump({
            "architecture": arch,
            "config": cfg,
            "training": info,
            "baselines": baselines,
            "folds": {f: results[f]["stats"] for f in results},
            "preprocess_config": d["config"],
        }, fh, indent=2)

    pred_path = os.path.join(outdir, "predictions.csv")
    with open(pred_path, "w") as fh:
        fh.write("fold,row_index,actual_days,predicted_days,residual_days,"
                 "is_preterm_actual,is_preterm_predicted\n")
        for fold in FOLDS:
            if fold not in results:
                continue
            r = results[fold]
            idx = d[f"idx_{fold}"]
            for j in range(len(r["true_days"])):
                pred = r["pred_days"][j]
                fh.write(f"{fold},{int(idx[j])},{r['true_days'][j]:.1f},"
                         f"{pred:.2f},{pred - r['true_days'][j]:+.2f},"
                         f"{int(r['preterm'][j])},"
                         f"{int(pred < PRETERM_THRESHOLD_DAYS)}\n")

    return [model_path, hist_path, metrics_path, pred_path]


def load_model(path, device="cpu"):
    """Rebuild a saved model. Returns (model in eval mode, checkpoint dict)."""
    ckpt = torch.load(path, map_location=device)
    arch = ckpt["architecture"]
    model = GestationalAgeMLP(arch["n_features"], hidden=arch["hidden"],
                              n_layers=arch["n_layers"], dropout=arch["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


def predict_days(model, X_scaled, ckpt, device="cpu"):
    """Scaled features in, gestational age in days out."""
    with torch.no_grad():
        X_t = torch.as_tensor(np.asarray(X_scaled, dtype=np.float32), device=device)
        pred = model(X_t).cpu().numpy().ravel()
    if not ckpt.get("scale_target", True):
        return pred
    lo, hi = ckpt["target_min_days"], ckpt["target_max_days"]
    return pred * (hi - lo) + lo


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(
        description="Train a 4x512 ReLU MLP with dropout to regress gestational "
                    "age from the pre-processed PTB/NPTB questionnaire.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    # data
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                   help="Directory holding the two CSVs.")
    p.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE,
                   help="Share of all rows held out for testing.")
    p.add_argument("--val-size", type=float, default=DEFAULT_VAL_SIZE,
                   help="Share of all rows held out for validation. 0 disables "
                        "early stopping and selects the best epoch on the "
                        "training MAE instead.")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help="Seeds weight initialisation and batch shuffling, and "
                        "the split too unless --split-seed is given.")
    p.add_argument("--split-seed", type=int, default=None,
                   help="Seed the train/val/test split separately from the run. "
                        "Fix this and vary --seed to compare initialisations on "
                        "identical rows. Default: follow --seed.")
    p.add_argument("--no-stratify", action="store_true",
                   help="Split at random instead of balancing the preterm share.")
    # architecture
    p.add_argument("--hidden", type=int, default=HIDDEN_UNITS,
                   help="Units per hidden layer.")
    p.add_argument("--layers", type=int, default=N_HIDDEN_LAYERS,
                   help="Number of hidden layers.")
    p.add_argument("--dropout", type=float, default=DROPOUT,
                   help="Dropout rate after each hidden layer.")
    # optimisation
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--patience", type=int, default=DEFAULT_PATIENCE,
                   help="Early-stopping patience in epochs.")
    p.add_argument("--lr-patience", type=int, default=DEFAULT_LR_PATIENCE,
                   help="ReduceLROnPlateau patience in epochs.")
    p.add_argument("--no-early-stop", action="store_true",
                   help="Run the full epoch budget. The best epoch's weights "
                        "are still the ones restored and saved.")
    p.add_argument("--device", default=None,
                   help="cuda / cpu. Default: cuda when available.")
    p.add_argument("--quiet", action="store_true",
                   help="Do not print per-epoch progress.")
    # output
    p.add_argument("--outdir", default=None,
                   help="Where to write the model, history and metrics "
                        "(default: <script dir>/models).")
    p.add_argument("--figdir", default=None,
                   help="Where to write the figures "
                        "(default: <script dir>/figures).")
    p.add_argument("--no-save", action="store_true",
                   help="Print the report without writing files.")
    p.add_argument("--no-figures", action="store_true")
    args = p.parse_args(argv)

    here = os.path.dirname(os.path.abspath(__file__))
    outdir = args.outdir or os.path.join(here, "models")
    figdir = args.figdir or os.path.join(here, "figures")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    # The split is seeded separately so a seed sweep can hold the rows fixed
    # and vary only the initialisation. Left alone, it follows --seed.
    split_seed = args.seed if args.split_seed is None else args.split_seed

    # ---- data ------------------------------------------------------------
    d = preprocess(
        data_dir=args.data_dir,
        test_size=args.test_size,
        val_size=args.val_size,
        seed=split_seed,
        stratify=not args.no_stratify,
    )
    n_features = d["X_train"].shape[1]
    if len(d["X_val"]) == 0:
        print("[note] no validation fold: early stopping is off and the best "
              "epoch is selected on the training MAE.\n")

    tensors = {}
    for fold in FOLDS:
        tensors[f"X_{fold}"] = torch.as_tensor(
            np.asarray(d[f"X_{fold}"], dtype=np.float32).reshape(-1, n_features),
            device=device)
        tensors[f"y_{fold}"] = torch.as_tensor(
            np.asarray(d[f"y_{fold}"], dtype=np.float32).ravel(), device=device)

    # ---- model -----------------------------------------------------------
    model = GestationalAgeMLP(n_features, hidden=args.hidden,
                              n_layers=args.layers, dropout=args.dropout).to(device)

    arch = {
        "n_features": n_features,
        "hidden": args.hidden,
        "n_layers": args.layers,
        "dropout": args.dropout,
        "activation": "relu",
        "output": "linear",
        "loss": "mae",
        "n_parameters": count_parameters(model),
        "n_train": int(len(d["X_train"])),
    }
    cfg = {
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "patience": args.patience, "lr_patience": args.lr_patience,
        "early_stop": not args.no_early_stop, "seed": args.seed,
        "split_seed": split_seed,
        "device": device, "test_size": args.test_size, "val_size": args.val_size,
        "stratify": not args.no_stratify,
    }

    print(f"Training on {len(d['X_train'])} rows x {n_features} features, "
          f"{arch['n_parameters']:,} parameters, device {device}")
    history, info = train(
        model, tensors, device,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        patience=args.patience, lr_patience=args.lr_patience,
        early_stop=not args.no_early_stop, seed=args.seed,
        verbose_every=0 if args.quiet else 25,
    )

    # ---- score, report, save --------------------------------------------
    results, baselines = collect_results(model, d, device)
    print()
    print(summarize(results, baselines, info, arch, cfg))

    if not args.no_save:
        written = save_outputs(model, history, info, results, baselines,
                               arch, cfg, d, outdir)
        print(f"\n[SAVED] {outdir}")
        for path in written:
            print("        ", os.path.basename(path))

    if not args.no_figures:
        figs = make_figures(history, info, results, baselines, arch, cfg, figdir)
        print(f"\n[FIGURES] {figdir}")
        for path in figs:
            print("        ", os.path.basename(path))

    print("\nReload the model with:")
    print("    from train import load_model, predict_days")
    print(f"    model, ckpt = load_model('{os.path.join(outdir, 'mlp_gestational_age.pt')}')")
    print("    predict_days(model, X_scaled, ckpt)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
