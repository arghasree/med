#!/usr/bin/env python
"""
What is the trained network actually using?  SHAP on models/mlp_gestational_age.pt.

A SHAP value answers one question per patient per item:

    how many DAYS of the model's prediction for THIS patient are attributable
    to her answer on THIS item, relative to a reference population?

and it is the unique attribution satisfying efficiency (the 23 values plus the
base value reconstruct the prediction exactly), symmetry, dummy and additivity.
That exactness is the reason to use it and also the reason to be careful with
it: it is a statement about the MODEL, and it is exact whether or not the model
is any good.

Read the performance block first
--------------------------------
The report opens with the model's error on the very rows being explained, next
to the error of predicting the training mean for everyone.  This is not a
formality.  `data_preprocess.py` prints a constant-prediction baseline that the
notebook's network did not beat, and if that is still true here then SHAP is
faithfully decomposing a function that is close to constant.  The attributions
would be real -- they would sum to the prediction, they would be reproducible --
and they would describe how a model with no skill distributes its noise.
Nothing downstream in this file can detect that; only the numbers at the top can.

The report therefore splits performance BY FOLD.  For the checkpoint in
`models/` at the time of writing, `models/metrics.json` records MAE 9.5 d and
R^2 0.53 on the training fold against 18.8 d and R^2 -0.32 on the test fold,
where predicting the training median outright scores 16.0 d -- 800k parameters
fitted to 87 patients, memorising rather than generalising.  Pooled over
`--rows all`, that model looks skilful because most of the rows are ones it
memorised.  Run `--rows test` to see what it does on patients it has not been
shown, and read the two side by side before quoting any ranking.

Days, not scaled units
----------------------
train.py min-max scales the target, so the network's raw output is a fraction
of the gestational-age range and SHAP values on it are in units nobody can
interpret.  Everything here explains `train.predict_days`, so every value,
every axis and every table is in DAYS.  The scaling is affine, so this is not
an approximation: attributions on the scaled output multiplied by the target
span ARE the attributions on the day scale.

Sign convention, used everywhere: POSITIVE = this answer pushed the model's
predicted gestational age LATER; NEGATIVE = pushed it EARLIER, i.e. toward
preterm.

The background set is half the answer
-------------------------------------
"Relative to a reference population" is doing real work in the definition
above.  A SHAP value is not a property of a feature; it is a property of a
feature, a model, AND a background distribution, because the value function
asks what the prediction would be if this feature were unknown -- and "unknown"
has to be replaced by something.  Change the background and every number on
this page changes.

The default background is the TRAINING FOLD (subsampled to `--background-size`),
so the base value is the model's average prediction over the population it was
fitted on and a SHAP value reads as "days relative to a typical training
patient".  `--background baseline` instead uses a single synthetic patient who
answered the lowest option on every item, which makes the values read as "days
relative to someone who endorsed nothing" -- often the more clinically natural
question, and a very different number.  Whichever was used is recorded in the
report, the JSON and every figure caption.

Which estimator
---------------
  permutation  (default, via the shap package) -- model-agnostic, interventional
               against the explicit background above, no assumptions about the
               network's internals.
  kernel       (shap) -- the original KernelSHAP.  Same value function, weighted
               least squares instead of permutation sampling; slower, kept for
               cross-checking.
  builtin      -- a self-contained antithetic permutation sampler implemented in
               this file.  Two reasons it exists: the script still runs if shap
               is not installed, and it is EXACTLY additive by construction (the
               marginal contributions along a permutation telescope to
               f(x) - f(reference), so no additivity error can accumulate), which
               makes it a genuine check on the library rather than a copy of it.
               It also reports a Monte-Carlo standard error per value, which the
               library engines do not.
  deep         (shap DeepExplainer) -- fast, but DeepSHAP's rescale rule is an
               APPROXIMATION to Shapley values, not an estimator of them, and its
               PyTorch backend hooks internals that move between torch releases.
               With 23 features and 135 patients there is no speed pressure that
               would justify either cost, so it is not the default.

`--cross-check N` runs the builtin sampler on N explicands alongside whichever
engine is in use and prints the largest disagreement.  Worth doing once.

What the plots are for
----------------------
  beeswarm     every patient, every item: the spread of attributions, coloured
               by the answer given.  The plot to look at first -- it shows
               direction, magnitude and heterogeneity at once.
  bar          mean |SHAP| per item, beside |mean SHAP|.  Two bars of the same
               height mean the item pushes every patient the same way; a tall
               first bar over a short second means it pushes different patients
               in opposite directions and "important" is all you can say.
  waterfall    one patient, all 23 contributions, base value to prediction.
  dependence   attribution against the answer given, coloured by the item that
               most changes that relationship -- where interactions show up.
  heatmap      every patient as a column, ordered by prediction: the structure
               across the cohort rather than one patient at a time.
  diagnostics  the additivity check (sum + base must equal the prediction),
               attribution size against model error, and preterm vs term cohorts.

What SHAP does not say
----------------------
  * Not causal.  It attributes the model's arithmetic, not the biology.  An item
    the model leans on may be a proxy for something it cannot see.
  * Not stable under correlated inputs.  Several of these items ask overlapping
    questions; interventional SHAP splits shared credit between them in a way
    that depends on the background, and evaluates the model off the data
    manifold while doing it.  `pca_analysis.py` measures that redundancy.
  * Not a hypothesis test.  There is no p-value here and no null.
    `input_output_hypothesis.py` is the file that tests whether an item is
    related to the outcome at all, before any model is involved.
  * Not transferable across checkpoints.  Retrain with another seed and the
    ranking can move, especially where the model has little signal to fit.

Outputs (into --outdir, default <script dir>/figures, prefix `shap_`)
---------------------------------------------------------------------
  shap_overview.png            one page: beeswarm, bar, heatmap, diagnostics
  shap_beeswarm.png            per-patient attributions, coloured by answer
  shap_bar.png                 global importance, magnitude beside direction
  shap_waterfall_<who>.png     individual patients (earliest, latest, median,
                               worst-predicted)
  shap_dependence.png          attribution vs answer for the leading items
  shap_heatmap.png             patients x items, ordered by prediction
  shap_diagnostics.png         additivity, error, cohort comparison
  shap_values.csv              one row per patient, one column per item, in days
  shap_importance.csv          the global ranking and its direction consistency
  shap_summary.json            setup, base value, performance, ranking

Running it
----------
Needs torch AND shap, neither in scipy-stack.  Both are in the Alliance
wheelhouse for cp311 (verified: shap 0.51.0, torch 2.13.0), so the venv builds
offline with --no-index.  Build it once on $SCRATCH:

    module load StdEnv/2023 python/3.11 scipy-stack/2025a
    virtualenv --no-download $SCRATCH/venvs/ptb
    source $SCRATCH/venvs/ptb/bin/activate
    pip install --no-index --upgrade pip
    pip install --no-index torch shap

then submit:

    #!/bin/bash
    #SBATCH --account=aip-guzdial
    #SBATCH --job-name=ptb_shap
    #SBATCH --time=00:30:00
    #SBATCH --cpus-per-task=4
    #SBATCH --mem=8G
    #SBATCH --output=/scratch/arghasre/olson/shap-%j.out
    #SBATCH --error=/scratch/arghasre/olson/shap-%j.err

    module load StdEnv/2023 python/3.11 scipy-stack/2025a
    source $SCRATCH/venvs/ptb/bin/activate
    cd /scratch/arghasre/olson
    python shap_analysis.py \
        --npz processed_with_val/ptb_nptb_preprocessed.npz \
        --checkpoint models/mlp_gestational_age.pt \
        --cross-check 5

Usage
-----
    python shap_analysis.py --checkpoint models/mlp_gestational_age.pt
    python shap_analysis.py --checkpoint ... --background baseline
    python shap_analysis.py --checkpoint ... --engine builtin      # no shap needed
    python shap_analysis.py --checkpoint ... --rows test           # unseen patients only
"""

import argparse
import json
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")          # no display on a compute node; must precede pyplot
import matplotlib.pyplot as plt

from data_preprocess import (
    DEFAULT_DATA_DIR,
    DEFAULT_SEED,
    DEFAULT_TEST_SIZE,
    PRETERM_THRESHOLD_DAYS,
    preprocess,
)
from visualize import (
    COLOR_ACCENT,
    COLOR_PRETERM,
    COLOR_TERM,
    caption,
    gather,
    load_from_npz,
    load_model,
    save,
)

# Two small helpers rather than a second copy of them: `original_codes` turns
# min-max scaled answers back into the questionnaire's own 0/1/2 and 1-5 codes,
# which is what makes a beeswarm's colour bar readable, and `find_feature_scaler`
# locates the scaler data_preprocess.save_outputs() wrote beside the npz.
from input_output_hypothesis import find_feature_scaler, original_codes
from pca_analysis import short_name

# Low answer -> blue, high answer -> red: the SHAP convention, kept so these
# figures can be read next to any other SHAP output.
VALUE_CMAP = "coolwarm"
SHAP_CMAP = "RdBu_r"
COLOR_POS = "#D55E00"          # pushes the prediction later
COLOR_NEG = "#0072B2"          # pushes it earlier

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
# The model, as a plain function of the feature matrix
# --------------------------------------------------------------------------

def make_predict_fn(model, ckpt, device="cpu", batch=4096):
    """
    Wrap the checkpoint as `f(X) -> predicted gestational age in DAYS`.

    Every explainer below sees only this function, which is what keeps the
    engines interchangeable and the units honest: train.predict_days undoes the
    target scaling, so attributions come out in days without anyone having to
    remember to multiply by the span afterwards.

    Batched because KernelSHAP and PermutationSHAP hand over very tall
    matrices -- coalitions times background rows -- and a single forward pass
    over all of them would allocate far more than it needs to.
    """
    from train import predict_days

    def f(X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        out = []
        for i in range(0, len(X), batch):
            out.append(np.asarray(
                predict_days(model, X[i:i + batch], ckpt, device=device),
                dtype=float).ravel())
        return np.concatenate(out) if out else np.zeros(0)
    return f


def model_performance(y_true, y_pred, train_mean_days, train_median_days):
    """
    How well the model does on the rows being explained, against the only
    baseline that matters here: predicting one constant for everyone.

    `skill` is 1 - MAE/MAE_baseline.  At or below 0 the network is not beating
    a constant, and every attribution in this file is then a decomposition of
    something with no predictive content.  It is reported first, in the report
    and in the figure captions, so it cannot be skipped past.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    mae_mean = float(np.mean(np.abs(y_true - train_mean_days)))
    mae_median = float(np.mean(np.abs(y_true - train_median_days)))
    baseline = min(mae_mean, mae_median)
    return {
        "n": int(len(y_true)),
        "mae_days": mae, "rmse_days": rmse, "r2": r2,
        "mae_constant_mean": mae_mean, "mae_constant_median": mae_median,
        "baseline_mae": baseline,
        "skill_vs_constant": float(1.0 - mae / baseline) if baseline > 0 else float("nan"),
        "pred_sd_days": float(np.std(y_pred)),
        "true_sd_days": float(np.std(y_true)),
    }


# --------------------------------------------------------------------------
# The background distribution -- what "this feature is unknown" is replaced by
# --------------------------------------------------------------------------

def build_background(X_train, mode="train", size=64, seed=DEFAULT_SEED):
    """
    The reference population every attribution is measured against.

    'train'     a random subsample of the training fold.  The base value is
                then the model's mean prediction over the population it was
                fitted on, and a SHAP value reads as "days relative to a
                typical training patient".  The default, and the right one
                when the question is what drives differences BETWEEN patients.
    'baseline'  one synthetic patient sitting at the lowest observed answer on
                every item.  The base value becomes the prediction for someone
                who endorsed nothing, and attributions read as "days relative
                to endorsing nothing" -- usually the more natural clinical
                question, and a genuinely different decomposition, not a
                rescaling of the first.
    'median'    one synthetic patient at the per-item median answer.  Cheapest,
                and the least defensible: the median patient may be a
                combination nobody in the cohort actually is, and the model has
                never been asked about her.
    'all'       the whole training fold, no subsampling.

    Subsampling matters for cost: every coalition the explainer evaluates is
    run against every background row, so the work is linear in this size.
    """
    X_train = np.asarray(X_train, dtype=float)
    rng = np.random.default_rng(seed)
    if mode == "baseline":
        return X_train.min(axis=0, keepdims=True)
    if mode == "median":
        return np.median(X_train, axis=0, keepdims=True)
    if mode == "all" or size >= len(X_train):
        return X_train.copy()
    idx = rng.choice(len(X_train), size=size, replace=False)
    return X_train[idx].copy()


# --------------------------------------------------------------------------
# Engine 1: a self-contained, exactly additive permutation sampler
# --------------------------------------------------------------------------

def shapley_permutation(f, X, background, n_perm=48, seed=DEFAULT_SEED,
                        antithetic=True, progress_every=25):
    """
    Interventional Shapley values by antithetic permutation sampling.

    For one explicand x, one background row b and one ordering of the features,
    start at b and reveal x's answers one at a time in that order.  Each
    reveal's change in the prediction is that feature's contribution along that
    ordering, and the contributions TELESCOPE: they sum to f(x) - f(b) exactly,
    with no residual.  Averaging over orderings gives the Shapley value (that
    average IS the definition), and averaging over background rows gives the
    interventional value function.  So

        sum_j phi_j  +  mean_b f(b)  =  f(x)

    holds to floating point for every patient, by construction rather than as
    something to check afterwards -- which is exactly what makes this a useful
    second opinion on the shap package rather than a re-implementation of it.

    `antithetic` pairs every ordering with its reverse.  A feature that is
    early in one is late in the other, which cancels most of the sampling
    variance for the same number of forward passes.

    Returns (values, base_values, stderr): the last is the Monte-Carlo standard
    error of each value across orderings -- how much of the number is sampling
    noise rather than model behaviour.
    """
    X = np.asarray(X, dtype=float)
    background = np.asarray(background, dtype=float)
    n, M = X.shape
    R = len(background)
    rng = np.random.default_rng(seed)

    base_preds = f(background)
    base_value = float(np.mean(base_preds))

    orders = []
    while len(orders) < n_perm:
        p = rng.permutation(M)
        orders.append(p)
        if antithetic and len(orders) < n_perm:
            orders.append(p[::-1].copy())
    orders = np.asarray(orders[:n_perm])
    P = len(orders)

    values = np.zeros((n, M))
    stderr = np.zeros((n, M))

    for i in range(n):
        if progress_every and i % progress_every == 0:
            print(f"    builtin sampler: explicand {i + 1}/{n}", flush=True)
        x = X[i]
        # One batch per explicand: for every (ordering, background row) walk the
        # M+1 states from the reference to x.  Shape ((P*R)*(M+1), M).
        states = np.repeat(background[None, :, :], P, axis=0)      # (P, R, M)
        states = np.repeat(states[:, :, None, :], M + 1, axis=2)   # (P, R, M+1, M)
        for pi, order in enumerate(orders):
            for step, j in enumerate(order, start=1):
                # Once revealed, a feature stays revealed for the rest of the walk.
                states[pi, :, step:, j] = x[j]
        flat = states.reshape(-1, M)
        preds = f(flat).reshape(P, R, M + 1)
        deltas = np.diff(preds, axis=2)                            # (P, R, M)

        # deltas[p, r, s] is the change caused by revealing orders[p][s], so the
        # fancy-index below scatters each ordering's contributions back onto the
        # features they belong to.
        per_perm = np.zeros((P, M))
        for pi, order in enumerate(orders):
            per_perm[pi, order] = deltas[pi].mean(axis=0)
        values[i] = per_perm.mean(axis=0)
        stderr[i] = per_perm.std(axis=0, ddof=1) / np.sqrt(P) if P > 1 else 0.0

    return values, np.full(n, base_value), stderr


# --------------------------------------------------------------------------
# Engine 2: the shap package
# --------------------------------------------------------------------------

def shapley_with_shap(f, X, background, engine="permutation", max_evals=1000,
                      model=None, ckpt=None, device="cpu", seed=DEFAULT_SEED):
    """
    The same quantity, computed by the reference implementation.

    'permutation' and 'kernel' both take the model as a black box and the
    background as an explicit masker, so they estimate exactly what
    `shapley_permutation` above estimates and the two are directly comparable
    (that is what --cross-check compares).

    'deep' is a different animal and is labelled as such in the report: DeepSHAP
    propagates multipliers through the network with the DeepLIFT rescale rule,
    which APPROXIMATES Shapley values rather than sampling them, and it explains
    the network's raw scaled output, so the values and the base are converted
    back to days here by the target span.  Fast, but with 135 patients there is
    nothing to be gained by it.
    """
    import shap

    X = np.asarray(X, dtype=float)
    background = np.asarray(background, dtype=float)

    if engine == "deep":
        import torch

        span, lo = 1.0, 0.0
        if ckpt.get("scale_target", True):
            lo = float(ckpt["target_min_days"])
            span = float(ckpt["target_max_days"]) - lo

        # GestationalAgeMLP.forward squeezes the trailing dimension; DeepExplainer
        # wants a (n, outputs) output, so explain net directly.
        class _KeepDim(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, x):
                return self.inner.net(x)

        wrapped = _KeepDim(model).eval()
        bg_t = torch.as_tensor(background, dtype=torch.float32, device=device)
        x_t = torch.as_tensor(X, dtype=torch.float32, device=device)
        explainer = shap.DeepExplainer(wrapped, bg_t)
        vals = explainer.shap_values(x_t, check_additivity=False)
        if isinstance(vals, list):
            vals = vals[0]
        vals = np.asarray(vals, dtype=float)
        if vals.ndim == 3:                    # (n, M, 1)
            vals = vals[:, :, 0]
        expected = np.asarray(explainer.expected_value, dtype=float).ravel()[0]
        return vals * span, np.full(len(X), float(expected) * span + lo)

    masker = shap.maskers.Independent(background, max_samples=len(background))
    if engine == "kernel":
        explainer = shap.KernelExplainer(f, background)
        try:
            vals = explainer.shap_values(X, nsamples=max_evals, silent=True)
        except TypeError:                      # older signature, no `silent`
            vals = explainer.shap_values(X, nsamples=max_evals)
        if isinstance(vals, list):
            vals = vals[0]
        base = np.full(len(X), float(np.asarray(explainer.expected_value).ravel()[0]))
        return np.asarray(vals, dtype=float), base

    try:
        explainer = shap.Explainer(f, masker, algorithm="permutation", seed=seed)
    except TypeError:
        # Older shap builds do not take `seed` here; the estimate is unbiased
        # either way, only the exact sampling draw is then unpinned.
        explainer = shap.Explainer(f, masker, algorithm="permutation")
    expl = explainer(X, max_evals=max(max_evals, 2 * X.shape[1] + 1), silent=True)
    vals = np.asarray(expl.values, dtype=float)
    if vals.ndim == 3:
        vals = vals[:, :, 0]
    base = np.asarray(expl.base_values, dtype=float).ravel()
    if base.size == 1:
        base = np.full(len(X), float(base[0]))
    return vals, base


def shap_available():
    """True when the shap package can be imported; the report records which
    engine actually ran, so a silent fallback never goes unnoticed."""
    try:
        import shap  # noqa: F401
        return True
    except Exception:
        return False


# --------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------

def additivity_error(values, base, preds):
    """
    Efficiency, checked rather than assumed: sum(phi) + base must equal f(x).

    This is the one property that makes a SHAP plot readable as a decomposition
    of a prediction, and it is the first thing to break when a background, an
    output dimension or a target rescaling has been mishandled.  Reported in
    days, so 0.3 means the picture is off by a third of a day and 30 means the
    picture is not describing this model.
    """
    recon = np.asarray(base, dtype=float) + np.asarray(values, dtype=float).sum(axis=1)
    err = recon - np.asarray(preds, dtype=float)
    return {
        "max_abs_days": float(np.max(np.abs(err))) if len(err) else float("nan"),
        "mean_abs_days": float(np.mean(np.abs(err))) if len(err) else float("nan"),
        "reconstructed": recon,
    }


def cross_check(f, X, background, values, n_check, seed, n_perm=64):
    """
    Re-explain a handful of patients with the independent builtin sampler and
    report the largest disagreement, in days.

    Two implementations of the same estimand agreeing to a fraction of a day is
    evidence that neither has a wiring bug -- a background passed in the wrong
    units, an output dimension confused, a scaled target left unscaled.  It is
    cheap and it is the only external check available here.
    """
    if n_check <= 0 or len(X) == 0:
        return None
    idx = np.linspace(0, len(X) - 1, min(n_check, len(X))).astype(int)
    ref, _, _ = shapley_permutation(f, X[idx], background, n_perm=n_perm,
                                    seed=seed + 1, progress_every=0)
    diff = np.abs(ref - values[idx])
    return {
        "n_checked": int(len(idx)),
        "max_abs_days": float(diff.max()),
        "mean_abs_days": float(diff.mean()),
        "worst_feature_index": int(np.unravel_index(np.argmax(diff), diff.shape)[1]),
    }


# --------------------------------------------------------------------------
# Global summaries
# --------------------------------------------------------------------------

def importance_table(values, feature_names, stderr=None):
    """
    One row per item, ordered by mean |SHAP|.

    `direction` is |mean phi| / mean |phi|, on [0, 1].  It is the difference
    between "this item moves the prediction" and "this item moves the
    prediction the same way for everyone": at 1 the item's effect has a single
    sign across the cohort, near 0 it helps some patients and hurts others by
    similar amounts and only the magnitude column means anything.  A bar chart
    of mean |SHAP| alone cannot show this, which is why the bar figure plots
    both.
    """
    values = np.asarray(values, dtype=float)
    rows = []
    for k, name in enumerate(feature_names):
        v = values[:, k]
        mean_abs = float(np.mean(np.abs(v)))
        mean_signed = float(np.mean(v))
        rows.append({
            "feature": name,
            "feature_index": k,
            "mean_abs_shap": mean_abs,
            "mean_shap": mean_signed,
            "direction": float(abs(mean_signed) / mean_abs) if mean_abs > 1e-12 else float("nan"),
            "sd_shap": float(np.std(v)),
            "max_abs_shap": float(np.max(np.abs(v))),
            "p95_abs_shap": float(np.percentile(np.abs(v), 95)),
            "share_of_total": 0.0,
            "mc_stderr": (float(np.mean(stderr[:, k])) if stderr is not None
                          else float("nan")),
        })
    total = sum(r["mean_abs_shap"] for r in rows)
    for r in rows:
        r["share_of_total"] = (r["mean_abs_shap"] / total) if total > 0 else float("nan")
    rows.sort(key=lambda r: r["mean_abs_shap"], reverse=True)
    for rank, r in enumerate(rows, start=1):
        r["rank"] = rank
    return rows


def interaction_partner(values, X_display, k):
    """
    The item whose answer best splits feature k's attributions -- the colour
    axis for the dependence plot.

    Heuristic, and only that: for each candidate item, group patients by its
    answer and measure how far apart the mean SHAP values of feature k are
    between those groups.  Large spread means feature k's contribution depends
    on the other item, which is what an interaction looks like from here.  It
    is not a test and it does not decompose the interaction; SHAP interaction
    values would, at quadratic cost.
    """
    v = values[:, k]
    best_j, best_spread = None, -np.inf
    for j in range(X_display.shape[1]):
        if j == k:
            continue
        levels = np.unique(X_display[:, j])
        if len(levels) < 2:
            continue
        means = [v[X_display[:, j] == lv].mean() for lv in levels
                 if np.sum(X_display[:, j] == lv) >= 3]
        if len(means) < 2:
            continue
        spread = float(max(means) - min(means))
        if spread > best_spread:
            best_spread, best_j = spread, j
    return best_j, best_spread


def pick_patients(y_true, preds):
    """
    Four patients worth a waterfall each, chosen so the set is not cherry-picked:
    the earliest and latest actual deliveries, the one the model got most wrong,
    and one in the middle.  The interesting one is usually the third.
    """
    err = np.abs(preds - y_true)
    picks = [
        ("earliest_delivery", int(np.argmin(y_true))),
        ("latest_delivery", int(np.argmax(y_true))),
        ("worst_prediction", int(np.argmax(err))),
        ("median_patient", int(np.argsort(y_true)[len(y_true) // 2])),
    ]
    seen, out = set(), []
    for label, i in picks:
        if i not in seen:
            seen.add(i)
            out.append((label, i))
    return out


# --------------------------------------------------------------------------
# Panels
# --------------------------------------------------------------------------

def _beeswarm_offsets(v, n_bins=64, max_spread=0.38):
    """
    Vertical offsets that fan overlapping points out instead of hiding them.

    Points are binned along the SHAP axis and the members of each bin are laid
    out symmetrically around the row's centre line, so the visual thickness of
    a row at a given x is the density of patients there -- the whole point of a
    beeswarm over a strip plot.
    """
    v = np.asarray(v, dtype=float)
    if len(v) == 0:
        return np.zeros(0)
    lo, hi = float(np.min(v)), float(np.max(v))
    if hi - lo < 1e-12:
        bins = np.zeros(len(v), dtype=int)
    else:
        bins = np.clip(((v - lo) / (hi - lo) * (n_bins - 1)).astype(int), 0, n_bins - 1)
    offsets = np.zeros(len(v))
    for b in np.unique(bins):
        idx = np.flatnonzero(bins == b)
        if len(idx) == 1:
            continue
        ladder = np.linspace(-1.0, 1.0, len(idx))
        offsets[idx] = ladder * min(max_spread, 0.055 * len(idx))
    return offsets


def panel_beeswarm(fig, ax, values, X_display, order, feature_names, top_n=15):
    """
    Every patient, every leading item: where the attributions actually fall.

    One row per item, one dot per patient, x is that patient's attribution in
    days and colour is the answer she gave.  A row that is tight around zero is
    an item the model barely uses; a long row with the colours cleanly
    separated is an item it uses monotonically; a long row with the colours
    mixed is one whose effect depends on the rest of the answers.
    """
    order = list(order)[:top_n][::-1]
    for row, k in enumerate(order):
        v = values[:, k]
        x_val = X_display[:, k].astype(float)
        lo, hi = float(np.min(x_val)), float(np.max(x_val))
        norm = (x_val - lo) / (hi - lo) if hi - lo > 1e-12 else np.full_like(x_val, 0.5)
        ax.scatter(v, row + _beeswarm_offsets(v), c=norm, cmap=VALUE_CMAP,
                   vmin=0, vmax=1, s=16, alpha=0.85, edgecolor="none", zorder=3)

    ax.axvline(0, color="#333333", lw=1)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([short_name(feature_names[k], 30) for k in order], fontsize=8)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlabel("SHAP value  (days added to the predicted gestational age)")
    ax.set_title("Every patient's attribution, item by item")

    sm = plt.cm.ScalarMappable(cmap=VALUE_CMAP, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax, fraction=0.03, pad=0.02)
    cb.set_ticks([0, 1])
    cb.set_ticklabels(["lowest\nanswer", "highest\nanswer"])
    cb.ax.tick_params(labelsize=7)


def panel_bar(ax, imp, top_n=15):
    """
    Global importance, magnitude beside direction.

    The solid bar is mean |SHAP| -- how many days this item moves a typical
    prediction, in either direction.  The narrow bar is |mean SHAP| -- how many
    days it moves it ON NET across the cohort.  When the two are close the item
    has one consistent effect; when the narrow bar nearly vanishes the item
    matters to individual patients in opposite directions and no single
    sentence describes what it does.
    """
    rows = imp[:top_n][::-1]
    y = np.arange(len(rows))
    ax.barh(y, [r["mean_abs_shap"] for r in rows], height=0.66,
            color="#9AA7B1", label="mean |SHAP|  (size, either direction)")
    ax.barh(y, [abs(r["mean_shap"]) for r in rows], height=0.30,
            color=[COLOR_POS if r["mean_shap"] >= 0 else COLOR_NEG for r in rows],
            label="|mean SHAP|  (net direction)")
    for yi, r in zip(y, rows):
        ax.text(r["mean_abs_shap"], yi, f"  {r['mean_abs_shap']:.2f} d",
                va="center", fontsize=7, color="#555555")
    ax.set_yticks(y)
    ax.set_yticklabels([short_name(r["feature"], 30) for r in rows], fontsize=8)
    ax.set_xlabel("days of predicted gestational age")
    ax.set_title("How much each item moves the model, and how consistently")
    handles = [plt.Rectangle((0, 0), 1, 1, color="#9AA7B1", label="mean |SHAP| (magnitude)"),
               plt.Rectangle((0, 0), 1, 1, color=COLOR_POS, label="net effect: later delivery"),
               plt.Rectangle((0, 0), 1, 1, color=COLOR_NEG, label="net effect: earlier delivery")]
    ax.legend(handles=handles, loc="lower right", fontsize=7.5)


def panel_waterfall(ax, values, base, pred, x_display, feature_names, top_n=10,
                    title=""):
    """
    One patient, from the reference population to her prediction.

    Bars are the individual attributions, largest first, laid end to end from
    the base value; everything past `top_n` is collapsed into one bar so the
    arithmetic still closes.  The two dashed lines are where the walk starts
    (the average prediction over the background) and where it ends (this
    patient's prediction) -- the distance between them is what the 23 items had
    to account for.
    """
    v = np.asarray(values, dtype=float)
    order = np.argsort(np.abs(v))[::-1]
    top = order[:top_n]
    rest = order[top_n:]
    labels = [f"{short_name(feature_names[k], 26)} = {x_display[k]:g}" for k in top]
    contrib = list(v[top])
    if len(rest):
        labels.append(f"{len(rest)} other items")
        contrib.append(float(v[rest].sum()))

    # Walk downward so the largest contribution sits at the top of the axis.
    y = np.arange(len(contrib))[::-1]
    running = float(base)
    for yi, c in zip(y, contrib):
        ax.barh(yi, c, left=running, height=0.62,
                color=COLOR_POS if c >= 0 else COLOR_NEG, alpha=0.9)
        ax.text(running + c + (0.4 if c >= 0 else -0.4), yi, f"{c:+.2f}",
                va="center", ha="left" if c >= 0 else "right", fontsize=7,
                color="#333333")
        running += c

    ax.axvline(base, color="#888888", ls="--", lw=1)
    ax.axvline(pred, color=COLOR_ACCENT, ls="--", lw=1.4)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("predicted gestational age (days)")
    ax.set_title(f"{title}\nbase {base:.1f} d  →  prediction {pred:.1f} d",
                 fontsize=9)


def panel_dependence(ax, values, X_display, k, partner, feature_names, seed=0):
    """
    One item's attribution against the answer that produced it.

    The items take a handful of integer values, so the points are jittered
    horizontally; the black markers are the mean attribution at each level,
    which is the shape a global "effect of this item" would have.  Colour is
    the item that most changes this relationship, so vertical spread separating
    by colour is an interaction: the same answer is worth different numbers of
    days depending on what else the patient reported.
    """
    rng = np.random.default_rng(seed)
    x = X_display[:, k].astype(float)
    v = values[:, k]
    jitter = rng.normal(0, 0.045, len(x))

    if partner is not None:
        c = X_display[:, partner].astype(float)
        lo, hi = float(np.min(c)), float(np.max(c))
        norm = (c - lo) / (hi - lo) if hi - lo > 1e-12 else np.full_like(c, 0.5)
        sc = ax.scatter(x + jitter, v, c=norm, cmap=VALUE_CMAP, vmin=0, vmax=1,
                        s=26, alpha=0.85, edgecolor="none")
        cb = ax.figure.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
        cb.set_label(short_name(feature_names[partner], 22), fontsize=7)
        cb.ax.tick_params(labelsize=6)
    else:
        ax.scatter(x + jitter, v, s=26, color=COLOR_TERM, alpha=0.8, edgecolor="none")

    for lv in np.unique(x):
        sel = x == lv
        if np.sum(sel) >= 3:
            ax.plot(lv, v[sel].mean(), marker="D", ms=7, color="#222222", zorder=5)

    ax.axhline(0, color="#333333", lw=1)
    ax.set_xticks(np.unique(x))
    ax.set_xlabel("answer given")
    ax.set_ylabel("SHAP value (days)")
    ax.set_title(short_name(feature_names[k], 30), fontsize=9)


def panel_heatmap(fig, ax, values, order, feature_names, preds, top_n=15):
    """
    The whole cohort at once: one column per patient, ordered by prediction.

    Rows are the leading items, colour is the attribution in days.  The line
    above is the prediction itself, so the picture shows how the model builds
    its low predictions on the left and its high ones on the right -- and
    whether it does so from the same items throughout or switches between
    groups of patients.  Vertical stripes are patients the model treats
    unusually; horizontal blocks are items with a consistent role.
    """
    order = list(order)[:top_n]
    col = np.argsort(preds)
    M = values[np.ix_(col, order)].T
    lim = float(np.max(np.abs(M))) if M.size else 1.0

    im = ax.imshow(M, cmap=SHAP_CMAP, vmin=-lim, vmax=lim, aspect="auto",
                   interpolation="nearest")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([short_name(feature_names[k], 28) for k in order], fontsize=8)
    ax.set_xlabel("patients, ordered by the model's prediction  →")
    ax.set_xticks([])
    ax.grid(False)
    ax.set_title("Attributions across the cohort")

    # The prediction itself, on a strip sharing the patient axis.
    top = ax.inset_axes([0, 1.02, 1, 0.16])
    top.plot(np.arange(len(col)), preds[col], color="#222222", lw=1.2)
    top.axhline(PRETERM_THRESHOLD_DAYS, color=COLOR_ACCENT, ls="--", lw=1)
    top.set_xlim(-0.5, len(col) - 0.5)
    top.set_xticks([])
    top.tick_params(labelsize=7)
    top.set_ylabel("f(x)\ndays", fontsize=7)
    top.grid(False)

    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("SHAP value (days)")


def panel_additivity(ax, recon, preds):
    """
    Efficiency, drawn: base + sum(SHAP) against the model's actual prediction.

    Every point must sit on the diagonal.  Anything off it means the
    attributions do not add up to the thing they claim to explain, and the rest
    of these figures should not be read until it does.
    """
    ax.plot([preds.min(), preds.max()], [preds.min(), preds.max()],
            ls="--", lw=1, color="#999999")
    ax.scatter(preds, recon, s=30, color=COLOR_ACCENT, edgecolor="black",
               linewidth=0.3)
    err = float(np.max(np.abs(recon - preds)))
    ax.set_xlabel("model prediction (days)")
    ax.set_ylabel("base value + sum of SHAP values (days)")
    ax.set_title(f"Efficiency check: largest gap {err:.3g} days")


def panel_error(ax, values, preds, y_true, perf):
    """
    Total attribution size against how wrong the model was.

    The x axis is how far this patient's prediction sits from the base value --
    the total the attributions had to explain -- and the y axis is the model's
    absolute error on her.  A model with skill leaves the top-right corner
    empty: the patients it moves furthest from the average are the ones it
    should get right.  A flat cloud says the movement is not buying accuracy,
    whatever the attributions look like.
    """
    total = np.abs(np.asarray(values, dtype=float).sum(axis=1))
    err = np.abs(preds - y_true)
    preterm = y_true < PRETERM_THRESHOLD_DAYS
    ax.scatter(total[~preterm], err[~preterm], s=28, color=COLOR_TERM, alpha=0.8,
               edgecolor="none", label="term")
    ax.scatter(total[preterm], err[preterm], s=28, color=COLOR_PRETERM, alpha=0.85,
               edgecolor="none", label="preterm")
    ax.axhline(perf["baseline_mae"], color="#999999", ls="--", lw=1)
    ax.text(ax.get_xlim()[1], perf["baseline_mae"],
            " error of predicting one constant ", fontsize=7, color="#777777",
            ha="right", va="bottom")
    ax.set_xlabel("|total attribution| = |prediction − base value|  (days)")
    ax.set_ylabel("|prediction − actual|  (days)")
    ax.set_title("Does moving away from the average buy accuracy?")
    ax.legend(loc="upper left", fontsize=8)


def panel_cohorts(ax, values, order, feature_names, y_true, top_n=12):
    """
    Mean attribution for the patients who delivered preterm against the rest.

    Same items, split by what actually happened.  Bars pointing opposite ways
    are items the model uses to separate the two groups; bars pointing the same
    way are items it applies to everyone, which move predictions without
    discriminating.
    """
    order = list(order)[:top_n][::-1]
    preterm = np.asarray(y_true) < PRETERM_THRESHOLD_DAYS
    if preterm.sum() == 0 or (~preterm).sum() == 0:
        ax.text(0.5, 0.5, "only one outcome group present", ha="center", va="center")
        return
    y = np.arange(len(order))
    h = 0.38
    ax.barh(y + h / 2, [values[preterm, k].mean() for k in order], height=h,
            color=COLOR_PRETERM, label="preterm patients")
    ax.barh(y - h / 2, [values[~preterm, k].mean() for k in order], height=h,
            color=COLOR_TERM, label="term patients")
    ax.axvline(0, color="#333333", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([short_name(feature_names[k], 28) for k in order], fontsize=8)
    ax.set_xlabel("mean SHAP value (days)")
    ax.set_title("What the model attributes to each outcome group")
    ax.legend(loc="lower right", fontsize=8)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def figure_beeswarm(values, X_display, order, feature_names, outdir, note,
                    top_n=15, stem="shap"):
    fig, ax = plt.subplots(figsize=(11, 0.42 * min(top_n, len(order)) + 3))
    panel_beeswarm(fig, ax, values, X_display, order, feature_names, top_n=top_n)
    fig.tight_layout()
    caption(fig, note)
    return save(fig, outdir, f"{stem}_beeswarm.png")


def figure_bar(imp, outdir, note, top_n=15, stem="shap"):
    fig, ax = plt.subplots(figsize=(10, 0.42 * min(top_n, len(imp)) + 2.6))
    panel_bar(ax, imp, top_n=top_n)
    fig.tight_layout()
    caption(fig, note)
    return save(fig, outdir, f"{stem}_bar.png")


def figure_waterfalls(values, base, preds, X_display, y_true, feature_names,
                      outdir, note, top_n=10, stem="shap"):
    written = []
    for label, i in pick_patients(y_true, preds):
        fig, ax = plt.subplots(figsize=(10, 0.45 * (top_n + 1) + 2.6))
        title = (f"{label.replace('_', ' ')}  |  actual {y_true[i]:.0f} d, "
                 f"predicted {preds[i]:.1f} d "
                 f"({'preterm' if y_true[i] < PRETERM_THRESHOLD_DAYS else 'term'})")
        panel_waterfall(ax, values[i], float(base[i]), float(preds[i]),
                        X_display[i], feature_names, top_n=top_n, title=title)
        fig.tight_layout()
        caption(fig, note)
        written.append(save(fig, outdir, f"{stem}_waterfall_{label}.png"))
    return written


def figure_dependence(values, X_display, order, feature_names, outdir, note,
                      top_n=6, seed=DEFAULT_SEED, stem="shap"):
    picks = list(order)[:top_n]
    if not picks:
        return None
    ncols = min(3, len(picks))
    nrows = int(np.ceil(len(picks) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.2 * nrows),
                             squeeze=False)
    for ax, k in zip(axes.ravel(), picks):
        partner, _ = interaction_partner(values, X_display, k)
        panel_dependence(ax, values, X_display, k, partner, feature_names, seed=seed)
    for ax in axes.ravel()[len(picks):]:
        ax.axis("off")
    fig.suptitle("Attribution against the answer, coloured by the item that most "
                 "changes it", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    caption(fig, note)
    return save(fig, outdir, f"{stem}_dependence.png")


def figure_heatmap(values, order, feature_names, preds, outdir, note, top_n=15,
                   stem="shap"):
    fig, ax = plt.subplots(figsize=(13, 0.42 * min(top_n, len(order)) + 3.6))
    panel_heatmap(fig, ax, values, order, feature_names, preds, top_n=top_n)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    caption(fig, note)
    return save(fig, outdir, f"{stem}_heatmap.png")


def figure_diagnostics(values, recon, preds, y_true, order, feature_names, perf,
                       outdir, note, stem="shap"):
    fig, axes = plt.subplots(1, 3, figsize=(19, 6))
    panel_additivity(axes[0], recon, preds)
    panel_error(axes[1], values, preds, y_true, perf)
    panel_cohorts(axes[2], values, order, feature_names, y_true)
    fig.suptitle("Is the decomposition sound, and is the model it explains worth "
                 "explaining?", fontsize=12)
    fig.tight_layout()
    caption(fig, note)
    return save(fig, outdir, f"{stem}_diagnostics.png")


def figure_overview(values, X_display, imp, order, feature_names, preds, recon,
                    y_true, perf, outdir, note, verdict="", top_n=12, stem="shap"):
    fig = plt.figure(figsize=(19, 14))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.34, wspace=0.3)

    panel_beeswarm(fig, fig.add_subplot(gs[0, 0]), values, X_display, order,
                   feature_names, top_n=top_n)
    panel_bar(fig.add_subplot(gs[0, 1]), imp, top_n=top_n)
    panel_heatmap(fig, fig.add_subplot(gs[1, 0]), values, order, feature_names,
                  preds, top_n=min(top_n, 10))
    panel_error(fig.add_subplot(gs[1, 1]), values, preds, y_true, perf)

    if not verdict:
        skill = perf["skill_vs_constant"]
        verdict = ("the model does NOT beat a constant prediction on these rows"
                   if not np.isfinite(skill) or skill <= 0
                   else f"the model beats a constant by {100 * skill:.1f}% of MAE")
    fig.suptitle(f"SHAP on the trained network — {verdict}", fontsize=13)
    caption(fig, note)
    return save(fig, outdir, f"{stem}_overview.png")


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

def _json_safe(obj):
    """NaN and Infinity are not JSON; turn them into null so the file parses."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def save_tables(values, base, preds, y_true, fold, X_display, feature_names, imp,
                outdir, setup, stem="shap"):
    """Per-patient attributions, the global ranking, and the run's settings."""
    written = []

    wide = os.path.join(outdir, f"{stem}_values.csv")
    with open(wide, "w") as fh:
        cols = (["row", "fold", "actual_days", "predicted_days", "base_value_days",
                 "sum_shap_days"]
                + [f"shap[{n}]" for n in feature_names]
                + [f"answer[{n}]" for n in feature_names])
        fh.write(",".join(f'"{c}"' if "," in c else c for c in cols) + "\n")
        for i in range(len(values)):
            rec = ([str(i), str(fold[i]), f"{y_true[i]:.1f}", f"{preds[i]:.4f}",
                    f"{float(base[i]):.4f}", f"{values[i].sum():.4f}"]
                   + [f"{v:.6f}" for v in values[i]]
                   + [f"{v:g}" for v in X_display[i]])
            fh.write(",".join(rec) + "\n")
    written.append(wide)

    ranking = os.path.join(outdir, f"{stem}_importance.csv")
    cols = ["rank", "feature", "mean_abs_shap", "mean_shap", "direction", "sd_shap",
            "p95_abs_shap", "max_abs_shap", "share_of_total", "mc_stderr"]
    with open(ranking, "w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in imp:
            out = []
            for c in cols:
                v = r[c]
                if isinstance(v, float):
                    out.append("" if not np.isfinite(v) else f"{v:.6f}")
                else:
                    out.append(str(v))
            fh.write(",".join(out) + "\n")
    written.append(ranking)

    summary = {
        "setup": setup,
        "base_value_days": float(np.mean(base)),
        "performance": setup["performance"],
        "importance": [{k: r[k] for k in
                        ("rank", "feature", "mean_abs_shap", "mean_shap",
                         "direction", "share_of_total")} for r in imp],
    }
    path = os.path.join(outdir, f"{stem}_summary.json")
    with open(path, "w") as fh:
        json.dump(_json_safe(summary), fh, indent=2, allow_nan=False)
    written.append(path)
    return written


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def format_report(imp, setup, top_n=15):
    perf = setup["performance"]
    L = []
    L.append("=== The model being explained ===")
    L.append(f"  checkpoint          : {setup['checkpoint']}")
    L.append(f"  architecture        : {setup['architecture']}")
    L.append(f"  explained rows      : {perf['n']} patients ({setup['rows']})")
    L.append("")
    L.append("  BEFORE reading any attribution below, read these four numbers:")
    L.append(f"    MAE                        : {perf['mae_days']:.2f} days")
    L.append(f"    MAE of one constant        : {perf['baseline_mae']:.2f} days "
             f"(best of train mean / median)")
    L.append(f"    R^2                        : {perf['r2']:+.3f}")
    L.append(f"    spread of its predictions  : {perf['pred_sd_days']:.2f} days "
             f"(the outcome's own spread is {perf['true_sd_days']:.2f})")
    skill = perf["skill_vs_constant"]
    if np.isfinite(skill):
        L.append(f"    skill vs that constant     : {100 * skill:.1f}% of MAE removed")

    by_fold = setup.get("performance_by_fold") or {}
    if len(by_fold) > 1:
        L.append("")
        L.append("  Split by fold, because a pooled number over rows the network was fitted")
        L.append("  on is not a measure of anything:")
        L.append(f"    {'fold':<8}{'n':>5}{'MAE':>9}{'constant':>10}{'R^2':>9}{'beats constant?':>18}")
        for name, pf in by_fold.items():
            beats = "yes" if pf["mae_days"] < pf["baseline_mae"] else "NO"
            L.append(f"    {name:<8}{pf['n']:>5}{pf['mae_days']:>9.2f}"
                     f"{pf['baseline_mae']:>10.2f}{pf['r2']:>+9.3f}{beats:>18}")

    # The verdict is taken from the held-out fold when there is one: that is the
    # only fold where beating a constant means the model learned something
    # rather than remembered it.
    judged = by_fold.get("test") or by_fold.get("val") or perf
    judged_name = ("test" if "test" in by_fold
                   else ("val" if "val" in by_fold else setup["rows"]))
    j_skill = judged["skill_vs_constant"]
    if not np.isfinite(j_skill) or j_skill <= 0:
        L.append("")
        L.append(f"  *** ON THE {judged_name.upper()} FOLD THIS MODEL DOES NOT BEAT PREDICTING")
        L.append("  *** A CONSTANT. ***")
        L.append("  The SHAP values below are still exact -- they add up to the predictions,")
        L.append("  and they reproduce on a rerun. But they are an exact decomposition of a")
        L.append("  function with no demonstrated skill on unseen patients, so they describe")
        L.append("  how this network distributes noise across the questionnaire, not which")
        L.append("  items matter for gestational age. If the training fold is included in")
        L.append("  --rows, much of what follows is a decomposition of memorisation.")
        L.append("  Treat the ranking as a property of this fitted checkpoint. Do not carry")
        L.append("  it into a clinical sentence, and re-run with --rows test to see what the")
        L.append("  model does on patients it has never been shown.")

    L.append("")
    L.append("=== Attribution setup ===")
    L.append(f"  engine              : {setup['engine_desc']}")
    L.append(f"  background          : {setup['background_desc']}")
    L.append(f"  base value          : {setup['base_value']:.2f} days "
             f"(the model's mean prediction over that background)")
    L.append(f"  units               : DAYS. positive = later delivery, "
             f"negative = earlier (toward preterm).")
    add = setup["additivity"]
    ok = np.isfinite(add["max_abs_days"]) and add["max_abs_days"] < 0.5
    L.append(f"  efficiency check    : base + sum(SHAP) vs prediction, largest gap "
             f"{add['max_abs_days']:.3g} days  [{'pass' if ok else 'FAIL'}]")
    if not ok:
        L.append("    A gap this large means the decomposition is not describing these")
        L.append("    predictions. Raise --max-evals (or --n-perm), or switch engines.")
    if setup.get("cross_check"):
        cc = setup["cross_check"]
        L.append(f"  cross-check         : {cc['n_checked']} patients re-explained with the "
                 f"builtin sampler; largest disagreement {cc['max_abs_days']:.3g} days")
    if setup.get("mc_stderr_max") is not None:
        L.append(f"  sampling noise      : largest Monte-Carlo standard error "
                 f"{setup['mc_stderr_max']:.3g} days")

    L.append("")
    L.append("=== What the model uses ===")
    L.append(f"  {'#':<4}{'item':<38}{'mean|SHAP|':>12}{'mean SHAP':>12}"
             f"{'direction':>11}{'share':>8}")
    for r in imp[:top_n]:
        L.append(f"  {r['rank']:<4}{short_name(r['feature'], 36):<38}"
                 f"{r['mean_abs_shap']:>12.3f}"
                 f"{r['mean_shap']:>+12.3f}"
                 f"{r['direction']:>11.2f}"
                 f"{100 * r['share_of_total']:>7.1f}%")
    L.append("  mean|SHAP| is days moved in either direction; mean SHAP is the net move.")
    L.append("  direction = |mean| / mean|.| on [0,1]: 1 means the item pushes every patient")
    L.append("  the same way, near 0 means it pushes different patients opposite ways and")
    L.append("  only the magnitude is interpretable.")

    mixed = [r for r in imp[:top_n]
             if np.isfinite(r["direction"]) and r["direction"] < 0.4]
    if mixed:
        L.append("")
        L.append("  CONTEXT-DEPENDENT (direction < 0.4) -- no single sentence describes these:")
        for r in mixed:
            L.append(f"    {short_name(r['feature'], 34):<36} "
                     f"mean|SHAP|={r['mean_abs_shap']:.3f} d  "
                     f"net={r['mean_shap']:+.3f} d")

    total_abs = sum(r["mean_abs_shap"] for r in imp)
    top3 = sum(r["mean_abs_shap"] for r in imp[:3])
    L.append("")
    L.append("=== Reading this ===")
    if total_abs > 0:
        L.append(f"  The top 3 items carry {100 * top3 / total_abs:.0f}% of the total attribution "
                 f"mass; all {len(imp)} together move")
        L.append(f"  a typical prediction {total_abs:.1f} days in aggregate.")
    L.append("  SHAP explains the MODEL. It is not causal, it is not a hypothesis test, and")
    L.append("  with items that ask overlapping questions it splits shared credit between")
    L.append("  them in a way that depends on the background chosen above.")
    L.append("  input_output_hypothesis.py tests whether an item relates to the outcome at")
    L.append("  all; pca_analysis.py measures how much the items duplicate each other.")
    return "\n".join(L)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(
        description="SHAP attributions for the trained gestational-age network, "
                    "in days, against an explicit background population.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--checkpoint", default="models/mlp_gestational_age.pt",
                   help="Checkpoint written by train.py's save_outputs().")
    p.add_argument("--npz", default=None,
                   help="Load a saved data_preprocess.py run instead of recomputing "
                        "the split. feature_scaler.pkl beside it, if present, is used "
                        "to show answers as the original questionnaire codes.")
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                   help="Passed to preprocess() when --npz is not used.")
    p.add_argument("--outdir", default=None,
                   help="Where to write figures and tables (default: <script dir>/figures).")
    p.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE,
                   help="Passed to preprocess() when --npz is not used.")
    p.add_argument("--val-size", type=float, default=0.0,
                   help="Passed to preprocess() when --npz is not used.")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help="Split seed, background subsample, permutation and jitter seed.")
    p.add_argument("--device", default="cpu", help="torch device, e.g. 'cuda'.")
    p.add_argument("--rows", choices=["all", "train", "val", "test"], default="all",
                   help="Which patients get explained. 'all' gives the fullest "
                        "picture; 'test' restricts it to patients the model never "
                        "saw, which is the honest read if the values will be quoted.")
    p.add_argument("--engine", choices=["auto", "permutation", "kernel", "builtin", "deep"],
                   default="auto",
                   help="'auto' uses the shap package's permutation explainer when "
                        "shap is installed and the builtin sampler otherwise. The "
                        "engine that actually ran is recorded in the report.")
    p.add_argument("--background", choices=["train", "baseline", "median", "all"],
                   default="train",
                   help="The reference population. 'train': a subsample of the "
                        "training fold. 'baseline': one synthetic patient at the "
                        "lowest answer on every item. This choice changes every "
                        "number produced.")
    p.add_argument("--background-size", type=int, default=64,
                   help="Rows kept when --background train. Cost is linear in this.")
    p.add_argument("--max-evals", type=int, default=1000,
                   help="Model evaluations per patient for the shap engines. More "
                        "is more accurate and linearly slower.")
    p.add_argument("--n-perm", type=int, default=48,
                   help="Orderings sampled per patient by the builtin engine "
                        "(antithetic, so effectively half that many draws).")
    p.add_argument("--cross-check", type=int, default=0,
                   help="Re-explain this many patients with the builtin sampler and "
                        "report the largest disagreement. 5 is enough to catch a "
                        "wiring bug.")
    p.add_argument("--top-features", type=int, default=15,
                   help="Items shown in the beeswarm, bar chart and heatmap.")
    p.add_argument("--top-dependence", type=int, default=6,
                   help="Items given their own dependence panel.")
    p.add_argument("--waterfall-items", type=int, default=10,
                   help="Individual contributions itemised in a waterfall before the "
                        "rest are pooled.")
    p.add_argument("--no-figures", action="store_true", help="Print the report only.")
    p.add_argument("--no-tables", action="store_true", help="Skip the CSVs and JSON.")
    args = p.parse_args(argv)

    outdir = args.outdir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "figures")
    os.makedirs(outdir, exist_ok=True)

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(
            f"{args.checkpoint} not found. Train a model first -- train.py writes "
            f"models/mlp_gestational_age.pt.")

    if args.npz:
        if not os.path.exists(args.npz):
            raise FileNotFoundError(
                f"{args.npz} not found. Run data_preprocess.py first, or drop --npz "
                f"to recompute the split here.")
        d = load_from_npz(args.npz)
        scaler = find_feature_scaler(args.npz)
        source = f"saved run: {args.npz}"
    else:
        d = preprocess(data_dir=args.data_dir, test_size=args.test_size,
                       val_size=args.val_size, seed=args.seed)
        scaler = d["feature_scaler"]
        source = (f"fresh split: test={args.test_size}, val={args.val_size}, "
                  f"seed={args.seed}, stratified")

    data = gather(d)
    feature_names = list(data["feature_names"])
    model, ckpt = load_model(args.checkpoint, device=args.device)

    n_expected = int(ckpt["architecture"]["n_features"])
    if n_expected != len(feature_names):
        raise ValueError(
            f"The checkpoint was trained on {n_expected} features but this data has "
            f"{len(feature_names)}. They are not the same preprocessing run; "
            f"re-point --npz or retrain.")

    mask = (np.ones(len(data["X"]), dtype=bool) if args.rows == "all"
            else data["fold"] == args.rows)
    if mask.sum() < 2:
        raise ValueError(f"--rows {args.rows} leaves only {int(mask.sum())} patients.")

    X = data["X"][mask]
    y_true = data["ga_days"][mask]
    fold = data["fold"][mask]
    X_display, codes_ok = original_codes(X, scaler)

    f = make_predict_fn(model, ckpt, device=args.device)
    preds = f(X)
    train_mean = float(np.mean(data["ga_days"][data["fold"] == "train"]))
    train_median = float(np.median(data["ga_days"][data["fold"] == "train"]))
    perf = model_performance(y_true, preds, train_mean, train_median)
    # Broken out per fold as well, because an aggregate over --rows all is
    # dominated by rows the network was fitted on.  A model that memorised its
    # training fold looks skilful in the pooled number and can be worse than a
    # constant on the patients it has never seen; only the split shows that,
    # and it decides how much of the ranking below is worth quoting.
    perf_by_fold = {
        name: model_performance(y_true[fold == name], preds[fold == name],
                                train_mean, train_median)
        for name in ("train", "val", "test") if np.any(fold == name)
    }

    background = build_background(data["X_train"], mode=args.background,
                                  size=args.background_size, seed=args.seed)

    engine = args.engine
    if engine == "auto":
        engine = "permutation" if shap_available() else "builtin"
    if engine != "builtin" and not shap_available():
        raise ImportError(
            f"--engine {engine} needs the shap package, which is not importable. "
            f"Install it into the venv with `pip install --no-index shap` (it is in "
            f"the Alliance wheelhouse for cp311), or use --engine builtin, which is "
            f"implemented in this file and needs nothing extra.")

    print(f"[shap] explaining {int(mask.sum())} patients with engine '{engine}' "
          f"against {len(background)} background row(s)...", flush=True)

    stderr = None
    if engine == "builtin":
        values, base, stderr = shapley_permutation(
            f, X, background, n_perm=args.n_perm, seed=args.seed)
        engine_desc = (f"builtin antithetic permutation sampler, {args.n_perm} "
                       f"orderings x {len(background)} reference rows per patient "
                       f"(exactly additive by construction)")
    else:
        values, base = shapley_with_shap(
            f, X, background, engine=engine, max_evals=args.max_evals,
            model=model, ckpt=ckpt, device=args.device, seed=args.seed)
        engine_desc = {
            "permutation": f"shap PermutationExplainer, max_evals={args.max_evals}",
            "kernel": f"shap KernelExplainer, nsamples={args.max_evals}",
            "deep": "shap DeepExplainer (DeepLIFT rescale rule -- an APPROXIMATION "
                    "to Shapley values, not an estimator of them)",
        }[engine]

    add = additivity_error(values, base, preds)
    cc = cross_check(f, X, background, values, args.cross_check, args.seed) \
        if (args.cross_check and engine != "builtin") else None

    imp = importance_table(values, feature_names, stderr=stderr)
    order = [r["feature_index"] for r in imp]

    background_desc = {
        "train": f"{len(background)} rows sampled from the training fold",
        "baseline": "one synthetic patient at the lowest answer on every item",
        "median": "one synthetic patient at the per-item median answer",
        "all": f"the whole training fold ({len(background)} rows)",
    }[args.background]

    setup = {
        "source": source,
        "checkpoint": args.checkpoint,
        "architecture": ckpt["architecture"],
        "rows": args.rows,
        "engine": engine,
        "engine_desc": engine_desc,
        "background": args.background,
        "background_desc": background_desc,
        "background_size": int(len(background)),
        "base_value": float(np.mean(base)),
        "max_evals": args.max_evals,
        "n_perm": args.n_perm,
        "seed": args.seed,
        "codes_ok": bool(codes_ok),
        "performance": perf,
        "performance_by_fold": perf_by_fold,
        "additivity": {k: v for k, v in add.items() if k != "reconstructed"},
        "cross_check": cc,
        "mc_stderr_max": (float(np.max(stderr)) if stderr is not None else None),
    }

    print()
    print(format_report(imp, setup, top_n=args.top_features))

    # The caption verdict follows the report's: judged on held-out patients when
    # any are present, not on the pooled number.
    judged = perf_by_fold.get("test") or perf_by_fold.get("val") or perf
    judged_name = "test" if "test" in perf_by_fold else (
        "val" if "val" in perf_by_fold else args.rows)
    skill = judged["skill_vs_constant"]
    verdict = (f"model does NOT beat a constant prediction on the {judged_name} fold"
               if not np.isfinite(skill) or skill <= 0
               else f"model beats a constant by {100 * skill:.1f}% of MAE "
                    f"on the {judged_name} fold")
    note = (f"{int(mask.sum())} patients ({args.rows})"
            f" | {engine_desc}"
            f" | background: {background_desc}, base value {float(np.mean(base)):.1f} d"
            f" | values in DAYS, + = later delivery"
            f" | {verdict}"
            f" | {source}")

    written = []
    if not args.no_figures:
        written += [
            figure_overview(values, X_display, imp, order, feature_names, preds,
                            add["reconstructed"], y_true, perf, outdir, note,
                            verdict=verdict, top_n=args.top_features),
            figure_beeswarm(values, X_display, order, feature_names, outdir, note,
                            top_n=args.top_features),
            figure_bar(imp, outdir, note, top_n=args.top_features),
            figure_heatmap(values, order, feature_names, preds, outdir, note,
                           top_n=args.top_features),
            figure_diagnostics(values, add["reconstructed"], preds, y_true, order,
                               feature_names, perf, outdir, note),
        ]
        written += figure_waterfalls(values, base, preds, X_display, y_true,
                                     feature_names, outdir, note,
                                     top_n=args.waterfall_items)
        dep = figure_dependence(values, X_display, order, feature_names, outdir,
                                note, top_n=args.top_dependence, seed=args.seed)
        if dep:
            written.append(dep)
    if not args.no_tables:
        written += save_tables(values, base, preds, y_true, fold, X_display,
                               feature_names, imp, outdir, setup)

    if written:
        print(f"\n[SAVED] {outdir}")
        for path in written:
            print("        ", os.path.basename(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
