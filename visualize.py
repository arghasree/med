#!/usr/bin/env python
"""
PCA visualisation of the PTB / NPTB feature space.

Runs on the output of `data_preprocess.py`, so the space you are looking at is
exactly the space a model would be trained on: 23 questionnaire items,
min-max scaled, split into stratified folds.

What it draws
-------------
  pca_overview.png          one-page summary: scree, class scatter, GA scatter,
                            loadings. Start here.
  pca_scree.png             how much variance each component carries, plus the
                            cumulative curve and the 80/90/95% crossings.
  pca_scatter_class.png     PC1 vs PC2, coloured preterm / term, with 95%
                            covariance ellipses and train vs test as marker
                            shape. This is the "are the two groups separable?"
                            picture.
  pca_scatter_ga.png        PC1 vs PC2 coloured by gestational age in days.
                            The target is continuous, so this shows whether the
                            space carries a gradient rather than a split.
  pca_biplot.png            PC1 vs PC2 with arrows for the strongest-loading
                            items, so you can read what the axes mean.
  pca_loadings.png          heatmap of item loadings on PC1-PC4.
  pca_components_vs_ga.png  each of the first four components against
                            gestational age, with the correlation.

It also writes `pca_loadings.csv` and `pca_summary.json`, and prints a text
report: variance explained, each component's correlation with gestational age,
and each component's AUC as a one-number preterm classifier.

Penultimate-layer (embedding) visualisation
--------------------------------------------
Pass `--checkpoint` (a checkpoint written by train.py's save_outputs(), e.g.
models/mlp_gestational_age.pt) to also PCA the *model's* feature space
instead of the raw questionnaire items: the activation the frozen backbone
hands to the output node, for train/val/test. This is meant for the "freeze
the backbone and look at the feature space" experiment.

train.py's GestationalAgeMLP has no separate backbone/head submodule -- it
is one nn.Sequential ("net") of n_layers x (Linear, ReLU, Dropout) blocks
followed by a final Linear(hidden, 1). "The input to the output node" is
therefore the output of the last Dropout block (a no-op in eval mode,
`net.{3 * n_layers - 1}`), auto-detected from the checkpoint's own
architecture dict -- override with --penultimate-layer-name only if you
trained something else.

It writes the same panels again, prefixed `embed_` instead of `pca_`:

  embed_overview.png, embed_scree.png, embed_scatter_class.png,
  embed_scatter_ga.png, embed_components_vs_ga.png (this is the one with the
  fitted regression line -- PC score vs gestational age, per component),
  embed_loadings.csv, embed_summary.json.

This imports train.py, so it requires torch (not part of the default
scipy-stack venv -- add it yourself); the raw-feature PCA above does not
need torch and still runs without --checkpoint.

Why the AUC matters
-------------------
An AUC near 0.50 means that component carries no preterm signal at all. If the
leading components all sit near 0.50, the questionnaire items do not separate
the two groups linearly, which is consistent with the constant-prediction
baseline in `data_preprocess.py` beating the notebook's network. These plots
are the quickest way to see whether there is structure worth modelling.

Choices worth knowing about
---------------------------
  * PCA IS FITTED ON THE TRAINING FOLD ONLY by default, and the other folds are
    projected into that same rotation. This mirrors the scaler in
    `data_preprocess.py`. For a purely descriptive figure -- one that is never
    used to pick a preprocessing step -- `--fit-on all` is defensible and shows
    the structure of the whole cohort. The figure caption always records which
    was used.

  * NO STANDARDISATION by default. The features arrive already min-max scaled,
    and this shows the space as the model actually sees it. `--standardize`
    z-scores first (fitted on the training fold), which is the conventional
    choice for questionnaire items but up-weights rare responses: an item
    almost everyone answers 0 to gets stretched to the same spread as a common
    one. Worth running both ways and comparing.

  * PCA is linear. Two groups can be perfectly separable and still overlap
    completely in PC1 vs PC2. A flat picture here is evidence, not proof.

Running it
----------
Nothing here is heavy -- 135 rows and 23 columns -- but it still belongs in a
job rather than on the login node. `data_preprocess.py` must have been run
first if you use `--npz`; the default calls it directly. matplotlib comes from
scipy-stack, so the existing venv needs no additions.

    #!/bin/bash
    #SBATCH --account=aip-guzdial
    #SBATCH --job-name=ptb_pca
    #SBATCH --time=00:10:00
    #SBATCH --cpus-per-task=1
    #SBATCH --mem=4G
    #SBATCH --output=/scratch/arghasre/Mashfiq/Arghasree/David_olson/pca-%j.out
    #SBATCH --error=/scratch/arghasre/Mashfiq/Arghasree/David_olson/pca-%j.err
    set -euo pipefail
    module load StdEnv/2023 python/3.11 scipy-stack/2025a
    source /scratch/arghasre/Mashfiq/Arghasree/David_olson/venv/bin/activate
    cd /scratch/arghasre/Mashfiq/Arghasree/David_olson
    python visualize.py
    python visualize.py --standardize --outdir figures_standardized

Usage
-----
    python visualize.py                          # figures/ from a fresh split
    python visualize.py --val-size 0.15          # include a validation fold
    python visualize.py --npz processed/ptb_nptb_preprocessed.npz
    python visualize.py --fit-on all --standardize
    python visualize.py --val-size 0.15 \
        --checkpoint models/mlp_gestational_age.pt   # + embed_*.png
"""

import argparse
import json
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")          # no display on a compute node; must precede pyplot
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from data_preprocess import (
    preprocess,
    DEFAULT_DATA_DIR,
    DEFAULT_SEED,
    DEFAULT_TEST_SIZE,
    PRETERM_THRESHOLD_DAYS,
)

# --------------------------------------------------------------------------
# Appearance
# --------------------------------------------------------------------------

# Okabe-Ito, safe for the common colour-vision deficiencies.
COLOR_PRETERM = "#D55E00"   # vermillion
COLOR_TERM = "#0072B2"      # blue
COLOR_ACCENT = "#009E73"    # green, for reference lines
GA_CMAP = "viridis"

FOLD_MARKERS = {"train": "o", "val": "s", "test": "X"}
FOLD_ALPHA = {"train": 0.55, "val": 0.75, "test": 0.95}
FOLD_SIZE = {"train": 42, "val": 52, "test": 85}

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
# Data assembly
# --------------------------------------------------------------------------

def gather(d):
    """
    Flatten the preprocess() dict into one stacked view.

    Returns a dict with X (scaled features), fold labels, preterm flags,
    gestational ages in days, and the feature names.
    """
    folds, Xs, pts, gas = [], [], [], []
    for name in ("train", "val", "test"):
        X = d[f"X_{name}"]
        if len(X) == 0:
            continue
        Xs.append(np.asarray(X, dtype=float))
        pts.append(np.asarray(d[f"preterm_{name}"], dtype=int))
        gas.append(np.asarray(d[f"y_{name}_days"], dtype=float))
        folds.append(np.array([name] * len(X)))

    return {
        "X": np.vstack(Xs),
        "fold": np.concatenate(folds),
        "preterm": np.concatenate(pts),
        "ga_days": np.concatenate(gas),
        "feature_names": list(d["feature_names"]),
        "X_train": np.asarray(d["X_train"], dtype=float),
    }


def load_from_npz(path):
    """Rebuild the same view from a saved data_preprocess.py run."""
    z = np.load(path, allow_pickle=True)
    d = {"feature_names": z["feature_names"].tolist()}
    for name in ("train", "val", "test"):
        d[f"X_{name}"] = z[f"X_{name}"]
        d[f"preterm_{name}"] = z[f"preterm_{name}"]
        d[f"y_{name}_days"] = z[f"y_{name}_days"]
    return d


def fit_pca(data, fit_on="train", standardize=False, seed=DEFAULT_SEED):
    """
    Fit the projection, then apply it to every row.

    `fit_on="train"` keeps the test fold out of the rotation, matching how the
    scaler is fitted in data_preprocess.py.
    """
    X_all = data["X"]
    X_fit = data["X_train"] if fit_on == "train" else X_all

    scaler = None
    if standardize:
        scaler = StandardScaler().fit(X_fit)
        X_fit = scaler.transform(X_fit)
        X_all = scaler.transform(X_all)

    n_components = min(X_fit.shape[0], X_fit.shape[1])
    pca = PCA(n_components=n_components, random_state=seed).fit(X_fit)
    scores = pca.transform(X_all)
    return pca, scores, scaler


# --------------------------------------------------------------------------
# Penultimate-layer (embedding) extraction -- backbone frozen, torch only
# --------------------------------------------------------------------------
#
# Uses the real GestationalAgeMLP from train.py, not a placeholder: that
# model is one nn.Sequential ("net") of n_layers x (Linear, ReLU, Dropout)
# blocks, then a final Linear(hidden, 1) output node. There is no separate
# backbone/head submodule to point at -- the "input to the output node" is
# the output of the last Dropout block (a no-op in eval mode), which is
# `net.{3 * n_layers - 1}` in named_modules().

def load_model(checkpoint_path, device="cpu"):
    """
    Load a checkpoint saved by train.py's save_outputs() -- state_dict plus
    the architecture dict needed to rebuild GestationalAgeMLP -- via
    train.py's own load_model(). Freezes every parameter, per the "freeze
    the backbone and look at the feature space" plan; train.load_model()
    already leaves it in eval mode.

    Returns (model, ckpt); ckpt carries the architecture dict used by
    penultimate_layer_name() below.
    """
    from train import load_model as _train_load_model

    model, ckpt = _train_load_model(checkpoint_path, device=device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ckpt


def penultimate_layer_name(ckpt):
    """The module whose output feeds train.py's GestationalAgeMLP output node."""
    n_layers = ckpt["architecture"]["n_layers"]
    return f"net.{3 * n_layers - 1}"


def output_affine_in_pc_days(model, pca, scaler, ckpt, pcx=0, pcy=1):
    """
    The model's output node, restricted to the (pcx, pcy) plane of a PCA
    fitted on its own penultimate-layer activations, with every other
    retained component held at its training-fold mean (score 0).

    The output layer is a single un-activated Linear, so this restriction
    is exact and affine in the two PC scores:

        predicted_days = intercept + x * slope_x + y * slope_y

    This is meaningful ONLY for a PCA fitted on the model's own embedding
    space (the --checkpoint path below). The raw-feature PCA is separated
    from the output node by four nonlinear (ReLU) hidden layers, so no
    single affine map connects a raw-feature PC score to a prediction.
    """
    linear = model.net[-1]                       # nn.Linear(hidden, 1): the output node
    w = linear.weight.detach().cpu().numpy().ravel()
    b = float(linear.bias.detach().cpu().numpy()[0])

    comp_x = pca.components_[pcx]
    comp_y = pca.components_[pcy]
    mean = pca.mean_

    if scaler is not None:
        scale, s_mean = scaler.scale_, scaler.mean_
        slope_x = float(np.dot(w, comp_x * scale))
        slope_y = float(np.dot(w, comp_y * scale))
        intercept = float(np.dot(w, mean * scale + s_mean) + b)
    else:
        slope_x = float(np.dot(w, comp_x))
        slope_y = float(np.dot(w, comp_y))
        intercept = float(np.dot(w, mean) + b)

    if ckpt.get("scale_target", True):
        lo, hi = ckpt["target_min_days"], ckpt["target_max_days"]
        span = hi - lo
        slope_x, slope_y, intercept = slope_x * span, slope_y * span, intercept * span + lo

    return slope_x, slope_y, intercept


def extract_penultimate_features(model, X, layer_name, device="cpu"):
    """
    Forward-hooks `layer_name` -- the submodule whose output feeds the
    output node -- and returns that output as a numpy array.

    Works regardless of the rest of the model's structure, as long as
    `layer_name` names a real submodule. If it doesn't, the error message
    lists what is available; point --penultimate-layer-name at the right one.
    """
    import torch

    modules = dict(model.named_modules())
    module = modules.get(layer_name)
    if module is None:
        available = ", ".join(n for n in modules if n) or "(no named submodules)"
        raise ValueError(f"No submodule named '{layer_name}'. Available: {available}")

    captured = {}

    def hook(_mod, _inputs, output):
        captured["value"] = output.detach()

    handle = module.register_forward_hook(hook)
    try:
        model.eval()
        with torch.no_grad():
            x_t = torch.as_tensor(X, dtype=torch.float32, device=device)
            model(x_t)
    finally:
        handle.remove()
    return captured["value"].cpu().numpy()


def gather_embeddings(d, model, layer_name, device="cpu"):
    """
    Same shape as gather(), but X is the penultimate-layer activation for
    each row -- the model's feature space -- instead of the raw
    questionnaire items.
    """
    folds, Xs, pts, gas = [], [], [], []
    for name in ("train", "val", "test"):
        X = d[f"X_{name}"]
        if len(X) == 0:
            continue
        feats = extract_penultimate_features(model, np.asarray(X, dtype=float),
                                              layer_name, device)
        Xs.append(feats)
        pts.append(np.asarray(d[f"preterm_{name}"], dtype=int))
        gas.append(np.asarray(d[f"y_{name}_days"], dtype=float))
        folds.append(np.array([name] * len(X)))

    X_train_feats = extract_penultimate_features(
        model, np.asarray(d["X_train"], dtype=float), layer_name, device)

    return {
        "X": np.vstack(Xs),
        "fold": np.concatenate(folds),
        "preterm": np.concatenate(pts),
        "ga_days": np.concatenate(gas),
        "feature_names": [f"embed_dim_{i}" for i in range(X_train_feats.shape[1])],
        "X_train": X_train_feats,
    }


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def pc_label(pca, i):
    """'PC1 (18.4% of variance)'"""
    return f"PC{i + 1} ({100 * pca.explained_variance_ratio_[i]:.1f}% of variance)"


def confidence_ellipse(ax, x, y, n_std=2.0, **kwargs):
    """
    Draw a covariance ellipse. n_std=2 covers roughly 95% of a 2-D normal.

    Silently does nothing when there are too few points to estimate a
    covariance, which can happen if a fold has very few preterm cases.
    """
    if len(x) < 3:
        return None
    cov = np.cov(x, y)
    if not np.all(np.isfinite(cov)):
        return None
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    if np.any(vals <= 0):
        return None
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2 * n_std * np.sqrt(vals)
    ell = Ellipse((np.mean(x), np.mean(y)), width, height, angle=angle,
                  fill=False, **kwargs)
    ax.add_patch(ell)
    return ell


def draw_level_line(ax, slope_x, slope_y, intercept, level, **kwargs):
    """
    Draws the line where `intercept + slope_x*x + slope_y*y == level`,
    clipped to the axes' current view, without letting it expand that view
    (a near-vertical or near-horizontal line would otherwise blow up the
    autoscale). Does nothing if both slopes are ~0 (a degenerate line).
    """
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    if abs(slope_y) > 1e-12:
        xs = np.array(xlim)
        ys = (level - intercept - slope_x * xs) / slope_y
    elif abs(slope_x) > 1e-12:
        ys = np.array(ylim)
        xs = np.full_like(ys, (level - intercept) / slope_x)
    else:
        return
    ax.plot(xs, ys, **kwargs)
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)


def caption(fig, text):
    """One line at the bottom recording how the projection was built."""
    fig.text(0.5, -0.02, text, ha="center", va="top", fontsize=8, color="#555555")


def save(fig, outdir, name):
    path = os.path.join(outdir, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# Individual panels — each takes an axis so the overview can reuse them
# --------------------------------------------------------------------------

def panel_scree(ax, pca, max_components=None):
    ratio = pca.explained_variance_ratio_
    k = max_components or len(ratio)
    k = min(k, len(ratio))
    idx = np.arange(1, k + 1)

    ax.bar(idx, 100 * ratio[:k], color=COLOR_TERM, alpha=0.75,
           label="individual")
    ax.set_xlabel("Component")
    ax.set_ylabel("Variance explained (%)")
    ax.set_xticks(idx[::max(1, k // 12)])

    ax2 = ax.twinx()
    cumulative = 100 * np.cumsum(ratio[:k])
    ax2.plot(idx, cumulative, color=COLOR_PRETERM, marker="o", markersize=3,
             linewidth=1.5, label="cumulative")
    ax2.set_ylabel("Cumulative (%)")
    ax2.set_ylim(0, 105)
    ax2.grid(False)

    # Where the cumulative curve crosses the usual thresholds.
    full_cumulative = 100 * np.cumsum(ratio)
    for threshold in (80, 90, 95):
        n_needed = int(np.searchsorted(full_cumulative, threshold) + 1)
        if n_needed <= k:
            ax2.axhline(threshold, color=COLOR_ACCENT, linewidth=0.8,
                        linestyle=":", alpha=0.8)
            ax2.annotate(f"{threshold}% at PC{n_needed}",
                         xy=(k, threshold), xytext=(-4, 3),
                         textcoords="offset points",
                         ha="right", fontsize=7, color=COLOR_ACCENT)

    ax.set_title("How much structure is there?")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR_TERM, alpha=0.75),
               plt.Line2D([], [], color=COLOR_PRETERM, marker="o", markersize=3)]
    ax.legend(handles, ["individual", "cumulative"], loc="center right", fontsize=8)


def panel_scatter_class(ax, pca, scores, data, pcx=0, pcy=1, ellipses=True,
                        boundary=None):
    """
    `boundary`, if given, is (slope_x, slope_y, intercept, level, label) --
    the model's output-layer decision boundary from output_affine_in_pc_days(),
    thresholded at `level` days. See that function's docstring for when this
    is and isn't meaningful.
    """
    preterm = data["preterm"]
    fold = data["fold"]

    for label, color, name in ((0, COLOR_TERM, "Term (GA >= 259 d)"),
                               (1, COLOR_PRETERM, "Preterm (GA < 259 d)")):
        for f in ("train", "val", "test"):
            m = (preterm == label) & (fold == f)
            if not m.any():
                continue
            ax.scatter(scores[m, pcx], scores[m, pcy],
                       c=color, marker=FOLD_MARKERS[f], s=FOLD_SIZE[f],
                       alpha=FOLD_ALPHA[f], linewidths=0.6,
                       edgecolors="white" if f != "test" else "black",
                       label=f"{name} - {f}")
        if ellipses:
            m = preterm == label
            confidence_ellipse(ax, scores[m, pcx], scores[m, pcy],
                               n_std=2.0, edgecolor=color, linewidth=1.6,
                               linestyle="--", alpha=0.9)

    if boundary is not None:
        slope_x, slope_y, intercept, level, label = boundary
        draw_level_line(ax, slope_x, slope_y, intercept, level,
                        color="#111111", linewidth=2.0, linestyle="-.",
                        alpha=0.9, zorder=5, label=label)

    ax.axhline(0, color="#999999", linewidth=0.7, zorder=0)
    ax.axvline(0, color="#999999", linewidth=0.7, zorder=0)
    ax.set_xlabel(pc_label(pca, pcx))
    ax.set_ylabel(pc_label(pca, pcy))
    ax.set_title("Preterm vs term (dashed = 95% ellipse)")
    ax.legend(fontsize=7, loc="best", ncol=1)


def panel_scatter_ga(fig, ax, pca, scores, data, pcx=0, pcy=1, regression=None):
    """
    `regression`, if given, is (slope_x, slope_y, intercept) from
    output_affine_in_pc_days() -- draws that affine surface as a small fan
    of parallel iso-lines (predicted days), the preterm cutoff highlighted.
    See that function's docstring for when this is and isn't meaningful.
    """
    ga = data["ga_days"]
    fold = data["fold"]
    sc = None
    for f in ("train", "val", "test"):
        m = fold == f
        if not m.any():
            continue
        sc = ax.scatter(scores[m, pcx], scores[m, pcy], c=ga[m],
                        cmap=GA_CMAP, vmin=ga.min(), vmax=ga.max(),
                        marker=FOLD_MARKERS[f], s=FOLD_SIZE[f],
                        alpha=0.9, linewidths=0.5, edgecolors="#333333")

    if regression is not None:
        slope_x, slope_y, intercept = regression
        lo = int(np.floor(ga.min() / 10) * 10)
        hi = int(np.ceil(ga.max() / 10) * 10)
        levels = sorted(set([lo, PRETERM_THRESHOLD_DAYS, hi]))
        for lvl in levels:
            is_threshold = (lvl == PRETERM_THRESHOLD_DAYS)
            draw_level_line(ax, slope_x, slope_y, intercept, lvl,
                            color=COLOR_PRETERM if is_threshold else "#555555",
                            linewidth=2.0 if is_threshold else 1.0,
                            linestyle="--" if is_threshold else ":",
                            alpha=0.9 if is_threshold else 0.6, zorder=4,
                            label=(f"predicted {lvl} d (preterm cutoff)"
                                   if is_threshold else f"predicted {lvl} d"))
        ax.legend(fontsize=7, loc="lower left")

    ax.axhline(0, color="#999999", linewidth=0.7, zorder=0)
    ax.axvline(0, color="#999999", linewidth=0.7, zorder=0)
    ax.set_xlabel(pc_label(pca, pcx))
    ax.set_ylabel(pc_label(pca, pcy))
    ax.set_title("Coloured by gestational age (the actual target)")

    if sc is not None:
        cbar = fig.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_label("Gestational age (days)")
        cbar.ax.axhline(PRETERM_THRESHOLD_DAYS, color=COLOR_PRETERM,
                        linewidth=2)
        cbar.ax.annotate(f"{PRETERM_THRESHOLD_DAYS} d",
                         xy=(1.05, PRETERM_THRESHOLD_DAYS),
                         xycoords=("axes fraction", "data"),
                         fontsize=7, color=COLOR_PRETERM, va="center")
    return sc


def panel_loadings(fig, ax, pca, feature_names, n_pcs=4):
    n_pcs = min(n_pcs, pca.components_.shape[0])
    comp = pca.components_[:n_pcs]
    limit = float(np.abs(comp).max())

    im = ax.imshow(comp, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_yticks(np.arange(n_pcs))
    ax.set_yticklabels([f"PC{i + 1}" for i in range(n_pcs)])
    ax.set_xticks(np.arange(len(feature_names)))
    ax.set_xticklabels(feature_names, rotation=90, fontsize=7)
    ax.grid(False)
    ax.set_title("What each component is made of")
    cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.03)
    cbar.set_label("loading", fontsize=8)
    return im


def figure_biplot(pca, scores, data, outdir, note, pcx=0, pcy=1, top_n=10, stem="pca"):
    """Scatter plus loading arrows, so the axes can be read in plain terms."""
    fig, ax = plt.subplots(figsize=(9, 7.5))
    panel_scatter_class(ax, pca, scores, data, pcx, pcy, ellipses=False)

    loadings = pca.components_[[pcx, pcy]].T          # (n_features, 2)
    strength = np.linalg.norm(loadings, axis=1)
    top = np.argsort(strength)[::-1][:top_n]

    # Scale the arrows to the spread of the scores so both are readable.
    span = max(np.abs(scores[:, [pcx, pcy]]).max(), 1e-9)
    arrow_scale = 0.75 * span / max(strength[top].max(), 1e-9)

    for i in top:
        dx, dy = loadings[i] * arrow_scale
        ax.annotate("", xy=(dx, dy), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="-|>", color="#333333",
                                    linewidth=1.2, alpha=0.85))
        ax.annotate(data["feature_names"][i], xy=(dx, dy),
                    xytext=(4 * np.sign(dx), 4 * np.sign(dy)),
                    textcoords="offset points", fontsize=7.5,
                    color="#111111",
                    ha="left" if dx >= 0 else "right",
                    va="bottom" if dy >= 0 else "top")

    ax.set_title(f"Biplot: the {top_n} items that define PC{pcx + 1} and PC{pcy + 1}")
    caption(fig, note)
    return save(fig, outdir, f"{stem}_biplot.png")


def figure_components_vs_ga(pca, scores, data, outdir, note, n_pcs=4, stem="pca"):
    """Is any single component related to the target at all?"""
    n_pcs = min(n_pcs, scores.shape[1])
    ncols = 2
    nrows = int(np.ceil(n_pcs / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 4.2 * nrows),
                             squeeze=False)
    ga = data["ga_days"]
    preterm = data["preterm"]
    fold = data["fold"]

    for i in range(n_pcs):
        ax = axes[i // ncols][i % ncols]
        for label, color, name in ((0, COLOR_TERM, "term"),
                                   (1, COLOR_PRETERM, "preterm")):
            for f in ("train", "val", "test"):
                m = (preterm == label) & (fold == f)
                if not m.any():
                    continue
                ax.scatter(scores[m, i], ga[m], c=color, marker=FOLD_MARKERS[f],
                           s=FOLD_SIZE[f], alpha=FOLD_ALPHA[f], linewidths=0.5,
                           edgecolors="white" if f != "test" else "black",
                           label=f"{name} - {f}")

        # Least-squares line, drawn only as a reading aid for the correlation.
        slope, intercept = np.polyfit(scores[:, i], ga, 1)
        xs = np.linspace(scores[:, i].min(), scores[:, i].max(), 50)
        ax.plot(xs, slope * xs + intercept, color="#333333",
                linewidth=1.2, linestyle="--")

        ax.axhline(PRETERM_THRESHOLD_DAYS, color=COLOR_ACCENT,
                   linewidth=1.0, linestyle=":")
        ax.annotate(f"{PRETERM_THRESHOLD_DAYS} d (preterm cutoff)",
                    xy=(0.02, PRETERM_THRESHOLD_DAYS), xycoords=("axes fraction", "data"),
                    fontsize=7, color=COLOR_ACCENT, va="bottom")
        ax.set_xlabel(pc_label(pca, i))
        ax.set_ylabel("Gestational age (days)")

        # r computed per fold -- pooling folds into one r would credit the
        # component with train/test separation it doesn't have to explain.
        r_parts = []
        for f in ("train", "val", "test"):
            m = fold == f
            if not m.any():
                continue
            x_f, y_f = scores[m, i], ga[m]
            if len(x_f) < 2 or x_f.std() < 1e-12 or y_f.std() < 1e-12:
                r_parts.append(f"{f} r=n/a")
                continue
            r_f = float(np.corrcoef(x_f, y_f)[0, 1])
            r_parts.append(f"{f} r={r_f:+.3f}")
        ax.set_title(f"PC{i + 1} vs target\n" + "   ".join(r_parts), fontsize=10)
        if i == 0:
            ax.legend(fontsize=7, loc="best", ncol=2)

    for j in range(n_pcs, nrows * ncols):
        axes[j // ncols][j % ncols].axis("off")

    fig.suptitle("Does any single component track gestational age?", y=1.0)
    fig.tight_layout()
    caption(fig, note)
    return save(fig, outdir, f"{stem}_components_vs_ga.png")


# --------------------------------------------------------------------------
# Numbers behind the pictures
# --------------------------------------------------------------------------

def component_report(pca, scores, data, n_pcs=6):
    """
    Per-component: variance explained, correlation with gestational age, and
    AUC as a single-number preterm classifier.

    AUC is reported directionally. 0.50 means no separation; both 0.90 and
    0.10 mean strong separation, just with opposite sign.
    """
    n_pcs = min(n_pcs, scores.shape[1])
    ga = data["ga_days"]
    preterm = data["preterm"]
    rows = []
    for i in range(n_pcs):
        s = scores[:, i]
        auc = float(roc_auc_score(preterm, s)) if len(np.unique(preterm)) > 1 else float("nan")
        rows.append({
            "component": f"PC{i + 1}",
            "variance_explained": float(pca.explained_variance_ratio_[i]),
            "cumulative_variance": float(np.sum(pca.explained_variance_ratio_[:i + 1])),
            "corr_with_ga": float(np.corrcoef(s, ga)[0, 1]),
            "preterm_auc": auc,
            "separation": float(abs(auc - 0.5) * 2),   # 0 = none, 1 = perfect
            "top_items": [data["feature_names"][j] for j in
                          np.argsort(np.abs(pca.components_[i]))[::-1][:3]],
        })
    return rows


def format_report(rows, pca, data, fit_on, standardize):
    lines = []
    lines.append("=== PCA setup ===")
    lines.append(f"  rows projected      : {len(data['X'])}")
    lines.append(f"  features            : {len(data['feature_names'])}")
    lines.append(f"  rotation fitted on  : {'TRAINING FOLD ONLY' if fit_on == 'train' else 'ALL ROWS'}")
    lines.append(f"  standardised first  : {'yes' if standardize else 'no (min-max space, as the model sees it)'}")

    full_cumulative = np.cumsum(pca.explained_variance_ratio_)
    for threshold in (0.80, 0.90, 0.95):
        n = int(np.searchsorted(full_cumulative, threshold) + 1)
        lines.append(f"  components for {int(threshold * 100)}%  : {n} of {len(full_cumulative)}")

    lines.append("")
    lines.append("=== Per component ===")
    lines.append(f"  {'PC':<5}{'var%':>7}{'cum%':>7}{'r with GA':>11}{'preterm AUC':>13}  top-loading items")
    for r in rows:
        lines.append(
            f"  {r['component']:<5}"
            f"{100 * r['variance_explained']:>7.1f}"
            f"{100 * r['cumulative_variance']:>7.1f}"
            f"{r['corr_with_ga']:>+11.3f}"
            f"{r['preterm_auc']:>13.3f}"
            f"  {', '.join(r['top_items'])}"
        )

    lines.append("")
    lines.append("=== Reading this ===")
    best = max(rows, key=lambda r: r["separation"])
    lines.append(f"  strongest single component for preterm: {best['component']} "
                 f"(AUC {best['preterm_auc']:.3f})")
    if best["separation"] < 0.2:
        lines.append("  No leading component separates the groups (AUC near 0.50).")
        lines.append("  Either the signal is non-linear, it is spread thinly across many")
        lines.append("  items, or it is not in these 23 questions. Compare against the")
        lines.append("  constant-prediction baseline printed by data_preprocess.py before")
        lines.append("  investing in a bigger model.")
    else:
        lines.append("  There is linear structure here worth modelling.")
    if pca.explained_variance_ratio_[0] > 0.5:
        lines.append("  PC1 alone carries most of the variance, which for questionnaire")
        lines.append("  items usually means one dominant response tendency.")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def figure_overview(pca, scores, data, outdir, note, stem="pca", title=None,
                    boundary=None, regression=None):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    panel_scree(axes[0][0], pca)
    panel_scatter_class(axes[0][1], pca, scores, data, boundary=boundary)
    panel_scatter_ga(fig, axes[1][0], pca, scores, data, regression=regression)
    panel_loadings(fig, axes[1][1], pca, data["feature_names"])
    fig.suptitle(title or "PTB / NPTB feature space after preprocessing",
                 fontsize=14, y=0.995)
    fig.tight_layout()
    caption(fig, note)
    return save(fig, outdir, f"{stem}_overview.png")


def figure_scree(pca, outdir, note, stem="pca"):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    panel_scree(ax, pca)
    caption(fig, note)
    return save(fig, outdir, f"{stem}_scree.png")


def figure_scatter_class(pca, scores, data, outdir, note, stem="pca", boundary=None):
    fig, ax = plt.subplots(figsize=(9, 7.5))
    panel_scatter_class(ax, pca, scores, data, boundary=boundary)
    caption(fig, note)
    return save(fig, outdir, f"{stem}_scatter_class.png")


def figure_scatter_ga(pca, scores, data, outdir, note, stem="pca", regression=None):
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    panel_scatter_ga(fig, ax, pca, scores, data, regression=regression)
    caption(fig, note)
    return save(fig, outdir, f"{stem}_scatter_ga.png")


def figure_loadings(pca, data, outdir, note, n_pcs=4, stem="pca"):
    fig, ax = plt.subplots(figsize=(12, 3.6))
    panel_loadings(fig, ax, pca, data["feature_names"], n_pcs=n_pcs)
    caption(fig, note)
    return save(fig, outdir, f"{stem}_loadings.png")


# --------------------------------------------------------------------------
# Saving
# --------------------------------------------------------------------------

def save_tables(pca, rows, data, outdir, fit_on, standardize, n_pcs=6, stem="pca"):
    n_pcs = min(n_pcs, pca.components_.shape[0])

    loadings_path = os.path.join(outdir, f"{stem}_loadings.csv")
    with open(loadings_path, "w") as fh:
        fh.write("feature," + ",".join(f"PC{i + 1}" for i in range(n_pcs)) + "\n")
        for j, name in enumerate(data["feature_names"]):
            values = ",".join(f"{pca.components_[i][j]:.6f}" for i in range(n_pcs))
            # Quote: several item names contain no comma today, but the
            # questionnaire labels are free text and could gain one.
            fh.write(f'"{name}",{values}\n')

    summary_path = os.path.join(outdir, f"{stem}_summary.json")
    with open(summary_path, "w") as fh:
        json.dump({
            "fit_on": fit_on,
            "standardized": standardize,
            "n_rows": int(len(data["X"])),
            "n_features": int(len(data["feature_names"])),
            "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "components": rows,
        }, fh, indent=2)

    return [loadings_path, summary_path]


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(
        description="PCA visualisation of the preprocessed PTB/NPTB feature space.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--npz", default=None,
                   help="Load a saved data_preprocess.py run instead of "
                        "recomputing the split (e.g. processed/ptb_nptb_preprocessed.npz).")
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                   help="Passed to preprocess() when --npz is not used.")
    p.add_argument("--outdir", default=None,
                   help="Where to write figures (default: <script dir>/figures).")
    p.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE,
                   help="Passed to preprocess() when --npz is not used.")
    p.add_argument("--val-size", type=float, default=0.0,
                   help="Passed to preprocess() when --npz is not used.")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help="Split seed, and PCA's random_state.")
    p.add_argument("--fit-on", choices=["train", "all"], default="train",
                   help="Rows the rotation is fitted on. 'train' matches how "
                        "the scaler is fitted; 'all' shows the whole cohort's "
                        "structure and is fine for a descriptive figure.")
    p.add_argument("--standardize", action="store_true",
                   help="Z-score the features before PCA (fitted on --fit-on "
                        "rows). Conventional for questionnaire items, but "
                        "up-weights rare responses.")
    p.add_argument("--n-pcs", type=int, default=4,
                   help="Components shown in the loadings heatmap and the "
                        "component-vs-target grid.")
    p.add_argument("--top-arrows", type=int, default=10,
                   help="Number of loading arrows drawn on the biplot.")
    p.add_argument("--no-tables", action="store_true",
                   help="Skip pca_loadings.csv and pca_summary.json.")
    p.add_argument("--checkpoint", default=None,
                   help="Path to a checkpoint written by train.py's "
                        "save_outputs() (models/mlp_gestational_age.pt). "
                        "When given, also extracts penultimate-layer "
                        "activations for train/val/test with the backbone "
                        "frozen -- the GestationalAgeMLP from train.py, "
                        "rebuilt from the checkpoint's own architecture "
                        "dict -- and PCAs that embedding space "
                        "(embed_*.png/csv/json). Requires torch.")
    p.add_argument("--penultimate-layer-name", default=None,
                   help="Name of the submodule whose output feeds the "
                        "output node. Default: auto-detected from the "
                        "checkpoint's architecture (net.{3*n_layers-1}, the "
                        "last Dropout block in GestationalAgeMLP). Override "
                        "only if you trained a different architecture.")
    p.add_argument("--device", default="cpu",
                   help="torch device for the forward pass, e.g. 'cuda'.")
    p.add_argument("--embed-standardize", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="Z-score penultimate-layer activations before PCA. "
                        "Recommended by default: post-activation features "
                        "don't share a common scale the way the min-max "
                        "questionnaire items do.")
    args = p.parse_args(argv)

    outdir = args.outdir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "figures"
    )
    os.makedirs(outdir, exist_ok=True)

    if args.npz:
        if not os.path.exists(args.npz):
            raise FileNotFoundError(
                f"{args.npz} not found. Run data_preprocess.py first, or drop "
                f"--npz to recompute the split here."
            )
        d = load_from_npz(args.npz)
        source = f"saved run: {args.npz}"
    else:
        d = preprocess(data_dir=args.data_dir, test_size=args.test_size,
                       val_size=args.val_size, seed=args.seed)
        source = (f"fresh split: test={args.test_size}, val={args.val_size}, "
                  f"seed={args.seed}, stratified")

    data = gather(d)
    pca, scores, _ = fit_pca(data, fit_on=args.fit_on,
                             standardize=args.standardize, seed=args.seed)

    note = (f"PCA fitted on {'the training fold only' if args.fit_on == 'train' else 'all rows'}"
            f" | {'standardised' if args.standardize else 'min-max space, not standardised'}"
            f" | {source}")

    rows = component_report(pca, scores, data)
    print(format_report(rows, pca, data, args.fit_on, args.standardize))

    written = [
        figure_overview(pca, scores, data, outdir, note),
        figure_scree(pca, outdir, note),
        figure_scatter_class(pca, scores, data, outdir, note),
        figure_scatter_ga(pca, scores, data, outdir, note),
        figure_biplot(pca, scores, data, outdir, note, top_n=args.top_arrows),
        figure_loadings(pca, data, outdir, note, n_pcs=args.n_pcs),
        figure_components_vs_ga(pca, scores, data, outdir, note, n_pcs=args.n_pcs),
    ]
    if not args.no_tables:
        written += save_tables(pca, rows, data, outdir,
                               args.fit_on, args.standardize)

    if args.checkpoint:
        model, ckpt = load_model(args.checkpoint, device=args.device)
        layer_name = args.penultimate_layer_name or penultimate_layer_name(ckpt)
        embed_data = gather_embeddings(d, model, layer_name=layer_name, device=args.device)
        embed_pca, embed_scores, embed_scaler = fit_pca(embed_data, fit_on=args.fit_on,
                                                        standardize=args.embed_standardize,
                                                        seed=args.seed)

        # The output layer restricted to (PC1, PC2), other PCs held at their
        # mean -- see output_affine_in_pc_days()'s docstring for the caveat.
        slope_x, slope_y, intercept = output_affine_in_pc_days(
            model, embed_pca, embed_scaler, ckpt, pcx=0, pcy=1)
        boundary = (slope_x, slope_y, intercept, PRETERM_THRESHOLD_DAYS,
                   f"decision boundary ({PRETERM_THRESHOLD_DAYS} d)")
        regression = (slope_x, slope_y, intercept)

        embed_note = (f"Penultimate layer '{layer_name}' (last hidden block, dropout off in eval),"
                      f" backbone frozen"
                      f" | checkpoint={args.checkpoint}"
                      f" | PCA fitted on {'the training fold only' if args.fit_on == 'train' else 'all rows'}"
                      f" | {'standardised' if args.embed_standardize else 'not standardised'}"
                      f" | boundary/regression line from the output layer, PC1 & PC2 only,"
                      f" other PCs held at their mean")

        embed_rows = component_report(embed_pca, embed_scores, embed_data)
        embed_report = format_report(embed_rows, embed_pca, embed_data,
                                     args.fit_on, args.embed_standardize)
        embed_report = embed_report.replace(
            "=== PCA setup ===", "=== Embedding-space PCA setup (penultimate layer) ===")
        print("\n" + embed_report)

        written += [
            figure_overview(embed_pca, embed_scores, embed_data, outdir, embed_note,
                           stem="embed",
                           title="Penultimate-layer feature space (backbone frozen)",
                           boundary=boundary, regression=regression),
            figure_scree(embed_pca, outdir, embed_note, stem="embed"),
            figure_scatter_class(embed_pca, embed_scores, embed_data, outdir, embed_note,
                                stem="embed", boundary=boundary),
            figure_scatter_ga(embed_pca, embed_scores, embed_data, outdir, embed_note,
                              stem="embed", regression=regression),
            figure_components_vs_ga(embed_pca, embed_scores, embed_data, outdir, embed_note,
                                    n_pcs=args.n_pcs, stem="embed"),
        ]
        if not args.no_tables:
            written += save_tables(embed_pca, embed_rows, embed_data, outdir,
                                   args.fit_on, args.embed_standardize, stem="embed")

    print(f"\n[SAVED] {outdir}")
    for path in written:
        print("        ", os.path.basename(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
