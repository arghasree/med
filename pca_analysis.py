#!/usr/bin/env python
"""
Which questionnaire items track each principal component?

`visualize.py` answers "what does the PC space look like".  This script
answers the follow-up: for each component PC-i, which of the 23 items move
with a patient's position along that axis, how strongly, and which of those
items are actually telling us something new.

The quantity being correlated
-----------------------------
A PC-i SCORE is one number per patient: how far along the PC-i axis that
patient sits.  Formally `score_i(patient) = (x_patient - mean) . w_i`, the
projection of her 23 answers onto the i-th eigenvector.  It is a property of
the patient, not of a feature.

For every feature k we then correlate

    feature k, read across ALL patients      vs      PC-i score, across ALL patients

giving one Pearson r and one Spearman rho per (feature, component) pair.
Both are reported because the items are ordinal, not continuous:

  * PEARSON asks "does the feature rise LINEARLY with the score".  On an item
    scored 0/1/2 a single extreme respondent can carry it.
  * SPEARMAN asks "does the feature rise MONOTONICALLY with the score", using
    ranks only, so it is unbothered by the 1-5 vs 0-2 scale mismatch and by
    outliers -- but it is blunted by ties, and these items are mostly ties
    (many are 0 for 90% of the cohort).

They agree when the relationship is clean.  Where they disagree the pair is
flagged, because that disagreement is the interesting part: a large Pearson
with a small Spearman usually means a handful of patients are doing the work.

The [0, 1] score
----------------
`--score-range unit` (the default) min-max rescales each PC score across the
correlated patients, so 0 is the patient furthest along the low end of the
axis and 1 the patient furthest along the high end, as requested.

Be clear about what this does and does not change.  It is a positive affine
map, so it changes NEITHER correlation: Pearson is invariant to positive
affine rescaling and Spearman to any increasing map.  Every r and rho below
is identical in raw score units.  The rescaling exists so the plot axes and
the per-patient numbers read as "position along the axis, 0 = low end,
1 = high end" instead of as unlabelled eigen-units.  `--score-range raw`
keeps the native scores if you want to check that.

Sign
----
A PC's sign is arbitrary -- sklearn could hand back w_i or -w_i for the same
data, and that flip negates every correlation on this page.  So the sign is
pinned rather than left to chance: `--orient loadings` (default) flips each
component so the bulk of its item weights are positive, making "1 = high
score" mean "endorsed more items".  `--orient ga` instead pins it so the
score rises with gestational age, and `--orient none` leaves sklearn's
output alone.  Whichever was used is recorded in every figure caption, the
CSV and the JSON, because comparing signs across runs with different
orientations is meaningless.

The caveat in the request, made quantitative
--------------------------------------------
    "2 features can have high correlation, but the 2nd one might not add more
     information for PC-i once the 1st one is known."

This is exactly right, and it is why a ranked bar chart of correlations is a
misleading way to pick items.  Correlation is computed one feature at a time,
so two items that ask nearly the same question (`s_ace_verbal_abuse Q1` and
`s_ace_physical_abuse Q2`, say) both inherit nearly the same correlation with
the score, and reading the ranking top-down double-counts them.

Three columns in the output separate marginal from unique:

  * PARTIAL r/rho after the leader -- correlation of feature k with the score
    once the single best-correlated feature has been regressed out of both.
    A feature that was riding on the leader collapses toward 0 here.
  * GREEDY FORWARD SELECTION -- repeatedly add the feature that raises the R^2
    of predicting the PC-i score by the most.  The incremental R^2 at each
    step is that feature's unique contribution GIVEN everything already
    chosen; `pccorr_unique_pc*.png` plots marginal strength against it, and
    features far below the diagonal are the redundant ones.
    Because the score is by construction an exact linear combination of all
    23 features, this curve is guaranteed to reach R^2 = 1; what matters is
    how few features it takes to get most of the way.
  * STRUCTURE vs PATTERN -- the correlation itself (structure coefficient)
    against the eigenvector weight (pattern coefficient).  These are NOT the
    same thing, and a feature can correlate with a PC while carrying almost
    no weight in it, purely by correlating with the features that do.

None of these three makes correlation wrong; they say what it can and cannot
be used for.  Correlation ranks items by association with the axis.  It does
not rank them by how much of the axis they explain.

PART 2 -- the counterfactual, X_i -> X_i'
-----------------------------------------
Everything above is association: it describes the cohort as it is.  Part 2
intervenes on the fitted pipeline instead, exactly as the plan describes it:

    X       -> frozen network -> Z       -> frozen PCA -> t_1
    X'      -> frozen network -> Z'      -> frozen PCA -> t'_1

    impact_k = (1/N) sum_n | t'_1,n - t_1,n |

with feature k the only thing changed and every other item held at the
patient's own answer.  Nothing is refitted on X' -- the same weights, the same
scaler, the same eigenvectors, the same sign flips -- because refitting would
rotate the axis and make the subtraction meaningless.  `--checkpoint` supplies
the network (the same frozen backbone visualize.py draws as embed_*.png); with
no checkpoint the network step is the identity and the whole map is affine,
which turns on an exact self-check rather than a plot.

What X_i' is, is a choice, and it is the assumption the whole number rests on:
`--perturb levels` (default) puts every patient at each answer someone in the
cohort actually gave, so no counterfactual patient is one the network has no
business being asked about; `permute`, `shift`, `range`, `min/max/mean` are
also available and are described in `counterfactual_columns`.

"If ΔPC1_i is high, PC1 is very sensitive to feature i" -- yes, that reading is
sound, and impact_k measures precisely it.  "Can this mean the feature is
important for the prediction?"  No, and Part 2 is built to demonstrate that
rather than repeat it:

  * `coherence` catches the first trap without leaving the axis.  A mean of
    absolute values is large both when an item pushes everyone up and when it
    pushes half the cohort each way; only the second case has no direction to
    interpret, and the two are indistinguishable in a bar chart.
  * `share_pc` shows how much of the movement the axis even sees.  An item can
    displace the representation a long way in directions PC1 is blind to.
  * With a checkpoint, the model's own prediction is moved and measured next to
    the score.  train.py's network ends in a single un-activated Linear, so on
    its own latent space Δdays = sum_i g_i Δt_i EXACTLY, with
    g_i = d(days)/d(t_i) read straight off that layer.  PC1 contributes only
    the i=1 term.  PCA picks its axes by variance; the output node reads a
    direction chosen by training, and the two coincide only by luck.
    `pcpert_prediction.png` plots the two rankings against each other, and the
    report names the items they disagree about.
  * `residual_days` is the part of the prediction change living outside every
    retained component -- movement no PC figure here can show at all.

Outputs (into --outdir, default <script dir>/figures, prefixes `pccorr_`
and `pcpert_`)
----------------------------------------------------------------------
  pccorr_overview.png          one page: heatmap, PC1 bars, agreement, R^2 curve
  pccorr_heatmap.png           features x PCs, Pearson beside Spearman
  pccorr_bars_pc{i}.png        ranked bars per component, both coefficients,
                               95% CIs, FDR significance marks
  pccorr_agreement.png         Pearson vs Spearman per pair, disagreements named
  pccorr_feature_vs_score_pc{i}.png   the raw relationship: score by item level
  pccorr_unique_pc{i}.png      redundancy: greedy R^2, marginal vs unique,
                               structure vs pattern
  pccorr_feature_redundancy.png  item-item Spearman matrix, clustered
  pccorr_feature_pc_correlations.csv   every pair, long format
  pccorr_summary.json          setup, per-PC rankings, greedy paths

  pcpert_overview.png          Part 2 on one page, for PC1
  pcpert_impact_pc{i}.png      ranked mean |ΔPC-i| per item, bootstrap CIs,
                               bars hatched where the direction cancels
  pcpert_impact_heatmap.png    items x components, impact as a share of span
  pcpert_spread_pc{i}.png      per-patient spread behind each mean, and how
                               much of ‖ΔZ‖ the component actually sees
  pcpert_dose_response_pc{i}.png  the sweep: score (and prediction) as one item
                               is walked across its range
  pcpert_prediction.png        --checkpoint only: ΔPC vs Δprediction, what each
                               axis is worth in days, and how much of an item's
                               effect PC1 can see
  pcpert_vs_correlation_pc{i}.png  Part 1 against Part 2, raw space only
  pcpert_perturbation_impacts.csv  every item-component pair, long format
  pcpert_perturbation_summary.json setup, gradients, per-PC rankings

Statistics
----------
p-values are two-sided, from scipy's exact/asymptotic routines.  With 23
features x --n-pcs components the multiplicity is real, so Benjamini-Hochberg
FDR q-values are computed WITHIN each component (23 tests per family) and it
is the q-values, not the p-values, that drive the significance marks.
Confidence intervals are Fisher-z, using SE = 1/sqrt(n-3) for Pearson and the
Bonett-Wright SE = sqrt(1.06/(n-3)) for Spearman.

n is 135 patients (or fewer with --corr-rows).  That is small: the 95% CI on
a correlation of 0.3 still spans roughly 0.14 to 0.45, so treat the ORDER of
the top few items as indicative, not settled.

Part 2's intervals are percentile bootstrap over patients (`--n-boot`, 1000 by
default), using the SAME resampling indices for every item so the intervals can
be compared with each other rather than each carrying its own noise.  They
cover sampling of patients only: they say nothing about the network having been
trained on one particular split, and a differently-seeded model can reorder the
items.  There is no multiplicity correction there because nothing is being
tested -- an impact is a measured displacement, not a hypothesis.

Running it
----------
Same environment as visualize.py -- numpy, scipy, sklearn, matplotlib from
StdEnv/2023 + python/3.11 + scipy-stack.  Part 2 additionally needs torch when
`--checkpoint` is given (the raw-space path does not).  Never on the login
node:

    #!/bin/bash
    #SBATCH --account=aip-guzdial
    #SBATCH --job-name=ptb_pccorr
    #SBATCH --time=00:15:00
    #SBATCH --cpus-per-task=2
    #SBATCH --mem=8G
    #SBATCH --output=/scratch/arghasre/olson/pccorr-%j.out
    #SBATCH --error=/scratch/arghasre/olson/pccorr-%j.err

    module load StdEnv/2023 python/3.11 scipy-stack/2025a
    cd /scratch/arghasre/olson

    # Parts 1 and 2, raw-feature PCA, no network
    python pca_analysis.py --npz processed_with_val/ptb_nptb_preprocessed.npz

    # The pipeline in the plan: through the trained network's latent space,
    # with the prediction moved alongside the score
    python pca_analysis.py --npz processed_with_val/ptb_nptb_preprocessed.npz \
        --checkpoint models/mlp_gestational_age.pt --orient ga

Usage
-----
    python pca_analysis.py                       # Part 1 + Part 2 (raw space)
    python pca_analysis.py --no-perturbation     # Part 1 only, as before
    python pca_analysis.py --checkpoint models/mlp_gestational_age.pt
    python pca_analysis.py --perturb permute --perturb-repeats 50
    python pca_analysis.py --perturb range       # the upper bound per item
"""

import argparse
import json
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")          # no display on a compute node; must precede pyplot
import matplotlib.pyplot as plt

from scipy import stats
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from data_preprocess import (
    preprocess,
    DEFAULT_DATA_DIR,
    DEFAULT_SEED,
    DEFAULT_TEST_SIZE,
)

# The projection itself is built exactly the way visualize.py builds it --
# same gather(), same fit_pca() -- so the components discussed here are the
# components drawn there, and pccorr_*.png can be read next to pca_*.png.
from visualize import (
    COLOR_ACCENT,
    COLOR_PRETERM,
    COLOR_TERM,
    caption,
    fit_pca,
    gather,
    load_from_npz,
    save,
)

# The perturbation half of this script (Part 2) needs the network itself: the
# counterfactual is only meaningful if it travels the same road as the
# original.  These are the same frozen-backbone helpers visualize.py uses for
# its embed_*.png figures, so "the trained network" means the identical object
# in both files.  None of them imports torch at module level, so this file
# still runs without torch as long as --checkpoint is not given.
from visualize import (
    extract_penultimate_features,
    gather_embeddings,
    load_model,
    penultimate_layer_name,
)

# Pearson gets the warm colour, Spearman the cool one, everywhere.
COLOR_PEARSON = "#D55E00"
COLOR_SPEARMAN = "#0072B2"
DIVERGING_CMAP = "RdBu_r"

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
# Statistics
# --------------------------------------------------------------------------

def benjamini_hochberg(pvals):
    """
    BH FDR q-values, NaN-safe.

    NaNs (constant features, where no correlation is defined) are carried
    through as NaN and excluded from the multiplicity count -- a test that
    could not be run should not inflate the correction for the ones that could.
    """
    p = np.asarray(pvals, dtype=float)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q

    idx = np.flatnonzero(ok)
    order = idx[np.argsort(p[idx], kind="mergesort")]
    ranked = p[order] * m / np.arange(1, m + 1)
    q[order] = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
    return q


def fisher_ci(r, n, kind="pearson", alpha=0.05):
    """
    Two-sided CI for a correlation, via the Fisher z transform.

    Pearson uses the textbook SE = 1/sqrt(n-3).  Spearman uses the
    Bonett-Wright SE = sqrt(1.06/(n-3)); the 1.06 inflation is what keeps the
    interval honest for a rank coefficient.
    """
    if not np.isfinite(r) or n < 5 or abs(r) >= 1.0:
        return (np.nan, np.nan)
    se = np.sqrt(1.06 / (n - 3)) if kind == "spearman" else 1.0 / np.sqrt(n - 3)
    z = np.arctanh(r)
    half = stats.norm.ppf(1 - alpha / 2) * se
    return (float(np.tanh(z - half)), float(np.tanh(z + half)))


def safe_pearson(x, y):
    """(r, p), or (nan, nan) when either side is constant."""
    if np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return (np.nan, np.nan)
    r, p = stats.pearsonr(x, y)
    return (float(r), float(p))


def safe_spearman(x, y):
    """(rho, p), or (nan, nan) when either side is constant in rank space."""
    if len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
        return (np.nan, np.nan)
    rho, p = stats.spearmanr(x, y)
    return (float(rho), float(p))


def residualize(y, z):
    """Residuals of y after least-squares regression on z (with intercept)."""
    A = np.column_stack([np.ones(len(z)), np.asarray(z, dtype=float)])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ coef


def r_squared(X_sub, y):
    """R^2 of predicting y from the columns of X_sub, intercept included."""
    if X_sub.size == 0:
        return 0.0
    A = np.column_stack([np.ones(len(y)), X_sub])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    ss_tot = float(((y - y.mean()) ** 2).sum())
    if ss_tot <= 0:
        return float("nan")
    return float(1.0 - (resid @ resid) / ss_tot)


# --------------------------------------------------------------------------
# The PC-i score
# --------------------------------------------------------------------------

def orient_components(pca, scores, data, mode="loadings", n_pcs=None):
    """
    Pin each component's arbitrary sign, in place on copies.

    sklearn's eigenvectors are determined only up to sign, and a flip negates
    every correlation reported downstream, so leaving it to chance would make
    two runs of this script disagree on the direction of every finding.

      "loadings" -- flip so the sum of the item weights is positive, i.e. a
                    high score means "endorsed more / higher-scored items".
                    Sensible here because all 23 items point the same way
                    (higher = more adversity), so the composite is readable.
      "ga"       -- flip so the score rises with gestational age.  Use when
                    the sign should be anchored to the outcome instead.
      "none"     -- leave sklearn's output untouched.

    Returns (components, scores, flips) with the flips applied and recorded.
    """
    comps = np.array(pca.components_, dtype=float, copy=True)
    scores = np.array(scores, dtype=float, copy=True)
    k = comps.shape[0] if n_pcs is None else min(n_pcs, comps.shape[0])
    flips = np.ones(comps.shape[0])

    for i in range(k):
        if mode == "loadings":
            flip = -1.0 if comps[i].sum() < 0 else 1.0
        elif mode == "ga":
            r, _ = safe_pearson(scores[:, i], data["ga_days"])
            flip = -1.0 if np.isfinite(r) and r < 0 else 1.0
        else:
            flip = 1.0
        flips[i] = flip
        comps[i] *= flip
        scores[:, i] *= flip

    return comps, scores, flips


def to_unit_range(s):
    """
    Min-max the score to [0, 1]: 0 = the patient furthest along the low end
    of this axis, 1 = the patient furthest along the high end.

    Positive affine, so Pearson and Spearman are both untouched -- this is
    purely so the numbers and axes read as "position along the axis".
    Degenerate (constant) scores collapse to 0.5 rather than dividing by zero.
    """
    s = np.asarray(s, dtype=float)
    lo, hi = float(np.min(s)), float(np.max(s))
    if hi - lo < 1e-12:
        return np.full_like(s, 0.5)
    return (s - lo) / (hi - lo)


def select_rows(data, which):
    """Boolean mask over the stacked rows: all patients, or one fold."""
    if which == "all":
        return np.ones(len(data["X"]), dtype=bool)
    return data["fold"] == which


# --------------------------------------------------------------------------
# Feature <-> PC-i score correlations
# --------------------------------------------------------------------------

def correlate_features_with_pc(X, score, feature_names, components_i, alpha=0.05):
    """
    Every feature against ONE component's score, both coefficients.

    One row per feature, each computed on its own -- which is precisely the
    limitation the partial and greedy columns added later are there to
    expose.  `partial_*` here is the correlation once the single
    strongest-correlated feature is regressed out of BOTH sides; for that
    leading feature itself the partial is left NaN (it cannot be controlled
    for itself).
    """
    n = len(score)
    rows = []
    for k, name in enumerate(feature_names):
        x = X[:, k]
        r, p_r = safe_pearson(x, score)
        rho, p_s = safe_spearman(x, score)
        lo_r, hi_r = fisher_ci(r, n, "pearson", alpha)
        lo_s, hi_s = fisher_ci(rho, n, "spearman", alpha)
        rows.append({
            "feature": name,
            "feature_index": k,
            "n": n,
            "pearson_r": r,
            "pearson_p": p_r,
            "pearson_ci_low": lo_r,
            "pearson_ci_high": hi_r,
            "spearman_rho": rho,
            "spearman_p": p_s,
            "spearman_ci_low": lo_s,
            "spearman_ci_high": hi_s,
            # Pattern coefficient: the item's weight in the eigenvector.
            # Deliberately kept beside the correlation (structure
            # coefficient) -- the two answer different questions.
            "loading": float(components_i[k]),
            "n_levels": int(len(np.unique(x))),
            "constant": bool(np.std(x) < 1e-12),
        })

    for key, qkey in (("pearson_p", "pearson_q"), ("spearman_p", "spearman_q")):
        q = benjamini_hochberg([r_[key] for r_ in rows])
        for r_, qv in zip(rows, q):
            r_[qkey] = float(qv) if np.isfinite(qv) else float("nan")

    # Partial correlations, controlling for whichever feature leads on |r|.
    finite = [r_ for r_ in rows if np.isfinite(r_["pearson_r"])]
    lead = max(finite, key=lambda r_: abs(r_["pearson_r"])) if finite else None
    for r_ in rows:
        r_["controlled_for"] = lead["feature"] if lead else None
        r_["partial_pearson_r"] = float("nan")
        r_["partial_spearman_rho"] = float("nan")

    if lead is not None:
        z = X[:, lead["feature_index"]]
        score_res = residualize(score, z)
        for r_ in rows:
            if r_["feature_index"] == lead["feature_index"] or r_["constant"]:
                continue
            x_res = residualize(X[:, r_["feature_index"]], z)
            pr, _ = safe_pearson(x_res, score_res)
            # Rank-based partial: residualise the RANKS, which is the usual
            # Spearman analogue and keeps the ordinal reading intact.
            zr = stats.rankdata(z)
            ps, _ = safe_pearson(
                residualize(stats.rankdata(X[:, r_["feature_index"]]), zr),
                residualize(stats.rankdata(score), zr),
            )
            r_["partial_pearson_r"] = pr
            r_["partial_spearman_rho"] = ps

    return rows, (lead["feature"] if lead else None)


def greedy_forward_selection(X, score, feature_names, max_steps=None, tol=1e-6):
    """
    Add features one at a time, always taking the one that raises R^2 most.

    The answer to "does feature k add anything once feature j is known".  The
    incremental R^2 at each step is that feature's contribution GIVEN the set
    already chosen, so a feature with a strong marginal correlation but a tiny
    increment is redundant with what came before -- it was never carrying its
    own information about the axis.

    The PC-i score is an exact linear combination of all the features, so R^2
    reaches 1.0 by construction; the informative part is the shape of the
    climb, not the destination.  Stops early once the remaining gain is
    below `tol`.
    """
    n_features = X.shape[1]
    max_steps = n_features if max_steps is None else min(max_steps, n_features)

    chosen, path, prev_r2 = [], [], 0.0
    for _ in range(max_steps):
        best_gain, best_k, best_r2 = -np.inf, None, None
        for k in range(n_features):
            if k in chosen or np.std(X[:, k]) < 1e-12:
                continue
            r2 = r_squared(X[:, chosen + [k]], score)
            if np.isfinite(r2) and r2 - prev_r2 > best_gain:
                best_gain, best_k, best_r2 = r2 - prev_r2, k, r2
        if best_k is None or best_gain < tol:
            break
        chosen.append(best_k)
        path.append({
            "step": len(chosen),
            "feature": feature_names[best_k],
            "feature_index": best_k,
            "incremental_r2": float(best_gain),
            "cumulative_r2": float(best_r2),
        })
        prev_r2 = best_r2

    return path


# --------------------------------------------------------------------------
# Driver: everything, for every component asked for
# --------------------------------------------------------------------------

def analyse(pca, scores, components, data, mask, n_pcs=4, alpha=0.05,
            score_range="unit", max_steps=None):
    """Assemble the per-component result blocks the figures and tables read."""
    X = data["X"][mask]
    feature_names = data["feature_names"]
    n_pcs = min(n_pcs, scores.shape[1])

    blocks = []
    for i in range(n_pcs):
        raw = scores[mask, i]
        # Correlations are computed on the score actually plotted.  It makes
        # no difference to r or rho (positive affine map), but it keeps the
        # numbers and the pictures describing the same variable.
        score = to_unit_range(raw) if score_range == "unit" else raw

        rows, leader = correlate_features_with_pc(
            X, score, feature_names, components[i], alpha=alpha)
        greedy = greedy_forward_selection(
            X, score, feature_names, max_steps=max_steps)

        blocks.append({
            "component": f"PC{i + 1}",
            "index": i,
            "variance_explained": float(pca.explained_variance_ratio_[i]),
            "cumulative_variance": float(np.sum(pca.explained_variance_ratio_[:i + 1])),
            "score": score,
            "score_raw": raw,
            "rows": rows,
            "leader": leader,
            "greedy": greedy,
        })
    return blocks


def matrix_of(blocks, key):
    """(n_features, n_pcs) array of one statistic, for the heatmap."""
    return np.column_stack([[r[key] for r in b["rows"]] for b in blocks])


def rank_features(block, by="pearson_r"):
    """Row indices of one block, strongest |statistic| first, NaNs last."""
    vals = np.array([abs(r[by]) if np.isfinite(r[by]) else -1.0
                     for r in block["rows"]])
    return np.argsort(vals)[::-1]


def sig_mark(q, alpha=0.05):
    """FDR marks. Blank when not significant or not computable."""
    if not np.isfinite(q):
        return ""
    if q < 0.001:
        return "***"
    if q < 0.01:
        return "**"
    if q < alpha:
        return "*"
    return ""


def short_name(name, width=26):
    """Item names carry a trailing question code; keep the axis readable."""
    return name if len(name) <= width else name[:width - 1] + "…"


# --------------------------------------------------------------------------
# Panels
# --------------------------------------------------------------------------

def panel_heatmap(fig, ax, blocks, data, kind="pearson", alpha=0.05,
                  order=None, annotate=True):
    """
    Features (rows) x components (columns), one coefficient.

    Ordered by |correlation| with PC1 by default so the reading order matches
    the ranked bar chart.  A dot marks pairs surviving BH-FDR within their
    component.
    """
    key = "pearson_r" if kind == "pearson" else "spearman_rho"
    qkey = "pearson_q" if kind == "pearson" else "spearman_q"
    M = matrix_of(blocks, key)
    Q = matrix_of(blocks, qkey)
    names = list(data["feature_names"])

    if order is None:
        order = rank_features(blocks[0], by=key)
    M, Q = M[order], Q[order]
    names = [names[j] for j in order]

    im = ax.imshow(M, cmap=DIVERGING_CMAP, vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(blocks)))
    ax.set_xticklabels([b["component"] for b in blocks])
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([short_name(n) for n in names], fontsize=8)
    ax.set_title(f"{'Pearson r' if kind == 'pearson' else 'Spearman rho'}"
                 f"  (item vs PC score, one point per patient)")
    ax.grid(False)

    if annotate:
        for a in range(M.shape[0]):
            for b in range(M.shape[1]):
                v = M[a, b]
                if not np.isfinite(v):
                    ax.text(b, a, "n/a", ha="center", va="center", fontsize=6,
                            color="#888888")
                    continue
                mark = "•" if np.isfinite(Q[a, b]) and Q[a, b] < alpha else ""
                ax.text(b, a, f"{v:+.2f}{mark}", ha="center", va="center",
                        fontsize=6.5,
                        color="white" if abs(v) > 0.55 else "#222222")

    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("correlation")
    return order


def panel_bars(ax, block, kind="both", top_n=12, alpha=0.05, ci=True):
    """
    Ranked bars for one component: Pearson beside Spearman, with 95% CIs.

    Sorted by |Pearson|.  The two coefficients sitting side by side is the
    point -- where one bar is long and its neighbour short, the relationship
    is not a clean monotone one.
    """
    order = rank_features(block, by="pearson_r")[:top_n][::-1]
    rows = [block["rows"][j] for j in order]
    y = np.arange(len(rows))
    h = 0.38

    if kind in ("both", "pearson"):
        vals = [r["pearson_r"] for r in rows]
        err = None
        if ci:
            err = np.array([[abs(r["pearson_r"] - r["pearson_ci_low"]) for r in rows],
                            [abs(r["pearson_ci_high"] - r["pearson_r"]) for r in rows]])
            err = np.nan_to_num(err)
        ax.barh(y + h / 2, vals, height=h, color=COLOR_PEARSON, alpha=0.85,
                label="Pearson r", xerr=err, error_kw=dict(lw=0.8, ecolor="#555555"))
    if kind in ("both", "spearman"):
        vals = [r["spearman_rho"] for r in rows]
        err = None
        if ci:
            err = np.array([[abs(r["spearman_rho"] - r["spearman_ci_low"]) for r in rows],
                            [abs(r["spearman_ci_high"] - r["spearman_rho"]) for r in rows]])
            err = np.nan_to_num(err)
        ax.barh(y - h / 2, vals, height=h, color=COLOR_SPEARMAN, alpha=0.85,
                label="Spearman rho", xerr=err, error_kw=dict(lw=0.8, ecolor="#555555"))

    for yi, r in zip(y, rows):
        mark = sig_mark(min(r["pearson_q"], r["spearman_q"])
                        if np.isfinite(r["pearson_q"]) and np.isfinite(r["spearman_q"])
                        else r["pearson_q"], alpha)
        if mark:
            v = max([abs(r["pearson_r"]) if np.isfinite(r["pearson_r"]) else 0,
                     abs(r["spearman_rho"]) if np.isfinite(r["spearman_rho"]) else 0])
            sign = 1 if (r["pearson_r"] or 0) >= 0 else -1
            ax.text(sign * (v + 0.16), yi, mark, va="center",
                    ha="left" if sign > 0 else "right", fontsize=9, color="#333333")

    ax.set_yticks(y)
    ax.set_yticklabels([short_name(r["feature"], 30) for r in rows], fontsize=8)
    ax.axvline(0, color="#333333", lw=1)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("correlation with PC score")
    ax.set_title(f"{block['component']}: items ranked by |Pearson r|  "
                 f"({100 * block['variance_explained']:.1f}% of variance)")
    ax.legend(loc="lower right", fontsize=8)


def panel_agreement(ax, blocks, alpha=0.05, label_top=6):
    """
    Pearson against Spearman for every (feature, PC) pair.

    On the diagonal the two agree and the relationship is a clean monotone
    one.  Off it, they do not: above means the ranks carry more signal than
    the values (a nonlinear but monotone step), below means a few extreme
    respondents are inflating Pearson.  The worst offenders are named.
    """
    pts = []
    for b in blocks:
        for r in b["rows"]:
            if np.isfinite(r["pearson_r"]) and np.isfinite(r["spearman_rho"]):
                pts.append((r["pearson_r"], r["spearman_rho"], b["component"],
                            r["feature"], min(r["pearson_q"], r["spearman_q"])))
    if not pts:
        ax.text(0.5, 0.5, "no computable pairs", ha="center", va="center")
        return

    xs = np.array([p[0] for p in pts])
    ys = np.array([p[1] for p in pts])
    sig = np.array([np.isfinite(p[4]) and p[4] < alpha for p in pts])

    ax.plot([-1, 1], [-1, 1], color="#999999", lw=1, ls="--", zorder=1)
    ax.scatter(xs[~sig], ys[~sig], s=28, color="#BBBBBB", edgecolor="none",
               label=f"q >= {alpha}", zorder=2)
    ax.scatter(xs[sig], ys[sig], s=40, color=COLOR_ACCENT, edgecolor="black",
               linewidth=0.4, label=f"q < {alpha} (FDR)", zorder=3)

    gap = np.abs(xs - ys)
    for j in np.argsort(gap)[::-1][:label_top]:
        ax.annotate(f"{pts[j][2]}: {short_name(pts[j][3], 22)}",
                    (xs[j], ys[j]), textcoords="offset points", xytext=(6, 4),
                    fontsize=7, color="#333333")

    ax.set_xlabel("Pearson r  (linear)")
    ax.set_ylabel("Spearman rho  (monotone, rank-based)")
    ax.set_title("Where the two coefficients disagree")
    ax.set_xlim(-1.05, 1.05)
    ax.set_ylim(-1.05, 1.05)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left", fontsize=8)


def panel_greedy(ax, block, top_n=12):
    """
    Cumulative R^2 of predicting the PC score as features are added greedily,
    with each step's own increment as a bar.

    Read the bars, not the line: the line always climbs to 1 (the score IS a
    linear combination of the features), while the bars show how fast the
    per-feature payoff collapses once the leading items are in.
    """
    path = block["greedy"][:top_n]
    if not path:
        ax.text(0.5, 0.5, "no features selected", ha="center", va="center")
        return
    x = np.arange(1, len(path) + 1)
    inc = [p["incremental_r2"] for p in path]
    cum = [p["cumulative_r2"] for p in path]

    ax.bar(x, inc, color=COLOR_SPEARMAN, alpha=0.75, label="unique gain at this step")
    ax.plot(x, cum, color=COLOR_PEARSON, marker="o", lw=1.8,
            label="cumulative $R^2$")
    ax.axhline(1.0, color="#999999", lw=1, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels([short_name(p["feature"], 22) for p in path],
                       rotation=45, ha="right", fontsize=7.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("$R^2$ of the PC score")
    ax.set_title(f"{block['component']}: greedy forward selection\n"
                 f"(each bar = what that item adds GIVEN the ones to its left)")
    ax.legend(loc="center right", fontsize=8)


def panel_marginal_vs_unique(ax, block, alpha=0.05):
    """
    Marginal |correlation| against unique contribution -- the picture of the
    caveat in the request.

    x is what a ranked bar chart shows you.  y is how much the feature
    actually adds to the PC score once every better feature is known (its
    greedy increment, or 0 if greedy never wanted it).  Points on the right
    but at the floor are the redundant ones: strongly correlated with the
    axis, but only because they duplicate a feature already counted.
    """
    gain = {p["feature_index"]: p["incremental_r2"] for p in block["greedy"]}
    xs, ys, names, sig = [], [], [], []
    for r in block["rows"]:
        if not np.isfinite(r["pearson_r"]):
            continue
        xs.append(abs(r["pearson_r"]))
        ys.append(gain.get(r["feature_index"], 0.0))
        names.append(r["feature"])
        sig.append(np.isfinite(r["pearson_q"]) and r["pearson_q"] < alpha)

    xs, ys = np.array(xs), np.array(ys)
    sig = np.array(sig, dtype=bool)
    ax.scatter(xs[~sig], ys[~sig], s=32, color="#BBBBBB", edgecolor="none",
               label=f"q >= {alpha}")
    ax.scatter(xs[sig], ys[sig], s=44, color=COLOR_ACCENT, edgecolor="black",
               linewidth=0.4, label=f"q < {alpha} (FDR)")

    # Name the extremes on both axes: the genuinely informative items and the
    # ones a correlation ranking would over-credit.
    interest = np.argsort(xs + 3 * ys)[::-1][:8]
    for j in interest:
        ax.annotate(short_name(names[j], 24), (xs[j], ys[j]),
                    textcoords="offset points", xytext=(6, 3), fontsize=7,
                    color="#333333")

    if len(ys) and ys.max() > 0:
        ax.axhline(0.01, color="#999999", lw=1, ls=":")
        ax.text(ax.get_xlim()[1], 0.012, " 1% of the score", fontsize=7,
                color="#777777", ha="right", va="bottom")

    ax.set_xlabel("marginal |Pearson r|   (what the bar chart ranks by)")
    ax.set_ylabel("unique gain in $R^2$   (what it adds once others are known)")
    ax.set_title("Strong correlation ≠ new information")
    ax.legend(loc="upper left", fontsize=8)


def panel_structure_vs_pattern(ax, block, alpha=0.05):
    """
    Correlation with the score (structure coefficient) against the item's
    weight in the eigenvector (pattern coefficient).

    They are routinely conflated.  A feature can sit high on the correlation
    axis with almost no eigenvector weight, purely by correlating with the
    items that do carry the component.
    """
    xs = np.array([r["loading"] for r in block["rows"]])
    ys = np.array([r["pearson_r"] for r in block["rows"]])
    names = [r["feature"] for r in block["rows"]]
    sig = np.array([np.isfinite(r["pearson_q"]) and r["pearson_q"] < alpha
                    for r in block["rows"]])
    ok = np.isfinite(ys)

    ax.axhline(0, color="#999999", lw=1)
    ax.axvline(0, color="#999999", lw=1)
    ax.scatter(xs[ok & ~sig], ys[ok & ~sig], s=32, color="#BBBBBB",
               edgecolor="none", label=f"q >= {alpha}")
    ax.scatter(xs[ok & sig], ys[ok & sig], s=44, color=COLOR_ACCENT,
               edgecolor="black", linewidth=0.4, label=f"q < {alpha} (FDR)")

    for j in np.argsort(np.abs(np.nan_to_num(ys)))[::-1][:8]:
        ax.annotate(short_name(names[j], 24), (xs[j], ys[j]),
                    textcoords="offset points", xytext=(6, 3), fontsize=7,
                    color="#333333")

    ax.set_xlabel("eigenvector weight (pattern coefficient)")
    ax.set_ylabel("correlation with the score (structure coefficient)")
    ax.set_title("Weight in the component vs correlation with it")
    ax.legend(loc="upper left", fontsize=8)


def panel_feature_vs_score(ax, block, row, data, mask, jitter=0.012, seed=0):
    """
    The relationship behind one number: PC score by item level.

    The items take a handful of values, so a scatter would be a grid of dots.
    A box per level with the patients jittered over it shows the thing the
    correlation is summarising -- whether the score really shifts upward as
    the answer goes up, and how much the levels overlap.
    """
    rng = np.random.default_rng(seed)
    x = data["X"][mask][:, row["feature_index"]]
    s = block["score"]
    preterm = data["preterm"][mask].astype(bool)

    levels = np.unique(x)
    groups = [s[x == lv] for lv in levels]
    ax.boxplot(groups, positions=np.arange(len(levels)), widths=0.55,
               showfliers=False,
               medianprops=dict(color="#222222", lw=1.6),
               boxprops=dict(color="#666666"),
               whiskerprops=dict(color="#666666"),
               capprops=dict(color="#666666"))

    for pos, lv in enumerate(levels):
        for flag, colour, lab in ((False, COLOR_TERM, "term"),
                                  (True, COLOR_PRETERM, "preterm")):
            sel = (x == lv) & (preterm == flag)
            if not np.any(sel):
                continue
            ax.scatter(pos + rng.normal(0, 0.07, sel.sum()) + jitter,
                       s[sel], s=18, color=colour, alpha=0.7,
                       edgecolor="none", label=lab, zorder=3)

    ax.set_xticks(np.arange(len(levels)))
    ax.set_xticklabels([f"{lv:g}" for lv in levels], fontsize=8)
    ax.set_xlabel("item value (min-max scaled)")
    ax.set_ylabel(f"{block['component']} score")
    ax.set_title(f"{short_name(row['feature'], 30)}\n"
                 f"r={row['pearson_r']:+.2f}  rho={row['spearman_rho']:+.2f}"
                 f"{'  ' + sig_mark(row['pearson_q']) if sig_mark(row['pearson_q']) else ''}",
                 fontsize=9)


def panel_feature_redundancy(fig, ax, data, mask, method="spearman"):
    """
    Item-item correlation matrix, hierarchically ordered.

    The reason the caveat bites.  Blocks of mutually correlated items along
    the diagonal are groups asking effectively the same question; every
    member of a block inherits roughly the same correlation with a PC score,
    and reading them as separate evidence counts one signal several times.
    """
    X = data["X"][mask]
    names = list(data["feature_names"])
    keep = [k for k in range(X.shape[1]) if np.std(X[:, k]) > 1e-12]
    Xk = X[:, keep]
    names = [names[k] for k in keep]

    if Xk.shape[1] < 2:
        ax.text(0.5, 0.5, "fewer than two non-constant items", ha="center", va="center")
        return
    if method == "spearman":
        # spearmanr collapses to a scalar for exactly two columns; rebuild the
        # 2x2 by hand rather than letting atleast_2d produce a 1x1.
        stat = stats.spearmanr(Xk).statistic
        C = (np.array([[1.0, float(stat)], [float(stat), 1.0]])
             if np.ndim(stat) == 0 else np.asarray(stat, dtype=float))
    else:
        C = np.corrcoef(Xk, rowvar=False)
    C = np.atleast_2d(np.nan_to_num(C, nan=0.0))
    np.fill_diagonal(C, 1.0)

    if C.shape[0] > 2:
        d = np.clip(1.0 - np.abs(C), 0, 2)
        np.fill_diagonal(d, 0.0)
        d = (d + d.T) / 2
        order = leaves_list(linkage(squareform(d, checks=False), method="average"))
    else:
        order = np.arange(C.shape[0])

    C = C[np.ix_(order, order)]
    names = [names[j] for j in order]

    im = ax.imshow(C, cmap=DIVERGING_CMAP, vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([short_name(n, 24) for n in names], rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([short_name(n, 24) for n in names], fontsize=7)
    ax.set_title(f"Item-item {method.capitalize()} correlation, clustered\n"
                 f"(blocks = items that duplicate each other)")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("correlation")


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def figure_heatmap(blocks, data, outdir, note, alpha=0.05, stem="pccorr"):
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.42 * len(data["feature_names"]) + 3))
    order = panel_heatmap(fig, axes[0], blocks, data, "pearson", alpha)
    panel_heatmap(fig, axes[1], blocks, data, "spearman", alpha, order=order)
    axes[1].set_yticklabels([])
    fig.suptitle("Every item against every PC score  (• = survives BH-FDR within its PC)",
                 fontsize=12)
    fig.tight_layout()
    caption(fig, note)
    return save(fig, outdir, f"{stem}_heatmap.png")


def figure_bars(block, outdir, note, top_n=12, alpha=0.05, stem="pccorr"):
    fig, ax = plt.subplots(figsize=(10, 0.42 * min(top_n, len(block["rows"])) + 2.5))
    panel_bars(ax, block, top_n=top_n, alpha=alpha)
    fig.tight_layout()
    caption(fig, note + "  |  * q<0.05, ** q<0.01, *** q<0.001 (BH-FDR); bars are 95% Fisher-z CIs")
    return save(fig, outdir, f"{stem}_bars_pc{block['index'] + 1}.png")


def figure_agreement(blocks, outdir, note, alpha=0.05, stem="pccorr"):
    fig, ax = plt.subplots(figsize=(8, 8))
    panel_agreement(ax, blocks, alpha=alpha)
    fig.tight_layout()
    caption(fig, note)
    return save(fig, outdir, f"{stem}_agreement.png")


def figure_unique(block, outdir, note, alpha=0.05, top_n=12, stem="pccorr"):
    fig, axes = plt.subplots(1, 3, figsize=(19, 6))
    panel_greedy(axes[0], block, top_n=top_n)
    panel_marginal_vs_unique(axes[1], block, alpha=alpha)
    panel_structure_vs_pattern(axes[2], block, alpha=alpha)
    fig.suptitle(f"{block['component']}: which items carry the axis, and which merely track it",
                 fontsize=12)
    fig.tight_layout()
    caption(fig, note)
    return save(fig, outdir, f"{stem}_unique_pc{block['index'] + 1}.png")


def figure_feature_vs_score(block, data, mask, outdir, note, top_n=6,
                            stem="pccorr", seed=DEFAULT_SEED):
    order = rank_features(block, by="pearson_r")[:top_n]
    rows = [block["rows"][j] for j in order]
    ncols = min(3, len(rows))
    nrows = int(np.ceil(len(rows) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 4.0 * nrows),
                             squeeze=False)
    for ax, row in zip(axes.ravel(), rows):
        panel_feature_vs_score(ax, block, row, data, mask, seed=seed)
    for ax in axes.ravel()[len(rows):]:
        ax.axis("off")

    handles = [plt.Line2D([], [], marker="o", ls="", color=COLOR_TERM, label="term"),
               plt.Line2D([], [], marker="o", ls="", color=COLOR_PRETERM, label="preterm")]
    fig.legend(handles=handles, loc="upper right", fontsize=9, ncol=2)
    fig.suptitle(f"{block['component']}: the relationships the correlations summarise\n"
                 f"(top {len(rows)} items by |Pearson r|)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    caption(fig, note)
    return save(fig, outdir, f"{stem}_feature_vs_score_pc{block['index'] + 1}.png")


def figure_redundancy(data, mask, outdir, note, stem="pccorr"):
    fig, ax = plt.subplots(figsize=(11, 9.5))
    panel_feature_redundancy(fig, ax, data, mask)
    fig.tight_layout()
    caption(fig, note)
    return save(fig, outdir, f"{stem}_feature_redundancy.png")


def figure_overview(blocks, data, mask, outdir, note, alpha=0.05, top_n=12,
                    stem="pccorr"):
    fig = plt.figure(figsize=(19, 14))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.35, wspace=0.32)

    ax_heat = fig.add_subplot(gs[0, 0])
    panel_heatmap(fig, ax_heat, blocks, data, "pearson", alpha)
    ax_bars = fig.add_subplot(gs[0, 1])
    panel_bars(ax_bars, blocks[0], top_n=top_n, alpha=alpha)
    ax_agree = fig.add_subplot(gs[0, 2])
    panel_agreement(ax_agree, blocks, alpha=alpha)

    ax_greedy = fig.add_subplot(gs[1, 0])
    panel_greedy(ax_greedy, blocks[0], top_n=top_n)
    ax_unique = fig.add_subplot(gs[1, 1])
    panel_marginal_vs_unique(ax_unique, blocks[0], alpha=alpha)
    ax_struct = fig.add_subplot(gs[1, 2])
    panel_structure_vs_pattern(ax_struct, blocks[0], alpha=alpha)

    fig.suptitle("Feature vs PC-score correlation: strength (top) and whether it is new (bottom)",
                 fontsize=13)
    caption(fig, note)
    return save(fig, outdir, f"{stem}_overview.png")


# --------------------------------------------------------------------------
# PART 2 -- Counterfactual perturbation: what actually MOVES a PC score
# --------------------------------------------------------------------------
#
# Part 1 asks which items travel with a component.  This part asks a different,
# interventional question about the fitted pipeline itself:
#
#     X       -> frozen network -> Z       -> frozen PCA -> t_1
#     X'      -> frozen network -> Z'      -> frozen PCA -> t'_1     (feature k changed)
#
#     impact_k = (1/N) * sum_n | t'_1,n - t_1,n |
#
# Two things make the difference attributable to feature k.  Every other column
# is held at the patient's own value, and NOTHING is refitted -- the same
# weights, the same scaler, the same eigenvectors, the same sign flips are
# applied to the counterfactual as to the original.  Refitting the PCA on X'
# would rotate the axis under us and the difference would no longer mean
# anything.
#
# What the number is NOT
# ----------------------
# A large impact_k does NOT make feature k important for the model's
# PREDICTION, and this section is built to show that rather than assert it:
#
#   * PC1 is the direction of greatest VARIANCE in the latent space.  The
#     output node reads a completely different direction -- its weight vector
#     w.  Those two directions are related only by accident.  `panel_pc_gradient`
#     plots how many days of predicted gestational age each axis is worth;
#     when the model is a train.py GestationalAgeMLP the last layer is a single
#     un-activated Linear, so that conversion is EXACT, not a fit:
#
#         d(predicted days) / d(t_i)  =  span * (w * scaler_scale) . c_i
#
#     and therefore, over a complete retained basis,
#
#         delta_days  =  sum_i g_i * delta_t_i        (+ a residual if the PCA
#                                                       kept fewer components
#                                                       than the latent has
#                                                       dimensions)
#
#     PC1 contributes only the i=1 term.  If g_1 is small, moving PC1 moves the
#     prediction not at all -- and a feature can top the PC1 ranking on exactly
#     that basis.
#
#   * Even the whole retained basis can miss the point: `residual_days` below is
#     the part of the prediction change that lives outside the components the
#     PCA kept, i.e. movement the picture cannot show at all.
#
#   * A component is one axis of many.  `share_pc` records what fraction of the
#     total latent displacement ||delta Z|| the component actually sees.  A
#     feature can shove the representation a long way in a direction PC1 is
#     blind to.
#
# So the honest reading of impact_k is "how hard feature k pushes patients
# along this particular axis", nothing more.  Where a checkpoint is supplied,
# the prediction impact is computed alongside and the two rankings are compared
# directly, which is the whole argument in one scatter plot.

IMPACT_CMAP = "magma_r"


# --------------------------------------------------------------------------
# The frozen X -> PC-score map
# --------------------------------------------------------------------------

class ScorePipeline:
    """
    Everything between a feature matrix and a PC score, frozen and reusable.

    Wrapping it up matters because the counterfactual has to travel the SAME
    road as the original: same network weights, same StandardScaler, same
    eigenvectors, same sign flips.  Any refitting anywhere in here would make
    `impact` a comparison between two different coordinate systems.

    `latent_fn` is the network step.  With a checkpoint it is
    `extract_penultimate_features` on the frozen backbone, so the object is
    literally the diagram: X -> network -> Z -> PCA -> t.  Without one it is
    None, the map is linear, and `is_linear` turns on an exact self-check in
    `perturbation_impacts` (the empirical delta must equal c_ik * delta_x_k).
    """

    def __init__(self, pca, scaler=None, flips=None, latent_fn=None, label="raw features"):
        self.pca = pca
        self.scaler = scaler
        self.latent_fn = latent_fn
        self.label = label
        n_comp = pca.components_.shape[0]
        f = np.ones(n_comp) if flips is None else np.asarray(flips, dtype=float)
        self.flips = f[:n_comp] if len(f) >= n_comp else np.concatenate(
            [f, np.ones(n_comp - len(f))])

    @property
    def is_linear(self):
        """True when no network sits between the features and the PCA."""
        return self.latent_fn is None

    def latent_std(self, X):
        """Features -> latent space, in the units the PCA was fitted in."""
        Z = np.asarray(X, dtype=float)
        if self.latent_fn is not None:
            Z = np.asarray(self.latent_fn(Z), dtype=float)
        if self.scaler is not None:
            Z = self.scaler.transform(Z)
        return Z

    def scores_from_latent(self, Z_std):
        """Latent (already scaled) -> oriented PC scores, all components."""
        return self.pca.transform(Z_std) * self.flips

    def scores(self, X):
        """Features -> oriented PC scores, all components."""
        return self.scores_from_latent(self.latent_std(X))


def score_spans(scores):
    """
    Per-component (max - min) over the analysed patients.

    Impacts are reported as a fraction of this, so "0.08" reads as "shifts a
    patient 8% of the way across the axis".  It is the same [0, 1] map
    `to_unit_range` applies to the scores themselves, but pinned to the
    ORIGINAL cohort -- rescaling the counterfactual by its own min and max
    would silently change the ruler between the two things being subtracted.
    Degenerate spans fall back to 1.0 so the division is defined.
    """
    s = np.asarray(scores, dtype=float)
    span = s.max(axis=0) - s.min(axis=0)
    span[span < 1e-12] = 1.0
    return span


def pc_gradient_days(model, pca, scaler, ckpt, flips=None):
    """
    d(predicted days) / d(PC score), for every retained component at once.

    train.py's GestationalAgeMLP ends in a single un-activated Linear, so on
    the model's OWN latent space the map from PC scores to the prediction is
    exactly affine and this derivative is a constant, not a local
    linearisation:

        prediction = w . z + b,  z = scaler_scale * z_std + scaler_mean,
        z_std      = pca.mean_ + sum_i t_i * c_i / flip_i

    Generalises visualize.output_affine_in_pc_days() from the (PC1, PC2) plane
    to the whole basis, and applies the same target un-scaling.

    MEANINGLESS for a PCA of the raw questionnaire items: four ReLU layers sit
    between those components and the output node, so no constant gradient
    exists.  Only call this on the embedding-space pipeline.
    """
    linear = model.net[-1]                       # nn.Linear(hidden, 1): the output node
    w = linear.weight.detach().cpu().numpy().ravel()
    b = float(linear.bias.detach().cpu().numpy()[0])

    if scaler is not None:
        g = pca.components_ @ (w * scaler.scale_)
        intercept = float(np.dot(w, pca.mean_ * scaler.scale_ + scaler.mean_) + b)
    else:
        g = pca.components_ @ w
        intercept = float(np.dot(w, pca.mean_) + b)

    span = 1.0
    if ckpt.get("scale_target", True):
        lo, hi = ckpt["target_min_days"], ckpt["target_max_days"]
        span = hi - lo
        intercept = intercept * span + lo
    g = g * span

    if flips is not None:
        # Our scores are t_i = flip_i * (sklearn score), so the derivative with
        # respect to the ORIENTED score picks up the same flip.
        f = np.asarray(flips, dtype=float)[:len(g)]
        g = g * f
    return g, intercept


# --------------------------------------------------------------------------
# The counterfactual itself: what X_i' is
# --------------------------------------------------------------------------

PERTURB_MODES = ("levels", "permute", "shift", "range", "min", "max", "mean")


def counterfactual_columns(x, mode="levels", delta_frac=0.25, rng=None,
                           n_repeats=20, level_weights="empirical", clip=True):
    """
    The substitutions X_k -> X_k' that one mode asks for.

    Returns a list of {label, base, alt, weight}: `alt` is the counterfactual
    column, `base` the column it is compared against (None = the patients' own
    answers), and `weight` how much that variant counts in the average.
    Weights sum to 1, so `impact` stays on the scale of a single substitution
    however many variants a mode generates.

    The modes differ in what they assume, and the assumption is the whole
    argument, so pick deliberately:

      levels   (default) set the item to each value someone in the cohort
               actually gave, in turn.  Every counterfactual patient is a
               patient who could exist -- no interpolated 0.37 on a three-level
               item, no extrapolation past anything the network was trained on.
               With `level_weights="empirical"` each level counts as often as
               it occurs, which makes the result the exact expectation of the
               permutation counterfactual below (deterministic, no sampling
               noise).  "uniform" instead asks "what if everyone answered THIS",
               giving rare answers equal billing.
      permute  shuffle the column across patients.  The same on-distribution
               question, sampled rather than enumerated; `n_repeats` draws.
      shift    nudge every patient by +/- `delta_frac` of the item's observed
               range and average the two.  Local, symmetric, and the closest
               thing here to a derivative -- but it can land between the levels
               a questionnaire item actually has.
      range    the full sweep, every patient at the item's minimum versus every
               patient at its maximum.  An upper bound on what the item can do,
               not a typical effect.
      min/max/mean  a single fixed substitution, the classic ablation.

    `clip` keeps shifted values inside the observed range, so the network is
    never asked about inputs it has no business seeing.  It also means a
    feature with no headroom moves less than asked -- which is why
    `mean_abs_dx` is reported next to every impact.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    lo, hi = float(x.min()), float(x.max())
    rng = np.random.default_rng() if rng is None else rng
    out = []

    if mode == "levels":
        levels, counts = np.unique(x, return_counts=True)
        if level_weights == "empirical":
            w = counts / counts.sum()
        else:
            w = np.full(len(levels), 1.0 / len(levels))
        for v, wv in zip(levels, w):
            out.append({"label": f"everyone at {v:g}", "base": None,
                        "alt": np.full(n, float(v)), "weight": float(wv)})

    elif mode == "permute":
        for r in range(max(1, n_repeats)):
            out.append({"label": f"permutation {r + 1}", "base": None,
                        "alt": rng.permutation(x), "weight": 1.0 / max(1, n_repeats)})

    elif mode == "shift":
        d = delta_frac * (hi - lo)
        for sign in (+1.0, -1.0):
            alt = x + sign * d
            if clip:
                alt = np.clip(alt, lo, hi)
            out.append({"label": f"{sign:+.0f} x {delta_frac:g} of range",
                        "base": None, "alt": alt, "weight": 0.5})

    elif mode == "range":
        out.append({"label": "min -> max", "base": np.full(n, lo),
                    "alt": np.full(n, hi), "weight": 1.0})

    elif mode in ("min", "max", "mean"):
        v = {"min": lo, "max": hi, "mean": float(x.mean())}[mode]
        out.append({"label": f"everyone at the {mode} ({v:g})", "base": None,
                    "alt": np.full(n, v), "weight": 1.0})

    else:
        raise ValueError(f"unknown --perturb mode {mode!r}; "
                         f"choose from {', '.join(PERTURB_MODES)}")
    return out


# --------------------------------------------------------------------------
# Running the counterfactuals through the frozen pipeline
# --------------------------------------------------------------------------

def _weighted_percentile(values, weights, q):
    """Weighted quantile of a 1-D sample; used for the spread of |delta|."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    order = np.argsort(v)
    v, w = v[order], w[order]
    c = np.cumsum(w)
    if c[-1] <= 0:
        return float("nan")
    return float(np.interp(q * c[-1], c, v))


def perturbation_impacts(pipeline, X, feature_names, n_pcs=4, mode="levels",
                         delta_frac=0.25, n_repeats=20, level_weights="empirical",
                         clip=True, seed=DEFAULT_SEED, predict_fn=None,
                         gradient=None, n_boot=1000, alpha=0.05):
    """
    Every feature's counterfactual pushed through the frozen pipeline.

    For feature k and counterfactual variant v this collects, per patient:

        delta t_i   = t_i(X') - t_i(X)          for each component i
        ||delta Z|| = how far the latent moved in total
        delta days  = the model's prediction change, when a model is given

    and then averages |delta| over patients and variants -- the formula in the
    request, with the variant weights folded in.

    Reported per (feature, component):

      impact_raw / impact_unit  mean |delta t_i|, in score units and as a
                                fraction of the cohort's span on that axis.
      signed                    mean delta t_i, WITH sign.  Compare it against
                                impact: a feature that pushes half the cohort
                                up and half down has a big impact and a signed
                                mean near zero.
      coherence                 |signed| / impact, in [0, 1].  1 = everyone
                                moves the same way, 0 = pure cancellation.
                                This is the number that says whether "impact"
                                describes a direction or just agitation.
      ci_low / ci_high          percentile bootstrap over PATIENTS (the same
                                resampling indices for every feature, so the
                                intervals are comparable rather than
                                independently noisy).
      share_pc                  |delta t_i| / ||delta Z||: the fraction of the
                                latent displacement this one axis sees.
      per_unit                  impact / mean |delta x_k|: sensitivity per unit
                                of the feature actually moved, which un-does
                                the advantage a feature gets purely from having
                                a wider range or more headroom under clipping.

    And per feature, when a model is supplied:

      pred.impact_days          mean |delta predicted gestational age|.  This is
                                the quantity a claim about "importance for the
                                prediction" would have to be about.
      pred.pc1_days             mean |g_1 * delta t_1| -- how much of that the
                                leading component alone accounts for.
      pred.retained_days        mean |sum_i g_i * delta t_i| over retained
                                components.
      pred.residual_days        mean |delta days - sum_i g_i * delta t_i|: the
                                prediction movement that lives outside the
                                components the PCA kept, and is therefore
                                invisible in every PC figure in this file.
    """
    X = np.asarray(X, dtype=float)
    n, n_feat = X.shape
    rng = np.random.default_rng(seed)

    base_latent = pipeline.latent_std(X)
    base_scores = pipeline.scores_from_latent(base_latent)
    n_comp = base_scores.shape[1]
    n_pcs = int(min(n_pcs, n_comp))
    spans = score_spans(base_scores)

    base_pred = None if predict_fn is None else np.asarray(predict_fn(X), dtype=float).ravel()
    g = None if gradient is None else np.asarray(gradient, dtype=float)[:n_comp]

    boot_idx = rng.integers(0, n, size=(n_boot, n)) if n_boot and n_boot > 0 else None

    def boot_ci(per_patient):
        """Percentile CI for the mean of a per-patient quantity."""
        if boot_idx is None:
            return (float("nan"), float("nan"))
        means = per_patient[boot_idx].mean(axis=1)
        return (float(np.percentile(means, 100 * alpha / 2)),
                float(np.percentile(means, 100 * (1 - alpha / 2))))

    # For the linear self-check: the exact delta a PCA of the raw features must
    # produce.  scaler_scale converts a feature change into standardised units.
    scale = (pipeline.scaler.scale_ if (pipeline.is_linear and pipeline.scaler is not None)
             else np.ones(n_feat))

    records, analytic_err = [], 0.0
    for k, name in enumerate(feature_names):
        x = X[:, k]
        variants = counterfactual_columns(
            x, mode=mode, delta_frac=delta_frac, rng=rng, n_repeats=n_repeats,
            level_weights=level_weights, clip=clip)

        abs_d = np.zeros((n, n_pcs))        # weighted mean |delta t_i| per patient
        sgn_d = np.zeros((n, n_pcs))        # weighted mean  delta t_i  per patient
        share = np.zeros((n, n_pcs))
        norm_dz = np.zeros(n)
        abs_dx = np.zeros(n)
        pred_abs = np.zeros(n)
        pred_sgn = np.zeros(n)
        pc1_abs = np.zeros(n)
        retained_abs = np.zeros(n)
        resid_abs = np.zeros(n)
        pooled_abs, pooled_w = [], []       # for the spread of |delta t_1|

        for var in variants:
            w_v = var["weight"]
            X_alt = X.copy()
            X_alt[:, k] = var["alt"]
            if var["base"] is None:
                Z_a, S_a = base_latent, base_scores
                x_base = x
                p_a = base_pred
            else:
                X_base = X.copy()
                X_base[:, k] = var["base"]
                Z_a = pipeline.latent_std(X_base)
                S_a = pipeline.scores_from_latent(Z_a)
                x_base = var["base"]
                p_a = None if predict_fn is None else np.asarray(
                    predict_fn(X_base), dtype=float).ravel()

            Z_b = pipeline.latent_std(X_alt)
            S_b = pipeline.scores_from_latent(Z_b)

            dS = S_b - S_a                                  # (n, n_comp)
            dZ = Z_b - Z_a
            dz_norm = np.linalg.norm(dZ, axis=1)

            d_pc = dS[:, :n_pcs]
            abs_d += w_v * np.abs(d_pc)
            sgn_d += w_v * d_pc
            with np.errstate(divide="ignore", invalid="ignore"):
                sh = np.where(dz_norm[:, None] > 1e-12,
                              np.abs(d_pc) / np.maximum(dz_norm[:, None], 1e-12), 0.0)
            share += w_v * sh
            norm_dz += w_v * dz_norm
            abs_dx += w_v * np.abs(np.asarray(var["alt"], dtype=float) - np.asarray(x_base, dtype=float))
            pooled_abs.append(np.abs(d_pc[:, 0]))
            pooled_w.append(np.full(n, w_v))

            if predict_fn is not None and p_a is not None:
                p_b = np.asarray(predict_fn(X_alt), dtype=float).ravel()
                dp = p_b - p_a
                pred_abs += w_v * np.abs(dp)
                pred_sgn += w_v * dp
                if g is not None:
                    from_pcs = dS @ g
                    pc1_abs += w_v * np.abs(g[0] * dS[:, 0])
                    retained_abs += w_v * np.abs(from_pcs)
                    resid_abs += w_v * np.abs(dp - from_pcs)

            if pipeline.is_linear:
                # A PCA of the features themselves is an affine map, so the
                # delta is exactly the eigenvector weight times the feature
                # change.  Any discrepancy means the pipeline is not frozen.
                dx = (np.asarray(var["alt"], dtype=float) - np.asarray(x_base, dtype=float)) / scale[k]
                exact = np.outer(dx, pipeline.pca.components_[:n_pcs, k] * pipeline.flips[:n_pcs])
                analytic_err = max(analytic_err, float(np.max(np.abs(d_pc - exact))))

        pooled_abs = np.concatenate(pooled_abs)
        pooled_w = np.concatenate(pooled_w)

        per_pc = []
        for i in range(n_pcs):
            impact = float(abs_d[:, i].mean())
            signed = float(sgn_d[:, i].mean())
            lo_ci, hi_ci = boot_ci(abs_d[:, i])
            mean_dx = float(abs_dx.mean())
            per_pc.append({
                "pc": i,
                "component": f"PC{i + 1}",
                "impact_raw": impact,
                "impact_unit": impact / float(spans[i]),
                "signed_raw": signed,
                "signed_unit": signed / float(spans[i]),
                "coherence": float(abs(signed) / impact) if impact > 1e-15 else float("nan"),
                "ci_low_unit": lo_ci / float(spans[i]),
                "ci_high_unit": hi_ci / float(spans[i]),
                "p90_unit": float(np.percentile(abs_d[:, i], 90)) / float(spans[i]),
                "max_unit": float(abs_d[:, i].max()) / float(spans[i]),
                "share_pc": float(share[:, i].mean()),
                "per_unit": impact / mean_dx if mean_dx > 1e-12 else float("nan"),
                "delta_per_patient": sgn_d[:, i] / float(spans[i]),
                "abs_per_patient": abs_d[:, i] / float(spans[i]),
            })

        rec = {
            "feature": name,
            "feature_index": k,
            "n_variants": len(variants),
            "variant_labels": [v["label"] for v in variants],
            "n_levels": int(len(np.unique(x))),
            "constant": bool(np.std(x) < 1e-12),
            "mean_abs_dx": float(abs_dx.mean()),
            "range_x": float(x.max() - x.min()),
            "latent_shift": float(norm_dz.mean()),
            "spread_abs_pc1_unit": _weighted_percentile(pooled_abs, pooled_w, 0.9) / float(spans[0]),
            "pcs": per_pc,
        }
        if predict_fn is not None:
            lo_ci, hi_ci = boot_ci(pred_abs)
            imp = float(pred_abs.mean())
            rec["pred"] = {
                "impact_days": imp,
                "signed_days": float(pred_sgn.mean()),
                "coherence": float(abs(pred_sgn.mean()) / imp) if imp > 1e-15 else float("nan"),
                "ci_low_days": lo_ci,
                "ci_high_days": hi_ci,
                "pc1_days": float(pc1_abs.mean()) if g is not None else float("nan"),
                "retained_days": float(retained_abs.mean()) if g is not None else float("nan"),
                "residual_days": float(resid_abs.mean()) if g is not None else float("nan"),
                "delta_per_patient": pred_sgn.copy(),
            }
        records.append(rec)

    out = {
        "features": records,
        "n": int(n),
        "n_pcs": n_pcs,
        "n_components": int(n_comp),
        "spans": spans[:n_pcs].tolist(),
        "mode": mode,
        "delta_frac": float(delta_frac),
        "level_weights": level_weights,
        "n_repeats": int(n_repeats),
        "clip": bool(clip),
        "n_boot": int(n_boot or 0),
        "alpha": float(alpha),
        "space": "raw features" if pipeline.is_linear else "network latent (penultimate layer)",
        "has_prediction": predict_fn is not None,
        "analytic_max_error": float(analytic_err) if pipeline.is_linear else None,
        "score_std": base_scores[:, :n_pcs].std(axis=0).tolist(),
        "variance_explained": pipeline.pca.explained_variance_ratio_[:n_pcs].tolist(),
    }
    if g is not None:
        out["gradient"] = {
            "days_per_score_unit": g[:n_pcs].tolist(),
            "days_per_axis_span": (g[:n_pcs] * spans[:n_pcs]).tolist(),
            "days_per_axis_sd": (g[:n_pcs] * base_scores[:, :n_pcs].std(axis=0)).tolist(),
            "norm_all": float(np.linalg.norm(g)),
            "norm_retained": float(np.linalg.norm(g[:n_pcs])),
        }
    return out


def dose_response(pipeline, X, feature_indices, feature_names, n_grid=9,
                  predict_fn=None, n_pcs=4):
    """
    The counterfactual as a sweep rather than a single jump.

    Every patient is forced to the same value of feature k, that value is
    walked across the item's observed range, and the cohort-mean PC score (and
    prediction) is recorded at each stop.  The `impact` above is one number
    summarising this curve; the curve says whether the network's response is
    monotone, flat over most of the range, or bent -- which a mean absolute
    difference cannot.

    Observed levels are used directly when the item has few of them, so no
    point on the curve is a value nobody ever gave.
    """
    X = np.asarray(X, dtype=float)
    base = pipeline.scores(X)
    spans = score_spans(base)
    curves = []
    for k in feature_indices:
        x = X[:, k]
        levels = np.unique(x)
        grid = levels if len(levels) <= n_grid else np.linspace(x.min(), x.max(), n_grid)
        means, preds = [], []
        for v in grid:
            X_alt = X.copy()
            X_alt[:, k] = v
            s = pipeline.scores(X_alt)
            means.append(s[:, :n_pcs].mean(axis=0) / spans[:n_pcs])
            preds.append(float(np.mean(predict_fn(X_alt))) if predict_fn else float("nan"))
        curves.append({
            "feature": feature_names[k],
            "feature_index": int(k),
            "grid": np.asarray(grid, dtype=float),
            "mean_score_unit": np.asarray(means, dtype=float),   # (n_grid, n_pcs)
            "mean_pred_days": np.asarray(preds, dtype=float),
            "on_levels": bool(len(levels) <= n_grid),
        })
    return curves


def rank_by_impact(pert, pc=0, key="impact_unit"):
    """Feature records for one component, largest impact first."""
    recs = pert["features"]
    vals = np.array([r["pcs"][pc][key] if pc < len(r["pcs"]) else -1.0 for r in recs])
    vals = np.where(np.isfinite(vals), vals, -1.0)
    return [recs[j] for j in np.argsort(vals)[::-1]]


def rank_by_prediction(pert):
    """Feature records ordered by mean |delta predicted days|, largest first."""
    recs = [r for r in pert["features"] if "pred" in r]
    vals = np.array([r["pred"]["impact_days"] for r in recs])
    vals = np.where(np.isfinite(vals), vals, -1.0)
    return [recs[j] for j in np.argsort(vals)[::-1]]


# --------------------------------------------------------------------------
# Perturbation panels
# --------------------------------------------------------------------------

def panel_impact_bars(ax, pert, pc=0, top_n=12, coherent_at=0.8):
    """
    The headline chart: mean |delta PC-i| per feature, as a fraction of the
    axis's span, with bootstrap intervals.

    Bars are coloured by COHERENCE, because the mean of an absolute value hides
    its own most important failure mode.  A solid bar means the feature pushes
    essentially everyone the same way; a hatched one means the movement largely
    cancels and the arrow beside it is not to be trusted.
    """
    recs = rank_by_impact(pert, pc)[:top_n][::-1]
    if not recs:
        ax.text(0.5, 0.5, "nothing to rank", ha="center", va="center")
        return
    y = np.arange(len(recs))
    vals = np.array([r["pcs"][pc]["impact_unit"] for r in recs])
    lo = np.array([r["pcs"][pc]["ci_low_unit"] for r in recs])
    hi = np.array([r["pcs"][pc]["ci_high_unit"] for r in recs])
    coh = np.array([r["pcs"][pc]["coherence"] for r in recs])
    sgn = np.array([r["pcs"][pc]["signed_unit"] for r in recs])

    err = np.vstack([np.nan_to_num(vals - lo, nan=0.0).clip(min=0),
                     np.nan_to_num(hi - vals, nan=0.0).clip(min=0)])
    strong = np.nan_to_num(coh, nan=0.0) >= coherent_at
    for yi, v, e_lo, e_hi, ok in zip(y, vals, err[0], err[1], strong):
        ax.barh(yi, v, height=0.68,
                color=COLOR_PEARSON if ok else "#BBBBBB",
                edgecolor="#555555" if not ok else "none",
                hatch=None if ok else "///",
                xerr=[[e_lo], [e_hi]], error_kw=dict(lw=0.8, ecolor="#555555"))
    for yi, v, s in zip(y, vals, sgn):
        ax.text(v + 0.012 * max(vals.max(), 1e-9) + 0.004, yi,
                "↑" if s > 0 else ("↓" if s < 0 else "·"),
                va="center", fontsize=9, color="#333333")

    ax.set_yticks(y)
    ax.set_yticklabels([short_name(r["feature"], 30) for r in recs], fontsize=8)
    ax.set_xlabel(f"mean |Δ PC{pc + 1}|  (fraction of the axis's span)")
    ax.set_title(f"PC{pc + 1}: how far changing one item moves a patient\n"
                 f"counterfactual = {pert['mode']}, {pert['n']} patients")
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR_PEARSON,
                             label=f"coherent (|signed|/|Δ| ≥ {coherent_at:g})"),
               plt.Rectangle((0, 0), 1, 1, facecolor="#BBBBBB", hatch="///",
                             edgecolor="#555555", label="mixed direction, cancels")]
    ax.legend(handles=handles, loc="lower right", fontsize=8)


def panel_impact_heatmap(fig, ax, pert, order=None, annotate=True):
    """Features x components, impact as a fraction of each axis's own span."""
    recs = pert["features"]
    n_pcs = pert["n_pcs"]
    M = np.array([[r["pcs"][i]["impact_unit"] for i in range(n_pcs)] for r in recs])
    names = [r["feature"] for r in recs]
    if order is None:
        order = np.argsort(M[:, 0])[::-1]
    M, names = M[order], [names[j] for j in order]

    im = ax.imshow(M, cmap=IMPACT_CMAP, vmin=0, aspect="auto")
    ax.set_xticks(range(n_pcs))
    ax.set_xticklabels([f"PC{i + 1}" for i in range(n_pcs)])
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([short_name(n) for n in names], fontsize=8)
    ax.set_title("Impact of each item on each axis\n(fraction of that axis's span)")
    ax.grid(False)
    if annotate:
        hi = M.max() if M.size else 1.0
        for a in range(M.shape[0]):
            for b in range(M.shape[1]):
                ax.text(b, a, f"{M[a, b]:.03f}", ha="center", va="center", fontsize=6.5,
                        color="white" if M[a, b] > 0.6 * hi else "#222222")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("mean |Δ score| / span")
    return order


def panel_delta_distributions(ax, pert, pc=0, top_n=8):
    """
    The spread the mean throws away.

    One violin per item: the SIGNED per-patient shift in PC-i under the
    counterfactual.  The orange dot is the mean |Δ| the bar chart plots.  A
    violin straddling zero with a dot well to the right is the cancellation
    case -- a real average movement, no consistent direction, and no
    interpretation as "this item pushes patients up the axis".
    """
    recs = rank_by_impact(pert, pc)[:top_n][::-1]
    if not recs:
        ax.text(0.5, 0.5, "nothing to plot", ha="center", va="center")
        return
    data = [r["pcs"][pc]["delta_per_patient"] for r in recs]
    pos = np.arange(len(recs))
    keep = [i for i, d in enumerate(data) if np.std(d) > 1e-12]
    if keep:
        parts = ax.violinplot([data[i] for i in keep], positions=pos[keep],
                              vert=False, widths=0.8, showextrema=False,
                              showmedians=True)
        for b in parts["bodies"]:
            b.set_facecolor(COLOR_SPEARMAN)
            b.set_alpha(0.45)
        parts["cmedians"].set_color("#222222")
    for i, r in enumerate(recs):
        if i not in keep:
            ax.plot(np.mean(data[i]), pos[i], marker="|", ms=14, color=COLOR_SPEARMAN)
        ax.plot(r["pcs"][pc]["impact_unit"], pos[i], marker="o", ms=6,
                color=COLOR_PEARSON, zorder=4)

    ax.axvline(0, color="#333333", lw=1)
    ax.set_yticks(pos)
    ax.set_yticklabels([short_name(r["feature"], 26) for r in recs], fontsize=8)
    ax.set_xlabel(f"per-patient Δ PC{pc + 1}  (fraction of span, signed)")
    ax.set_title(f"PC{pc + 1}: the same items, per patient\n"
                 f"(violin = signed shift; ● = the mean |Δ| the bars report)")


def panel_dose_response(ax, curves, pc=0, top_n=6):
    """
    Cohort-mean PC-i score as one item is walked across its range.

    Straight lines mean the network is responding linearly to that item; bends
    and plateaus are the part a single impact number cannot express.  Markers
    sit on values patients actually gave.
    """
    cmap = plt.get_cmap("tab10")
    for j, c in enumerate(curves[:top_n]):
        ax.plot(c["grid"], c["mean_score_unit"][:, pc], marker="o", ms=4, lw=1.6,
                color=cmap(j % 10), label=short_name(c["feature"], 24))
    ax.set_xlabel("value forced on the item (min-max scaled)")
    ax.set_ylabel(f"cohort-mean PC{pc + 1} score (fraction of span)")
    ax.set_title(f"PC{pc + 1}: dose-response, everyone set to the same answer")
    ax.legend(fontsize=7, loc="best")


def panel_impact_vs_latent(ax, pert, pc=0, top_n=8):
    """
    How much of the movement the axis actually sees.

    x is the total distance the counterfactual drags the representation,
    ||Δ Z||; y is the part of it PC-i registers.  The dashed line is y = x, the
    ceiling.  Points near the bottom-right are features that reorganise the
    representation substantially while leaving this component almost unmoved --
    the plainest possible statement that one axis is not the model.
    """
    recs = pert["features"]
    xs = np.array([r["latent_shift"] for r in recs])
    ys = np.array([r["pcs"][pc]["impact_raw"] for r in recs])
    names = [r["feature"] for r in recs]

    top = np.max(xs) if xs.size and np.max(xs) > 0 else 1.0
    ax.plot([0, top], [0, top], ls="--", lw=1, color="#999999", label="all movement on this axis")
    ax.scatter(xs, ys, s=44, color=COLOR_ACCENT, edgecolor="black", linewidth=0.4)
    for j in np.argsort(xs)[::-1][:top_n]:
        ax.annotate(short_name(names[j], 22), (xs[j], ys[j]),
                    textcoords="offset points", xytext=(6, 3), fontsize=7, color="#333333")
    ax.set_xlabel("mean ‖Δ latent‖  (total movement of the representation)")
    ax.set_ylabel(f"mean |Δ PC{pc + 1}|  (movement this axis sees)")
    ax.set_title(f"PC{pc + 1} sees only part of what the item does")
    ax.legend(fontsize=8, loc="upper left")


def panel_pc_vs_prediction(ax, pert, pc=0, top_n=8):
    """
    The answer to the question in red, in one plot.

    x: how far the counterfactual moves the patient along PC-i.
    y: how many days it moves the model's actual prediction.

    If the two ranked the same, the points would lie on a rising line and
    "moves PC1" would be a proxy for "matters to the prediction".  They do not
    have to, and the rank correlation in the title says by how much they fail
    to.  Anything hugging the x-axis is an item that shifts the picture without
    touching the answer.
    """
    recs = [r for r in pert["features"] if "pred" in r]
    if not recs:
        ax.text(0.5, 0.5, "no model supplied", ha="center", va="center")
        return
    xs = np.array([r["pcs"][pc]["impact_unit"] for r in recs])
    ys = np.array([r["pred"]["impact_days"] for r in recs])
    names = [r["feature"] for r in recs]

    rho, p = safe_spearman(xs, ys)
    ax.scatter(xs, ys, s=48, color=COLOR_PRETERM, edgecolor="black", linewidth=0.4)

    # Name whichever items the two rankings disagree about most, in both
    # directions -- those are the counterexamples worth quoting.
    rx = stats.rankdata(-xs)
    ry = stats.rankdata(-ys)
    for j in np.argsort(np.abs(rx - ry))[::-1][:top_n]:
        ax.annotate(f"{short_name(names[j], 22)}  (PC#{int(rx[j])} vs pred#{int(ry[j])})",
                    (xs[j], ys[j]), textcoords="offset points", xytext=(6, 3),
                    fontsize=7, color="#333333")

    ax.set_xlabel(f"impact on PC{pc + 1}  (fraction of span)")
    ax.set_ylabel("impact on the prediction  (days of gestational age)")
    title = f"Moving PC{pc + 1} is not moving the prediction"
    if np.isfinite(rho):
        title += f"\nrank agreement between the two: rho = {rho:+.2f} (p = {p:.3g})"
    ax.set_title(title)


def panel_pc_gradient(ax, pert):
    """
    Why the two rankings need not agree, structurally.

    Grey bars: the share of latent VARIANCE each component carries -- the only
    thing PCA optimises.  Orange bars: how many days of predicted gestational
    age a full sweep of that component is worth, read exactly off the output
    layer.  PCA sorts by the grey bars; the model reads the orange ones.  When
    PC1 is tall in grey and short in orange, an item's PC1 impact is close to
    irrelevant for the prediction, however large it is.
    """
    grad = pert.get("gradient")
    if not grad:
        ax.text(0.5, 0.5, "no exact gradient available here\n(needs the embedding pipeline:\n--checkpoint with --perturb-space embed)",
                ha="center", va="center", fontsize=9, color="#666666")
        ax.set_axis_off()
        return
    days = np.abs(np.asarray(grad["days_per_axis_span"], dtype=float))
    var = np.asarray(pert["variance_explained"][:len(days)], dtype=float) * 100
    x = np.arange(len(days))

    ax.bar(x - 0.2, var, width=0.4, color="#BBBBBB", label="variance explained (%)")
    ax.set_ylabel("% of latent variance", color="#666666")
    ax.set_xticks(x)
    ax.set_xticklabels([f"PC{i + 1}" for i in x])

    ax2 = ax.twinx()
    ax2.bar(x + 0.2, days, width=0.4, color=COLOR_PEARSON,
            label="prediction span (days)")
    ax2.set_ylabel("days of prediction across the axis", color=COLOR_PEARSON)
    ax2.grid(False)

    ax.set_title("What PCA ranks by, vs what the output node reads\n"
                 "(exact: the last layer is a single linear unit)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)


def panel_prediction_decomposition(ax, pert, top_n=10):
    """
    Where each item's effect on the PREDICTION actually lives.

    Per item, three bars: the whole prediction change; the part PC1 alone
    accounts for (g_1 * Δ PC1); and the part outside every retained component,
    which no figure in this file can show.  Since the output layer is linear in
    the latent, this is an identity, not a model fit -- the columns have to add
    up, and where the PC1 bar is a sliver of the total, that is the measurement,
    not an estimate.
    """
    recs = [r for r in rank_by_prediction(pert)[:top_n]][::-1]
    if not recs or not np.isfinite(recs[0]["pred"].get("pc1_days", np.nan)):
        ax.text(0.5, 0.5, "needs --checkpoint on the embedding pipeline",
                ha="center", va="center", fontsize=9, color="#666666")
        ax.set_axis_off()
        return
    y = np.arange(len(recs))
    h = 0.26
    total = [r["pred"]["impact_days"] for r in recs]
    pc1 = [r["pred"]["pc1_days"] for r in recs]
    resid = [r["pred"]["residual_days"] for r in recs]

    ax.barh(y + h, total, height=h, color=COLOR_PRETERM, label="whole prediction change")
    ax.barh(y, pc1, height=h, color=COLOR_SPEARMAN, label="the part PC1 accounts for")
    ax.barh(y - h, resid, height=h, color="#BBBBBB",
            label="outside every retained PC")
    ax.set_yticks(y)
    ax.set_yticklabels([short_name(r["feature"], 28) for r in recs], fontsize=8)
    ax.set_xlabel("mean |Δ predicted gestational age|  (days)")
    ax.set_title("How much of an item's effect on the prediction PC1 can see")
    ax.legend(fontsize=8, loc="lower right")


def panel_impact_vs_correlation(ax, pert, block, pc=0, top_n=8):
    """
    The new number against the old one, on the same component.

    x: |Pearson r| between the item and the PC score (Part 1).  y: the
    counterfactual impact (Part 2).  Correlation is what the cohort happens to
    look like; impact is what the frozen pipeline does when the item is
    changed and everything else is held.  Where they disagree, the item is
    correlated with the axis through its neighbours rather than acting on it.
    Only drawn when both parts describe the SAME component of the SAME space.
    """
    by_name = {r["feature"]: r for r in block["rows"]}
    xs, ys, names = [], [], []
    for r in pert["features"]:
        row = by_name.get(r["feature"])
        if row is None or not np.isfinite(row["pearson_r"]):
            continue
        xs.append(abs(row["pearson_r"]))
        ys.append(r["pcs"][pc]["impact_unit"])
        names.append(r["feature"])
    if not xs:
        ax.text(0.5, 0.5, "no shared features", ha="center", va="center")
        return
    xs, ys = np.array(xs), np.array(ys)
    ax.scatter(xs, ys, s=44, color=COLOR_ACCENT, edgecolor="black", linewidth=0.4)
    rho, _ = safe_spearman(xs, ys)
    for j in np.argsort(xs + ys / max(ys.max(), 1e-12))[::-1][:top_n]:
        ax.annotate(short_name(names[j], 22), (xs[j], ys[j]),
                    textcoords="offset points", xytext=(6, 3), fontsize=7, color="#333333")
    ax.set_xlabel(f"|Pearson r| with the PC{pc + 1} score   (Part 1: association)")
    ax.set_ylabel(f"impact on PC{pc + 1}   (Part 2: intervention)")
    ax.set_title("Association vs intervention"
                 + (f"   (rho = {rho:+.2f})" if np.isfinite(rho) else ""))


# --------------------------------------------------------------------------
# Perturbation figures
# --------------------------------------------------------------------------

def figure_pert_bars(pert, outdir, note, pc=0, top_n=12, stem="pcpert"):
    fig, ax = plt.subplots(figsize=(10, 0.42 * min(top_n, len(pert["features"])) + 2.8))
    panel_impact_bars(ax, pert, pc=pc, top_n=top_n)
    fig.tight_layout()
    caption(fig, note + "  |  whiskers are percentile bootstrap CIs over patients")
    return save(fig, outdir, f"{stem}_impact_pc{pc + 1}.png")


def figure_pert_heatmap(pert, outdir, note, stem="pcpert"):
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(pert["features"]) + 3))
    panel_impact_heatmap(fig, ax, pert)
    fig.tight_layout()
    caption(fig, note)
    return save(fig, outdir, f"{stem}_impact_heatmap.png")


def figure_pert_distributions(pert, outdir, note, pc=0, top_n=8, stem="pcpert"):
    fig, axes = plt.subplots(1, 2, figsize=(15, 0.5 * top_n + 3))
    panel_delta_distributions(axes[0], pert, pc=pc, top_n=top_n)
    panel_impact_vs_latent(axes[1], pert, pc=pc, top_n=top_n)
    fig.suptitle(f"PC{pc + 1}: what the average impact hides", fontsize=12)
    fig.tight_layout()
    caption(fig, note)
    return save(fig, outdir, f"{stem}_spread_pc{pc + 1}.png")


def figure_pert_dose(curves, pert, outdir, note, pc=0, top_n=6, stem="pcpert"):
    has_pred = pert["has_prediction"]
    fig, axes = plt.subplots(1, 2 if has_pred else 1, figsize=(14 if has_pred else 8, 5.5),
                             squeeze=False)
    panel_dose_response(axes[0][0], curves, pc=pc, top_n=top_n)
    if has_pred:
        ax = axes[0][1]
        cmap = plt.get_cmap("tab10")
        for j, c in enumerate(curves[:top_n]):
            ax.plot(c["grid"], c["mean_pred_days"], marker="o", ms=4, lw=1.6,
                    color=cmap(j % 10), label=short_name(c["feature"], 24))
        ax.set_xlabel("value forced on the item (min-max scaled)")
        ax.set_ylabel("cohort-mean predicted gestational age (days)")
        ax.set_title("The same sweep, read at the output node")
        ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    caption(fig, note)
    return save(fig, outdir, f"{stem}_dose_response_pc{pc + 1}.png")


def figure_pert_prediction(pert, outdir, note, pc=0, top_n=10, stem="pcpert"):
    fig, axes = plt.subplots(1, 3, figsize=(19, 6))
    panel_pc_vs_prediction(axes[0], pert, pc=pc)
    panel_pc_gradient(axes[1], pert)
    panel_prediction_decomposition(axes[2], pert, top_n=top_n)
    fig.suptitle("Does a big Δ PC score mean the item matters to the prediction?  No — "
                 "and this is the measurement, not an opinion", fontsize=12)
    fig.tight_layout()
    caption(fig, note)
    return save(fig, outdir, f"{stem}_prediction.png")


def figure_pert_vs_correlation(pert, block, outdir, note, pc=0, stem="pcpert"):
    fig, ax = plt.subplots(figsize=(8, 7))
    panel_impact_vs_correlation(ax, pert, block, pc=pc)
    fig.tight_layout()
    caption(fig, note)
    return save(fig, outdir, f"{stem}_vs_correlation_pc{pc + 1}.png")


def figure_pert_overview(pert, curves, outdir, note, pc=0, top_n=12, stem="pcpert"):
    fig = plt.figure(figsize=(19, 14))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.1, 1.0], hspace=0.38, wspace=0.34)

    panel_impact_bars(fig.add_subplot(gs[0, 0]), pert, pc=pc, top_n=top_n)
    panel_impact_heatmap(fig, fig.add_subplot(gs[0, 1]), pert)
    panel_delta_distributions(fig.add_subplot(gs[0, 2]), pert, pc=pc, top_n=min(top_n, 8))

    panel_dose_response(fig.add_subplot(gs[1, 0]), curves, pc=pc, top_n=6)
    panel_impact_vs_latent(fig.add_subplot(gs[1, 1]), pert, pc=pc)
    ax_last = fig.add_subplot(gs[1, 2])
    if pert["has_prediction"]:
        panel_pc_vs_prediction(ax_last, pert, pc=pc)
    elif pert["n_pcs"] > 1:
        # No model to compare against, so show the next axis instead: the same
        # items ranked on PC2 is the cheapest reminder that "important for PC1"
        # is a statement about one direction out of many.
        panel_impact_bars(ax_last, pert, pc=(pc + 1) % pert["n_pcs"], top_n=top_n)
    else:
        panel_pc_gradient(ax_last, pert)

    fig.suptitle(f"Perturbation of each item: how far it moves PC{pc + 1}, "
                 f"and what that does and does not mean", fontsize=13)
    caption(fig, note)
    return save(fig, outdir, f"{stem}_overview.png")


# --------------------------------------------------------------------------
# Perturbation tables and report
# --------------------------------------------------------------------------

PERT_CSV_COLUMNS = [
    "component", "feature", "n", "n_variants", "mean_abs_dx",
    "impact_raw", "impact_unit", "ci_low_unit", "ci_high_unit",
    "signed_unit", "coherence", "p90_unit", "max_unit",
    "share_pc", "per_unit", "latent_shift",
    "pred_impact_days", "pred_signed_days", "pred_pc1_days",
    "pred_retained_days", "pred_residual_days",
    "n_levels", "constant",
]


def save_perturbation_tables(pert, outdir, setup, stem="pcpert"):
    """Long-format CSV (one row per feature-component pair) plus a JSON summary."""
    written = []
    csv_path = os.path.join(outdir, f"{stem}_perturbation_impacts.csv")
    with open(csv_path, "w") as fh:
        fh.write(",".join(PERT_CSV_COLUMNS) + "\n")
        for r in pert["features"]:
            pred = r.get("pred", {})
            for i in range(pert["n_pcs"]):
                p = r["pcs"][i]
                rec = {
                    "component": p["component"], "feature": r["feature"],
                    "n": pert["n"], "n_variants": r["n_variants"],
                    "mean_abs_dx": r["mean_abs_dx"], "latent_shift": r["latent_shift"],
                    "n_levels": r["n_levels"], "constant": r["constant"],
                    "pred_impact_days": pred.get("impact_days", ""),
                    "pred_signed_days": pred.get("signed_days", ""),
                    "pred_pc1_days": pred.get("pc1_days", ""),
                    "pred_retained_days": pred.get("retained_days", ""),
                    "pred_residual_days": pred.get("residual_days", ""),
                }
                rec.update({k: p[k] for k in
                            ("impact_raw", "impact_unit", "ci_low_unit", "ci_high_unit",
                             "signed_unit", "coherence", "p90_unit", "max_unit",
                             "share_pc", "per_unit")})
                out = []
                for col in PERT_CSV_COLUMNS:
                    v = rec.get(col, "")
                    if isinstance(v, bool):
                        out.append("true" if v else "false")
                    elif isinstance(v, float):
                        out.append("" if not np.isfinite(v) else f"{v:.6f}")
                    elif v is None:
                        out.append("")
                    else:
                        # Item names carry question codes; quote if one has a comma.
                        out.append(f'"{v}"' if "," in str(v) else str(v))
                fh.write(",".join(out) + "\n")
    written.append(csv_path)

    summary = {
        "setup": setup,
        "space": pert["space"],
        "counterfactual": {
            "mode": pert["mode"], "delta_frac": pert["delta_frac"],
            "level_weights": pert["level_weights"], "n_repeats": pert["n_repeats"],
            "clip": pert["clip"], "n_boot": pert["n_boot"],
        },
        "analytic_max_error": pert["analytic_max_error"],
        "gradient": pert.get("gradient"),
        "components": [{
            "component": f"PC{i + 1}",
            "span": pert["spans"][i],
            "top_by_impact": [
                {"feature": r["feature"],
                 "impact_unit": r["pcs"][i]["impact_unit"],
                 "ci": [r["pcs"][i]["ci_low_unit"], r["pcs"][i]["ci_high_unit"]],
                 "signed_unit": r["pcs"][i]["signed_unit"],
                 "coherence": r["pcs"][i]["coherence"],
                 "share_pc": r["pcs"][i]["share_pc"],
                 "pred_impact_days": r.get("pred", {}).get("impact_days")}
                for r in rank_by_impact(pert, i)[:10]
            ],
        } for i in range(pert["n_pcs"])],
        "top_by_prediction": [
            {"feature": r["feature"],
             "pred_impact_days": r["pred"]["impact_days"],
             "pc1_days": r["pred"]["pc1_days"],
             "residual_days": r["pred"]["residual_days"],
             "impact_pc1_unit": r["pcs"][0]["impact_unit"]}
            for r in rank_by_prediction(pert)[:10]
        ] if pert["has_prediction"] else None,
    }
    json_path = os.path.join(outdir, f"{stem}_perturbation_summary.json")
    with open(json_path, "w") as fh:
        json.dump(_json_safe(summary), fh, indent=2, allow_nan=False)
    written.append(json_path)
    return written


def format_perturbation_report(pert, top_n=10):
    """The perturbation half of the printed report, caveats included."""
    L = []
    L.append("")
    L.append("=== Counterfactual perturbation: setup ===")
    L.append(f"  pipeline            : X -> {pert['space']} -> frozen PCA -> PC score")
    L.append(f"  patients            : {pert['n']}   (every other item held at the patient's own answer)")
    mode = pert["mode"]
    detail = {"levels": f"each observed level in turn, weighted {pert['level_weights']}",
              "permute": f"{pert['n_repeats']} shuffles of the column",
              "shift": f"+/- {pert['delta_frac']:g} of the item's observed range"
                       f"{', clipped to that range' if pert['clip'] else ''}",
              "range": "every patient at the minimum vs at the maximum",
              }.get(mode, "single fixed substitution")
    L.append(f"  counterfactual X'   : --perturb {mode}  ({detail})")
    L.append(f"  impact              : mean over patients and counterfactuals of |Δ PC score|,")
    L.append(f"                        reported as a fraction of that axis's span across the cohort")
    L.append(f"  intervals           : {pert['n_boot']} percentile bootstrap resamples over patients")
    if pert["analytic_max_error"] is not None:
        L.append(f"  self-check          : no network in the pipeline, so Δ PC must equal "
                 f"loading x Δx exactly;")
        L.append(f"                        largest observed discrepancy {pert['analytic_max_error']:.2e} "
                 f"({'pass' if pert['analytic_max_error'] < 1e-8 else 'FAIL -- something is being refitted'})")
    if pert.get("gradient"):
        g = pert["gradient"]
        L.append(f"  output node         : d(days)/d(PC score) read exactly off the final Linear;")
        L.append(f"                        per axis span: "
                 + ", ".join(f"PC{i + 1}={v:+.1f}d" for i, v in enumerate(g["days_per_axis_span"])))
        share = (g["norm_retained"] / g["norm_all"]) if g["norm_all"] > 0 else float("nan")
        L.append(f"                        the {pert['n_pcs']} components shown here carry "
                 f"{100 * share:.1f}% of the output direction's norm "
                 f"(the PCA kept {pert['n_components']} in all)")

    for i in range(pert["n_pcs"]):
        L.append("")
        L.append(f"=== PC{i + 1}: items ranked by how far they move the score ===")
        head = (f"  {'item':<38}{'impact':>9}{'95% CI':>17}{'signed':>9}{'coher':>7}"
                f"{'share':>7}{'mean|Δx|':>10}")
        if pert["has_prediction"]:
            head += f"{'Δpred(d)':>10}"
        L.append(head)
        for r in rank_by_impact(pert, i)[:top_n]:
            p = r["pcs"][i]
            ci = "[{:.4f},{:.4f}]".format(p["ci_low_unit"], p["ci_high_unit"])
            line = (f"  {short_name(r['feature'], 36):<38}"
                    f"{p['impact_unit']:>9.4f}"
                    f"{ci:>17}"
                    f"{p['signed_unit']:>+9.4f}"
                    f"{p['coherence']:>7.2f}"
                    f"{p['share_pc']:>7.2f}"
                    f"{r['mean_abs_dx']:>10.3f}")
            if pert["has_prediction"]:
                line += f"{r['pred']['impact_days']:>10.2f}"
            L.append(line)
        mixed = [r for r in rank_by_impact(pert, i)[:top_n]
                 if np.isfinite(r["pcs"][i]["coherence"]) and r["pcs"][i]["coherence"] < 0.5]
        if mixed:
            L.append("  MIXED DIRECTION (coherence < 0.5): the mean |Δ| is real but the item pushes")
            L.append("  different patients opposite ways, so 'raises PC{} ' is the wrong summary:".format(i + 1))
            for r in mixed:
                L.append(f"    {short_name(r['feature'], 34):<36} "
                         f"|Δ|={r['pcs'][i]['impact_unit']:.4f}  "
                         f"signed={r['pcs'][i]['signed_unit']:+.4f}")

    L.append("")
    L.append("=== Can a large Δ PC mean the item is important for the PREDICTION? ===")
    if not pert["has_prediction"]:
        L.append("  Not answerable from this run: no --checkpoint, so there is no prediction to")
        L.append("  move and no output node to read.  Two structural reasons to expect NO anyway:")
        L.append("  (1) PCA orders axes by variance, and nothing links variance to relevance;")
        L.append("  (2) 'share' above shows each axis sees only a fraction of the movement the")
        L.append("      item causes -- the rest goes in directions these figures never draw.")
        L.append("  Rerun with --checkpoint to get the comparison as a measurement.")
        return "\n".join(L)

    xs = np.array([r["pcs"][0]["impact_unit"] for r in pert["features"]])
    ys = np.array([r["pred"]["impact_days"] for r in pert["features"]])
    rho, p = safe_spearman(xs, ys)
    L.append(f"  Rank agreement between 'moves PC1' and 'moves the prediction': "
             f"rho = {rho:+.3f} (p = {p:.3g}).")

    rx, ry = stats.rankdata(-xs), stats.rankdata(-ys)
    worst = int(np.argmax(ry - rx))
    top_pc = rank_by_impact(pert, 0)[0]
    top_pred = rank_by_prediction(pert)[0]
    L.append(f"  Top item by PC1 impact     : {top_pc['feature']}  "
             f"(|Δ PC1| = {top_pc['pcs'][0]['impact_unit']:.4f} of span, "
             f"Δ prediction = {top_pc['pred']['impact_days']:.2f} d)")
    L.append(f"  Top item by prediction     : {top_pred['feature']}  "
             f"(Δ prediction = {top_pred['pred']['impact_days']:.2f} d, "
             f"|Δ PC1| = {top_pred['pcs'][0]['impact_unit']:.4f} of span)")
    if top_pc["feature"] != top_pred["feature"]:
        L.append("  Those are different items. That alone settles the question for this model.")

    names = [r["feature"] for r in pert["features"]]
    if worst < len(names):
        L.append(f"  Largest disagreement       : {names[worst]} ranks "
                 f"#{int(rx[worst])} on PC1 but #{int(ry[worst])} on the prediction.")

    tot = float(np.mean([r["pred"]["impact_days"] for r in pert["features"]]))
    pc1 = float(np.mean([r["pred"]["pc1_days"] for r in pert["features"]]))
    res = float(np.mean([r["pred"]["residual_days"] for r in pert["features"]]))
    if np.isfinite(pc1) and tot > 0:
        L.append(f"  Averaged over items, PC1 accounts for {100 * pc1 / tot:.1f}% of the size of the")
        L.append(f"  prediction change, and {100 * res / tot:.1f}% of it lives outside every retained")
        L.append(f"  component -- movement no PC figure in this file can show.")
    if pert.get("gradient"):
        L.append("  Mechanically: the last layer is linear, so Δdays = sum_i g_i Δt_i exactly.")
        L.append("  PC1 contributes only the i=1 term, and g_1 is fixed by the network, not by")
        L.append("  how much variance PC1 happens to carry.  A component can be the largest")
        L.append("  axis of the representation and still be nearly orthogonal to what the")
        L.append("  model reads.")
    else:
        L.append("  This run perturbed the RAW-feature PCA, so the prediction change above is")
        L.append("  measured but not decomposed: four ReLU layers sit between those components")
        L.append("  and the output node, and no constant d(days)/d(PC) exists to decompose it")
        L.append("  with.  Use --perturb-space embed for the exact version.")
    L.append("")
    L.append("  What the impact number IS good for: ranking items by how hard they push")
    L.append("  patients along an axis you have already decided is worth interpreting, and")
    L.append("  (via 'coherence') whether that push has a consistent direction at all.")
    return "\n".join(L)


# --------------------------------------------------------------------------
# Tables and the text report
# --------------------------------------------------------------------------

CSV_COLUMNS = [
    "component", "feature", "n",
    "pearson_r", "pearson_p", "pearson_q", "pearson_ci_low", "pearson_ci_high",
    "spearman_rho", "spearman_p", "spearman_q", "spearman_ci_low", "spearman_ci_high",
    "controlled_for", "partial_pearson_r", "partial_spearman_rho",
    "loading", "greedy_step", "incremental_r2", "cumulative_r2",
    "n_levels", "constant",
]


def _json_safe(obj):
    """
    NaN and Infinity are not JSON. Walk the summary and turn them into null,
    so the file parses in anything that is not Python's own json module.
    """
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    return obj


def save_tables(blocks, outdir, setup, stem="pccorr"):
    """Long-format CSV (one row per feature-component pair) plus a JSON summary."""
    written = []

    csv_path = os.path.join(outdir, f"{stem}_feature_pc_correlations.csv")
    with open(csv_path, "w") as fh:
        fh.write(",".join(CSV_COLUMNS) + "\n")
        for b in blocks:
            steps = {p["feature_index"]: p for p in b["greedy"]}
            for r in b["rows"]:
                step = steps.get(r["feature_index"])
                rec = dict(r)
                rec["component"] = b["component"]
                rec["greedy_step"] = step["step"] if step else ""
                rec["incremental_r2"] = step["incremental_r2"] if step else ""
                rec["cumulative_r2"] = step["cumulative_r2"] if step else ""
                out = []
                for col in CSV_COLUMNS:
                    v = rec.get(col, "")
                    if isinstance(v, float):
                        out.append("" if not np.isfinite(v) else f"{v:.6f}")
                    elif isinstance(v, bool):
                        out.append("true" if v else "false")
                    else:
                        out.append("" if v is None else f'"{v}"' if "," in str(v) else str(v))
                fh.write(",".join(out) + "\n")
    written.append(csv_path)

    summary = {
        "setup": setup,
        "components": [{
            "component": b["component"],
            "variance_explained": b["variance_explained"],
            "cumulative_variance": b["cumulative_variance"],
            "controlled_for": b["leader"],
            "top_by_pearson": [
                {"feature": b["rows"][j]["feature"],
                 "pearson_r": b["rows"][j]["pearson_r"],
                 "pearson_q": b["rows"][j]["pearson_q"],
                 "spearman_rho": b["rows"][j]["spearman_rho"],
                 "spearman_q": b["rows"][j]["spearman_q"],
                 "partial_pearson_r": b["rows"][j]["partial_pearson_r"]}
                for j in rank_features(b, "pearson_r")[:10]
            ],
            "top_by_spearman": [
                {"feature": b["rows"][j]["feature"],
                 "spearman_rho": b["rows"][j]["spearman_rho"],
                 "spearman_q": b["rows"][j]["spearman_q"]}
                for j in rank_features(b, "spearman_rho")[:10]
            ],
            "greedy_path": b["greedy"],
            "n_significant_pearson": int(sum(
                1 for r in b["rows"]
                if np.isfinite(r["pearson_q"]) and r["pearson_q"] < setup["alpha"])),
            "n_significant_spearman": int(sum(
                1 for r in b["rows"]
                if np.isfinite(r["spearman_q"]) and r["spearman_q"] < setup["alpha"])),
        } for b in blocks],
    }
    json_path = os.path.join(outdir, f"{stem}_summary.json")
    with open(json_path, "w") as fh:
        json.dump(_json_safe(summary), fh, indent=2, allow_nan=False)
    written.append(json_path)
    return written


def _fmt(v, width=8, prec=3, signed=True):
    if v is None or not np.isfinite(v):
        return " " * (width - 3) + "n/a"
    return f"{v:>+{width}.{prec}f}" if signed else f"{v:>{width}.{prec}f}"


def format_report(blocks, setup, top_n=10):
    L = []
    L.append("=== Feature vs PC-score correlation: setup ===")
    L.append(f"  patients correlated : {setup['n_rows']} ({setup['corr_rows']})")
    L.append(f"  features            : {setup['n_features']}")
    L.append(f"  rotation fitted on  : {'TRAINING FOLD ONLY' if setup['fit_on'] == 'train' else 'ALL ROWS'}")
    L.append(f"  standardised first  : {'yes' if setup['standardize'] else 'no (min-max space, as the model sees it)'}")
    L.append(f"  score reported as   : {setup['score_range']}"
             + ("  [0 = low end of the axis, 1 = high end]" if setup["score_range"] == "unit" else ""))
    L.append(f"  component signs     : --orient {setup['orient']}  (flips {setup['flips']})")
    L.append(f"  multiplicity        : BH-FDR within each component, {setup['n_features']} tests per family, alpha={setup['alpha']}")
    if setup["constant_features"]:
        L.append(f"  NOT CORRELATABLE    : {len(setup['constant_features'])} constant item(s) on these rows -- "
                 + ", ".join(setup["constant_features"]))

    for b in blocks:
        L.append("")
        L.append(f"=== {b['component']} ({100 * b['variance_explained']:.1f}% of variance, "
                 f"{100 * b['cumulative_variance']:.1f}% cumulative) ===")
        L.append(f"  {'item':<38}{'pearson r':>11}{'q':>9}{'spearman':>10}{'q':>9}"
                 f"{'partial r':>11}{'uniq R2':>9}")
        steps = {p["feature_index"]: p for p in b["greedy"]}
        for j in rank_features(b, "pearson_r")[:top_n]:
            r = b["rows"][j]
            step = steps.get(r["feature_index"])
            L.append(
                f"  {short_name(r['feature'], 36):<38}"
                f"{_fmt(r['pearson_r'], 11)}"
                f"{_fmt(r['pearson_q'], 9, 3, signed=False)}"
                f"{_fmt(r['spearman_rho'], 10)}"
                f"{_fmt(r['spearman_q'], 9, 3, signed=False)}"
                f"{_fmt(r['partial_pearson_r'], 11)}"
                f"{_fmt(step['incremental_r2'] if step else 0.0, 9, 3, signed=False)}"
            )
        L.append(f"  partial r is after regressing out '{b['leader']}' "
                 f"(the strongest single item) from both sides.")

        # Where the two coefficients part company.
        gaps = [(abs(r["pearson_r"] - r["spearman_rho"]), r) for r in b["rows"]
                if np.isfinite(r["pearson_r"]) and np.isfinite(r["spearman_rho"])]
        gaps.sort(key=lambda t: t[0], reverse=True)
        if gaps and gaps[0][0] > 0.1:
            L.append("  Pearson/Spearman disagreement (|r - rho| > 0.10):")
            for g, r in gaps:
                if g <= 0.1:
                    break
                which = "ranks carry more" if abs(r["spearman_rho"]) > abs(r["pearson_r"]) \
                    else "a few extreme values carry Pearson"
                L.append(f"    {short_name(r['feature'], 34):<36} r={r['pearson_r']:+.3f}  "
                         f"rho={r['spearman_rho']:+.3f}  ({which})")

        # The caveat, in numbers, for this component.
        if b["greedy"]:
            top4 = b["greedy"][:4]
            L.append(f"  greedy: {top4[0]['feature']} alone reaches R2={top4[0]['cumulative_r2']:.3f}; "
                     f"{len(top4)} items reach R2={top4[-1]['cumulative_r2']:.3f}; "
                     f"{len(b['greedy'])} items reach R2={b['greedy'][-1]['cumulative_r2']:.3f}.")
            gain = {p["feature_index"]: p["incremental_r2"] for p in b["greedy"]}
            ranked = [b["rows"][j] for j in rank_features(b, "pearson_r")[:top_n]]
            redundant = [r for r in ranked
                         if np.isfinite(r["pearson_r"]) and abs(r["pearson_r"]) > 0.3
                         and gain.get(r["feature_index"], 0.0) < 0.01]
            if redundant:
                L.append("  REDUNDANT despite a strong correlation (|r|>0.30 but adds <1% of the score):")
                for r in redundant:
                    L.append(f"    {short_name(r['feature'], 34):<36} r={r['pearson_r']:+.3f}  "
                             f"partial={_fmt(r['partial_pearson_r'], 7).strip()}  "
                             f"unique R2={gain.get(r['feature_index'], 0.0):.4f}")
                L.append("    These track the axis only through the items above them. Ranking by")
                L.append("    correlation alone would count the same signal more than once.")

    L.append("")
    L.append("=== Reading this ===")
    L.append("  Correlation ranks items by ASSOCIATION with an axis. It does not rank them")
    L.append("  by how much of the axis they explain -- that is the 'uniq R2' column, and")
    L.append("  the two orders differ whenever items overlap in content.")
    L.append("  Pearson and Spearman agreeing is evidence the relationship is a clean")
    L.append("  monotone one; disagreement points at either nonlinearity or a few patients.")
    n = blocks[0]["rows"][0]["n"] if blocks and blocks[0]["rows"] else 0
    if n and n < 200:
        lo, hi = fisher_ci(0.30, n, "pearson", setup["alpha"])
        L.append(f"  With n={n} the estimates are loose: an r of 0.30 carries a 95% CI of "
                 f"[{lo:.2f}, {hi:.2f}].")
        L.append("  Read the top few items as a shortlist, not as a ranking.")
    return "\n".join(L)


# --------------------------------------------------------------------------
# Part 2 driver: build the frozen pipeline, run the counterfactuals
# --------------------------------------------------------------------------

def run_perturbation(d, data, mask, blocks, raw_pca, raw_scaler, raw_flips,
                     outdir, args, source):
    """
    Assemble the exact pipeline the counterfactual has to travel, run it, and
    write Part 2's report, figures and tables.

    Two pipelines are possible and they answer different questions:

      --perturb-space embed (the default whenever --checkpoint is given) is the
        diagram: X -> the frozen network's penultimate layer -> the PCA fitted
        on that layer -> the score.  This is the only version in which the
        network is doing anything, and the only one where the model's own
        prediction can be moved and measured alongside.

      --perturb-space raw is the same machinery with the network step removed.
        The map is then affine, delta t_i must equal the eigenvector weight
        times delta x_k exactly, and `perturbation_impacts` checks that it does
        -- a direct test that nothing in the pipeline is being refitted between
        the original and the counterfactual.  It also makes the ceiling
        explicit: with no network, "impact" carries no information the loadings
        did not already have.

    Returns the list of files written.
    """
    X = data["X"][mask]
    feature_names = data["feature_names"]

    want_embed = (args.perturb_space == "embed"
                  or (args.perturb_space == "auto" and args.checkpoint))
    if want_embed and not args.checkpoint:
        raise ValueError("--perturb-space embed needs --checkpoint: without the "
                         "trained network there is no latent space to project.")

    model = ckpt = layer_name = predict_fn = gradient = None
    if args.checkpoint:
        if not os.path.exists(args.checkpoint):
            raise FileNotFoundError(
                f"{args.checkpoint} not found. Train a model first "
                f"(train.py writes models/mlp_gestational_age.pt).")
        # torch lives behind these two imports, so a run without --checkpoint
        # never needs it.
        from train import predict_days as _predict_days

        model, ckpt = load_model(args.checkpoint, device=args.device)
        layer_name = args.penultimate_layer_name or penultimate_layer_name(ckpt)

        def predict_fn(X_any):
            return _predict_days(model, X_any, ckpt, device=args.device)

    if want_embed:
        embed_data = gather_embeddings(d, model, layer_name=layer_name,
                                       device=args.device)
        embed_pca, embed_scores, embed_scaler = fit_pca(
            embed_data, fit_on=args.fit_on, standardize=args.embed_standardize,
            seed=args.seed)
        # Orientation matters only for the SIGNED columns -- impact is an
        # absolute value -- but it is pinned anyway so two runs agree on which
        # way "up" is.  --orient ga is the meaningful choice in this space:
        # "loadings" sums weights over embedding dimensions, which have no
        # shared meaning the way the 23 items do.
        _, embed_scores, embed_flips = orient_components(
            embed_pca, embed_scores, embed_data, mode=args.orient, n_pcs=args.n_pcs)

        def latent_fn(X_any):
            return extract_penultimate_features(model, X_any, layer_name,
                                                device=args.device)

        pipeline = ScorePipeline(embed_pca, embed_scaler, embed_flips, latent_fn,
                                 label=f"penultimate layer '{layer_name}'")
        gradient, _ = pc_gradient_days(model, embed_pca, embed_scaler, ckpt,
                                       flips=embed_flips)
        space_desc = (f"X -> network '{layer_name}' (frozen) -> PCA fitted on that layer"
                      f" | {'standardised' if args.embed_standardize else 'not standardised'}")
    else:
        pipeline = ScorePipeline(raw_pca, raw_scaler, raw_flips, None,
                                 label="raw questionnaire items")
        space_desc = ("X -> PCA of the questionnaire items (no network step;"
                      " the map is affine and is checked against the loadings)")

    pert = perturbation_impacts(
        pipeline, X, feature_names, n_pcs=args.n_pcs, mode=args.perturb,
        delta_frac=args.delta, n_repeats=args.perturb_repeats,
        level_weights=args.level_weights, clip=not args.no_clip,
        seed=args.seed, predict_fn=predict_fn, gradient=gradient,
        n_boot=args.n_boot, alpha=args.alpha)

    # One sweep per item covers every component, so compute the union of the
    # per-component top lists once and re-order it per figure.
    wanted = []
    for i in range(pert["n_pcs"]):
        for r in rank_by_impact(pert, i)[:args.top_scatter]:
            if r["feature_index"] not in wanted:
                wanted.append(r["feature_index"])
    curves = dose_response(pipeline, X, wanted, feature_names,
                           n_grid=args.dose_grid, predict_fn=predict_fn,
                           n_pcs=pert["n_pcs"])
    by_index = {c["feature_index"]: c for c in curves}

    print(format_perturbation_report(pert, top_n=args.top_features))

    note = (f"counterfactual {args.perturb} over {int(mask.sum())} patients ({args.corr_rows})"
            f" | {space_desc}"
            f" | nothing refitted on X': same weights, same rotation, same signs"
            f" | signs pinned by --orient {args.orient}"
            f" | {source}")

    setup = {
        "source": source,
        "n_rows": int(mask.sum()),
        "n_features": len(feature_names),
        "corr_rows": args.corr_rows,
        "fit_on": args.fit_on,
        "orient": args.orient,
        "alpha": args.alpha,
        "space": pert["space"],
        "checkpoint": args.checkpoint,
        "penultimate_layer": layer_name,
        "embed_standardize": bool(args.embed_standardize) if want_embed else None,
    }

    def curves_for(pc):
        """The dose-response sweeps for one component's leading items, in order."""
        return [by_index[r["feature_index"]]
                for r in rank_by_impact(pert, pc)[:args.top_scatter]
                if r["feature_index"] in by_index]

    written = []
    if not args.no_figures:
        written.append(figure_pert_overview(pert, curves_for(0), outdir, note,
                                            pc=0, top_n=args.top_features))
        written.append(figure_pert_heatmap(pert, outdir, note))
        for i in range(pert["n_pcs"]):
            ordered = curves_for(i)
            written += [
                figure_pert_bars(pert, outdir, note, pc=i, top_n=args.top_features),
                figure_pert_distributions(pert, outdir, note, pc=i,
                                          top_n=min(args.top_features, 8)),
                figure_pert_dose(ordered, pert, outdir, note, pc=i,
                                 top_n=args.top_scatter),
            ]
        if pert["has_prediction"]:
            written.append(figure_pert_prediction(pert, outdir, note, pc=0,
                                                  top_n=args.top_features))
        if pipeline.is_linear:
            # Part 1's correlations describe this same PCA of this same space,
            # so the two halves can be plotted against each other honestly.
            # In embedding space they do not: Part 1 correlates the ITEMS with
            # the RAW-feature components, which are a different rotation of a
            # different space, and the scatter would be meaningless.
            for i in range(min(pert["n_pcs"], len(blocks))):
                written.append(figure_pert_vs_correlation(pert, blocks[i], outdir,
                                                          note, pc=i))
    if not args.no_tables:
        written += save_perturbation_tables(pert, outdir, setup)
    return written


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(
        description="Part 1: Spearman and Pearson correlation of every questionnaire "
                    "item with each PC score, plus what each item uniquely adds. "
                    "Part 2: the counterfactual X_i -> X_i' pushed through the frozen "
                    "network and the frozen PCA, giving mean |Δ PC score| per item -- "
                    "and, with --checkpoint, the comparison against how much the item "
                    "moves the model's actual prediction.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--npz", default=None,
                   help="Load a saved data_preprocess.py run instead of recomputing "
                        "the split (e.g. processed_with_val/ptb_nptb_preprocessed.npz).")
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                   help="Passed to preprocess() when --npz is not used.")
    p.add_argument("--outdir", default=None,
                   help="Where to write figures (default: <script dir>/figures).")
    p.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE,
                   help="Passed to preprocess() when --npz is not used.")
    p.add_argument("--val-size", type=float, default=0.0,
                   help="Passed to preprocess() when --npz is not used.")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help="Split seed, PCA's random_state, and the jitter seed.")
    p.add_argument("--fit-on", choices=["train", "all"], default="train",
                   help="Rows the rotation is fitted on. 'train' matches visualize.py "
                        "and data_preprocess.py; 'all' shows the whole cohort's structure.")
    p.add_argument("--corr-rows", choices=["all", "train", "val", "test"], default="all",
                   help="Patients the correlations are computed over. 'all' is the "
                        "requested reading -- feature k across ALL patients against "
                        "PC-i score across ALL patients.")
    p.add_argument("--standardize", action="store_true",
                   help="Z-score the features before PCA (fitted on --fit-on rows).")
    p.add_argument("--orient", choices=["loadings", "ga", "none"], default="loadings",
                   help="How each component's arbitrary sign is pinned. 'loadings': "
                        "most item weights positive, so a high score means more items "
                        "endorsed. 'ga': the score rises with gestational age.")
    p.add_argument("--score-range", choices=["unit", "raw"], default="unit",
                   help="'unit' min-max rescales each PC score to [0, 1] (0 = low end "
                        "of the axis, 1 = high end). Affects neither correlation.")
    p.add_argument("--n-pcs", type=int, default=4,
                   help="How many components to correlate against.")
    p.add_argument("--top-features", type=int, default=12,
                   help="Items shown in the ranked bar charts and the greedy panel.")
    p.add_argument("--top-scatter", type=int, default=6,
                   help="Items given their own score-by-level panel.")
    p.add_argument("--alpha", type=float, default=0.05,
                   help="FDR threshold for the significance marks.")
    p.add_argument("--max-greedy-steps", type=int, default=None,
                   help="Cap on forward-selection steps (default: all features).")
    p.add_argument("--no-tables", action="store_true",
                   help="Skip the CSV and JSON.")
    p.add_argument("--no-figures", action="store_true",
                   help="Print the report only.")

    # --- Part 2: the counterfactual perturbation -------------------------
    p.add_argument("--no-perturbation", action="store_true",
                   help="Skip Part 2 (the X -> X' counterfactual analysis) entirely.")
    p.add_argument("--perturb", choices=list(PERTURB_MODES), default="levels",
                   help="How X_i' is built. 'levels': set the item to each value "
                        "someone actually gave, in turn (no invented answers). "
                        "'permute': shuffle the column. 'shift': +/- --delta of "
                        "the item's range. 'range': min vs max, an upper bound. "
                        "'min'/'max'/'mean': one fixed ablation.")
    p.add_argument("--level-weights", choices=["empirical", "uniform"],
                   default="empirical",
                   help="--perturb levels only. 'empirical' weights each level by "
                        "how often it occurs, making the result the exact "
                        "expectation of the permutation counterfactual; 'uniform' "
                        "asks 'what if everyone answered this' with rare answers "
                        "counting equally.")
    p.add_argument("--delta", type=float, default=0.25,
                   help="--perturb shift only: size of the nudge, as a fraction of "
                        "each item's observed range.")
    p.add_argument("--perturb-repeats", type=int, default=20,
                   help="--perturb permute only: number of shuffles averaged over.")
    p.add_argument("--no-clip", action="store_true",
                   help="Allow shifted values outside the item's observed range. "
                        "Off by default: the network was never shown such inputs.")
    p.add_argument("--n-boot", type=int, default=1000,
                   help="Bootstrap resamples over patients for the impact CIs "
                        "(0 disables them).")
    p.add_argument("--dose-grid", type=int, default=9,
                   help="Points in the dose-response sweep. Observed levels are "
                        "used directly when the item has no more than this many.")
    p.add_argument("--perturb-space", choices=["auto", "raw", "embed"], default="auto",
                   help="Which PCA the counterfactual is pushed through. 'auto': "
                        "the network's latent space when --checkpoint is given "
                        "(the pipeline in the diagram), the raw-feature PCA "
                        "otherwise. 'raw' with no network makes the map linear, "
                        "which turns on an exact self-check.")

    # --- the trained network, shared with visualize.py -------------------
    p.add_argument("--checkpoint", default=None,
                   help="Checkpoint written by train.py's save_outputs() "
                        "(models/mlp_gestational_age.pt). Required for the "
                        "diagram's X -> network -> Z -> PCA pipeline, and for "
                        "the comparison against the model's actual prediction. "
                        "Requires torch.")
    p.add_argument("--penultimate-layer-name", default=None,
                   help="Submodule whose output feeds the output node. Default: "
                        "auto-detected from the checkpoint (net.{3*n_layers-1}).")
    p.add_argument("--device", default="cpu",
                   help="torch device for the forward passes, e.g. 'cuda'.")
    p.add_argument("--embed-standardize", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="Z-score the penultimate-layer activations before PCA, as "
                        "visualize.py does; they have no common scale otherwise.")
    args = p.parse_args(argv)

    outdir = args.outdir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "figures")
    os.makedirs(outdir, exist_ok=True)

    if args.npz:
        if not os.path.exists(args.npz):
            raise FileNotFoundError(
                f"{args.npz} not found. Run data_preprocess.py first, or drop "
                f"--npz to recompute the split here.")
        d = load_from_npz(args.npz)
        source = f"saved run: {args.npz}"
    else:
        d = preprocess(data_dir=args.data_dir, test_size=args.test_size,
                       val_size=args.val_size, seed=args.seed)
        source = (f"fresh split: test={args.test_size}, val={args.val_size}, "
                  f"seed={args.seed}, stratified")

    data = gather(d)
    pca, scores, raw_scaler = fit_pca(data, fit_on=args.fit_on,
                                      standardize=args.standardize, seed=args.seed)
    components, scores, flips = orient_components(
        pca, scores, data, mode=args.orient, n_pcs=args.n_pcs)

    mask = select_rows(data, args.corr_rows)
    if mask.sum() < 5:
        raise ValueError(f"--corr-rows {args.corr_rows} leaves only {mask.sum()} rows; "
                         f"correlations would be meaningless.")

    blocks = analyse(pca, scores, components, data, mask, n_pcs=args.n_pcs,
                     alpha=args.alpha, score_range=args.score_range,
                     max_steps=args.max_greedy_steps)

    Xm = data["X"][mask]
    constant = [n for k, n in enumerate(data["feature_names"])
                if np.std(Xm[:, k]) < 1e-12]
    setup = {
        "source": source,
        "n_rows": int(mask.sum()),
        "n_features": len(data["feature_names"]),
        "corr_rows": args.corr_rows,
        "fit_on": args.fit_on,
        "standardize": bool(args.standardize),
        "orient": args.orient,
        "flips": [int(f) for f in flips[:args.n_pcs]],
        "score_range": args.score_range,
        "alpha": args.alpha,
        "constant_features": constant,
    }

    note = (f"correlations over {mask.sum()} patients ({args.corr_rows})"
            f" | PCA fitted on {'the training fold only' if args.fit_on == 'train' else 'all rows'}"
            f" | {'standardised' if args.standardize else 'min-max space, not standardised'}"
            f" | score in {'[0,1]' if args.score_range == 'unit' else 'raw units'}"
            f" | signs pinned by --orient {args.orient}"
            f" | {source}")

    print(format_report(blocks, setup, top_n=args.top_features))

    written = []
    if not args.no_figures:
        written += [
            figure_overview(blocks, data, mask, outdir, note,
                            alpha=args.alpha, top_n=args.top_features),
            figure_heatmap(blocks, data, outdir, note, alpha=args.alpha),
            figure_agreement(blocks, outdir, note, alpha=args.alpha),
            figure_redundancy(data, mask, outdir, note),
        ]
        for b in blocks:
            written += [
                figure_bars(b, outdir, note, top_n=args.top_features, alpha=args.alpha),
                figure_unique(b, outdir, note, alpha=args.alpha, top_n=args.top_features),
                figure_feature_vs_score(b, data, mask, outdir, note,
                                        top_n=args.top_scatter, seed=args.seed),
            ]
    if not args.no_tables:
        written += save_tables(blocks, outdir, setup)

    # ----------------------------------------------------------------------
    # Part 2: the counterfactual perturbation
    # ----------------------------------------------------------------------
    if not args.no_perturbation:
        written += run_perturbation(d, data, mask, blocks, pca, raw_scaler,
                                    flips, outdir, args, source)

    if written:
        print(f"\n[SAVED] {outdir}")
        for path in written:
            print("        ", os.path.basename(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
