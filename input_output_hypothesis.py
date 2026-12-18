#!/usr/bin/env python
"""
Does any single questionnaire item move the outcome, before any model exists?

This is the first question in the chain, and it deliberately involves no
network, no PCA and no latent space: 23 items on one side, gestational age on
the other, one test per item.

    for each feature k:
        binary / categorical  ->  difference of the GROUPS' MEDIAN target
        ordinal / continuous  ->  Spearman rho(x_k, y)

    23 features -> 23 tests -> p-values are corrected to q-values (BH-FDR)

    reported as:  Feature | Effect | p | q | n_endorsed

Why the split by type
---------------------
The two branches are the same question asked in the only way each scale
permits.  On a 0/1 item there is no "rising with" to measure -- there are two
groups and the question is whether their outcome distributions differ, so the
effect is a difference of medians, in days, which is what a clinician can act
on.  On a 0/1/2 or 1-5 item there IS an ordering, and collapsing it to two
groups throws away the middle, so the effect is Spearman's rho: does the target
fall (or rise) monotonically as the answer goes up.

Medians rather than means throughout, because gestational age is left-skewed
(a floor around 24 weeks, a hard ceiling around 42) and a handful of very
early deliveries would drag a mean around.  Rank tests rather than t-tests for
the same reason, plus the items are ordinal codes, not measurements.

What the effect is, and what the test is -- they are not the same thing
--------------------------------------------------------------------------
This matters and is easy to get wrong.  The EFFECT reported for a binary item
is the difference of the two medians.  The default TEST beside it is the
Mann-Whitney U, which is not a test of medians: it tests whether one group's
values tend to exceed the other's, P(X > Y) != 1/2.  The two agree when the
distributions differ only by a shift, and can disagree when they differ in
shape.  Three ways out, all provided:

  * `--binary-test mannwhitney` (default) -- the standard, most powerful
    choice.  Read its p as "the groups differ in location/stochastic order",
    and the median difference beside it as the size of that difference.
  * `--binary-test permutation` -- permutes the labels and tests the median
    difference ITSELF, so the p-value and the effect are the same statistic.
    Slower, exact in distribution, no shift assumption.  Use this when the
    honesty of the pairing matters more than the last drop of power.
  * `--binary-test mood` -- Mood's median test, which literally tests equality
    of medians.  Much less powerful; here mostly as a sanity check.

Alongside the median difference the table carries the Hodges-Lehmann shift
(the median of all pairwise differences between the groups) and its
distribution-free interval.  That is the location shift Mann-Whitney is
actually consistent for, so when it and the median difference disagree, the
disagreement is telling you the two groups differ in more than location.

Sample size is part of the result, not a footnote
-------------------------------------------------
Most of these items are endorsed by a small minority: a difference of medians
between 120 patients and 6 is a number, but it is not evidence.  Three columns
keep that visible instead of leaving it to the reader:

  n_endorsed    patients answering above the item's lowest observed value
                (for a binary item, the size of the "1" group).
  min_group_n   the smaller of the two groups -- what actually drives power.
  p_floor       the SMALLEST two-sided p-value this item could possibly have
                produced, given its tie structure, however extreme the data:
                2 / (number of distinguishable label arrangements).  It is
                exact and it is free.  When p_floor > alpha the item could
                never have been significant, so a non-significant result for
                it is not evidence of absence -- the test was never able to
                answer.  Items in that state are marked NOT TESTABLE.

Multiplicity
------------
23 items screened at once, so a raw p of 0.04 is unremarkable: at alpha = 0.05
you expect roughly one such item by chance even if nothing is related to
anything.  q-values are Benjamini-Hochberg within the single family of 23
tests (`--fdr by` switches to Benjamini-Yekutieli).  BH controls the false
discovery rate under independence or positive dependence; these items are
positively correlated with each other (several ask about overlapping
experiences), which is the regime BH is valid in, but it is an assumption --
BY drops it at the cost of power.  Items that cannot be tested at all
(constant on the analysed rows) are excluded from the family rather than
inflating the correction for the ones that can.

Mixing the two test types in one family is legitimate: FDR control needs valid
p-values, not identical tests.

Which rows
----------
THE TRAINING FOLD ONLY, by default.  This screen is a hypothesis generator,
and every item it promotes is a candidate for a modelling decision; running it
over the test fold as well would leak that fold into those decisions and quietly
inflate every later comparison.  `--rows all` is available for a purely
descriptive read of the whole cohort, and is recorded in the output when used.

What this cannot tell you
-------------------------
  * Nothing here is causal.  These are 23 marginal associations in an
    observational cohort of 135 pregnancies.
  * The items overlap in content, so a significant result on one is not
    independent evidence from a significant result on its neighbour.
    `pca_analysis.py` quantifies that redundancy directly.
  * The two arms arrive as two separate files (PTB and NPTB), so any
    difference in how the questionnaire was administered between them is
    perfectly confounded with the outcome and would show up here as a real
    effect.  Nothing in this data can separate the two.
  * A single item moving the median by a few days is not a model.  The
    constant-prediction baseline in `data_preprocess.py` is the bar any model
    has to clear, and this screen says nothing about whether these items clear
    it jointly.

Outputs (into --outdir, default <script dir>/figures, prefix `hypo_`)
---------------------------------------------------------------------
  hypo_overview.png            one page: both forests, volcano, effect vs n
  hypo_forest_days.png         every item's effect in DAYS with 95% CI
  hypo_forest_rho.png          the ordinal items' Spearman rho with 95% CI
  hypo_volcano.png             effect against -log10(q), sized by group size
  hypo_target_by_level.png     the distributions behind the leading items
  hypo_feature_target_tests.csv   every column, one row per item
  hypo_summary.json            setup, the ranked table, what was excluded

Running it
----------
Light -- 135 rows, 23 columns, no torch -- but still a job, not the login node:

    #!/bin/bash
    #SBATCH --account=aip-guzdial
    #SBATCH --job-name=ptb_hypothesis
    #SBATCH --time=00:10:00
    #SBATCH --cpus-per-task=1
    #SBATCH --mem=4G
    #SBATCH --output=/scratch/arghasre/olson/hypothesis-%j.out
    #SBATCH --error=/scratch/arghasre/olson/hypothesis-%j.err

    module load StdEnv/2023 python/3.11 scipy-stack/2025a
    cd /scratch/arghasre/olson
    python input_output_hypothesis.py --npz processed_with_val/ptb_nptb_preprocessed.npz

Usage
-----
    python input_output_hypothesis.py                    # train fold, GA in days
    python input_output_hypothesis.py --rows all         # descriptive, whole cohort
    python input_output_hypothesis.py --binary-test permutation --permutations 20000
    python input_output_hypothesis.py --target preterm   # outcome as a rate, not days
    python input_output_hypothesis.py --fdr by           # dependence-agnostic q
"""

import argparse
import json
import math
import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")          # no display on a compute node; must precede pyplot
import matplotlib.pyplot as plt

from scipy import stats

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
    save,
)

# BH and the Fisher-z interval are shared with pca_analysis.py on purpose: the
# q-values printed here and the q-values printed there come from the same
# implementation, so the two tables can be read side by side without wondering
# whether a threshold means the same thing in both.
from pca_analysis import benjamini_hochberg, fisher_ci, short_name

COLOR_BINARY = "#D55E00"       # the difference-of-medians branch
COLOR_ORDINAL = "#0072B2"      # the Spearman branch
COLOR_WEAK = "#BBBBBB"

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

def gather_rows(d, which="train"):
    """
    Stack the folds asked for into (X, y_days, preterm, fold).

    Kept separate from visualize.gather() because this script wants the
    UNSCALED gestational age in days -- the effect is reported in days, and a
    median difference in min-max units would be uninterpretable.
    """
    names = {"train": ["train"], "val": ["val"], "test": ["test"],
             "train+val": ["train", "val"],
             "all": ["train", "val", "test"]}[which]

    Xs, ys, pts, folds = [], [], [], []
    for name in names:
        X = np.asarray(d[f"X_{name}"], dtype=float)
        if len(X) == 0:
            continue
        Xs.append(X)
        ys.append(np.asarray(d[f"y_{name}_days"], dtype=float))
        pts.append(np.asarray(d[f"preterm_{name}"], dtype=int))
        folds.append(np.array([name] * len(X)))
    if not Xs:
        raise ValueError(f"--rows {which} selected no rows.")
    return (np.vstack(Xs), np.concatenate(ys), np.concatenate(pts),
            np.concatenate(folds))


def load_from_npz(path):
    """Rebuild the folds from a saved data_preprocess.py run."""
    z = np.load(path, allow_pickle=True)
    d = {"feature_names": z["feature_names"].tolist()}
    for name in ("train", "val", "test"):
        d[f"X_{name}"] = z[f"X_{name}"]
        d[f"y_{name}_days"] = z[f"y_{name}_days"]
        d[f"preterm_{name}"] = z[f"preterm_{name}"]
    return d


def original_codes(X, scaler):
    """
    Undo the min-max scaling so levels print as the codes people answered
    (0/1/2, or 1-5 for education and income) instead of 0.0/0.5/1.0.

    Purely cosmetic: every statistic below is either rank-based or computed
    within groups defined by the feature, so all of them are invariant to a
    monotone rescaling of x.  Returns (X_display, True) when the scaler was
    available and inverted cleanly, otherwise (X, False) and the report says
    the levels are in scaled units.
    """
    if scaler is None:
        return X, False
    try:
        X_orig = scaler.inverse_transform(X)
    except Exception:
        return X, False
    rounded = np.rint(X_orig)
    if np.max(np.abs(X_orig - rounded)) < 1e-6:
        return rounded, True
    return X_orig, True


def find_feature_scaler(npz_path):
    """
    data_preprocess.save_outputs() writes feature_scaler.pkl beside the npz.
    Load it if it is there; its absence costs nothing but readable level labels.
    """
    if not npz_path:
        return None
    candidate = os.path.join(os.path.dirname(os.path.abspath(npz_path)),
                             "feature_scaler.pkl")
    if not os.path.exists(candidate):
        return None
    try:
        import joblib
        return joblib.load(candidate)
    except Exception:
        return None


# --------------------------------------------------------------------------
# Feature typing -- which branch an item takes
# --------------------------------------------------------------------------

def classify_feature(x, name, categorical=(), force_binary=(), force_ordinal=()):
    """
    Decide which of the three branches an item belongs in.

    The default rule is the obvious one and is right for this questionnaire:
    two observed levels means there is nothing to order, so it is binary;
    three or more integer codes on a scale that runs from "never" to "often"
    carry an ordering, so they are ordinal.  Everything is overridable by name,
    because whether an item's levels are ordered is a fact about the
    questionnaire, not about the data, and only the person holding the
    codebook knows it.
    """
    n_levels = len(np.unique(x))
    if name in force_binary:
        return "binary"
    if name in force_ordinal:
        return "ordinal"
    if name in categorical:
        return "categorical"
    if n_levels < 2:
        return "constant"
    if n_levels == 2:
        return "binary"
    return "ordinal"


# --------------------------------------------------------------------------
# Effect sizes and their intervals
# --------------------------------------------------------------------------

def hodges_lehmann(a, b):
    """
    Median of every pairwise difference a_i - b_j.

    The location shift Mann-Whitney is consistent for, and a more stable
    estimate of "how far apart are these groups" than the difference of two
    sample medians, each of which is one order statistic and can jump by a
    whole day when one patient changes.
    """
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    return float(np.median(np.subtract.outer(a, b).ravel()))


def hodges_lehmann_ci(a, b, alpha=0.05):
    """
    Distribution-free (Moses) interval for the Hodges-Lehmann shift.

    Built from the order statistics of the pairwise differences at the
    Mann-Whitney null quantile, so it inverts the same test that produces the
    p-value: the interval excludes 0 exactly when the normal-approximation MWU
    rejects.  Nothing is assumed about the shape of either distribution --
    only that the difference is a shift.
    """
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return (float("nan"), float("nan"))
    diffs = np.sort(np.subtract.outer(a, b).ravel())
    n = n1 * n2
    z = stats.norm.ppf(1 - alpha / 2)
    k = n / 2 - z * math.sqrt(n1 * n2 * (n1 + n2 + 1) / 12.0)
    k = int(math.floor(k))
    if k < 0:
        # Too few pairs for the interval to say anything: report the full range.
        return (float(diffs[0]), float(diffs[-1]))
    lo = diffs[k]
    hi = diffs[n - 1 - k]
    return (float(lo), float(hi))


def rank_biserial(a, b):
    """
    2 * P(a > b) - 1, on [-1, 1], computed from the Mann-Whitney statistic.

    A scale-free companion to the difference in days: it says how often a
    patient from one group out-ranks a patient from the other, which is
    comparable across items in a way that "days" is not when the groups are
    tiny.  0 means the two groups are perfectly interleaved.
    """
    n1, n2 = len(a), len(b)
    if n1 == 0 or n2 == 0:
        return float("nan")
    u = stats.mannwhitneyu(a, b, alternative="two-sided").statistic
    return float(2.0 * u / (n1 * n2) - 1.0)


def bootstrap_ci_two_sample(a, b, stat=np.median, alpha=0.05, n_boot=2000, rng=None):
    """
    Percentile interval for a difference between two groups, resampling WITHIN
    each group so the group sizes stay what they were.

    `stat` is whatever summary the effect uses -- the median for a continuous
    outcome, the mean (i.e. a rate) for a 0/1 one -- so the interval always
    belongs to the statistic actually reported, unlike the Hodges-Lehmann
    interval beside it, which belongs to the shift.  The price for the median
    is coarseness when a group is small: with 6 patients the resampled median
    can only take a handful of values and the interval looks blocky.  That
    blockiness is information -- it is what a sample of 6 can support.
    """
    if len(a) < 2 or len(b) < 2 or n_boot <= 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng() if rng is None else rng
    ia = rng.integers(0, len(a), size=(n_boot, len(a)))
    ib = rng.integers(0, len(b), size=(n_boot, len(b)))
    diffs = stat(a[ia], axis=1) - stat(b[ib], axis=1)
    return (float(np.percentile(diffs, 100 * alpha / 2)),
            float(np.percentile(diffs, 100 * (1 - alpha / 2))))


# --------------------------------------------------------------------------
# How small a p-value the design could possibly produce
# --------------------------------------------------------------------------

def p_floor(x):
    """
    The smallest two-sided p a label-permutation test on this item could ever
    return, however extreme the outcome happens to be.

    A permutation test can only distinguish as many arrangements as the item's
    tie structure allows: n! / prod(count_j!) of them.  The most extreme
    arrangement carries probability 1 / that count in each tail, so no p-value
    below 2 / count is reachable.  For an item endorsed by 2 of 108 patients
    that floor is about 0.0003 -- reachable -- but for one endorsed by a single
    patient it is 1/54, which no correction for 23 tests will survive.

    Exact, costs nothing, and answers "is this item even testable at this n"
    before any data is looked at.  Reported for every item, not just binary
    ones, since the same counting argument applies to any tie pattern.
    """
    x = np.asarray(x)
    n = len(x)
    _, counts = np.unique(x, return_counts=True)
    if len(counts) < 2:
        return 1.0
    log_arrangements = math.lgamma(n + 1) - sum(math.lgamma(c + 1) for c in counts)
    return float(min(1.0, 2.0 * math.exp(-log_arrangements)))


# --------------------------------------------------------------------------
# Permutation p-values (used when the analytic test is not the statistic asked)
# --------------------------------------------------------------------------

def permutation_p(stat_fn, x, y, n_perm=10000, rng=None):
    """
    Two-sided p for any statistic, by shuffling the OUTCOME against the item.

    Shuffling y breaks the item-outcome link while leaving the item's tie
    structure and both marginal distributions exactly as they are, which is
    what makes this valid where a normal approximation is shaky: tiny groups,
    heavy ties, a statistic (the difference of medians) with no tidy null.

    The +1 in numerator and denominator counts the observed arrangement, which
    keeps the p-value from ever being 0 and keeps it valid as an exact test.
    """
    rng = np.random.default_rng() if rng is None else rng
    observed = stat_fn(x, y)
    if not np.isfinite(observed):
        return float("nan"), observed
    y = np.asarray(y, dtype=float)
    hits = 0
    for _ in range(n_perm):
        s = stat_fn(x, rng.permutation(y))
        if np.isfinite(s) and abs(s) >= abs(observed) - 1e-12:
            hits += 1
    return float((hits + 1) / (n_perm + 1)), observed


def _group_diff_stat(summary):
    """
    Build the two-group statistic the permutation route shuffles against.

    `summary` is np.median for a continuous outcome and np.mean for a 0/1 one,
    which is the same substitution the effect column makes -- the permutation
    p then belongs to exactly the number in the table.
    """
    def stat(x, y):
        levels = np.unique(x)
        if len(levels) != 2:
            return float("nan")
        return float(summary(y[x == levels[1]]) - summary(y[x == levels[0]]))
    return stat


def _max_pairwise_gap(summary):
    """Widest gap between any two group summaries, for a k-level categorical."""
    def stat(x, y):
        levels = np.unique(x)
        vals = [summary(y[x == lv]) for lv in levels]
        return float(max(vals) - min(vals))
    return stat


def _spearman_stat(x, y):
    rho, _ = stats.spearmanr(x, y)
    return float(rho)


# --------------------------------------------------------------------------
# One item, one test
# --------------------------------------------------------------------------

def test_binary(x, y, alpha, binary_test, n_perm, n_boot, rng, binary_outcome=False):
    """
    Two groups, one outcome: how far apart are they, and could that be chance?

    The effect is the difference of medians in the target's own units, high
    group minus low group, so a negative number on a "did this happen to you"
    item means endorsing it goes with an earlier delivery.

    With a 0/1 outcome (`--target preterm`) a median is either 0 or 1 and the
    difference of two of them can only be -1, 0 or +1, which would be a
    useless statistic.  The summary switches to the group MEAN -- that is, the
    preterm rate -- and the default test switches to Fisher's exact, which is
    the right test for the resulting 2x2 and needs no large-sample
    approximation on groups this small.  The reported "median" columns then
    hold rates, and the unit column says so.
    """
    summary = np.mean if binary_outcome else np.median
    unit = "rate" if binary_outcome else "days"
    word = "rate" if binary_outcome else "median"

    levels = np.unique(x)
    lo_val, hi_val = float(levels[0]), float(levels[1])
    b = y[x == levels[0]]          # the baseline / "no" group
    a = y[x == levels[1]]          # the endorsing group

    effect = float(summary(a) - summary(b))
    ci = bootstrap_ci_two_sample(a, b, stat=summary, alpha=alpha,
                                 n_boot=n_boot, rng=rng)

    if binary_test == "permutation":
        p, _ = permutation_p(_group_diff_stat(summary), x, y, n_perm=n_perm, rng=rng)
        stat_name, statistic = f"permuted {word} diff ({n_perm} shuffles)", effect
    elif binary_outcome and binary_test != "mood":
        # 2x2 of item level against outcome; exact, so tiny cells are fine.
        table = [[int(np.sum(a > 0.5)), int(np.sum(a <= 0.5))],
                 [int(np.sum(b > 0.5)), int(np.sum(b <= 0.5))]]
        odds, p = stats.fisher_exact(table)
        statistic, stat_name = float(odds), "Fisher exact (odds ratio)"
    elif binary_test == "mood":
        try:
            statistic, p, _, _ = stats.median_test(a, b)
            stat_name = "Mood median chi2"
        except ValueError:
            # Raised when every value falls on one side of the grand median,
            # which happens with a tiny group and heavy ties.
            statistic, p, stat_name = float("nan"), float("nan"), "Mood median chi2 (undefined)"
    else:
        res = stats.mannwhitneyu(a, b, alternative="two-sided")
        statistic, p = float(res.statistic), float(res.pvalue)
        stat_name = "Mann-Whitney U"

    hl = hodges_lehmann(a, b)
    hl_ci = hodges_lehmann_ci(a, b, alpha=alpha)
    return {
        "type": "binary",
        "effect": effect,
        "effect_unit": unit,
        "effect_desc": f"{word}(y | {hi_val:g}) - {word}(y | {lo_val:g})",
        "ci_low": ci[0], "ci_high": ci[1],
        "stat_name": stat_name, "statistic": float(statistic), "p": float(p),
        "median_high": float(summary(a)), "median_low": float(summary(b)),
        "n_high": int(len(a)), "n_low": int(len(b)),
        "hl_shift": hl, "hl_ci_low": hl_ci[0], "hl_ci_high": hl_ci[1],
        "rank_biserial": rank_biserial(a, b),
        "rho": float("nan"), "rho_ci_low": float("nan"), "rho_ci_high": float("nan"),
    }


def test_categorical(x, y, alpha, n_perm, rng, use_permutation=False,
                     binary_outcome=False):
    """
    Three or more UNORDERED groups: the widest gap between any two medians,
    tested with Kruskal-Wallis.

    Kruskal-Wallis asks whether the groups differ at all, so the p belongs to
    that omnibus question while the effect names the two groups furthest apart.
    Reporting the widest gap is optimistic by construction -- it is a maximum
    over pairs, selected after seeing the data -- so treat it as a description
    of the spread, not as an estimate of any one contrast.

    With a 0/1 outcome the summary becomes the group rate, as in `test_binary`.
    """
    summary = np.mean if binary_outcome else np.median
    unit = "rate" if binary_outcome else "days"
    word = "rate" if binary_outcome else "median"

    levels = np.unique(x)
    groups = [y[x == lv] for lv in levels]
    meds = np.array([summary(g) for g in groups])
    hi_i, lo_i = int(np.argmax(meds)), int(np.argmin(meds))
    effect = float(meds[hi_i] - meds[lo_i])

    if use_permutation:
        p, _ = permutation_p(_max_pairwise_gap(summary), x, y, n_perm=n_perm, rng=rng)
        statistic, stat_name = effect, f"permuted max {word} gap ({n_perm} shuffles)"
    else:
        try:
            res = stats.kruskal(*groups)
            statistic, p, stat_name = float(res.statistic), float(res.pvalue), "Kruskal-Wallis H"
        except ValueError:
            statistic, p, stat_name = float("nan"), float("nan"), "Kruskal-Wallis (undefined)"

    return {
        "type": "categorical",
        "effect": effect,
        "effect_unit": unit,
        "effect_desc": f"{word}(y | {levels[hi_i]:g}) - {word}(y | {levels[lo_i]:g}), widest pair",
        "ci_low": float("nan"), "ci_high": float("nan"),
        "stat_name": stat_name, "statistic": float(statistic), "p": float(p),
        "median_high": float(meds[hi_i]), "median_low": float(meds[lo_i]),
        "n_high": int(np.sum(x == levels[hi_i])), "n_low": int(np.sum(x == levels[lo_i])),
        "hl_shift": float("nan"), "hl_ci_low": float("nan"), "hl_ci_high": float("nan"),
        "rank_biserial": float("nan"),
        "rho": float("nan"), "rho_ci_low": float("nan"), "rho_ci_high": float("nan"),
    }


def test_ordinal(x, y, alpha, n_perm, rng, use_permutation=False):
    """
    An ordered item against the outcome: Spearman's rho.

    Rank-based, so the 0/1/2 versus 1-5 scale mismatch across items does not
    matter and a few very early deliveries cannot dominate.  Its weakness here
    is ties: an item answered 0 by most of the cohort has few distinct ranks,
    which shrinks rho towards 0 whatever the underlying relationship.  That is
    why the table also carries the binarised view of every ordinal item -- if
    an item is really a rare-endorsement item wearing three levels, the
    binarised row is the one that will show it.
    """
    rho, p = stats.spearmanr(x, y)
    rho, p = float(rho), float(p)
    if use_permutation:
        p, _ = permutation_p(_spearman_stat, x, y, n_perm=n_perm, rng=rng)
        stat_name = f"permuted Spearman rho ({n_perm} shuffles)"
    else:
        stat_name = "Spearman rho (t approximation)"
    lo, hi = fisher_ci(rho, len(x), "spearman", alpha)
    return {
        "type": "ordinal",
        "effect": rho,
        "effect_unit": "rho",
        "effect_desc": "Spearman rho(item, target)",
        "ci_low": lo, "ci_high": hi,
        "stat_name": stat_name, "statistic": rho, "p": p,
        "median_high": float("nan"), "median_low": float("nan"),
        "n_high": 0, "n_low": 0,
        "hl_shift": float("nan"), "hl_ci_low": float("nan"), "hl_ci_high": float("nan"),
        "rank_biserial": float("nan"),
        "rho": rho, "rho_ci_low": lo, "rho_ci_high": hi,
    }


def binarised_view(x, y, alpha, n_boot, rng, binary_outcome=False):
    """
    Every item collapsed to endorsed / not, whatever its scale.

    Two reasons it earns its place beside the primary test.  It puts all 23
    items on ONE scale -- days -- so the forest plot can show them together and
    a rho of 0.2 can be weighed against a shift of 9 days.  And for an ordinal
    item that is really "almost everyone said 0", it is the more faithful
    summary of what the data can support.

    Secondary by construction: it is not the test the item's scale calls for,
    and its p-value is NOT part of the corrected family -- correcting 46 tests
    when 23 questions were asked would be answering a different question.
    """
    summary = np.mean if binary_outcome else np.median
    base = x.min()
    a = y[x > base]
    b = y[x <= base]
    if len(a) < 1 or len(b) < 1:
        return {"effect_days_binarised": float("nan"), "p_binarised": float("nan"),
                "ci_low_days": float("nan"), "ci_high_days": float("nan")}
    effect = float(summary(a) - summary(b))
    lo, hi = bootstrap_ci_two_sample(a, b, stat=summary, alpha=alpha,
                                     n_boot=n_boot, rng=rng)
    p = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
    return {"effect_days_binarised": effect, "p_binarised": p,
            "ci_low_days": lo, "ci_high_days": hi}


# --------------------------------------------------------------------------
# Driver: all 23 items, then the correction
# --------------------------------------------------------------------------

def benjamini_yekutieli(pvals):
    """
    BH inflated by the harmonic number, valid under ANY dependence.

    BH assumes independence or positive regression dependence.  These items
    overlap in content and are positively correlated, which is the regime BH
    covers, but if that is a bridge too far this is the cost of not assuming
    it: q values multiplied by sum(1/i) over the m tests -- about 3.6 for
    m = 23, so roughly a 3.6x price in power.
    """
    p = np.asarray(pvals, dtype=float)
    m = int(np.isfinite(p).sum())
    if m == 0:
        return np.full(p.shape, np.nan)
    c_m = float(np.sum(1.0 / np.arange(1, m + 1)))
    return np.minimum(benjamini_hochberg(p) * c_m, 1.0)


def analyse(X, y, feature_names, X_display, args, rng):
    """
    One row per item: type it, test it, size it, count it -- then correct the
    whole family of p-values together at the end, which is the only point at
    which the items stop being independent of each other.
    """
    binary_outcome = args.target == "preterm"
    rows = []
    for k, name in enumerate(feature_names):
        x = X[:, k]
        xd = X_display[:, k]
        ftype = classify_feature(x, name, categorical=set(args.categorical),
                                 force_binary=set(args.force_binary),
                                 force_ordinal=set(args.force_ordinal))
        levels, counts = np.unique(xd, return_counts=True)
        base = x.min()
        n_endorsed = int(np.sum(x > base))
        n_baseline = int(np.sum(x <= base))

        row = {
            "feature": name,
            "feature_index": k,
            "n": int(len(x)),
            "n_levels": int(len(levels)),
            "levels": [float(v) for v in levels],
            "level_counts": [int(c) for c in counts],
            "n_endorsed": n_endorsed,
            "n_baseline": n_baseline,
            "min_group_n": int(min(n_endorsed, n_baseline)),
            "p_floor": p_floor(x),
        }

        if ftype == "constant":
            row.update({
                "type": "constant", "effect": float("nan"), "effect_unit": "-",
                "effect_desc": "every patient gave the same answer",
                "ci_low": float("nan"), "ci_high": float("nan"),
                "stat_name": "not testable", "statistic": float("nan"),
                "p": float("nan"),
                "median_high": float("nan"), "median_low": float("nan"),
                "n_high": 0, "n_low": 0,
                "hl_shift": float("nan"), "hl_ci_low": float("nan"),
                "hl_ci_high": float("nan"), "rank_biserial": float("nan"),
                "rho": float("nan"), "rho_ci_low": float("nan"),
                "rho_ci_high": float("nan"),
            })
        elif ftype == "binary":
            row.update(test_binary(x, y, args.alpha, args.binary_test,
                                   args.permutations, args.n_boot, rng,
                                   binary_outcome=binary_outcome))
        elif ftype == "categorical":
            row.update(test_categorical(x, y, args.alpha, args.permutations, rng,
                                        use_permutation=args.permutations > 0,
                                        binary_outcome=binary_outcome))
        else:
            row.update(test_ordinal(x, y, args.alpha, args.permutations, rng,
                                    use_permutation=args.permutations > 0))

        row.update(binarised_view(x, y, args.alpha, args.n_boot, rng,
                                  binary_outcome=binary_outcome))
        # An item whose smallest possible p is above alpha did not fail to
        # reach significance -- it was never able to.
        row["testable"] = bool(np.isfinite(row["p"]) and row["p_floor"] <= args.alpha)
        row["underpowered"] = bool(row["min_group_n"] < args.min_group_n)
        rows.append(row)

    # The 23 tests become a family here and nowhere else.
    correct = benjamini_yekutieli if args.fdr == "by" else benjamini_hochberg
    q = correct([r["p"] for r in rows])
    for r, qv in zip(rows, q):
        r["q"] = float(qv) if np.isfinite(qv) else float("nan")
        r["significant"] = bool(np.isfinite(qv) and qv < args.alpha)
    return rows


def rank_rows(rows, by="q"):
    """Most interesting first: smallest q, breaking ties on the larger effect."""
    def key(r):
        q = r["q"] if np.isfinite(r["q"]) else 2.0
        e = abs(r["effect"]) if np.isfinite(r["effect"]) else -1.0
        if by == "effect":
            return (-e, q)
        if by == "feature":
            return (r["feature"], 0)
        return (q, -e)
    return sorted(rows, key=key)


# --------------------------------------------------------------------------
# Panels
# --------------------------------------------------------------------------

def _common_effect(r):
    """
    The item's effect on the one scale every item shares -- the outcome's own
    units, binarised where the primary test was Spearman.

    A rho and a shift in days are different quantities, so any figure that puts
    all 23 items on one axis has to pick one of them; this picks the outcome
    scale, and the panels say so, because "9 days earlier" is the sentence a
    clinician can check and "rho = 0.19" is not.
    """
    if r["type"] in ("binary", "categorical") and np.isfinite(r["effect"]):
        return r["effect"], r["ci_low"], r["ci_high"]
    return (r["effect_days_binarised"], r["ci_low_days"], r["ci_high_days"])


def _pad_for_labels(ax, frac=0.26):
    """
    Widen the axis so the n= annotations at the right edge are inside it.

    matplotlib does not autoscale to text, so a label placed at the current
    right limit is drawn half outside the axes and clipped.  Returns the x the
    labels should sit at.
    """
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi + frac * (hi - lo))
    return hi + 0.02 * (hi - lo)


def panel_forest_days(ax, rows, alpha=0.05, order_by="q", unit="days"):
    """
    Every item's effect on the outcome scale, with its 95% interval.

    That scale is the only one all 23 items share, so ordinal items appear here
    through their binarised view (endorsed vs not) -- flagged in the legend,
    because for those the point and the interval come from a different summary
    than the q-value that colours them.  Grey means the item did not survive
    the correction; a hollow marker means the smaller group was below the size
    floor, i.e. the position of that point is a couple of patients wide.
    """
    rows = [r for r in rank_rows(rows, order_by)
            if np.isfinite(_common_effect(r)[0])][::-1]
    if not rows:
        ax.text(0.5, 0.5, f"no item has a computable effect in {unit}",
                ha="center", va="center")
        return
    y = np.arange(len(rows))
    for yi, r in zip(y, rows):
        eff, lo, hi = _common_effect(r)
        colour = (COLOR_BINARY if r["type"] in ("binary", "categorical")
                  else COLOR_ORDINAL)
        if not r["significant"]:
            colour = COLOR_WEAK
        if np.isfinite(lo) and np.isfinite(hi):
            ax.plot([lo, hi], [yi, yi], color=colour, lw=2,
                    solid_capstyle="round", zorder=2)
        ax.plot(eff, yi, marker="o", ms=7,
                color="white" if r["underpowered"] else colour,
                markeredgecolor=colour, markeredgewidth=1.6, zorder=3)

    ax.axvline(0, color="#333333", lw=1)
    ax.set_yticks(y)
    ax.set_ylim(-0.8, len(rows) - 0.2)
    ax.set_yticklabels([short_name(r["feature"], 30) for r in rows], fontsize=8)
    ax.set_xlabel(f"difference in the group summary  ({unit}, endorsing − baseline)")
    ax.set_title(f"Effect of each item on the outcome, in {unit}\n"
                 f"(ordinal items shown through their binarised view)")

    # n on the right-hand edge: the number that decides how much of this to believe.
    label_x = _pad_for_labels(ax)
    for yi, r in zip(y, rows):
        ax.text(label_x, yi, f"n={r['n_endorsed']}", va="center", fontsize=7,
                color="#666666")

    handles = [plt.Line2D([], [], marker="o", ls="", color=COLOR_BINARY,
                          label="binary / categorical item"),
               plt.Line2D([], [], marker="o", ls="", color=COLOR_ORDINAL,
                          label="ordinal item (binarised for this axis)"),
               plt.Line2D([], [], marker="o", ls="", color=COLOR_WEAK,
                          label=f"q ≥ {alpha}"),
               plt.Line2D([], [], marker="o", ls="", mfc="white", mec="#333333",
                          mew=1.6, color="none",
                          label="smaller group below the size floor")]
    ax.legend(handles=handles, loc="lower right", fontsize=7.5)


def panel_forest_rho(ax, rows, alpha=0.05):
    """
    The ordinal branch on its own scale: Spearman rho with a Fisher-z interval.

    Deliberately a separate axis from the forest beside it.  Merging the two
    would put a correlation and a shift in days on one line and invite exactly
    the comparison that is not valid.
    """
    rows = [r for r in rank_rows(rows, "q")
            if r["type"] == "ordinal" and np.isfinite(r["effect"])][::-1]
    if not rows:
        ax.text(0.5, 0.5, "no ordinal items on these rows", ha="center", va="center")
        return
    y = np.arange(len(rows))
    for yi, r in zip(y, rows):
        colour = COLOR_ORDINAL if r["significant"] else COLOR_WEAK
        if np.isfinite(r["ci_low"]) and np.isfinite(r["ci_high"]):
            ax.plot([r["ci_low"], r["ci_high"]], [yi, yi], color=colour, lw=2,
                    solid_capstyle="round", zorder=2)
        ax.plot(r["effect"], yi, marker="o", ms=7,
                color="white" if r["underpowered"] else colour,
                markeredgecolor=colour, markeredgewidth=1.6, zorder=3)
    ax.axvline(0, color="#333333", lw=1)
    ax.set_yticks(y)
    ax.set_ylim(-0.8, len(rows) - 0.2)
    ax.set_yticklabels([short_name(r["feature"], 30) for r in rows], fontsize=8)
    ax.set_xlim(-1.02, 1.02)
    ax.set_xlabel("Spearman rho (item, outcome)")
    ax.set_title("Ordinal items: does the outcome move monotonically\n"
                 "as the answer rises?")
    label_x = _pad_for_labels(ax)
    for yi, r in zip(y, rows):
        ax.text(label_x, yi, f"n={r['n_endorsed']}", va="center", fontsize=7,
                color="#666666")


def panel_volcano(ax, rows, alpha=0.05, label_top=8, unit="days"):
    """
    Effect against evidence, with sample size as the third dimension.

    Height is -log10(q), so anything above the dashed line survived the
    correction for the whole family.  Marker AREA is the smaller of the two
    groups, so a large circle high up is a finding and a pinprick high up is a
    finding resting on a handful of patients.  Crosses mark items whose
    p-value could never have cleared alpha given their tie structure: for
    those, a low position means the test had nothing to work with, not that
    the item is inert.
    """
    pts = [r for r in rows if np.isfinite(r["q"]) and np.isfinite(_common_effect(r)[0])]
    if not pts:
        ax.text(0.5, 0.5, "nothing testable", ha="center", va="center")
        return
    xs = np.array([_common_effect(r)[0] for r in pts])
    ys = np.array([-np.log10(max(r["q"], 1e-12)) for r in pts])
    sizes = np.array([max(r["min_group_n"], 1) for r in pts], dtype=float) * 6.0
    ok = np.array([r["testable"] for r in pts], dtype=bool)
    sig = np.array([r["significant"] for r in pts], dtype=bool)

    # Points first: the reference line's label is positioned from the data
    # limits, which do not exist until something has been drawn.
    ax.scatter(xs[ok & ~sig], ys[ok & ~sig], s=sizes[ok & ~sig], color=COLOR_WEAK,
               edgecolor="none", label=f"q ≥ {alpha}")
    ax.scatter(xs[ok & sig], ys[ok & sig], s=sizes[ok & sig], color=COLOR_ACCENT,
               edgecolor="black", linewidth=0.4, label=f"q < {alpha}")
    if np.any(~ok):
        ax.scatter(xs[~ok], ys[~ok], s=60, marker="x", color="#B00020",
                   label="could never reach significance (p_floor > α)")

    ax.axvline(0, color="#333333", lw=1)
    ax.axhline(-np.log10(alpha), ls="--", lw=1, color="#999999")
    ax.text(ax.get_xlim()[0], -np.log10(alpha), f" q = {alpha}", fontsize=7.5,
            color="#777777", va="bottom")

    for j in np.argsort(ys)[::-1][:label_top]:
        ax.annotate(f"{short_name(pts[j]['feature'], 22)} (n={pts[j]['n_endorsed']})",
                    (xs[j], ys[j]), textcoords="offset points", xytext=(6, 4),
                    fontsize=7, color="#333333")

    ax.set_xlabel(f"effect on the group summary  ({unit})")
    ax.set_ylabel("evidence:  −log10(q)")
    ax.set_title("Effect, evidence and sample size in one picture\n"
                 "(marker area = size of the smaller group)")
    ax.legend(loc="upper left", fontsize=7.5)


def panel_effect_vs_n(ax, rows, alpha=0.05, label_top=8, min_group_n=10, unit="days"):
    """
    The trap the whole table is arranged to make visible.

    An item endorsed by six patients can show a twenty-day difference in
    medians without anything being there -- with groups that small the
    statistic is one or two patients wide.  Plotting |effect| against the size
    of the smaller group puts those items in the top-left, where they are easy
    to see and hard to quote by accident.
    """
    pts = [r for r in rows if np.isfinite(_common_effect(r)[0])]
    if not pts:
        ax.text(0.5, 0.5, "nothing to plot", ha="center", va="center")
        return
    xs = np.array([max(r["min_group_n"], 0.6) for r in pts], dtype=float)
    ys = np.array([abs(_common_effect(r)[0]) for r in pts])
    sig = np.array([r["significant"] for r in pts], dtype=bool)

    ax.scatter(xs[~sig], ys[~sig], s=44, color=COLOR_WEAK, edgecolor="none",
               label=f"q ≥ {alpha}")
    ax.scatter(xs[sig], ys[sig], s=54, color=COLOR_ACCENT, edgecolor="black",
               linewidth=0.4, label=f"q < {alpha}")

    ax.axvspan(0.5, min_group_n, color="#B00020", alpha=0.06)
    ax.text(0.62, ax.get_ylim()[1], f" fewer than {min_group_n} in the smaller group",
            fontsize=7, color="#B00020", va="top")

    # Rank the labels by effect per unit of sqrt(n): the corner where a large
    # effect is being carried by very few patients.
    for j in np.argsort(ys / np.sqrt(xs))[::-1][:label_top]:
        ax.annotate(short_name(pts[j]["feature"], 20), (xs[j], ys[j]),
                    textcoords="offset points", xytext=(6, 3), fontsize=7,
                    color="#333333")

    ax.set_xscale("log")
    ax.set_xlabel("patients in the smaller group  (log scale)")
    ax.set_ylabel(f"|effect|  ({unit})")
    ax.set_title("Large effects on small groups are cheap")
    ax.legend(loc="upper right", fontsize=8)


def panel_target_by_level(ax, row, x_display, y, preterm, seed=0,
                          unit="days", show_threshold=True):
    """
    The distribution behind one line of the table.

    A box per answer level with the patients jittered over it, coloured by
    outcome, and the 37-week line drawn across.  This is where a "significant"
    item either looks like a shift of the whole distribution or looks like
    three early deliveries, and no summary statistic can make that call for
    you.  The n under each level is there because the box for a level with
    four patients means very little.
    """
    rng = np.random.default_rng(seed)
    levels = np.unique(x_display)
    groups = [y[x_display == lv] for lv in levels]
    ax.boxplot(groups, positions=np.arange(len(levels)), widths=0.55,
               showfliers=False,
               medianprops=dict(color="#222222", lw=1.6),
               boxprops=dict(color="#666666"),
               whiskerprops=dict(color="#666666"),
               capprops=dict(color="#666666"))
    for pos, lv in enumerate(levels):
        for flag, colour in ((0, COLOR_TERM), (1, COLOR_PRETERM)):
            sel = (x_display == lv) & (preterm == flag)
            if not np.any(sel):
                continue
            ax.scatter(pos + rng.normal(0, 0.07, int(sel.sum())), y[sel],
                       s=18, color=colour, alpha=0.75, edgecolor="none", zorder=3)
    if show_threshold:
        ax.axhline(PRETERM_THRESHOLD_DAYS, color=COLOR_ACCENT, lw=1.2, ls="--")
        ax.text(len(levels) - 0.5, PRETERM_THRESHOLD_DAYS, " 37 weeks", fontsize=7,
                color=COLOR_ACCENT, va="bottom", ha="right")

    ax.set_xticks(np.arange(len(levels)))
    ax.set_xticklabels([f"{lv:g}\nn={int(np.sum(x_display == lv))}" for lv in levels],
                       fontsize=8)
    ax.set_xlabel("answer")
    ax.set_ylabel(f"outcome ({unit})")
    eff = (f"{row['effect']:+.1f} {unit}" if row["effect_unit"] != "rho"
           else f"rho {row['effect']:+.2f}")
    ax.set_title(f"{short_name(row['feature'], 28)}\n"
                 f"{eff}   p={row['p']:.3g}   q={row['q']:.3g}", fontsize=9)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def figure_forest_days(rows, outdir, note, alpha, unit="days", stem="hypo"):
    fig, ax = plt.subplots(figsize=(10, 0.36 * len(rows) + 3))
    panel_forest_days(ax, rows, alpha=alpha, unit=unit)
    fig.tight_layout()
    caption(fig, note)
    return save(fig, outdir, f"{stem}_forest_days.png")


def figure_forest_rho(rows, outdir, note, alpha, stem="hypo"):
    n = max(1, sum(1 for r in rows if r["type"] == "ordinal"))
    fig, ax = plt.subplots(figsize=(9, 0.36 * n + 3))
    panel_forest_rho(ax, rows, alpha=alpha)
    fig.tight_layout()
    caption(fig, note)
    return save(fig, outdir, f"{stem}_forest_rho.png")


def figure_volcano(rows, outdir, note, alpha, unit="days", stem="hypo"):
    fig, ax = plt.subplots(figsize=(9, 7.5))
    panel_volcano(ax, rows, alpha=alpha, unit=unit)
    fig.tight_layout()
    caption(fig, note)
    return save(fig, outdir, f"{stem}_volcano.png")


def figure_target_by_level(rows, X_display, y, preterm, outdir, note, top_n=6,
                           seed=DEFAULT_SEED, unit="days", show_threshold=True,
                           stem="hypo"):
    picked = [r for r in rank_rows(rows, "q") if r["type"] != "constant"][:top_n]
    if not picked:
        return None
    ncols = min(3, len(picked))
    nrows = int(np.ceil(len(picked) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 4.2 * nrows),
                             squeeze=False)
    for ax, r in zip(axes.ravel(), picked):
        panel_target_by_level(ax, r, X_display[:, r["feature_index"]], y, preterm,
                              seed=seed, unit=unit, show_threshold=show_threshold)
    for ax in axes.ravel()[len(picked):]:
        ax.axis("off")
    handles = [plt.Line2D([], [], marker="o", ls="", color=COLOR_TERM, label="term"),
               plt.Line2D([], [], marker="o", ls="", color=COLOR_PRETERM, label="preterm")]
    fig.legend(handles=handles, loc="upper right", fontsize=9, ncol=2)
    fig.suptitle(f"The distributions behind the leading {len(picked)} items", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    caption(fig, note)
    return save(fig, outdir, f"{stem}_target_by_level.png")


def figure_overview(rows, outdir, note, alpha, unit="days", min_group_n=10,
                    target_desc="", stem="hypo"):
    fig = plt.figure(figsize=(19, 13))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.32, wspace=0.28)
    panel_forest_days(fig.add_subplot(gs[0, 0]), rows, alpha=alpha, unit=unit)
    panel_forest_rho(fig.add_subplot(gs[0, 1]), rows, alpha=alpha)
    panel_volcano(fig.add_subplot(gs[1, 0]), rows, alpha=alpha, unit=unit)
    panel_effect_vs_n(fig.add_subplot(gs[1, 1]), rows, alpha=alpha,
                      min_group_n=min_group_n, unit=unit)
    fig.suptitle("One item at a time against the outcome: effect, evidence, "
                 "and how many patients it rests on"
                 + (f"\noutcome = {target_desc}" if target_desc else ""),
                 fontsize=13)
    caption(fig, note)
    return save(fig, outdir, f"{stem}_overview.png")


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

CSV_COLUMNS = [
    "feature", "type", "effect", "effect_unit", "p", "q", "n_endorsed",
    "n", "n_baseline", "min_group_n", "n_levels", "level_counts",
    "effect_desc", "ci_low", "ci_high",
    "stat_name", "statistic", "p_floor", "testable", "underpowered", "significant",
    "median_low", "median_high", "n_low", "n_high",
    "hl_shift", "hl_ci_low", "hl_ci_high", "rank_biserial",
    "rho", "rho_ci_low", "rho_ci_high",
    "effect_days_binarised", "p_binarised",
]


def _json_safe(obj):
    """NaN and Infinity are not JSON; turn them into null so the file parses."""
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


def save_tables(rows, outdir, setup, stem="hypo"):
    written = []
    csv_path = os.path.join(outdir, f"{stem}_feature_target_tests.csv")
    with open(csv_path, "w") as fh:
        fh.write(",".join(CSV_COLUMNS) + "\n")
        for r in rank_rows(rows, "q"):
            out = []
            for col in CSV_COLUMNS:
                v = r.get(col, "")
                if isinstance(v, bool):
                    out.append("true" if v else "false")
                elif isinstance(v, float):
                    out.append("" if not np.isfinite(v) else f"{v:.6g}")
                elif isinstance(v, (list, tuple)):
                    out.append('"' + "|".join(f"{q:g}" for q in v) + '"')
                elif v is None:
                    out.append("")
                else:
                    out.append(f'"{v}"' if "," in str(v) else str(v))
            fh.write(",".join(out) + "\n")
    written.append(csv_path)

    summary = {
        "setup": setup,
        "table": [
            {"feature": r["feature"], "type": r["type"], "effect": r["effect"],
             "effect_unit": r["effect_unit"], "p": r["p"], "q": r["q"],
             "n_endorsed": r["n_endorsed"], "min_group_n": r["min_group_n"],
             "p_floor": r["p_floor"], "testable": r["testable"],
             "significant": r["significant"]}
            for r in rank_rows(rows, "q")
        ],
        "n_significant": int(sum(1 for r in rows if r["significant"])),
        "not_testable": [r["feature"] for r in rows if not r["testable"]],
        "constant": [r["feature"] for r in rows if r["type"] == "constant"],
    }
    json_path = os.path.join(outdir, f"{stem}_summary.json")
    with open(json_path, "w") as fh:
        json.dump(_json_safe(summary), fh, indent=2, allow_nan=False)
    written.append(json_path)
    return written


# --------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------

def _fmt_effect(r):
    """
    One column, two kinds of number -- so the unit travels with the value and
    a reader can never mistake a rho for a shift in days.
    """
    if not np.isfinite(r["effect"]):
        return "n/a"
    if r["effect_unit"] == "days":
        return f"{r['effect']:+.1f} d"
    if r["effect_unit"] == "rate":
        return f"{r['effect']:+.3f} rate"
    return f"rho {r['effect']:+.3f}"


def _fmt_p(v):
    if not np.isfinite(v):
        return "n/a"
    return f"{v:.4f}" if v >= 1e-4 else f"{v:.1e}"


def format_report(rows, setup, alpha=0.05, top_n=None):
    L = []
    L.append("=== Item vs outcome: setup ===")
    L.append(f"  rows tested         : {setup['n_rows']} patients ({setup['rows']})"
             + ("   [training fold only -- the test fold is untouched]"
                if setup["rows"] == "train" else "   [NOT the training fold alone]"))
    L.append(f"  outcome             : {setup['target_desc']}")
    L.append(f"  items               : {setup['n_features']}")
    summary_word = "RATES" if setup["target"] == "preterm" else "MEDIANS"
    L.append(f"  binary/categorical  : difference of group {summary_word}, "
             f"tested with {setup['binary_test']}")
    L.append(f"  ordinal             : Spearman rho, {setup['ordinal_test']}")
    L.append(f"  multiplicity        : {setup['fdr_name']} across the family of "
             f"{setup['n_tested']} testable items, alpha={alpha}")
    L.append(f"  intervals           : 95% -- bootstrap percentile for group differences, "
             f"Fisher-z (Bonett-Wright) for rho")
    L.append(f"  item levels shown in: {'original questionnaire codes' if setup['codes_ok'] else 'min-max scaled units (feature_scaler.pkl not found)'}")
    if setup["excluded"]:
        L.append(f"  EXCLUDED from the family: {len(setup['excluded'])} constant item(s) -- "
                 + ", ".join(setup["excluded"]))

    L.append("")
    L.append("=== The test ===")
    L.append(f"  {'Feature':<38}{'Effect':>12}{'p':>10}{'q':>10}{'n_endorsed':>12}")
    L.append("  " + "-" * 80)
    ranked = rank_rows(rows, setup["sort"])
    shown = ranked if top_n is None else ranked[:top_n]
    for r in shown:
        mark = ""
        if r["significant"]:
            mark = " *"
        if not r["testable"]:
            mark = " (untestable)"
        elif r["underpowered"]:
            mark = mark + " (small group)"
        L.append(f"  {short_name(r['feature'], 36):<38}"
                 f"{_fmt_effect(r):>12}"
                 f"{_fmt_p(r['p']):>10}"
                 f"{_fmt_p(r['q']):>10}"
                 f"{r['n_endorsed']:>12}"
                 f"{mark}")
    L.append("  " + "-" * 80)
    what = ("a difference in PRETERM RATE" if setup["target"] == "preterm"
            else "a difference of median gestational age in DAYS")
    L.append(f"  Effect is {what} for binary and categorical items (endorsing")
    L.append("  group minus baseline group), and Spearman's rho for ordinal ones.")
    L.append("  The two are not on the same scale, so this is not a")
    L.append("  single ranking -- read within a type, or use the effect_days_binarised")
    L.append("  column in the CSV, which puts every item on the outcome's scale.")

    sig = [r for r in rows if r["significant"]]
    L.append("")
    L.append("=== What survived ===")
    if not sig:
        L.append(f"  Nothing. No item clears {setup['fdr_name']} at q < {alpha}.")
        best = min((r for r in rows if np.isfinite(r["p"])),
                   key=lambda r: r["p"], default=None)
        if best is not None:
            L.append(f"  The strongest raw signal is {best['feature']} "
                     f"(p={_fmt_p(best['p'])}, q={_fmt_p(best['q'])}, "
                     f"n_endorsed={best['n_endorsed']}), which is what a family of "
                     f"{setup['n_tested']} tests")
            L.append(f"  produces routinely when nothing is there.")
        L.append("  That is a result, not a failure: it is consistent with the")
        L.append("  constant-prediction baseline being hard to beat on these items.")
    else:
        for r in sig:
            L.append(f"  {r['feature']}: {_fmt_effect(r)}  "
                     f"(p={_fmt_p(r['p'])}, q={_fmt_p(r['q'])}, "
                     f"n_endorsed={r['n_endorsed']}, smaller group {r['min_group_n']})")
            if r["underpowered"]:
                L.append(f"      CAUTION: the smaller group has {r['min_group_n']} patients, "
                         f"so this effect is one or two patients wide. Read it as a")
                L.append(f"      direction to check on more data, not as a magnitude.")
            if (r["type"] == "binary" and setup["target"] == "ga_days"
                    and np.isfinite(r["hl_shift"])):
                L.append(f"      Hodges-Lehmann shift {r['hl_shift']:+.1f} d "
                         f"[{r['hl_ci_low']:+.1f}, {r['hl_ci_high']:+.1f}], "
                         f"rank-biserial {r['rank_biserial']:+.2f}")

    untestable = [r for r in rows if not r["testable"] and r["type"] != "constant"]
    if untestable:
        L.append("")
        L.append("=== Items the design could never have detected ===")
        L.append(f"  These have so few patients off the baseline answer that no arrangement")
        L.append(f"  of the outcome could have produced p < {alpha}. Their non-significance")
        L.append(f"  carries no information about the item:")
        for r in untestable:
            L.append(f"    {short_name(r['feature'], 34):<36} n_endorsed={r['n_endorsed']:<4} "
                     f"smallest possible p = {r['p_floor']:.3g}")

    weak = [r for r in rows if r["underpowered"] and r["testable"] and r["type"] != "constant"]
    if weak:
        L.append("")
        L.append(f"=== Testable, but on fewer than {setup['min_group_n']} patients in the smaller group ===")
        L.append("  Reported in full above; treat the effect size as a direction, not a magnitude:")
        L.append("    " + ", ".join(f"{r['feature']} (n={r['min_group_n']})" for r in weak))

    L.append("")
    L.append("=== Reading this ===")
    L.append(f"  q, not p, is the number to act on: {setup['n_tested']} tests at alpha={alpha}")
    L.append(f"  are expected to throw up about {setup['n_tested'] * alpha:.1f} raw hits with nothing there.")
    L.append("  A significant item is a marginal association in an observational cohort of")
    L.append(f"  {setup['n_rows']} pregnancies. It is not causal, it is not independent of the")
    L.append("  items next to it, and it is not evidence that a model built on it will")
    L.append("  predict anything -- that is what train.py's baselines are for.")
    return "\n".join(L)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(
        description="One test per questionnaire item against the outcome: a "
                    "difference of group medians for binary/categorical items, "
                    "Spearman's rho for ordinal ones, corrected across the "
                    "family of 23 tests, with the group sizes kept in view.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--npz", default=None,
                   help="Load a saved data_preprocess.py run instead of recomputing "
                        "the split (e.g. processed_with_val/ptb_nptb_preprocessed.npz). "
                        "feature_scaler.pkl beside it, if present, is used to print "
                        "levels as the original questionnaire codes.")
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                   help="Passed to preprocess() when --npz is not used.")
    p.add_argument("--outdir", default=None,
                   help="Where to write figures and tables (default: <script dir>/figures).")
    p.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE,
                   help="Passed to preprocess() when --npz is not used.")
    p.add_argument("--val-size", type=float, default=0.0,
                   help="Passed to preprocess() when --npz is not used.")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help="Split seed, bootstrap seed, permutation seed, jitter seed.")
    p.add_argument("--rows", choices=["train", "train+val", "val", "test", "all"],
                   default="train",
                   help="Which patients are tested. 'train' by default and on "
                        "purpose: this screen informs modelling decisions, so "
                        "letting it see the test fold would leak.")
    p.add_argument("--target", choices=["ga_days", "preterm"], default="ga_days",
                   help="'ga_days': gestational age in days, the continuous outcome "
                        "(effects are in days). 'preterm': the 0/1 label, so a "
                        "'median difference' becomes a difference in preterm RATE.")
    p.add_argument("--alpha", type=float, default=0.05,
                   help="FDR threshold, and the level the p_floor check is read against.")
    p.add_argument("--fdr", choices=["bh", "by"], default="bh",
                   help="'bh': Benjamini-Hochberg, valid under independence or "
                        "positive dependence (the plausible regime for overlapping "
                        "items). 'by': Benjamini-Yekutieli, valid under any "
                        "dependence, roughly 3.6x more conservative for 23 tests.")
    p.add_argument("--binary-test", choices=["mannwhitney", "permutation", "mood"],
                   default="mannwhitney",
                   help="The test paired with the difference of medians. "
                        "'mannwhitney' is standard and most powerful but tests "
                        "stochastic dominance, not medians; 'permutation' tests the "
                        "median difference itself; 'mood' tests medians directly and "
                        "weakly.")
    p.add_argument("--permutations", type=int, default=0,
                   help="Permutations for the permutation routes (0 = use the "
                        "analytic p everywhere). Also switches the ordinal and "
                        "categorical branches to permutation p-values when > 0.")
    p.add_argument("--n-boot", type=int, default=2000,
                   help="Bootstrap resamples for the median-difference intervals "
                        "(0 disables them).")
    p.add_argument("--min-group-n", type=int, default=10,
                   help="Items whose smaller group is below this are flagged as "
                        "resting on too few patients. Flagged, not dropped.")
    p.add_argument("--categorical", nargs="*", default=[],
                   help="Item names to treat as UNORDERED categories (Kruskal-Wallis "
                        "plus the widest pairwise median gap) rather than ordinal.")
    p.add_argument("--force-binary", nargs="*", default=[],
                   help="Item names to force down the two-group branch.")
    p.add_argument("--force-ordinal", nargs="*", default=[],
                   help="Item names to force down the Spearman branch.")
    p.add_argument("--sort", choices=["q", "effect", "feature"], default="q",
                   help="Row order of the printed table.")
    p.add_argument("--top", type=int, default=None,
                   help="Print only the leading N rows (default: all 23).")
    p.add_argument("--top-panels", type=int, default=6,
                   help="Items given their own distribution panel.")
    p.add_argument("--no-figures", action="store_true", help="Print the table only.")
    p.add_argument("--no-tables", action="store_true", help="Skip the CSV and JSON.")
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
        scaler = find_feature_scaler(args.npz)
        source = f"saved run: {args.npz}"
    else:
        d = preprocess(data_dir=args.data_dir, test_size=args.test_size,
                       val_size=args.val_size, seed=args.seed)
        scaler = d["feature_scaler"]
        source = (f"fresh split: test={args.test_size}, val={args.val_size}, "
                  f"seed={args.seed}, stratified")

    X, y_days, preterm, _ = gather_rows(d, args.rows)
    feature_names = list(d["feature_names"])
    X_display, codes_ok = original_codes(X, scaler)

    if args.target == "preterm":
        y = preterm.astype(float)
        unit = "preterm rate"
        target_desc = ("preterm flag (1 = delivered before "
                       f"{PRETERM_THRESHOLD_DAYS} days); group summaries are RATES, "
                       "not medians")
    else:
        y = y_days
        unit = "days"
        target_desc = "gestational age in days (unscaled)"

    if len(y) < 10:
        raise ValueError(f"--rows {args.rows} leaves only {len(y)} patients; "
                         f"these tests would be meaningless.")

    rng = np.random.default_rng(args.seed)
    rows = analyse(X, y, feature_names, X_display, args, rng)

    n_tested = int(sum(1 for r in rows if np.isfinite(r["p"])))
    setup = {
        "source": source,
        "rows": args.rows,
        "n_rows": int(len(y)),
        "n_features": len(feature_names),
        "n_tested": n_tested,
        "target": args.target,
        "target_desc": target_desc,
        "alpha": args.alpha,
        "fdr": args.fdr,
        "fdr_name": ("Benjamini-Yekutieli (any dependence)" if args.fdr == "by"
                     else "Benjamini-Hochberg FDR"),
        # A 0/1 outcome routes the default binary test to Fisher's exact, so
        # the header names the test that actually ran, not the flag.
        "binary_test": ("Fisher exact"
                        if args.target == "preterm" and args.binary_test == "mannwhitney"
                        else args.binary_test),
        "ordinal_test": ("permutation" if args.permutations > 0
                         else "t approximation"),
        "permutations": args.permutations,
        "n_boot": args.n_boot,
        "min_group_n": args.min_group_n,
        "sort": args.sort,
        "codes_ok": bool(codes_ok),
        "excluded": [r["feature"] for r in rows if r["type"] == "constant"],
    }

    print(format_report(rows, setup, alpha=args.alpha, top_n=args.top))

    plural = "s" if ("+" in args.rows or args.rows == "all") else ""
    summary_word = "rate" if args.target == "preterm" else "median"
    note = (f"{len(y)} patients ({args.rows} fold{plural})"
            f" | outcome: {target_desc}"
            f" | binary: {summary_word} difference + {args.binary_test};"
            f" ordinal: Spearman rho"
            f" | q = {setup['fdr_name']} over {n_tested} tests, alpha={args.alpha}"
            f" | {source}")

    written = []
    if not args.no_figures:
        written += [
            figure_overview(rows, outdir, note, args.alpha, unit=unit,
                            min_group_n=args.min_group_n, target_desc=target_desc),
            figure_forest_days(rows, outdir, note, args.alpha, unit=unit),
            figure_forest_rho(rows, outdir, note, args.alpha),
            figure_volcano(rows, outdir, note, args.alpha, unit=unit),
        ]
        # The 37-week line only means something on the days axis; on the rate
        # axis the outcome IS that line, so drawing it would be circular.
        panel_fig = figure_target_by_level(
            rows, X_display, y, preterm, outdir, note, top_n=args.top_panels,
            seed=args.seed, unit=unit, show_threshold=(args.target == "ga_days"))
        if panel_fig:
            written.append(panel_fig)
    if not args.no_tables:
        written += save_tables(rows, outdir, setup)

    if written:
        print(f"\n[SAVED] {outdir}")
        for path in written:
            print("        ", os.path.basename(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
