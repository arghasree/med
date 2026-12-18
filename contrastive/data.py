#!/usr/bin/env python
"""Data loading and fold bookkeeping for the contrastive experiment.

Two jobs, both of which have to be exactly right or every number downstream is
wrong:

1. Build the 135-row table in the SAME row order the existing results were
   scored in. That order comes from `data_preprocess.load_raw`: NPTB first
   (rows 0-91), then PTB (rows 92-134). The fold indices stored in
   results/*/config.json are positions in that order, so we reuse `load_raw`
   instead of re-concatenating the CSVs ourselves.

2. Find the 11 x 5 partitions that were already used, and reuse them exactly.
   results/auc/config.json carries all 11 under `partitions`
   ("main", "rep0".."rep9"); results/weighted/config.json carries only "main"
   under `fold_val_idx`. If neither is present we build 11 stratified 5-fold
   partitions with seeds 0-10 and save them.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data_preprocess import load_raw, TARGET_COLUMN  # noqa: E402

# The instruction sheet's names.
GA_COLUMN = "ga"
SOURCE_COLUMN = "source_file"
PRETERM_COLUMN = "preterm"

# Threshold depends on the units of the target; see `detect_ga_units`.
THRESHOLD_DAYS = 259.0
THRESHOLD_WEEKS = 37.0

# Which source file is supposed to be the preterm cohort.
PRETERM_SOURCE = "PTB_ED_Large.csv"
TERM_SOURCE = "NPTB_ED_Large.csv"

N_PARTITIONS = 11
N_OUTER_FOLDS = 5
PARTITION_SEEDS = tuple(range(N_PARTITIONS))

# Where the already-used partitions live, best first.
FOLD_SOURCE_CANDIDATES = (
    "results/auc/config.json",       # has all 11 under `partitions`
    "results/weighted/config.json",  # has only `main` under `fold_val_idx`
)


# --------------------------------------------------------------------------
# The table
# --------------------------------------------------------------------------

def detect_ga_units(ga):
    """'days' or 'weeks', decided from the data rather than assumed.

    Gestational age in weeks lives around 25-42; in days around 175-300. The
    two ranges do not overlap, so the median settles it with a wide margin.
    """
    med = float(np.median(np.asarray(ga, dtype=float)))
    return "days" if med > 100.0 else "weeks"


def threshold_for_units(units):
    if units == "days":
        return THRESHOLD_DAYS
    if units == "weeks":
        return THRESHOLD_WEEKS
    raise ValueError(f"unknown units: {units!r}")


def load_dataset(data_dir=None, validate=True):
    """The 135-row frame, in canonical row order.

    Returns
    -------
    df : DataFrame with the 23 feature columns plus `ga`, `source_file`,
         `preterm`. Row order is `data_preprocess.load_raw`'s.
    meta : dict with units, threshold, counts and the label-vs-source audit.
    """
    kwargs = {} if data_dir is None else {"data_dir": data_dir}
    combined, origin = load_raw(validate=validate, **kwargs)

    df = combined.rename(columns={TARGET_COLUMN: GA_COLUMN}).copy()
    # `origin` is "NPTB"/"PTB" aligned to `combined`; turn it into a filename so
    # the diagnostic column says which file a row came from without ambiguity.
    df[SOURCE_COLUMN] = np.where(
        origin.to_numpy() == "PTB", PRETERM_SOURCE, TERM_SOURCE
    )

    units = detect_ga_units(df[GA_COLUMN])
    threshold = threshold_for_units(units)
    df[PRETERM_COLUMN] = (df[GA_COLUMN].to_numpy(dtype=float) < threshold).astype(int)

    feature_cols = [
        c for c in df.columns
        if c not in (GA_COLUMN, SOURCE_COLUMN, PRETERM_COLUMN)
    ]
    if len(feature_cols) != 23:
        raise ValueError(
            f"expected 23 feature columns, found {len(feature_cols)}: {feature_cols}"
        )

    # The audit the instructions ask for: does the label from `ga` agree with
    # the file the row came from?
    from_source = (df[SOURCE_COLUMN].to_numpy() == PRETERM_SOURCE).astype(int)
    disagree = np.flatnonzero(from_source != df[PRETERM_COLUMN].to_numpy())
    mismatches = [
        {
            "row": int(i),
            "ga": float(df[GA_COLUMN].iloc[i]),
            "source_file": str(df[SOURCE_COLUMN].iloc[i]),
            "preterm_from_ga": int(df[PRETERM_COLUMN].iloc[i]),
            "preterm_from_source": int(from_source[i]),
        }
        for i in disagree
    ]

    meta = {
        "n_rows": int(len(df)),
        "n_features": len(feature_cols),
        "feature_cols": feature_cols,
        "ga_units": units,
        "preterm_threshold": float(threshold),
        "ga_min": float(df[GA_COLUMN].min()),
        "ga_max": float(df[GA_COLUMN].max()),
        "ga_median": float(df[GA_COLUMN].median()),
        "n_preterm": int(df[PRETERM_COLUMN].sum()),
        "n_term": int((1 - df[PRETERM_COLUMN]).sum()),
        "n_from_ptb_file": int(from_source.sum()),
        "n_label_source_mismatch": int(len(mismatches)),
        "label_source_mismatches": mismatches,
    }
    return df, meta


def feature_matrix(df, feature_cols):
    """X, ga, preterm as float/ int arrays. `source_file` is never included."""
    for banned in (SOURCE_COLUMN, GA_COLUMN, PRETERM_COLUMN):
        if banned in feature_cols:
            raise ValueError(f"{banned!r} must not be used as a feature")
    X = df[feature_cols].to_numpy(dtype=np.float64)
    ga = df[GA_COLUMN].to_numpy(dtype=np.float64)
    z = df[PRETERM_COLUMN].to_numpy(dtype=np.int64)
    return X, ga, z


# --------------------------------------------------------------------------
# Folds
# --------------------------------------------------------------------------

def _folds_from_config(path):
    """Pull {partition_name: [val_idx per fold]} out of an existing config.json."""
    with open(path) as fh:
        cfg = json.load(fh)
    if isinstance(cfg.get("partitions"), dict) and cfg["partitions"]:
        parts = {k: [list(map(int, f)) for f in v] for k, v in cfg["partitions"].items()}
    elif cfg.get("fold_val_idx"):
        parts = {"main": [list(map(int, f)) for f in cfg["fold_val_idx"]]}
    else:
        return None
    return parts


def make_partitions(z, n_partitions=N_PARTITIONS, n_folds=N_OUTER_FOLDS,
                    seeds=PARTITION_SEEDS):
    """Fallback: 11 stratified 5-fold partitions, stratified on the preterm label."""
    parts = {}
    for i, seed in enumerate(list(seeds)[:n_partitions]):
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=int(seed))
        name = "main" if i == 0 else f"rep{i - 1}"
        parts[name] = [sorted(int(t) for t in va)
                       for _, va in skf.split(np.zeros(len(z)), z)]
    return parts


def load_partitions(z, folds_from=None, repo_root=REPO_ROOT, n_rows=None,
                    save_to=None):
    """Reuse existing partitions if we can find them, otherwise build and save.

    Returns (partitions, provenance_string).
    """
    n_rows = int(len(z)) if n_rows is None else int(n_rows)
    tried = []

    candidates = []
    if folds_from:
        candidates.append(Path(folds_from))
    candidates += [Path(repo_root) / c for c in FOLD_SOURCE_CANDIDATES]

    best = None
    best_path = None
    for path in candidates:
        tried.append(str(path))
        if not path.exists():
            continue
        parts = _folds_from_config(path)
        if not parts:
            continue
        validate_partitions(parts, n_rows)
        # Prefer the source that actually carries all 11 partitions.
        if best is None or len(parts) > len(best):
            best, best_path = parts, path
        if len(parts) >= N_PARTITIONS:
            break

    if best is not None and len(best) >= N_PARTITIONS:
        return best, f"reused from {best_path}"

    if best is not None:
        # Found some (probably just "main") but not all 11. Keep the ones we
        # found so the main partition still matches every earlier result, and
        # generate the rest.
        generated = make_partitions(z)
        merged = dict(generated)
        merged.update(best)
        validate_partitions(merged, n_rows)
        if save_to:
            _save_partitions(merged, save_to)
        return merged, (
            f"partial reuse from {best_path} ({sorted(best)}); "
            f"remaining partitions generated with seeds {list(PARTITION_SEEDS)}"
        )

    parts = make_partitions(z)
    validate_partitions(parts, n_rows)
    if save_to:
        _save_partitions(parts, save_to)
    return parts, (
        "no existing partitions found (tried: " + ", ".join(tried) + "); "
        f"generated 11 stratified 5-fold partitions with seeds {list(PARTITION_SEEDS)}"
    )


def _save_partitions(parts, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump({"partitions": parts}, fh, indent=2)


def validate_partitions(parts, n_rows):
    """Every partition must be a clean cover of 0..n_rows-1 in `n_folds` pieces."""
    for name, folds in parts.items():
        allv = [i for f in folds for i in f]
        if sorted(allv) != list(range(n_rows)):
            raise ValueError(
                f"partition {name!r} is not a partition of 0..{n_rows - 1} "
                f"(got {len(allv)} indices, {len(set(allv))} unique)"
            )
        if len(folds) != N_OUTER_FOLDS:
            raise ValueError(
                f"partition {name!r} has {len(folds)} folds, expected {N_OUTER_FOLDS}"
            )


def outer_splits(parts, n_rows):
    """Yield (partition_name, fold_index, train_idx, test_idx) for every fold."""
    all_idx = np.arange(n_rows)
    for name in sorted(parts, key=lambda k: (k != "main", k)):
        for k, val in enumerate(parts[name]):
            test_idx = np.asarray(sorted(val), dtype=int)
            train_idx = np.setdiff1d(all_idx, test_idx, assume_unique=False)
            assert_disjoint(train_idx, test_idx, n_rows)
            yield name, k, train_idx, test_idx


def assert_disjoint(train_idx, test_idx, n_rows=None):
    """The leakage assert the instructions ask for, used in every fold."""
    tr = np.asarray(train_idx)
    te = np.asarray(test_idx)
    assert len(np.intersect1d(tr, te)) == 0, "train and test indices overlap"
    assert len(np.unique(tr)) == len(tr), "duplicate train indices"
    assert len(np.unique(te)) == len(te), "duplicate test indices"
    if n_rows is not None:
        assert len(tr) + len(te) == n_rows, (
            f"train+test = {len(tr) + len(te)} != n_rows {n_rows}"
        )


def describe(meta):
    """One short block for the top of a log."""
    lines = [
        f"n={meta['n_rows']}  features={meta['n_features']}  "
        f"ga units={meta['ga_units']}  threshold={meta['preterm_threshold']:g}",
        f"ga range [{meta['ga_min']:g}, {meta['ga_max']:g}]  "
        f"median {meta['ga_median']:g}",
        f"preterm by ga: {meta['n_preterm']}  term: {meta['n_term']}  "
        f"rows from {PRETERM_SOURCE}: {meta['n_from_ptb_file']}",
    ]
    if meta["n_label_source_mismatch"]:
        lines.append(
            f"WARNING: {meta['n_label_source_mismatch']} row(s) whose ga-derived "
            f"label disagrees with their source file:"
        )
        for m in meta["label_source_mismatches"]:
            lines.append(
                f"    row {m['row']:>3}  ga={m['ga']:g}  {m['source_file']}  "
                f"label_from_ga={m['preterm_from_ga']} "
                f"label_from_source={m['preterm_from_source']}"
            )
    else:
        lines.append("ga-derived label agrees with source file on every row.")
    return "\n".join(lines)


if __name__ == "__main__":
    df, meta = load_dataset()
    print(describe(meta))
    _, _, z = feature_matrix(df, meta["feature_cols"])
    parts, prov = load_partitions(z)
    print(f"partitions: {len(parts)} ({prov})")
