#!/usr/bin/env python
"""
Pre-processing for the Prof. Olson PTB / NPTB gestational-age dataset.

Reproduces the pre-processing performed in
`RA_Work_Mashfiq-main/PretermBirth/Professor_Olson_PTB&NPTB_Analysis/
PTB_NPTB_Dense_Model_PMCTS_SHAP.ipynb`, and stops once the data is split,
scaled and ready to hand to a model.

Steps (in notebook order)
-------------------------
 1. Load `NPTB_ED_Large.csv` (92 rows) and `PTB_ED_Large.csv` (43 rows).
 2. Rename NPTB's `m_ga_delivery` -> `Gestational_age` so the two files agree.
 3. Concatenate into one 135 x 24 table (23 features + the target).
 4. Separate the target `Gestational_age` (days) from the 23 feature columns.
 5. Split into train / test.
 6. Min-max scale to [0, 1].

Deviations from the notebook
----------------------------
Four changes, the first two requested, all four disableable via a flag:

  * SCALE AFTER SPLITTING.  The notebook calls `scaler.fit_transform` on all
    135 rows and splits afterwards, so the test rows help decide the min and
    max used to scale the training rows -- textbook leakage.  Here the scaler
    is fitted on the TRAINING FOLD ONLY and merely applied to the test fold.
    `--scale-before-split` restores the notebook's behaviour.

  * STRATIFIED SPLIT.  The notebook splits at random, so the preterm share of
    the test set is left to luck (it happened to land 8 of 27, 29.6%, against
    a 31.9% base rate).  Here the split is stratified on the preterm flag, so
    both folds carry the same proportion by construction.  `--no-stratify`
    restores the notebook's behaviour.

  * SEPARATE FEATURE AND TARGET SCALERS.  The notebook scales the whole table
    with one scaler, which forces the awkward zero-padding trick in its
    `inverse_transform_gestational_age` helper, and led to a real bug: its
    SHAP cells recompute the day-span as
    `combined_df['Gestational_age'].max() - .min()` AFTER that dataframe has
    been overwritten with scaled values, so the span comes out as 1.0 instead
    of 101.0 and every SHAP number reported "in days" is 101x too small.
    Two scalers make the conversion unambiguous:
    `target_scaler.data_max_ - target_scaler.data_min_` is the span in days.
    `--single-scaler` restores the notebook's one-scaler layout.

  * OPTIONAL VALIDATION FOLD.  The notebook has none, so its learning-rate
    search, EarlyStopping and ReduceLROnPlateau all monitor training loss and
    cannot see overfitting (train MAE ~6.6 days vs test MAE ~17.1 days).
    `--val-size 0.15` carves a stratified validation fold out of the training
    rows.  Off by default, so the default output matches the notebook's
    two-way split.

The target
----------
`Gestational_age` is the length of the pregnancy in days.  This is a
REGRESSION target, not a class label.  "Preterm" is derived from it by
threshold: PRETERM_THRESHOLD_DAYS = 37 * 7 = 259 days.

In this dataset the file of origin and the threshold agree perfectly -- all 43
rows of `PTB_ED_Large.csv` have GA < 259 and all 92 rows of
`NPTB_ED_Large.csv` have GA >= 259 -- so the stratification label is
well-defined either way.  It is derived from GA rather than from the filename
so that this script keeps working if the files are ever re-cut.

The preterm flag is used for STRATIFICATION ONLY.  It is never added to the
feature matrix; doing so would leak the target.

Missing data
------------
There is none, and this was verified rather than assumed: across both files
all 3,240 cells are present and numeric, no column carries a non-response
sentinel (the questionnaire items take only 0/1/2, `s_education` and
`s_income` only 1-5), and the 23 feature columns match by name between the two
files.  The script re-checks all of this at load time and raises if it ever
stops being true, so a silently re-exported file cannot slip through.

Note on the scaled test fold
----------------------------
Because the scaler is fitted on the training fold, test values may land
slightly outside [0, 1] whenever the test fold holds a new minimum or maximum.
That is correct and expected; it is not clipped.  Clipping would quietly move
real values onto the fold boundary.

Usage
-----
    python data_preprocess.py                       # writes ./processed/
    python data_preprocess.py --val-size 0.15
    python data_preprocess.py --test-size 0.25 --seed 7

    from data_preprocess import preprocess, inverse_transform_gestational_age
    d = preprocess()
    d["X_train"], d["y_train"]                      # scaled, ready to train
    inverse_transform_gestational_age(pred, d["target_scaler"])   # -> days
"""

import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

NPTB_FILE = "NPTB_ED_Large.csv"
PTB_FILE = "PTB_ED_Large.csv"

# NPTB names the target differently; the notebook renames it to match PTB.
NPTB_TARGET_COLUMN = "m_ga_delivery"
TARGET_COLUMN = "Gestational_age"

# Preterm = born before 37 completed weeks.
PRETERM_THRESHOLD_DAYS = 37 * 7  # 259

# The notebook seeds Python, NumPy and TensorFlow with 2.
DEFAULT_SEED = 2
DEFAULT_TEST_SIZE = 0.20

# Every questionnaire column is an integer code on a short scale.  Anything
# outside these ranges means a sentinel/non-response code has appeared, which
# min-max scaling would silently turn into the column maximum.
EXPECTED_VALUE_RANGES = {
    "s_education": (1, 5),
    "s_income": (1, 5),
}
DEFAULT_ITEM_RANGE = (0, 2)  # every remaining questionnaire item


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def load_raw(data_dir=DEFAULT_DATA_DIR, validate=True):
    """
    Load both CSVs, align the target column name, and stack them.

    Returns
    -------
    combined : DataFrame, shape (135, 24), unscaled, `Gestational_age` in days.
    origin   : Series of "PTB"/"NPTB", aligned to `combined`, for reporting.
    """
    nptb_path = os.path.join(data_dir, NPTB_FILE)
    ptb_path = os.path.join(data_dir, PTB_FILE)

    for path in (nptb_path, ptb_path):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing input file: {path}\n"
                f"Expected both {NPTB_FILE} and {PTB_FILE} in {data_dir}. "
                f"Pass a different directory with --data-dir."
            )

    df_nptb = pd.read_csv(nptb_path)
    df_ptb = pd.read_csv(ptb_path)

    # Step 2: align the target column name.
    if NPTB_TARGET_COLUMN in df_nptb.columns:
        df_nptb = df_nptb.rename(columns={NPTB_TARGET_COLUMN: TARGET_COLUMN})
    if TARGET_COLUMN not in df_nptb.columns:
        raise ValueError(
            f"{NPTB_FILE} has neither '{NPTB_TARGET_COLUMN}' nor '{TARGET_COLUMN}'. "
            f"Columns found: {list(df_nptb.columns)}"
        )
    if TARGET_COLUMN not in df_ptb.columns:
        raise ValueError(
            f"{PTB_FILE} has no '{TARGET_COLUMN}' column. "
            f"Columns found: {list(df_ptb.columns)}"
        )

    # A column present in one file but not the other would be filled with NaN
    # by concat and would then poison training with a silent NaN loss.
    only_nptb = set(df_nptb.columns) - set(df_ptb.columns)
    only_ptb = set(df_ptb.columns) - set(df_nptb.columns)
    if only_nptb or only_ptb:
        raise ValueError(
            "The two files do not share the same columns, so concatenating "
            "them would introduce NaNs.\n"
            f"  only in {NPTB_FILE}: {sorted(only_nptb)}\n"
            f"  only in {PTB_FILE}:  {sorted(only_ptb)}"
        )

    # Step 3: stack. Column order is taken from NPTB for both.
    df_ptb = df_ptb[df_nptb.columns]
    origin = pd.Series(
        ["NPTB"] * len(df_nptb) + ["PTB"] * len(df_ptb), name="origin"
    )
    combined = pd.concat([df_nptb, df_ptb], ignore_index=True)
    origin.index = combined.index

    if validate:
        _validate(combined)

    return combined, origin


def _validate(df):
    """Re-check the data facts this script relies on. Raises if any has changed."""
    n_missing = int(df.isna().sum().sum())
    if n_missing:
        cols = df.columns[df.isna().any()].tolist()
        raise ValueError(
            f"{n_missing} missing value(s) found in columns {cols}. "
            f"This dataset had none when this script was written, so there is "
            f"no imputation step here. Decide how to handle them before training."
        )

    non_numeric = df.columns[~df.dtypes.apply(pd.api.types.is_numeric_dtype)].tolist()
    if non_numeric:
        raise ValueError(f"Non-numeric column(s) found: {non_numeric}")

    # Sentinel / out-of-range codes.
    problems = []
    for col in df.columns:
        if col == TARGET_COLUMN:
            continue
        lo, hi = EXPECTED_VALUE_RANGES.get(col, DEFAULT_ITEM_RANGE)
        bad = sorted(set(df[col][(df[col] < lo) | (df[col] > hi)].tolist()))
        if bad:
            problems.append(f"  {col}: expected {lo}-{hi}, also saw {bad}")
    if problems:
        raise ValueError(
            "Out-of-range values found. These are usually non-response codes "
            "(9, 99, -1). Min-max scaling would treat them as the true column "
            "maximum and compress every real answer into a sliver of the "
            "range.\n" + "\n".join(problems)
        )


def make_preterm_label(ga_days, threshold=PRETERM_THRESHOLD_DAYS):
    """1 if the pregnancy ended before `threshold` days, else 0."""
    return (np.asarray(ga_days) < threshold).astype(int)


# --------------------------------------------------------------------------
# Split and scale
# --------------------------------------------------------------------------

def preprocess(data_dir=DEFAULT_DATA_DIR,
               test_size=DEFAULT_TEST_SIZE,
               val_size=0.0,
               seed=DEFAULT_SEED,
               stratify=True,
               scale_before_split=False,
               single_scaler=False,
               scale_target=True,
               validate=True):
    """
    Load, split, then scale.

    The order matters: with `scale_before_split=False` (the default) the
    scaler never sees the test rows.

    Returns a dict with the scaled folds, the fitted scalers, the unscaled
    gestational ages in days, the preterm flags, and the feature names.
    """
    combined, origin = load_raw(data_dir, validate=validate)

    # Step 4: target out, features left behind.
    feature_names = [c for c in combined.columns if c != TARGET_COLUMN]
    X_df = combined[feature_names]
    y_days = combined[TARGET_COLUMN].to_numpy(dtype=float)

    X = X_df.to_numpy(dtype=float)
    is_preterm = make_preterm_label(y_days)

    # The notebook's (leaky) order, kept behind a flag for comparison runs.
    pre_scalers = None
    if scale_before_split:
        X, y_scaled, pre_scalers = _fit_scale(X, y_days, single_scaler,
                                              scale_target, len(feature_names))
    else:
        y_scaled = y_days

    # Step 5: split. Stratifying on the preterm flag keeps the preterm share
    # of every fold equal to the base rate, instead of leaving it to the seed.
    idx = np.arange(len(y_days))
    strat = is_preterm if stratify else None

    idx_train, idx_test = train_test_split(
        idx, test_size=test_size, random_state=seed, stratify=strat
    )

    idx_val = np.array([], dtype=int)
    if val_size and val_size > 0:
        # val_size is a share of the WHOLE dataset, so rescale it to a share
        # of what is left after the test fold was removed.
        val_share_of_train = val_size / (1.0 - test_size)
        if not 0 < val_share_of_train < 1:
            raise ValueError(
                f"--val-size {val_size} leaves no training rows once "
                f"--test-size {test_size} is taken out."
            )
        strat_train = is_preterm[idx_train] if stratify else None
        idx_train, idx_val = train_test_split(
            idx_train, test_size=val_share_of_train,
            random_state=seed, stratify=strat_train
        )

    # Step 6: scale, fitting on the training fold only.
    if scale_before_split:
        scalers = pre_scalers
        X_train, X_val, X_test = X[idx_train], X[idx_val], X[idx_test]
        y_train, y_val, y_test = y_scaled[idx_train], y_scaled[idx_val], y_scaled[idx_test]
    else:
        _, _, scalers = _fit_scale(X[idx_train], y_days[idx_train], single_scaler,
                                   scale_target, len(feature_names))
        X_train = _apply_features(X[idx_train], scalers, len(feature_names))
        X_val = _apply_features(X[idx_val], scalers, len(feature_names))
        X_test = _apply_features(X[idx_test], scalers, len(feature_names))
        y_train = _apply_target(y_days[idx_train], scalers, scale_target)
        y_val = _apply_target(y_days[idx_val], scalers, scale_target)
        y_test = _apply_target(y_days[idx_test], scalers, scale_target)

    out = {
        "X_train": X_train, "y_train": y_train,
        "X_test": X_test, "y_test": y_test,
        "X_val": X_val, "y_val": y_val,
        # Unscaled gestational ages, for reporting errors in days.
        "y_train_days": y_days[idx_train],
        "y_val_days": y_days[idx_val],
        "y_test_days": y_days[idx_test],
        "preterm_train": is_preterm[idx_train],
        "preterm_val": is_preterm[idx_val],
        "preterm_test": is_preterm[idx_test],
        "idx_train": idx_train, "idx_val": idx_val, "idx_test": idx_test,
        "origin_train": origin.to_numpy()[idx_train],
        "origin_val": origin.to_numpy()[idx_val],
        "origin_test": origin.to_numpy()[idx_test],
        "feature_names": feature_names,
        "feature_scaler": scalers["feature_scaler"],
        "target_scaler": scalers["target_scaler"],
        "scaler": scalers.get("full_scaler"),   # only set with --single-scaler
        "target_index": scalers.get("target_index"),
        "scale_target": scale_target,
        "config": {
            "data_dir": data_dir, "test_size": test_size, "val_size": val_size,
            "seed": seed, "stratify": stratify,
            "scale_before_split": scale_before_split,
            "single_scaler": single_scaler, "scale_target": scale_target,
            "preterm_threshold_days": PRETERM_THRESHOLD_DAYS,
        },
    }
    return out


def _fit_scale(X, y_days, single_scaler, scale_target, n_features):
    """Fit the scaler(s) on the rows given. Returns (X_scaled, y_scaled, scalers)."""
    if single_scaler:
        # The notebook's layout: one scaler over the full table, target included.
        # `target_index` is the target's position in that table.
        target_index = n_features  # target appended last
        table = np.hstack([X, y_days.reshape(-1, 1)])
        full = MinMaxScaler().fit(table)
        scaled = full.transform(table)
        scalers = {
            "feature_scaler": None,
            "target_scaler": _TargetView(full, target_index),
            "full_scaler": full,
            "target_index": target_index,
        }
        return scaled[:, :n_features], scaled[:, target_index], scalers

    feature_scaler = MinMaxScaler().fit(X)
    target_scaler = MinMaxScaler().fit(y_days.reshape(-1, 1))
    scalers = {"feature_scaler": feature_scaler, "target_scaler": target_scaler}
    y_scaled = target_scaler.transform(y_days.reshape(-1, 1)).ravel() \
        if scale_target else y_days
    return feature_scaler.transform(X), y_scaled, scalers


def _apply_features(X, scalers, n_features):
    if len(X) == 0:
        return X.reshape(0, n_features)
    if scalers["feature_scaler"] is not None:
        return scalers["feature_scaler"].transform(X)
    # single-scaler mode: pad with a dummy target column, scale, drop it again
    full = scalers["full_scaler"]
    padded = np.hstack([X, np.zeros((len(X), 1))])
    return full.transform(padded)[:, :n_features]


def _apply_target(y_days, scalers, scale_target):
    if not scale_target:
        return y_days
    if len(y_days) == 0:
        return y_days
    return scalers["target_scaler"].transform(y_days.reshape(-1, 1)).ravel()


class _TargetView:
    """
    Makes the notebook's single full-table scaler behave like a target-only
    scaler, so downstream code can call `.transform` / `.inverse_transform` /
    `.data_min_` on it without knowing which mode produced it.
    """

    def __init__(self, full_scaler, target_index):
        self._full = full_scaler
        self._i = target_index
        self.data_min_ = np.array([full_scaler.data_min_[target_index]])
        self.data_max_ = np.array([full_scaler.data_max_[target_index]])

    def _pad(self, values):
        values = np.asarray(values, dtype=float).reshape(-1, 1)
        temp = np.zeros((len(values), len(self._full.data_min_)))
        temp[:, self._i] = values.ravel()
        return temp

    def transform(self, values):
        return self._full.transform(self._pad(values))[:, self._i].reshape(-1, 1)

    def inverse_transform(self, values):
        return self._full.inverse_transform(self._pad(values))[:, self._i].reshape(-1, 1)


def inverse_transform_gestational_age(values, target_scaler):
    """
    Turn scaled predictions back into days.

    Replaces the notebook's zero-padding helper. Works with either scaler mode.
    """
    values = np.asarray(values, dtype=float).reshape(-1, 1)
    return target_scaler.inverse_transform(values).ravel()


def days_per_scaled_unit(target_scaler):
    """
    How many days one unit on the scaled target represents.

    Multiply scaled SHAP values by this to express them in days. This is the
    number the notebook gets wrong: it recomputes the span from the already
    scaled dataframe and lands on 1.0 instead of the true span.
    """
    return float(target_scaler.data_max_[0] - target_scaler.data_min_[0])


# --------------------------------------------------------------------------
# Reporting and saving
# --------------------------------------------------------------------------

def summarize(d):
    """Human-readable report, including proof that stratification worked."""
    lines = []
    cfg = d["config"]
    n_total = len(d["idx_train"]) + len(d["idx_val"]) + len(d["idx_test"])

    lines.append("=== Configuration ===")
    lines.append(f"  scaler fitted on : {'ALL rows (notebook behaviour)' if cfg['scale_before_split'] else 'TRAINING FOLD ONLY'}")
    lines.append(f"  split            : {'stratified on preterm flag' if cfg['stratify'] else 'random (notebook behaviour)'}")
    lines.append(f"  scalers          : {'one full-table scaler' if cfg['single_scaler'] else 'separate feature + target scalers'}")
    lines.append(f"  seed             : {cfg['seed']}")

    lines.append("")
    lines.append("=== Split sizes ===")
    header = f"  {'fold':<8}{'rows':>6}{'features':>10}{'preterm':>9}{'share':>8}{'GA days (min-max)':>22}"
    lines.append(header)
    for name, key in (("train", "train"), ("val", "val"), ("test", "test")):
        X = d[f"X_{key}"]
        if len(X) == 0:
            continue
        pt = d[f"preterm_{key}"]
        days = d[f"y_{key}_days"]
        lines.append(
            f"  {name:<8}{len(X):>6}{X.shape[1]:>10}{int(pt.sum()):>9}"
            f"{100.0 * pt.mean():>7.1f}%{f'{days.min():.0f} - {days.max():.0f}':>22}"
        )
    all_pt = np.concatenate([d["preterm_train"], d["preterm_val"], d["preterm_test"]])
    lines.append(
        f"  {'ALL':<8}{n_total:>6}{d['X_train'].shape[1]:>10}"
        f"{int(all_pt.sum()):>9}{100.0 * all_pt.mean():>7.1f}%"
    )

    lines.append("")
    lines.append("=== Preterm balance check ===")
    shares = {k: float(d[f"preterm_{k}"].mean())
              for k in ("train", "val", "test") if len(d[f"preterm_{k}"])}
    spread = (max(shares.values()) - min(shares.values())) * 100
    for k, v in shares.items():
        lines.append(f"  {k:<8}{100 * v:>6.1f}%")
    lines.append(f"  largest gap between folds: {spread:.1f} percentage points")
    if cfg["stratify"]:
        # Stratification cannot always be exact: 27 test rows cannot hold
        # exactly 31.85% preterm, so a gap of one row's worth is the floor.
        one_row = 100.0 / len(d["preterm_test"])
        lines.append(f"  (one test row is worth {one_row:.1f} points, so this is as even as the fold sizes allow)")

    lines.append("")
    lines.append("=== Scaling ===")
    ts = d["target_scaler"]
    lines.append(f"  target range seen when fitting : {ts.data_min_[0]:.0f} - {ts.data_max_[0]:.0f} days")
    lines.append(f"  days per scaled unit           : {days_per_scaled_unit(ts):.1f}")
    lines.append(f"  -> multiply scaled MAE / SHAP values by {days_per_scaled_unit(ts):.1f} to get days")
    if d["feature_scaler"] is not None:
        lines.append(f"  feature ranges                 : {d['X_train'].min():.3f} - {d['X_train'].max():.3f} (train)")
    if len(d["y_test"]):
        out_of_range = int(((d["y_test"] < 0) | (d["y_test"] > 1)).sum())
        lines.append(f"  test targets outside [0, 1]    : {out_of_range} "
                     f"({'expected - the test fold holds a new extreme' if out_of_range else 'none'})")

    lines.append("")
    lines.append("=== Baseline to beat ===")
    # Predicting the training mean for everyone. Any model scoring worse than
    # this has learned nothing. The notebook never computes it.
    train_mean = d["y_train_days"].mean()
    mae_mean = np.abs(d["y_test_days"] - train_mean).mean()
    train_median = np.median(d["y_train_days"])
    mae_median = np.abs(d["y_test_days"] - train_median).mean()
    lines.append(f"  always predict train mean   ({train_mean:.1f} d) -> test MAE {mae_mean:.2f} days")
    lines.append(f"  always predict train median ({train_median:.1f} d) -> test MAE {mae_median:.2f} days")
    lines.append("  a model is only useful below these.")

    return "\n".join(lines)


def save_outputs(d, outdir):
    os.makedirs(outdir, exist_ok=True)

    np.savez_compressed(
        os.path.join(outdir, "ptb_nptb_preprocessed.npz"),
        X_train=d["X_train"], y_train=d["y_train"],
        X_val=d["X_val"], y_val=d["y_val"],
        X_test=d["X_test"], y_test=d["y_test"],
        y_train_days=d["y_train_days"],
        y_val_days=d["y_val_days"],
        y_test_days=d["y_test_days"],
        preterm_train=d["preterm_train"],
        preterm_val=d["preterm_val"],
        preterm_test=d["preterm_test"],
        idx_train=d["idx_train"], idx_val=d["idx_val"], idx_test=d["idx_test"],
        feature_names=np.array(d["feature_names"], dtype=object),
    )

    # Scalers are saved so that inference and SHAP can convert back to days
    # without re-running the split.
    joblib.dump(d["target_scaler"], os.path.join(outdir, "target_scaler.pkl"))
    if d["feature_scaler"] is not None:
        joblib.dump(d["feature_scaler"], os.path.join(outdir, "feature_scaler.pkl"))
    if d["scaler"] is not None:
        joblib.dump(d["scaler"], os.path.join(outdir, "full_scaler.pkl"))

    meta = dict(d["config"])
    meta.update({
        "n_train": int(len(d["X_train"])),
        "n_val": int(len(d["X_val"])),
        "n_test": int(len(d["X_test"])),
        "n_features": int(d["X_train"].shape[1]),
        "feature_names": d["feature_names"],
        "preterm_share_train": float(d["preterm_train"].mean()),
        "preterm_share_test": float(d["preterm_test"].mean()),
        "preterm_share_val": (float(d["preterm_val"].mean())
                              if len(d["preterm_val"]) else None),
        "days_per_scaled_unit": days_per_scaled_unit(d["target_scaler"]),
        "target_min_days": float(d["target_scaler"].data_min_[0]),
        "target_max_days": float(d["target_scaler"].data_max_[0]),
    })
    with open(os.path.join(outdir, "metadata.json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    print(f"\n[SAVED] {outdir}")
    for f in sorted(os.listdir(outdir)):
        print("        ", f)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(
        description="Pre-process the PTB/NPTB gestational-age dataset: load, "
                    "stratified split, then min-max scale on the training fold.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                   help="Directory holding NPTB_ED_Large.csv and PTB_ED_Large.csv.")
    p.add_argument("--outdir", default=None,
                   help="Where to write the processed dataset "
                        "(default: <script dir>/processed).")
    p.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE,
                   help="Share of all rows held out for testing.")
    p.add_argument("--val-size", type=float, default=0.0,
                   help="Share of all rows held out for validation. 0 disables "
                        "it, matching the notebook. Try 0.15 to get a fold the "
                        "callbacks can actually monitor.")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help="Random seed for the split.")
    p.add_argument("--no-stratify", action="store_true",
                   help="Split at random instead of balancing the preterm share "
                        "across folds (the notebook's behaviour).")
    p.add_argument("--scale-before-split", action="store_true",
                   help="Fit the scaler on all rows before splitting (the "
                        "notebook's behaviour). Leaks test information.")
    p.add_argument("--single-scaler", action="store_true",
                   help="Use one full-table scaler instead of separate feature "
                        "and target scalers (the notebook's layout).")
    p.add_argument("--no-scale-target", action="store_true",
                   help="Leave the target in days instead of scaling it to [0,1].")
    p.add_argument("--no-validate", action="store_true",
                   help="Skip the missing-value and sentinel-code checks.")
    p.add_argument("--no-save", action="store_true",
                   help="Print the report without writing any files.")
    args = p.parse_args(argv)

    outdir = args.outdir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "processed"
    )

    d = preprocess(
        data_dir=args.data_dir,
        test_size=args.test_size,
        val_size=args.val_size,
        seed=args.seed,
        stratify=not args.no_stratify,
        scale_before_split=args.scale_before_split,
        single_scaler=args.single_scaler,
        scale_target=not args.no_scale_target,
        validate=not args.no_validate,
    )

    print(summarize(d))

    if not args.no_save:
        save_outputs(d, outdir)

    print("\nReady to train:")
    print("    from data_preprocess import preprocess, inverse_transform_gestational_age")
    print("    d = preprocess(val_size=0.15)")
    print("    model.fit(d['X_train'], d['y_train'],")
    print("              validation_data=(d['X_val'], d['y_val']))")
    print("    pred_days = inverse_transform_gestational_age(")
    print("        model.predict(d['X_test']).ravel(), d['target_scaler'])")
    return 0


if __name__ == "__main__":
    sys.exit(main())
