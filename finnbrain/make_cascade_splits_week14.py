#!/usr/bin/env python
"""
Build the week-14 train / val / test splits for cascade_router (.npz).

Same rows, same lock-box test set and same missing-data handling as
finnbrain_mlp_week14.py, so the cascade is directly comparable with the MLP
depth sweep:
  * rows   : answered >= 50% of the week-14 questionnaire, GA > 14 weeks
  * test   : the shared lock-box (20% of all IDs, stratified on preterm, seed 0)
  * val    : a stratified --val-size share of the development rows (cascade
             early stopping + router model selection); the rest is train
  * columns: drop > 60% missing / constant, "was missing" indicators for
             > 5% missing, median fill, standardize -- all fitted on TRAIN only

cascade_router works in days (tau = 259 = 37 weeks), so y = RVKOT_YHD * 7,
rounded to whole days (RVKOT_YHD is weeks + days/7).

Output keys: X_train y_train X_val y_val X_test y_test (float32, y in days),
id_train id_val id_test, feature_names.

    python make_cascade_splits_week14.py --data-dir ../data/FinnBrain_data \
        --out cascade_data/week14_splits.npz
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from finnbrain_mlp_week14 import FORBIDDEN, LANDMARK, WAVE, Prep  # noqa: E402
from finnbrain_xgb import (PRETERM_WEEKS, TARGET, WAVE_ANSWERED_MIN,  # noqa: E402
                           baseline_features, load)

TAU_DAYS = 259.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", default=str(HERE.parent / "data" / "FinnBrain_data"))
    ap.add_argument("--out", default=str(HERE / "cascade_data" / "week14_splits.npz"))
    ap.add_argument("--val-size", type=float, default=0.2)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--max-missing", type=float, default=0.6)
    ap.add_argument("--indicator-min", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-ga", type=float, default=None,
                    help="drop women with GA < this (weeks) after the lock-box split; "
                         "e.g. 32 -> preterm = 32..<37 wk, term unchanged")
    a = ap.parse_args()

    other, waves = load(a.data_dir)
    ga = other[TARGET]
    pre_all = (ga < PRETERM_WEEKS).astype(int)
    _, test_ids = train_test_split(other.index.to_numpy(), test_size=a.test_size,
                                   stratify=pre_all, random_state=a.seed)
    answered = waves[WAVE].notna().mean(1) >= WAVE_ANSWERED_MIN
    rows = answered & (ga > LANDMARK)
    if a.min_ga is not None:
        print(f"--min-ga {a.min_ga:g}: dropping {int((rows & (ga < a.min_ga)).sum())} "
              f"eligible women with GA < {a.min_ga:g} wk")
        rows &= ga >= a.min_ga
    elig = other.index[rows]

    X = pd.concat([baseline_features(other, include_uncertain=False), waves[WAVE]],
                  axis=1).loc[elig]
    leak = FORBIDDEN & set(X.columns)
    if leak:
        sys.exit(f"outcome-derived / uncertain columns in the features: {sorted(leak)}")

    y_days = np.rint(ga.loc[elig].to_numpy() * 7).astype(np.float32)
    # rounding must not move anyone across the preterm line
    if not np.array_equal(y_days < TAU_DAYS, ga.loc[elig].to_numpy() < PRETERM_WEEKS):
        sys.exit("weeks -> days rounding changed a preterm label")

    is_test = X.index.isin(list(test_ids))
    dev_idx = np.flatnonzero(~is_test)
    tr_idx, va_idx = train_test_split(dev_idx, test_size=a.val_size,
                                      stratify=(y_days[dev_idx] < TAU_DAYS).astype(int),
                                      random_state=a.seed)
    te_idx = np.flatnonzero(is_test)

    prep = Prep(a.max_missing, a.indicator_min).fit(X.iloc[tr_idx])
    out = {"feature_names": np.array(prep.feature_names)}
    flow = {}
    for name, idx in (("train", tr_idx), ("val", va_idx), ("test", te_idx)):
        out[f"X_{name}"] = prep.transform(X.iloc[idx]).astype(np.float32)
        out[f"y_{name}"] = y_days[idx]
        out[f"id_{name}"] = X.index.to_numpy()[idx]
        flow[name] = {"n": len(idx), "preterm": int((y_days[idx] < TAU_DAYS).sum())}

    p = Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **out)
    info = {"flow": flow, "n_features": len(prep.feature_names),
            "dropped": prep.dropped, "missing_indicator": prep.ind_cols,
            "tau_days": TAU_DAYS, **{k: v for k, v in vars(a).items()}}
    p.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
