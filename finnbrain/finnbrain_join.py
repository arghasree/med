#!/usr/bin/env python
"""
FinnBrain: join the OTHER, GW14, GW24 and GW34 files into one wide table
(one row per woman), keeping only allow-listed features, and write it with a
column manifest so the training scripts (XGBoost, neural net) can build
leak-free landmark datasets from it.

What this script does
---------------------
* Loads the four files with the same strict loader as finnbrain_xgb.py
  ('#NULL!' -> NaN, any other text -> stop; same IDs in every file).
* Keeps the target RVKOT_YHD.  Drops `preterm` (it is the target, thresholded)
  and, unless --include-uncertain, `PE` and `rdiago244` (timing unknown; PE is a
  common cause of planned preterm delivery).  Birth-time variables (birth weight,
  syntyma*, SGA ...) are not in this extract; the script stops if any column
  matching a known birth-time name ever appears.
* One-hot encodes smoking (nominal, 4 categories).  Nothing else is
  transformed: no imputation, scaling, column filtering or target encoding.
  Those must be fit on training rows only, inside the training scripts.
* Adds `split` (dev / test).  It uses the same call and seed as
  finnbrain_xgb.py, so the lock-box test women are the same ones.
* Adds `meta_*` columns (share of each wave answered, possible post-birth
  answers).  These are for choosing rows only and must never be used as
  features: missing the week-34 questionnaire is strongly tied to early birth.

What it does NOT do
-------------------
It does not blank out late-wave answers for women who gave birth before that
wave.  That decision would depend on the outcome, and the blanks would then
encode the answer.  The landmark rule (GA > L, answered wave L) in the
training scripts handles those rows instead.

Outputs (in --out)
------------------
  finnbrain_joined.csv      ID, target, split, meta_*, features
  feature_manifest.csv      column, role, source, week, instrument
  wave_response_by_ga.csv   share answering each wave, by GA band (leak check)
  join_report.json          counts, dropped columns, settings

Usage
-----
    python finnbrain_join.py --data-dir ../data/FinnBrain_data --out data_joined
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from finnbrain_xgb import (BASELINE, ID_COL, NOMINAL, PRETERM_COL,   # noqa: E402
                           PRETERM_WEEKS, TARGET, UNCERTAIN, WAVE_ANSWERED_MIN,
                           WAVES, load)

# Name patterns of variables recorded at or after birth.  None are in the
# current extract.  If a future extract adds one, stop and decide by hand.
BIRTH_TIME_PATTERNS = [r"^syntyma", r"^SGA", r"paino", r"weight", r"apgar",
                       r"^synnytys", r"^rvko", r"sukupuoli", r"^pituus"]

# Week each baseline column is known by.  per5/per19_8 are week-14 items;
# ABMI is pre-pregnancy/early BMI; smoking is from the birth register but
# describes early pregnancy (to confirm with the codebook).
BASELINE_WEEK = 14


def instrument(col):
    """'hassle1a_rp1mo' -> 'hassle', 'PRAQ3_YHD_rp2mo' -> 'PRAQ'."""
    m = re.match(r"[A-Za-z]+", col)
    return m.group(0) if m else col


def check_no_birth_time(cols):
    hits = [c for c in cols for p in BIRTH_TIME_PATTERNS
            if re.search(p, c, flags=re.I) and c != TARGET]
    if hits:
        sys.exit(f"possible birth-time variables present, decide by hand: {sorted(set(hits))}")


def baseline_block(other, include_uncertain):
    cols = BASELINE + (UNCERTAIN if include_uncertain else [])
    X = other[cols].copy()
    for c in NOMINAL:
        for v in sorted(other[c].dropna().unique()):
            d = (other[c] == v).astype(float)
            d[other[c].isna()] = np.nan
            X[f"{c}={v:g}"] = d
    return X


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", default=str(HERE.parent / "data" / "FinnBrain_data"))
    ap.add_argument("--out", default=str(HERE / "data_joined"))
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--include-uncertain", action="store_true",
                    help=f"keep {UNCERTAIN} as features (timing not yet confirmed)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    other, waves = load(a.data_dir)
    all_raw = list(other.columns) + [c for w in waves.values() for c in w.columns]
    check_no_birth_time(all_raw)

    # ---------------- features ----------------
    base = baseline_block(other, a.include_uncertain)
    blocks = [base] + [waves[w] for w in WAVES]
    X = pd.concat(blocks, axis=1)
    if X.columns.duplicated().any():
        sys.exit(f"duplicate column names across files: {X.columns[X.columns.duplicated()].tolist()}")

    manifest = []
    for c in base.columns:
        manifest.append({"column": c, "role": "feature", "source": "OTHER",
                         "week": BASELINE_WEEK, "instrument": instrument(c)})
    for w, wk in WAVES.items():
        for c in waves[w].columns:
            manifest.append({"column": c, "role": "feature", "source": w,
                             "week": wk, "instrument": instrument(c)})

    # ---------------- target, split, meta ----------------
    ga = other[TARGET]
    pre = (ga < PRETERM_WEEKS).astype(int)
    # identical call to finnbrain_xgb.main(), so the test IDs match
    _, test_ids = train_test_split(other.index.to_numpy(), test_size=a.test_size,
                                   stratify=pre, random_state=a.seed)
    split = pd.Series("dev", index=other.index)
    split[split.index.isin(test_ids)] = "test"

    meta = pd.DataFrame(index=other.index)
    for w, wk in WAVES.items():
        share = waves[w].notna().mean(1)
        meta[f"meta_answered_{w}"] = share.round(4)
        meta[f"meta_eligible_L{wk}"] = ((share >= WAVE_ANSWERED_MIN) & (ga > wk)).astype(int)
        # answered a wave dated after the birth (no questionnaire dates, so
        # this only catches GA <= wave week; answers a few days late slip by)
        meta[f"meta_answered_{w}_after_birth"] = ((share >= WAVE_ANSWERED_MIN)
                                                  & (ga <= wk)).astype(int)

    for c in meta.columns:
        manifest.append({"column": c, "role": "meta_do_not_use_as_feature",
                         "source": "derived", "week": np.nan, "instrument": ""})
    manifest = ([{"column": TARGET, "role": "target", "source": "OTHER",
                  "week": np.nan, "instrument": ""},
                 {"column": "split", "role": "split", "source": "derived",
                  "week": np.nan, "instrument": ""}] + manifest)

    joined = pd.concat([ga, split.rename("split"), meta, X], axis=1)
    joined.index.name = ID_COL
    joined.to_csv(out / "finnbrain_joined.csv")
    pd.DataFrame(manifest).to_csv(out / "feature_manifest.csv", index=False)

    # ---------------- leak check: who answers each wave, by GA band ----------
    band = pd.cut(ga, [0, 24, 34, PRETERM_WEEKS, 99], right=False,
                  labels=["<24", "24-34", "34-37", ">=37"])
    rows = []
    for b in band.cat.categories:
        m = band == b
        r = {"ga_band": b, "n": int(m.sum())}
        for w in WAVES:
            r[f"answered_{w}"] = float((waves[w].loc[m].notna().mean(1)
                                        >= WAVE_ANSWERED_MIN).mean()) if m.any() else np.nan
        rows.append(r)
    resp = pd.DataFrame(rows)
    resp.to_csv(out / "wave_response_by_ga.csv", index=False)

    dropped = [PRETERM_COL] + ([] if a.include_uncertain else UNCERTAIN) + NOMINAL
    report = {
        "n_women": len(joined), "n_preterm": int(pre.sum()),
        "n_dev": int((split == "dev").sum()), "n_test": int((split == "test").sum()),
        "n_test_preterm": int(pre[split == "test"].sum()),
        "n_features": X.shape[1],
        "n_features_by_source": pd.Series([m["source"] for m in manifest
                                           if m["role"] == "feature"]).value_counts().to_dict(),
        "dropped_from_OTHER": dropped,
        "dropped_note": "preterm = target; PE/rdiago244 = unknown timing; "
                        "smoking replaced by one-hot columns",
        "eligible_by_landmark": {f"L{wk}": int(meta[f"meta_eligible_L{wk}"].sum())
                                 for wk in WAVES.values()},
        "answered_after_birth": {w: int(meta[f"meta_answered_{w}_after_birth"].sum())
                                 for w in WAVES},
        "wave_answered_min": WAVE_ANSWERED_MIN, "seed": a.seed,
        "test_size": a.test_size, "include_uncertain": a.include_uncertain,
    }
    (out / "join_report.json").write_text(json.dumps(report, indent=2, default=str))

    print(json.dumps(report, indent=2, default=str))
    print("\nshare answering each wave, by gestational-age band:")
    print(resp.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\nwrote {out / 'finnbrain_joined.csv'}  shape {joined.shape}")


if __name__ == "__main__":
    main()
