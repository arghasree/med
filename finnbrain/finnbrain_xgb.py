#!/usr/bin/env python
"""
FinnBrain: predict gestational age (RVKOT_YHD, weeks) with XGBoost, without the
leaks found in the earlier pipeline.  Plain-language notes on every step are in
notes/preprocessing.md (this folder).

Design
------
* Landmark models.  A prediction is made at a point in pregnancy (week 14, 24
  or 34).  The model for landmark L
    - uses only information available by week L: the baseline variables plus
      the questionnaires from waves <= L;
    - is fit and scored only on pregnancies still ongoing at week L (GA > L);
    - only includes women who answered the week-L questionnaire (>= 50% of its
      items).  Non-responders would be scored with the previous landmark's
      model in practice.  This removes the "missed the week-34 questionnaire
      because the baby was already born" leak.
* Allow-list of features.  Nothing enters the model unless it is listed below.
  Birth-time variables (syntyma*, SGA, birth weight ...) are not in this
  extract, and the two clinical variables whose timing is unclear (PE,
  rdiago244) are left out unless --include-uncertain is passed.
* One lock-box test set (20%, stratified on preterm) drawn once over all IDs
  and shared by all landmarks.  It is used exactly once, after all choices are
  made on the development set.
* Hyper-parameters chosen by repeated stratified 5-fold CV on the development
  set.  Early stopping inside each fit uses an inner split of that fold's
  training rows, never the fold's test rows.  Column filtering (missing rate,
  constant columns) is learned on training rows only.
* Baselines on the same test set: the development-set median, and ridge
  regression on the same features.

Usage
-----
    python finnbrain_xgb.py --data-dir ../data/FinnBrain_data \
        --out results --n-jobs 8
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import (average_precision_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)
from sklearn.model_selection import (RepeatedStratifiedKFold,
                                     StratifiedShuffleSplit, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

HERE = Path(__file__).resolve().parent      # the finnbrain/ folder

# --------------------------------------------------------------------------
# Data layout (Data_REQ1350_260526_*.xlsx)
# --------------------------------------------------------------------------

FILE_STEM = "Data_REQ1350_260526_"
ID_COL = "ID"
TARGET = "RVKOT_YHD"           # gestational age at birth, weeks + days/7
PRETERM_COL = "preterm"        # == (RVKOT_YHD < 37); used only as a check
PRETERM_WEEKS = 37.0
MISSING_STRINGS = {"#NULL!", ""}   # SPSS export writes missing cells as #NULL!

# questionnaire waves: file suffix -> week the questionnaire is answered
WAVES = {"GW14": 14, "GW24": 24, "GW34": 34}

# Baseline variables from the OTHER file, available by week 14.
#   per5_rp1mo, per19_8_rp1mo  - items from the week-14 questionnaire
#   ABMI                       - maternal BMI
#   tupakointi_ra_mo           - smoking (register), nominal -> one-hot
BASELINE = ["per5_rp1mo", "per19_8_rp1mo", "ABMI"]
NOMINAL = ["tupakointi_ra_mo"]
# Timing unknown until checked against the codebook.  PE (pre-eclampsia) is
# usually diagnosed after week 20, often close to delivery, and is a leading
# cause of planned preterm delivery, so it may carry outcome information.
UNCERTAIN = ["PE", "rdiago244"]

LANDMARKS = [14, 24, 34]
WAVE_ANSWERED_MIN = 0.5        # share of a wave's items that must be present
MAX_MISSING_TRAIN = 0.5        # drop a column if > 50% missing in training rows

XGB_FIXED = dict(n_estimators=3000, objective="reg:squarederror",
                 eval_metric="mae", tree_method="hist",
                 early_stopping_rounds=100)
PARAM_SPACE = {
    "max_depth": [2, 3, 4, 6],
    "min_child_weight": [1, 5, 10],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.5, 0.7, 1.0],
    "learning_rate": [0.02, 0.05],
    "reg_lambda": [1.0, 5.0, 10.0],
    "reg_alpha": [0.0, 0.1, 1.0],
}


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def to_numeric_strict(df, name):
    """Turn '#NULL!' into NaN; refuse any other text so nothing is silently lost."""
    out = df.copy()
    for c in out.columns:
        if c == ID_COL:
            continue
        s = out[c]
        if s.dtype == object:
            txt = s[s.map(lambda v: isinstance(v, str))]
            bad = set(txt.str.strip()) - MISSING_STRINGS
            if bad:
                sys.exit(f"{name}:{c} has unexpected text values {sorted(bad)[:5]}")
            s = s.where(~s.map(lambda v: isinstance(v, str)), np.nan)
        out[c] = pd.to_numeric(s, errors="raise").astype(float)
    return out


def load(data_dir):
    frames = {}
    for part in ["OTHER", *WAVES]:
        p = Path(data_dir) / f"{FILE_STEM}{part}.xlsx"
        df = pd.read_excel(p, engine="openpyxl")
        if df[ID_COL].duplicated().any():
            sys.exit(f"{p}: duplicate IDs")
        frames[part] = to_numeric_strict(df, part).set_index(ID_COL)
    ids = frames["OTHER"].index
    for part, df in frames.items():
        if not df.index.sort_values().equals(ids.sort_values()):
            sys.exit(f"{part}: IDs differ from the OTHER file")
    other = frames["OTHER"]
    if other[TARGET].isna().any():
        print(f"dropping {other[TARGET].isna().sum()} rows with no gestational age")
        other = other[other[TARGET].notna()]
    chk = (other[TARGET] < PRETERM_WEEKS).astype(int)
    if not (chk == other[PRETERM_COL]).all():
        sys.exit("preterm column disagrees with RVKOT_YHD < 37")
    waves = {w: frames[w].loc[other.index] for w in WAVES}
    return other, waves


def baseline_features(other, include_uncertain):
    cols = BASELINE + (UNCERTAIN if include_uncertain else [])
    X = other[cols].copy()
    for c in NOMINAL:
        cats = sorted(other[c].dropna().unique())
        for v in cats:
            d = (other[c] == v).astype(float)
            d[other[c].isna()] = np.nan
            X[f"{c}={v:g}"] = d
    return X


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def metrics(y, pred):
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    pre = y < PRETERM_WEEKS
    out = {"n": len(y), "n_preterm": int(pre.sum()),
           "mae": mean_absolute_error(y, pred),
           "rmse": float(np.sqrt(mean_squared_error(y, pred))),
           "r2": r2_score(y, pred),
           "mae_preterm": mean_absolute_error(y[pre], pred[pre]) if pre.any() else np.nan,
           "mae_term": mean_absolute_error(y[~pre], pred[~pre]),
           "pred_sd": float(pred.std()), "true_sd": float(y.std())}
    # preterm ranking: a lower predicted GA should mean higher preterm risk
    if 0 < pre.sum() < len(y):
        out["auroc"] = roc_auc_score(pre, -pred)
        out["pr_auc"] = average_precision_score(pre, -pred)
        flag = pred < PRETERM_WEEKS
        out["sens_pred_lt37"] = float(flag[pre].mean())
        out["spec_pred_lt37"] = float((~flag[~pre]).mean())
    else:
        out.update(auroc=np.nan, pr_auc=np.nan, sens_pred_lt37=np.nan,
                   spec_pred_lt37=np.nan)
    out["preterm_rate"] = float(pre.mean())
    return out


def bootstrap_ci(y, pred, n_boot, seed, keys=("mae", "mae_preterm", "auroc", "pr_auc")):
    """Percentile 95% CI, resampling preterm and term rows separately."""
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    pos, neg = np.where(y < PRETERM_WEEKS)[0], np.where(y >= PRETERM_WEEKS)[0]
    vals = {k: [] for k in keys}
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        m = metrics(y[i], pred[i])
        for k in keys:
            vals[k].append(m[k])
    return {f"{k}_ci": [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
            for k, v in vals.items()}


# --------------------------------------------------------------------------
# Model fitting
# --------------------------------------------------------------------------

def keep_columns(Xtr):
    """Columns learned from training rows only: <= 50% missing, not constant."""
    miss = Xtr.isna().mean()
    nun = Xtr.nunique(dropna=True)
    return Xtr.columns[(miss <= MAX_MISSING_TRAIN) & (nun > 1)].tolist()


def fit_xgb(Xtr, ytr, params, seed, n_jobs):
    """Fit with early stopping on an inner 15% split of the training rows."""
    cols = keep_columns(Xtr)
    strat = (ytr < PRETERM_WEEKS).astype(int)
    fit_i, es_i = next(StratifiedShuffleSplit(1, test_size=0.15, random_state=seed)
                       .split(Xtr, strat))
    m = XGBRegressor(**XGB_FIXED, **params, random_state=seed, n_jobs=n_jobs)
    m.fit(Xtr.iloc[fit_i][cols], ytr[fit_i],
          eval_set=[(Xtr.iloc[es_i][cols], ytr[es_i])], verbose=False)
    return m, cols


def predict(m, cols, X):
    return m.predict(X[cols], iteration_range=(0, m.best_iteration + 1))


def cv_search(X, y, configs, a, landmark):
    strat = (y < PRETERM_WEEKS).astype(int)
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=a.cv_repeats,
                                   random_state=a.seed)
    splits = list(rskf.split(X, strat))
    rows, oof_best = [], None
    best_score = np.inf
    for ci, params in enumerate(configs):
        t0 = time.time()
        oof = np.zeros((a.cv_repeats, len(y)))
        iters, fold_mae = [], []
        for si, (tr, te) in enumerate(splits):
            m, cols = fit_xgb(X.iloc[tr], y[tr], params, a.seed + si, a.n_jobs)
            p = predict(m, cols, X.iloc[te])
            oof[si // 5, te] = p
            iters.append(m.best_iteration + 1)
            fold_mae.append(mean_absolute_error(y[te], p))
        # pool each repeat's out-of-fold predictions, then average the repeats
        per_rep = [metrics(y, oof[r]) for r in range(a.cv_repeats)]
        agg = {k: float(np.mean([pr[k] for pr in per_rep]))
               for k in ["mae", "rmse", "r2", "mae_preterm", "mae_term",
                         "auroc", "pr_auc"]}
        row = {"config": ci, **params, **{f"cv_{k}": v for k, v in agg.items()},
               "cv_mae_fold_sd": float(np.std(fold_mae)),
               "median_best_iter": int(np.median(iters))}
        rows.append(row)
        if agg["mae"] < best_score:
            best_score, oof_best = agg["mae"], oof.mean(0)
        print(f"  L{landmark} config {ci + 1}/{len(configs)}  cv MAE {agg['mae']:.3f}  "
              f"AUROC {agg['auroc']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(rows), oof_best


def sample_configs(n, seed):
    rnd = random.Random(seed)
    keys = list(PARAM_SPACE)
    seen, out = set(), []
    while len(out) < n:
        c = tuple(rnd.choice(PARAM_SPACE[k]) for k in keys)
        if c not in seen:
            seen.add(c)
            out.append(dict(zip(keys, c)))
    return out


# --------------------------------------------------------------------------
# One landmark
# --------------------------------------------------------------------------

def run_landmark(L, other, waves, base, test_ids, a, out):
    ga = other[TARGET]
    used_waves = [w for w, wk in WAVES.items() if wk <= L]
    current = [w for w, wk in WAVES.items() if wk == L][0]

    answered = waves[current].notna().mean(1) >= WAVE_ANSWERED_MIN
    ongoing = ga > L
    elig = other.index[answered & ongoing]
    flow = {"all": len(other), "answered_wave": int(answered.sum()),
            "answered_and_ongoing": len(elig),
            "excluded_born_by_L": int((answered & ~ongoing).sum())}

    X = pd.concat([base] + [waves[w] for w in used_waves], axis=1).loc[elig]
    y = ga.loc[elig].to_numpy()
    is_test = X.index.isin(list(test_ids))
    Xd, yd, Xt, yt = X[~is_test], y[~is_test], X[is_test], y[is_test]
    flow.update(dev=len(yd), dev_preterm=int((yd < PRETERM_WEEKS).sum()),
                test=len(yt), test_preterm=int((yt < PRETERM_WEEKS).sum()),
                n_candidate_features=X.shape[1])
    print(f"\n=== landmark week {L}: waves {used_waves} ===\n  {flow}", flush=True)

    # --- hyper-parameters by CV on the development set ---
    configs = sample_configs(a.n_configs, a.seed)
    grid, oof = cv_search(Xd, yd, configs, a, L)
    best = grid.sort_values("cv_mae").iloc[0]
    params = {k: best[k] for k in PARAM_SPACE}
    params["max_depth"] = int(params["max_depth"])
    params["min_child_weight"] = int(params["min_child_weight"])

    # --- final model on the whole development set, fixed tree count ---
    cols = keep_columns(Xd)
    final_params = {**{k: v for k, v in XGB_FIXED.items() if k != "early_stopping_rounds"},
                    **params, "n_estimators": int(best["median_best_iter"])}
    model = XGBRegressor(**final_params, random_state=a.seed, n_jobs=a.n_jobs)
    model.fit(Xd[cols], yd)
    pred = model.predict(Xt[cols])

    # --- baselines on the same test rows ---
    med = np.full(len(yt), np.median(yd))
    ridge = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          RidgeCV(alphas=np.logspace(-2, 4, 25)))
    ridge.fit(Xd[cols], yd)
    pred_ridge = ridge.predict(Xt[cols])

    res = {}
    for name, p in [("xgboost", pred), ("ridge", pred_ridge), ("median", med)]:
        m = metrics(yt, p)
        if name != "median":
            m.update(bootstrap_ci(yt, p, a.n_boot, a.seed))
        res[name] = m
    res["xgboost_cv_dev"] = {k.replace("cv_", ""): best[k] for k in best.index
                             if k.startswith("cv_")}

    # --- write ---
    d = out / f"week{L}"
    d.mkdir(parents=True, exist_ok=True)
    grid.sort_values("cv_mae").to_csv(d / "cv_search.csv", index=False)
    pd.DataFrame({"ID": Xt.index, "ga_true": yt, "pred_xgb": pred,
                  "pred_ridge": pred_ridge,
                  "preterm_true": (yt < PRETERM_WEEKS).astype(int)}
                 ).to_csv(d / "test_predictions.csv", index=False)
    pd.DataFrame({"ID": Xd.index, "ga_true": yd, "oof_pred_xgb": oof}
                 ).to_csv(d / "dev_oof_predictions.csv", index=False)
    gain = model.get_booster().get_score(importance_type="total_gain")
    imp = pd.DataFrame({"feature": cols,
                        "total_gain": [gain.get(c, 0.0) for c in cols]})
    imp["share"] = imp.total_gain / imp.total_gain.sum()
    imp.sort_values("total_gain", ascending=False).to_csv(d / "feature_importance.csv",
                                                          index=False)
    (d / "result.json").write_text(json.dumps(
        {"landmark_week": L, "waves_used": used_waves, "flow": flow,
         "n_features_used": len(cols), "best_params": params,
         "n_estimators": final_params["n_estimators"], "results": res},
        indent=2, default=float))
    return {"flow": flow, "res": res, "yt": yt, "pred": pred,
            "n_features": len(cols), "imp": imp}


def source_of(feature):
    """Which questionnaire wave a feature comes from (by its name suffix)."""
    for suffix, label in (("_rp1mo", "week 14"), ("_rp2mo", "week 24"),
                          ("_rp3mo", "week 34")):
        if feature.endswith(suffix):
            return label
    return "background"


def importance_figure(out, runs, top_k):
    """Top-k features by share of total gain, one panel per landmark model."""
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(HERE))
    import viz_style as vs
    t = vs.apply("light")
    colors = {"background": t["series"][3], "week 14": t["series"][0],
              "week 24": t["series"][2], "week 34": t["series"][1]}
    fig, axes = plt.subplots(1, len(runs), figsize=(5.2 * len(runs), 0.32 * top_k + 1.6))
    tabs = []
    for ax, (L, r) in zip(np.atleast_1d(axes), runs.items()):
        top = r["imp"].sort_values("share", ascending=False).head(top_k).iloc[::-1]
        src = top.feature.map(source_of)
        ax.barh(range(len(top)), 100 * top.share, color=src.map(colors).tolist(), height=0.7)
        ax.set_yticks(range(len(top)), top.feature, fontsize=7)
        ax.set_xlabel("share of total gain (%)")
        rest = 100 * (1 - top.share.sum())
        ax.set_title(f"Week {L} model, top {len(top)} of {r['n_features']}\n"
                     f"(remaining features: {rest:.0f}% of gain)", fontsize=10, loc="left")
        ax.grid(axis="y", visible=False)
        tabs.append(top.iloc[::-1].assign(landmark=L, source=src.iloc[::-1].to_numpy()))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    fig.legend(handles, list(colors), loc="lower center", ncol=len(colors),
               fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    vs.save(fig, out / "figures", "feature_importance",
            pd.concat(tabs)[["landmark", "feature", "source", "total_gain", "share"]])


def figure(out, runs):
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(HERE))
    import viz_style as vs
    t = vs.apply("light")
    fig, axes = plt.subplots(1, len(runs), figsize=(5 * len(runs), 4.8), sharey=True)
    for ax, (L, r) in zip(np.atleast_1d(axes), runs.items()):
        pre = r["yt"] < PRETERM_WEEKS
        ax.scatter(r["yt"][~pre], r["pred"][~pre], s=12, color=t["series"][0],
                   alpha=0.6, label="term")
        ax.scatter(r["yt"][pre], r["pred"][pre], s=22, color=t["series"][1],
                   marker="^", label="preterm")
        lo, hi = r["yt"].min() - 0.5, r["yt"].max() + 0.5
        ax.plot([lo, hi], [lo, hi], color=t["muted"], lw=1)
        ax.axvline(PRETERM_WEEKS, color=t["muted"], lw=0.6, ls="--")
        ax.axhline(PRETERM_WEEKS, color=t["muted"], lw=0.6, ls="--")
        m = r["res"]["xgboost"]
        ax.set_title(f"Week {L} model: MAE {m['mae']:.2f}, AUROC {m['auroc']:.2f}",
                     fontsize=10, loc="left")
        ax.set_xlabel("true gestational age (weeks)")
    np.atleast_1d(axes)[0].set_ylabel("predicted gestational age (weeks)")
    np.atleast_1d(axes)[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    tab = pd.concat([pd.DataFrame({"landmark": L, "ga_true": r["yt"], "pred": r["pred"]})
                     for L, r in runs.items()])
    vs.save(fig, out / "figures", "test_pred_vs_true", tab)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", default=str(HERE.parent / "data" / "FinnBrain_data"))
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--landmarks", type=int, nargs="+", default=LANDMARKS,
                    choices=LANDMARKS)
    ap.add_argument("--n-configs", type=int, default=20,
                    help="random hyper-parameter settings tried per landmark")
    ap.add_argument("--cv-repeats", type=int, default=3)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--top-k", type=int, default=20,
                    help="features shown per panel in the importance plot")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--include-uncertain", action="store_true",
                    help=f"also use {UNCERTAIN} (timing not yet confirmed)")
    a = ap.parse_args()

    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(a.seed)
    random.seed(a.seed)

    other, waves = load(a.data_dir)
    base = baseline_features(other, a.include_uncertain)
    pre = (other[TARGET] < PRETERM_WEEKS).astype(int)
    print(f"rows {len(other)}, preterm {pre.sum()} ({100 * pre.mean():.1f}%), "
          f"baseline features {list(base.columns)}")

    # lock-box test set: drawn once over all IDs, shared by every landmark
    _, test_ids = train_test_split(other.index.to_numpy(), test_size=a.test_size,
                                   stratify=pre, random_state=a.seed)

    runs = {}
    for L in a.landmarks:
        runs[L] = run_landmark(L, other, waves, base, set(test_ids), a, out)

    rows = []
    for L, r in runs.items():
        for model, m in r["res"].items():
            rows.append({"landmark_week": L, "model": model,
                         "n_features": r["n_features"], **r["flow"],
                         **{k: v for k, v in m.items()}})
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "summary.csv", index=False)
    (out / "config.json").write_text(json.dumps({
        **vars(a), "baseline": BASELINE, "nominal": NOMINAL,
        "uncertain_excluded": [] if a.include_uncertain else UNCERTAIN,
        "wave_answered_min": WAVE_ANSWERED_MIN, "max_missing_train": MAX_MISSING_TRAIN,
        "xgb_fixed": XGB_FIXED, "param_space": PARAM_SPACE,
        "xgboost": xgboost.__version__, "sklearn": sklearn.__version__,
        "pandas": pd.__version__, "python": sys.version.split()[0]}, indent=2))

    print("\n================ TEST SET (used once) ================")
    for L, r in runs.items():
        f = r["flow"]
        print(f"\nWeek {L} model  (test n={f['test']}, preterm={f['test_preterm']}; "
              f"{r['n_features']} features)")
        for name in ["xgboost", "ridge", "median"]:
            m = r["res"][name]
            ci = (f"  MAE CI [{m['mae_ci'][0]:.2f}, {m['mae_ci'][1]:.2f}]"
                  f"  AUROC CI [{m['auroc_ci'][0]:.2f}, {m['auroc_ci'][1]:.2f}]"
                  if "mae_ci" in m else "")
            print(f"  {name:8s} MAE {m['mae']:.3f}  RMSE {m['rmse']:.3f}  R2 {m['r2']:.3f}"
                  f"  MAE-preterm {m['mae_preterm']:.2f}  MAE-term {m['mae_term']:.2f}"
                  f"  AUROC {m['auroc']:.3f}  PR-AUC {m['pr_auc']:.3f}"
                  f" (prevalence {m['preterm_rate']:.3f}){ci}")
        cv = r["res"]["xgboost_cv_dev"]
        print(f"  xgboost dev-CV: MAE {cv['mae']:.3f}  AUROC {cv['auroc']:.3f}")

    figure(out, runs)
    importance_figure(out, runs, a.top_k)
    print(f"\ndone in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
