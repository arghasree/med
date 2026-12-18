#!/usr/bin/env python
"""
FinnBrain week 14: logistic classifier, preterm (< 37 wk) vs term.

Rows are the same as finnbrain_eda_week14.py / finnbrain_mlp_week14.py: women
who answered >= 50% of the week-14 questionnaire with GA > 14.  --min-ga 32
(default) also drops births before 32 wk, so preterm = 32..<37 wk.
Split: same lock-box test set (20% of all IDs, stratified on preterm, seed 0),
drawn on the full cohort before the GA filter.

Preprocessing (fit on training rows only): drop columns > 50% missing or
constant, median impute, standardize, PCA.

Models (class_weight="balanced", because only ~4% of births are preterm):
  * full  -- L2 logistic on all standardized features; C picked by stratified
             5-fold CV (ROC AUC) on the training rows.
  * pc2   -- logistic on PC1 + PC2 only.  Its boundary is a line in the PCA
             plane, which is the boundary drawn in the figure.  The full model's
             boundary is a hyperplane in ~106 dimensions and has no faithful 2-D
             picture, so for it we show the score distributions instead.

Features (--features):
  * items  (default) -- every GW14 item, as before.
  * scores -- each questionnaire's published total / subscale score replaces
              its items (see SCALES below); instruments without a published
              total (BNSQ, daily hassles, per) stay as items.  A score is the
              mean of the answered items x number of items (prorated) when
              >= --min-answered of its items are present, else missing.

Outputs: results_logreg/week14_ga32plus[_scores]/

    python finnbrain_logreg_week14.py --data-dir ../data/FinnBrain_data
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from finnbrain_xgb import (MAX_MISSING_TRAIN, PRETERM_WEEKS, TARGET,  # noqa: E402
                           WAVE_ANSWERED_MIN, baseline_features, load)
import viz_style as vs                                                 # noqa: E402
import matplotlib.pyplot as plt                                        # noqa: E402
from matplotlib.colors import LinearSegmentedColormap                  # noqa: E402

# --------------------------------------------------------------------------
# Published scale scores.  Raw codings verified on the data (scratch_checks/):
#   EPDS 1-4, SCL/CDrisk/QoL/PRAQ 1-5, AIS/TADS 0-4|0-3.
#   item spec: (item number, transform) where transform maps the raw value
#   to the published 0-based (or 1-based for QoL) item score.
# --------------------------------------------------------------------------
def _items(prefix, nums, f, suffix="_rp1mo"):
    return [(f"{prefix}{n}{suffix}", f) for n in nums]


UP1 = lambda v: v - 1          # 1-based raw -> 0-based score
REV4 = lambda v: 4 - v         # 1-4 raw, reverse keyed -> 0-3  (EPDS);  0-4 raw -> 4-0 (TADS)
ID = lambda v: v

SCALES = {
    # EPDS: items 1, 2, 4 forward, 3 and 5-10 reverse keyed; total 0-30
    "EPDS_total": _items("EPDS", [1, 2, 4], UP1) + _items("EPDS", [3, 5, 6, 7, 8, 9, 10], REV4),
    # SCL-90 anxiety subscale (10 items), 0-4 each; total 0-40
    "SCL_anxiety_total": _items("SCL", range(1, 11), UP1),
    # CD-RISC-10, 0-4 each; total 0-40
    "CDRISC10_total": _items("CDrisk", range(1, 11), UP1),
    # EUROHIS-QOL-8, 1-5 each; total 8-40
    "EUROHIS_QOL8_total": _items("QoL", range(1, 9), ID),
    # AIS: only items 4, 6, 7 of 8 were collected -> PARTIAL sum 0-9, not the published total
    "AIS_partial_items4_6_7": _items("AIS", [4, 6, 7], ID),
    # PRAQ (11 items, 1-5); ~80% missing, so the 50% rule will normally drop it
    "PRAQ_total": _items("PRAQ", range(1, 12), ID, suffix="_YHD_rp1mo"),
    # TADS core subscales, 0-4 each.  EN key confirmed (items 5, 8, 13, 21, 40; positively
    # worded -> reversed).  Other subscales: column blocks of the delivered file, as chosen
    # by the user (unverified against the published key).  PA has only 3 of 5 items.
    "TADS_emotional_neglect": _items("TADS", [5, 8, 13, 21, 40], REV4),
    "TADS_emotional_abuse": _items("TADS", [10, 12, 14, 26, 32], ID),
    "TADS_physical_neglect": _items("TADS", [1, 31], REV4) + _items("TADS", [6, 9, 16], ID),
    "TADS_physical_abuse": _items("TADS", [42, 20, 24], ID),
    "TADS_sexual_abuse": _items("TADS", [22, 25, 30, 33, 41], ID),
}


def scale_scores(W, min_answered):
    """Replace scored instruments in the GW14 frame W by their scale scores."""
    used, out = set(), {}
    for name, spec in SCALES.items():
        cols = [c for c, _ in spec]
        miss = [c for c in cols if c not in W.columns]
        if miss:
            sys.exit(f"{name}: items not in data: {miss}")
        S = pd.DataFrame({c: f(W[c]) for c, f in spec})
        frac = S.notna().mean(1)
        out[name] = (S.mean(1) * len(cols)).where(frac >= min_answered)
        used |= set(cols)
    dup = [c for c in used if sum(c in [x for x, _ in sp] for sp in SCALES.values()) > 1]
    if dup:
        sys.exit(f"items used in more than one scale: {dup}")
    rest = [c for c in W.columns if c not in used]
    return pd.concat([pd.DataFrame(out, index=W.index), W[rest]], axis=1)


# P(preterm): blue (term) <-> neutral <-> orange (preterm), matching point colours
CMAP_P = LinearSegmentedColormap.from_list(
    "p", ["#2a78d6", "#9ec5f4", "#f0efec", "#f6b89c", "#eb6834"])


def metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"n": int(len(y)), "n_preterm": int(y.sum()),
            "roc_auc": float(roc_auc_score(y, p)),
            "average_precision": float(average_precision_score(y, p)),
            "prevalence": float(y.mean()),
            "balanced_accuracy": float(balanced_accuracy_score(y, yhat)),
            "sensitivity": float(tp / max(tp + fn, 1)),
            "specificity": float(tn / max(tn + fp, 1)),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", default=str(HERE.parent / "data" / "FinnBrain_data"))
    ap.add_argument("--out", default=str(HERE / "results_logreg" / "week14_ga32plus"))
    ap.add_argument("--min-ga", type=float, default=32.0)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", choices=["items", "scores"], default="items")
    ap.add_argument("--min-answered", type=float, default=0.8,
                    help="share of a scale's items needed to compute its score")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"
    t = vs.apply("light")
    c_term, c_pre = t["series"][0], t["series"][1]

    # ---------------- rows, split -----------------------------------------
    other, waves = load(a.data_dir)
    W14 = waves["GW14"]
    if a.features == "scores":
        W14 = scale_scores(W14, a.min_answered)
    X_all = pd.concat([baseline_features(other, include_uncertain=False), W14], axis=1)
    if a.features == "scores":
        A = W14[waves["GW14"].notna().mean(1) >= WAVE_ANSWERED_MIN]
        A[list(SCALES)].describe().T.assign(
            pct_missing=100 * A[list(SCALES)].isna().mean(),
            n_items=[len(v) for v in SCALES.values()]).round(2) \
            .to_csv(out / "scale_scores_summary.csv")
        print(pd.read_csv(out / "scale_scores_summary.csv").to_string(index=False))
    y_ga = other[TARGET]
    answered = waves["GW14"].notna().mean(1) >= WAVE_ANSWERED_MIN
    pre_all = (y_ga < PRETERM_WEEKS).astype(int)
    _, test_ids = train_test_split(other.index.to_numpy(), test_size=a.test_size,
                                   stratify=pre_all, random_state=a.seed)
    is_test = other.index.isin(test_ids)
    rows = answered & (y_ga > 14) & (y_ga >= a.min_ga)
    tr, te = rows & ~is_test, rows & is_test
    Xtr, Xte = X_all[tr], X_all[te]
    ytr, yte = pre_all[tr].to_numpy(), pre_all[te].to_numpy()
    print(f"train {len(ytr)} ({ytr.sum()} preterm), test {len(yte)} ({yte.sum()} preterm)")

    # ---------------- preprocessing (train only) ---------------------------
    miss = Xtr.isna().mean()
    keep = Xtr.columns[(miss <= MAX_MISSING_TRAIN) & (Xtr.nunique() > 1)]
    prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(Xtr[keep])
    Ztr, Zte = prep.transform(Xtr[keep]), prep.transform(Xte[keep])
    pca = PCA(random_state=0).fit(Ztr)
    Str, Ste = pca.transform(Ztr), pca.transform(Zte)
    evr = pca.explained_variance_ratio_

    cv = StratifiedKFold(5, shuffle=True, random_state=a.seed)

    # ---------------- full model -------------------------------------------
    Cs = np.logspace(-4, 1, 16)
    full = LogisticRegressionCV(Cs=Cs, cv=cv, scoring="roc_auc", class_weight="balanced",
                                max_iter=5000).fit(Ztr, ytr)
    C_best = float(full.C_[0])
    full_fixed = LogisticRegression(C=C_best, class_weight="balanced", max_iter=5000)
    p_full_oof = cross_val_predict(full_fixed, Ztr, ytr, cv=cv, method="predict_proba")[:, 1]
    p_full_tr, p_full_te = full.predict_proba(Ztr)[:, 1], full.predict_proba(Zte)[:, 1]
    cv_auc = full.scores_[1].mean(0)

    # ---------------- 2-PC model -------------------------------------------
    pc2 = LogisticRegression(class_weight="balanced", max_iter=5000).fit(Str[:, :2], ytr)
    p_pc2_oof = cross_val_predict(LogisticRegression(class_weight="balanced", max_iter=5000),
                                  Str[:, :2], ytr, cv=cv, method="predict_proba")[:, 1]
    p_pc2_tr, p_pc2_te = pc2.predict_proba(Str[:, :2])[:, 1], pc2.predict_proba(Ste[:, :2])[:, 1]

    res = {
        "features": a.features,
        "rows": {"min_ga": a.min_ga, "n_train": int(len(ytr)), "n_train_preterm": int(ytr.sum()),
                 "n_test": int(len(yte)), "n_test_preterm": int(yte.sum()),
                 "n_features": int(len(keep)), "features_used": list(map(str, keep)),
                 "dropped_features": sorted(set(X_all.columns) - set(keep))},
        "full": {"C": C_best, "cv_auc_by_C": dict(zip([f"{c:.2e}" for c in Cs],
                                                     np.round(cv_auc, 4).tolist())),
                 "train_fit": metrics(ytr, p_full_tr), "train_cv_oof": metrics(ytr, p_full_oof),
                 "test": metrics(yte, p_full_te)},
        "pc2": {"coef_pc1": float(pc2.coef_[0, 0]), "coef_pc2": float(pc2.coef_[0, 1]),
                "intercept": float(pc2.intercept_[0]),
                "pc1_pc2_explained_var": [float(evr[0]), float(evr[1])],
                "train_fit": metrics(ytr, p_pc2_tr), "train_cv_oof": metrics(ytr, p_pc2_oof),
                "test": metrics(yte, p_pc2_te)},
    }
    coefs = pd.DataFrame({"feature": keep, "coef_std": full.coef_[0]})
    coefs = coefs.reindex(coefs.coef_std.abs().sort_values(ascending=False).index)
    coefs.to_csv(out / "full_model_coefficients.csv", index=False)
    pd.DataFrame({"ID": np.r_[Xtr.index, Xte.index],
                  "split": ["train"] * len(ytr) + ["test"] * len(yte),
                  "ga": np.r_[y_ga[tr], y_ga[te]], "preterm": np.r_[ytr, yte],
                  "PC1": np.r_[Str[:, 0], Ste[:, 0]], "PC2": np.r_[Str[:, 1], Ste[:, 1]],
                  "p_full": np.r_[p_full_oof, p_full_te], "p_pc2": np.r_[p_pc2_oof, p_pc2_te],
                  }).to_csv(out / "predictions.csv", index=False)
    (out / "results.json").write_text(json.dumps(res, indent=2))

    # ======================= figures =======================================
    cohort = f"GA >= {a.min_ga:g} wk; preterm = {a.min_ga:g}-<{PRETERM_WEEKS:g} wk"
    if a.features == "scores":
        cohort += "; scale scores"
    splits = [("Training", Str, ytr), ("Test", Ste, yte)]

    # 1. decision boundary of the PC1+PC2 logistic in the PCA plane
    allS = np.r_[Str[:, :2], Ste[:, :2]]
    lo, hi = np.percentile(allS, 0.5, 0), np.percentile(allS, 99.8, 0)
    pad = 0.08 * (hi - lo); lo, hi = lo - pad, hi + pad
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 300), np.linspace(lo[1], hi[1], 300))
    gp = pc2.predict_proba(np.c_[gx.ravel(), gy.ravel()])[:, 1].reshape(gx.shape)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.4), sharex=True, sharey=True)
    for ax, (name, S, y) in zip(axes, splits):
        cf = ax.contourf(gx, gy, gp, levels=np.linspace(0, 1, 21), cmap=CMAP_P, alpha=0.55,
                         vmin=0, vmax=1)
        cs = ax.contour(gx, gy, gp, levels=[0.5], colors=[t["primary"]], linewidths=1.6)
        ax.clabel(cs, fmt={0.5: "P = 0.5"}, fontsize=7.5)
        ax.scatter(S[y == 0, 0], S[y == 0, 1], s=7, alpha=0.45, color=c_term, linewidths=0,
                   label=f"term (n={int((y == 0).sum())})")
        ax.scatter(S[y == 1, 0], S[y == 1, 1], s=28, marker="^", color=c_pre,
                   edgecolors=t["surface"], linewidths=0.6, label=f"preterm (n={int(y.sum())})")
        m = res["pc2"]["test" if name == "Test" else "train_fit"]
        ax.set_title(f"{name}: ROC AUC {m['roc_auc']:.3f}, sens {m['sensitivity']:.2f}, "
                     f"spec {m['specificity']:.2f}", fontsize=10)
        ax.set_xlabel(f"PC1 ({100 * evr[0]:.1f}% of variance)")
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
        ax.legend(fontsize=8, loc="upper left")
    axes[0].set_ylabel(f"PC2 ({100 * evr[1]:.1f}% of variance)")
    cb = fig.colorbar(cf, ax=axes, fraction=0.025, pad=0.01, ticks=[0, 0.25, 0.5, 0.75, 1])
    cb.set_label("P(preterm), logistic on PC1 + PC2")
    fig.suptitle(f"Week 14 logistic decision boundary in PCA space ({cohort})",
                 x=0.06, ha="left", fontsize=12, fontweight="semibold")
    vs.save(fig, fig_dir, "decision_boundary_pca",
            pd.read_csv(out / "predictions.csv")[["ID", "split", "preterm", "PC1", "PC2", "p_pc2"]])

    # 2. predicted-probability distributions, train vs test, both classes, both models
    bins = np.linspace(0, 1, 26)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), sharex=True)
    rows_ = [("full", f"All {len(keep)} features (C = {C_best:.2g})", p_full_oof, p_full_te),
             ("pc2", "PC1 + PC2 only", p_pc2_oof, p_pc2_te)]
    for r, (key, label, ptr, pte) in enumerate(rows_):
        for c, (name, p, y, mkey) in enumerate([("Training (5-fold CV, out-of-fold)", ptr, ytr,
                                                 "train_cv_oof"),
                                                ("Test", pte, yte, "test")]):
            ax = axes[r, c]
            for cls, col, lab in [(0, c_term, "term"), (1, c_pre, "preterm")]:
                ax.hist(p[y == cls], bins=bins, density=True, histtype="stepfilled", alpha=0.35,
                        color=col)
                ax.hist(p[y == cls], bins=bins, density=True, histtype="step", lw=1.6, color=col,
                        label=f"{lab} (n={int((y == cls).sum())}, median {np.median(p[y == cls]):.2f})")
            ax.axvline(0.5, color=t["muted"], lw=0.9, ls="--")
            m = res[key][mkey]
            ax.set_title(f"{label} -- {name}\nROC AUC {m['roc_auc']:.3f}, "
                         f"bal. acc {m['balanced_accuracy']:.2f}", fontsize=9.5)
            ax.legend(fontsize=7.5, loc="upper right")
            if c == 0:
                ax.set_ylabel("density")
            if r == 1:
                ax.set_xlabel("predicted P(preterm)")
    fig.suptitle(f"Week 14 logistic: score distributions by class ({cohort})",
                 x=0.06, ha="left", fontsize=12, fontweight="semibold")
    fig.tight_layout()
    vs.save(fig, fig_dir, "score_distributions",
            pd.read_csv(out / "predictions.csv")[["ID", "split", "preterm", "p_full", "p_pc2"]])

    # 3. PC1 / PC2 feature distributions, train vs test, both classes
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.6))
    for r, j in enumerate([0, 1]):
        b = np.linspace(lo[j], hi[j], 35)
        for c, (name, S, y) in enumerate(splits):
            ax = axes[r, c]
            for cls, col, lab in [(0, c_term, "term"), (1, c_pre, "preterm")]:
                v = S[y == cls, j]
                ax.hist(v, bins=b, density=True, histtype="stepfilled", alpha=0.35, color=col)
                ax.hist(v, bins=b, density=True, histtype="step", lw=1.6, color=col,
                        label=f"{lab} (n={len(v)}, mean {v.mean():+.2f})")
            ax.set_title(f"{name}: PC{j + 1}", fontsize=10)
            ax.set_xlabel(f"PC{j + 1} score"); ax.legend(fontsize=7.5)
            if c == 0:
                ax.set_ylabel("density")
    fig.suptitle(f"Week 14: PC1 and PC2 by class, training vs test ({cohort})",
                 x=0.06, ha="left", fontsize=12, fontweight="semibold")
    fig.tight_layout()
    vs.save(fig, fig_dir, "pc_distributions",
            pd.read_csv(out / "predictions.csv")[["ID", "split", "preterm", "PC1", "PC2"]])

    # 4. ROC curves
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, (key, label, ptr, pte) in zip(axes, rows_):
        for name, y, p, col in [("train CV", ytr, ptr, t["series"][0]),
                                ("test", yte, pte, t["series"][1])]:
            fpr, tpr, _ = roc_curve(y, p)
            ax.plot(fpr, tpr, color=col, label=f"{name}: AUC {roc_auc_score(y, p):.3f}")
        ax.plot([0, 1], [0, 1], color=t["muted"], lw=0.8, ls="--")
        ax.set_title(label, fontsize=10); ax.set_xlabel("1 - specificity")
        ax.legend(fontsize=8, loc="lower right"); ax.set_aspect("equal")
    axes[0].set_ylabel("sensitivity")
    fig.suptitle(f"Week 14 logistic: ROC ({cohort})", x=0.06, ha="left",
                 fontsize=12, fontweight="semibold")
    fig.tight_layout()
    vs.save(fig, fig_dir, "roc", None)

    print(json.dumps({k: v for k, v in res.items() if k != "rows"} | {"rows": {
        k: v for k, v in res["rows"].items() if k != "dropped_features"}}, indent=2))


if __name__ == "__main__":
    main()
