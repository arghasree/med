#!/usr/bin/env python
"""
How does the fixed hold-out test set compare with the 55 CV training sets, and
how do those training sets compare with one another?

Sets involved
-------------
* H     - the fixed 27-row hold-out test set, `processed_with_val/splits/test.npz`
          (`idx.npy`; seed-2 stratified split from data_preprocess.py).
* T_pk  - the outer training set of partition p, fold k: every row not in that
          fold's test indices.  11 partitions x 5 folds = 55 sets, read from
          `results/auc/config.json` (see that file: `main`, `rep0`..`rep9`).
* POOL  - the 108 rows not in H (= the official train + val rows).  Included as
          a reference "training set" in every table.

Each T_pk holds roughly 21 of H's 27 rows, so comparing H against T_pk as-is
partly compares H against itself.  Two views are therefore reported:
  disjoint  T_pk minus H   (~86 rows; the PRIMARY view, used for the classifier
                            test and for the performance link)
  full      T_pk as-is     (108 rows; descriptive only)

Part 1 - hold-out vs each training set
  per feature  signed SMD (holdout - train, pooled SD) and total-variation
               distance (TVD) between the category proportions.  Features are
               integer codes (education/income 1-5, items 0-2), so TVD is exact.
  target       GA Wasserstein-1 distance (days), KS statistic, preterm-share
               difference, and GA W1 within the preterm rows only.
  joint        classifier two-sample test (C2ST): logistic regression told to
               separate H rows from training rows, repeated stratified 5-fold
               out-of-fold AUC, permutation p-value.  0.5 = indistinguishable.
               Disjoint view only (in the full view the shared rows would carry
               both labels).

Part 2 - training sets vs each other (full view, the sets models were fit on)
  For all 1485 pairs: mean |SMD|, mean TVD, GA W1, preterm-share difference,
  and the Jaccard overlap.  Same-partition pairs share 3 of 5 folds, cross-
  partition pairs about 64% of rows, so they get separate nulls.

Null reference (all of Parts 1-2)
  A raw distance on n~27 means little on its own.  Every statistic is compared
  with the same statistic under random stratified sets of the same size and
  preterm count:
    disjoint view   H vs random stratified subsets of POOL
    full view       H vs random stratified 108-row subsets of all 135 rows
    POOL row        random stratified 27-row test sets vs their complement
                    ("is the hold-out itself an unusual split?")
    train pairs     pairs of training sets from fresh StratifiedKFold draws
  The reported p is the upper-tail null fraction (1 + #null >= obs)/(1 + N).
  Per-feature p-values are BH-corrected across the 23 features within each set.

Part 3 - does the shift explain hold-out performance?
  Each disjoint training set (T_pk minus H, no leakage) fits
    * logistic regression (preterm), C tuned by inner stratified 5-fold AUC
    * ridge regression (GA in days), alpha tuned by inner stratified 5-fold MAE
  and is scored on H.  Spearman correlations between the shift scores and the
  hold-out AUC / MAE are reported.  The 55 sets are all subsets of the same 108
  rows, so they are strongly dependent: treat those p-values as optimistic.

Part 4 - PCA view (no model, no target)
  PCA of the standardised features over all 135 rows.  Figure `pca_folds`:
  (a) every row, hold-out vs train+val, by preterm status; (b) centroids of the
  hold-out, the 55 CV test folds and the 55 CV training sets, against centroids
  of random stratified 27-row sets.  Distance of each 27-row centroid from the
  all-row mean gets an upper-tail p against those random sets.

Row order is NPTB (0-91) then PTB (92-134), as fixed by data_preprocess.load_raw.

Usage
-----
    python fold_distribution.py --out results/fold_distribution --n-jobs 8
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from scipy.stats import ks_2samp, spearmanr, wasserstein_distance
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from data_preprocess import (DEFAULT_ITEM_RANGE, EXPECTED_VALUE_RANGES,
                             TARGET_COLUMN, load_raw, make_preterm_label)

warnings.filterwarnings("ignore", category=ConvergenceWarning)

LR_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]       # same grid as results/auc
RIDGE_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
SMD_FLAG = 0.2                                 # conventional "imbalanced" cut


# --------------------------------------------------------------------------
# Data and sets
# --------------------------------------------------------------------------

def load_data(data_dir):
    combined, origin = load_raw(data_dir)
    feats = [c for c in combined.columns if c != TARGET_COLUMN]
    X = combined[feats].to_numpy(dtype=float)
    ga = combined[TARGET_COLUMN].to_numpy(dtype=float)
    pre = make_preterm_label(ga)
    return X, ga, pre, feats


def load_holdout(path, X, ga):
    z = np.load(path, allow_pickle=True)
    H = np.asarray(z["idx"], dtype=int)
    # The stored days and indices must agree with the current row order,
    # otherwise every index below points at the wrong person.
    if not np.allclose(z["y_days"], ga[H]):
        sys.exit(f"{path}: y_days does not match ga[idx] - row order changed?")
    if len(np.unique(H)) != len(H):
        sys.exit(f"{path}: duplicate indices")
    return np.sort(H)


def load_training_sets(path, n):
    parts = json.loads(Path(path).read_text())["partitions"]
    all_idx = np.arange(n)
    sets = []
    for p, folds in parts.items():
        cover = np.concatenate([np.asarray(f, int) for f in folds])
        assert len(cover) == n and len(np.unique(cover)) == n, \
            f"partition {p} is not a partition of {n} rows"
        for k, te in enumerate(folds):
            te = np.asarray(te, int)
            tr = np.setdiff1d(all_idx, te)
            assert len(np.intersect1d(tr, te)) == 0
            sets.append({"set": f"{p}/f{k}", "partition": p, "fold": k, "idx": tr})
    return sets


def mask_of(idx, n):
    m = np.zeros(n, dtype=bool)
    m[idx] = True
    return m


def one_hot(X, feats):
    """Indicator column per (feature, category); `starts` = first column per feature."""
    cols, starts = [], []
    for j, f in enumerate(feats):
        lo, hi = EXPECTED_VALUE_RANGES.get(f, DEFAULT_ITEM_RANGE)
        starts.append(len(cols))
        for c in range(lo, hi + 1):
            cols.append(X[:, j] == c)
    return np.column_stack(cols).astype(float), np.array(starts)


# --------------------------------------------------------------------------
# Distribution statistics (vectorised over many sets at once)
# --------------------------------------------------------------------------

class Stats:
    def __init__(self, X, ga, pre, feats):
        self.X, self.ga, self.pre, self.feats = X, ga, pre, feats
        self.O, self.starts = one_hot(X, feats)
        self.n = len(ga)

    def moments(self, M):
        """M: (m, n) boolean masks -> means, ddof=1 variances, category shares."""
        M = np.atleast_2d(M).astype(float)
        k = M.sum(1, keepdims=True)
        mu = M @ self.X / k
        var = (M @ self.X ** 2 / k - mu ** 2) * k / (k - 1)
        P = M @ self.O / k
        return mu, np.clip(var, 0, None), P

    def feature_dist(self, MA, MB):
        """Row-wise A-vs-B: signed SMD (A - B) and TVD, each (m, n_features)."""
        muA, vA, PA = self.moments(MA)
        muB, vB, PB = self.moments(MB)
        sd = np.sqrt((vA + vB) / 2)
        with np.errstate(invalid="ignore", divide="ignore"):
            smd = np.where(sd > 0, (muA - muB) / sd, 0.0)
        tvd = 0.5 * np.add.reduceat(np.abs(PA - PB), self.starts, axis=1)
        return smd, tvd

    def target_dist(self, a, b):
        """a, b: index arrays.  Returns the four target statistics."""
        ga, pre = self.ga, self.pre
        pa, pb = a[pre[a] == 1], b[pre[b] == 1]
        return {
            "ga_w1": wasserstein_distance(ga[a], ga[b]),
            "ga_ks": ks_2samp(ga[a], ga[b]).statistic,
            "preterm_diff": abs(pre[a].mean() - pre[b].mean()),
            "ga_w1_preterm": (wasserstein_distance(ga[pa], ga[pb])
                              if len(pa) and len(pb) else np.nan),
        }

    def summary(self, smd, tvd):
        a = np.abs(smd)
        return {"mean_abs_smd": a.mean(1), "max_abs_smd": a.max(1),
                "n_feat_smd_gt": (a > SMD_FLAG).sum(1), "mean_tvd": tvd.mean(1)}


SUMMARY_KEYS = ["mean_abs_smd", "max_abs_smd", "n_feat_smd_gt", "mean_tvd"]
TARGET_KEYS = ["ga_w1", "ga_ks", "preterm_diff", "ga_w1_preterm"]


def stratified_subset(rng, pool, pre, n, n_pos):
    pos, neg = pool[pre[pool] == 1], pool[pre[pool] == 0]
    return np.sort(np.concatenate([rng.choice(pos, n_pos, replace=False),
                                   rng.choice(neg, n - n_pos, replace=False)]))


def upper_p(null, obs):
    """(1 + #null >= obs) / (1 + N), column-wise.  null (N, ...), obs (...)."""
    null = np.asarray(null)
    return (1 + (null >= np.asarray(obs) - 1e-12).sum(0)) / (1 + len(null))


def bh(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty_like(q)
    out[order] = np.clip(q, 0, 1)
    return out


# --------------------------------------------------------------------------
# Classifier two-sample test
# --------------------------------------------------------------------------

def _c2st_auc(X, lab, seed, n_rep):
    aucs = []
    for r in range(n_rep):
        oof = np.empty(len(lab))
        skf = StratifiedKFold(5, shuffle=True, random_state=seed + r)
        for tr, te in skf.split(X, lab):
            clf = make_pipeline(MinMaxScaler(), LogisticRegression(
                C=1.0, class_weight="balanced", max_iter=5000))
            clf.fit(X[tr], lab[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(lab, oof))
    return float(np.mean(aucs))


def c2st(X, a, b, seed, n_perm, n_rep):
    """H (a) vs training rows (b); a and b must be disjoint."""
    assert len(np.intersect1d(a, b)) == 0
    Xab = X[np.concatenate([a, b])]
    lab = np.r_[np.ones(len(a)), np.zeros(len(b))].astype(int)
    obs = _c2st_auc(Xab, lab, seed, n_rep)
    rng = np.random.default_rng(seed)
    null = np.array([_c2st_auc(Xab, rng.permutation(lab), seed, n_rep)
                     for _ in range(n_perm)])
    return {"c2st_auc": obs, "c2st_auc_p": upper_p(null, obs).item(),
            "c2st_auc_null_q05": np.quantile(null, 0.05),
            "c2st_auc_null_q95": np.quantile(null, 0.95)}


# --------------------------------------------------------------------------
# Part 3: models fit on the disjoint training sets, scored on H
# --------------------------------------------------------------------------

def fit_and_score(X, ga, pre, tr, H, seed):
    Xtr, gtr, ptr = X[tr], ga[tr], pre[tr]
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    splits = list(skf.split(Xtr, ptr))

    def lr(C):
        return make_pipeline(MinMaxScaler(), LogisticRegression(C=C, max_iter=5000))

    def rg(a):
        return make_pipeline(MinMaxScaler(), Ridge(alpha=a))

    inner_auc = {C: np.mean([roc_auc_score(ptr[te], lr(C).fit(Xtr[t], ptr[t])
                                           .predict_proba(Xtr[te])[:, 1])
                             for t, te in splits]) for C in LR_GRID}
    inner_mae = {a: np.mean([mean_absolute_error(gtr[te], rg(a).fit(Xtr[t], gtr[t])
                                                 .predict(Xtr[te]))
                             for t, te in splits]) for a in RIDGE_GRID}
    C = max(inner_auc, key=inner_auc.get)
    alpha = min(inner_mae, key=inner_mae.get)

    p_h = lr(C).fit(Xtr, ptr).predict_proba(X[H])[:, 1]
    g_h = rg(alpha).fit(Xtr, gtr).predict(X[H])
    err = np.abs(g_h - ga[H])
    return {"lr_C": C, "ridge_alpha": alpha,
            "holdout_auc": roc_auc_score(pre[H], p_h),
            "holdout_mae": err.mean(),
            "holdout_mae_preterm": err[pre[H] == 1].mean(),
            "holdout_mae_term": err[pre[H] == 0].mean()}


# --------------------------------------------------------------------------
# Part 1
# --------------------------------------------------------------------------

def part1(S, sets, H, POOL, a, rng):
    n, pre = S.n, S.pre
    mH = mask_of(H, n)
    feat_rows, set_rows = [], []
    null_cache = {}

    def null_for(view, n_set, n_pos):
        """Null draws of (smd, tvd, summary, target) for one set size."""
        key = (view, n_set, n_pos)
        if key in null_cache:
            return null_cache[key]
        A, B = [], []
        for _ in range(a.n_null):
            if view == "disjoint":
                A.append(H)
                B.append(stratified_subset(rng, POOL, pre, n_set, n_pos))
            elif view == "full":
                A.append(H)
                B.append(stratified_subset(rng, np.arange(n), pre, n_set, n_pos))
            else:  # "split": random hold-out vs its complement
                t = stratified_subset(rng, np.arange(n), pre, len(H), int(pre[H].sum()))
                A.append(t)
                B.append(np.setdiff1d(np.arange(n), t))
        MA = np.array([mask_of(x, n) for x in A])
        MB = np.array([mask_of(x, n) for x in B])
        smd, tvd = S.feature_dist(MA, MB)
        summ = S.summary(smd, tvd)
        targ = pd.DataFrame([S.target_dist(x, y) for x, y in zip(A, B)])
        null_cache[key] = (np.abs(smd), tvd, summ, targ)
        return null_cache[key]

    jobs = []
    for s in sets:
        jobs.append((s, "disjoint", np.setdiff1d(s["idx"], H)))
        jobs.append((s, "full", s["idx"]))
    ref = {"set": "POOL", "partition": "POOL", "fold": -1, "idx": POOL}
    jobs.append((ref, "split", POOL))

    for s, view, B in jobs:
        nB, posB = len(B), int(pre[B].sum())
        smd, tvd = S.feature_dist(mH[None], mask_of(B, n)[None])
        summ = {k: v.item() for k, v in S.summary(smd, tvd).items()}
        targ = S.target_dist(H, B)
        nsmd, ntvd, nsumm, ntarg = null_for(view, nB, posB)
        p_smd = upper_p(nsmd, np.abs(smd[0]))
        p_tvd = upper_p(ntvd, tvd[0])
        q_smd, q_tvd = bh(p_smd), bh(p_tvd)
        for j, f in enumerate(S.feats):
            feat_rows.append({
                "set": s["set"], "partition": s["partition"], "fold": s["fold"],
                "view": view, "feature": f,
                "mean_holdout": S.X[H, j].mean(), "mean_train": S.X[B, j].mean(),
                "smd": smd[0, j], "abs_smd": abs(smd[0, j]), "tvd": tvd[0, j],
                "p_smd": p_smd[j], "q_smd": q_smd[j],
                "p_tvd": p_tvd[j], "q_tvd": q_tvd[j]})
        row = {"set": s["set"], "partition": s["partition"], "fold": s["fold"],
               "view": view, "n_train": nB, "n_pos_train": posB,
               "n_holdout_rows_in_train": len(np.intersect1d(s["idx"], H))
               if view != "split" else 0,
               "n_feat_q_lt_05": int((q_smd < 0.05).sum())}
        for k in SUMMARY_KEYS:
            row[k] = summ[k]
            row[f"{k}_p"] = upper_p(nsumm[k], summ[k]).item()
            row[f"{k}_null_q05"] = np.quantile(nsumm[k], 0.05)
            row[f"{k}_null_q95"] = np.quantile(nsumm[k], 0.95)
        for k in TARGET_KEYS:
            row[k] = targ[k]
            col = ntarg[k].dropna().to_numpy()
            row[f"{k}_p"] = upper_p(col, targ[k]).item() if np.isfinite(targ[k]) else np.nan
            row[f"{k}_null_q05"] = np.quantile(col, 0.05)
            row[f"{k}_null_q95"] = np.quantile(col, 0.95)
        set_rows.append(row)

    return pd.DataFrame(feat_rows), pd.DataFrame(set_rows)


# --------------------------------------------------------------------------
# Part 2
# --------------------------------------------------------------------------

def pair_stats(S, A_list, B_list):
    n = S.n
    MA = np.array([mask_of(x, n) for x in A_list])
    MB = np.array([mask_of(x, n) for x in B_list])
    smd, tvd = S.feature_dist(MA, MB)
    out = pd.DataFrame({"mean_abs_smd": np.abs(smd).mean(1), "mean_tvd": tvd.mean(1)})
    t = pd.DataFrame([S.target_dist(x, y) for x, y in zip(A_list, B_list)])
    out["ga_w1"], out["preterm_diff"] = t["ga_w1"].to_numpy(), t["preterm_diff"].to_numpy()
    out["jaccard"] = [len(np.intersect1d(x, y)) / len(np.union1d(x, y))
                      for x, y in zip(A_list, B_list)]
    return out


def part2(S, sets, a, rng):
    n, pre = S.n, S.pre
    all_idx = np.arange(n)
    I, J = np.triu_indices(len(sets), 1)
    pairs = pair_stats(S, [sets[i]["idx"] for i in I], [sets[j]["idx"] for j in J])
    pairs.insert(0, "set_a", [sets[i]["set"] for i in I])
    pairs.insert(1, "set_b", [sets[j]["set"] for j in J])
    pairs.insert(2, "same_partition",
                 [sets[i]["partition"] == sets[j]["partition"] for i, j in zip(I, J)])

    # null: same-partition pairs from fresh StratifiedKFold draws (10 per draw),
    # cross-partition pairs from two independent draws.  Seeds start at 50_000,
    # far from the 0 / 1000+r seeds that produced the real partitions.
    ys = pre
    A_same, B_same, A_x, B_x = [], [], [], []
    n_draw = int(np.ceil(a.n_null / 10))
    for d in range(n_draw):
        skf = StratifiedKFold(5, shuffle=True, random_state=50_000 + d)
        trs = [tr for tr, _ in skf.split(all_idx, ys)]
        for i, j in zip(*np.triu_indices(5, 1)):
            A_same.append(trs[i]); B_same.append(trs[j])
    for d in range(a.n_null):
        s1 = StratifiedKFold(5, shuffle=True, random_state=60_000 + 2 * d)
        s2 = StratifiedKFold(5, shuffle=True, random_state=60_001 + 2 * d)
        A_x.append(next(s1.split(all_idx, ys))[0])
        B_x.append(next(s2.split(all_idx, ys))[0])
    null = {True: pair_stats(S, A_same, B_same), False: pair_stats(S, A_x, B_x)}

    for k in ["mean_abs_smd", "mean_tvd", "ga_w1", "preterm_diff"]:
        pv = np.empty(len(pairs))
        for flag in (True, False):
            sel = pairs["same_partition"].to_numpy() == flag
            pv[sel] = upper_p(null[flag][k].to_numpy()[:, None],
                              pairs.loc[sel, k].to_numpy()[None])
        pairs[f"{k}_p"] = pv

    null_long = pd.concat([null[True].assign(same_partition=True),
                           null[False].assign(same_partition=False)],
                          ignore_index=True)

    # per training set: average distance to the other 54
    names = [s["set"] for s in sets]
    per = []
    for nm in names:
        sel = (pairs.set_a == nm) | (pairs.set_b == nm)
        per.append({"set": nm, **{f"avg_{k}": pairs.loc[sel, k].mean()
                                  for k in ["mean_abs_smd", "mean_tvd", "ga_w1",
                                            "jaccard"]}})
    return pairs, null_long, pd.DataFrame(per)


# --------------------------------------------------------------------------
# Part 4: PCA view of the folds (no model, no target)
# --------------------------------------------------------------------------

def pca_view(S, H, sets, n_null, seed):
    """PCA of the standardised features over all rows, then each set's centroid.

    Sets placed in PC space: the hold-out H, the 55 CV test folds (27 rows each)
    and the 55 CV training sets (108 rows).  A training centroid is the exact
    mirror of its test fold through the all-row mean (135*mean = 27*test +
    108*train), so the training centroids are a shrunken copy of the test ones.
    Reference: centroids of n_null random stratified sets of H's size and
    preterm count.  `dist_pc` = Euclidean distance of a centroid from the
    all-row mean in ALL PCs (= in standardised feature space); `dist_pc_p` is
    its upper-tail fraction under that reference, for the 27-row sets only.
    """
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    n, pre = S.n, S.pre
    Z = StandardScaler().fit_transform(S.X)
    pca = PCA().fit(Z)
    P = pca.transform(Z)                  # centred: the all-row mean is the origin

    rows = pd.DataFrame(P[:, :3], columns=["pc1", "pc2", "pc3"])
    rows.insert(0, "row", np.arange(n))
    rows["in_holdout"] = mask_of(H, n)
    rows["preterm"] = pre

    rng = np.random.default_rng(seed)
    null_sets = [stratified_subset(rng, np.arange(n), pre, len(H), int(pre[H].sum()))
                 for _ in range(n_null)]
    null_c = np.array([P[s].mean(0) for s in null_sets])
    null_d = np.linalg.norm(null_c, axis=1)

    cents = []

    def add(name, kind, partition, fold, idx):
        c = P[idx].mean(0)
        d = float(np.linalg.norm(c))
        cents.append({"set": name, "kind": kind, "partition": partition, "fold": fold,
                      "n": len(idx), "n_pos": int(pre[idx].sum()),
                      "pc1": c[0], "pc2": c[1], "pc3": c[2], "dist_pc": d,
                      "dist_pc_p": upper_p(null_d, d).item() if len(idx) == len(H)
                      else np.nan})

    add("HOLDOUT", "holdout", "HOLDOUT", -1, H)
    for s in sets:
        te = np.setdiff1d(np.arange(n), s["idx"])
        add(s["set"], "cv_test", s["partition"], s["fold"], te)
        add(s["set"], "cv_train", s["partition"], s["fold"], s["idx"])
    cents = pd.DataFrame(cents)
    null_df = pd.DataFrame({"pc1": null_c[:, 0], "pc2": null_c[:, 1],
                            "pc3": null_c[:, 2], "dist_pc": null_d})
    var = pca.explained_variance_ratio_
    return rows, cents, null_df, var


def pca_figure(fig_dir, rows, cents, null_df, var, t):
    import matplotlib.pyplot as plt
    import viz_style as vs
    blue, orange = t["series"][0], t["series"][1]
    ax_lab = (f"PC1 ({100 * var[0]:.1f}% var)", f"PC2 ({100 * var[1]:.1f}% var)")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 6))

    # (a) individual rows
    for held, col, lab in ((False, blue, "train + val (108)"), (True, orange, "hold-out (27)")):
        for ptb, mk in ((0, "o"), (1, "^")):
            r = rows[(rows.in_holdout == held) & (rows.preterm == ptb)]
            a1.scatter(r.pc1, r.pc2, color=col, marker=mk, s=34, alpha=0.85,
                       edgecolor=t["surface"], linewidth=0.8,
                       label=f"{lab}, {'preterm' if ptb else 'term'}")
    a1.axhline(0, color=t["muted"], lw=0.6); a1.axvline(0, color=t["muted"], lw=0.6)
    a1.set_xlabel(ax_lab[0]); a1.set_ylabel(ax_lab[1])
    a1.set_title("(a) Rows in PCA space (standardised features, all 135 rows)",
                 fontsize=10, loc="left")
    a1.legend(fontsize=8, loc="best")

    # (b) set centroids against random stratified 27-row sets
    a2.scatter(null_df.pc1, null_df.pc2, color=t["grid"], s=8,
               label=f"random stratified 27-row sets (n={len(null_df)})")
    te = cents[cents.kind == "cv_test"]
    tr = cents[cents.kind == "cv_train"]
    a2.scatter(te.pc1, te.pc2, facecolor="none", edgecolor=blue, s=36, lw=1.3,
               label="CV test folds (27 rows, 55)")
    a2.scatter(tr.pc1, tr.pc2, color=blue, s=14,
               label="CV training sets (108 rows, 55)")
    h = cents[cents.kind == "holdout"].iloc[0]
    a2.scatter([h.pc1], [h.pc2], color=orange, marker="*", s=260, zorder=5,
               edgecolor=t["surface"], linewidth=1,
               label=f"hold-out (distance p = {h.dist_pc_p:.2f})")
    a2.axhline(0, color=t["muted"], lw=0.6); a2.axvline(0, color=t["muted"], lw=0.6)
    a2.set_xlabel(ax_lab[0]); a2.set_ylabel(ax_lab[1])
    a2.set_title("(b) Set centroids (origin = mean of all rows)", fontsize=10, loc="left")
    a2.legend(fontsize=8, loc="best")
    fig.tight_layout()
    vs.save(fig, fig_dir, "pca_folds", cents)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def figures(out, feats, feat_df, set_df, pairs, null_pairs, perf, corr, S, H, sets):
    import matplotlib.pyplot as plt
    import viz_style as vs
    t = vs.apply("light")
    fig_dir = out / "figures"
    blue, orange = t["series"][0], t["series"][1]
    short = [f.replace("s_", "", 1) for f in feats]

    disj = set_df[set_df.view.isin(["disjoint", "split"])].copy()
    order = [s["set"] for s in sets] + ["POOL"]
    disj["set"] = pd.Categorical(disj["set"], order, ordered=True)
    disj = disj.sort_values("set")

    # 1. |SMD| heatmap, hold-out vs each disjoint training set
    fd = feat_df[feat_df.view.isin(["disjoint", "split"])]
    mat = fd.pivot(index="set", columns="feature", values="abs_smd").reindex(order)[feats]
    qm = fd.pivot(index="set", columns="feature", values="q_smd").reindex(order)[feats]
    fig, ax = plt.subplots(figsize=(11, 13))
    im = ax.imshow(mat.to_numpy(), aspect="auto", cmap=vs.CMAP_SEQ, vmin=0,
                   vmax=max(0.5, np.nanmax(mat.to_numpy())))
    yy, xx = np.where(qm.to_numpy() < 0.05)
    ax.scatter(xx, yy, s=10, c=t["primary"], marker="o", label="BH q < 0.05 vs null")
    ax.set_xticks(range(len(feats)), short, rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(len(order)), [o if o != "POOL" else "POOL (train+val)"
                                      for o in order], fontsize=6)
    for b in range(5, len(order) - 1, 5):
        ax.axhline(b - 0.5, color=t["surface"], lw=2)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.03, label="|SMD|, hold-out vs training set")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.12), fontsize=8)
    ax.set_title("Per-feature imbalance: hold-out vs each training set (hold-out rows removed)")
    vs.save(fig, fig_dir, "holdout_vs_train_smd_heatmap",
            fd[["set", "feature", "smd", "abs_smd", "tvd", "p_smd", "q_smd"]])

    # 2. feature means in all-data SD units: hold-out vs spread of training sets
    mu_all, sd_all = S.X.mean(0), S.X.std(0, ddof=1)
    sd_all = np.where(sd_all > 0, sd_all, 1)
    d0 = feat_df[feat_df.view == "disjoint"]
    z_tr = d0.pivot(index="set", columns="feature", values="mean_train")[feats]
    z_tr = (z_tr - mu_all) / sd_all
    z_h = (S.X[H].mean(0) - mu_all) / sd_all
    tab = pd.DataFrame({"feature": feats, "holdout_z": z_h,
                        "train_z_min": z_tr.min().to_numpy(),
                        "train_z_median": z_tr.median().to_numpy(),
                        "train_z_max": z_tr.max().to_numpy()})
    fig, ax = plt.subplots(figsize=(8, 9))
    yv = np.arange(len(feats))[::-1]
    ax.hlines(yv, tab.train_z_min, tab.train_z_max, color=blue, lw=2,
              label="55 training sets (min-max)")
    ax.scatter(tab.train_z_median, yv, color=blue, s=30, zorder=3)
    ax.scatter(tab.holdout_z, yv, color=orange, s=50, zorder=4,
               edgecolor=t["surface"], linewidth=2, label="hold-out (27 rows)")
    ax.axvline(0, color=t["muted"], lw=1)
    ax.set_yticks(yv, short, fontsize=8)
    ax.set_xlabel("feature mean, SD units from the all-135 mean")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Feature means: hold-out vs training sets")
    vs.save(fig, fig_dir, "feature_means_holdout_vs_train", tab)

    # 3. summary statistics against their null bands
    keys = [("mean_abs_smd", "mean |SMD|"), ("mean_tvd", "mean TVD"),
            ("ga_w1", "GA Wasserstein-1 (days)"), ("c2st_auc", "C2ST AUC")]
    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
    x = np.arange(len(disj))
    for ax, (k, lab) in zip(axes, keys):
        lo = disj[f"{k}_null_q05"].to_numpy()
        hi = disj[f"{k}_null_q95"].to_numpy()
        ax.fill_between(x, lo, hi, step="mid", color=t["grid"],
                        label="null 5-95%")
        ax.scatter(x, disj[k], color=blue, s=16, zorder=3, label="observed")
        ax.set_ylabel(lab, fontsize=9)
        for b in range(5, len(disj) - 1, 5):
            ax.axvline(b - 0.5, color=t["muted"], lw=0.5)
    axes[0].legend(loc="upper right", fontsize=8, ncol=2)
    axes[-1].set_xticks(x, [str(s) for s in disj["set"]], rotation=90, fontsize=6)
    axes[0].set_title("Hold-out vs training set, against random stratified sets "
                      "(last column: hold-out split itself)")
    vs.save(fig, fig_dir, "holdout_vs_train_null_bands",
            disj[["set"] + [c for k, _ in keys for c in
                            (k, f"{k}_p", f"{k}_null_q05", f"{k}_null_q95")]])

    # 4. training sets vs each other: 55 x 55 mean |SMD|
    names = [s["set"] for s in sets]
    pos = {nm: i for i, nm in enumerate(names)}
    M = np.full((len(names), len(names)), np.nan)
    for r in pairs.itertuples():
        M[pos[r.set_a], pos[r.set_b]] = M[pos[r.set_b], pos[r.set_a]] = r.mean_abs_smd
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(M, cmap=vs.CMAP_SEQ, vmin=0)
    for b in range(5, len(names), 5):
        ax.axhline(b - 0.5, color=t["surface"], lw=2)
        ax.axvline(b - 0.5, color=t["surface"], lw=2)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=5)
    ax.set_yticks(range(len(names)), names, fontsize=5)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04, label="mean |SMD| between training sets")
    ax.set_title("Training sets vs each other (blocks = partitions)")
    vs.save(fig, fig_dir, "train_pairwise_smd_heatmap",
            pairs[["set_a", "set_b", "same_partition", "mean_abs_smd", "mean_abs_smd_p"]])

    # 5. pairwise distances vs their nulls
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for ax, flag, lab in zip(axes, (True, False), ("same partition", "different partitions")):
        nv = null_pairs.loc[null_pairs.same_partition == flag, "mean_abs_smd"]
        ov = pairs.loc[pairs.same_partition == flag, "mean_abs_smd"]
        bins = np.linspace(0, max(nv.max(), ov.max()), 30)
        ax.hist(nv, bins=bins, density=True, color=t["grid"], label="null pairs")
        ax.hist(ov, bins=bins, density=True, histtype="step", color=blue, lw=2,
                label=f"observed pairs (n={len(ov)})")
        ax.set_xlabel("mean |SMD|")
        ax.set_title(f"Training-set pairs, {lab}")
        ax.legend(fontsize=8)
    vs.save(fig, fig_dir, "train_pairwise_vs_null",
            pairs.groupby("same_partition")[["mean_abs_smd", "mean_tvd", "ga_w1"]]
            .describe().reset_index())

    # 6. shift vs hold-out performance
    shift_keys = [("mean_abs_smd", "mean |SMD|"), ("c2st_auc", "C2ST AUC")]
    perf_keys = [("holdout_auc", "hold-out AUC (logreg)"),
                 ("holdout_mae", "hold-out MAE, days (ridge)")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for i, (pk, pl) in enumerate(perf_keys):
        for j, (sk, sl) in enumerate(shift_keys):
            ax = axes[i, j]
            ax.scatter(perf[sk], perf[pk], color=blue, s=24,
                       edgecolor=t["surface"], linewidth=1)
            c = corr[(corr.shift_metric == sk) & (corr.metric == pk)].iloc[0]
            ax.set_title(f"Spearman rho = {c.rho:.2f} (p = {c.p:.2g})", fontsize=10)
            ax.set_xlabel(sl)
            ax.set_ylabel(pl)
    fig.suptitle("Does distance from the hold-out predict hold-out performance? "
                 "(55 disjoint training sets)", x=0.02, ha="left", fontsize=11)
    fig.tight_layout()
    vs.save(fig, fig_dir, "shift_vs_holdout_performance", perf)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", default=str(Path(__file__).parent / "data"))
    ap.add_argument("--holdout", default="processed_with_val/splits/test.npz")
    ap.add_argument("--folds-from", default="results/auc/config.json")
    ap.add_argument("--out", default="results/fold_distribution")
    ap.add_argument("--n-null", type=int, default=1000,
                    help="random stratified sets per null distribution")
    ap.add_argument("--n-perm", type=int, default=200, help="C2ST label permutations")
    ap.add_argument("--c2st-reps", type=int, default=3,
                    help="repeats of the C2ST 5-fold CV")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    X, ga, pre, feats = load_data(a.data_dir)
    n = len(ga)
    H = load_holdout(a.holdout, X, ga)
    POOL = np.setdiff1d(np.arange(n), H)
    sets = load_training_sets(a.folds_from, n)
    S = Stats(X, ga, pre, feats)
    overlap = [len(np.intersect1d(s["idx"], H)) for s in sets]
    print(f"rows {n}, hold-out {len(H)} ({int(pre[H].sum())} preterm), "
          f"{len(sets)} training sets; hold-out rows inside each training set: "
          f"min {min(overlap)}, max {max(overlap)}")

    # ---- Part 1: distribution statistics ----
    feat_df, set_df = part1(S, sets, H, POOL, a, rng)
    print(f"part 1 statistics done ({time.time() - t0:.0f}s)")

    # ---- Part 1: C2ST + Part 3: performance (disjoint view, parallel) ----
    disjoint = [(s["set"], np.setdiff1d(s["idx"], H)) for s in sets] + [("POOL", POOL)]
    c2 = Parallel(n_jobs=a.n_jobs)(
        delayed(c2st)(X, H, B, a.seed + i, a.n_perm, a.c2st_reps)
        for i, (_, B) in enumerate(disjoint))
    pf = Parallel(n_jobs=a.n_jobs)(
        delayed(fit_and_score)(X, ga, pre, B, H, a.seed) for _, B in disjoint)
    print(f"C2ST and hold-out models done ({time.time() - t0:.0f}s)")

    c2_df = pd.DataFrame(c2).assign(set=[nm for nm, _ in disjoint])
    view_of = {nm: ("split" if nm == "POOL" else "disjoint") for nm, _ in disjoint}
    c2_df["view"] = c2_df["set"].map(view_of)
    set_df = set_df.merge(c2_df, on=["set", "view"], how="left")

    perf = pd.DataFrame(pf).assign(set=[nm for nm, _ in disjoint])
    perf = perf.merge(set_df.loc[set_df.view.isin(["disjoint", "split"]),
                                 ["set", "n_train", "n_pos_train", "mean_abs_smd",
                                  "mean_tvd", "ga_w1", "ga_w1_preterm", "c2st_auc"]],
                      on="set")
    cv_perf = perf[perf.set != "POOL"]
    corr = []
    for sk in ["mean_abs_smd", "mean_tvd", "ga_w1", "ga_w1_preterm", "c2st_auc",
               "n_train", "n_pos_train"]:
        for pk in ["holdout_auc", "holdout_mae", "holdout_mae_preterm",
                   "holdout_mae_term"]:
            r = spearmanr(cv_perf[sk], cv_perf[pk], nan_policy="omit")
            corr.append({"shift_metric": sk, "metric": pk, "rho": r.statistic, "p": r.pvalue,
                         "n": int(cv_perf[[sk, pk]].dropna().shape[0])})
    corr = pd.DataFrame(corr)

    # ---- Part 2 ----
    pairs, null_pairs, per_train = part2(S, sets, a, rng)
    print(f"part 2 done ({time.time() - t0:.0f}s)")

    # ---- Part 4: PCA view (separate seed so Parts 1-2 are unchanged) ----
    pca_rows, pca_cents, pca_null, pca_var = pca_view(S, H, sets, a.n_null, a.seed + 4)

    # ---- write ----
    feat_df.to_csv(out / "holdout_vs_train_features.csv", index=False)
    set_df.to_csv(out / "holdout_vs_train_summary.csv", index=False)
    perf.to_csv(out / "holdout_performance.csv", index=False)
    corr.to_csv(out / "shift_performance_correlation.csv", index=False)
    pairs.to_csv(out / "train_pairwise.csv", index=False)
    null_pairs.to_csv(out / "train_pairwise_null.csv", index=False)
    per_train.to_csv(out / "train_avg_distance.csv", index=False)
    pca_rows.to_csv(out / "pca_rows.csv", index=False)
    pca_cents.to_csv(out / "pca_centroids.csv", index=False)
    pca_null.to_csv(out / "pca_null_centroids.csv", index=False)
    (out / "config.json").write_text(json.dumps({
        **vars(a), "n_rows": n, "holdout_idx": H.tolist(),
        "n_training_sets": len(sets), "holdout_rows_in_train": overlap,
        "lr_grid": LR_GRID, "ridge_grid": RIDGE_GRID, "smd_flag": SMD_FLAG,
        "sklearn": sklearn.__version__, "python": sys.version.split()[0]}, indent=2))

    # ---- report ----
    d = set_df[set_df.view == "disjoint"]
    pool = set_df[set_df.view == "split"].iloc[0]
    print("\n== hold-out vs training sets (disjoint view, 55 sets) ==")
    for k in ["mean_abs_smd", "mean_tvd", "ga_w1", "c2st_auc"]:
        print(f"  {k:14s} median {d[k].median():.3f}  range [{d[k].min():.3f}, "
              f"{d[k].max():.3f}]   sets with null p<0.05: {(d[f'{k}_p'] < 0.05).sum()}")
    print(f"  features with BH q<0.05 (any set): "
          f"{feat_df[(feat_df.view == 'disjoint') & (feat_df.q_smd < 0.05)].feature.nunique()}")
    print("\n== is the hold-out split itself unusual? (vs random stratified 27-row splits) ==")
    for k in ["mean_abs_smd", "max_abs_smd", "mean_tvd", "ga_w1", "c2st_auc"]:
        print(f"  {k:14s} {pool[k]:.3f}   p = {pool[f'{k}_p']:.3f}")
    print("\n== training sets vs each other (mean |SMD|) ==")
    for flag, lab in ((True, "same partition"), (False, "cross partition")):
        sel = pairs[pairs.same_partition == flag]
        nl = null_pairs[null_pairs.same_partition == flag]
        print(f"  {lab:16s} observed median {sel.mean_abs_smd.median():.3f}  "
              f"null median {nl.mean_abs_smd.median():.3f}  "
              f"pairs with p<0.05: {(sel.mean_abs_smd_p < 0.05).sum()}/{len(sel)}")
    print("\n== shift vs hold-out performance (Spearman, 55 dependent sets) ==")
    print(corr[corr.shift_metric.isin(["mean_abs_smd", "c2st_auc", "ga_w1"]) &
               corr.metric.isin(["holdout_auc", "holdout_mae"])]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"  hold-out AUC across sets: {cv_perf.holdout_auc.min():.3f}-"
          f"{cv_perf.holdout_auc.max():.3f};  MAE {cv_perf.holdout_mae.min():.1f}-"
          f"{cv_perf.holdout_mae.max():.1f} days")

    hc = pca_cents[pca_cents.kind == "holdout"].iloc[0]
    tf = pca_cents[pca_cents.kind == "cv_test"]
    print("\n== PCA view (standardised features, centroid distance from all-row mean) ==")
    print(f"  variance explained PC1/PC2/PC3: "
          + " / ".join(f"{100 * v:.1f}%" for v in pca_var[:3]))
    print(f"  hold-out centroid distance {hc.dist_pc:.3f}   p = {hc.dist_pc_p:.3f}")
    print(f"  CV test folds: median {tf.dist_pc.median():.3f}  "
          f"range [{tf.dist_pc.min():.3f}, {tf.dist_pc.max():.3f}]   "
          f"folds with p<0.05: {(tf.dist_pc_p < 0.05).sum()}/{len(tf)}")

    if not a.no_figures:
        figures(out, feats, feat_df, set_df, pairs, null_pairs, perf, corr, S, H, sets)
        import viz_style as vs
        pca_figure(out / "figures", pca_rows, pca_cents, pca_null, pca_var,
                   vs.apply("light"))
    print(f"\ndone in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
