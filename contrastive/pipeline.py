#!/usr/bin/env python
"""Nested CV for one outer fold: designs D0-D3, augment on/off, 5 seeds.

Everything fitted -- scaler, encoder(s), router, heads, blend threshold -- is
fitted on outer-training rows only. Hyperparameters are chosen in an inner
stratified 3-fold split of the outer-training rows, and the inner split refits
its own scaler and encoder too, so an inner validation row is as unseen as an
outer test row.

Selection rule (IDENTICAL for every design, so the designs differ only in the
representation they read):

  For each candidate encoder configuration E = (epochs, tau, c):
      fit E on each inner-training split, then on each inner-validation split
        router C        <- the C with the best mean AUC          (router's own job)
        head alpha_pre  <- best mean MAE on true-preterm rows    (that head's own job)
        head alpha_term <- best mean MAE on true-term rows
        single alpha    <- best mean overall MAE
      score(E)          <- mean inner MAE of the soft blend at those choices
  E* = argmin score(E).  D0 has no encoder, so its grid has one (empty) entry
  and only the downstream choices are made.

  The hard-route threshold is then chosen on the inner OUT-OF-FOLD router
  probabilities at E*, C* -- never on the test fold -- to maximise balanced
  accuracy.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .data import assert_disjoint
from .encoders import collapse_stats, embed, train_encoder

# --------------------------------------------------------------------------
# Grids and constants -- every one of these is written into config.json
# --------------------------------------------------------------------------

EPOCHS_GRID = (100, 300)
TAU_GRID = (0.1, 0.2, 0.5)
CORRUPT_C_GRID = (0.1, 0.2, 0.3)
ROUTER_C_GRID = (0.01, 0.1, 1.0, 10.0)
RIDGE_ALPHA_GRID = (0.1, 1.0, 10.0, 100.0)

SEEDS = (0, 1, 2, 3, 4)
N_INNER = 3

DESIGNS = ("D0", "D1", "D2", "D3")
CONTRASTIVE_DESIGNS = ("D1", "D2", "D3")

PRED_TYPES = ("soft", "hard", "single_ridge", "groupmean_soft", "groupmean_hard")

MAX_ITER = 5000


def design_name(design, augment):
    """D0, or D2_aug / D2_noaug."""
    if design == "D0":
        return "D0"
    return f"{design}_{'aug' if augment else 'noaug'}"


def encoder_grid(design, augment,
                 epochs_grid=EPOCHS_GRID, tau_grid=TAU_GRID,
                 c_grid=CORRUPT_C_GRID):
    """Candidate encoder configurations. Augmentation is NOT in here -- it is an
    experimental factor, fixed by the caller, never selected."""
    if design == "D0":
        return [{}]
    cs = list(c_grid) if augment else [None]
    return [{"epochs": int(e), "tau": float(t), "c": (None if c is None else float(c))}
            for e in epochs_grid for t in tau_grid for c in cs]


# --------------------------------------------------------------------------
# Representations
# --------------------------------------------------------------------------

@dataclass
class Reps:
    """Four (train, test) matrix pairs, one per downstream consumer.

    For D0/D1/D2 all four are the same matrix. For D3 the router, the preterm
    head and the term head each read their own encoder. `pre_train` and
    `term_train` cover ALL training rows (the head then subsets to its own
    regime); `pre_test`/`term_test` cover all test rows, because at test time
    the regime is unknown and both head encoders must be applied.
    """
    router_train: np.ndarray
    router_test: np.ndarray
    pre_train: np.ndarray
    pre_test: np.ndarray
    term_train: np.ndarray
    term_test: np.ndarray
    single_train: np.ndarray
    single_test: np.ndarray
    encoders: dict = field(default_factory=dict)


def build_reps(design, Xtr, Xte, ga_tr, z_tr, enc_cfg, seed, augment, opts=None):
    """Fit this design's encoder(s) on the training rows and embed both sides."""
    opts = opts or {}
    if design == "D0":
        return Reps(Xtr, Xte, Xtr, Xte, Xtr, Xte, Xtr, Xte, {})

    kw = dict(tau=enc_cfg["tau"], epochs=enc_cfg["epochs"],
              augment=augment, c=enc_cfg["c"], **opts)

    if design in ("D1", "D2"):
        kind = "supcon" if design == "D1" else "rnc"
        meta = z_tr if kind == "supcon" else ga_tr
        enc, _ = train_encoder(Xtr, meta, kind, seed=seed, **kw)
        Etr, Ete = embed(enc, Xtr), embed(enc, Xte)
        return Reps(Etr, Ete, Etr, Ete, Etr, Ete, Etr, Ete, {"shared": enc})

    if design != "D3":
        raise ValueError(f"unknown design {design!r}")

    # D3: a SupCon router encoder on all training rows, and one RnC encoder per
    # regime fitted on that regime's training rows only.
    router_enc, _ = train_encoder(Xtr, z_tr, "supcon", seed=seed, **kw)
    pre_mask = z_tr == 1
    term_mask = ~pre_mask
    if pre_mask.sum() < 2 or term_mask.sum() < 2:
        raise ValueError(
            f"D3 needs >= 2 rows per regime in the training split, got "
            f"{int(pre_mask.sum())} preterm / {int(term_mask.sum())} term"
        )
    pre_enc, _ = train_encoder(Xtr[pre_mask], ga_tr[pre_mask], "rnc",
                               seed=seed + 1000, **kw)
    term_enc, _ = train_encoder(Xtr[term_mask], ga_tr[term_mask], "rnc",
                                seed=seed + 2000, **kw)

    return Reps(
        router_train=embed(router_enc, Xtr), router_test=embed(router_enc, Xte),
        pre_train=embed(pre_enc, Xtr), pre_test=embed(pre_enc, Xte),
        term_train=embed(term_enc, Xtr), term_test=embed(term_enc, Xte),
        # D3 has no single global embedding; the router encoder is the only one
        # fitted on all training rows, so the no-router ridge reads that.
        single_train=embed(router_enc, Xtr), single_test=embed(router_enc, Xte),
        encoders={"router": router_enc, "preterm": pre_enc, "term": term_enc},
    )


# --------------------------------------------------------------------------
# Downstream models
# --------------------------------------------------------------------------

def fit_router(A, z, C):
    # L2 is the default penalty; naming it explicitly is deprecated in
    # scikit-learn 1.8 and only produces warnings. The model is unchanged.
    clf = LogisticRegression(C=float(C), class_weight="balanced",
                             solver="lbfgs", max_iter=MAX_ITER)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(A, z)
    return clf


def router_proba(clf, A):
    """P(preterm). `classes_` is [0, 1] here but we look the column up anyway."""
    col = int(np.flatnonzero(clf.classes_ == 1)[0])
    return clf.predict_proba(A)[:, col]


def fit_ridge(A, b, alpha):
    m = Ridge(alpha=float(alpha))
    m.fit(A, b)
    return m


def _safe_mae(pred, truth, mask=None):
    pred, truth = np.asarray(pred, float), np.asarray(truth, float)
    if mask is not None:
        pred, truth = pred[mask], truth[mask]
    if len(truth) == 0:
        return np.nan
    return float(np.mean(np.abs(pred - truth)))


def _safe_auc(z, p):
    z = np.asarray(z)
    if len(np.unique(z)) < 2:
        return np.nan
    return float(roc_auc_score(z, p))


def pick_threshold(p, z):
    """Threshold on P(preterm) maximising balanced accuracy.

    Candidates are the midpoints between consecutive distinct probabilities,
    plus the two ends. Ties go to the lower threshold, i.e. to the more
    sensitive rule -- stated here so it is the same rule for every design.
    """
    p = np.asarray(p, float)
    z = np.asarray(z, int)
    if len(np.unique(z)) < 2:
        return 0.5, np.nan
    u = np.unique(p)
    if len(u) == 1:
        cands = np.array([u[0] - 1e-6, u[0] + 1e-6])
    else:
        mids = (u[:-1] + u[1:]) / 2.0
        cands = np.concatenate([[u[0] - 1e-6], mids, [u[-1] + 1e-6]])
    best_thr, best_score = 0.5, -np.inf
    for t in cands:
        yhat = (p >= t).astype(int)
        sens = float(((yhat == 1) & (z == 1)).sum() / max((z == 1).sum(), 1))
        spec = float(((yhat == 0) & (z == 0)).sum() / max((z == 0).sum(), 1))
        score = 0.5 * (sens + spec)
        if score > best_score:
            best_thr, best_score = float(t), score
    return best_thr, float(best_score)


def router_metrics(p, z, thr):
    z = np.asarray(z, int)
    yhat = (np.asarray(p, float) >= thr).astype(int)
    n_pos, n_neg = int((z == 1).sum()), int((z == 0).sum())
    sens = float(((yhat == 1) & (z == 1)).sum() / n_pos) if n_pos else np.nan
    spec = float(((yhat == 0) & (z == 0)).sum() / n_neg) if n_neg else np.nan
    if np.isnan(sens) or np.isnan(spec):
        bal = np.nan
    else:
        bal = 0.5 * (sens + spec)
    return {"router_auc": _safe_auc(z, p), "router_balacc": bal,
            "router_sens": sens, "router_spec": spec}


# --------------------------------------------------------------------------
# Inner loop
# --------------------------------------------------------------------------

def _inner_splits(z_tr, seed, n_inner=N_INNER):
    skf = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=int(seed))
    return list(skf.split(np.zeros(len(z_tr)), z_tr))


def _score_one_config(design, augment, X_tr, ga_tr, z_tr, splits, enc_cfg, seed,
                      grids, opts):
    """Fit this encoder config on every inner split and cache validation
    predictions for every downstream hyperparameter."""
    cache = []
    for fi, (ii, vi) in enumerate(splits):
        assert_disjoint(ii, vi)
        sc = StandardScaler().fit(X_tr[ii])
        Xi, Xv = sc.transform(X_tr[ii]), sc.transform(X_tr[vi])
        reps = build_reps(design, Xi, Xv, ga_tr[ii], z_tr[ii],
                          enc_cfg, seed + 37 * fi, augment, opts)

        p_by_C = {C: router_proba(fit_router(reps.router_train, z_tr[ii], C),
                                  reps.router_test)
                  for C in grids["router_C"]}

        pre_i = z_tr[ii] == 1
        term_i = ~pre_i
        pre_by_a, term_by_a, single_by_a = {}, {}, {}
        for a in grids["ridge_alpha"]:
            pre_by_a[a] = fit_ridge(reps.pre_train[pre_i], ga_tr[ii][pre_i], a
                                    ).predict(reps.pre_test)
            term_by_a[a] = fit_ridge(reps.term_train[term_i], ga_tr[ii][term_i], a
                                     ).predict(reps.term_test)
            single_by_a[a] = fit_ridge(reps.single_train, ga_tr[ii], a
                                       ).predict(reps.single_test)

        cache.append({"val_idx": np.asarray(vi), "z": z_tr[vi], "ga": ga_tr[vi],
                      "p": p_by_C, "pre": pre_by_a, "term": term_by_a,
                      "single": single_by_a})
    return cache


def _choose_from_cache(cache, grids):
    """Component-wise picks, then the soft-blend score at those picks."""
    def mean_over_folds(fn):
        vals = [fn(f) for f in cache]
        vals = [v for v in vals if v is not None and not np.isnan(v)]
        return float(np.mean(vals)) if vals else np.nan

    aucs = {C: mean_over_folds(lambda f, C=C: _safe_auc(f["z"], f["p"][C]))
            for C in grids["router_C"]}
    pre_maes = {a: mean_over_folds(
        lambda f, a=a: _safe_mae(f["pre"][a], f["ga"], f["z"] == 1))
        for a in grids["ridge_alpha"]}
    term_maes = {a: mean_over_folds(
        lambda f, a=a: _safe_mae(f["term"][a], f["ga"], f["z"] == 0))
        for a in grids["ridge_alpha"]}
    single_maes = {a: mean_over_folds(lambda f, a=a: _safe_mae(f["single"][a], f["ga"]))
                   for a in grids["ridge_alpha"]}

    def argbest(d, best):
        clean = {k: v for k, v in d.items() if not np.isnan(v)}
        if not clean:
            return list(d)[0]
        return best(clean, key=clean.get)

    C = argbest(aucs, max)
    a_pre = argbest(pre_maes, min)
    a_term = argbest(term_maes, min)
    a_single = argbest(single_maes, min)

    score = mean_over_folds(lambda f: _safe_mae(
        f["p"][C] * f["pre"][a_pre] + (1.0 - f["p"][C]) * f["term"][a_term], f["ga"]))

    return {"router_C": C, "alpha_pre": a_pre, "alpha_term": a_term,
            "alpha_single": a_single, "inner_soft_mae": score,
            "inner_router_auc": aucs[C]}


def select_hparams(design, augment, X_tr, ga_tr, z_tr, seed, grids, opts,
                   n_inner=N_INNER):
    """Run the whole inner loop and return the chosen configuration."""
    splits = _inner_splits(z_tr, seed, n_inner)
    best, best_score = None, np.inf
    for enc_cfg in encoder_grid(design, augment, grids["epochs"], grids["tau"],
                                grids["corrupt_c"]):
        cache = _score_one_config(design, augment, X_tr, ga_tr, z_tr, splits,
                                  enc_cfg, seed, grids, opts)
        picks = _choose_from_cache(cache, grids)
        # A NaN score never wins, but the first config is kept as a fallback so
        # a degenerate grid still returns something usable.
        score = picks["inner_soft_mae"]
        score = np.inf if score is None or np.isnan(score) else float(score)
        if best is None or score < best_score:
            best, best_score = {"enc_cfg": enc_cfg, "picks": picks, "cache": cache}, score

    # Hard-route threshold from the inner out-of-fold probabilities at (E*, C*).
    C = best["picks"]["router_C"]
    oof_p = np.full(len(z_tr), np.nan)
    for f in best["cache"]:
        oof_p[f["val_idx"]] = f["p"][C]
    thr, thr_balacc = pick_threshold(oof_p, z_tr)

    out = dict(best["picks"])
    out["enc_cfg"] = best["enc_cfg"]
    out["threshold"] = thr
    out["inner_threshold_balacc"] = thr_balacc
    return out


# --------------------------------------------------------------------------
# One outer fold
# --------------------------------------------------------------------------

def run_design_on_fold(design, augment, X, ga, z, train_idx, test_idx,
                       partition, fold, seed, grids, opts, n_inner=N_INNER):
    """Fit and score one (design, augment, seed) on one outer fold.

    Returns (rows, diagnostics) -- rows for per_fold.csv, diagnostics for
    collapse_diagnostics.csv.
    """
    assert_disjoint(train_idx, test_idx, len(z))

    X_tr_raw, X_te_raw = X[train_idx], X[test_idx]
    ga_tr, ga_te = ga[train_idx], ga[test_idx]
    z_tr, z_te = z[train_idx], z[test_idx]

    # The scaler sees training rows only. n_samples_seen_ is asserted by the
    # smoke test; it is the cheapest possible proof of that.
    scaler = StandardScaler().fit(X_tr_raw)
    X_tr, X_te = scaler.transform(X_tr_raw), scaler.transform(X_te_raw)

    chosen = select_hparams(design, augment, X_tr, ga_tr, z_tr, seed, grids,
                            opts, n_inner)

    # Refit everything on the full outer-training rows at the chosen settings.
    reps = build_reps(design, X_tr, X_te, ga_tr, z_tr, chosen["enc_cfg"],
                      seed, augment, opts)

    router = fit_router(reps.router_train, z_tr, chosen["router_C"])
    p_te = router_proba(router, reps.router_test)

    pre_mask, term_mask = z_tr == 1, z_tr == 0
    head_pre = fit_ridge(reps.pre_train[pre_mask], ga_tr[pre_mask], chosen["alpha_pre"])
    head_term = fit_ridge(reps.term_train[term_mask], ga_tr[term_mask], chosen["alpha_term"])
    single = fit_ridge(reps.single_train, ga_tr, chosen["alpha_single"])

    f_pre = head_pre.predict(reps.pre_test)
    f_term = head_term.predict(reps.term_test)
    f_single = single.predict(reps.single_test)

    # Reference heads: each regime's training mean, routed the same way.
    gm_pre = float(ga_tr[pre_mask].mean())
    gm_term = float(ga_tr[term_mask].mean())
    g_pre = np.full(len(z_te), gm_pre)
    g_term = np.full(len(z_te), gm_term)

    thr = chosen["threshold"]
    hard = np.where(p_te >= thr, 1.0, 0.0)

    preds = {
        "soft": p_te * f_pre + (1.0 - p_te) * f_term,
        "hard": np.where(p_te >= thr, f_pre, f_term),
        "single_ridge": f_single,
        "groupmean_soft": p_te * g_pre + (1.0 - p_te) * g_term,
        "groupmean_hard": np.where(p_te >= thr, g_pre, g_term),
    }

    rm = router_metrics(p_te, z_te, thr)
    te_pre, te_term = z_te == 1, z_te == 0
    head_only = {
        "mae_head_preterm_on_preterm": _safe_mae(f_pre, ga_te, te_pre),
        "mae_head_term_on_term": _safe_mae(f_term, ga_te, te_term),
        "mae_groupmean_preterm_on_preterm": _safe_mae(g_pre, ga_te, te_pre),
        "mae_groupmean_term_on_term": _safe_mae(g_term, ga_te, te_term),
    }

    enc_cfg = chosen["enc_cfg"]
    base = {
        "partition": partition, "fold": int(fold), "seed": int(seed),
        "design": design_name(design, augment), "design_base": design,
        "augment": bool(augment) if design != "D0" else False,
        "n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
        "n_test_preterm": int(te_pre.sum()), "n_test_term": int(te_term.sum()),
        "epochs": enc_cfg.get("epochs"), "tau": enc_cfg.get("tau"),
        "corrupt_c": enc_cfg.get("c"),
        "router_C": chosen["router_C"], "alpha_pre": chosen["alpha_pre"],
        "alpha_term": chosen["alpha_term"], "alpha_single": chosen["alpha_single"],
        "threshold": thr,
        "inner_soft_mae": chosen["inner_soft_mae"],
        "inner_router_auc": chosen["inner_router_auc"],
        "inner_threshold_balacc": chosen["inner_threshold_balacc"],
        "frac_routed_preterm": float(hard.mean()),
        **rm, **head_only,
    }

    rows = []
    for name, yhat in preds.items():
        rows.append({**base, "pred_type": name,
                     "mae_overall": _safe_mae(yhat, ga_te),
                     "mae_preterm": _safe_mae(yhat, ga_te, te_pre),
                     "mae_term": _safe_mae(yhat, ga_te, te_term)})

    diags = []
    for comp, enc in reps.encoders.items():
        stats = collapse_stats(embed(enc, X_tr))
        diags.append({"partition": partition, "fold": int(fold), "seed": int(seed),
                      "design": design_name(design, augment), "component": comp,
                      "epochs": enc_cfg.get("epochs"), "tau": enc_cfg.get("tau"),
                      "corrupt_c": enc_cfg.get("c"), **stats})

    return rows, diags


def constant_baseline_rows(ga, z, train_idx, test_idx, partition, fold):
    """Training-median GA, predicted for everyone. Independent of seed."""
    ga_tr, ga_te = ga[train_idx], ga[test_idx]
    z_te = z[test_idx]
    const = float(np.median(ga_tr))
    yhat = np.full(len(ga_te), const)
    return [{
        "partition": partition, "fold": int(fold), "seed": -1,
        "design": "REF_constant", "design_base": "REF", "augment": False,
        "pred_type": "constant",
        "n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
        "n_test_preterm": int((z_te == 1).sum()), "n_test_term": int((z_te == 0).sum()),
        "mae_overall": _safe_mae(yhat, ga_te),
        "mae_preterm": _safe_mae(yhat, ga_te, z_te == 1),
        "mae_term": _safe_mae(yhat, ga_te, z_te == 0),
        "constant_value": const,
    }]


def run_fold(X, ga, z, train_idx, test_idx, partition, fold, designs, augments,
             seeds, grids, opts, n_inner=N_INNER):
    """Every design x augment x seed on one outer fold, plus the constant baseline."""
    rows = constant_baseline_rows(ga, z, train_idx, test_idx, partition, fold)
    diags = []
    for design in designs:
        # D0 has no encoder, so augmentation does not apply to it -- run it once.
        aug_opts = [False] if design == "D0" else list(augments)
        for augment in aug_opts:
            for seed in seeds:
                r, d = run_design_on_fold(design, augment, X, ga, z, train_idx,
                                          test_idx, partition, fold, seed,
                                          grids, opts, n_inner)
                rows.extend(r)
                diags.extend(d)
    return rows, diags


def default_grids():
    return {"epochs": list(EPOCHS_GRID), "tau": list(TAU_GRID),
            "corrupt_c": list(CORRUPT_C_GRID), "router_C": list(ROUTER_C_GRID),
            "ridge_alpha": list(RIDGE_ALPHA_GRID)}
