#!/usr/bin/env python
"""Local-error routing: send each test row to the head that has historically
been most accurate on the rows nearest it in latent space.

The previous routers answered "which head is allowed to speak here?"
(trust region) or "which head sounds most sure?" (margin). Neither of them ever
looks at how much error a head actually made. This one does nothing else.

The procedure
-------------
1. A calibration table. For every calibration row i, store its latent z_i, its
   true gestational age y_i, and what EVERY head predicted for it:

       i    z_i    y_i    yhat_i0 (base)   yhat_i1   ...   yhat_iH

2. A new subject arrives. Push it through the frozen backbone, z = f(x). No
   label; all we know is where it sits.

3. Its neighbourhood. d_i = ||z - z_i||_2 over the calibration rows; keep the
   K nearest, N_K(z).

4. What each head did there. |y_i - yhat_ih| for every neighbour i and head h.

5. Weight the near ones more.

       w_i = exp( -||z - z_i||^2 / (2 sigma^2) )

   sigma sets how fast relevance decays: small sigma is nearly 1-NN, large
   sigma is a plain unweighted kNN average. --sigma auto puts it at the median
   neighbour distance of that query, so the kernel is on the scale of the
   neighbourhood it is actually looking at rather than on a constant that means
   different things in a dense and a sparse region.

6. Each head's local error, a weighted MAE around the test point:

       E_h(z) = sum_{i in N_K(z)} w_i |y_i - yhat_ih|  /  sum_{i in N_K(z)} w_i

7. Route.  h*(z) = argmin_h E_h(z),  and head h* answers.

Ties go to the lowest head index, which is the base model - argmin already does
this and it is the behaviour we want: a specialist has to be strictly better
locally to take a row off the default. --min-gain raises that bar from
"strictly better" to "better by this many days".

The one thing that can quietly wreck this
-----------------------------------------
Step 1 says "what every head predicted". If those predictions are on rows the
heads were TRAINED on, the table is a fiction: every specialist in this cascade
is trained on hard rows until it gets them right, so its in-sample error there
is near zero and E_h will pick it every time, everywhere its training rows
reach. The router would then be selecting on memorisation, not on skill.

So the default calibration table is out-of-fold. The training fold is split
n_inner ways, and for each split the ENTIRE construction - base fit, hard-row
selection, every cascade stage, every trust region - is refit on the other
parts and used to predict the held-out part. Head h of a refit is taken to be
the same head as head h of the outer model: "the h-th correction in the
cascade". That is the usual stacking assumption, and it is an assumption, not a
fact; --calibrate train oof scores the in-sample table alongside as
`knn_insample` so the size of the gap is visible rather than argued about.

The latent COORDINATES z_i always come from the outer backbone, in-sample, and
that is fine: z is only used to decide who is near whom. The quantity that has
to be honest is the error, and it is.

Reference systems scored beside it
----------------------------------
  base         head 0 answers everything
  margin       the old |yhat - tau| router          (cascade_last_layer.py)
  routed       the trust-region router              (cascade_last_layer.py)
  knn          this router
  knn_global   the same weighted MAE with K = all calibration rows and sigma =
               inf, i.e. pick the head with the best OVERALL calibration MAE.
               It chooses one head for the whole fold, so the gap from it to
               `knn` is exactly what the locality is worth. Without this row a
               win by `knn` cannot be told apart from "head 1 is just better".
  oracle       per-row best head, chosen with the answer in hand. A ceiling.

Protocol: the same 5 stratified folds as cv_weighted.py / cascade_last_layer.py
(pass --folds-from results/weighted/config.json). Calibration is built inside
the training fold. The test fold is touched once, at scoring.

The (K, sigma) sweep written to knn_sweep.csv is a SENSITIVITY DISPLAY, not a
selection procedure - it re-routes the same held-out folds at every setting.
Reading the best cell off it and reporting that number would be selection on
test. The headline is the default cell.

Usage (this script submits nothing):
  python knn_router.py --out results/knn --folds-from results/weighted/config.json
  python knn_router.py --out results/knn --k 15 --sigma auto --calibrate oof train
  python plots_knn.py --dir results/knn
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

from data_preprocess import (load_raw, make_preterm_label, TARGET_COLUMN,
                             DEFAULT_DATA_DIR)
from preterm_loss import (PRETERM_TAU_DAYS, ab_from_ratio, q_from_ratio,
                          preterm_weights_np, weighted_pinball_np, make_objective)
from cv_weighted import subgroup_scores
from cascade_last_layer import (build_cascade, latents, head_predict, pairwise,
                                wrong_mask, trust_region_route, margin_route)

SYSTEMS = ["base", "margin", "routed", "knn", "knn_global", "oracle"]


# ------------------------------------------------- the calibration table --
def head_preds(C, X_rows, device, nf, n_heads=None):
    """Every head of cascade `C`, predicting `X_rows`. (n_heads, n_rows) in days."""
    Z = latents(C["model"], X_rows, C["scalers"], nf, C["layer"], device)
    heads = C["heads"][:n_heads] if n_heads else C["heads"]
    return np.stack([C["to_days"](head_predict(Z, C["w0"], C["b0"],
                                               h["dw"], h["db"])) for h in heads])


def calibration_errors(X, y_days, is_preterm, tr_outer, C, cfg, a, tau, device,
                       objective, mode, n_inner, seed):
    """A[i, h] = |y_i - yhat_ih|, the error head h made on calibration row i.

    NaN means head h has no honest prediction for row i - an inner refit that
    produced fewer stages than the outer model. Those cells are dropped from the
    weighted average rather than imputed, and --min-neighbors sets how many real
    ones a head needs before it is allowed to be chosen at all.

    Returns (A, meta) with meta recording how far the inner refits agreed with
    the outer one about how many heads the cascade has.
    """
    H = len(C["heads"])
    A = np.full((len(tr_outer), H), np.nan)

    if mode == "train":
        # the outer heads marking their own homework. Wrong on purpose - see
        # the module docstring; scored so the gap is a number, not a worry.
        P = head_preds(C, X[tr_outer], device, X.shape[1])
        A[:] = np.abs(y_days[tr_outer][None, :] - P).T
        return A, {"mode": mode, "n_inner": 0, "inner_heads": "",
                   "cal_coverage": 1.0}

    skf = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
    inner_heads = []
    for fit_i, hold_i in skf.split(tr_outer, is_preterm[tr_outer]):
        fit_rows, hold_rows = tr_outer[fit_i], tr_outer[hold_i]
        Ci = build_cascade(X, y_days, is_preterm, fit_rows, cfg, a, tau, device,
                           objective)
        inner_heads.append(len(Ci["heads"]))
        P = head_preds(Ci, X[hold_rows], device, X.shape[1], H)
        A[np.ix_(hold_i, np.arange(len(P)))] = np.abs(
            y_days[hold_rows][None, :] - P).T

    return A, {"mode": mode, "n_inner": n_inner,
               "inner_heads": ",".join(map(str, inner_heads)),
               "cal_coverage": float(np.isfinite(A).mean())}


# --------------------------------------------------------- the estimator --
def local_error(D, A, K, sigma, min_neighbors):
    """E_h(z) for every test row and head - steps 3 to 6 of the docstring.

    D  (n_test, n_cal)   latent distances, standardised units
    A  (n_cal, n_heads)  absolute calibration errors, NaN where unavailable

    Returns E (n_test, n_heads) with inf for a head that has fewer than
    min_neighbors usable neighbours - inf loses the argmin, which is the right
    thing for "no evidence about this head here".
    """
    n_te, n_cal = D.shape
    K = int(min(K, n_cal))
    idx = np.argpartition(D, K - 1, axis=1)[:, :K] if K < n_cal else \
        np.tile(np.arange(n_cal), (n_te, 1))
    rows = np.arange(n_te)[:, None]
    dk = D[rows, idx]
    order = np.argsort(dk, axis=1)                     # nearest first, for logs
    idx = np.take_along_axis(idx, order, axis=1)
    dk = np.take_along_axis(dk, order, axis=1)

    if sigma == "auto":
        # bandwidth on the scale of this query's own neighbourhood, so the same
        # setting means the same thing in a dense and a sparse region
        s = np.median(dk, axis=1, keepdims=True)
    elif sigma == "inf":
        s = np.full((n_te, 1), np.inf)
    else:
        s = np.full((n_te, 1), float(sigma))
    s = np.where(s > 0, s, 1e-12)

    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.exp(-(dk ** 2) / (2.0 * s ** 2))
    w = np.where(np.isfinite(w), w, 1.0)               # sigma = inf -> uniform
    # a bandwidth far below the neighbourhood scale underflows every weight to
    # zero; falling back to uniform keeps the estimator defined instead of
    # returning 0/0 and an argmin over nothing
    w[w.sum(axis=1) <= 0] = 1.0

    Ak = A[idx]                                        # (n_te, K, n_heads)
    ok = np.isfinite(Ak)
    Wk = np.where(ok, w[:, :, None], 0.0)
    den = Wk.sum(axis=1)
    num = (np.where(ok, Ak, 0.0) * Wk).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        E = np.where(den > 0, num / den, np.inf)
    E[ok.sum(axis=1) < min_neighbors] = np.inf

    # effective sample size of the kernel: how many neighbours the estimate is
    # really standing on. (sum w)^2 / sum w^2, the usual weighted-n_eff.
    n_eff = w.sum(axis=1) ** 2 / np.maximum((w ** 2).sum(axis=1), 1e-300)
    return E, idx, dk, w, s.ravel(), n_eff


def choose_head(E, min_gain):
    """h* = argmin_h E_h, with the base model winning ties.

    np.argmin returns the FIRST minimum and head 0 is the base, so an exact tie
    already falls back to the default. min_gain > 0 additionally requires the
    winning specialist to beat the base's local error by that many days before
    it is allowed to take the row.
    """
    best = np.asarray(E).argmin(axis=1)
    gain = E[:, 0] - E[np.arange(len(E)), best]
    gain = np.where(np.isfinite(gain), gain, 0.0)
    return np.where((best > 0) & (gain < min_gain), 0, best), gain


# ------------------------------------------------------------- one fold --
def run_fold(k, tr_outer, te, X, y_days, is_preterm, cfg, a, tau, device,
             objective, aa, bb):
    """The cascade, the calibration table, and every router's answer."""
    nf = X.shape[1]
    C = build_cascade(X, y_days, is_preterm, tr_outer, cfg, a, tau, device,
                      objective)
    heads, domains = C["heads"], C["domains"]
    H, y_te, n_te = len(heads), y_days[te], len(te)

    Z_te = latents(C["model"], X[te], C["scalers"], nf, C["layer"], device)
    G_te = (Z_te - C["mu"]) / C["sd"]
    P_te = np.stack([C["to_days"](head_predict(Z_te, C["w0"], C["b0"],
                                               h["dw"], h["db"])) for h in heads])
    margins = np.abs(P_te - tau)

    # ---- the two previous routers, from cascade_last_layer's own code ----
    chosen_tr, d_tr, ratio_tr, eligible = trust_region_route(
        G_te, domains, a.distance, margins, a.tiebreak)
    routed = P_te[chosen_tr, np.arange(n_te)]
    margin_pred, mpick, first = margin_route(P_te, tau, a.margin_include_base)

    # ---- the new one ----
    # distances are measured in the SAME standardised latent the trust region
    # uses, so the two routers differ in their rule and not in their ruler
    D = pairwise(G_te, C["G_tr"])
    preds = {"base": P_te[0], "margin": margin_pred, "routed": routed}
    knn = {}
    cal_meta = {}
    for mode in a.calibrate:
        A, meta = calibration_errors(X, y_days, is_preterm, tr_outer, C, cfg, a,
                                     tau, device, objective, mode, a.n_inner,
                                     cfg["seed"])
        name = "knn" if mode == "oof" else "knn_insample"
        E, idx, dk, w, sig, n_eff = local_error(D, A, a.k, a.sigma,
                                                a.min_neighbors)
        pick, gain = choose_head(E, a.min_gain)
        knn[name] = {"A": A, "E": E, "pick": pick, "gain": gain, "idx": idx,
                     "dk": dk, "w": w, "sigma": sig, "n_eff": n_eff}
        preds[name] = P_te[pick, np.arange(n_te)]
        cal_meta[name] = meta

        if mode == "oof":
            # K = all calibration rows, uniform weight: the head with the best
            # OVERALL calibration MAE, one choice for the whole fold. The
            # locality-free control.
            Eg, *_ = local_error(D, A, D.shape[1], "inf", a.min_neighbors)
            gpick, _ = choose_head(Eg, a.min_gain)
            preds["knn_global"] = P_te[gpick, np.arange(n_te)]
            knn["knn_global"] = {"E": Eg, "pick": gpick}

    preds["oracle"] = P_te[np.abs(P_te - y_te).argmin(axis=0), np.arange(n_te)]
    correct_any = ~wrong_mask(P_te, np.broadcast_to(y_te, P_te.shape),
                              tau).all(axis=0)

    # ---------------------------------------------------------- scoring --
    systems = [s for s in SYSTEMS if s in preds] + \
              (["knn_insample"] if "knn_insample" in preds else [])
    w_te = preterm_weights_np(y_te, a.omega, a.softness, tau)
    kn = knn["knn"]
    cov = {"n_heads": H, "n_stages": len(C["stages"]),
           "n_hard_train": len(C["hard"]), "n_unfixed_train": len(C["unfixed"]),
           "n_cal": len(tr_outer), "cal_coverage": cal_meta["knn"]["cal_coverage"],
           "inner_heads": cal_meta["knn"]["inner_heads"],
           "knn_moved_off_base": float((kn["pick"] > 0).mean()),
           "tr_moved_off_base": float((chosen_tr > 0).mean()),
           "agree_with_routed": float((kn["pick"] == chosen_tr).mean()),
           "agree_with_margin": float((kn["pick"] == mpick + first).mean()),
           "mean_sigma": float(np.mean(kn["sigma"])),
           "mean_n_eff": float(np.mean(kn["n_eff"])),
           "mean_gain_days": float(np.mean(kn["gain"]))}

    rows = []
    for name in systems:
        p = preds[name]
        rows.append({"fold": k, "system": name, "n_test": n_te, **cov,
                     "wloss": weighted_pinball_np(p, y_te, w_te, aa, bb),
                     "accuracy": float((~wrong_mask(p, y_te, tau)).mean()),
                     "any_head_correct": float(correct_any.mean()),
                     **subgroup_scores(y_te, p, tau)})
    for h in range(H):
        p = P_te[h]
        rows.append({"fold": k, "system": f"head{h}", "n_test": n_te, **cov,
                     "wloss": weighted_pinball_np(p, y_te, w_te, aa, bb),
                     "accuracy": float((~wrong_mask(p, y_te, tau)).mean()),
                     "n_knn_to": int((kn["pick"] == h).sum()),
                     "n_routed_to": int((chosen_tr == h).sum()),
                     "n_margin_to": int((mpick + first == h).sum()),
                     "mean_local_E": float(np.mean(kn["E"][:, h][
                         np.isfinite(kn["E"][:, h])])) if
                     np.isfinite(kn["E"][:, h]).any() else np.nan,
                     "cal_mae": (float(np.nanmean(kn["A"][:, h]))
                                 if np.isfinite(kn["A"][:, h]).any() else np.nan),
                     "n_domain": int(len(domains[h - 1]["Z"])) if h else np.nan,
                     **subgroup_scores(y_te, p, tau)})

    # ------------------------------------------------------- row-level --
    err = lambda p: np.abs(np.asarray(p) - y_te)
    routing = pd.DataFrame({
        "fold": k, "row": te, "y_true_days": y_te, "preterm": y_te < tau,
        "knn_head": kn["pick"], "routed_head": chosen_tr,
        "margin_head": mpick + first, "global_head": knn["knn_global"]["pick"],
        "oracle_head": np.abs(P_te - y_te).argmin(axis=0),
        "knn_fell_back": kn["pick"] == 0,
        "E_chosen": kn["E"][np.arange(n_te), kn["pick"]],
        "E_base": kn["E"][:, 0], "gain_days": kn["gain"],
        "sigma": kn["sigma"], "n_eff": kn["n_eff"],
        "d1": kn["dk"][:, 0], "dK": kn["dk"][:, -1],
        "min_d_over_r": ratio_tr.min(axis=0) if len(domains) else np.inf,
        "knn_pred_days": preds["knn"], "base_pred_days": P_te[0],
        "routed_pred_days": routed, "margin_pred_days": margin_pred,
        "knn_abs_err": err(preds["knn"]), "base_abs_err": err(P_te[0]),
        "routed_abs_err": err(routed), "margin_abs_err": err(margin_pred),
        "oracle_abs_err": err(preds["oracle"]),
        "knn_correct": ~wrong_mask(preds["knn"], y_te, tau),
        "base_correct": ~wrong_mask(P_te[0], y_te, tau),
        "routed_correct": ~wrong_mask(routed, y_te, tau),
        "any_head_correct": correct_any})
    if "knn_insample" in preds:
        ki = knn["knn_insample"]
        routing["insample_head"] = ki["pick"]
        routing["insample_abs_err"] = err(preds["knn_insample"])

    # long format: one row per (test row, head), so the decision table the
    # router read can be redrawn or re-cut without refitting anything
    local = pd.DataFrame([
        {"fold": k, "row": int(te[i]), "head": h,
         "E_days": float(kn["E"][i, h]),
         "n_valid": int(np.isfinite(kn["A"][kn["idx"][i], h]).sum()),
         "pred_days": float(P_te[h, i]),
         "abs_err_days": float(abs(P_te[h, i] - y_te[i])),
         "chosen": bool(kn["pick"][i] == h),
         "eligible_trust": bool(eligible[h - 1, i]) if h else True}
        for i in range(n_te) for h in range(H)])

    dump = {"idx_train": tr_outer, "idx_test": te, "G_tr": C["G_tr"],
            "G_te": G_te, "y_train": y_days[tr_outer], "y_test": y_te,
            "P_te": P_te, "A_oof": kn["A"], "E": kn["E"], "pick": kn["pick"],
            "nn_idx": kn["idx"], "nn_d": kn["dk"], "nn_w": kn["w"],
            "chosen_trust": chosen_tr, "ratio_trust": ratio_tr,
            "hard": C["hard"], "mu": C["mu"], "sd": C["sd"]}
    if "knn_insample" in knn:
        dump["A_insample"] = knn["knn_insample"]["A"]
        dump["E_insample"] = knn["knn_insample"]["E"]

    sweep = {"D": D, "A": kn["A"], "P_te": P_te, "y_te": y_te}
    return rows, routing, local, preds, cov, dump, sweep


# ------------------------------------------------------------- the sweep --
def run_sweep(cache, ks, sigmas, a, tau, aa, bb):
    """Re-route every fold at every (K, sigma). Refits nothing - the calibration
    table, the distances and every head's test prediction are already fixed, and
    only the kernel that reads them changes.

    A sensitivity display. See the module docstring: the best cell here is not a
    result, because it was chosen by looking at the held-out folds.
    """
    out = []
    for K in ks:
        for sg in sigmas:
            per_fold = []
            for k, c in enumerate(cache):
                E, *_ = local_error(c["D"], c["A"], K, sg, a.min_neighbors)
                pick, _ = choose_head(E, a.min_gain)
                p = c["P_te"][pick, np.arange(len(c["y_te"]))]
                y = c["y_te"]
                w = preterm_weights_np(y, a.omega, a.softness, tau)
                per_fold.append({
                    "fold": k, "k": K, "sigma": sg,
                    "moved_off_base": float((pick > 0).mean()),
                    "wloss": weighted_pinball_np(p, y, w, aa, bb),
                    "accuracy": float((~wrong_mask(p, y, tau)).mean()),
                    **subgroup_scores(y, p, tau)})
            out += per_fold
    return pd.DataFrame(out)


# ----------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", default="results/knn")
    # the base model and the cascade: identical to cascade_last_layer.py, so the
    # only thing that differs between the two scripts' numbers is the router
    ap.add_argument("--omega", type=float, default=1.5)
    ap.add_argument("--ratio", type=float, default=1.5, help="R = a/b")
    ap.add_argument("--softness", type=float, default=7.0)
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--tau", type=float, default=PRETERM_TAU_DAYS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--folds-from", default=None,
                    help="a cv_weighted/cascade config.json, to reuse its exact "
                         "fold_val_idx instead of recomputing them")
    ap.add_argument("--inner-val", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--lr-patience", type=int, default=40)
    ap.add_argument("--no-early-stop", action="store_true")
    ap.add_argument("--delta", default="both", choices=["both", "weight"])
    ap.add_argument("--head-lr", type=float, default=1e-2)
    ap.add_argument("--delta-l2", type=float, default=0.0)
    ap.add_argument("--stage-epochs", type=int, default=500)
    ap.add_argument("--max-stages", type=int, default=10)
    # the new router
    ap.add_argument("--k", type=int, default=15,
                    help="K, the neighbourhood size. With ~108 calibration rows "
                         "per fold, K=3 is a 3-sample MAE estimate per head - "
                         "the sweep shows what that costs")
    ap.add_argument("--sigma", default="auto",
                    help="'auto' = the median neighbour distance of each query, "
                         "'inf' = unweighted kNN, or a number in standardised "
                         "latent units")
    ap.add_argument("--min-neighbors", type=int, default=3,
                    help="a head needs this many usable calibration neighbours "
                         "before it may be chosen at all")
    ap.add_argument("--min-gain", type=float, default=0.0,
                    help="days by which a specialist's local error must beat the "
                         "base's before it takes the row. 0 = the plain argmin")
    ap.add_argument("--calibrate", nargs="+", default=["oof"],
                    choices=["oof", "train"],
                    help="'oof' nests the whole construction inside the training "
                         "fold; 'train' is the leaky in-sample table, scored as "
                         "knn_insample for comparison")
    ap.add_argument("--n-inner", type=int, default=5,
                    help="inner splits for the out-of-fold calibration table")
    ap.add_argument("--sweep", action="store_true",
                    help="also re-route at a grid of (K, sigma). Sensitivity "
                         "only - not a selection procedure")
    ap.add_argument("--sweep-k", type=int, nargs="+",
                    default=[3, 5, 10, 15, 25, 40])
    ap.add_argument("--sweep-sigma", nargs="+",
                    default=["0.25", "0.5", "1.0", "2.0", "auto", "inf"])
    # the trust-region reference router
    ap.add_argument("--distance", default="nn", choices=["nn", "knn", "centroid"])
    ap.add_argument("--knn", type=int, default=3)
    ap.add_argument("--radius-pct", type=float, default=95.0)
    ap.add_argument("--radius-scale", type=float, default=1.0)
    ap.add_argument("--latent-scale", default="std", choices=["std", "none"])
    ap.add_argument("--tiebreak", default="nearest", choices=["nearest", "margin"])
    ap.add_argument("--no-margin-base", dest="margin_include_base",
                    action="store_false")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    if a.sigma not in ("auto", "inf"):
        float(a.sigma)                       # fail here, not inside the kernel
    if "oof" not in a.calibrate:
        ap.error("--calibrate must include 'oof': 'train' is the leaky table "
                 "kept for comparison, it is not a system to run on its own")

    device = torch.device(a.device)
    out = Path(a.out); (out / "preds").mkdir(parents=True, exist_ok=True)
    (out / "latent").mkdir(parents=True, exist_ok=True)
    tau = a.tau
    aa, bb = ab_from_ratio(a.ratio)
    objective = make_objective(aa, bb)
    cfg = {"width": a.width, "depth": a.depth, "epochs": a.epochs,
           "batch_size": a.batch_size, "lr": a.lr, "dropout": a.dropout,
           "patience": a.patience, "lr_patience": a.lr_patience,
           "early_stop": not a.no_early_stop, "seed": a.seed}

    combined, _ = load_raw(a.data_dir)
    feature_names = [c for c in combined.columns if c != TARGET_COLUMN]
    X = combined[feature_names].to_numpy(dtype=float)
    y_days = combined[TARGET_COLUMN].to_numpy(dtype=float)
    is_preterm = make_preterm_label(y_days)

    if a.folds_from:
        folds = [np.asarray(v, dtype=int) for v in
                 json.loads(Path(a.folds_from).read_text())["fold_val_idx"]]
    else:
        skf = StratifiedKFold(n_splits=a.n_folds, shuffle=True, random_state=a.seed)
        folds = [va for _, va in skf.split(X, is_preterm)]

    print(f"n={len(y_days)}  features={X.shape[1]}  "
          f"preterm share={is_preterm.mean():.3f}  tau={tau:.0f} d")
    print(f"base: mlp_{a.width}x{a.depth}, omega={a.omega:g}, R={a.ratio:g} "
          f"(a={aa:g}, b={bb:g}, q={q_from_ratio(a.ratio):.2f}), s={a.softness:g} d")
    print(f"router: local error, K={a.k}, sigma={a.sigma}, "
          f"min_neighbors={a.min_neighbors}, min_gain={a.min_gain:g} d")
    print(f"calibration: {'+'.join(a.calibrate)}"
          f"{f' ({a.n_inner} inner refits per fold)' if 'oof' in a.calibrate else ''}\n",
          flush=True)

    all_rows, all_routing, all_local, cache = [], [], [], []
    t0 = time.perf_counter()
    for k, te in enumerate(folds):
        tr_outer = np.setdiff1d(np.arange(len(y_days)), te)
        rows, routing, local, preds, cov, dump, sw = run_fold(
            k, tr_outer, te, X, y_days, is_preterm, cfg, a, tau, device,
            objective, aa, bb)
        all_rows += rows
        all_routing.append(routing); all_local.append(local); cache.append(sw)
        for name, p in preds.items():
            np.savez_compressed(out / "preds" / f"{name}_f{k}.npz",
                                idx=te, y_true=y_days[te], y_pred=p)
        np.savez_compressed(out / "latent" / f"fold{k}.npz", **dump)
        r = {x["system"]: x for x in rows}
        print(f"fold {k}: {cov['n_heads']} heads, calibration table "
              f"{cov['cal_coverage']:.0%} filled (inner heads {cov['inner_heads']})"
              f"  |  knn left base on {cov['knn_moved_off_base']:.0%} of rows, "
              f"agrees with the trust region on {cov['agree_with_routed']:.0%}"
              f"  |  MAE {r['base']['mae']:.1f} -> {r['knn']['mae']:.1f} d "
              f"(trust region {r['routed']['mae']:.1f}, global {r['knn_global']['mae']:.1f}, "
              f"oracle {r['oracle']['mae']:.1f})", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(out / "knn_folds.csv", index=False)
    pd.concat(all_routing, ignore_index=True).to_csv(out / "knn_routing.csv",
                                                     index=False)
    pd.concat(all_local, ignore_index=True).to_csv(out / "knn_local_error.csv",
                                                   index=False)
    summ = df.groupby("system", as_index=False).mean(numeric_only=True).merge(
        df.groupby("system").size().rename("n_folds_present").reset_index(),
        on="system")
    summ.to_csv(out / "knn_summary.csv", index=False)

    if a.sweep:
        sweep = run_sweep(cache, a.sweep_k, a.sweep_sigma, a, tau, aa, bb)
        sweep.to_csv(out / "knn_sweep.csv", index=False)
        print(f"\nsweep: {len(a.sweep_k)} x {len(a.sweep_sigma)} settings "
              f"re-routed on the same folds -> knn_sweep.csv")

    scored = [s for s in SYSTEMS + ["knn_insample"] if s in set(df.system)]
    (out / "config.json").write_text(json.dumps({
        "task": "local-error routing over the cascade's heads",
        "router": "E_h(z) = sum_i w_i |y_i - yhat_ih| / sum_i w_i over the K "
                  "nearest calibration latents, w_i = exp(-d_i^2 / 2 sigma^2); "
                  "h* = argmin_h E_h(z), ties to the base model",
        "calibration": "out-of-fold: the whole construction is refit n_inner "
                       "times inside the training fold and each held-out part is "
                       "predicted by the refit that did not see it. Head h of a "
                       "refit is assumed to be head h of the outer cascade.",
        "latent_note": "z_i comes from the OUTER backbone (in-sample) and is "
                       "used only to decide who is near whom; the errors are "
                       "out-of-sample",
        "sweep_note": "knn_sweep.csv re-routes the held-out folds and is a "
                      "sensitivity display, not a selection procedure",
        "systems": scored,
        "target": TARGET_COLUMN, "units": "days", "tau_days": tau,
        "arch": f"mlp_{a.width}x{a.depth}", "omega": a.omega, "ratio": a.ratio,
        "softness": a.softness, "a": aa, "b": bb, "q": q_from_ratio(a.ratio),
        "k": a.k, "sigma": a.sigma, "min_neighbors": a.min_neighbors,
        "min_gain": a.min_gain, "calibrate": a.calibrate, "n_inner": a.n_inner,
        "delta": a.delta, "head_lr": a.head_lr, "stage_epochs": a.stage_epochs,
        "max_stages": a.max_stages, "distance": a.distance, "knn": a.knn,
        "radius_pct": a.radius_pct, "radius_scale": a.radius_scale,
        "latent_scale": a.latent_scale, "tiebreak": a.tiebreak,
        "seed": a.seed, "n_folds": len(folds), "n_rows": int(len(y_days)),
        "fold_val_idx": [v.tolist() for v in folds], **cfg}, indent=2))

    cols = ["system", "mae", "mae_preterm", "mae_term", "bias", "accuracy",
            "sensitivity", "specificity", "wloss"]
    print(f"\ntotal {time.perf_counter() - t0:.0f}s -> {out}")
    print("\nmean over the 5 held-out folds:")
    print(summ[summ.system.isin(scored)][cols].round(3).to_string(index=False))
    print("\nper head (head0 = base): what the router believed and what it did:")
    hcols = ["system", "cal_mae", "mean_local_E", "n_knn_to", "n_routed_to",
             "n_margin_to", "mae", "accuracy"]
    print(summ[~summ.system.isin(scored)][hcols].round(3).to_string(index=False))
    m = summ[summ.system == "knn"].iloc[0]
    print(f"\nthe router left the base model on {m.knn_moved_off_base:.0%} of rows; "
          f"it agrees with the trust region on {m.agree_with_routed:.0%} and with "
          f"the margin router on {m.agree_with_margin:.0%}")
    print(f"kernel: mean sigma {m.mean_sigma:.2f} standardised latent units, "
          f"mean effective neighbourhood {m.mean_n_eff:.1f} of K={a.k} rows")
    print("\n'oracle' is a CEILING, not a system. 'knn_global' is the same "
          "estimator with no locality at all - the gap from it to 'knn' is what "
          "the neighbourhood is worth.")
    print(f"\nnext: python plots_knn.py --dir {a.out}")


if __name__ == "__main__":
    main()
