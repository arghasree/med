#!/usr/bin/env python
"""A SOFT router: logistic regression on the preterm class, used as a blend
weight between the base model and the first cascade head.

    p(x)    = P(term | x)         logistic regression, fit on the training fold
    yhat    = (1 - p) * f_base(x)  +  p * f_head1(x)
    f_base  = the base model, head 0 of the cascade
    f_head1 = head 1, the first correction the cascade trained

Every router before this one was a SELECTION rule. The trust region picks at
most one head and refuses the rest; the margin rule picks the loudest; the
local-error rule picks whichever head was most accurate nearby. All three throw
away every head they did not pick, and all three can be catastrophically wrong
on one row because the decision is a step function of the evidence.

This one never picks. It slides continuously between two fixed models, and the
class probability is what slides it. A row the classifier is sure is term
(p ~ 1) is answered by head 1; a row it is sure is preterm (p ~ 0) is answered
by the base model; a row it cannot call (p ~ 0.5) gets the average of the two,
which is the honest thing to do when the router has no information.

Why these two models, and which way round
-----------------------------------------
Head 1 is trained on exactly the training rows the base model puts on the wrong
side of tau. In results/cascade that is 61 of 108 training rows, so head 1 is
not a preterm detector bolted onto a working regressor - it is a correction
fitted to the majority of the fold, and the base model it corrects scores 0.40
accuracy at tau against head 1's 0.69, while head 1's MAE is the worse of the
two. The two therefore trade against each other rather than specialising
cleanly, and which of them a term-looking row should be sent to is an empirical
question, not one to settle from the construction.

So the direction is fixed by the request - p, the probability of TERM, is the
weight on head 1 - and the opposite direction is scored beside it as
`p_flipped`. That row, and the `class_oracle` ceiling, are what decide whether
this orientation was the right one; they are in the table precisely so the
choice is measured rather than asserted.

What is scored beside it
------------------------
  base          f_base alone, i.e. the p -> 0 end        (a component)
  head1         f_head1 alone, i.e. the p -> 1 end       (a component)
  avg           p == 0.5 everywhere, i.e. the constant blend.   THE control.
                If `soft` does not beat this, the logistic regression is
                contributing nothing and the gain is just "two models averaged".
  hard          the same p thresholded at 0.5 - head 1 above it, base below,
                no blending. The T -> 0 limit of the sweep. Isolates what the
                SOFTNESS is worth.
  soft          the system above                                THE HEADLINE
  soft_alt      the same blend with p fit in the other feature space (latent vs
                raw 23 features), so the choice of what the router looks at is
                visible rather than asserted
  p_flipped     p * f_base + (1 - p) * f_head1 - the OTHER direction. If this
                beats `soft`, the weight belongs on the other model and the
                orientation should be reconsidered.
  routed        the trust-region router      (cascade_last_layer.py)
  margin        the margin router            (cascade_last_layer.py)
  class_oracle  the blend with the TRUE label as p: 1 for term, 0 for preterm,
                so term rows are answered by head 1 and preterm rows by the
                base model. A CEILING - what a perfect classifier would buy for
                this pair of models in THIS orientation, and therefore the most
                any router of this shape can deliver. If it lands below `base`,
                the orientation itself is the problem and no classifier, however
                good, can rescue it.
  oracle        per-row best head, chosen with the answer in hand. A CEILING.

The two ceilings are the point of the table. `class_oracle` bounds THIS router;
`oracle` bounds the cascade. If soft sits near class_oracle, the classifier is
as good as it needs to be and further work belongs in the heads. If it sits far
below, the classifier is the bottleneck and its AUC is the thing to improve.

What the router looks at (--features)
-------------------------------------
  latent  the 8-d penultimate activation of the frozen backbone, standardised
          on the training fold - the SAME space the trust region and the
          local-error router measure distances in, so the routers differ in
          their rule and not in their ruler. Default.
  raw     the 23 input features, min-max scaled inside the pipeline. This is
          the linear classifier auc_ceiling.py already measured, so its AUC is
          a known quantity rather than a new one.

Both are fit every run; --features only says which one is the headline `soft`.

Temperature (--sweep)
---------------------
    p_T = sigmoid( logit(p) / T )

One axis that contains all three systems: T -> 0 is `hard`, T = 1 is `soft`,
T -> inf is `avg`. The sweep re-blends the SAME held-out predictions at every
(C, T), so it costs one logistic regression per cell and no network fits. It is
a SENSITIVITY DISPLAY, not a selection procedure - reading the best cell off it
and reporting that number would be selection on the test folds. The headline is
T = 1, C = --C, fixed before the run.

Honesty of p
------------
The logistic regression is fit on training-fold rows only, against the true
preterm label - never against "which model won", so there is no stacking leak
of the kind knn_router.py had to build an out-of-fold table for. The test fold
is touched once, at scoring. The one caveat, stated so it is not discovered
later: in the `latent` space the coordinates come from a backbone that was fit
on those same training rows, so p is fit on in-sample latents and may be
sharper on train than it is on test. That is why the held-out ROC and the
reliability curve (figures l2) are reported, not just the AUC.

Protocol: the same 5 stratified folds as cv_weighted.py, cascade_last_layer.py
and knn_router.py (pass --folds-from results/weighted/config.json).

Usage (this script submits nothing):
  python logreg_router.py --out results/logreg --folds-from results/weighted/config.json
  python logreg_router.py --out results/logreg --features raw --sweep
  python plots_logreg.py --dir results/logreg
"""
import argparse, json, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from data_preprocess import (load_raw, make_preterm_label, TARGET_COLUMN,
                             DEFAULT_DATA_DIR)
from preterm_loss import (PRETERM_TAU_DAYS, ab_from_ratio, q_from_ratio,
                          preterm_weights_np, weighted_pinball_np, make_objective)
from cv_weighted import subgroup_scores
from cascade_last_layer import (build_cascade, latents, head_predict, wrong_mask,
                                trust_region_route, margin_route)

SPACES = ("latent", "raw")
SYSTEMS = ["base", "head1", "avg", "hard", "soft", "soft_alt", "p_flipped",
           "routed", "margin", "class_oracle", "oracle"]
CEILINGS = ("class_oracle", "oracle")


# --------------------------------------------------------------- the blend --
def blend(p, f_base, f_head1):
    """The requested combiner: (1 - p) * f_base + p * f_head1.

    p is P(term), so p -> 1 hands the row to head 1 and p -> 0 hands it to the
    base model. Written out rather than inlined because it appears in the
    scoring, in the sweep and in the figures, and the three must not drift.
    """
    p = np.asarray(p, dtype=float)
    return (1.0 - p) * np.asarray(f_base, float) + p * np.asarray(f_head1, float)


def sharpen(p, T):
    """p_T = sigmoid(logit(p) / T). T = 1 is p itself.

    T -> 0   step at 0.5, i.e. hard selection
    T -> inf constant 0.5, i.e. the plain average
    so one scalar sweeps the whole family the three scored systems sit in.
    """
    p = np.clip(np.asarray(p, dtype=float), 1e-9, 1.0 - 1e-9)
    if not np.isfinite(T):
        return np.full_like(p, 0.5)
    if T <= 0:
        return (p >= 0.5).astype(float)
    return 1.0 / (1.0 + np.exp(-np.log(p / (1.0 - p)) / T))


# ------------------------------------------------------------- the router --
def fit_router(F_tr, cls_tr, space, C, class_weight, seed):
    """Logistic regression on the preterm label. Returns the fitted pipeline.

    The scaler lives INSIDE the pipeline so it is fit on the training rows of
    this fold and nothing else - the same discipline auc_ceiling.py uses.
    `latent` gets a StandardScaler because the latent units are activations with
    no shared scale; `raw` gets the MinMaxScaler the rest of the project feeds
    the network with, so the coefficients are comparable to auc_ceiling's.
    """
    lr = LogisticRegression(C=C, max_iter=5000, random_state=seed,
                            class_weight=(None if class_weight == "none"
                                          else class_weight))
    scaler = StandardScaler() if space == "latent" else MinMaxScaler()
    pipe = make_pipeline(scaler, lr)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        pipe.fit(F_tr, cls_tr)
    return pipe


def p_term(pipe, F):
    """P(term), i.e. P(class 0). Read off classes_ rather than assuming column
    order, because a fold with an unusual label ordering would silently invert
    the whole router."""
    j = int(list(pipe.classes_).index(1))          # 1 == preterm
    return 1.0 - pipe.predict_proba(F)[:, j]


def router_quality(cls_te, p):
    """How good the classifier is on the held-out fold, on its own terms.

    AUC is undefined on a fold with one class; with 27 rows and ~8 preterm that
    does not happen under stratification, but the guard costs nothing.
    """
    pp = 1.0 - np.asarray(p, float)                # P(preterm)
    y = np.asarray(cls_te, int)
    auc = (float(roc_auc_score(y, pp)) if 0 < y.sum() < len(y) else np.nan)
    return {"router_auc": auc,
            "router_brier": float(np.mean((pp - y) ** 2)),
            "router_acc": float(np.mean((pp >= 0.5).astype(int) == y)),
            "mean_p_term": float(np.mean(p)),
            "share_p_gt_half": float(np.mean(np.asarray(p) >= 0.5))}


# ------------------------------------------------------------- one fold --
def run_fold(k, tr_outer, te, X, y_days, is_preterm, cfg, a, tau, device,
             objective, aa, bb, feature_names):
    """The cascade (unchanged), then the logistic router blended over it."""
    nf = X.shape[1]
    C = build_cascade(X, y_days, is_preterm, tr_outer, cfg, a, tau, device,
                      objective)
    heads, domains = C["heads"], C["domains"]
    H, y_te, n_te = len(heads), y_days[te], len(te)
    cls_te = is_preterm[te]

    Z_te = latents(C["model"], X[te], C["scalers"], nf, C["layer"], device)
    G_te = (Z_te - C["mu"]) / C["sd"]
    P_te = np.stack([C["to_days"](head_predict(Z_te, C["w0"], C["b0"],
                                               h["dw"], h["db"])) for h in heads])

    # f_base and f_head1, named the way the request names them
    f_base = P_te[0]
    if H > 1:
        f_head1 = P_te[1]
    else:
        # no correction was trained in this fold: the blend has nothing to blend
        # with and degenerates to the base model. Recorded, not silently hidden.
        f_head1 = P_te[0]
        print(f"  [warn] fold {k}: the cascade produced no head 1; "
              f"f_head1 falls back to the base model and every blended system "
              f"equals `base` for this fold", flush=True)

    # ---- the router, fit in both feature spaces ----
    F = {"latent": (C["G_tr"], G_te),
         "raw": (X[tr_outer], X[te])}
    pipes, P = {}, {}
    for space in SPACES:
        F_tr, F_te = F[space]
        pipes[space] = fit_router(F_tr, is_preterm[tr_outer], space, a.C,
                                  a.class_weight, cfg["seed"])
        P[space] = p_term(pipes[space], F_te)
    p = P[a.features]
    p_alt = P[[s for s in SPACES if s != a.features][0]]

    # ---- the systems ----
    preds = {"base": f_base, "head1": f_head1,
             "avg": blend(np.full(n_te, 0.5), f_base, f_head1),
             "hard": blend(sharpen(p, 0.0), f_base, f_head1),
             "soft": blend(p, f_base, f_head1),
             "soft_alt": blend(p_alt, f_base, f_head1),
             "p_flipped": blend(1.0 - p, f_base, f_head1),
             "class_oracle": blend(1.0 - cls_te, f_base, f_head1)}

    # the two selection routers, run from cascade_last_layer's own code so the
    # comparison is between rules and not between two implementations
    margins = np.abs(P_te - tau)
    chosen_tr, d_tr, ratio_tr, eligible = trust_region_route(
        G_te, domains, a.distance, margins, a.tiebreak)
    preds["routed"] = P_te[chosen_tr, np.arange(n_te)]
    margin_pred, mpick, first = margin_route(P_te, tau, a.margin_include_base)
    preds["margin"] = margin_pred
    preds["oracle"] = P_te[np.abs(P_te - y_te).argmin(axis=0), np.arange(n_te)]
    correct_any = ~wrong_mask(P_te, np.broadcast_to(y_te, P_te.shape),
                              tau).all(axis=0)

    # ---------------------------------------------------------- scoring --
    w_te = preterm_weights_np(y_te, a.omega, a.softness, tau)
    base_ok = ~wrong_mask(f_base, y_te, tau)
    soft_ok = ~wrong_mask(preds["soft"], y_te, tau)
    cov = {"n_heads": H, "n_stages": len(C["stages"]),
           "n_hard_train": len(C["hard"]), "n_unfixed_train": len(C["unfixed"]),
           **router_quality(cls_te, p),
           "alt_auc": router_quality(cls_te, p_alt)["router_auc"],
           # how far the blend actually moves the base model, in days
           "mean_shift_days": float(np.mean(np.abs(preds["soft"] - f_base))),
           "max_shift_days": float(np.max(np.abs(preds["soft"] - f_base))),
           # rows the blend carries across tau, and which way that went
           "n_crossed_tau": int(np.sum((preds["soft"] < tau) != (f_base < tau))),
           "n_rescued": int(np.sum(~base_ok & soft_ok)),
           "n_broken": int(np.sum(base_ok & ~soft_ok)),
           "separation_days": float(np.mean(np.abs(f_base - f_head1)))}

    rows = []
    for name in SYSTEMS:
        q = preds[name]
        rows.append({"fold": k, "system": name, "n_test": n_te, **cov,
                     "wloss": weighted_pinball_np(q, y_te, w_te, aa, bb),
                     "accuracy": float((~wrong_mask(q, y_te, tau)).mean()),
                     "any_head_correct": float(correct_any.mean()),
                     "is_ceiling": name in CEILINGS,
                     **subgroup_scores(y_te, q, tau)})
    for h in range(2, H):        # head0 is `base`, head1 is `head1`, already scored
        rows.append({"fold": k, "system": f"head{h}", "n_test": n_te, **cov,
                     "wloss": weighted_pinball_np(P_te[h], y_te, w_te, aa, bb),
                     "accuracy": float((~wrong_mask(P_te[h], y_te, tau)).mean()),
                     "is_ceiling": False,
                     "n_routed_to": int((chosen_tr == h).sum()),
                     **subgroup_scores(y_te, P_te[h], tau)})

    # ------------------------------------------------------- row-level --
    err = lambda q: np.abs(np.asarray(q, float) - y_te)
    routing = pd.DataFrame({
        "fold": k, "row": te, "y_true_days": y_te, "preterm": cls_te.astype(bool),
        "p_term": p, "p_term_alt": p_alt,
        "p_term_latent": P["latent"], "p_term_raw": P["raw"],
        "f_base_days": f_base, "f_head1_days": f_head1,
        "soft_days": preds["soft"], "hard_days": preds["hard"],
        "avg_days": preds["avg"], "routed_days": preds["routed"],
        "margin_days": margin_pred,
        "shift_days": preds["soft"] - f_base,
        "f_base_abs_err": err(f_base), "f_head1_abs_err": err(f_head1),
        "soft_abs_err": err(preds["soft"]), "hard_abs_err": err(preds["hard"]),
        "avg_abs_err": err(preds["avg"]), "routed_abs_err": err(preds["routed"]),
        "oracle_abs_err": err(preds["oracle"]),
        "base_correct": base_ok, "head1_correct": ~wrong_mask(f_head1, y_te, tau),
        "soft_correct": soft_ok,
        "hard_correct": ~wrong_mask(preds["hard"], y_te, tau),
        "routed_correct": ~wrong_mask(preds["routed"], y_te, tau),
        "any_head_correct": correct_any,
        "routed_head": chosen_tr, "margin_head": mpick + first,
        "min_d_over_r": (ratio_tr.min(axis=0) if len(domains) else
                         np.full(n_te, np.inf)),
        "n_eligible": eligible.sum(axis=0) if len(domains) else np.zeros(n_te, int)})

    coef = []
    for space in SPACES:
        names = ([f"z{i}" for i in range(C["G_tr"].shape[1])] if space == "latent"
                 else list(feature_names))
        w = np.asarray(pipes[space][-1].coef_, dtype=float).ravel()
        coef += [{"fold": k, "space": space, "feature": nm, "coef": float(v),
                  "intercept": float(pipes[space][-1].intercept_[0]),
                  "auc": cov["router_auc"] if space == a.features
                         else cov["alt_auc"]}
                 for nm, v in zip(names, w)]

    dump = {"idx_train": tr_outer, "idx_test": te, "G_tr": C["G_tr"],
            "G_te": G_te, "y_train": y_days[tr_outer], "y_test": y_te,
            "cls_train": is_preterm[tr_outer], "cls_test": cls_te,
            "P_te": P_te, "p_term": p, "p_term_alt": p_alt,
            "f_base": f_base, "f_head1": f_head1, "soft": preds["soft"],
            "chosen_trust": chosen_tr, "hard_rows": C["hard"],
            "mu": C["mu"], "sd": C["sd"],
            "radii": np.array([dm["radius"] for dm in domains], dtype=float)}
    for j, dm in enumerate(domains):
        dump[f"domain_pos_{j}"] = np.asarray(dm["Z_pos"], dtype=int)

    # everything the (C, T) sweep needs, so it refits no network
    cache = {"F_tr": F[a.features][0], "F_te": F[a.features][1],
             "cls_tr": is_preterm[tr_outer], "cls_te": cls_te,
             "f_base": f_base, "f_head1": f_head1, "y_te": y_te, "w_te": w_te}
    return rows, routing, pd.DataFrame(coef), preds, cov, dump, cache


# ------------------------------------------------------------- the sweep --
def run_sweep(caches, Cs, Ts, a, tau, aa, bb):
    """Re-blend every fold at every (C, T). One logistic regression per (fold,
    C); the two model predictions are already fixed, so nothing else is refit.

    A SENSITIVITY DISPLAY. Every cell is scored on the same held-out folds the
    headline is scored on, so the best cell is not a result.
    """
    rows = []
    for k, c in enumerate(caches):
        for Cval in Cs:
            pipe = fit_router(c["F_tr"], c["cls_tr"], a.features, Cval,
                              a.class_weight, a.seed)
            p = p_term(pipe, c["F_te"])
            auc = router_quality(c["cls_te"], p)["router_auc"]
            for T in Ts:
                q = blend(sharpen(p, T), c["f_base"], c["f_head1"])
                rows.append({
                    "fold": k, "C": Cval, "T": T, "router_auc": auc,
                    "limit": ("hard" if T <= 0 else
                              "avg" if not np.isfinite(T) else
                              "soft" if T == 1.0 else ""),
                    "wloss": weighted_pinball_np(q, c["y_te"], c["w_te"], aa, bb),
                    "accuracy": float((~wrong_mask(q, c["y_te"], tau)).mean()),
                    **subgroup_scores(c["y_te"], q, tau)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", default="results/logreg")
    # the router
    ap.add_argument("--features", default="latent", choices=list(SPACES),
                    help="what the logistic regression reads. Both are fit and "
                         "scored; this one is the headline `soft`")
    ap.add_argument("--C", type=float, default=1.0,
                    help="inverse L2 strength. Fixed before the run, as in "
                         "auc_ceiling.py's `fixed` mode - nothing is tuned")
    ap.add_argument("--class-weight", default="none",
                    choices=["none", "balanced"],
                    help="'balanced' re-weights the classes, which changes what "
                         "p MEANS: it is no longer P(term) but a re-based score, "
                         "and the blend is no longer a posterior average")
    ap.add_argument("--sweep", action="store_true",
                    help="write the (C, temperature) sensitivity table")
    ap.add_argument("--sweep-C", type=float, nargs="+",
                    default=[0.01, 0.1, 1.0, 10.0, 100.0])
    ap.add_argument("--sweep-T", type=float, nargs="+",
                    default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0,
                             10.0, np.inf])
    # the loss / base model, identical to cascade_last_layer.py
    ap.add_argument("--omega", type=float, default=1.5)
    ap.add_argument("--ratio", type=float, default=1.5, help="R = a/b")
    ap.add_argument("--softness", type=float, default=7.0)
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--tau", type=float, default=PRETERM_TAU_DAYS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--folds-from", default=None,
                    help="a cv_weighted config.json, to reuse its exact folds")
    ap.add_argument("--inner-val", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--lr-patience", type=int, default=40)
    ap.add_argument("--no-early-stop", action="store_true")
    # the cascade, identical to cascade_last_layer.py - not swept here
    ap.add_argument("--delta", default="both", choices=["both", "weight"])
    ap.add_argument("--head-lr", type=float, default=1e-2)
    ap.add_argument("--delta-l2", type=float, default=0.0)
    ap.add_argument("--stage-epochs", type=int, default=500)
    ap.add_argument("--max-stages", type=int, default=10)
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
    print(f"router: logistic regression on {a.features} features, C={a.C:g}, "
          f"class_weight={a.class_weight}")
    print(f"blend:  yhat = (1 - p) * f_base + p * f_head1,  p = P(term), "
          f"f_base = base, f_head1 = head 1\n", flush=True)

    all_rows, all_routing, all_coef, caches = [], [], [], []
    t0 = time.perf_counter()
    for k, te in enumerate(folds):
        tr_outer = np.setdiff1d(np.arange(len(y_days)), te)
        rows, routing, coef, preds, cov, dump, cache = run_fold(
            k, tr_outer, te, X, y_days, is_preterm, cfg, a, tau, device,
            objective, aa, bb, feature_names)
        all_rows += rows
        all_routing.append(routing)
        all_coef.append(coef)
        caches.append(cache)
        for name in SYSTEMS:
            np.savez_compressed(out / "preds" / f"{name}_f{k}.npz",
                                idx=te, y_true=y_days[te], y_pred=preds[name])
        np.savez_compressed(out / "latent" / f"fold{k}.npz", **dump)
        r = {x["system"]: x for x in rows}
        print(f"fold {k}: {cov['n_heads'] - 1} head(s), router AUC "
              f"{cov['router_auc']:.3f} (alt {cov['alt_auc']:.3f}), "
              f"mean p {cov['mean_p_term']:.2f}, blend moves the base "
              f"{cov['mean_shift_days']:.1f} d on average, "
              f"{cov['n_crossed_tau']} rows across tau "
              f"(+{cov['n_rescued']} / -{cov['n_broken']})  |  "
              f"acc base {r['base']['accuracy']:.3f} head1 "
              f"{r['head1']['accuracy']:.3f} avg {r['avg']['accuracy']:.3f} "
              f"-> soft {r['soft']['accuracy']:.3f}  |  MAE base "
              f"{r['base']['mae']:.1f} -> soft {r['soft']['mae']:.1f}",
              flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(out / "logreg_folds.csv", index=False)
    pd.concat(all_routing, ignore_index=True).to_csv(
        out / "logreg_routing.csv", index=False)
    pd.concat(all_coef, ignore_index=True).to_csv(out / "logreg_coef.csv",
                                                  index=False)
    summ = df.groupby("system", as_index=False).mean(numeric_only=True).merge(
        df.groupby("system").size().rename("n_folds_present").reset_index(),
        on="system")
    summ.to_csv(out / "logreg_summary.csv", index=False)

    if a.sweep:
        sw = run_sweep(caches, a.sweep_C, a.sweep_T, a, tau, aa, bb)
        sw.to_csv(out / "logreg_sweep.csv", index=False)
        print(f"\nsweep: {len(a.sweep_C)} C x {len(a.sweep_T)} T x "
              f"{len(folds)} folds -> logreg_sweep.csv")

    (out / "config.json").write_text(json.dumps({
        "task": "soft router: logistic-regression class probability as a blend "
                "weight between the base model and the first cascade head",
        "blend": "yhat = (1 - p) * f_base + p * f_head1",
        "p": "P(term | x) from a logistic regression fit on the training fold "
             "against the true preterm label",
        "f_base": "the base model, head 0 of the cascade",
        "f_head1": "head 1, the first cascade correction",
        "ceilings": "class_oracle uses the true label as p (term -> head 1, "
                    "preterm -> base) and bounds THIS router in THIS "
                    "orientation; oracle is the per-row best head and bounds "
                    "the cascade",
        "features": a.features, "C": a.C, "class_weight": a.class_weight,
        "sweep_C": list(a.sweep_C) if a.sweep else None,
        "sweep_T": [None if not np.isfinite(t) else t for t in a.sweep_T]
                   if a.sweep else None,
        "target": TARGET_COLUMN, "units": "days", "tau_days": tau,
        "arch": f"mlp_{a.width}x{a.depth}", "omega": a.omega, "ratio": a.ratio,
        "softness": a.softness, "a": aa, "b": bb, "q": q_from_ratio(a.ratio),
        "delta": a.delta, "head_lr": a.head_lr, "delta_l2": a.delta_l2,
        "stage_epochs": a.stage_epochs, "max_stages": a.max_stages,
        "distance": a.distance, "knn": a.knn, "radius_pct": a.radius_pct,
        "radius_scale": a.radius_scale, "latent_scale": a.latent_scale,
        "tiebreak": a.tiebreak, "feature_names": feature_names,
        "seed": a.seed, "n_folds": a.n_folds, "n_rows": int(len(y_days)),
        "fold_val_idx": [v.tolist() for v in folds], **cfg}, indent=2))

    cols = ["system", "accuracy", "sensitivity", "specificity", "mae",
            "mae_preterm", "mae_term", "bias", "wloss"]
    print(f"\ntotal {time.perf_counter() - t0:.0f}s -> {out}")
    print("\nmean over the 5 held-out folds:")
    print(summ[summ.system.isin(SYSTEMS)][cols].round(3).to_string(index=False))
    print(f"\nrouter: held-out AUC {summ.router_auc.mean():.3f}, Brier "
          f"{summ.router_brier.mean():.3f}, mean p(term) "
          f"{summ.mean_p_term.mean():.2f}")
    print("read the table in this order: `avg` is the control - if `soft` does "
          "not beat it, the logistic regression is contributing nothing and the "
          "gain is two models averaged. `hard` isolates what the SOFTNESS is "
          "worth. `p_flipped` is the orientation check - if it wins, the weight "
          "belongs on the other model. `class_oracle` is the ceiling for this "
          "router in this orientation, `oracle` for the cascade.")
    print("\nnext: python plots_logreg.py --dir", out)


if __name__ == "__main__":
    main()
