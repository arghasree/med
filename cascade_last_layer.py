#!/usr/bin/env python
"""Cascading last-layer ensemble with a trust-region router: a chain of
frozen-backbone heads, each trained only on what the previous one still gets
wrong, and each answering only for test rows that land near the rows it saw.

The construction
----------------
Fit the ordinary mlp_8x2 under the weighted loss at (omega, R, s) - the base
model, stage 0. Threshold its predictions at tau = 259 d and collect the n
TRAINING rows it puts on the wrong side. Then, repeatedly:

  stage i   a new head w_i = (w0 + dw_i, b0 + db_i). w0, b0 are the base
            model's output layer, frozen; dw_i, db_i start at zero and are the
            only trainable parameters in the whole network. It is trained on
            the rows stage i-1 still misclassifies, under the same weighted
            objective L_w, and stops the moment every one of those rows lands
            on the correct side of tau.
  the rows it fixed are done; the rest are handed to stage i+1.

The cascade ends when nothing is left misclassified, when a stage fixes nothing
(otherwise it would loop forever on rows no last-layer correction can reach),
or at --max-stages. A stage that fixed nothing is logged in cascade_stages.csv
but kept out of the router, so n_stages can exceed the number of heads by one.

The backbone never moves, so every head reads the same 8-dimensional latent and
is just an affine readout of it. That is what makes this cheap - the latents
are computed once per fold and every stage after that is linear algebra on at
most a few dozen rows - and it is also what makes the router below possible: a
head's training rows are a set of points in a FIXED space, so "near the region
this head was trained on" is a distance, not a metaphor.

The router: trust regions, with the base model as the default
-------------------------------------------------------------
No sample is forced onto a specialist. Head k is eligible for a test row only
if that row's latent lands inside the head's domain:

    d_k(z) < r_k,   r_k = the --radius-pct percentile of the same distance
                          statistic computed WITHIN the head's own training
                          rows, leave-one-out

If no head is eligible, the base model answers. That is the point: it removes
the failure mode where a specialist wins a row it has never seen anything like,

    base 255 d, head 4 320 d, tau 259  ->  a margin router picks head 4 because
    |320 - 259| >> |255 - 259|, and it is confidently wrong

because head 4's domain is a handful of latents nowhere near this row, so it
never gets a vote. Distances are measured after standardising the latent units
on the training fold (--latent-scale), so one high-variance unit cannot set the
geometry on its own; d_k is a nearest-neighbour statistic by default
(--distance), and the same statistic defines r_k, so the radius is in the units
its own domain lives in.

Ties, when several heads are eligible, go to the head with the smallest d_k/r_k
- deepest inside its own region, and scale-free across heads with different
radii. --tiebreak margin restores the old |y_hat - tau| rule among the eligible
heads only.

The old margin router is kept as a scored reference system ("margin") next to
the trust-region one ("routed"), because the difference between them is the
entire argument for this router and it costs nothing to show it.

Ceilings, not systems
---------------------
Two more reference rows: "oracle" (the per-row best head, chosen with the
answer in hand - an MAE ceiling no router can beat) and any_head_correct (the
fraction of rows SOME head classifies correctly). The gap from routed to those
is the router's; the gap from those to base is the cascade's.

Protocol
--------
5-fold stratified CV on the preterm label, the same splits cv_weighted.py uses,
so "test" means the same held-out folds the sweep scored and the numbers sit
next to results/weighted/cv_weighted_cells.csv. Everything - base fit, hard-row
selection, every stage, every trust region - happens inside the training fold.
The test fold is touched once, at scoring.

Fixed by decision, per the request: mlp_8x2, omega = 1.5, R = 1.5.

Usage (this script submits nothing):
  python cascade_last_layer.py --out results/cascade
  python cascade_last_layer.py --out results/cascade --radius-pct 90 --distance knn
  python plot_w8_cell.py --dir results/cascade --cells base routed --no-neutral
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split

from data_preprocess import (load_raw, make_preterm_label, _apply_features,
                             _apply_target, TARGET_COLUMN, DEFAULT_DATA_DIR)
from train import set_seed
from preterm_loss import (PRETERM_TAU_DAYS, ab_from_ratio, q_from_ratio,
                          preterm_weights, preterm_weights_np,
                          weighted_pinball_np, make_objective)
from cv_weighted import subgroup_scores
# fit_model is cv_weighted.fit_one with the model handed back instead of thrown
# away; pca_latent.py already needed exactly that, so it lives there and is
# imported rather than written a third time
from pca_latent import fit_model, latent_layer_name
from visualize import extract_penultimate_features

SYSTEMS = ("base", "routed", "margin", "oracle")


# ------------------------------------------------------------- helpers --
def scaled_tau(scalers, tau):
    """tau in the scaled units the network predicts in.

    The target scaler is a MinMaxScaler, so days -> scaled is affine and
    `pred < tau` can be checked without leaving the graph or round-tripping
    through inverse_transform on every epoch.
    """
    lo = float(scalers["target_scaler"].data_min_[0])
    hi = float(scalers["target_scaler"].data_max_[0])
    return (tau - lo) / (hi - lo), lo, hi - lo


def head_predict(Z, w, b, dw, db):
    """One head's prediction in SCALED units: z . (w + dw) + (b + db)."""
    return Z @ (w + dw).ravel() + float(b + db)


def latents(model, X_rows, scalers, nf, layer, device):
    """Penultimate activations for the given rows, dropout off, backbone frozen."""
    Xs = _apply_features(X_rows, scalers, nf)
    return np.asarray(extract_penultimate_features(model, Xs, layer,
                                                   device=str(device)), dtype=float)


def wrong_mask(pred_days, y_days, tau):
    """Misclassified = predicted and true land on opposite sides of tau."""
    return (np.asarray(pred_days) < tau) != (np.asarray(y_days) < tau)


# ------------------------------------------------------- trust regions --
def pairwise(A, B):
    """Euclidean distances, (len(A), len(B)). The arrays here are at most a few
    dozen rows of 8 numbers, so the memory-hungry form is the cheap one."""
    return np.sqrt(np.maximum(((A[:, None, :] - B[None, :, :]) ** 2).sum(-1), 0.0))


def domain_distance(D, mode, m):
    """Collapse a (queries x domain) distance matrix into one number per query.

    nn        distance to the single closest training row of that head
    knn       mean distance to its m closest rows - steadier than nn when one
              domain row happens to sit next to the query by accident
    centroid  distance to the domain's mean latent; blind to its shape, kept
              because with 3 rows a shape is not a thing that exists
    """
    if mode == "centroid":
        return D.ravel()                    # D already holds centroid distances
    if mode == "nn" or m <= 1:
        return D.min(axis=1)
    part = np.sort(D, axis=1)[:, :m]
    return part.mean(axis=1)


def trust_region(Zd, mode, knn, pct, floor):
    """(radius, m) for one head, from its own training rows, leave-one-out.

    The radius is a percentile of the SAME statistic the query is scored with,
    computed on the domain against itself with the self-distance excluded. Using
    a different statistic for the two would make `d_k(z) < r_k` a comparison
    between two different rulers.

    A domain of one row has no within-neighbourhood distance at all, so it falls
    back to `floor` - the median nearest-neighbour distance over the whole
    training fold, i.e. "as near as rows in this latent typically are".
    """
    n = len(Zd)
    m = max(1, min(knn, n - 1))
    if mode == "centroid":
        d = np.linalg.norm(Zd - Zd.mean(axis=0, keepdims=True), axis=1)
    elif n < 2:
        return float(floor), m
    else:
        D = pairwise(Zd, Zd)
        np.fill_diagonal(D, np.inf)
        d = domain_distance(D, mode, m)
    return float(np.percentile(d, pct)), m


def latent_floor(Z):
    """Median nearest-neighbour distance over the training fold: the scale at
    which rows in this latent space are simply 'near each other'."""
    if len(Z) < 2:
        return 1.0
    D = pairwise(Z, Z)
    np.fill_diagonal(D, np.inf)
    return float(np.median(D.min(axis=1)))


# ---------------------------------------------------------- the routers --
def trust_region_route(G_te, domains, distance, margins, tiebreak):
    """Which head, if any, is allowed to answer each test row.

    d[j, i] = how far test row i is from specialist j's training rows, in the
    standardised latent; ratio = d / that specialist's own radius, so heads with
    different-sized domains are compared on the same scale. `chosen == 0` means
    no head's trust region contains the row and the base model answers - the
    whole point of this router.

    Lives here rather than inline in run_fold because knn_router.py scores this
    router as its reference system, and a reimplementation would make the
    comparison a comparison of two implementations.
    """
    n_te = len(G_te)
    d = np.full((len(domains), n_te), np.inf)
    ratio = np.full((len(domains), n_te), np.inf)
    for j, dom in enumerate(domains):
        D = (pairwise(G_te, dom["Z"].mean(axis=0, keepdims=True))
             if distance == "centroid" else pairwise(G_te, dom["Z"]))
        d[j] = domain_distance(D, distance, dom["m"])
        ratio[j] = d[j] / max(dom["radius"], 1e-12)
    eligible = ratio < 1.0

    chosen = np.zeros(n_te, dtype=int)
    if len(domains):
        score = np.where(eligible, ratio if tiebreak == "nearest"
                         else -margins[1:], np.inf)
        pick = score.argmin(axis=0)
        take = eligible.any(axis=0)
        chosen[take] = pick[take] + 1
    return chosen, d, ratio, eligible


def margin_route(P_te, tau, include_base):
    """The old router: whichever head is most confident about which side of tau
    the row falls on. It never asks whether that head has any business answering.
    """
    first = 0 if include_base else 1
    cand = P_te[first:] if len(P_te) > first else P_te[:1]
    pick = np.abs(cand - tau).argmax(axis=0)
    return cand[pick, np.arange(P_te.shape[1])], pick, first


# --------------------------------------------------------- stage training --
def train_stage(Z, y_days_sub, scalers, w0, b0, objective, tau, a, device, seed):
    """One head: dw, db the only parameters, trained on `Z` until every row in
    it is on the correct side of tau.

    Full batch, because the batch is at most a few dozen rows and a stochastic
    schedule over 15 samples buys noise, not regularisation.

    The state kept is the one with the FEWEST misclassified rows, not the last
    one seen. Without that, a step that fixes the final row and then overshoots
    on the next epoch would be thrown away, and the stage would report failure
    for a correction it had already found.
    """
    tau_s, _, _ = scaled_tau(scalers, tau)
    n = len(Z)
    Zt = torch.tensor(Z, dtype=torch.float32, device=device)
    yt = torch.tensor(_apply_target(y_days_sub, scalers, True),
                      dtype=torch.float32, device=device)
    wt = preterm_weights(torch.tensor(y_days_sub, dtype=torch.float32, device=device),
                         a.omega, a.softness, tau)
    w0t = torch.tensor(w0, dtype=torch.float32, device=device)
    b0t = torch.tensor(b0, dtype=torch.float32, device=device)
    truth_pt = torch.tensor(y_days_sub < tau, device=device)

    set_seed(seed)
    dw = torch.zeros_like(w0t, requires_grad=True)
    db = torch.zeros_like(b0t, requires_grad=(a.delta == "both"))
    params = [dw] + ([db] if a.delta == "both" else [])
    opt = torch.optim.Adam(params, lr=a.head_lr, weight_decay=a.delta_l2)

    best = {"dw": np.zeros_like(w0), "db": 0.0, "n_wrong": n, "loss": np.inf,
            "epoch": 0}
    converged, epochs_run = False, 0
    for epoch in range(1, a.stage_epochs + 1):
        epochs_run = epoch
        pred = Zt @ (w0t + dw) + (b0t + db)
        loss = objective(pred, yt, wt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        with torch.no_grad():
            pred = Zt @ (w0t + dw) + (b0t + db)
            n_wrong = int(((pred < tau_s) != truth_pt).sum().item())
            score = (n_wrong, float(objective(pred, yt, wt).item()))
            if score < (best["n_wrong"], best["loss"]):
                best = {"dw": dw.detach().cpu().numpy().copy(),
                        "db": float(db.detach().cpu().numpy().ravel()[0]),
                        "n_wrong": n_wrong, "loss": score[1], "epoch": epoch}
            if n_wrong == 0:
                converged = True
                break

    best.update({"epochs_run": epochs_run, "converged": converged,
                 "n_target": n, "n_fixed": n - best["n_wrong"],
                 "dw_norm": float(np.linalg.norm(best["dw"])),
                 "db_days": abs(best["db"])})
    return best


# --------------------------------------------------------- the cascade --
def build_cascade(X, y_days, is_preterm, tr_outer, cfg, a, tau, device, objective):
    """Base fit, the whole cascade, and every trust region - from `tr_outer` alone.

    Split out of run_fold because the identical construction has to be applied
    twice: once to a fold's training rows (the model that gets scored) and once
    per inner split of them, to build the out-of-fold calibration table
    knn_router.py routes on. Sharing the function is the only way to be sure the
    calibration heads are the same object the outer heads are.

    Nothing here sees a test row.
    """
    nf = X.shape[1]
    if cfg["early_stop"]:
        tr, inner_val = train_test_split(tr_outer, test_size=a.inner_val,
                                         random_state=cfg["seed"],
                                         stratify=is_preterm[tr_outer])
    else:
        tr, inner_val = tr_outer, np.array([], dtype=int)

    model, scalers, info = fit_model(X, y_days, tr, inner_val, cfg, device,
                                     objective, tau, a.omega, a.softness)
    layer = latent_layer_name(cfg["depth"])
    lin = model.net[-1]
    w0 = lin.weight.detach().cpu().numpy().ravel()
    b0 = float(lin.bias.detach().cpu().numpy()[0])
    _, lo, span = scaled_tau(scalers, tau)

    Z_tr = latents(model, X[tr_outer], scalers, nf, layer, device)
    to_days = lambda p: np.asarray(p, dtype=float) * span + lo

    base_tr = to_days(head_predict(Z_tr, w0, b0, 0.0, 0.0))
    hard = np.where(wrong_mask(base_tr, y_days[tr_outer], tau))[0]   # into tr_outer

    # the geometry the router measures in, fixed on the TRAINING fold. Without
    # this one latent unit with a wide range would set every distance.
    if a.latent_scale == "std":
        mu, sd = Z_tr.mean(axis=0), Z_tr.std(axis=0)
        sd[sd < 1e-9] = 1.0
    else:
        mu, sd = np.zeros(Z_tr.shape[1]), np.ones(Z_tr.shape[1])
    G_tr = (Z_tr - mu) / sd
    floor = latent_floor(G_tr)

    # ---- the cascade, built entirely out of training-fold rows ----
    heads = [{"dw": np.zeros_like(w0), "db": 0.0}]        # stage 0 = the base
    stages, domains, remaining, no_progress = [], [], hard, False
    while len(remaining) and len(stages) < a.max_stages:
        rows = tr_outer[remaining]
        st = train_stage(Z_tr[remaining], y_days[rows], scalers, w0, b0,
                         objective, tau, a, device, cfg["seed"] + len(stages) + 1)
        pred = to_days(head_predict(Z_tr[remaining], w0, b0, st["dw"], st["db"]))
        still = remaining[wrong_mask(pred, y_days[rows], tau)]

        radius, m = trust_region(G_tr[remaining], a.distance, a.knn,
                                 a.radius_pct, floor)
        radius *= a.radius_scale
        st.update({"stage": len(stages) + 1,
                   "n_remaining_after": len(still), "n_domain": len(remaining),
                   "radius": radius, "knn_m": m, "distance": a.distance,
                   "radius_pct": a.radius_pct,
                   "rows": ",".join(map(str, rows))})
        stages.append(st)
        heads.append({"dw": st["dw"], "db": st["db"]})
        domains.append({"Z": G_tr[remaining].copy(), "radius": radius, "m": m,
                        "Z_pos": remaining.copy()})   # positions into tr_outer

        no_progress = (len(still) == len(remaining))
        remaining = still
        if no_progress:
            # a stage that fixes nothing will keep fixing nothing: the rows it
            # is being asked about are not separable by any affine readout of
            # this frozen latent, and stacking another head cannot change that.
            # It is kept in the log and dropped from the router - a head that
            # fixed none of its own targets has no claim on anyone else's rows.
            heads.pop(); domains.pop()
            break

    reason = ("all fixed" if not len(remaining) else
              "no progress" if no_progress else "max stages")
    for i, st in enumerate(stages):          # the reason belongs to the CASCADE
        st["stopped_reason"] = reason if i == len(stages) - 1 else "continued"

    return {"model": model, "scalers": scalers, "info": info, "layer": layer,
            "w0": w0, "b0": b0, "lo": lo, "span": span, "to_days": to_days,
            "Z_tr": Z_tr, "G_tr": G_tr, "mu": mu, "sd": sd, "floor": floor,
            "heads": heads, "domains": domains, "stages": stages,
            "hard": hard, "unfixed": remaining, "tr": tr, "inner_val": inner_val}


# ------------------------------------------------------------- one fold --
def run_fold(k, tr_outer, te, X, y_days, is_preterm, cfg, a, tau, device,
             objective, aa, bb):
    """The cascade, then the two routers' picks on the held-out fold."""
    nf = X.shape[1]
    C = build_cascade(X, y_days, is_preterm, tr_outer, cfg, a, tau, device,
                      objective)
    model, scalers, info = C["model"], C["scalers"], C["info"]
    w0, b0, to_days = C["w0"], C["b0"], C["to_days"]
    heads, domains, stages = C["heads"], C["domains"], C["stages"]
    mu, sd, G_tr = C["mu"], C["sd"], C["G_tr"]
    hard, remaining = C["hard"], C["unfixed"]
    for st in stages:        # which fold this is belongs to the scoring loop;
        st["fold"] = k       # build_cascade has no idea it is inside one

    Z_te = latents(model, X[te], scalers, nf, C["layer"], device)
    G_te = (Z_te - mu) / sd

    # ---- every head's opinion on the held-out fold ----
    P_te = np.stack([to_days(head_predict(Z_te, w0, b0, h["dw"], h["db"]))
                     for h in heads])                      # (n_heads, n_test)
    y_te, n_te = y_days[te], len(te)
    margins = np.abs(P_te - tau)

    # ---- the two routers ----
    chosen, d, ratio, eligible = trust_region_route(G_te, domains, a.distance,
                                                    margins, a.tiebreak)
    n_eligible = eligible.sum(axis=0)
    routed = P_te[chosen, np.arange(n_te)]        # chosen == 0 is the base model
    margin_pred, mpick, first = margin_route(P_te, tau, a.margin_include_base)

    oracle = P_te[np.abs(P_te - y_te).argmin(axis=0), np.arange(n_te)]
    correct_any = ~wrong_mask(P_te, np.broadcast_to(y_te, P_te.shape), tau).all(axis=0)
    preds = {"base": P_te[0], "routed": routed, "margin": margin_pred,
             "oracle": oracle}

    routing = pd.DataFrame({
        "fold": k, "row": te, "y_true_days": y_te, "preterm": y_te < tau,
        "n_eligible": n_eligible, "chosen_head": chosen,
        "fell_back_to_base": chosen == 0,
        "min_d_over_r": ratio.min(axis=0) if len(domains) else np.inf,
        "routed_pred_days": routed, "base_pred_days": P_te[0],
        "margin_pred_days": margin_pred, "margin_head": mpick + first,
        "base_correct": ~wrong_mask(P_te[0], y_te, tau),
        "routed_correct": ~wrong_mask(routed, y_te, tau),
        "margin_correct": ~wrong_mask(margin_pred, y_te, tau),
        "any_head_correct": correct_any})

    # long format: one row per (test row, specialist), so the eligibility rule
    # can be re-cut at another percentile without refitting anything
    elig = pd.DataFrame([
        {"fold": k, "row": int(te[i]), "head": j + 1, "distance": float(d[j, i]),
         "radius": float(domains[j]["radius"]), "d_over_r": float(ratio[j, i]),
         "eligible": bool(eligible[j, i]), "pred_days": float(P_te[j + 1, i]),
         "margin_days": float(margins[j + 1, i]), "chosen": bool(chosen[i] == j + 1)}
        for j in range(len(domains)) for i in range(n_te)])

    w_te = preterm_weights_np(y_te, a.omega, a.softness, tau)
    cov = {"n_hard_train": len(hard), "n_unfixed_train": len(remaining),
           "n_heads": len(heads), "n_stages": len(stages),
           "covered": float((n_eligible > 0).mean()),
           "mean_n_eligible": float(n_eligible.mean()),
           "moved_off_base": float((chosen > 0).mean()),
           "base_epoch": info.get("best_epoch", np.nan)}
    rows = []
    for name in SYSTEMS:
        p = preds[name]
        rows.append({"fold": k, "system": name, "n_test": n_te, **cov,
                     "wloss": weighted_pinball_np(p, y_te, w_te, aa, bb),
                     "accuracy": float((~wrong_mask(p, y_te, tau)).mean()),
                     "any_head_correct": float(correct_any.mean()),
                     **subgroup_scores(y_te, p, tau)})
    # every head alone, with how often each router reached for it: a head that
    # would have wrecked the margin router but is never eligible shows up here
    for h_i, p in enumerate(P_te):
        rows.append({"fold": k, "system": f"head{h_i}", "n_test": n_te, **cov,
                     "wloss": weighted_pinball_np(p, y_te, w_te, aa, bb),
                     "accuracy": float((~wrong_mask(p, y_te, tau)).mean()),
                     "n_eligible_for": int(eligible[h_i - 1].sum()) if h_i else n_te,
                     "n_routed_to": int((chosen == h_i).sum()),
                     "n_margin_to": int((mpick + first == h_i).sum()),
                     "radius": float(domains[h_i - 1]["radius"]) if h_i else np.nan,
                     "n_domain": int(len(domains[h_i - 1]["Z"])) if h_i else np.nan,
                     **subgroup_scores(y_te, p, tau)})
    # everything the figures need to draw the geometry, so plots_cascade.py
    # refits nothing: the standardised latents, each domain, each radius
    dump = {"idx_train": tr_outer, "idx_test": te, "G_tr": G_tr, "G_te": G_te,
            "y_train": y_days[tr_outer], "y_test": y_te, "P_te": P_te,
            "d": d, "ratio": ratio, "chosen": chosen, "mu": mu, "sd": sd,
            "hard": hard, "unfixed": remaining,
            "radii": np.array([dm["radius"] for dm in domains], dtype=float)}
    for j, dm in enumerate(domains):
        dump[f"domain_pos_{j}"] = np.asarray(dm["Z_pos"], dtype=int)
    return rows, stages, routing, elig, preds, cov, dump


# ----------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", default="results/cascade")
    # fixed by decision - exposed so a sensitivity check is possible, not swept
    ap.add_argument("--omega", type=float, default=1.5)
    ap.add_argument("--ratio", type=float, default=1.5, help="R = a/b")
    ap.add_argument("--softness", type=float, default=7.0,
                    help="s in days. NOT pinned by the request: (1.5, 1.5) exists "
                         "at s = 3, 7 and 14, and only 7 and 14 clear their own c*")
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--tau", type=float, default=PRETERM_TAU_DAYS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--folds-from", default=None,
                    help="a cv_weighted config.json, to reuse its exact "
                         "fold_val_idx instead of recomputing them")
    # base model, identical to the sweep
    ap.add_argument("--inner-val", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--lr-patience", type=int, default=40)
    ap.add_argument("--no-early-stop", action="store_true")
    # the cascade
    ap.add_argument("--delta", default="both", choices=["both", "weight"],
                    help="'weight' trains dw only, leaving the bias frozen: the "
                         "test of whether a head is doing more than the constant "
                         "shift a bias delta buys for free")
    ap.add_argument("--head-lr", type=float, default=1e-2)
    ap.add_argument("--delta-l2", type=float, default=0.0,
                    help="L2 on the delta, i.e. a pull back toward the base head")
    ap.add_argument("--stage-epochs", type=int, default=500)
    ap.add_argument("--max-stages", type=int, default=10)
    # the trust-region router
    ap.add_argument("--distance", default="nn", choices=["nn", "knn", "centroid"],
                    help="how far a test latent is from a head's training rows")
    ap.add_argument("--knn", type=int, default=3,
                    help="neighbours for --distance knn; clamped to the domain size")
    ap.add_argument("--radius-pct", type=float, default=95.0,
                    help="r_k = this percentile of the head's own leave-one-out "
                         "within-domain distances")
    ap.add_argument("--radius-scale", type=float, default=1.0,
                    help="multiplier on every radius: < 1 trusts specialists "
                         "less and falls back to base more often")
    ap.add_argument("--latent-scale", default="std", choices=["std", "none"],
                    help="z-score the latent units on the training fold before "
                         "measuring distances")
    ap.add_argument("--tiebreak", default="nearest", choices=["nearest", "margin"],
                    help="among ELIGIBLE heads: smallest d/r, or the old "
                         "|y_hat - tau| rule")
    ap.add_argument("--no-margin-base", dest="margin_include_base",
                    action="store_false",
                    help="keep the base out of the REFERENCE margin router")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    device = torch.device(a.device)
    out = Path(a.out); (out / "preds").mkdir(parents=True, exist_ok=True)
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
    print(f"heads: delta on {'weight+bias' if a.delta == 'both' else 'weight only'}, "
          f"lr={a.head_lr:g}, <= {a.stage_epochs} epochs, <= {a.max_stages} stages")
    print(f"router: trust region, d = {a.distance}"
          f"{'(' + str(a.knn) + ')' if a.distance == 'knn' else ''}, "
          f"r = p{a.radius_pct:g} within-domain x {a.radius_scale:g}, "
          f"latent {a.latent_scale}, tiebreak {a.tiebreak}, base is the default\n",
          flush=True)

    all_rows, all_stages, all_routing, all_elig = [], [], [], []
    t0 = time.perf_counter()
    for k, te in enumerate(folds):
        tr_outer = np.setdiff1d(np.arange(len(y_days)), te)
        rows, stages, routing, elig, preds, cov, dump = run_fold(
            k, tr_outer, te, X, y_days, is_preterm, cfg, a, tau, device,
            objective, aa, bb)
        all_rows += rows; all_stages += stages
        all_routing.append(routing)
        if len(elig):
            all_elig.append(elig)
        for name in SYSTEMS:
            np.savez_compressed(out / "preds" / f"{name}_f{k}.npz",
                                idx=te, y_true=y_days[te], y_pred=preds[name])
        (out / "latent").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "latent" / f"fold{k}.npz", **dump)
        r = {x["system"]: x for x in rows}
        print(f"fold {k}: {cov['n_hard_train']:>2} hard -> {cov['n_stages']} stages, "
              f"{cov['n_unfixed_train']} never fixed  |  "
              f"{cov['covered']:.0%} of test rows have a trustworthy head, "
              f"{cov['moved_off_base']:.0%} left base  |  acc {r['base']['accuracy']:.3f} "
              f"-> {r['routed']['accuracy']:.3f} (margin router "
              f"{r['margin']['accuracy']:.3f}, ceiling "
              f"{r['routed']['any_head_correct']:.3f})", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(out / "cascade_folds.csv", index=False)
    pd.DataFrame(all_stages).to_csv(out / "cascade_stages.csv", index=False)
    pd.concat(all_routing, ignore_index=True).to_csv(out / "cascade_routing.csv",
                                                     index=False)
    if all_elig:
        pd.concat(all_elig, ignore_index=True).to_csv(
            out / "cascade_eligibility.csv", index=False)
    summ = df.groupby("system", as_index=False).mean(numeric_only=True).merge(
        df.groupby("system").size().rename("n_folds_present").reset_index(),
        on="system")     # a late stage exists in some folds and not others
    summ.to_csv(out / "cascade_summary.csv", index=False)

    (out / "config.json").write_text(json.dumps({
        "task": "cascading last-layer heads on a frozen mlp backbone",
        "head": "w_i = (w0 + dw_i, b0 + db_i); dw (and db) the only trainable "
                "parameters; backbone and every earlier head frozen",
        "stage_data": "the training rows the previous stage still misclassifies "
                      "at tau; no easy rows are ever revisited",
        "router": "trust region: head k eligible iff d_k(z) < r_k, r_k the "
                  "radius_pct percentile of its own leave-one-out within-domain "
                  "distances; base model answers when nothing is eligible",
        "target": TARGET_COLUMN, "units": "days", "tau_days": tau,
        "arch": f"mlp_{a.width}x{a.depth}", "omega": a.omega, "ratio": a.ratio,
        "softness": a.softness, "a": aa, "b": bb, "q": q_from_ratio(a.ratio),
        "delta": a.delta, "head_lr": a.head_lr, "delta_l2": a.delta_l2,
        "stage_epochs": a.stage_epochs, "max_stages": a.max_stages,
        "distance": a.distance, "knn": a.knn, "radius_pct": a.radius_pct,
        "radius_scale": a.radius_scale, "latent_scale": a.latent_scale,
        "tiebreak": a.tiebreak,
        "seed": a.seed, "n_folds": a.n_folds, "n_rows": int(len(y_days)),
        "fold_val_idx": [v.tolist() for v in folds], **cfg}, indent=2))

    cols = ["system", "accuracy", "sensitivity", "specificity", "mae",
            "mae_preterm", "mae_term", "bias", "wloss"]
    print(f"\ntotal {time.perf_counter() - t0:.0f}s -> {out}")
    print("\nmean over the 5 held-out folds:")
    print(summ[summ.system.isin(SYSTEMS)][cols].round(3).to_string(index=False))
    print(f"\ncoverage: {summ.covered.mean():.0%} of test rows had at least one "
          f"eligible specialist, {summ.moved_off_base.mean():.0%} were actually "
          f"routed off the base model")
    print("\nper head (head0 = base): who was eligible, who was picked:")
    hcols = ["system", "n_domain", "radius", "n_eligible_for", "n_routed_to",
             "n_margin_to", "accuracy", "mae", "mae_preterm"]
    print(summ[~summ.system.isin(SYSTEMS)][hcols].round(3).to_string(index=False))
    print("\nn_routed_to vs n_margin_to is the whole point: rows the margin "
          "router handed to a specialist that the trust region refuses. "
          "'oracle' and 'any_head_correct' are CEILINGS, not systems - the best "
          "head per row picked with the answer in hand.")
    print("\nnext: python plot_w8_cell.py --dir", out, "--cells base routed "
          "--no-neutral --name cascade_pred_vs_true")


if __name__ == "__main__":
    main()
