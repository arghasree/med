#!/usr/bin/env python
"""Class-balanced mlp_8x2 + 2 WTA heads with a TRAINABLE base readout, routed
by a 3-model random-feature-subspace vote.

This script submits nothing and runs nothing on import. Write it, read it,
then run it yourself.

The construction
----------------
1. Base. Per fold, fit the mlp_8x2 base on the class-balanced loss
   (--base-loss balanced: preterm rows weigh n_term / n_preterm of the fold's
   training rows, R = 1, s = 0 -- the same call base_head_router.py makes).
   Freeze its trunk z(.). Keep its readout (w0, b0) as the starting point of
   head 0, and keep its test predictions as the reference `base_original`.

2. Heads. H = K + 1 = 3 heads on the frozen trunk, all anchored at the base
   readout:

       head k   p_k(x) = z(x) . (w0 + dw_k) + b0 + db_k       k = 0, 1, 2

   Head 0 starts EXACTLY at the base readout (dw_0 = db_0 = 0); heads 1..K
   start at the base readout + N(0, --init-noise) on dw, db.

3. WTA, with the base's last layer trainable. All H heads compete in plain
   winner-take-all (disagree_heads.wta_weights, eps leaked to every head) on
   the base model's misclassified training rows (--head-rows hard), and head
   0 is trained like the others (--head0 trainable). That is the difference
   from base_head_router.py, where head 0 was a parameter-free spectator.

   Why the noise: if all H heads start identical and are all trainable, the
   argmin tie hands every row to head 0, heads 1..K get only the eps leak --
   a gradient that is a constant multiple of head 0's -- and Adam, being
   scale invariant, then gives all three the SAME update. They would never
   separate. A little noise on the new heads breaks the tie from step 1.

   Head 0 is now trained only on rows the base got wrong, so it can drift
   away from the rows the base got right. `head0_mae_anchor_rows_days` in
   head_dynamics.csv tracks exactly that. --head0-anchor lambda > 0 adds
   lambda * mean |p_0 - y| over the correctly classified training rows to the
   loss as a counterweight (0 = off, the literal setting).

   The kept epoch is the one with the lowest mean min-over-heads error on
   the WTA rows (+ the anchor term, when on). Afterwards heads 1..K are
   re-indexed by mean training prediction (head 1 = lowest GA); head 0 stays
   head 0.

4. The router. Label every router row with its oracle head (argmin over the
   H heads of |p_k - y|). Draw n_models = 3 random subsets of m ORIGINAL input
   features (not the trunk z) and fit one classifier per subset to predict
   the oracle head. A test row is sent to the MODE of the 3 predicted heads.
   With 3 voters and 3 heads all three can disagree; --tie-break settles it
   (proba: highest summed predicted probability, the default; head0: keep
   head 0; random).

5. Tuning m. For every m in --subset-sizes and --draws independent draws of
   the 3 subsets, the vote is scored by inner K-fold CV over the router rows
   (--tune-on cv, the train + inner-val rows by default) or on inner-val
   (--tune-on val, routers fit on train). The test fold is never used. m* is
   the size with the best tuning score averaged over draws (smallest m on a
   tie). The deployed draw at m* is the best-tuning one (--select-draw best)
   or draw 0 (first). The final router is refit on all router rows.

   Every (m, draw) is ALSO scored on the test fold and written to sweep.csv,
   so the test curve over m can be plotted. Those test numbers are a
   diagnostic and play no part in choosing m*.

Systems scored on every test fold
---------------------------------
  base_original        the class-balanced base, before any head training
  head0_trained        head 0 after WTA (the retrained base readout)
  head{h}_fixed        every head serving every row
  best_fixed_head      the head with the lowest training MAE
  heads_avg            mean of the H heads
  global_median        training median for everyone
  oracle               nearest head to the truth -- a ceiling, needs y
  router_vote          the tuned 3-model subspace vote (THE system)
  router_soft_vote     the same 3 models, argmax of averaged probabilities
  router_member{j}     each of the 3 members alone
  router_full_features one classifier of the same kind on ALL features

Outputs (in --out)
------------------
  systems.csv / systems_summary.csv / systems_pooled.csv
  rows.csv            per fold, split, row: truth, base_original, every head,
                      oracle head, members' picks, vote, vote pattern, soft
                      vote, full-feature pick
  sweep.csv           per fold, m, draw: tuning score, test MAE / accuracy /
                      vote patterns; `selected` marks (m*, d*)
  subsets.csv         per fold, m, draw, member: the feature indices and names
  head_dynamics.csv   per fold, epoch, head: rows won (preterm / term), mean
                      prediction, MAE on won rows, head 0 on the anchor rows
  head_stats.csv      per fold, split, head: MAE by class, level, shift from
                      the original base, |dw|, db
  head_traffic.csv    per fold, stage, head: rows it receives by class
  router_diagnostics.csv  per fold: m*, d*, top-1 vs oracle for every router,
                      majority rate, vote-pattern rates, regret
  fold_summary.csv, config.json

  python subspace_router.py --folds-from results/auc/config.json \\
      --out results/subspace_router
  python plots_subspace_router.py --dir results/subspace_router
"""
import argparse, json, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from data_preprocess import (load_raw, make_preterm_label, _apply_features,
                             _apply_target, TARGET_COLUMN, DEFAULT_DATA_DIR)
from train import set_seed
from preterm_loss import PRETERM_TAU_DAYS, ab_from_ratio, make_objective
from pca_latent import fit_model
from cv_weighted import subgroup_scores
from disagree_heads import (Heads, load_folds, target_affine, to_days,
                            wrong_mask, split_model, wta_weights, mae)

SPLITS = ("train", "val", "test")
warnings.filterwarnings("ignore", category=ConvergenceWarning)
PATTERNS = ("unanimous", "majority", "tie")


# ---------------------------------------------------------------- base --
def fit_base(X, y_days, tr, iv, is_preterm, cfg, a, device):
    """base_head_router.run_fold's base fit, verbatim per --base-loss."""
    if a.base_loss == "balanced":
        n_pt = int(is_preterm[tr].sum())
        omega = a.base_omega if a.base_omega is not None else \
            (len(tr) - n_pt) / max(n_pt, 1)
        model, scalers, _ = fit_model(X, y_days, tr, iv, cfg, device,
                                      objective=make_objective(1.0, 1.0),
                                      tau=a.tau, om=float(omega), s=0.0)
    elif a.base_loss == "weighted":
        omega = a.base_omega
        model, scalers, _ = fit_model(
            X, y_days, tr, iv, cfg, device,
            objective=make_objective(*ab_from_ratio(a.base_ratio)),
            tau=a.tau, om=float(omega), s=a.base_softness)
    else:
        omega = 1.0
        model, scalers, _ = fit_model(X, y_days, tr, iv, cfg, device,
                                      objective=None, tau=a.tau, om=1.0, s=7.0)
    model.eval()
    return model, scalers, float(omega)


# --------------------------------------------------------------- heads --
def _zero_head0(g):
    """Gradient hook for --head0 frozen: head 0's row gets no update."""
    g = g.clone()
    g[0] = 0
    return g


def train_heads(Z, y_days, Z_anc, y_anc, w0, b0, scalers, a, device, seed):
    """All H = K + 1 heads in WTA on the WTA rows (Z, y_days); head 0 starts
    at the base readout and is trainable unless --head0 frozen. (Z_anc, y_anc)
    are the correctly classified training rows: head 0 is always MEASURED on
    them, and trained on them only when --head0-anchor > 0.

    Returns the heads at the best epoch, the dynamics rows and that epoch."""
    lo, span = target_affine(scalers)
    H = a.heads + 1
    yt = torch.tensor(_apply_target(y_days, scalers, True),
                      dtype=torch.float32, device=device)
    ya = (torch.tensor(_apply_target(y_anc, scalers, True),
                       dtype=torch.float32, device=device)
          if len(y_anc) else None)
    pt = np.asarray(y_days) < a.tau

    set_seed(seed)
    heads = Heads(w0, b0, H, device, train_bias=(a.delta == "both"),
                  hidden=a.head_hidden)
    if a.init_noise > 0:
        # symmetry breaking on the NEW heads only; head 0 stays the base
        g = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            heads.dw[1:].copy_(torch.randn(heads.dw[1:].shape, generator=g)
                               * a.init_noise)
            if a.delta == "both":
                heads.db[1:].copy_(torch.randn(H - 1, generator=g)
                                   * a.init_noise)
    if a.head0 == "frozen":
        for t_ in heads.params():
            t_.register_hook(_zero_head0)
    use_anchor = (a.head0_anchor > 0 and ya is not None
                  and a.head0 == "trainable")
    opt = torch.optim.Adam([{"params": heads.params(), "lr": a.head_lr,
                             "weight_decay": a.delta_l2}])

    def objective():
        P = heads(Z)
        E = (P - yt.unsqueeze(1)).abs()
        W = wta_weights(E, a.wta_eps).detach()
        fit = (W * E).sum(dim=1).mean()
        anc = ((heads(Z_anc)[:, 0] - ya).abs().mean() if ya is not None
               else torch.zeros((), device=device))
        return P, E, fit, anc

    dyn, best = [], {"loss": np.inf, "state": heads.state(), "epoch": 0}
    for epoch in range(1, a.head_epochs + 1):
        _, _, fit, anc = objective()
        loss = fit + a.head0_anchor * anc if use_anchor else fit
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        with torch.no_grad():
            P, E, _, anc = objective()
            win = E.argmin(dim=1).cpu().numpy()
            Pd = to_days(P.cpu().numpy(), lo, span)
            anc_days = float(anc.item()) * span if ya is not None \
                else float("nan")
            for h in range(H):
                m = win == h
                dyn.append({"epoch": epoch, "head": h,
                            "n_win": int(m.sum()),
                            "n_win_preterm": int((m & pt).sum()),
                            "n_win_term": int((m & ~pt).sum()),
                            "mean_pred_days": float(Pd[:, h].mean()),
                            "mae_on_won_days": mae(Pd[m, h], y_days[m])
                            if m.any() else float("nan"),
                            "mae_all_days": mae(Pd[:, h], y_days),
                            "head0_mae_anchor_rows_days": anc_days})
            cur = float(E.min(dim=1).values.mean().item())
            if use_anchor:
                cur += a.head0_anchor * float(anc.item())
            if cur < best["loss"]:
                best = {"loss": cur, "epoch": epoch, "state": heads.state()}

    heads.load(best["state"])
    return heads, dyn, best["epoch"]


def traffic(fold, stage, sel, is_pt, n_heads):
    """Rows each head receives at one stage, by true class."""
    sel = np.asarray(sel, int); is_pt = np.asarray(is_pt, bool)
    return [{"fold": fold, "stage": stage, "head": h,
             "n_preterm": int(((sel == h) & is_pt).sum()),
             "n_term": int(((sel == h) & ~is_pt).sum()),
             "n": int((sel == h).sum())} for h in range(n_heads)]


# -------------------------------------------------------------- router --
def make_clf(a, seed, n_fit):
    cw = None if a.router_class_weight == "none" else "balanced"
    if a.router_model == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=a.router_c, max_iter=a.router_max_iter, class_weight=cw,
            random_state=seed))
    if a.router_model == "tree":
        return DecisionTreeClassifier(max_depth=a.tree_depth,
                                      min_samples_leaf=a.tree_min_leaf,
                                      class_weight=cw, random_state=seed)
    if a.router_model == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(
            n_neighbors=max(1, min(a.knn_k, n_fit))))
    return make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(a.mlp_hidden,), alpha=a.mlp_alpha,
        max_iter=a.router_max_iter, random_state=seed))


class SubspaceModel:
    """One router member: a classifier that sees only the input features in
    `feats` and predicts which head should serve the row. A fit set with a
    single live head gives a constant member (there is nothing to learn)."""

    def __init__(self, feats, H, a, seed):
        self.feats, self.H, self.a, self.seed = np.asarray(feats, int), H, a, \
            seed
        self.clf, self.const = None, 0

    def fit(self, X, lab):
        lab = np.asarray(lab, int)
        hs = np.unique(lab)
        if hs.size < 2:
            self.const = int(hs[0]) if hs.size else 0
            return self
        self.clf = make_clf(self.a, self.seed, len(lab))
        self.clf.fit(X[:, self.feats], lab)
        return self

    def proba(self, X):
        P = np.zeros((len(X), self.H))
        if self.clf is None:
            P[:, self.const] = 1.0
            return P
        P[:, self.clf.classes_.astype(int)] = \
            self.clf.predict_proba(X[:, self.feats])
        return P


def vote(probas, tie_break, rng):
    """Mode of the members' argmax picks. Returns (head, member picks,
    pattern): unanimous = all agree, majority = a strict plurality, tie =
    more than one head shares the top count (3 voters, 3 heads: all differ)."""
    picks = np.stack([p.argmax(1) for p in probas], 1)        # (n, n_models)
    n, H = probas[0].shape
    counts = np.zeros((n, H), int)
    for j in range(picks.shape[1]):
        np.add.at(counts, (np.arange(n), picks[:, j]), 1)
    top = counts.max(1)
    tied = counts == top[:, None]
    if tie_break == "proba":
        score = np.sum(probas, 0)
    elif tie_break == "head0":
        score = np.tile(-np.arange(H, dtype=float), (n, 1))   # lowest index
    else:
        score = rng.random((n, H))
    sel = np.where(tied, score, -np.inf).argmax(1)
    pattern = np.where(top == picks.shape[1], "unanimous",
                       np.where(tied.sum(1) > 1, "tie", "majority"))
    return sel, picks, pattern


def fit_predict(X_fit, lab, X_list, subsets, H, a, seed, rng):
    """Fit one member per subset on (X_fit, lab); route every X in X_list."""
    members = [SubspaceModel(s, H, a, seed + 7 * j).fit(X_fit, lab)
               for j, s in enumerate(subsets)]
    out = []
    for Xp in X_list:
        probas = [m.proba(Xp) for m in members]
        sel, picks, pat = vote(probas, a.tie_break, rng)
        out.append({"sel": sel, "picks": picks, "pattern": pat,
                    "soft": np.mean(probas, 0).argmax(1)})
    return out


def draw_subsets(nf, m, n_models, seed_seq, disjoint):
    rng = np.random.default_rng(seed_seq)
    if disjoint and m * n_models <= nf:
        perm = rng.permutation(nf)
        return [np.sort(perm[j * m:(j + 1) * m]) for j in range(n_models)]
    return [np.sort(rng.choice(nf, m, replace=False)) for _ in range(n_models)]


def routed(L, sel):
    return L[np.arange(len(sel)), sel]


def tune_scores(L, sel, win, y, tau):
    l = routed(L, sel)
    pt = y < tau
    parts = [l[pt].mean() if pt.any() else np.nan,
             l[~pt].mean() if (~pt).any() else np.nan]
    return {"mae": float(l.mean()), "balanced": float(np.nanmean(parts)),
            "acc": float(np.mean(sel == win))}


def score_of(s, metric):
    """Lower is better for every metric."""
    return -s["acc"] if metric == "acc" else s[metric]


def subspace_router(k, Xs, L, win, y, a, H, nf, feature_names, seed):
    """Tune m over --subset-sizes x --draws, refit, route every split.

    Router rows R: train (+ inner-val with --router-rows trainval). With
    --tune-on cv the tuning routes come from K-fold CV over R; with val the
    members are fit on train and scored on inner-val."""
    R = ("train", "val") if a.router_rows == "trainval" else ("train",)
    XR = np.vstack([Xs[s] for s in R])
    LR = np.vstack([L[s] for s in R])
    wR = np.concatenate([win[s] for s in R])
    yR = np.concatenate([y[s] for s in R])
    sizes = sorted({min(int(m), nf) for m in a.subset_sizes})
    splits = list(KFold(a.tune_folds, shuffle=True,
                        random_state=seed + k).split(XR)) \
        if a.tune_on == "cv" else None

    sweep, subs, finals = [], [], {}
    for m in sizes:
        for d in range(a.draws):
            S = draw_subsets(nf, m, a.n_models, [a.seed, k, m, d], a.disjoint)
            rng = np.random.default_rng([a.seed, k, m, d, 1])
            if a.tune_on == "cv":
                sel_t = np.empty(len(XR), int)
                for i_fit, i_out in splits:
                    sel_t[i_out] = fit_predict(XR[i_fit], wR[i_fit],
                                               [XR[i_out]], S, H, a, seed,
                                               rng)[0]["sel"]
                ts = tune_scores(LR, sel_t, wR, yR, a.tau)
            else:
                sel_t = fit_predict(Xs["train"], win["train"], [Xs["val"]],
                                    S, H, a, seed, rng)[0]["sel"]
                ts = tune_scores(L["val"], sel_t, win["val"], y["val"], a.tau)

            fin = dict(zip(SPLITS, fit_predict(XR, wR,
                                               [Xs[s] for s in SPLITS], S, H,
                                               a, seed, rng)))
            finals[(m, d)] = (S, fin)
            te = fin["test"]
            lt = routed(L["test"], te["sel"])
            ptt = y["test"] < a.tau
            sweep.append({
                "fold": k, "m": m, "draw": d,
                "tune_score": score_of(ts, a.tune_metric),
                "tune_mae": ts["mae"], "tune_balanced_mae": ts["balanced"],
                "tune_acc": ts["acc"],
                "test_mae": float(lt.mean()),
                "test_mae_preterm": float(lt[ptt].mean()) if ptt.any()
                else np.nan,
                "test_mae_term": float(lt[~ptt].mean()) if (~ptt).any()
                else np.nan,
                "test_acc": float(np.mean(te["sel"] == win["test"])),
                "test_soft_mae": float(routed(L["test"], te["soft"]).mean()),
                "test_member_acc": float(np.mean(
                    te["picks"] == win["test"][:, None])),
                **{f"test_{p}_rate": float(np.mean(te["pattern"] == p))
                   for p in PATTERNS}})
            for j, s in enumerate(S):
                subs.append({"fold": k, "m": m, "draw": d, "member": j,
                             "features": ";".join(map(str, s)),
                             "feature_names": ";".join(feature_names[i]
                                                       for i in s)})

    sw = pd.DataFrame(sweep)
    per_m = sw.groupby("m")["tune_score"].mean()       # index sorted: ties
    m_star = int(per_m.idxmin())                       # go to the smaller m
    if a.select_draw == "best":
        g = sw[sw["m"] == m_star]
        d_star = int(g.loc[g["tune_score"].idxmin(), "draw"])
    else:
        d_star = 0
    sw["selected"] = (sw["m"] == m_star) & (sw["draw"] == d_star)
    subs = pd.DataFrame(subs)
    subs["selected"] = (subs["m"] == m_star) & (subs["draw"] == d_star)

    # reference: ONE member of the same kind on every feature
    full = SubspaceModel(np.arange(nf), H, a, seed).fit(XR, wR)
    full_sel = {s: full.proba(Xs[s]).argmax(1) for s in SPLITS}
    S, fin = finals[(m_star, d_star)]
    return {"m_star": m_star, "d_star": d_star, "subsets": S, "routes": fin,
            "full": full_sel, "sweep": sw, "subs": subs,
            "router_labels": wR, "router_is_pt": yR < a.tau}


# ------------------------------------------------------------ one fold --
def run_fold(k, tr_outer, te, X, y_days, is_preterm, feature_names, cfg, a,
             device):
    tr, iv = train_test_split(tr_outer, test_size=a.inner_val,
                              random_state=cfg["seed"],
                              stratify=is_preterm[tr_outer])
    model, scalers, omega = fit_base(X, y_days, tr, iv, is_preterm, cfg, a,
                                     device)
    trunk0, w0, b0 = split_model(model)
    trunk0.eval()
    lo, span = target_affine(scalers)
    nf = X.shape[1]
    idx = {"train": tr, "val": iv, "test": te}

    def tens(i):
        return torch.tensor(_apply_features(X[i], scalers, nf),
                            dtype=torch.float32, device=device)

    Xt = {s: tens(i) for s, i in idx.items()}
    with torch.no_grad():
        Z = {s: trunk0(v) for s, v in Xt.items()}
        base = {s: to_days(model(v).reshape(-1).cpu().numpy(), lo, span)
                for s, v in Xt.items()}
    y = {s: y_days[i] for s, i in idx.items()}
    pt = {s: y[s] < a.tau for s in SPLITS}
    H = a.heads + 1
    rows_ = np.arange(len(te))

    hard = wrong_mask(base["train"], y["train"], a.tau)
    wta = hard if a.head_rows == "hard" else np.ones(len(tr), bool)
    anchor = ~hard if a.head_rows == "hard" else np.zeros(len(tr), bool)
    summary = {"fold": k, "n_train": len(tr), "n_val": len(iv),
               "n_test": len(te), "base_omega": omega,
               "n_hard_train": int(hard.sum()),
               "n_hard_train_preterm": int((hard & pt["train"]).sum()),
               "n_hard_train_term": int((hard & ~pt["train"]).sum()),
               "n_wta_rows": int(wta.sum()), "n_anchor_rows": int(anchor.sum()),
               "heads_trained": False}
    systems = {"base_original": base["test"],
               "global_median": np.full(len(te), float(np.median(y["train"])))}
    out = {"rows": [], "traffic": [], "head_dyn": [], "head_stats": [],
           "diag": [], "sweep": [], "subsets": []}

    if wta.sum() < H:
        print(f"fold {k}: only {int(wta.sum())} WTA rows < H = {H} -- no "
              f"heads, no router", flush=True)
    else:
        # ---- the H heads, head 0 = the base readout, all in WTA
        wm = torch.as_tensor(wta, device=device)
        am = torch.as_tensor(anchor, device=device)
        heads, dyn, best_ep = train_heads(
            Z["train"][wm], y["train"][wta], Z["train"][am],
            y["train"][anchor], w0, b0, scalers, a, device, cfg["seed"])
        with torch.no_grad():
            raw = {s: to_days(heads(Z[s]).cpu().numpy(), lo, span)
                   for s in SPLITS}
        # heads 1..K ranked by mean training prediction; head 0 stays put
        order = np.concatenate([[0], 1 + np.argsort(raw["train"][:, 1:]
                                                    .mean(0))])
        rank = np.argsort(order)
        Pd = {s: raw[s][:, order] for s in SPLITS}
        L = {s: np.abs(Pd[s] - y[s][:, None]) for s in SPLITS}
        win = {s: L[s].argmin(1) for s in SPLITS}
        for r in dyn:
            r["head"] = int(rank[r["head"]])
            r["fold"] = k
        out["head_dyn"] = dyn
        summary.update({
            "heads_trained": True, "head_best_epoch": best_ep,
            "head0_shift_test_mean_abs_days": float(
                np.abs(Pd["test"][:, 0] - base["test"]).mean()),
            "head0_shift_test_mean_days": float(
                (Pd["test"][:, 0] - base["test"]).mean()),
            "n_heads_live_train": int(len(np.unique(win["train"]))),
            "n_heads_live_test": int(len(np.unique(win["test"])))})

        dw = heads.dw.detach().cpu().numpy()[order]
        db = heads.db.detach().cpu().numpy()[order]
        for s in SPLITS:
            for h in range(H):
                sc = subgroup_scores(y[s], Pd[s][:, h], a.tau)
                out["head_stats"].append({
                    "fold": k, "split": s, "head": h,
                    "pred_mean_days": float(Pd[s][:, h].mean()),
                    "pred_sd_days": float(Pd[s][:, h].std(ddof=1)),
                    "mae": sc["mae"], "mae_preterm": sc["mae_preterm"],
                    "mae_term": sc["mae_term"], "bias": sc["bias"],
                    "n_won": int((win[s] == h).sum()),
                    "mean_shift_vs_base_days": float(
                        (Pd[s][:, h] - base[s]).mean()),
                    "mean_abs_shift_vs_base_days": float(
                        np.abs(Pd[s][:, h] - base[s]).mean()),
                    "dw_norm": float(np.linalg.norm(dw[h])),
                    "db_days": float(db[h] * span)})

        out["traffic"] += traffic(k, "wta_train", win["train"][wta],
                                  pt["train"][wta], H)
        for s in SPLITS:
            out["traffic"] += traffic(k, f"{s}_oracle", win[s], pt[s], H)

        # ---- fixed references
        best_fixed = int(L["train"].mean(0).argmin())
        summary["best_fixed_head"] = best_fixed
        systems["head0_trained"] = Pd["test"][:, 0]
        for h in range(1, H):
            systems[f"head{h}_fixed"] = Pd["test"][:, h]
        systems.update({"best_fixed_head": Pd["test"][:, best_fixed],
                        "heads_avg": Pd["test"].mean(1),
                        "oracle": Pd["test"][rows_, win["test"]]})

        # ---- the subspace router
        Xs = {s: Xt[s].cpu().numpy() for s in SPLITS}
        R = subspace_router(k, Xs, L, win, y, a, H, nf, feature_names,
                            cfg["seed"])
        rt, full = R["routes"], R["full"]
        out["sweep"].append(R["sweep"])
        out["subsets"].append(R["subs"])
        systems["router_vote"] = Pd["test"][rows_, rt["test"]["sel"]]
        systems["router_soft_vote"] = Pd["test"][rows_, rt["test"]["soft"]]
        for j in range(a.n_models):
            systems[f"router_member{j + 1}"] = \
                Pd["test"][rows_, rt["test"]["picks"][:, j]]
        systems["router_full_features"] = Pd["test"][rows_, full["test"]]
        summary.update({"m_star": R["m_star"], "d_star": R["d_star"],
                        "subsets_star": " | ".join(
                            ";".join(feature_names[i] for i in s)
                            for s in R["subsets"])})

        out["traffic"] += traffic(k, "router_labels", R["router_labels"],
                                  R["router_is_pt"], H)
        for s in ("train", "test"):
            out["traffic"] += traffic(k, f"{s}_vote", rt[s]["sel"], pt[s], H)
        out["traffic"] += traffic(k, "test_soft_vote", rt["test"]["soft"],
                                  pt["test"], H)
        out["traffic"] += traffic(k, "test_full_features", full["test"],
                                  pt["test"], H)

        # majority-class router: always name the most common router label
        maj = int(np.bincount(R["router_labels"], minlength=H).argmax())
        lmin = L["test"].min(1)
        vt = rt["test"]
        diag = {"fold": k, "m_star": R["m_star"], "d_star": R["d_star"],
                "majority_head": maj,
                "majority_class_rate_test": float(np.mean(win["test"] == maj)),
                "vote_top1_acc": float(np.mean(vt["sel"] == win["test"])),
                "soft_top1_acc": float(np.mean(vt["soft"] == win["test"])),
                "full_top1_acc": float(np.mean(full["test"] == win["test"])),
                "vote_mean_regret_days": float(
                    (routed(L["test"], vt["sel"]) - lmin).mean()),
                "full_mean_regret_days": float(
                    (routed(L["test"], full["test"]) - lmin).mean()),
                "vote_n_heads_used": int(len(np.unique(vt["sel"]))),
                "vote_keeps_head0": float(np.mean(vt["sel"] == 0)),
                "oracle_is_head0": float(np.mean(win["test"] == 0))}
        for j in range(a.n_models):
            diag[f"member{j + 1}_top1_acc"] = float(
                np.mean(vt["picks"][:, j] == win["test"]))
        for p in PATTERNS:
            m = vt["pattern"] == p
            diag[f"{p}_rate"] = float(m.mean())
            diag[f"{p}_top1_acc"] = float(np.mean(
                vt["sel"][m] == win["test"][m])) if m.any() else np.nan
        out["diag"].append(diag)

        # ---- one row per (split, subject)
        for s in SPLITS:
            t = pd.DataFrame({"fold": k, "split": s, "row_idx": idx[s],
                              "y_true_days": y[s], "is_preterm": pt[s],
                              "in_wta_set": wta if s == "train" else False,
                              "pred_base_original_days": base[s],
                              "oracle_head": win[s]})
            for h in range(H):
                t[f"pred_h{h}_days"] = Pd[s][:, h]
            for j in range(a.n_models):
                t[f"sel_member{j + 1}"] = rt[s]["picks"][:, j]
            t["sel_vote"] = rt[s]["sel"]
            t["vote_pattern"] = rt[s]["pattern"]
            t["sel_soft_vote"] = rt[s]["soft"]
            t["sel_full_features"] = full[s]
            out["rows"].append(t)

    out["systems"] = [{"fold": k, "system": nm, "n_test": len(te),
                       **subgroup_scores(y["test"], p, a.tau)}
                      for nm, p in systems.items()]
    for r in out["systems"]:
        r["accuracy"] = (r["tp"] + r["tn"]) / r["n_test"]
    out["test"] = (y["test"], systems)
    return out, summary


# ----------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", default="results/subspace_router")
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--tau", type=float, default=PRETERM_TAU_DAYS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--folds-from", default=None)
    ap.add_argument("--folds-key", default="main")
    # base model
    ap.add_argument("--base-loss", default="balanced",
                    choices=["balanced", "weighted", "mae"],
                    help="'balanced' = class-balanced MAE (preterm rows weigh "
                         "n_term / n_preterm); 'weighted' = the preterm_loss "
                         "cell; 'mae' = plain MAE")
    ap.add_argument("--base-omega", type=float, default=None,
                    help="preterm weight. 'balanced': default n_term / "
                         "n_preterm of the fold; 'weighted': default 1.5")
    ap.add_argument("--base-ratio", type=float, default=1.5)
    ap.add_argument("--base-softness", type=float, default=7.0)
    ap.add_argument("--inner-val", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--lr-patience", type=int, default=40)
    ap.add_argument("--no-early-stop", action="store_true")
    # heads
    ap.add_argument("--heads", type=int, default=2,
                    help="NEW heads; the router chooses among heads + 1")
    ap.add_argument("--head0", default="trainable",
                    choices=["trainable", "frozen"],
                    help="whether the base readout (head 0) trains in the WTA "
                         "stage; 'frozen' = base_head_router.py's head 0")
    ap.add_argument("--head-rows", default="hard", choices=["hard", "all"],
                    help="'hard' = the base's misclassified training rows; "
                         "'all' = every training row")
    ap.add_argument("--head0-anchor", type=float, default=0.0,
                    help="lambda on head 0's MAE over the correctly "
                         "classified training rows (0 = off)")
    ap.add_argument("--init-noise", type=float, default=0.05,
                    help="sd of the init noise on the NEW heads' dw, db "
                         "(scaled units); breaks the symmetry with head 0")
    ap.add_argument("--delta", default="both", choices=["both", "weight"])
    ap.add_argument("--head-hidden", type=int, default=0)
    ap.add_argument("--head-lr", type=float, default=1e-2)
    ap.add_argument("--delta-l2", type=float, default=0.0)
    ap.add_argument("--head-epochs", type=int, default=500)
    ap.add_argument("--wta-eps", type=float, default=0.05)
    # the subspace router
    ap.add_argument("--n-models", type=int, default=3,
                    help="router members; the vote is their mode")
    ap.add_argument("--subset-sizes", type=int, nargs="+",
                    default=[1, 2, 3, 4, 6, 8, 12, 16, 23],
                    help="features per member: the grid m is tuned over "
                         "(capped at the number of features)")
    ap.add_argument("--draws", type=int, default=10,
                    help="independent draws of the member subsets per m")
    ap.add_argument("--disjoint", action="store_true",
                    help="members' subsets disjoint when n_models * m <= "
                         "n_features")
    ap.add_argument("--router-model", default="logreg",
                    choices=["logreg", "tree", "knn", "mlp"])
    ap.add_argument("--router-c", type=float, default=1.0)
    ap.add_argument("--router-max-iter", type=int, default=2000)
    ap.add_argument("--router-class-weight", default="none",
                    choices=["none", "balanced"])
    ap.add_argument("--tree-depth", type=int, default=3)
    ap.add_argument("--tree-min-leaf", type=int, default=5)
    ap.add_argument("--knn-k", type=int, default=7)
    ap.add_argument("--mlp-hidden", type=int, default=16)
    ap.add_argument("--mlp-alpha", type=float, default=1e-2)
    ap.add_argument("--router-rows", default="trainval",
                    choices=["trainval", "train"],
                    help="rows the members are fit on (labels = oracle head)")
    ap.add_argument("--tune-on", default="cv", choices=["cv", "val"],
                    help="'cv' = K-fold over the router rows; 'val' = fit on "
                         "train, score on inner-val (forces --router-rows "
                         "train)")
    ap.add_argument("--tune-folds", type=int, default=5)
    ap.add_argument("--tune-metric", default="mae",
                    choices=["mae", "balanced", "acc"],
                    help="routed MAE, mean of preterm and term MAE, or "
                         "top-1 agreement with the oracle head")
    ap.add_argument("--select-draw", default="best", choices=["best", "first"])
    ap.add_argument("--tie-break", default="proba",
                    choices=["proba", "head0", "random"])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.base_loss == "weighted" and a.base_omega is None:
        a.base_omega = 1.5
    if a.tune_on == "val" and a.router_rows != "train":
        print("--tune-on val scores on inner-val, so the members are fit on "
              "train only: setting --router-rows train", flush=True)
        a.router_rows = "train"
    if a.head0_anchor > 0 and a.head_rows == "all":
        print("warning: --head0-anchor has no rows to act on with --head-rows "
              "all", flush=True)

    if a.device.startswith("cuda") and not torch.cuda.is_available():
        print("warning: --device cuda but torch sees no GPU -- falling back to "
              "CPU", flush=True)
        a.device = "cpu"
    device = torch.device(a.device)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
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
        folds, src = load_folds(a.folds_from, a.folds_key)
    else:
        skf = StratifiedKFold(n_splits=a.n_folds, shuffle=True,
                              random_state=a.seed)
        folds = [va for _, va in skf.split(X, is_preterm)]
        src = f"fresh StratifiedKFold(seed={a.seed})"
    print(f"n={len(y_days)}  features={X.shape[1]}  tau={a.tau:.0f} d  "
          f"{len(folds)} folds from {src}")
    print(f"base: mlp_{a.width}x{a.depth}, loss {a.base_loss}  |  heads: "
          f"head 0 = base readout ({a.head0}) + {a.heads} new, WTA on the "
          f"{a.head_rows} training rows, eps={a.wta_eps:g}, init noise "
          f"{a.init_noise:g}, head-0 anchor {a.head0_anchor:g}")
    print(f"router: {a.n_models} x {a.router_model} on random feature subsets"
          f", m in {a.subset_sizes}, {a.draws} draws, tune on {a.tune_on} "
          f"({a.tune_metric}), fit on {a.router_rows}, tie-break "
          f"{a.tie_break}\n", flush=True)

    names = {"systems": "systems", "rows": "rows", "traffic": "head_traffic",
             "head_dyn": "head_dynamics", "head_stats": "head_stats",
             "diag": "router_diagnostics", "sweep": "sweep",
             "subsets": "subsets"}
    frames = ("rows", "sweep", "subsets")
    acc_ = {key: [] for key in names}
    summaries, pooled_y, pooled_p = [], [], {}
    t0 = time.perf_counter()
    for k, te in enumerate(folds):
        tr_outer = np.setdiff1d(np.arange(len(y_days)), te)
        res, summ = run_fold(k, tr_outer, te, X, y_days, is_preterm,
                             feature_names, cfg, a, device)
        summaries.append(summ)
        for key in names:
            v = res[key]
            if key in frames:
                acc_[key] += v
            elif v:
                acc_[key].append(pd.DataFrame(v))
        if summ["heads_trained"]:        # pool only folds with every system
            yt, sy = res["test"]
            pooled_y.append(yt)
            for nm, p in sy.items():
                pooled_p.setdefault(nm, []).append(p)
        s = {r["system"]: r for r in res["systems"]}
        g = lambda nm: s[nm]["mae"] if nm in s else np.nan  # noqa: E731
        print(f"fold {k}: {summ['n_wta_rows']:>2} WTA rows "
              f"({summ['n_hard_train_preterm']} preterm + "
              f"{summ['n_hard_train_term']} term misclassified)  |  base "
              f"{g('base_original'):.1f}  head0 trained "
              f"{g('head0_trained'):.1f}  oracle {g('oracle'):.1f}  |  vote "
              f"{g('router_vote'):.1f} (m* = {summ.get('m_star', '-')})  "
              f"full {g('router_full_features'):.1f}", flush=True)

    dfs = {key: pd.concat(v, ignore_index=True) for key, v in acc_.items()
           if v}
    for key, df in dfs.items():
        df.to_csv(out / f"{names[key]}.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "fold_summary.csv", index=False)

    cols = ["mae", "mae_preterm", "mae_term", "bias", "bias_preterm",
            "bias_term", "sensitivity", "specificity", "accuracy"]
    agg = dfs["systems"].groupby("system")[cols].agg(["mean", "std"])
    agg.columns = [c if st == "mean" else f"{c}_sd" for c, st in agg.columns]
    agg["n_folds"] = dfs["systems"].groupby("system").size()
    agg.reset_index().to_csv(out / "systems_summary.csv", index=False)

    if pooled_y:
        yp = np.concatenate(pooled_y)
        pooled = pd.DataFrame([{"system": nm, "n_test": len(yp),
                                **subgroup_scores(yp, np.concatenate(p), a.tau)}
                               for nm, p in pooled_p.items()])
        pooled["accuracy"] = (pooled["tp"] + pooled["tn"]) / pooled["n_test"]
        pooled = pooled.sort_values("mae")
        pooled.to_csv(out / "systems_pooled.csv", index=False)
        print(f"\nPooled test rows ({len(yp)}: {int((yp < a.tau).sum())} "
              f"preterm, {int((yp >= a.tau).sum())} term), MAE in days:")
        print(f"  {'system':<22} {'all':>6} {'preterm':>8} {'term':>6} "
              f"{'bias':>6} {'sens':>6} {'spec':>6}")
        for _, r in pooled.iterrows():
            print(f"  {r['system']:<22} {r['mae']:6.2f} {r['mae_preterm']:8.2f}"
                  f" {r['mae_term']:6.2f} {r['bias']:6.1f} "
                  f"{r['sensitivity']:6.2f} {r['specificity']:6.2f}")

    if "sweep" in dfs:
        sw = dfs["sweep"].groupby(["fold", "m"]).mean(numeric_only=True) \
            .groupby("m")[["tune_mae", "tune_acc", "test_mae", "test_acc",
                           "test_tie_rate"]].mean()
        print("\nSubset size sweep (mean over draws, then folds; the test "
              "columns are NOT used to pick m):")
        print(f"  {'m':>3} {'tune MAE':>9} {'tune acc':>9} {'test MAE':>9} "
              f"{'test acc':>9} {'ties':>6}")
        for m, r in sw.iterrows():
            print(f"  {m:>3} {r['tune_mae']:9.2f} {r['tune_acc']:9.3f} "
                  f"{r['test_mae']:9.2f} {r['test_acc']:9.3f} "
                  f"{r['test_tie_rate']:6.2f}")
        ms = pd.DataFrame(summaries).get("m_star")
        if ms is not None:
            print(f"  chosen m* per fold: {ms.dropna().astype(int).tolist()}")

    if "traffic" in dfs:
        tf = dfs["traffic"].groupby(["stage", "head"], as_index=False)[
            ["n_preterm", "n_term", "n"]].sum()
        print("\nRows each head receives, summed over folds (preterm+term):")
        for st in ("wta_train", "train_oracle", "router_labels", "test_oracle",
                   "test_vote", "test_full_features"):
            g = tf[tf["stage"] == st].sort_values("head")
            if len(g):
                print(f"  {st:<20} " + "  ".join(
                    f"h{int(r['head'])} {int(r['n_preterm']):>3}+"
                    f"{int(r['n_term']):<3}" for _, r in g.iterrows()))

    if "diag" in dfs:
        d = dfs["diag"].mean(numeric_only=True)
        mem = " / ".join(f"{d[f'member{j + 1}_top1_acc']:.3f}"
                         for j in range(a.n_models))
        print(f"\nRouter, top-1 vs oracle (mean over folds): vote "
              f"{d['vote_top1_acc']:.3f}, soft {d['soft_top1_acc']:.3f}, full "
              f"features {d['full_top1_acc']:.3f}, members {mem}, majority "
              f"class {d['majority_class_rate_test']:.3f}")
        print(f"  vote patterns: unanimous {d['unanimous_rate']:.2f}, "
              f"majority {d['majority_rate']:.2f}, tie {d['tie_rate']:.2f}")

    (out / "config.json").write_text(json.dumps(
        {**vars(a), "feature_names": feature_names,
         "fold_val_idx": [f.tolist() for f in folds],
         "n": int(len(y_days))}, indent=2, default=str))
    print(f"\nwrote {out}  ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
