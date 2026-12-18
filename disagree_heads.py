#!/usr/bin/env python
"""Disagreeing last-layer heads on the rows the base model misclassifies.

This script submits nothing and runs nothing on import. Write it, read it,
then run it yourself.

The construction
----------------
Per fold: fit the ordinary mlp_8x2 (plain MAE) on the training rows. Threshold
its predictions at tau = 259 d and collect the TRAINING rows it puts on the
wrong side -- predicted term when truly preterm, or the reverse. Those hard
rows are handed to an ensemble of K last-layer heads:

    pred_k(x) = z(x) . (w0 + dw_k) + (b0 + db_k)

w0, b0 are the base model's output layer and are FROZEN. dw_k, db_k start at
zero and are the only trainable parameters in the frozen-trunk variant. With
--trunk trainable the trunk z(.) moves too, and w0, b0 still do not: the base
readout stays pinned in both variants, which is what makes the two runs
comparable.

The disagreement hypothesis
---------------------------
The heads are trained to DISAGREE. Two terms, and the first is what makes the
second survivable:

  winner-take-all fit   mean_i min_k |pred_k(x_i) - y_i|
        Each row is fit by its best head only, so a head is free to be wrong
        on rows another head owns. Under a mean-over-heads fit loss every head
        is pulled toward every row and the only stable answer is K copies of
        the same function -- there would be nothing for a disagreement term to
        act on. eps-smoothing (--wta-eps) leaves every head a small gradient on
        every row so a head that stops winning is not dead forever.

  disagreement bonus    - lambda * mean_i mean_{k<j} min(|p_ik - p_ij|, cap)
        Rewards spread between heads on the same input. The cap is the whole
        point: an uncapped bonus is unbounded below and the heads simply run
        to +-inf. Capped, the reward stops at --disagree-cap days and what is
        left is pressure to separate, not to diverge.

lambda = 0 is the honest ablation: plain multiple-choice learning, same code
path.

What this script is suspicious of
---------------------------------
K heads that each sit near a constant would reproduce every headline number
here without being a model of anything -- they would just be a 1-D quantisation
of the GA axis wearing a network's clothes. So the tests below are not a
victory lap, they are the null hypothesis:

  * a head near-constant in its predictions (collapse)
  * head means that are just 1-D k-medians centers of the training GA
  * a head no better than the median GA of the rows it wins
  * predictions that do not move when the input changes, or when the inputs
    are shuffled between subjects
  * heads that differ from the base only by a bias shift
  * winner identity that a single GA threshold predicts (heads partitioning
    the target axis rather than the input space)

Every one of those is computed and written out. A run can fail them; that is a
result, not a bug.

Routing
-------
An oracle picks the best head per row with the truth in hand: a ceiling, not a
system. The deployable counterpart has to name a head from the inputs alone.
Three are scored, all fit on the TRAINING winners and applied to the same test
rows:

  centroid        each head owns the centroid of the training rows it won;
                  a test row goes to the nearest one (the earlier reference)
  logit_scores    multinomial logistic regression on the K head predictions
  logit_scores_x  the same, plus the scaled input features

Each one also routes the constant-per-head control (routed_constants*), so a
ladder compares routers rather than routers against each other's baselines.
router_diagnostics.csv reports each router's own accuracy against the
majority-head rate -- MAE alone would hide a router that learned nothing.

  python disagree_heads.py --out results/disagree_frozen
  python disagree_heads.py --trunk trainable --out results/disagree_trunk
  python disagree_heads.py --disagree 0 --out results/disagree_lambda0
  python plots_disagree.py --dir results/disagree_frozen
"""
import argparse, json, time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split

from data_preprocess import (load_raw, make_preterm_label, _apply_features,
                             _apply_target, TARGET_COLUMN, DEFAULT_DATA_DIR)
from train import set_seed
from preterm_loss import PRETERM_TAU_DAYS
from pca_latent import fit_model

SPLITS = ("train", "val", "test")


# ------------------------------------------------------------- helpers --
def load_folds(path, key="main"):
    """Fold indices from another run's config.json.

    Two layouts exist in results/ and they are not interchangeable:
      * cv_weighted / cascade / knn write a flat `fold_val_idx`
      * auc_ceiling writes `partitions`, a dict of NAMED fold lists -- "main"
        is the shared 5-fold partition (the same one cv_weighted used), and
        rep0..rep9 are the extra re-partitions the AUC repeat sweep added.
    Asking for `fold_val_idx` in an auc config is a KeyError, so accept both
    and say which one was found.
    """
    cfg = json.loads(Path(path).read_text())
    if "fold_val_idx" in cfg:
        return [np.asarray(v, dtype=int) for v in cfg["fold_val_idx"]], \
               "fold_val_idx"
    parts = cfg.get("partitions")
    if isinstance(parts, dict):
        if key not in parts:
            raise SystemExit(
                f"{path} has partitions {sorted(parts)} but not {key!r}; "
                f"pass --folds-key with one of those")
        return [np.asarray(v, dtype=int) for v in parts[key]], \
               f"partitions.{key}"
    raise SystemExit(f"{path} has neither 'fold_val_idx' nor 'partitions'")


def target_affine(scalers):
    """days = scaled * span + lo, for the MinMaxScaler on the target."""
    lo = float(scalers["target_scaler"].data_min_[0])
    hi = float(scalers["target_scaler"].data_max_[0])
    return lo, hi - lo


def to_days(scaled, lo, span):
    return np.asarray(scaled, dtype=float) * span + lo


def wrong_mask(pred_days, y_days, tau):
    """Misclassified = prediction and truth on opposite sides of tau."""
    return (np.asarray(pred_days) < tau) != (np.asarray(y_days) < tau)


def split_model(model):
    """train.py's net is depth x (Linear, ReLU, Dropout) then Linear(hidden, 1).

    Returns the trunk (everything but the readout) and the frozen readout
    weights. Splitting the Sequential is what lets the trunk stay differentiable
    in the --trunk trainable variant; extract_penultimate_features would hand
    back a detached array and the gradient would stop there.
    """
    kids = list(model.net.children())
    trunk = nn.Sequential(*kids[:-1])
    out = kids[-1]
    w0 = out.weight.detach().clone().reshape(-1)   # (hidden,)
    b0 = out.bias.detach().clone().reshape(())     # scalar
    return trunk, w0, b0


def corrs(a, b):
    """Pearson and Spearman, nan when either side is constant (which is itself
    the collapse signal, so it must not raise)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.size < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float("nan"), float("nan")
    return float(pearsonr(a, b)[0]), float(spearmanr(a, b)[0])


def describe(v):
    """The collapse test's six numbers. SD near zero is the finding."""
    v = np.asarray(v, float)
    if v.size == 0:
        return {k: float("nan") for k in
                ("mean", "median", "sd", "iqr", "min", "max", "n")}
    q1, q3 = np.percentile(v, [25, 75])
    return {"mean": float(v.mean()), "median": float(np.median(v)),
            "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "iqr": float(q3 - q1), "min": float(v.min()), "max": float(v.max()),
            "n": int(v.size)}


def kmedians_1d(y, k, iters=100, seed=0):
    """1-D k-medians (Lloyd with a median update). The target-only baseline:
    if the heads' means land on these centers, the heads learned the marginal
    distribution of GA and nothing about the inputs."""
    y = np.asarray(y, float)
    k = min(k, len(np.unique(y)))
    if k < 1:
        return np.array([np.median(y)]), np.zeros(len(y), int)
    c = np.percentile(y, np.linspace(0, 100, k + 2)[1:-1]) if k > 1 \
        else np.array([np.median(y)])
    c = np.sort(np.asarray(c, float))
    lab = np.zeros(len(y), int)
    for _ in range(iters):
        lab = np.argmin(np.abs(y[:, None] - c[None, :]), axis=1)
        new = np.array([np.median(y[lab == j]) if np.any(lab == j) else c[j]
                        for j in range(k)])
        if np.allclose(new, c):
            break
        c = np.sort(new)
    return c, lab


def mae(p, y):
    p = np.asarray(p, float); y = np.asarray(y, float)
    return float(np.mean(np.abs(p - y))) if p.size else float("nan")


def acc(p, y, tau):
    p = np.asarray(p, float); y = np.asarray(y, float)
    return float(np.mean((p < tau) == (y < tau))) if p.size else float("nan")


def best_threshold_accuracy(ga, lab):
    """Can a single cut on GA reproduce the winner assignment? Sweeps every
    midpoint and takes the best two-sided split, one-vs-rest per head, then
    averages. ~1.0 means the heads partition the target axis, not the inputs."""
    ga = np.asarray(ga, float); lab = np.asarray(lab, int)
    if ga.size < 2 or len(np.unique(lab)) < 2:
        return float("nan")
    cuts = np.unique((np.sort(ga)[:-1] + np.sort(ga)[1:]) / 2)
    scores = []
    for h in np.unique(lab):
        t = lab == h
        best = max(max(np.mean((ga < c) == t), np.mean((ga >= c) == t))
                   for c in cuts)
        scores.append(best)
    return float(np.mean(scores))


def overlap_fraction(ga, lab):
    """Pairwise overlap of the GA ranges each head wins, as a fraction of the
    smaller range. 0 = heads own disjoint GA bands (sharp thresholds); high =
    they overlap across GA, which is what input-driven specialisation looks
    like."""
    ga = np.asarray(ga, float); lab = np.asarray(lab, int)
    hs = np.unique(lab)
    if len(hs) < 2:
        return float("nan"), []
    rows, fracs = [], []
    for i, h in enumerate(hs):
        for g in hs[i + 1:]:
            a, b = ga[lab == h], ga[lab == g]
            if a.size == 0 or b.size == 0:
                continue
            lo = max(a.min(), b.min()); hi = min(a.max(), b.max())
            inter = max(0.0, hi - lo)
            small = min(np.ptp(a), np.ptp(b))
            f = float(inter / small) if small > 0 else float("nan")
            fracs.append(f)
            rows.append({"head_a": int(h), "head_b": int(g),
                         "ga_lo_a": float(a.min()), "ga_hi_a": float(a.max()),
                         "ga_lo_b": float(b.min()), "ga_hi_b": float(b.max()),
                         "overlap_days": inter, "overlap_frac_of_smaller": f})
    return (float(np.nanmean(fracs)) if fracs else float("nan")), rows


# --------------------------------------------------- the head ensemble --
class Heads:
    """K affine readouts of a shared latent, all anchored at the base model's
    frozen (w0, b0). Only the deltas are parameters.

    hidden > 0 gives every head an extra layer of that width, as a residual on
    the affine anchor:

        p_k(z) = z . (w0 + dw_k) + (b0 + db_k) + u_k . relu(A_k z + c_k)

    A_k, c_k get nn.Linear's default init; u_k starts at zero, so at init every
    head is still exactly the base readout (the WTA / cold-start story is
    unchanged) and hidden = 0 is the affine head bit for bit, with no extra
    draws from the RNG."""

    def __init__(self, w0, b0, k, device, train_bias=True, hidden=0):
        self.w0, self.b0, self.k, self.hidden = w0, b0, k, hidden
        self.dw = torch.zeros(k, w0.numel(), device=device, requires_grad=True)
        self.db = torch.zeros(k, device=device, requires_grad=train_bias)
        self.train_bias = train_bias
        if hidden > 0:
            d = w0.numel()
            bound = 1.0 / np.sqrt(d)
            self.A = ((torch.rand(k, hidden, d) * 2 - 1) * bound).to(device)
            self.c = ((torch.rand(k, hidden) * 2 - 1) * bound).to(device)
            self.u = torch.zeros(k, hidden, device=device)
            for t_ in (self.A, self.c, self.u):
                t_.requires_grad_(True)

    def _tensors(self):
        return [self.dw, self.db] + ([self.A, self.c, self.u]
                                     if self.hidden > 0 else [])

    def params(self):
        return [self.dw] + ([self.db] if self.train_bias else []) + (
            [self.A, self.c, self.u] if self.hidden > 0 else [])

    def set_trainable(self, on, bias=True):
        self.train_bias = on and bias
        for t_ in self._tensors():
            t_.requires_grad_(on)
        self.db.requires_grad_(self.train_bias)

    def state(self):
        return [t_.detach().clone() for t_ in self._tensors()]

    def load(self, state):
        with torch.no_grad():
            for t_, s in zip(self._tensors(), state):
                t_.copy_(s)

    def __call__(self, Z):
        """(n, hidden) -> (n, K), scaled units."""
        P = Z @ (self.w0.unsqueeze(0) + self.dw).T + (self.b0 + self.db)
        if self.hidden > 0:
            H = torch.relu(torch.einsum("nd,khd->nkh", Z, self.A) + self.c)
            P = P + (H * self.u).sum(2)
        return P


def disagreement(P, cap_s):
    """Mean capped pairwise spread across heads, per row then averaged.

    Capped because the bonus enters the loss negatively: uncapped, the cheapest
    way to maximise it is |p| -> inf for every head, which maximises spread and
    destroys the fit. Capped, spread past `cap_s` earns nothing more.
    """
    if P.shape[1] < 2:
        return torch.zeros((), device=P.device)
    d = (P.unsqueeze(2) - P.unsqueeze(1)).abs()          # (n, K, K)
    # device matters: indexing a CUDA tensor with CPU index tensors raises
    iu = torch.triu_indices(P.shape[1], P.shape[1], offset=1, device=P.device)
    return d[:, iu[0], iu[1]].clamp(max=cap_s).mean()


def wta_weights(E, eps):
    """Winner-take-all with eps leaked to every head, so a head that stops
    winning still receives gradient and can come back."""
    k = E.shape[1]
    hard = torch.zeros_like(E)
    hard.scatter_(1, E.argmin(dim=1, keepdim=True), 1.0)
    return (1 - eps) * hard + eps / k


def train_heads(Z_hard, y_hard_days, X_hard_t, trunk, w0, b0, scalers, a,
                device, seed, trainable_trunk):
    """Fit the K heads on the hard rows. Returns the heads, the trunk actually
    used at scoring time, and the per-epoch dynamics table.

    Full batch: the hard set is at most a few dozen rows, and a stochastic
    schedule over that many samples buys noise, not regularisation.
    """
    lo, span = target_affine(scalers)
    cap_s = a.disagree_cap / span
    yt = torch.tensor(_apply_target(y_hard_days, scalers, True),
                      dtype=torch.float32, device=device)

    set_seed(seed)
    heads = Heads(w0, b0, a.heads, device, train_bias=(a.delta == "both"),
                  hidden=getattr(a, "head_hidden", 0))
    trunk = deepcopy(trunk)
    for p in trunk.parameters():
        p.requires_grad_(trainable_trunk)
    # dropout off in both variants: the hard set is tiny and the disagreement
    # term must measure the heads, not dropout noise
    trunk.eval()

    opt = torch.optim.Adam([
        {"params": heads.params(), "lr": a.head_lr, "weight_decay": a.delta_l2},
    ] + ([{"params": list(trunk.parameters()), "lr": a.trunk_lr}]
         if trainable_trunk else []))

    def forward():
        Z = trunk(X_hard_t) if trainable_trunk else Z_hard
        return heads(Z), Z

    dyn = []
    best = {"loss": np.inf, "state": None, "epoch": 0}
    for epoch in range(1, a.head_epochs + 1):
        P, _ = forward()
        E = (P - yt.unsqueeze(1)).abs()
        W = wta_weights(E, a.wta_eps).detach()
        fit = (W * E).sum(dim=1).mean()
        dis = disagreement(P, cap_s)
        loss = fit - a.disagree * dis
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        with torch.no_grad():
            P, _ = forward()
            E = (P - yt.unsqueeze(1)).abs()
            win = E.argmin(dim=1).cpu().numpy()
            Pd = to_days(P.cpu().numpy(), lo, span)
            for h in range(a.heads):
                m = win == h
                dyn.append({"epoch": epoch, "head": h,
                            "mean_pred_days": float(Pd[:, h].mean()),
                            "sd_pred_days": float(Pd[:, h].std(ddof=1))
                            if Pd.shape[0] > 1 else 0.0,
                            "n_win": int(m.sum()),
                            "mae_days": mae(Pd[m, h], y_hard_days[m])
                            if m.any() else float("nan"),
                            "mae_all_days": mae(Pd[:, h], y_hard_days)})
            cur = float((E.min(dim=1).values.mean()).item())
            if cur < best["loss"]:
                best = {"loss": cur, "epoch": epoch,
                        "state": (heads.state(),
                                  deepcopy(trunk.state_dict()))}

    if best["state"] is not None:      # keep the best WTA fit, not the last step
        heads.load(best["state"][0])
        trunk.load_state_dict(best["state"][1])
    return heads, trunk, pd.DataFrame(dyn), best["epoch"]


def bias_only_heads(base_days, y_days, k):
    """The control the request asks for: K heads that are the base model plus a
    constant. If the real heads score like these, the ensemble is a set of bias
    shifts and the weight deltas bought nothing.

    Fit by the same WTA rule, in closed form -- the best constant offset for a
    set of rows under MAE is the median of their residuals.
    """
    res = np.asarray(y_days, float) - np.asarray(base_days, float)
    if res.size == 0:
        return np.zeros(k)
    off = np.percentile(res, np.linspace(0, 100, k + 2)[1:-1]) if k > 1 \
        else np.array([np.median(res)])
    for _ in range(100):
        P = base_days[:, None] + off[None, :]
        win = np.argmin(np.abs(P - y_days[:, None]), axis=1)
        new = np.array([np.median(res[win == j]) if np.any(win == j) else off[j]
                        for j in range(k)])
        if np.allclose(new, off):
            break
        off = new
    return off


# ------------------------------------------------------------ scoring --
def head_predictions(heads, trunk, X_t, scalers, trainable_trunk, Z_pre):
    """(n, K) head predictions in days, dropout off, no gradient."""
    lo, span = target_affine(scalers)
    with torch.no_grad():
        Z = trunk(X_t) if trainable_trunk else Z_pre
        P = heads(Z).cpu().numpy()
    return to_days(P, lo, span), Z


# ------------------------------------------------------- SHAP per head --
def stacked_fn(model, heads, trunk, scalers, nf, device, batch=65536):
    """Raw features -> (n, K+1) predictions in days: the K heads, then the base
    model in the last column. Raw, not scaled, so a SHAP value is attributed to
    the questionnaire answer as given; days, because the target scaling is
    affine and attributions on the scaled output times span ARE the day ones.

    `trunk` is the one the heads were scored with (a copy of the base trunk in
    the frozen variant, the trained one otherwise); the base column always goes
    through the untouched base model.
    """
    lo, span = target_affine(scalers)

    def f(X_raw):
        out = []
        for i in range(0, len(X_raw), batch):
            xt = torch.tensor(_apply_features(X_raw[i:i + batch], scalers, nf),
                              dtype=torch.float32, device=device)
            with torch.no_grad():
                out.append(torch.cat([heads(trunk(xt)),
                                      model(xt).reshape(-1, 1)], 1)
                           .cpu().numpy())
        return to_days(np.concatenate(out), lo, span)
    return f


def shapley_multi(f, X, background, n_perm=48, seed=0):
    """shap_analysis.shapley_permutation for a vector-valued f.

    Same estimator -- interventional, antithetic permutation sampling, exactly
    additive because the marginal contributions along an ordering telescope --
    but every output (each head, and the base) is explained from the SAME
    orderings and the SAME background rows. That is the point of doing them
    together: a difference between two heads' attributions is then a
    difference between the heads, not between two Monte-Carlo draws.

    Returns (values (n, O, M), base_values (O,), stderr (n, O, M)).
    """
    X = np.asarray(X, float); background = np.asarray(background, float)
    n, M = X.shape
    rng = np.random.default_rng(seed)
    base_values = f(background).mean(axis=0)
    O = base_values.size

    orders = []
    while len(orders) < n_perm:
        p = rng.permutation(M)
        orders.append(p)
        if len(orders) < n_perm:
            orders.append(p[::-1].copy())
    orders = np.asarray(orders)
    P = len(orders)
    # reveal[p, s, j]: at step s of ordering p, feature j already comes from x
    rank = np.argsort(orders, axis=1)
    reveal = rank[:, None, :] < np.arange(M + 1)[None, :, None]   # (P, M+1, M)

    values = np.zeros((n, O, M)); stderr = np.zeros((n, O, M))
    for i in range(n):
        states = np.where(reveal[:, None], X[i][None, None, None, :],
                          background[None, :, None, :])          # (P,R,M+1,M)
        preds = f(states.reshape(-1, M)).reshape(P, len(background), M + 1, O)
        deltas = np.diff(preds, axis=2).mean(axis=1)             # (P, M, O)
        per = np.zeros((P, M, O))
        # deltas[p, s] belongs to the feature revealed at step s
        per[np.arange(P)[:, None], orders] = deltas
        values[i] = per.mean(axis=0).T
        stderr[i] = (per.std(axis=0, ddof=1) / np.sqrt(P)).T
    return values, base_values, stderr


def explain_heads(model, heads, trunk, scalers, X_bg, X_te, a, seed, device):
    """SHAP of every head and the base on the test rows, background = a
    subsample of the fold's training rows (so the base value is "a typical
    training subject" for each output)."""
    f = stacked_fn(model, heads, trunk, scalers, X_te.shape[1], device)
    rng = np.random.default_rng(seed)
    bg = X_bg if len(X_bg) <= a.shap_background else \
        X_bg[rng.choice(len(X_bg), a.shap_background, replace=False)]
    vals, base_vals, se = shapley_multi(f, X_te, bg, a.shap_perm, seed)
    preds = f(X_te)
    add_err = float(np.abs(vals.sum(-1) + base_vals[None] - preds).max())
    return {"values": vals, "base_values": base_vals, "stderr": se,
            "preds": preds, "additivity_err": add_err,
            "n_background": len(bg)}


def shap_long(sh, te, y_te, X_te, feature_names, routes, winner, fold, tag):
    """One row per (test row, output, feature). `head` is -1 for the base."""
    vals = sh["values"]
    n, O, M = vals.shape
    K = O - 1
    head = np.array(list(range(K)) + [-1])
    outs = np.array([f"head{h}" for h in range(K)] + ["base"])
    rep = lambda v: np.repeat(np.asarray(v), O * M)
    df = pd.DataFrame({
        "fold": fold, "variant": tag,
        "row_idx": rep(te), "y_true_days": rep(y_te),
        "output": np.tile(np.repeat(outs, M), n),
        "head": np.tile(np.repeat(head, M), n),
        "pred_days": np.repeat(sh["preds"].reshape(-1), M),
        "base_value_days": np.tile(np.repeat(sh["base_values"], M), n),
        "feature": np.tile(np.asarray(feature_names), n * O),
        "feature_value": np.repeat(X_te[:, None, :], O, axis=1).reshape(-1),
        "shap_days": vals.reshape(-1),
        "shap_se_days": sh["stderr"].reshape(-1)})
    for nm, r in routes.items():
        df[f"routed_{nm}"] = df["head"].to_numpy() == rep(r)
    df["is_oracle_winner"] = df["head"].to_numpy() == rep(winner)
    return df


def nearest_centroid_router(Z_tr_win, labels, Z_te, latent_scale="std"):
    """Test-time routing without peeking at y: each head owns the centroid of
    the training rows it won; a test row goes to the nearest centroid.

    This is the honest counterpart to the oracle below -- the oracle picks the
    best head per row with the answer in hand and is a ceiling, not a system.
    """
    Z_tr = np.asarray(Z_tr_win, float); Z_te = np.asarray(Z_te, float)
    if Z_tr.size == 0:
        return np.zeros(len(Z_te), int)
    if latent_scale == "std":
        mu, sd = Z_tr.mean(0), Z_tr.std(0)
        sd[sd == 0] = 1.0
        Z_tr = (Z_tr - mu) / sd; Z_te = (Z_te - mu) / sd
    hs = np.unique(labels)
    C = np.stack([Z_tr[labels == h].mean(0) for h in hs])
    d = ((Z_te[:, None, :] - C[None, :, :]) ** 2).sum(-1)
    return hs[np.argmin(d, axis=1)]


def router_features(P, Xs, use_x):
    """What a learned router is allowed to see: the K head predictions for the
    row ("scores"), and with use_x the scaled input features as well. Never y,
    never the winner -- those are the answer, and using them would rebuild the
    oracle under another name.

    One caveat the frozen-trunk variant makes concrete. Every head is
    pred_k = z.(w0 + dw_k) + b0 + db_k, so heads that differ only by a bias give
    a score vector (p + c_k) whose only moving part is p itself: a scores-only
    router then has nothing to decide with beyond a 1-D threshold on the base
    prediction. The bias_only_* systems are the control that makes that visible.
    """
    P = np.asarray(P, float)
    return np.hstack([P, np.asarray(Xs, float)]) if use_x else P


def logistic_router(F_tr, labels, F_te, C=1.0, class_weight=None,
                    max_iter=2000, seed=0):
    """Routing as supervised classification: multinomial logistic regression
    fit to predict WHICH HEAD WON each training row, then applied to the test
    rows. Honest in the same sense as the centroid router -- it is fit on the
    training winners and never sees the test y.

    Features are standardised on the training rows (head scores are in days and
    the inputs are already scaled, so they are not on one scale otherwise).

    Returns (route, info). info carries the router's own accuracy next to the
    majority-class rate, because a router that never beats "always name the most
    common head" is a finding, and inside an MAE it would be invisible.
    """
    F_tr = np.atleast_2d(np.asarray(F_tr, float))
    F_te = np.atleast_2d(np.asarray(F_te, float))
    lab = np.asarray(labels, int)
    hs, counts = np.unique(lab, return_counts=True)
    majority = int(hs[np.argmax(counts)]) if hs.size else 0
    base_acc = float(counts.max() / counts.sum()) if hs.size else float("nan")
    info = {"n_classes": int(hs.size), "n_features": int(F_tr.shape[1]),
            "majority_train_acc": base_acc, "router_train_acc": base_acc,
            "fitted": False}
    if F_tr.size == 0 or hs.size < 2:
        # one live head, or nothing to fit on: there is no decision to learn
        return np.full(len(F_te), majority, int), info
    mu, sd = F_tr.mean(0), F_tr.std(0)
    sd[sd == 0] = 1.0
    Ftr = (F_tr - mu) / sd
    Fte = (F_te - mu) / sd
    clf = LogisticRegression(C=C, max_iter=max_iter, class_weight=class_weight,
                             random_state=seed)
    clf.fit(Ftr, lab)
    info.update({"router_train_acc": float(clf.score(Ftr, lab)), "fitted": True})
    return clf.predict(Fte).astype(int), info


def route_diagnostics(route, oracle_win, reference, fold, tag, name, info):
    """One row per router per fold: does it recover the oracle winner, and does
    it just reproduce the incumbent centroid router?"""
    route = np.asarray(route, int)
    return {"fold": fold, "variant": tag, "router": name, **info,
            "route_acc_vs_test_winner": float(np.mean(route == oracle_win))
            if len(route) else float("nan"),
            "agree_with_centroid": float(np.mean(route == np.asarray(reference,
                                                                     int)))
            if len(route) else float("nan"),
            "n_heads_used_test": int(len(np.unique(route)))}


def collapse_rows(P, y, split, fold, tag):
    """Per-head collapse + correlation + input-dependence, one row per head."""
    rows = []
    for h in range(P.shape[1]):
        d = describe(P[:, h])
        pe, sp = corrs(P[:, h], y)
        rows.append({"fold": fold, "variant": tag, "split": split, "head": h,
                     **{f"pred_{k}": v for k, v in d.items()},
                     "pearson_vs_ga": pe, "spearman_vs_ga": sp,
                     "mae_days": mae(P[:, h], y)})
    return rows


def run_fold(k, tr_outer, te, X, y_days, is_preterm, cfg, a, tau, device, tag,
             trainable_trunk, feature_names=None):
    """One fold, end to end. Returns every table this fold contributes."""
    tr, iv = train_test_split(tr_outer, test_size=a.inner_val,
                              random_state=cfg["seed"],
                              stratify=is_preterm[tr_outer])

    model, scalers, _ = fit_model(X, y_days, tr, iv, cfg, device,
                                  objective=None, tau=tau, om=1.0, s=7.0)
    model.eval()
    trunk0, w0, b0 = split_model(model)
    lo, span = target_affine(scalers)
    nf = X.shape[1]

    def tens(idx):
        return torch.tensor(_apply_features(X[idx], scalers, nf),
                            dtype=torch.float32, device=device)

    idx = {"train": tr, "val": iv, "test": te}
    Xt = {s: tens(i) for s, i in idx.items()}
    with torch.no_grad():
        Z0 = {s: trunk0(v) for s, v in Xt.items()}
        base = {s: to_days(model(v).cpu().numpy(), lo, span)
                for s, v in Xt.items()}

    # ---- the misclassified training rows: what the heads are for
    hard = wrong_mask(base["train"], y_days[tr], tau)
    n_hard = int(hard.sum())
    miscls = {f"n_misclassified_{s}": int(wrong_mask(base[s], y_days[idx[s]],
                                                     tau).sum())
              for s in SPLITS}
    if n_hard < a.heads:
        # fewer hard rows than heads: nothing to specialise over, and a head
        # per row would be memorisation. Reported, not silently patched.
        return None, {"fold": k, "variant": tag, "n_hard_train": n_hard,
                      "skipped": True, **miscls}

    hard_idx = tr[hard]
    heads, trunk, dyn, best_ep = train_heads(
        Z0["train"][torch.as_tensor(hard, device=device)],
        y_days[hard_idx], Xt["train"][torch.as_tensor(hard, device=device)],
        trunk0, w0, b0, scalers, a, device, cfg["seed"], trainable_trunk)
    dyn.insert(0, "fold", k); dyn.insert(1, "variant", tag)

    P, Z = {}, {}
    for s in SPLITS:
        P[s], Z[s] = head_predictions(heads, trunk, Xt[s], scalers,
                                      trainable_trunk, Z0[s])
    Zn = {s: (v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v))
          for s, v in Z.items()}

    y = {s: y_days[idx[s]] for s in SPLITS}
    win = {s: np.argmin(np.abs(P[s] - y[s][:, None]), axis=1) for s in SPLITS}

    # ---- tests 1, 5: collapse + correlation, every split
    stats = []
    for s in SPLITS:
        stats += collapse_rows(P[s], y[s], s, k, tag)

    # ---- test 2: target-only k-medians on TRAINING GA
    centers, _ = kmedians_1d(y_days[tr], a.heads, seed=cfg["seed"])
    hm = np.sort([P["train"][:, h].mean() for h in range(a.heads)])
    hmed = np.sort([np.median(P["train"][:, h]) for h in range(a.heads)])
    cs = np.sort(centers)
    m = min(len(cs), len(hm))
    km = {"fold": k, "variant": tag,
          "kmedians_centers": json.dumps([round(float(c), 2) for c in cs]),
          "head_pred_means": json.dumps([round(float(v), 2) for v in hm]),
          "head_pred_medians": json.dumps([round(float(v), 2) for v in hmed]),
          "mean_abs_gap_center_vs_head_mean": float(
              np.mean(np.abs(cs[:m] - hm[:m]))),
          "mean_abs_gap_center_vs_head_median": float(
              np.mean(np.abs(cs[:m] - hmed[:m])))}

    # ---- tests 3, 6, 7: per winning head -- constant baseline, GA spread
    per_head = []
    for h in range(a.heads):
        for s in SPLITS:
            m_ = win[s] == h
            gm = float(np.median(y[s][m_])) if m_.any() else float("nan")
            per_head.append({
                "fold": k, "variant": tag, "split": s, "head": h,
                "n_won": int(m_.sum()),
                "head_mae_on_won": mae(P[s][m_, h], y[s][m_]) if m_.any()
                else float("nan"),
                "median_baseline_mae_on_won": mae(np.full(int(m_.sum()), gm),
                                                  y[s][m_]) if m_.any()
                else float("nan"),
                "won_ga_median": gm,
                "won_ga_min": float(y[s][m_].min()) if m_.any() else float("nan"),
                "won_ga_max": float(y[s][m_].max()) if m_.any() else float("nan"),
                "won_ga_iqr": float(np.subtract(*np.percentile(y[s][m_],
                                                               [75, 25])))
                if m_.sum() > 1 else float("nan"),
                "pred_sd_days": float(P[s][:, h].std(ddof=1))
                if len(P[s]) > 1 else 0.0,
                # a pure bias shift would make this exactly zero
                "nonbias_sd_vs_base_days": float(
                    (P[s][:, h] - base[s]).std(ddof=1)) if len(P[s]) > 1 else 0.0,
                "mean_offset_vs_base_days": float((P[s][:, h] - base[s]).mean()),
                "dw_norm": float(np.linalg.norm(
                    heads.dw[h].detach().cpu().numpy())),
                "db_days": float(heads.db[h].detach().cpu().item() * span),
            })

    ov_frac, ov_rows = overlap_fraction(y["test"], win["test"])
    for r in ov_rows:
        r.update({"fold": k, "variant": tag})
    spec = {"fold": k, "variant": tag,
            "winner_from_ga_threshold_acc_train":
                best_threshold_accuracy(y["train"], win["train"]),
            "winner_from_ga_threshold_acc_test":
                best_threshold_accuracy(y["test"], win["test"]),
            "mean_pairwise_ga_overlap_test": ov_frac,
            "n_heads_live_train": int(len(np.unique(win["train"]))),
            "n_heads_live_test": int(len(np.unique(win["test"])))}

    # ---- test 4: input dependence, by shuffling features between subjects
    rng = np.random.default_rng(cfg["seed"] + 1000 + k)
    perm = rng.permutation(len(te))
    Xsh = torch.tensor(_apply_features(X[te][perm], scalers, nf),
                       dtype=torch.float32, device=device)
    with torch.no_grad():
        Z_sh = trunk(Xsh)
    P_sh, _ = head_predictions(heads, trunk, Xsh, scalers, trainable_trunk, Z_sh)
    win_sh = np.argmin(np.abs(P_sh - y["test"][:, None]), axis=1)
    shuffle = [{"fold": k, "variant": tag, "head": h,
                "sd_real_days": float(P["test"][:, h].std(ddof=1)),
                "sd_shuffled_days": float(P_sh[:, h].std(ddof=1)),
                "mean_abs_change_days": float(
                    np.abs(P_sh[:, h] - P["test"][:, h]).mean()),
                "range_real_days": float(np.ptp(P["test"][:, h]))}
               for h in range(a.heads)]
    spec["winner_change_rate_on_shuffle"] = float(np.mean(win_sh != win["test"]))

    # ---- test 8: routing systems, all scored on the same test rows
    w_tr = win["train"]
    rows_ = np.arange(len(te))
    gmed = float(np.median(y_days[tr]))
    kmed_lab = np.argmin(np.abs(y["test"][:, None] - cs[None, :]), axis=1)
    routed_const = np.array([float(np.median(y_days[tr][w_tr == h]))
                             if np.any(w_tr == h) else gmed
                             for h in range(a.heads)])
    off = bias_only_heads(base["train"][hard], y_days[hard_idx], a.heads)
    P_bias = base["test"][:, None] + off[None, :]

    # ---- the routers: one centroid reference and two learned ones. All three
    # are fit on the TRAINING winners only and applied to the same test rows,
    # so the ladder below compares routers, not information sets.
    Xs = {s: Xt[s].detach().cpu().numpy() for s in SPLITS}
    cw = None if a.router_class_weight == "none" else a.router_class_weight
    routes = {"centroid": nearest_centroid_router(Zn["train"], w_tr,
                                                  Zn["test"], a.latent_scale)}
    cen_tr = nearest_centroid_router(Zn["train"], w_tr, Zn["train"],
                                     a.latent_scale)
    router_info = {"centroid": {
        "n_classes": int(len(np.unique(w_tr))),
        "n_features": int(Zn["train"].shape[1]),
        "majority_train_acc": float(np.bincount(w_tr).max() / len(w_tr)),
        "router_train_acc": float(np.mean(cen_tr == w_tr)), "fitted": True}}
    for nm, use_x in (("logit_scores", False), ("logit_scores_x", True)):
        routes[nm], router_info[nm] = logistic_router(
            router_features(P["train"], Xs["train"], use_x), w_tr,
            router_features(P["test"], Xs["test"], use_x),
            C=a.router_c, class_weight=cw, max_iter=a.router_max_iter,
            seed=cfg["seed"])
    router_rows = [route_diagnostics(r, win["test"], routes["centroid"],
                                     k, tag, nm, router_info[nm])
                   for nm, r in routes.items()]

    systems = {
        "base":              base["test"],
        "global_median":     np.full(len(te), gmed),
        "kmedians_oracle":   cs[kmed_lab],
        "heads_avg":         P["test"].mean(axis=1),
        "heads_oracle":      P["test"][rows_, win["test"]],
        "bias_only_avg":     P_bias.mean(axis=1),
        "bias_only_oracle":  P_bias[rows_, np.argmin(
                                 np.abs(P_bias - y["test"][:, None]), axis=1)],
    }
    # per router: the learned heads it routes to, and the constant-per-head
    # control routed the SAME way -- mixing routers between those two would
    # confound the router with the heads
    for nm, r in routes.items():
        suf = "" if nm == "centroid" else f"_{nm}"
        systems[f"routed_constants{suf}"] = routed_const[r]
        systems[f"heads_routed{suf}"] = P["test"][rows_, r]
    sys_rows = [{"fold": k, "variant": tag, "system": nm,
                 "mae": mae(p, y["test"]), "accuracy": acc(p, y["test"], tau),
                 "n_test": len(te)}
                for nm, p in systems.items()]

    # ---- per-row test predictions: the deliverable the request names
    pred_tbl = pd.DataFrame({"fold": k, "variant": tag, "row_idx": te,
                             "y_true_days": y["test"],
                             "pred_base_days": base["test"],
                             "winner_head": win["test"],
                             "routed_head": routes["centroid"]})
    for nm, r in routes.items():
        pred_tbl[f"routed_head_{nm}"] = r
    for h in range(a.heads):
        pred_tbl[f"pred_head{h}_days"] = P["test"][:, h]
    pred_tbl["pred_heads_avg_days"] = P["test"].mean(axis=1)
    pred_tbl["base_misclassified"] = wrong_mask(base["test"], y["test"], tau)
    pred_tbl["avg_misclassified"] = wrong_mask(pred_tbl["pred_heads_avg_days"],
                                               y["test"], tau)

    summary = {"fold": k, "variant": tag, "n_hard_train": n_hard,
               "skipped": False, "best_epoch": best_ep,
               "n_heads_requested": a.heads,
               "n_heads_live_train": spec["n_heads_live_train"],
               "n_heads_live_test": spec["n_heads_live_test"],
               **miscls,
               "n_misclassified_test_heads_avg": int(
                   pred_tbl["avg_misclassified"].sum())}

    # ---- SHAP per head on the test rows (--shap). Explained here because the
    # heads exist only inside this call; nothing is saved to refit them later.
    shap_res = None
    if a.shap:
        shap_res = explain_heads(model, heads, trunk, scalers, X[tr], X[te], a,
                                 cfg["seed"], device)
        drift = float(max(np.abs(shap_res["preds"][:, :-1] - P["test"]).max(),
                          np.abs(shap_res["preds"][:, -1] - base["test"]).max()))
        shap_res.update({"pred_drift": drift,
                         "long": shap_long(shap_res, te, y["test"], X[te],
                                           feature_names, routes, win["test"],
                                           k, tag)})
        summary.update({"shap_additivity_err_days": shap_res["additivity_err"],
                        "shap_pred_drift_days": drift})

    return {"stats": stats, "kmedians": km, "per_head": per_head,
            "spec": spec, "overlap": ov_rows, "shuffle": shuffle,
            "systems": sys_rows, "preds": pred_tbl, "dyn": dyn,
            "router": router_rows, "shap": shap_res,
            "head_preds": {"idx": te, "y_true": y["test"],
                           "base": base["test"], "heads": P["test"],
                           "winner": win["test"],
                           "route": routes["centroid"],
                           "routes": routes}}, summary


# ----------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", default="results/disagree")
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--tau", type=float, default=PRETERM_TAU_DAYS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--folds-from", default=None,
                    help="another run's config.json, to reuse the exact splits "
                         "it scored. Accepts both layouts: a flat fold_val_idx "
                         "(cv_weighted, cascade, knn) or a named partitions "
                         "dict (auc_ceiling)")
    ap.add_argument("--folds-key", default="main",
                    help="which partition to take when --folds-from points at "
                         "an auc_ceiling config: 'main' is the shared 5-fold, "
                         "rep0..rep9 are its extra re-partitions")
    # base model, identical to cv_mlp.py
    ap.add_argument("--inner-val", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--lr-patience", type=int, default=40)
    ap.add_argument("--no-early-stop", action="store_true")
    # the heads
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--trunk", default="frozen", choices=["frozen", "trainable"],
                    help="'trainable' also updates the backbone; w0/b0 stay "
                         "frozen in both, so the two runs are comparable")
    ap.add_argument("--delta", default="both", choices=["both", "weight"],
                    help="'weight' freezes db: the direct test of whether a head "
                         "is more than the constant shift a bias buys for free")
    ap.add_argument("--head-lr", type=float, default=1e-2)
    ap.add_argument("--trunk-lr", type=float, default=1e-3)
    ap.add_argument("--delta-l2", type=float, default=0.0)
    ap.add_argument("--head-epochs", type=int, default=500)
    ap.add_argument("--disagree", type=float, default=0.5,
                    help="lambda on the disagreement bonus; 0 = plain WTA")
    ap.add_argument("--disagree-cap", type=float, default=30.0,
                    help="days: spread past this earns no further reward, which "
                         "is what keeps the bonus from running to infinity")
    ap.add_argument("--wta-eps", type=float, default=0.05,
                    help="gradient leaked to non-winning heads, so a head that "
                         "stops winning is not dead forever")
    ap.add_argument("--latent-scale", default="std", choices=["std", "none"])
    # the routers: centroid (reference) + logistic on head scores, with and
    # without the input features
    ap.add_argument("--router-c", type=float, default=1.0,
                    help="inverse L2 strength for the logistic routers; the "
                         "hard set is small, so this is the knob that decides "
                         "whether the router memorises the training winners")
    ap.add_argument("--router-class-weight", default="none",
                    choices=["none", "balanced"],
                    help="'balanced' stops a head that wins most rows from "
                         "swallowing the router")
    ap.add_argument("--router-max-iter", type=int, default=2000)
    # SHAP per head on the test rows
    ap.add_argument("--shap", action="store_true",
                    help="explain every head and the base on the test rows "
                         "(permutation SHAP, days, raw features); writes "
                         "shap/<variant>_f<k>.npz and shap_values.csv")
    ap.add_argument("--shap-perm", type=int, default=48,
                    help="orderings per explicand (antithetic pairs)")
    ap.add_argument("--shap-background", type=int, default=64,
                    help="training rows subsampled as the SHAP background")
    ap.add_argument("--device", default="cuda",
                    help="falls back to CPU with a warning if no GPU is visible, "
                         "rather than dying at the first .to(device)")
    a = ap.parse_args()

    if a.device.startswith("cuda") and not torch.cuda.is_available():
        print("warning: --device cuda but torch sees no GPU "
              "(no --gpus in the job? wrong torch build?) -- falling back to CPU",
              flush=True)
        a.device = "cpu"
    device = torch.device(a.device)
    if device.type == "cuda":
        print(f"device: {torch.cuda.get_device_name(0)}")
    out = Path(a.out); (out / "preds").mkdir(parents=True, exist_ok=True)
    tau = a.tau
    tag = a.trunk
    trainable_trunk = a.trunk == "trainable"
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

    print(f"n={len(y_days)}  features={X.shape[1]}  "
          f"preterm share={is_preterm.mean():.3f}  tau={tau:.0f} d")
    print(f"base: mlp_{a.width}x{a.depth}, plain MAE, {len(folds)} folds "
          f"from {src}")
    print(f"heads: K={a.heads}, trunk {a.trunk}, delta on "
          f"{'weight+bias' if a.delta == 'both' else 'weight only'}, "
          f"lambda={a.disagree:g}, cap={a.disagree_cap:g} d, "
          f"wta_eps={a.wta_eps:g}, <= {a.head_epochs} epochs\n", flush=True)

    acc_ = {k: [] for k in ("stats", "kmedians", "per_head", "spec", "overlap",
                            "shuffle", "systems", "preds", "dyn", "router")}
    shap_long_ = []
    if a.shap:
        (out / "shap").mkdir(exist_ok=True)
    summaries = []
    t0 = time.perf_counter()
    for k, te in enumerate(folds):
        tr_outer = np.setdiff1d(np.arange(len(y_days)), te)
        res, summ = run_fold(k, tr_outer, te, X, y_days, is_preterm, cfg, a,
                             tau, device, tag, trainable_trunk, feature_names)
        summaries.append(summ)
        if res is None:
            print(f"fold {k}: only {summ['n_hard_train']} hard training rows "
                  f"for K={a.heads} heads -- skipped", flush=True)
            continue
        for key in acc_:
            v = res[key]
            acc_[key].append(v if isinstance(v, pd.DataFrame)
                             else pd.DataFrame(v if isinstance(v, list) else [v]))
        hp = res["head_preds"]
        np.savez_compressed(out / "preds" / f"{tag}_f{k}.npz",
                            idx=hp["idx"], y_true=hp["y_true"],
                            y_pred=hp["heads"].mean(axis=1),
                            base=hp["base"], heads=hp["heads"],
                            winner=hp["winner"], route=hp["route"],
                            **{f"route_{nm}": v
                               for nm, v in hp["routes"].items()})
        sh = res["shap"]
        if sh is not None:
            np.savez_compressed(
                out / "shap" / f"{tag}_f{k}.npz",
                values=sh["values"], base_values=sh["base_values"],
                stderr=sh["stderr"], preds=sh["preds"], idx=hp["idx"],
                y_true=hp["y_true"], X_raw=X[hp["idx"]], winner=hp["winner"],
                feature_names=np.asarray(feature_names),
                outputs=np.asarray([f"head{h}" for h in range(a.heads)]
                                   + ["base"]),
                **{f"route_{nm}": v for nm, v in hp["routes"].items()})
            shap_long_.append(sh["long"])
            print(f"fold {k}: SHAP on {len(hp['idx'])} test rows x "
                  f"{a.heads + 1} outputs, background {sh['n_background']}, "
                  f"additivity err {sh['additivity_err']:.2e} d, "
                  f"pred drift {sh['pred_drift']:.2e} d", flush=True)
        s = {r["system"]: r for r in res["systems"]}
        print(f"fold {k}: {summ['n_hard_train']:>2} hard rows, "
              f"{summ['n_heads_live_test']}/{a.heads} heads win a test row  |  "
              f"base MAE {s['base']['mae']:.1f} d -> avg {s['heads_avg']['mae']:.1f}, "
              f"routed cen {s['heads_routed']['mae']:.1f} / "
              f"logit {s['heads_routed_logit_scores']['mae']:.1f} / "
              f"logit+x {s['heads_routed_logit_scores_x']['mae']:.1f}, "
              f"oracle {s['heads_oracle']['mae']:.1f}  |  "
              f"miscls test {summ['n_misclassified_test']} -> "
              f"{summ['n_misclassified_test_heads_avg']}", flush=True)

    names = {"stats": "head_stats", "kmedians": "kmedians_baseline",
             "per_head": "per_head_winners", "spec": "specialisation",
             "overlap": "ga_overlap", "shuffle": "input_dependence",
             "systems": "systems", "preds": "test_predictions",
             "dyn": "training_dynamics", "router": "router_diagnostics"}
    for key, nm in names.items():
        if acc_[key]:
            pd.concat(acc_[key], ignore_index=True).to_csv(
                out / f"{nm}.csv", index=False)
    if shap_long_:
        pd.concat(shap_long_, ignore_index=True).to_csv(
            out / "shap_values.csv", index=False)
    sm = pd.DataFrame(summaries)
    sm.to_csv(out / "fold_summary.csv", index=False)

    if acc_["systems"]:
        sysdf = pd.concat(acc_["systems"], ignore_index=True)
        agg = sysdf.groupby("system", as_index=False).agg(
            mae=("mae", "mean"), mae_sd=("mae", "std"),
            accuracy=("accuracy", "mean"))
        agg.to_csv(out / "systems_summary.csv", index=False)
        print("\nPooled over folds (MAE in days, lower is better):")
        for _, r in agg.sort_values("mae").iterrows():
            print(f"  {r['system']:<18} MAE {r['mae']:6.2f}  "
                  f"acc {r['accuracy']:.3f}")

    if acc_["router"]:
        rt = pd.concat(acc_["router"], ignore_index=True)
        ragg = rt.groupby("router", as_index=False).agg(
            train_acc=("router_train_acc", "mean"),
            majority=("majority_train_acc", "mean"),
            test_acc=("route_acc_vs_test_winner", "mean"),
            vs_centroid=("agree_with_centroid", "mean"))
        ragg.to_csv(out / "router_summary.csv", index=False)
        print("\nRouters (mean over folds; a router at or below `majority` "
              "learned nothing):")
        for _, r in ragg.iterrows():
            print(f"  {r['router']:<16} train {r['train_acc']:.3f} "
                  f"(majority {r['majority']:.3f})  "
                  f"test-vs-oracle-winner {r['test_acc']:.3f}  "
                  f"agrees with centroid {r['vs_centroid']:.3f}")

    live = sm.loc[~sm["skipped"], "n_heads_live_test"] if len(sm) else []
    print(f"\nheads requested: {a.heads}")
    if len(live):
        print(f"heads that actually win a test row: "
              f"{live.mean():.2f} mean over folds (min {live.min()}, "
              f"max {live.max()})")
    (out / "config.json").write_text(json.dumps(
        {**vars(a), "fold_val_idx": [f.tolist() for f in folds],
         "n": int(len(y_days))}, indent=2, default=str))
    print(f"\nwrote {out}  ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
