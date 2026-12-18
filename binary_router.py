#!/usr/bin/env python
"""Pairwise binary router for dynamic head selection (binary_router.tex).

This script submits nothing and runs nothing on import. Write it, read it,
then run it yourself.

The setup
---------
F is the frozen mlp_8x2 trunk and H_1..H_K are the disagree_heads.py WTA
heads (fit on the base model's misclassified training rows), exactly as in
joint_heads.py, so every number here is on the same base model, the same
heads and the same folds as the logistic routers it is compared against.
F and the heads are FROZEN: z, the head predictions and the per-head losses
are computed once per fold and only the router parameters phi are trained.

The router (Section 1)
----------------------
    p_ij = sigmoid(R_phi(z, yhat_i, yhat_j[, e_i, e_j]))   P(H_i beats H_j | x)

R_phi is an MLP on the concatenation [z, yhat_i, yhat_j, e_i, e_j]; e_k is
a learned nn.Embedding row (--emb-dim). yhat is in the target scaler's units
(what the heads output), z is the trunk's penultimate activation.

Targets (Section 2), from the task loss L_k = |yhat_k - y| in DAYS
    soft   q_ij = sigmoid((L_j - L_i) / T)      T = --temperature, days
    hard   q_ij = 1[L_i < L_j]                  (0.5 on an exact tie)
and in both cases the soft binary cross-entropy on the router logit, averaged
over every pairwise comparison in the minibatch (Algorithm 1).

Pair-order randomisation (Section 4): every unordered pair (i < j) of every
row is presented as (j, i) with probability 0.5, freshly drawn each minibatch,
and the target is built from the PRESENTED order, which is q_ji = 1 - q_ij.
--no-flip turns it off.

Ablation (Section 6), all four fitted in every fold from the same seed:
    A  hard  no embeddings
    B  hard  embeddings
    C  soft  no embeddings
    D  soft  embeddings        <- the proposed router

Test time (Section 5, Algorithm 2)
----------------------------------
Sequential tournament: w = H_1; for j = 2..K, w <- j if p_wj < 0.5. Heads are
ranked per fold by their mean training prediction (H_1 = lowest GA) BEFORE the
router is trained, so embedding e_k and tournament slot k mean the same ranked
head. The router never sees y at test time.

Two diagnostics that are NOT the spec's system, and are labelled as such:
  reverse     the same tournament run in the opposite order (H_K first). A
              router whose pairwise preferences are transitive picks the same
              head either way; the disagreement rate measures order dependence.
  roundrobin  every head's mean symmetrised win probability against all the
              others, 0.5 (p_ij + 1 - p_ji), argmax. Order-free, K(K-1) calls.

References in the same run: base, global_median, the WTA heads' mean, the
best fixed head (lowest training MAE), the logistic routers of
disagree_heads.py (logit_scores, logit_scores_x) and the oracle (head nearest
the truth -- a ceiling, needs y).

Checkpointing
-------------
Each router keeps the epoch with the best inner-validation score:
--select mae (default) = the tournament MAE on the inner-val rows, the
quantity the router exists to lower; --select bce = the hard-label pairwise
BCE, which is smoother but is the training loss of A/B only. The inner-val
split is the one the base model early-stopped on, never the test fold. It is
~15 rows, so the choice is noisy either way.

Outputs (in --out)
------------------
  systems.csv / systems_summary.csv  per fold / pooled test MAE + accuracy
  training_dynamics.csv              per variant, fold, epoch
  router_diagnostics.csv             per variant, fold: pairwise acc, BCE,
                                     antisymmetry, oracle agreement, regret,
                                     order sensitivity, best epoch
  test_predictions.csv               per variant, test row: selections, preds
  test_pairs.csv                     per variant, test row, ORDERED pair:
                                     p_ij, p_ji, L_i, L_j
  references.csv                     per test row: oracle, logistic routers,
                                     best fixed head, per-head losses
  train_losses.csv                   per training row: per-head losses
  embeddings.csv                     the learned e_k (B and D)
  fold_summary.csv, config.json

  python binary_router.py --folds-from results/auc/config.json \
      --out results/binary_router
  python plots_binary_router.py --dirs results/binary_router --theme both
"""
import argparse, json, time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold, train_test_split

from data_preprocess import (load_raw, make_preterm_label, _apply_features,
                             TARGET_COLUMN, DEFAULT_DATA_DIR)
from train import set_seed
from preterm_loss import PRETERM_TAU_DAYS
from pca_latent import fit_model
from disagree_heads import (load_folds, target_affine, to_days, wrong_mask,
                            split_model, train_heads, router_features,
                            logistic_router, mae, acc)

# variant -> (target, head identity embeddings)
VARIANTS = {"A": ("hard", False), "B": ("hard", True),
            "C": ("soft", False), "D": ("soft", True)}


# --------------------------------------------------------------- router --
class PairRouter(nn.Module):
    """R_phi(z, yhat_i, yhat_j[, e_i, e_j]) -> logit of P(H_i beats H_j).
    emb_dim = 0 is the no-identity ablation: i, j are then ignored."""

    def __init__(self, d_z, k, emb_dim, hidden, depth):
        super().__init__()
        self.emb = nn.Embedding(k, emb_dim) if emb_dim > 0 else None
        layers, d = [], d_z + 2 + 2 * emb_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, z, yi, yj, i, j):
        parts = [z, yi.unsqueeze(1), yj.unsqueeze(1)]
        if self.emb is not None:
            parts += [self.emb(i), self.emb(j)]
        return self.net(torch.cat(parts, 1)).squeeze(1)


def pair_target(Li, Lj, kind, temp):
    """q_ij from the losses of the PRESENTED pair, in days. Swapping the
    arguments gives 1 - q_ij for both kinds, which is what makes the random
    reversal of Section 4 consistent."""
    if kind == "soft":
        return torch.sigmoid((Lj - Li) / temp)
    return (Li < Lj).float() + 0.5 * (Li == Lj).float()


def pair_batch(rows, I, J, flip_p):
    """Every unordered pair (I[m], J[m]) of every row in `rows`, each one
    reversed with probability flip_p. Returns (row, i, j), all flat."""
    B, M = len(rows), len(I)
    r = rows.repeat_interleave(M)
    i, j = I.repeat(B), J.repeat(B)
    if flip_p > 0:
        f = torch.rand(len(r), device=r.device) < flip_p
        i, j = torch.where(f, j, i), torch.where(f, i, j)
    return r, i, j


@torch.no_grad()
def pair_matrix(router, Z, P):
    """(n, K, K) numpy, [r, i, j] = p_ij for every ordered pair i != j; the
    diagonal is 0.5. Both orientations are evaluated, so the antisymmetry
    p_ij + p_ji = 1 can be checked rather than assumed."""
    router.eval()
    n, K = P.shape
    ii, jj = torch.meshgrid(torch.arange(K, device=P.device),
                            torch.arange(K, device=P.device), indexing="ij")
    off = ii != jj
    I, J = ii[off], jj[off]
    r = torch.arange(n, device=P.device).repeat_interleave(len(I))
    i, j = I.repeat(n), J.repeat(n)
    M = torch.full((n, K, K), 0.5, device=P.device)
    M[r, i, j] = torch.sigmoid(router(Z[r], P[r, i], P[r, j], i, j))
    return M.cpu().numpy()


def tournament(M, order):
    """Algorithm 2. The current winner w meets each head of `order` in turn
    and is replaced when p_wj < 0.5. Only the (w, j) orientation is queried,
    as in the algorithm."""
    rows = np.arange(M.shape[0])
    w = np.full(M.shape[0], order[0])
    for j in order[1:]:
        w = np.where(M[rows, w, j] < 0.5, j, w)
    return w


def round_robin(M):
    """Diagnostic, not the spec's system: mean symmetrised win probability of
    each head against the others; argmax. Returns (choice, (n, K) scores)."""
    K = M.shape[1]
    S = 0.5 * (M + 1 - M.transpose(0, 2, 1))
    score = (S * ~np.eye(K, dtype=bool)).sum(2) / (K - 1)
    return score.argmax(1), score


def pair_metrics(M, L, temp):
    """Pairwise quality of a router on one split, over all ordered pairs.
    L (n, K) per-head losses in days."""
    K = L.shape[1]
    ii, jj = np.nonzero(~np.eye(K, dtype=bool))
    p = np.clip(M[:, ii, jj], 1e-6, 1 - 1e-6)
    Li, Lj = L[:, ii], L[:, jj]
    qh = (Li < Lj) + 0.5 * (Li == Lj)
    qs = expit((Lj - Li) / temp)
    dec = Li != Lj

    def bce(q):
        return float(-(q * np.log(p) + (1 - q) * np.log(1 - p)).mean())

    return {"pair_acc": float(((p > 0.5) == (Li < Lj))[dec].mean())
            if dec.any() else float("nan"),
            "bce_hard": bce(qh), "bce_soft": bce(qs),
            "antisym": float(np.abs(M[:, ii, jj] + M[:, jj, ii] - 1).mean())}


# -------------------------------------------------------- Algorithm 1 --
def train_router(v, Z, P, Pd, y, a, device, seed):
    """Fit one router variant. Z, P are dicts of frozen tensors (trunk output,
    ranked head predictions in scaled units), Pd the same predictions in days,
    y the targets in days. Returns the router at its checkpoint, the dynamics
    rows and the chosen epoch."""
    kind, use_emb = VARIANTS[v]
    K = P["train"].shape[1]
    L = {s: torch.tensor(np.abs(Pd[s] - y[s][:, None]), dtype=torch.float32,
                         device=device) for s in Pd}
    Lnp = {s: np.abs(Pd[s] - y[s][:, None]) for s in Pd}

    set_seed(seed)                       # same init stream for every variant
    router = PairRouter(Z["train"].shape[1], K, a.emb_dim if use_emb else 0,
                        a.router_hidden, a.router_depth).to(device)
    opt = torch.optim.Adam(router.parameters(), lr=a.router_lr,
                           weight_decay=a.router_l2)
    iu = torch.triu_indices(K, K, offset=1, device=device)
    flip = 0.0 if a.no_flip else 0.5
    n = Z["train"].shape[0]
    key = "tournament_mae" if a.select == "mae" else "bce_hard"

    dyn, best = [], {"score": np.inf, "epoch": 0,
                     "state": deepcopy(router.state_dict())}
    for epoch in range(1, a.router_epochs + 1):
        router.train()
        perm = torch.randperm(n, device=device)
        tot, cnt = 0.0, 0
        for s in range(0, n, a.router_batch):
            r, i, j = pair_batch(perm[s:s + a.router_batch], iu[0], iu[1],
                                 flip)
            logit = router(Z["train"][r], P["train"][r, i], P["train"][r, j],
                           i, j)
            q = pair_target(L["train"][r, i], L["train"][r, j], kind,
                            a.temperature)
            loss = Fn.binary_cross_entropy_with_logits(logit, q)  # mean = L_R
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.detach().item() * len(r)
            cnt += len(r)

        row = {"variant": v, "epoch": epoch, "train_loss": tot / cnt}
        for split in ("train", "val"):
            M = pair_matrix(router, Z[split], P[split])
            w = tournament(M, list(range(K)))
            row.update({f"{split}_{m}": x for m, x in
                        pair_metrics(M, Lnp[split], a.temperature).items()})
            row[f"{split}_tournament_mae"] = mae(
                Pd[split][np.arange(len(w)), w], y[split])
        dyn.append(row)
        if row[f"val_{key}"] < best["score"]:
            best = {"score": row[f"val_{key}"], "epoch": epoch,
                    "state": deepcopy(router.state_dict())}

    router.load_state_dict(best["state"])
    router.eval()
    return router, dyn, best["epoch"]


# ------------------------------------------------------------ one fold --
def run_fold(k, tr_outer, te, X, y_days, is_preterm, cfg, a, device):
    tr, iv = train_test_split(tr_outer, test_size=a.inner_val,
                              random_state=cfg["seed"],
                              stratify=is_preterm[tr_outer])
    model, scalers, _ = fit_model(X, y_days, tr, iv, cfg, device,
                                  objective=None, tau=a.tau, om=1.0, s=7.0)
    model.eval()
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
        Z = {s: trunk0(v) for s, v in Xt.items()}           # z = F(x)
        base = {s: to_days(model(v).reshape(-1).cpu().numpy(), lo, span)
                for s, v in Xt.items()}
    y = {s: y_days[i] for s, i in idx.items()}
    K = a.heads
    rows_ = np.arange(len(te))
    systems = {"base": base["test"],
               "global_median": np.full(len(te), float(np.median(y["train"])))}
    out = {"dyn": [], "preds": [], "pairs": [], "diag": [], "refs": [],
           "train_losses": [], "emb": []}
    hard = wrong_mask(base["train"], y["train"], a.tau)
    summary = {"fold": k, "n_hard_train": int(hard.sum()), "n_train": len(tr),
               "n_val": len(iv), "n_test": len(te), "routers_trained": False}

    if hard.sum() >= K:
        # ---- the frozen heads H_1..H_K
        hm = torch.as_tensor(hard, device=device)
        heads, _, _, _ = train_heads(Z["train"][hm], y["train"][hard],
                                     Xt["train"][hm], trunk0, w0, b0, scalers,
                                     a, device, cfg["seed"], False)
        with torch.no_grad():
            raw = {s: heads(Z[s]) for s in idx}             # scaled units
        order = np.argsort(to_days(raw["train"].cpu().numpy(), lo, span)
                           .mean(0))                        # H_1 = lowest GA
        o = torch.as_tensor(order, device=device)
        P = {s: v[:, o].contiguous() for s, v in raw.items()}
        Pd = {s: to_days(v.cpu().numpy(), lo, span) for s, v in P.items()}
        L = {s: np.abs(Pd[s] - y[s][:, None]) for s in idx}
        win = {s: L[s].argmin(1) for s in idx}
        summary["routers_trained"] = True

        # ---- references
        best_fixed = int(L["train"].mean(0).argmin())
        systems.update({"wta_heads_avg": Pd["test"].mean(1),
                        "wta_oracle": Pd["test"][rows_, win["test"]],
                        "best_fixed_head": Pd["test"][:, best_fixed]})
        Xs = {s: Xt[s].cpu().numpy() for s in ("train", "test")}
        ref = pd.DataFrame({"fold": k, "row_idx": te,
                            "y_true_days": y["test"],
                            "oracle_head": win["test"],
                            "best_fixed_head": best_fixed})
        for nm, use_x in (("logit_scores", False), ("logit_scores_x", True)):
            r, _ = logistic_router(
                router_features(Pd["train"], Xs["train"], use_x), win["train"],
                router_features(Pd["test"], Xs["test"], use_x), C=a.router_c,
                max_iter=a.router_max_iter, seed=cfg["seed"])
            systems[f"wta_routed_{nm}"] = Pd["test"][rows_, r]
            ref[f"{nm}_head"] = r
        for h in range(K):
            ref[f"L_h{h}_days"] = L["test"][:, h]
            ref[f"pred_h{h}_days"] = Pd["test"][:, h]
        out["refs"].append(ref)
        tl = pd.DataFrame({"fold": k, "row_idx": tr, "y_true_days": y["train"]})
        for h in range(K):
            tl[f"L_h{h}_days"] = L["train"][:, h]
        out["train_losses"].append(tl)

        # ---- the four routers
        for v in a.variants:
            router, d, ep = train_router(
                v, {s: Z[s] for s in ("train", "val")},
                {s: P[s] for s in ("train", "val")},
                {s: Pd[s] for s in ("train", "val")},
                {s: y[s] for s in ("train", "val")}, a, device,
                cfg["seed"] + 31)
            for r in d:
                r["fold"] = k
            out["dyn"] += d

            M = pair_matrix(router, Z["test"], P["test"])
            fwd = tournament(M, list(range(K)))
            rev = tournament(M, list(range(K))[::-1])
            rr, score = round_robin(M)
            lab = f"router_{v}"
            systems[f"{lab}_tournament"] = Pd["test"][rows_, fwd]
            systems[f"{lab}_roundrobin"] = Pd["test"][rows_, rr]
            regret = L["test"][rows_, fwd] - L["test"].min(1)
            pm = pair_metrics(M, L["test"], a.temperature)
            kind, use_emb = VARIANTS[v]
            out["diag"].append({
                "fold": k, "variant": v, "target": kind, "embeddings": use_emb,
                "best_epoch": ep, **{f"test_{m}": x for m, x in pm.items()},
                "top1_acc_vs_oracle": float(np.mean(fwd == win["test"])),
                "majority_rate_test": float(np.bincount(
                    win["test"], minlength=K).max() / len(te)),
                "n_heads_used_test": int(len(np.unique(fwd))),
                "mean_regret_days": float(regret.mean()),
                "order_disagree_reverse": float(np.mean(fwd != rev)),
                "order_disagree_roundrobin": float(np.mean(fwd != rr))})

            tbl = pd.DataFrame({
                "fold": k, "variant": v, "row_idx": te,
                "y_true_days": y["test"], "pred_base_days": base["test"],
                "pred_tournament_days": Pd["test"][rows_, fwd],
                "pred_reverse_days": Pd["test"][rows_, rev],
                "pred_roundrobin_days": Pd["test"][rows_, rr],
                "sel_tournament": fwd, "sel_reverse": rev,
                "sel_roundrobin": rr, "oracle_head": win["test"],
                "regret_days": regret})
            for h in range(K):
                tbl[f"pred_h{h}_days"] = Pd["test"][:, h]
                tbl[f"rr_score_h{h}"] = score[:, h]
            out["preds"].append(tbl)

            ii, jj = np.nonzero(~np.eye(K, dtype=bool))
            out["pairs"].append(pd.DataFrame({
                "fold": k, "variant": v,
                "row_idx": np.repeat(te, len(ii)),
                "y_true_days": np.repeat(y["test"], len(ii)),
                "i": np.tile(ii, len(te)), "j": np.tile(jj, len(te)),
                "p_ij": M[:, ii, jj].reshape(-1),
                "p_ji": M[:, jj, ii].reshape(-1),
                "L_i_days": L["test"][:, ii].reshape(-1),
                "L_j_days": L["test"][:, jj].reshape(-1)}))

            if router.emb is not None:
                E = router.emb.weight.detach().cpu().numpy()
                e = pd.DataFrame(E, columns=[f"e{c}" for c in range(E.shape[1])])
                e.insert(0, "head", np.arange(K))
                e.insert(0, "variant", v)
                e.insert(0, "fold", k)
                out["emb"].append(e)
    else:
        print(f"fold {k}: only {int(hard.sum())} hard training rows < K = {K}"
              f" -- no heads, no routers", flush=True)

    out["systems"] = [{"fold": k, "system": nm, "mae": mae(p, y["test"]),
                       "accuracy": acc(p, y["test"], a.tau),
                       "n_test": len(te)} for nm, p in systems.items()]
    return out, summary


# ----------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", default="results/binary_router")
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--tau", type=float, default=PRETERM_TAU_DAYS,
                    help="preterm threshold in days (NOT the router "
                         "temperature, see --temperature)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--folds-from", default=None)
    ap.add_argument("--folds-key", default="main")
    # base model, identical to disagree_heads.py / joint_heads.py
    ap.add_argument("--inner-val", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--lr-patience", type=int, default=40)
    ap.add_argument("--no-early-stop", action="store_true")
    # heads: WTA pre-training, identical to joint_heads.py
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--delta", default="both", choices=["both", "weight"])
    ap.add_argument("--head-hidden", type=int, default=0,
                    help="0 = affine heads; H > 0 gives every head an extra "
                         "ReLU layer of width H (residual on the affine "
                         "anchor, see disagree_heads.Heads)")
    ap.add_argument("--head-lr", type=float, default=1e-2)
    ap.add_argument("--delta-l2", type=float, default=0.0)
    ap.add_argument("--trunk-lr", type=float, default=1e-3)
    ap.add_argument("--head-epochs", type=int, default=500)
    ap.add_argument("--disagree", type=float, default=0.5)
    ap.add_argument("--disagree-cap", type=float, default=30.0)
    ap.add_argument("--wta-eps", type=float, default=0.05)
    ap.add_argument("--router-c", type=float, default=1.0,
                    help="C of the logistic reference routers")
    ap.add_argument("--router-max-iter", type=int, default=2000)
    # the pairwise router
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS),
                    choices=list(VARIANTS),
                    help="A hard/no-emb, B hard/emb, C soft/no-emb, "
                         "D soft/emb")
    ap.add_argument("--temperature", type=float, default=5.0,
                    help="T of the soft target sigmoid((L_j - L_i) / T), days")
    ap.add_argument("--emb-dim", type=int, default=4)
    ap.add_argument("--router-hidden", type=int, default=32)
    ap.add_argument("--router-depth", type=int, default=2)
    ap.add_argument("--router-lr", type=float, default=1e-3)
    ap.add_argument("--router-l2", type=float, default=1e-4)
    ap.add_argument("--router-epochs", type=int, default=300)
    ap.add_argument("--router-batch", type=int, default=16,
                    help="rows per minibatch; each row gives K(K-1)/2 pairs")
    ap.add_argument("--no-flip", action="store_true",
                    help="never reverse the pair order (Section 4 off)")
    ap.add_argument("--select", default="mae", choices=["mae", "bce"],
                    help="checkpoint on inner-val tournament MAE or "
                         "hard-label pairwise BCE")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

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
    print(f"pairwise router: K={a.heads}, variants {' '.join(a.variants)}, "
          f"T={a.temperature:g} d, emb {a.emb_dim}, MLP {a.router_hidden}x"
          f"{a.router_depth}, flip {not a.no_flip}, select {a.select}, "
          f"head hidden {a.head_hidden}\n",
          flush=True)

    names = {"systems": "systems", "dyn": "training_dynamics",
             "preds": "test_predictions", "pairs": "test_pairs",
             "diag": "router_diagnostics", "refs": "references",
             "train_losses": "train_losses", "emb": "embeddings"}
    acc_ = {key: [] for key in names}
    summaries = []
    t0 = time.perf_counter()
    for k, te in enumerate(folds):
        tr_outer = np.setdiff1d(np.arange(len(y_days)), te)
        res, summ = run_fold(k, tr_outer, te, X, y_days, is_preterm, cfg, a,
                             device)
        summaries.append(summ)
        for key in names:
            if key in ("systems", "dyn", "diag"):
                if res[key]:
                    acc_[key].append(pd.DataFrame(res[key]))
            else:
                acc_[key] += res[key]
        s = {r["system"]: r["mae"] for r in res["systems"]}
        msg = "  ".join(f"{v} {s[f'router_{v}_tournament']:.1f}"
                        for v in a.variants
                        if f"router_{v}_tournament" in s)
        print(f"fold {k}: base {s['base']:.1f}  "
              f"logit_x {s.get('wta_routed_logit_scores_x', np.nan):.1f}  "
              f"oracle {s.get('wta_oracle', np.nan):.1f}  | tournament: {msg}",
              flush=True)

    for key, nm in names.items():
        if acc_[key]:
            pd.concat(acc_[key], ignore_index=True).to_csv(out / f"{nm}.csv",
                                                           index=False)
    pd.DataFrame(summaries).to_csv(out / "fold_summary.csv", index=False)
    agg = (pd.concat(acc_["systems"], ignore_index=True)
           .groupby("system", as_index=False)
           .agg(mae=("mae", "mean"), mae_sd=("mae", "std"),
                accuracy=("accuracy", "mean"), n_folds=("mae", "size")))
    agg.to_csv(out / "systems_summary.csv", index=False)
    print("\nPooled over folds (MAE in days):")
    for _, r in agg.sort_values("mae").iterrows():
        print(f"  {r['system']:<32} MAE {r['mae']:6.2f} ± {r['mae_sd']:5.2f}  "
              f"acc {r['accuracy']:.3f}  ({r['n_folds']} folds)")
    (out / "config.json").write_text(json.dumps(
        {**vars(a), "fold_val_idx": [f.tolist() for f in folds],
         "n": int(len(y_days))}, indent=2, default=str))
    print(f"\nwrote {out}  ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
