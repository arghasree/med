#!/usr/bin/env python
"""Three heads on a frozen trunk, routed by a preterm-only VAE classifier.

This script submits nothing and runs nothing on import. Write it, read it,
then run it yourself.

The construction
----------------
Per fold: fit the mlp_8x2 base model on the CLASS-BALANCED loss (default
--base-loss balanced: preterm rows weigh n_term / n_preterm of the fold's
training rows, term rows 1, so each class carries half the loss; epoch
selection on the same loss on inner-val -- as base_head_router.py) and
freeze its trunk z(.). Its readout (w0, b0) is the anchor of 3 heads:

    head k    p_k(x) = z(x) . (w0 + dw_k) + b0 + db_k       k = 0, 1, 2

    head 0    the base model. dw_0, db_0 start at zero, so at epoch 0 head 0
              IS the original model -- but unlike base_head_router.py it is
              TRAINABLE here.
    head 1,2  trained on the training rows the ORIGINAL model gets wrong
              (prediction and truth on opposite sides of tau, fixed once,
              before any head moves). dw_1, dw_2 start at zero plus
              --init-noise, so the two can separate.

The heads are fit together, one loss, trunk frozen:

    hard row  (original model wrong):  winner-take-all over heads 0, 1, 2
              (|error| of the nearest head, --wta-eps leaked to all three)
    easy row  (original model right):  |error| of head 0 only
              (--head0-rows all, the default; --head0-rows hard drops these
              rows, and head 0 then sees only the WTA competition)

so heads 1 and 2 only ever learn from what the original model gets wrong,
and head 0 keeps the rows it already gets right while competing for the
rest. Epoch selection: lowest value of that same loss on the training rows
(as base_head_router.py; inner-val has 1-3 hard rows per fold).

The router
----------
A small VAE (--vae-hidden, --vae-latent) on the scaled input features,
trained ONLY on the fold's PRETERM TRAINING rows (ELBO, beta = --vae-beta;
checkpoint on the inner-val preterm rows' ELBO). Then a classifier is
attached to it and trained on ALL training rows, label 0 = preterm, 1 = term,
class-balanced BCE; its features are the encoder mean mu(x) plus (default,
--clf-features latent+recon) the reconstruction error and the KL of x under
the preterm-only VAE -- a term row should be a poor fit for a model of
preterm rows. The encoder is frozen unless --vae-finetune. Checkpoint on
inner-val balanced BCE.

At test time:  p(term | x) < --router-threshold   ->  head 0
               otherwise                          ->  head 1 or 2, uniformly
                                                      at random
(--flip-routing swaps the two branches.) The random choice is drawn
--n-draws times per fold; draw 0 is the reported system and the spread
over draws goes to draws.csv.

Reference systems on the same test rows
---------------------------------------
  base               the original model (frozen readout before head training)
  head0/head1/head2  each head for every row
  heads_avg          mean of the three heads
  random3            a uniformly random head for every row
  vae_router         THE SYSTEM: VAE classifier + random head 1/2
  vae_router_avg12   VAE classifier, term branch = mean of heads 1 and 2
  vae_router_best12  VAE classifier, term branch = the better of heads 1, 2
                     (oracle inside the branch: removes the coin flip)
  trueclass_router   the TRUE label instead of the VAE (perfect classifier),
                     term branch random 1/2
  trueclass_best12   true label + best of 1/2
  oracle             best of the 3 heads per row
  global_median      median training GA

Outputs (in --out)
------------------
  systems.csv / systems_summary.csv / systems_pooled.csv
  rows.csv            per fold, split, row: truth, original-model wrong flag,
                      training assignment, all heads' predictions, oracle
                      head, VAE mu / recon / KL / p(term), routed head
  head_traffic.csv    per fold, stage, head: rows (preterm / term). Stages:
                      train_assign (who trained on what: easy rows -> head 0,
                      hard rows -> final WTA winner), train_oracle,
                      train_vae, val_*, test_oracle, test_vae,
                      test_trueclass
  head_dynamics.csv   per fold, epoch, head: hard rows won (preterm / term),
                      mean prediction, MAE on won rows; head 0's MAE on the
                      easy rows
  head_stats.csv      per fold, split, head: MAE all / preterm / term, bias,
                      |dw|, db, offset from the original model
  vae_dynamics.csv    per fold, stage (vae / clf), epoch: losses
  router_metrics.csv  per fold, split: VAE classifier accuracy, preterm
                      recall, term recall, balanced accuracy, AUC
  draws.csv           per fold, draw: MAE of vae_router / trueclass_router
  fold_summary.csv, config.json

  python vae_router_heads.py --folds-from results/auc/config.json \\
      --out results/vae_router_heads
  python plots_vae_router_heads.py --dir results/vae_router_heads
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from data_preprocess import (load_raw, make_preterm_label, _apply_features,
                             _apply_target, TARGET_COLUMN, DEFAULT_DATA_DIR)
from train import set_seed
from preterm_loss import (PRETERM_TAU_DAYS, ab_from_ratio, q_from_ratio,
                          make_objective)
from pca_latent import fit_model
from cv_weighted import subgroup_scores
from disagree_heads import (Heads, load_folds, target_affine, to_days,
                            wrong_mask, split_model, wta_weights, mae)

SPLITS = ("train", "val", "test")
H = 3                                   # heads 0, 1, 2


# --------------------------------------------------------------- heads --
def train_heads(Z, y_days, hard, w0, b0, scalers, a, device, seed):
    """Heads 0-2 on frozen trunk activations Z of every training row.
    hard rows: WTA over the 3 heads; easy rows: head 0 only (or dropped
    under --head0-rows hard). Returns the heads at the best epoch, the
    dynamics rows and that epoch."""
    lo, span = target_affine(scalers)
    yt = torch.tensor(_apply_target(y_days, scalers, True),
                      dtype=torch.float32, device=device)
    pt = np.asarray(y_days) < a.tau
    hard = np.asarray(hard, bool)
    use = hard | (a.head0_rows == "all")
    Zu, yu, hu, ptu = Z[torch.as_tensor(use, device=device)], yt[use], \
        hard[use], pt[use]
    hm = torch.as_tensor(hu, device=device).unsqueeze(1)
    only0 = torch.zeros(len(yu), H, device=device)
    only0[:, 0] = 1.0

    set_seed(seed)
    heads = Heads(w0, b0, H, device, train_bias=(a.delta == "both"),
                  hidden=a.head_hidden)
    with torch.no_grad():                       # break the 1 <-> 2 symmetry
        heads.dw[1:] += a.init_noise * torch.randn_like(heads.dw[1:])
    opt = torch.optim.Adam([{"params": heads.params(), "lr": a.head_lr,
                             "weight_decay": a.delta_l2}])

    def objective(P):
        E = (P - yu.unsqueeze(1)).abs()
        W = torch.where(hm, wta_weights(E, a.wta_eps), only0).detach()
        return (W * E).sum(dim=1).mean(), E

    dyn, best = [], {"loss": np.inf, "state": heads.state(), "epoch": 0}
    for epoch in range(0, a.head_epochs + 1):
        if epoch > 0:
            loss, _ = objective(heads(Zu))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            P = heads(Zu)
            cur, E = objective(P)
            cur = float(cur.item())
            win = E.argmin(dim=1).cpu().numpy()
            Pd = to_days(P.cpu().numpy(), lo, span)
            yd = np.asarray(y_days)[use]
            for h in range(H):
                m = (win == h) & hu
                dyn.append({"epoch": epoch, "head": h,
                            "n_win_hard": int(m.sum()),
                            "n_win_hard_preterm": int((m & ptu).sum()),
                            "n_win_hard_term": int((m & ~ptu).sum()),
                            "mean_pred_days": float(Pd[:, h].mean()),
                            "mae_on_won_days": mae(Pd[m, h], yd[m])
                            if m.any() else float("nan"),
                            "mae_easy_days": mae(Pd[~hu, h], yd[~hu])
                            if (~hu).any() else float("nan"),
                            "loss": cur})
            if cur < best["loss"]:
                best = {"loss": cur, "epoch": epoch, "state": heads.state()}

    heads.load(best["state"])
    return heads, dyn, best["epoch"]


# ----------------------------------------------------------------- VAE --
class VAE(nn.Module):
    def __init__(self, d, hidden, latent):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 2 * latent))
        self.dec = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(),
                                 nn.Linear(hidden, d))

    def encode(self, x):
        mu, logvar = self.enc(x).chunk(2, dim=1)
        return mu, logvar.clamp(-8, 8)

    def stats(self, x):
        """Per row: mu, recon error of the mean code, KL to N(0, I)."""
        mu, lv = self.encode(x)
        rec = ((self.dec(mu) - x) ** 2).sum(1)
        kl = 0.5 * (mu ** 2 + lv.exp() - 1 - lv).sum(1)
        return mu, rec, kl

    def elbo_loss(self, x, beta):
        mu, lv = self.encode(x)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        rec = ((self.dec(z) - x) ** 2).sum(1)
        kl = 0.5 * (mu ** 2 + lv.exp() - 1 - lv).sum(1)
        return (rec + beta * kl).mean()


class VAEClassifier(nn.Module):
    """Classifier on top of the VAE: features of x under the preterm-only
    VAE -> p(term). Feature standardisation is fixed from the training rows
    at construction."""

    def __init__(self, vae, x_train, kind, hidden):
        super().__init__()
        self.vae, self.kind = vae, kind
        with torch.no_grad():
            f = self.raw(x_train)
        self.register_buffer("m", f.mean(0))
        self.register_buffer("s", f.std(0).clamp_min(1e-6))
        d = f.shape[1]
        self.head = (nn.Linear(d, 1) if hidden == 0 else
                     nn.Sequential(nn.Linear(d, hidden), nn.ReLU(),
                                   nn.Linear(hidden, 1)))

    def raw(self, x):
        mu, rec, kl = self.vae.stats(x)
        if self.kind == "latent":
            return mu
        return torch.cat([mu, torch.log1p(rec).unsqueeze(1),
                          torch.log1p(kl).unsqueeze(1)], 1)

    def forward(self, x):                       # logit of p(term)
        return self.head((self.raw(x) - self.m) / self.s).squeeze(1)


def train_vae(x_tr, x_va, a, device, seed):
    """ELBO on the preterm training rows; keep the best inner-val epoch."""
    set_seed(seed)
    vae = VAE(x_tr.shape[1], a.vae_hidden, a.vae_latent).to(device)
    opt = torch.optim.Adam(vae.parameters(), lr=a.vae_lr,
                           weight_decay=a.vae_l2)
    best = {"loss": np.inf, "epoch": 0,
            "state": {k: v.clone() for k, v in vae.state_dict().items()}}
    dyn = []
    for epoch in range(1, a.vae_epochs + 1):
        vae.train()
        loss = vae.elbo_loss(x_tr, a.vae_beta)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        vae.eval()
        with torch.no_grad():
            _, rec, kl = vae.stats(x_va if len(x_va) else x_tr)
            v = float((rec + a.vae_beta * kl).mean().item())
        dyn.append({"stage": "vae", "epoch": epoch,
                    "train_loss": float(loss.item()), "val_loss": v})
        if v < best["loss"]:
            best = {"loss": v, "epoch": epoch,
                    "state": {k: t.clone() for k, t in
                              vae.state_dict().items()}}
    vae.load_state_dict(best["state"])
    vae.eval()
    return vae, dyn, best["epoch"]


def train_classifier(vae, x_tr, t_tr, x_va, t_va, a, device, seed):
    """BCE on all training rows, label 1 = term; each class weighs half."""
    set_seed(seed)
    clf = VAEClassifier(vae, x_tr, a.clf_features, a.clf_hidden).to(device)
    for p in clf.vae.parameters():
        p.requires_grad_(False)
    params = list(clf.head.parameters())
    if a.vae_finetune:
        for p in clf.vae.enc.parameters():
            p.requires_grad_(True)
        params += list(clf.vae.enc.parameters())
    opt = torch.optim.Adam(params, lr=a.clf_lr, weight_decay=a.clf_l2)

    def wbce(logit, t):
        n1 = t.sum().clamp_min(1); n0 = (1 - t).sum().clamp_min(1)
        w = torch.where(t > 0.5, 0.5 / n1, 0.5 / n0)
        return (w * F.binary_cross_entropy_with_logits(
            logit, t, reduction="none")).sum()

    best = {"loss": np.inf, "epoch": 0,
            "state": {k: v.clone() for k, v in clf.state_dict().items()}}
    dyn = []
    for epoch in range(1, a.clf_epochs + 1):
        clf.train()
        loss = wbce(clf(x_tr), t_tr)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        clf.eval()
        with torch.no_grad():
            v = float(wbce(clf(x_va), t_va).item()) if len(x_va) else \
                float(loss.item())
        dyn.append({"stage": "clf", "epoch": epoch,
                    "train_loss": float(loss.item()), "val_loss": v})
        if v < best["loss"]:
            best = {"loss": v, "epoch": epoch,
                    "state": {k: t.clone() for k, t in
                              clf.state_dict().items()}}
    clf.load_state_dict(best["state"])
    clf.eval()
    return clf, dyn, best["epoch"]


def classifier_metrics(p_term, is_pt, thr):
    pred_pt = p_term < thr
    is_pt = np.asarray(is_pt, bool)
    rp = float((pred_pt & is_pt).sum() / max(is_pt.sum(), 1))
    rt = float((~pred_pt & ~is_pt).sum() / max((~is_pt).sum(), 1))
    try:
        auc = float(roc_auc_score(~is_pt, p_term))
    except ValueError:
        auc = float("nan")
    return {"n": int(len(is_pt)), "accuracy": float(np.mean(pred_pt == is_pt)),
            "preterm_recall": rp, "term_recall": rt,
            "balanced_accuracy": 0.5 * (rp + rt), "auc": auc,
            "n_routed_preterm": int(pred_pt.sum()),
            "tp": int((pred_pt & is_pt).sum()),
            "fn": int((~pred_pt & is_pt).sum()),
            "tn": int((~pred_pt & ~is_pt).sum()),
            "fp": int((pred_pt & ~is_pt).sum())}


# ------------------------------------------------------------- helpers --
def traffic(fold, stage, sel, is_pt):
    sel = np.asarray(sel, int); is_pt = np.asarray(is_pt, bool)
    return [{"fold": fold, "stage": stage, "head": h,
             "n_preterm": int(((sel == h) & is_pt).sum()),
             "n_term": int(((sel == h) & ~is_pt).sum()),
             "n": int((sel == h).sum())} for h in range(H)]


def route(to_head0, rng, flip=False):
    """head 0 where to_head0, else a uniformly random head 1 / 2."""
    to_head0 = np.asarray(to_head0, bool)
    if flip:
        to_head0 = ~to_head0
    return np.where(to_head0, 0, rng.integers(1, 3, size=len(to_head0)))


def branch_best12(to_head0, L, flip=False):
    to_head0 = np.asarray(to_head0, bool)
    if flip:
        to_head0 = ~to_head0
    return np.where(to_head0, 0, 1 + L[:, 1:].argmin(1))


# ------------------------------------------------------------ one fold --
def run_fold(k, tr_outer, te, X, y_days, is_preterm, cfg, a, device):
    tr, iv = train_test_split(tr_outer, test_size=a.inner_val,
                              random_state=cfg["seed"],
                              stratify=is_preterm[tr_outer])
    if a.base_loss == "weighted":
        omega = a.base_omega
        model, scalers, _ = fit_model(
            X, y_days, tr, iv, cfg, device,
            objective=make_objective(*ab_from_ratio(a.base_ratio)),
            tau=a.tau, om=float(omega), s=a.base_softness)
    elif a.base_loss == "balanced":
        n_pt = int(is_preterm[tr].sum())
        omega = a.base_omega if a.base_omega is not None else \
            (len(tr) - n_pt) / max(n_pt, 1)
        model, scalers, _ = fit_model(X, y_days, tr, iv, cfg, device,
                                      objective=make_objective(1.0, 1.0),
                                      tau=a.tau, om=float(omega), s=0.0)
    else:
        omega = 1.0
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
        Z = {s: trunk0(v) for s, v in Xt.items()}
        base = {s: to_days(model(v).reshape(-1).cpu().numpy(), lo, span)
                for s, v in Xt.items()}
    y = {s: y_days[i] for s, i in idx.items()}
    pt = {s: y[s] < a.tau for s in SPLITS}
    hard = {s: wrong_mask(base[s], y[s], a.tau) for s in SPLITS}
    rows_ = np.arange(len(te))
    out = {k_: [] for k_ in ("rows", "traffic", "head_dyn", "head_stats",
                             "vae_dyn", "router", "draws")}

    # ---- heads 0, 1, 2: WTA on the hard rows, head 0 also on the easy ones
    heads, dyn, best_ep = train_heads(Z["train"], y["train"], hard["train"],
                                      w0, b0, scalers, a, device, cfg["seed"])
    for r in dyn:
        r["fold"] = k
    out["head_dyn"] = dyn
    with torch.no_grad():
        Pd = {s: to_days(heads(Z[s]).cpu().numpy(), lo, span) for s in SPLITS}
    L = {s: np.abs(Pd[s] - y[s][:, None]) for s in SPLITS}
    win = {s: L[s].argmin(1) for s in SPLITS}

    # who trained on what: easy rows -> head 0, hard rows -> final winner
    assign = np.where(hard["train"], win["train"], 0)
    if a.head0_rows == "hard":
        assign = np.where(hard["train"], win["train"], -1)
    tr_used = assign >= 0
    out["traffic"] += traffic(k, "train_assign", assign[tr_used],
                              pt["train"][tr_used])
    out["traffic"] += traffic(k, "train_assign_hard", win["train"][hard["train"]],
                              pt["train"][hard["train"]])

    dw = heads.dw.detach().cpu().numpy()
    db = heads.db.detach().cpu().numpy()
    for s in SPLITS:
        for h in range(H):
            sc = subgroup_scores(y[s], Pd[s][:, h], a.tau)
            out["head_stats"].append({
                "fold": k, "split": s, "head": h,
                "pred_mean_days": float(Pd[s][:, h].mean()),
                "pred_sd_days": float(Pd[s][:, h].std(ddof=1)),
                "mae": sc["mae"], "mae_preterm": sc["mae_preterm"],
                "mae_term": sc["mae_term"], "bias": sc["bias"],
                "sensitivity": sc["sensitivity"],
                "specificity": sc["specificity"],
                "mae_on_base_wrong": mae(Pd[s][hard[s], h], y[s][hard[s]])
                if hard[s].any() else float("nan"),
                "mae_on_base_right": mae(Pd[s][~hard[s], h], y[s][~hard[s]])
                if (~hard[s]).any() else float("nan"),
                "n_oracle_won": int((win[s] == h).sum()),
                "mean_offset_vs_base_days": float((Pd[s][:, h] - base[s]).mean()),
                "dw_norm": float(np.linalg.norm(dw[h])),
                "db_days": float(db[h] * span)})

    # ---- the VAE router: preterm training rows only, then the classifier
    x_pt_tr = Xt["train"][torch.as_tensor(pt["train"], device=device)]
    x_pt_va = Xt["val"][torch.as_tensor(pt["val"], device=device)]
    vae, vdyn, vae_ep = train_vae(x_pt_tr, x_pt_va, a, device,
                                  cfg["seed"] + 17)
    t = {s: torch.tensor((~pt[s]).astype(np.float32), device=device)
         for s in SPLITS}
    clf, cdyn, clf_ep = train_classifier(vae, Xt["train"], t["train"],
                                         Xt["val"], t["val"], a, device,
                                         cfg["seed"] + 23)
    for r in vdyn + cdyn:
        r["fold"] = k
    out["vae_dyn"] = vdyn + cdyn
    with torch.no_grad():
        vs_ = {s: clf.vae.stats(Xt[s]) for s in SPLITS}
        p_term = {s: torch.sigmoid(clf(Xt[s])).cpu().numpy() for s in SPLITS}
    vae_pt = {s: p_term[s] < a.router_threshold for s in SPLITS}
    for s in SPLITS:
        out["router"].append({"fold": k, "split": s,
                              **classifier_metrics(p_term[s], pt[s],
                                                   a.router_threshold)})

    # ---- routing. draw 0 is the system; draws 1.. give the coin's spread
    rng = np.random.default_rng(cfg["seed"] + 1000 * k)
    sel = {s: {} for s in SPLITS}
    for s in SPLITS:
        sel[s]["vae"] = route(vae_pt[s], rng, a.flip_routing)
        sel[s]["trueclass"] = route(pt[s], rng, a.flip_routing)
        sel[s]["vae_best12"] = branch_best12(vae_pt[s], L[s], a.flip_routing)
        sel[s]["trueclass_best12"] = branch_best12(pt[s], L[s],
                                                   a.flip_routing)
    for d in range(a.n_draws):
        rv = route(vae_pt["test"], rng, a.flip_routing) if d else \
            sel["test"]["vae"]
        rt = route(pt["test"], rng, a.flip_routing) if d else \
            sel["test"]["trueclass"]
        for nm, r in (("vae_router", rv), ("trueclass_router", rt)):
            sc = subgroup_scores(y["test"], Pd["test"][rows_, r], a.tau)
            out["draws"].append({"fold": k, "draw": d, "system": nm,
                                 "mae": sc["mae"],
                                 "mae_preterm": sc["mae_preterm"],
                                 "mae_term": sc["mae_term"]})

    for s in ("train", "val", "test"):
        out["traffic"] += traffic(k, f"{s}_oracle", win[s], pt[s])
        out["traffic"] += traffic(k, f"{s}_vae", sel[s]["vae"], pt[s])
        out["traffic"] += traffic(k, f"{s}_trueclass", sel[s]["trueclass"],
                                  pt[s])

    # ---- systems on the test rows
    to0 = vae_pt["test"] if not a.flip_routing else ~vae_pt["test"]
    avg12 = Pd["test"][:, 1:].mean(1)
    systems = {
        "base": base["test"],
        "head0": Pd["test"][:, 0], "head1": Pd["test"][:, 1],
        "head2": Pd["test"][:, 2],
        "heads_avg": Pd["test"].mean(1),
        "random3": Pd["test"][rows_, rng.integers(0, 3, size=len(te))],
        "vae_router": Pd["test"][rows_, sel["test"]["vae"]],
        "vae_router_avg12": np.where(to0, Pd["test"][:, 0], avg12),
        "vae_router_best12": Pd["test"][rows_, sel["test"]["vae_best12"]],
        "trueclass_router": Pd["test"][rows_, sel["test"]["trueclass"]],
        "trueclass_best12": Pd["test"][rows_,
                                       sel["test"]["trueclass_best12"]],
        "oracle": Pd["test"][rows_, win["test"]],
        "global_median": np.full(len(te), float(np.median(y["train"]))),
    }
    out["systems"] = [{"fold": k, "system": nm, "n_test": len(te),
                       **subgroup_scores(y["test"], p, a.tau)}
                      for nm, p in systems.items()]
    for r in out["systems"]:
        r["accuracy"] = (r["tp"] + r["tn"]) / r["n_test"]
    out["test"] = (y["test"], systems)

    # ---- one row per (split, subject)
    for s in SPLITS:
        mu, rec, kl = (v.cpu().numpy() for v in vs_[s])
        tb = pd.DataFrame({"fold": k, "split": s, "row_idx": idx[s],
                           "y_true_days": y[s], "is_preterm": pt[s],
                           "base_wrong": hard[s],
                           "train_assign": assign if s == "train" else -1,
                           "pred_base_days": base[s],
                           "oracle_head": win[s],
                           "vae_p_term": p_term[s],
                           "vae_routes_preterm": vae_pt[s],
                           "vae_recon": rec, "vae_kl": kl})
        for j in range(mu.shape[1]):
            tb[f"vae_mu{j}"] = mu[:, j]
        for h in range(H):
            tb[f"pred_h{h}_days"] = Pd[s][:, h]
        for nm, r in sel[s].items():
            tb[f"sel_{nm}"] = r
        out["rows"].append(tb)

    summary = {"fold": k, "n_train": len(tr), "n_val": len(iv),
               "n_test": len(te), "base_omega": float(omega),
               "n_train_preterm": int(pt["train"].sum()),
               "n_hard_train": int(hard["train"].sum()),
               "n_hard_train_preterm": int((hard["train"] & pt["train"]).sum()),
               "n_hard_train_term": int((hard["train"] & ~pt["train"]).sum()),
               "n_hard_test": int(hard["test"].sum()),
               "head_best_epoch": best_ep, "vae_best_epoch": vae_ep,
               "clf_best_epoch": clf_ep,
               "head0_drift_test_mean_abs_days": float(
                   np.abs(Pd["test"][:, 0] - base["test"]).mean()),
               "n_heads_live_train": int(len(np.unique(win["train"]))),
               "n_heads_live_test": int(len(np.unique(win["test"])))}
    return out, summary


# ----------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", default="results/vae_router_heads")
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--tau", type=float, default=PRETERM_TAU_DAYS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--folds-from", default=None)
    ap.add_argument("--folds-key", default="main")
    # base model (identical to base_head_router.py)
    ap.add_argument("--base-loss", default="balanced",
                    choices=["weighted", "balanced", "mae"],
                    help="'balanced' = class-balanced MAE (preterm rows "
                         "weigh n_term / n_preterm, --base-omega to pin it); "
                         "'weighted' = the preterm_loss cell; 'mae' = plain")
    ap.add_argument("--base-omega", type=float, default=None)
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
    ap.add_argument("--head0-rows", default="all", choices=["all", "hard"],
                    help="'all' = head 0 also fits the rows the original "
                         "model gets right; 'hard' = only the WTA rows")
    ap.add_argument("--delta", default="both", choices=["both", "weight"])
    ap.add_argument("--head-hidden", type=int, default=0)
    ap.add_argument("--head-lr", type=float, default=1e-2)
    ap.add_argument("--delta-l2", type=float, default=0.0)
    ap.add_argument("--head-epochs", type=int, default=500)
    ap.add_argument("--wta-eps", type=float, default=0.05)
    ap.add_argument("--init-noise", type=float, default=1e-2,
                    help="sd of the N(0, sd) added to dw of heads 1, 2 at "
                         "init (scaled units); 0 = exact copies of the base")
    # VAE router
    ap.add_argument("--vae-hidden", type=int, default=16)
    ap.add_argument("--vae-latent", type=int, default=2)
    ap.add_argument("--vae-beta", type=float, default=1.0)
    ap.add_argument("--vae-lr", type=float, default=1e-3)
    ap.add_argument("--vae-l2", type=float, default=1e-4)
    ap.add_argument("--vae-epochs", type=int, default=2000)
    ap.add_argument("--clf-features", default="latent+recon",
                    choices=["latent", "latent+recon"])
    ap.add_argument("--clf-hidden", type=int, default=8,
                    help="0 = logistic regression on the VAE features")
    ap.add_argument("--clf-lr", type=float, default=1e-2)
    ap.add_argument("--clf-l2", type=float, default=1e-3)
    ap.add_argument("--clf-epochs", type=int, default=1000)
    ap.add_argument("--vae-finetune", action="store_true",
                    help="train the encoder with the classifier (default: "
                         "frozen, so the latent stays the preterm-only one)")
    ap.add_argument("--router-threshold", type=float, default=0.5,
                    help="p(term) below this -> head 0")
    ap.add_argument("--flip-routing", action="store_true",
                    help="VAE-term -> head 0, VAE-preterm -> head 1/2")
    ap.add_argument("--n-draws", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.base_loss == "weighted" and a.base_omega is None:
        a.base_omega = 1.5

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
    cell = ""
    if a.base_loss == "weighted":
        aa, bb = ab_from_ratio(a.base_ratio)
        cell = (f" (omega={a.base_omega:g}, R={a.base_ratio:g}: a={aa:g}, "
                f"b={bb:g}, q={q_from_ratio(a.base_ratio):.2f}, "
                f"s={a.base_softness:g} d)")
    print(f"base: mlp_{a.width}x{a.depth}, loss {a.base_loss}{cell}  |  "
          f"heads 0-2 trainable on the frozen trunk, WTA on the misclassified "
          f"rows, head 0 also on the {'easy rows' if a.head0_rows == 'all' else 'WTA rows only'}"
          f", wta_eps={a.wta_eps:g}, init_noise={a.init_noise:g}")
    print(f"router: VAE {a.vae_hidden}->{a.vae_latent} on preterm training "
          f"rows (beta={a.vae_beta:g}), classifier on {a.clf_features} "
          f"(hidden {a.clf_hidden}, encoder "
          f"{'fine-tuned' if a.vae_finetune else 'frozen'}), p(term) < "
          f"{a.router_threshold:g} -> head "
          f"{'1/2' if a.flip_routing else '0'}\n", flush=True)

    names = {"systems": "systems", "rows": "rows", "traffic": "head_traffic",
             "head_dyn": "head_dynamics", "head_stats": "head_stats",
             "vae_dyn": "vae_dynamics", "router": "router_metrics",
             "draws": "draws"}
    acc_ = {key: [] for key in names}
    summaries, pooled_y, pooled_p = [], [], {}
    t0 = time.perf_counter()
    for k, te in enumerate(folds):
        tr_outer = np.setdiff1d(np.arange(len(y_days)), te)
        res, summ = run_fold(k, tr_outer, te, X, y_days, is_preterm, cfg, a,
                             device)
        summaries.append(summ)
        for key in names:
            v = res[key]
            if key == "rows":
                acc_[key] += v
            elif v:
                acc_[key].append(pd.DataFrame(v))
        yt, sy = res["test"]
        pooled_y.append(yt)
        for nm, p in sy.items():
            pooled_p.setdefault(nm, []).append(p)
        s = {r["system"]: r for r in res["systems"]}
        rm = [r for r in res["router"] if r["split"] == "test"][0]
        print(f"fold {k}: {summ['n_hard_train']:>2} hard rows "
              f"({summ['n_hard_train_preterm']} preterm + "
              f"{summ['n_hard_train_term']} term)  |  base "
              f"{s['base']['mae']:.1f}  head0 {s['head0']['mae']:.1f}  "
              f"vae_router {s['vae_router']['mae']:.1f}  trueclass "
              f"{s['trueclass_router']['mae']:.1f}  oracle "
              f"{s['oracle']['mae']:.1f}  |  VAE clf test bal-acc "
              f"{rm['balanced_accuracy']:.2f} auc {rm['auc']:.2f}", flush=True)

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

    yp = np.concatenate(pooled_y)
    pooled = pd.DataFrame([{"system": nm, "n_test": len(yp),
                            **subgroup_scores(yp, np.concatenate(p), a.tau)}
                           for nm, p in pooled_p.items()])
    pooled["accuracy"] = (pooled["tp"] + pooled["tn"]) / pooled["n_test"]
    pooled = pooled.sort_values("mae")
    pooled.to_csv(out / "systems_pooled.csv", index=False)
    print(f"\nPooled test rows ({len(yp)}: {int((yp < a.tau).sum())} "
          f"preterm, {int((yp >= a.tau).sum())} term), MAE in days:")
    print(f"  {'system':<20} {'all':>6} {'preterm':>8} {'term':>6} "
          f"{'bias':>6} {'sens':>6} {'spec':>6}")
    for _, r in pooled.iterrows():
        print(f"  {r['system']:<20} {r['mae']:6.2f} {r['mae_preterm']:8.2f}"
              f" {r['mae_term']:6.2f} {r['bias']:6.1f} "
              f"{r['sensitivity']:6.2f} {r['specificity']:6.2f}")

    tf = dfs["traffic"].groupby(["stage", "head"], as_index=False)[
        ["n_preterm", "n_term", "n"]].sum()
    print("\nRows each head receives, summed over folds (preterm+term):")
    for st in ("train_assign", "train_assign_hard", "train_oracle",
               "train_vae", "test_oracle", "test_vae", "test_trueclass"):
        g = tf[tf["stage"] == st].sort_values("head")
        print(f"  {st:<18} " + "  ".join(
            f"h{int(r['head'])} {int(r['n_preterm']):>3}+{int(r['n_term']):<3}"
            for _, r in g.iterrows()))

    rm = dfs["router"].groupby("split").mean(numeric_only=True)
    print("\nVAE classifier (mean over folds):")
    for s, r in rm.iterrows():
        print(f"  {s:<5}  acc {r['accuracy']:.3f}  preterm recall "
              f"{r['preterm_recall']:.3f}  term recall {r['term_recall']:.3f}"
              f"  bal-acc {r['balanced_accuracy']:.3f}  auc {r['auc']:.3f}")
    dr = dfs["draws"].groupby(["system", "draw"])["mae"].mean().groupby(
        "system").agg(["mean", "std", "min", "max"])
    print("\nCoin flip between heads 1 / 2: fold-mean test MAE over "
          f"{a.n_draws} draws")
    for s, r in dr.iterrows():
        print(f"  {s:<18} {r['mean']:.2f} ± {r['std']:.2f}  "
              f"[{r['min']:.2f}, {r['max']:.2f}]")

    (out / "config.json").write_text(json.dumps(
        {**vars(a), "fold_val_idx": [f.tolist() for f in folds],
         "n": int(len(y_days))}, indent=2, default=str))
    print(f"\nwrote {out}  ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
