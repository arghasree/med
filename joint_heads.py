#!/usr/bin/env python
"""Jointly trained gate + last-layer heads: a mixture of experts on the frozen
mlp_8x2 trunk, against the post-hoc routers of disagree_heads.py.

This script submits nothing and runs nothing on import. Write it, read it,
then run it yourself.

Why
---
disagree_heads.py trains the heads first (winner-take-all on the hard rows)
and only then fits a router -- a logistic regression that names a head from
the head predictions (and optionally x). The router never shapes the heads,
and the heads never adapt to the router. Here they are trained TOGETHER:

    w(x)   = softmax(g(x))                       gate, (n, K)
    p_k(x) = z(x) . (w0 + dw_k) + (b0 + db_k)    heads, as in disagree_heads.py

and one loss is backpropagated into the gate AND the heads (and the trunk
with --trunk trainable). --mix picks how the heads are combined:

  output     | sum_k w_k p_k - y |
             the "w1 h1 + w2 h2 + ..." form. Heads COOPERATE: only the blend
             has to be right, so an individual head need not be.
  expected   sum_k w_k | p_k - y |
             each head is scored on its own. Heads COMPETE for rows and the
             gate is pushed toward the head that is best for the row.
  nll        -log sum_k w_k exp(-|p_k - y| / s)
             Jacobs et al. (1991) mixture likelihood, Laplace experts of
             scale s = --laplace-scale days. Also competitive; softer than
             'expected' about which head owns a row.

In the three rules above the gate weights w decide how each row's gradient
is split over the heads, so a near-uniform gate trains every head on every
row alike. The next two take the gate OUT of the head loss:

  wta        sum_k a_k |p_k - y|, a = wta_weights(|p - y|, --wta-eps): the
             head nearest y owns the row (eps leaked to the rest), exactly as
             in the disagree_heads.py pre-training but on all training rows
  all        (1/K) sum_k |p_k - y|: every row goes to every head equally;
             diversity can only come from the disagreement term, so run it
             with --joint-disagree > 0

and the gate is fitted beside them on the 'nll' mixture likelihood with the
head predictions DETACHED, -log sum_k w_k exp(-|p_k - y| / s). Its gradient
on the logits is w - r, r_k ∝ w_k exp(-|p_k - y| / s) the posterior
responsibility: cross-entropy to a soft target that shares near-ties and
carries the gate's own prior (the EM E-step). s = --laplace-scale; s -> 0 is
cross-entropy to the nearest head. The gate learns the post-hoc router's job
while the heads are still moving, and never moves them. The soft/hard/oracle
scoring and the checkpoint rule are unchanged.

plus two optional terms:

  + beta   * (K * sum_k mean_i(w_ik)^2 - 1)     load balance (0 when uniform)
  - lambda * capped pairwise head disagreement  (disagree_heads.disagreement)

Variants, all on the same base model, same fold, same gate seed
-----------------------------------------------------------------
  wta_*        the disagree_heads.py heads (WTA on the hard rows, frozen trunk)
               routed post hoc by logistic regression -- the incumbent
  gate_only    those same WTA heads FROZEN; only the gate is trained on the
               mixture loss. This is "train the router on w.h" with fixed heads
  joint_warm   start from the WTA heads, then train gate + heads together
  joint_cold   heads start at the base readout + small noise (--cold-init-std,
               to break the symmetry), gate random; gate + heads together

gate_only vs joint_warm isolates the effect of letting the heads move; joint_
warm vs joint_cold isolates the WTA pre-training.

Rows and checkpointing
----------------------
The gate has to route EVERY test row, so every mixture variant is trained on
all the fold's training rows (the WTA heads keep their hard-row training).
Each mixture variant keeps the epoch with the lowest inner-validation MAE of
the soft prediction. The inner-validation split is the one the base model
already early-stopped on; it is never the test fold.

Scoring
-------
Per variant: `_soft` = sum_k w_k p_k (deployable), `_hard` = the top-1 head
(deployable), `_oracle` = the head nearest the true GA (ceiling, needs y).
Heads are REORDERED per fold and variant by their mean training prediction,
so head 0 is always the lowest-GA head; head k still means different
functions in different folds, only its rank is shared.

  python joint_heads.py --folds-from results/auc/config.json --mix output \
      --out results/joint_output
  python plots_joint_heads.py --dirs results/joint_output --theme both
"""
import argparse, json, time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold, train_test_split

from data_preprocess import (load_raw, make_preterm_label, _apply_features,
                             _apply_target, TARGET_COLUMN, DEFAULT_DATA_DIR)
from train import set_seed
from preterm_loss import PRETERM_TAU_DAYS
from pca_latent import fit_model
from disagree_heads import (load_folds, target_affine, to_days, wrong_mask,
                            split_model, Heads, disagreement, train_heads,
                            router_features, logistic_router, mae, acc,
                            wta_weights)

MIX_VARIANTS = ("gate_only", "joint_warm", "joint_cold")
DECOUPLED = ("wta", "all")               # head loss without the gate


# ----------------------------------------------------------------- gate --
class Gate(nn.Module):
    """x or z (or both) -> K routing logits. hidden = 0 is a linear gate."""

    def __init__(self, d_in, k, hidden=0):
        super().__init__()
        self.net = (nn.Linear(d_in, k) if hidden == 0 else
                    nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(),
                                  nn.Linear(hidden, k)))

    def forward(self, g):
        return self.net(g)


def gate_input(X_t, Z, mode):
    if mode == "x":
        return X_t
    if mode == "z":
        return Z
    return torch.cat([X_t, Z], 1)


def mix_loss(P, logits, y, mode, s):
    """P (n, K) head predictions, logits (n, K) gate logits, y (n,), all in
    scaled units; s the Laplace scale in scaled units (nll only)."""
    W = torch.softmax(logits, 1)
    if mode == "output":
        return ((W * P).sum(1) - y).abs().mean()
    E = (P - y.unsqueeze(1)).abs()
    if mode == "expected":
        return (W * E).sum(1).mean()
    return -torch.logsumexp(torch.log_softmax(logits, 1) - E / s, 1).mean()


def decoupled_loss(P, logits, y, mode, eps, s):
    """'wta' / 'all': (head fit, gate mixture NLL). The head fit never sees
    the gate; the gate sees the heads only through detached predictions."""
    E = (P - y.unsqueeze(1)).abs()
    A = (wta_weights(E, eps) if mode == "wta"
         else torch.full_like(E, 1.0 / E.shape[1])).detach()
    route = mix_loss(P.detach(), logits, y, "nll", s)
    return (A * E).sum(1).mean(), route


def balance(W):
    """K * sum_k mean_i(w_ik)^2 - 1: 0 at uniform usage, K - 1 at collapse."""
    u = W.mean(0)
    return W.shape[1] * (u ** 2).sum() - 1


def entropy(W):
    """Per-row gate entropy, normalised by log K (0 = hard, 1 = uniform)."""
    W = np.asarray(W, float)
    h = -(W * np.log(np.clip(W, 1e-12, None))).sum(1)
    return h / np.log(W.shape[1])


# -------------------------------------------------------- mixture fit --
def train_mixture(variant, heads, trunk, gate, Xt, Z0, yt, y_days, a, lo,
                  span, device, train_heads_, trainable_trunk):
    """Fit one mixture variant, full batch on the training rows, checkpoint
    on the inner-validation soft MAE. Xt / Z0 are dicts with 'train' and
    'val'. Returns the dynamics rows and the chosen epoch; heads, trunk and
    gate are left at the checkpoint."""
    cap_s = a.disagree_cap / span
    s_s = a.laplace_scale / span
    for p in trunk.parameters():
        p.requires_grad_(trainable_trunk)
    trunk.eval()                         # dropout off, as in disagree_heads.py
    heads.set_trainable(train_heads_, a.delta == "both")
    groups = [{"params": list(gate.parameters()), "lr": a.gate_lr,
               "weight_decay": a.gate_l2}]
    if train_heads_:
        groups.append({"params": heads.params(),
                       "lr": a.head_lr, "weight_decay": a.delta_l2})
    if trainable_trunk:
        groups.append({"params": list(trunk.parameters()), "lr": a.trunk_lr})
    opt = torch.optim.Adam(groups)

    def forward(split):
        Z = trunk(Xt[split]) if trainable_trunk else Z0[split]
        return heads(Z), gate(gate_input(Xt[split], Z, a.gate_input))

    def snapshot():
        return (heads.state(), deepcopy(gate.state_dict()),
                deepcopy(trunk.state_dict()))

    dyn, best = [], {"val": np.inf, "epoch": 0, "state": snapshot()}
    for epoch in range(1, a.mix_epochs + 1):
        gate.train()
        P, L = forward("train")
        W = torch.softmax(L, 1)
        if a.mix in DECOUPLED:
            fit, route = decoupled_loss(P, L, yt, a.mix, a.wta_eps, s_s)
        else:
            fit, route = mix_loss(P, L, yt, a.mix, s_s), P.new_zeros(())
        bal = balance(W)
        dis = disagreement(P, cap_s)
        loss = fit + route + a.balance * bal - a.joint_disagree * dis
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        gate.eval()
        with torch.no_grad():
            row = {"variant": variant, "epoch": epoch, "loss": float(loss),
                   "fit": float(fit), "route_nll": float(route),
                   "balance": float(bal),
                   "disagree_days": float(dis) * span}
            for split in ("train", "val"):
                P, L = forward(split)
                W = torch.softmax(L, 1).cpu().numpy()
                Pd = to_days(P.cpu().numpy(), lo, span)
                soft = (W * Pd).sum(1)
                hard = Pd[np.arange(len(Pd)), W.argmax(1)]
                row[f"{split}_soft_mae"] = mae(soft, y_days[split])
                row[f"{split}_hard_mae"] = mae(hard, y_days[split])
                row[f"{split}_entropy"] = float(entropy(W).mean())
                if split == "train":
                    for h, u in enumerate(W.mean(0)):
                        row[f"usage_h{h}"] = float(u)
            dyn.append(row)
            if row["val_soft_mae"] < best["val"]:
                best = {"val": row["val_soft_mae"], "epoch": epoch,
                        "state": snapshot()}

    hs, gs, ts = best["state"]
    heads.load(hs)
    gate.load_state_dict(gs); trunk.load_state_dict(ts)
    gate.eval()
    return dyn, best["epoch"]


def new_heads(w0, b0, k, device, init=None, noise=0.0, seed=0, hidden=0):
    h = Heads(w0, b0, k, device, hidden=hidden)
    with torch.no_grad():
        if init is not None:
            h.load(init.state())
        elif noise > 0:
            g = torch.Generator(device="cpu").manual_seed(seed)
            h.dw.copy_(torch.randn(h.dw.shape, generator=g) * noise)
            h.db.copy_(torch.randn(h.db.shape, generator=g) * noise)
    return h


# ------------------------------------------------------------ one fold --
def run_fold(k, tr_outer, te, X, y_days, is_preterm, cfg, a, device):
    tau = a.tau
    tr, iv = train_test_split(tr_outer, test_size=a.inner_val,
                              random_state=cfg["seed"],
                              stratify=is_preterm[tr_outer])
    model, scalers, _ = fit_model(X, y_days, tr, iv, cfg, device,
                                  objective=None, tau=tau, om=1.0, s=7.0)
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
        Z0 = {s: trunk0(v) for s, v in Xt.items()}
        base = {s: to_days(model(v).reshape(-1).cpu().numpy(), lo, span)
                for s, v in Xt.items()}
    y = {s: y_days[i] for s, i in idx.items()}
    yt = torch.tensor(_apply_target(y["train"], scalers, True),
                      dtype=torch.float32, device=device)
    K = a.heads
    rows_ = np.arange(len(te))
    gmed = float(np.median(y["train"]))
    systems = {"base": base["test"], "global_median": np.full(len(te), gmed)}
    dyn, preds, gsum, diag = [], [], [], []

    # ---- the incumbent: WTA heads on the hard rows + post-hoc routers
    hard = wrong_mask(base["train"], y["train"], tau)
    n_hard = int(hard.sum())
    wta = None
    if n_hard >= K:
        hm = torch.as_tensor(hard, device=device)
        wta, _, _, wta_ep = train_heads(Z0["train"][hm], y["train"][hard],
                                        Xt["train"][hm], trunk0, w0, b0,
                                        scalers, a, device, cfg["seed"], False)
        with torch.no_grad():
            Pw = {s: to_days(wta(Z0[s]).cpu().numpy(), lo, span)
                  for s in ("train", "test")}
        win = {s: np.argmin(np.abs(Pw[s] - y[s][:, None]), 1) for s in Pw}
        systems.update({"wta_heads_avg": Pw["test"].mean(1),
                        "wta_oracle": Pw["test"][rows_, win["test"]]})
        Xs = {s: Xt[s].cpu().numpy() for s in ("train", "test")}
        for nm, use_x in (("logit_scores", False), ("logit_scores_x", True)):
            r, info = logistic_router(
                router_features(Pw["train"], Xs["train"], use_x), win["train"],
                router_features(Pw["test"], Xs["test"], use_x), C=a.router_c,
                max_iter=a.router_max_iter, seed=cfg["seed"])
            systems[f"wta_routed_{nm}"] = Pw["test"][rows_, r]
            diag.append({"fold": k, "variant": f"wta_routed_{nm}",
                         "top1_acc_vs_oracle": float(np.mean(r == win["test"])),
                         "majority_rate_test": float(np.bincount(
                             win["test"], minlength=K).max() / len(te)),
                         "n_heads_used_test": int(len(np.unique(r))),
                         "mean_entropy_test": 0.0, "best_epoch": wta_ep})

    # ---- the mixtures
    d_in = {"x": nf, "z": w0.numel(), "xz": nf + w0.numel()}[a.gate_input]
    y_split = {"train": y["train"], "val": y["val"]}
    for v in MIX_VARIANTS:
        if v != "joint_cold" and wta is None:
            continue                     # no WTA heads to freeze / warm-start
        set_seed(cfg["seed"] + 17)       # same gate init for every variant
        gate = Gate(d_in, K, a.gate_hidden).to(device)
        heads = new_heads(w0, b0, K, device,
                          init=wta if v != "joint_cold" else None,
                          noise=a.cold_init_std, seed=cfg["seed"] + k,
                          hidden=a.head_hidden)
        trunk = deepcopy(trunk0)
        tt = a.trunk == "trainable" and v != "gate_only"
        d, ep = train_mixture(v, heads, trunk, gate,
                              {s: Xt[s] for s in ("train", "val")},
                              {s: Z0[s] for s in ("train", "val")}, yt,
                              y_split, a, lo, span, device,
                              train_heads_=(v != "gate_only"),
                              trainable_trunk=tt)
        for r in d:
            r["fold"] = k
        dyn += d

        with torch.no_grad():
            out = {}
            for s in ("train", "test"):
                Z = trunk(Xt[s])
                out[s] = (to_days(heads(Z).cpu().numpy(), lo, span),
                          torch.softmax(gate(gate_input(Xt[s], Z,
                                                        a.gate_input)), 1)
                          .cpu().numpy())
        order = np.argsort(out["train"][0].mean(0))  # head 0 = lowest GA
        P = {s: out[s][0][:, order] for s in out}
        W = {s: out[s][1][:, order] for s in out}
        top = W["test"].argmax(1)
        win_t = np.argmin(np.abs(P["test"] - y["test"][:, None]), 1)
        soft = (W["test"] * P["test"]).sum(1)
        systems[f"{v}_soft"] = soft
        systems[f"{v}_hard"] = P["test"][rows_, top]
        systems[f"{v}_oracle"] = P["test"][rows_, win_t]
        ent = entropy(W["test"])
        diag.append({"fold": k, "variant": v,
                     "top1_acc_vs_oracle": float(np.mean(top == win_t)),
                     "majority_rate_test": float(np.bincount(
                         win_t, minlength=K).max() / len(te)),
                     "n_heads_used_test": int(len(np.unique(top))),
                     "mean_entropy_test": float(ent.mean()),
                     "best_epoch": ep})

        tbl = pd.DataFrame({"fold": k, "variant": v, "row_idx": te,
                            "y_true_days": y["test"],
                            "pred_base_days": base["test"],
                            "pred_soft_days": soft,
                            "pred_hard_days": P["test"][rows_, top],
                            "top1_head": top, "oracle_head": win_t,
                            "gate_entropy": ent})
        for h in range(K):
            tbl[f"w_h{h}"] = W["test"][:, h]
            tbl[f"pred_h{h}_days"] = P["test"][:, h]
        preds.append(tbl)

        pre_te = y["test"] < tau
        for h in range(K):
            m = top == h
            gsum.append({
                "fold": k, "variant": v, "head": h,
                "usage_train": float(W["train"][:, h].mean()),
                "usage_test": float(W["test"][:, h].mean()),
                "usage_test_preterm": float(W["test"][pre_te, h].mean())
                if pre_te.any() else float("nan"),
                "usage_test_term": float(W["test"][~pre_te, h].mean())
                if (~pre_te).any() else float("nan"),
                "n_top1_test": int(m.sum()),
                "head_mean_pred_train_days": float(P["train"][:, h].mean()),
                "head_sd_pred_test_days": float(P["test"][:, h].std(ddof=1)),
                "head_mae_on_top1_test": mae(P["test"][m, h], y["test"][m])
                if m.any() else float("nan"),
                "head_mae_all_test": mae(P["test"][:, h], y["test"])})

    sys_rows = [{"fold": k, "system": nm, "mae": mae(p, y["test"]),
                 "accuracy": acc(p, y["test"], tau), "n_test": len(te)}
                for nm, p in systems.items()]
    summary = {"fold": k, "n_hard_train": n_hard, "wta_trained": wta is not None,
               "n_train": len(tr), "n_val": len(iv), "n_test": len(te),
               "n_misclassified_test_base": int(
                   wrong_mask(base["test"], y["test"], tau).sum())}
    return {"systems": sys_rows, "dyn": dyn, "preds": preds, "gate": gsum,
            "diag": diag}, summary


# ----------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", default="results/joint_output")
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--tau", type=float, default=PRETERM_TAU_DAYS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--folds-from", default=None)
    ap.add_argument("--folds-key", default="main")
    # base model, identical to disagree_heads.py
    ap.add_argument("--inner-val", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--lr-patience", type=int, default=40)
    ap.add_argument("--no-early-stop", action="store_true")
    # heads (shared by the WTA pre-training and the mixtures)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--delta", default="both", choices=["both", "weight"])
    ap.add_argument("--head-hidden", type=int, default=0,
                    help="0 = affine heads; H > 0 gives every head an extra "
                         "ReLU layer of width H (residual on the affine "
                         "anchor, see disagree_heads.Heads)")
    ap.add_argument("--head-lr", type=float, default=1e-2)
    ap.add_argument("--delta-l2", type=float, default=0.0)
    ap.add_argument("--trunk-lr", type=float, default=1e-3)
    # WTA pre-training, identical to results/disagree_frozen
    ap.add_argument("--head-epochs", type=int, default=500)
    ap.add_argument("--disagree", type=float, default=0.5,
                    help="lambda for the WTA heads (as disagree_heads.py)")
    ap.add_argument("--disagree-cap", type=float, default=30.0)
    ap.add_argument("--wta-eps", type=float, default=0.05)
    ap.add_argument("--router-c", type=float, default=1.0)
    ap.add_argument("--router-max-iter", type=int, default=2000)
    # the mixture
    ap.add_argument("--mix", default="output",
                    choices=["output", "expected", "nll"] + list(DECOUPLED),
                    help="output: |sum w p - y| (cooperative); expected: "
                         "sum w |p - y| and nll: -log sum w exp(-|p-y|/s) "
                         "(competitive); wta / all: heads trained WTA / on "
                         "every row, gate by the detached mixture NLL")
    ap.add_argument("--laplace-scale", type=float, default=7.0,
                    help="days; the expert scale s for --mix nll")
    ap.add_argument("--gate-input", default="x", choices=["x", "z", "xz"])
    ap.add_argument("--gate-hidden", type=int, default=0,
                    help="0 = linear gate")
    ap.add_argument("--gate-lr", type=float, default=1e-2)
    ap.add_argument("--gate-l2", type=float, default=1e-3)
    ap.add_argument("--balance", type=float, default=0.1,
                    help="beta on the load-balance term")
    ap.add_argument("--joint-disagree", type=float, default=0.0,
                    help="lambda on the capped head disagreement during the "
                         "mixture fit")
    ap.add_argument("--mix-epochs", type=int, default=500)
    ap.add_argument("--cold-init-std", type=float, default=0.05,
                    help="scaled units; symmetry-breaking noise on the "
                         "joint_cold heads' deltas")
    ap.add_argument("--trunk", default="frozen", choices=["frozen", "trainable"],
                    help="trainable: the joint variants also move the trunk "
                         "(gate_only never does)")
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
    print(f"mixture: K={a.heads}, mix={a.mix}, gate on {a.gate_input} "
          f"(hidden {a.gate_hidden}), balance={a.balance:g}, "
          f"trunk {a.trunk}, head hidden {a.head_hidden}\n", flush=True)

    acc_ = {k: [] for k in ("systems", "dyn", "preds", "gate", "diag")}
    summaries = []
    t0 = time.perf_counter()
    for k, te in enumerate(folds):
        tr_outer = np.setdiff1d(np.arange(len(y_days)), te)
        res, summ = run_fold(k, tr_outer, te, X, y_days, is_preterm, cfg, a,
                             device)
        summaries.append(summ)
        acc_["systems"].append(pd.DataFrame(res["systems"]))
        acc_["dyn"].append(pd.DataFrame(res["dyn"]))
        acc_["preds"] += res["preds"]
        acc_["gate"].append(pd.DataFrame(res["gate"]))
        acc_["diag"].append(pd.DataFrame(res["diag"]))
        s = {r["system"]: r["mae"] for r in res["systems"]}
        msg = "  ".join(f"{v} {s[v + '_soft']:.1f}" for v in MIX_VARIANTS
                        if v + "_soft" in s)
        print(f"fold {k}: base {s['base']:.1f}  "
              f"wta+logit_x {s.get('wta_routed_logit_scores_x', np.nan):.1f}  "
              f"| soft: {msg}", flush=True)

    names = {"systems": "systems", "dyn": "training_dynamics",
             "preds": "test_predictions", "gate": "gate_summary",
             "diag": "router_diagnostics"}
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
