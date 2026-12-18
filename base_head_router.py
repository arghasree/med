#!/usr/bin/env python
"""Base readout as head 0 + K winner-take-all heads, routed by the pairwise
binary router (sequential tournament and round robin).

This script submits nothing and runs nothing on import. Write it, read it,
then run it yourself.

The construction
----------------
Per fold: fit the mlp_8x2 base model (--base-loss, see below) and freeze its
trunk z(.) and its readout (w0, b0). Then K + 1 heads on that trunk:

    head 0      p_0(x) = z(x) . w0 + b0                 the ORIGINAL model's
                                                        output, never trained
    head k>=1   p_k(x) = z(x) . (w0 + dw_k) + b0 + db_k  dw, db start at zero

The K trainable heads are fit as in

    python disagree_heads.py $COMMON --disagree 0 --trunk frozen

i.e. plain winner-take-all (multiple-choice learning, no disagreement bonus)
on the frozen trunk, on the base model's misclassified training rows -- with
one change: head 0 sits in the competition. A row whose nearest head is the
base readout is OWNED by head 0, and since head 0 has no parameters that row
pulls the trainable heads only through the --wta-eps leak. So the K heads are
trained on what the base model does not already get right.

Cold start: all K + 1 heads are identical at epoch 0, argmin breaks the tie
toward index 0, so head 0 wins every row and the K heads move together on the
eps leak alone for the first step. After that step they differ from head 0,
head 1 takes the rows they win, and the remaining heads peel off one at a
time by the same tie-break -- the mechanism disagree_heads.py already relies
on, one stage longer.

--head-rows hard (default, the disagree_heads.py setting) trains the heads on
the base model's misclassified training rows; --head-rows all trains them on
every training row, where head 0 keeps the rows it already fits.

--base-loss
-----------
  weighted   the severity x direction loss of preterm_loss.py at one cell,
             --base-omega / --base-ratio / --base-softness (default the
             omega = 1.5, R = 1.5, s = 7 d cell that cascade_last_layer.py,
             knn_router.py and logreg_router.py fit). Epoch selection is on
             the same weighted loss on inner-val. Only the BASE sees this
             loss: the K heads are still fit by plain WTA on |error|, and the
             router and every reported score are unchanged.
  balanced   class-balanced MAE: preterm rows weigh n_term / n_preterm (of the
             fold's training rows), term rows weigh 1, normalised by the sum
             of weights -- so each class carries half the loss. Built from the
             existing machinery: preterm_loss with s = 0 (the hard class
             weight), R = 1, omega = n_term / n_preterm (--base-omega to pin
             it). Epoch selection is on the same weighted loss on inner-val.
  mae        plain MAE, objective=None. This is what disagree_heads.py,
             joint_heads.py and binary_router.py fit, so only this choice
             reproduces their base model (base MAE 18.5 d).

The router
----------
binary_router.py's pairwise router, untouched (PairRouter, train_router,
Algorithm 1), on the K + 1 heads. Heads 1..K are ranked by mean training
prediction (head 1 = lowest GA); head 0 stays the base. Two decision rules
are scored for every variant A-D:

  sequential   Algorithm 2: w = head 0; for j = 1..K, w <- j if p_wj < 0.5.
               Starting at head 0 reads "keep the original model unless a
               head beats it".
  roundrobin   mean symmetrised win probability against all others, argmax.

Outputs (in --out)
------------------
  systems.csv            per fold, per system: MAE all / preterm / term, bias,
                         sensitivity, specificity, accuracy at tau
  systems_summary.csv    mean and sd of those over folds
  systems_pooled.csv     the same scores on the pooled test rows (one
                         confusion matrix per system, not a mean of five)
  rows.csv               per fold, split, row: truth, every head's prediction,
                         oracle head, each router's sequential / reverse /
                         round-robin pick, whether the row was in the WTA set
  head_traffic.csv       per fold, stage, head: rows it receives, preterm and
                         term. Stages: wta_train (rows the heads were trained
                         on, final winner), train_oracle, test_oracle,
                         train/test_sequential_<v>, train/test_roundrobin_<v>
  head_dynamics.csv      per fold, epoch, head: rows won during WTA training
                         (preterm / term), mean prediction, MAE on won rows
  head_stats.csv         per fold, split, head: prediction mean / sd, MAE all
                         / preterm / term, |dw|, db, offset from head 0
  router_dynamics.csv    binary_router's per-epoch table
  router_diagnostics.csv per variant, fold: pairwise acc, BCE, antisymmetry,
                         oracle agreement, regret, order sensitivity, how
                         often head 0 is kept
  test_pairs.csv         per variant, test row, ordered pair: p_ij, p_ji, L
  fold_summary.csv, config.json

  python base_head_router.py --folds-from results/auc/config.json \
      --out results/base_head_router
  python plots_base_head_router.py --dir results/base_head_router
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
                          make_objective)
from pca_latent import fit_model
from cv_weighted import subgroup_scores
from disagree_heads import (Heads, load_folds, target_affine, to_days,
                            wrong_mask, split_model, wta_weights, disagreement,
                            router_features, logistic_router, mae)
from binary_router import (VARIANTS, train_router, pair_matrix, tournament,
                           round_robin, pair_metrics)

SPLITS = ("train", "val", "test")


# --------------------------------------------------------------- heads --
def train_heads_anchor(Z, y_days, w0, b0, scalers, a, device, seed):
    """disagree_heads.train_heads on a frozen trunk, with the base readout
    as a frozen column 0 of the competition. Z are the (detached) trunk
    activations of the WTA rows. Returns the K trainable heads at the epoch
    with the best min-over-heads fit, the dynamics rows and that epoch."""
    lo, span = target_affine(scalers)
    cap_s = a.disagree_cap / span
    yt = torch.tensor(_apply_target(y_days, scalers, True),
                      dtype=torch.float32, device=device)
    pt = np.asarray(y_days) < a.tau

    set_seed(seed)
    heads = Heads(w0, b0, a.heads, device, train_bias=(a.delta == "both"),
                  hidden=a.head_hidden)
    p0 = (Z @ w0 + b0).unsqueeze(1)                 # head 0, no parameters
    opt = torch.optim.Adam([{"params": heads.params(), "lr": a.head_lr,
                             "weight_decay": a.delta_l2}])

    def forward():
        return torch.cat([p0, heads(Z)], 1)         # (n, K + 1)

    dyn, best = [], {"loss": np.inf, "state": heads.state(), "epoch": 0}
    for epoch in range(1, a.head_epochs + 1):
        P = forward()
        E = (P - yt.unsqueeze(1)).abs()
        W = wta_weights(E, a.wta_eps).detach()
        loss = (W * E).sum(dim=1).mean() - a.disagree * disagreement(P, cap_s)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        with torch.no_grad():
            P = forward()
            E = (P - yt.unsqueeze(1)).abs()
            win = E.argmin(dim=1).cpu().numpy()
            Pd = to_days(P.cpu().numpy(), lo, span)
            for h in range(a.heads + 1):
                m = win == h
                dyn.append({"epoch": epoch, "head": h,
                            "n_win": int(m.sum()),
                            "n_win_preterm": int((m & pt).sum()),
                            "n_win_term": int((m & ~pt).sum()),
                            "mean_pred_days": float(Pd[:, h].mean()),
                            "mae_on_won_days": mae(Pd[m, h], y_days[m])
                            if m.any() else float("nan"),
                            "mae_all_days": mae(Pd[:, h], y_days)})
            cur = float(E.min(dim=1).values.mean().item())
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
    K, H = a.heads, a.heads + 1
    rows_ = np.arange(len(te))

    hard = wrong_mask(base["train"], y["train"], a.tau)
    wta = hard if a.head_rows == "hard" else np.ones(len(tr), bool)
    summary = {"fold": k, "n_train": len(tr), "n_val": len(iv),
               "n_test": len(te), "base_omega": float(omega),
               "n_hard_train": int(hard.sum()),
               "n_hard_train_preterm": int((hard & pt["train"]).sum()),
               "n_hard_train_term": int((hard & ~pt["train"]).sum()),
               "n_wta_rows": int(wta.sum()), "heads_trained": False}
    systems = {"head0_base": base["test"],
               "global_median": np.full(len(te), float(np.median(y["train"])))}
    out = {"rows": [], "traffic": [], "head_dyn": [], "head_stats": [],
           "router_dyn": [], "diag": [], "pairs": []}

    if wta.sum() >= K:
        # ---- the K trainable heads, WTA against the frozen head 0
        wm = torch.as_tensor(wta, device=device)
        heads, dyn, best_ep = train_heads_anchor(
            Z["train"][wm], y["train"][wta], w0, b0, scalers, a, device,
            cfg["seed"])
        with torch.no_grad():
            raw = {s: heads(Z[s]) for s in SPLITS}           # scaled units
            p0 = {s: (Z[s] @ w0 + b0).unsqueeze(1) for s in SPLITS}
        # heads 1..K ranked by mean training prediction; head 0 stays put
        order = np.argsort(to_days(raw["train"].cpu().numpy(), lo, span)
                           .mean(0))
        o = torch.as_tensor(order, device=device)
        P = {s: torch.cat([p0[s], raw[s][:, o]], 1).contiguous()
             for s in SPLITS}
        Pd = {s: to_days(P[s].cpu().numpy(), lo, span) for s in SPLITS}
        L = {s: np.abs(Pd[s] - y[s][:, None]) for s in SPLITS}
        win = {s: L[s].argmin(1) for s in SPLITS}
        drift = float(np.abs(Pd["test"][:, 0] - base["test"]).max())
        summary.update({"heads_trained": True, "head_best_epoch": best_ep,
                        "head0_vs_model_max_abs_days": drift,
                        "n_heads_live_train": int(len(np.unique(win["train"]))),
                        "n_heads_live_test": int(len(np.unique(win["test"])))})

        # training-time ids -> ranked ids (0 stays 0)
        rank = np.concatenate([[0], np.argsort(order) + 1])
        for r in dyn:
            r["head"] = int(rank[r["head"]])
            r["fold"] = k
        out["head_dyn"] = dyn

        dw = np.vstack([np.zeros(w0.numel()),
                        heads.dw.detach().cpu().numpy()[order]])
        db = np.concatenate([[0.0], heads.db.detach().cpu().numpy()[order]])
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
                    "mean_offset_vs_head0_days": float(
                        (Pd[s][:, h] - Pd[s][:, 0]).mean()),
                    # a pure bias shift of head 0 would make this exactly zero
                    "nonbias_sd_vs_head0_days": float(
                        (Pd[s][:, h] - Pd[s][:, 0]).std(ddof=1)),
                    "dw_norm": float(np.linalg.norm(dw[h])),
                    "db_days": float(db[h] * span)})

        out["traffic"] += traffic(k, "wta_train", win["train"][wta],
                                  pt["train"][wta], H)
        for s in ("train", "test"):
            out["traffic"] += traffic(k, f"{s}_oracle", win[s], pt[s], H)

        # ---- references
        best_fixed = int(L["train"].mean(0).argmin())
        systems.update({"heads_avg": Pd["test"].mean(1),
                        "trained_heads_avg": Pd["test"][:, 1:].mean(1),
                        "best_fixed_head": Pd["test"][:, best_fixed],
                        "oracle": Pd["test"][rows_, win["test"]]})
        summary["best_fixed_head"] = best_fixed
        Xs = {s: Xt[s].cpu().numpy() for s in SPLITS}
        sel = {s: {} for s in SPLITS}
        for nm, use_x in (("logit_scores", False), ("logit_scores_x", True)):
            for s in SPLITS:
                sel[s][nm], _ = logistic_router(
                    router_features(Pd["train"], Xs["train"], use_x),
                    win["train"], router_features(Pd[s], Xs[s], use_x),
                    C=a.router_c, max_iter=a.router_max_iter, seed=cfg["seed"])
            systems[f"routed_{nm}"] = Pd["test"][rows_, sel["test"][nm]]

        # ---- the pairwise routers, sequential and round robin
        for v in a.variants:
            router, d, ep = train_router(
                v, {s: Z[s] for s in ("train", "val")},
                {s: P[s] for s in ("train", "val")},
                {s: Pd[s] for s in ("train", "val")},
                {s: y[s] for s in ("train", "val")}, a, device,
                cfg["seed"] + 31)
            for r in d:
                r["fold"] = k
            out["router_dyn"] += d

            M = {s: pair_matrix(router, Z[s], P[s]) for s in SPLITS}
            for s in SPLITS:
                sel[s][f"sequential_{v}"] = tournament(M[s], list(range(H)))
                sel[s][f"reverse_{v}"] = tournament(M[s],
                                                    list(range(H))[::-1])
                sel[s][f"roundrobin_{v}"] = round_robin(M[s])[0]
            seq = sel["test"][f"sequential_{v}"]
            rr = sel["test"][f"roundrobin_{v}"]
            rev = sel["test"][f"reverse_{v}"]
            systems[f"router_{v}_sequential"] = Pd["test"][rows_, seq]
            systems[f"router_{v}_roundrobin"] = Pd["test"][rows_, rr]
            for s in ("train", "test"):
                for rule in ("sequential", "roundrobin"):
                    out["traffic"] += traffic(k, f"{s}_{rule}_{v}",
                                              sel[s][f"{rule}_{v}"], pt[s], H)

            kind, use_emb = VARIANTS[v]
            lmin = L["test"].min(1)
            out["diag"].append({
                "fold": k, "variant": v, "target": kind, "embeddings": use_emb,
                "best_epoch": ep,
                **{f"test_{m}": x for m, x in
                   pair_metrics(M["test"], L["test"], a.temperature).items()},
                "majority_rate_test": float(np.bincount(
                    win["test"], minlength=H).max() / len(te)),
                "seq_top1_acc_vs_oracle": float(np.mean(seq == win["test"])),
                "rr_top1_acc_vs_oracle": float(np.mean(rr == win["test"])),
                "seq_mean_regret_days": float(
                    (L["test"][rows_, seq] - lmin).mean()),
                "rr_mean_regret_days": float(
                    (L["test"][rows_, rr] - lmin).mean()),
                "seq_n_heads_used": int(len(np.unique(seq))),
                "rr_n_heads_used": int(len(np.unique(rr))),
                "seq_keeps_head0": float(np.mean(seq == 0)),
                "rr_keeps_head0": float(np.mean(rr == 0)),
                "oracle_is_head0": float(np.mean(win["test"] == 0)),
                "order_disagree_reverse": float(np.mean(seq != rev)),
                "order_disagree_roundrobin": float(np.mean(seq != rr))})

            ii, jj = np.nonzero(~np.eye(H, dtype=bool))
            out["pairs"].append(pd.DataFrame({
                "fold": k, "variant": v,
                "row_idx": np.repeat(te, len(ii)),
                "y_true_days": np.repeat(y["test"], len(ii)),
                "i": np.tile(ii, len(te)), "j": np.tile(jj, len(te)),
                "p_ij": M["test"][:, ii, jj].reshape(-1),
                "p_ji": M["test"][:, jj, ii].reshape(-1),
                "L_i_days": L["test"][:, ii].reshape(-1),
                "L_j_days": L["test"][:, jj].reshape(-1)}))

        # ---- one row per (split, subject): everything above, unaggregated
        for s in SPLITS:
            t = pd.DataFrame({"fold": k, "split": s, "row_idx": idx[s],
                              "y_true_days": y[s], "is_preterm": pt[s],
                              "in_wta_set": wta if s == "train" else False,
                              "oracle_head": win[s]})
            for h in range(H):
                t[f"pred_h{h}_days"] = Pd[s][:, h]
            for nm, r in sel[s].items():
                t[f"sel_{nm}"] = r
            out["rows"].append(t)
    else:
        print(f"fold {k}: only {int(wta.sum())} WTA rows < K = {K} -- no "
              f"heads, no routers", flush=True)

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
    ap.add_argument("--out", default="results/base_head_router")
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--tau", type=float, default=PRETERM_TAU_DAYS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--folds-from", default=None)
    ap.add_argument("--folds-key", default="main")
    # base model
    ap.add_argument("--base-loss", default="balanced",
                    choices=["weighted", "balanced", "mae"],
                    help="'weighted' = the preterm_loss cell (--base-omega, "
                         "--base-ratio, --base-softness); 'balanced' = "
                         "class-balanced MAE (preterm rows weigh n_term / "
                         "n_preterm); 'mae' = plain MAE, the base of "
                         "disagree_heads.py / binary_router.py")
    ap.add_argument("--base-omega", type=float, default=None,
                    help="preterm weight. Under 'weighted' default 1.5; under "
                         "'balanced' default n_term / n_preterm of the fold's "
                         "training rows")
    ap.add_argument("--base-ratio", type=float, default=1.5,
                    help="R = a/b, over- vs under-prediction; 'weighted' only")
    ap.add_argument("--base-softness", type=float, default=7.0,
                    help="s in days, width of the preterm/term ramp; "
                         "'weighted' only")
    ap.add_argument("--inner-val", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--lr-patience", type=int, default=40)
    ap.add_argument("--no-early-stop", action="store_true")
    # heads: K trainable ones next to the frozen head 0
    ap.add_argument("--heads", type=int, default=4,
                    help="TRAINABLE heads; the router sees heads + 1")
    ap.add_argument("--head-rows", default="hard", choices=["hard", "all"],
                    help="'hard' = the base model's misclassified training "
                         "rows (disagree_heads.py); 'all' = every training row")
    ap.add_argument("--delta", default="both", choices=["both", "weight"])
    ap.add_argument("--head-hidden", type=int, default=0)
    ap.add_argument("--head-lr", type=float, default=1e-2)
    ap.add_argument("--delta-l2", type=float, default=0.0)
    ap.add_argument("--head-epochs", type=int, default=500)
    ap.add_argument("--disagree", type=float, default=0.0,
                    help="lambda on the disagreement bonus; 0 = plain WTA, "
                         "the setting this script is for")
    ap.add_argument("--disagree-cap", type=float, default=30.0)
    ap.add_argument("--wta-eps", type=float, default=0.05)
    ap.add_argument("--router-c", type=float, default=1.0,
                    help="C of the logistic reference routers")
    ap.add_argument("--router-max-iter", type=int, default=2000)
    # the pairwise router, identical to binary_router.py
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS),
                    choices=list(VARIANTS))
    ap.add_argument("--temperature", type=float, default=5.0)
    ap.add_argument("--emb-dim", type=int, default=4)
    ap.add_argument("--router-hidden", type=int, default=32)
    ap.add_argument("--router-depth", type=int, default=2)
    ap.add_argument("--router-lr", type=float, default=1e-3)
    ap.add_argument("--router-l2", type=float, default=1e-4)
    ap.add_argument("--router-epochs", type=int, default=300)
    ap.add_argument("--router-batch", type=int, default=16)
    ap.add_argument("--no-flip", action="store_true")
    ap.add_argument("--select", default="mae", choices=["mae", "bce"],
                    help="checkpoint on inner-val SEQUENTIAL MAE or "
                         "hard-label pairwise BCE")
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
    print(f"base: mlp_{a.width}x{a.depth}, loss {a.base_loss}{cell}  |  heads: "
          f"head 0 = base readout (frozen) + {a.heads} WTA heads on the "
          f"{a.head_rows} training rows, lambda={a.disagree:g}, "
          f"wta_eps={a.wta_eps:g}")
    print(f"pairwise router: variants {' '.join(a.variants)}, "
          f"T={a.temperature:g} d, emb {a.emb_dim}, MLP {a.router_hidden}x"
          f"{a.router_depth}, flip {not a.no_flip}, select {a.select}\n",
          flush=True)

    names = {"systems": "systems", "rows": "rows", "traffic": "head_traffic",
             "head_dyn": "head_dynamics", "head_stats": "head_stats",
             "router_dyn": "router_dynamics", "diag": "router_diagnostics",
             "pairs": "test_pairs"}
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
            if key in ("rows", "pairs"):
                acc_[key] += v
            elif v:
                acc_[key].append(pd.DataFrame(v))
        if summ["heads_trained"]:        # pool only folds with every system
            yt, sy = res["test"]
            pooled_y.append(yt)
            for nm, p in sy.items():
                pooled_p.setdefault(nm, []).append(p)
        s = {r["system"]: r for r in res["systems"]}
        msg = "  ".join(
            f"{v} {s[f'router_{v}_sequential']['mae']:.1f}/"
            f"{s[f'router_{v}_roundrobin']['mae']:.1f}"
            for v in a.variants if f"router_{v}_sequential" in s)
        print(f"fold {k}: {summ['n_wta_rows']:>2} WTA rows "
              f"({summ['n_hard_train_preterm']} preterm + "
              f"{summ['n_hard_train_term']} term misclassified)  |  head 0 "
              f"{s['head0_base']['mae']:.1f}  oracle "
              f"{s['oracle']['mae'] if 'oracle' in s else np.nan:.1f}  |  "
              f"seq/rr: {msg}", flush=True)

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
        print(f"  {'system':<24} {'all':>6} {'preterm':>8} {'term':>6} "
              f"{'bias':>6} {'sens':>6} {'spec':>6}")
        for _, r in pooled.iterrows():
            print(f"  {r['system']:<24} {r['mae']:6.2f} {r['mae_preterm']:8.2f}"
                  f" {r['mae_term']:6.2f} {r['bias']:6.1f} "
                  f"{r['sensitivity']:6.2f} {r['specificity']:6.2f}")

    if "traffic" in dfs:
        tf = dfs["traffic"].groupby(["stage", "head"], as_index=False)[
            ["n_preterm", "n_term", "n"]].sum()
        show = ["wta_train", "train_oracle", "test_oracle"] + [
            f"test_{rule}_{v}" for v in a.variants
            for rule in ("sequential", "roundrobin")]
        print("\nRows each head receives, summed over folds "
              "(preterm+term; head 0 = base):")
        for st in show:
            g = tf[tf["stage"] == st].sort_values("head")
            if len(g):
                print(f"  {st:<22} " + "  ".join(
                    f"h{int(r['head'])} {int(r['n_preterm']):>3}+"
                    f"{int(r['n_term']):<3}" for _, r in g.iterrows()))

    if "diag" in dfs:
        d = dfs["diag"].groupby("variant").mean(numeric_only=True)
        print("\nRouters (mean over folds):")
        for v, r in d.iterrows():
            print(f"  {v}  pair acc {r['test_pair_acc']:.3f}  top-1 vs oracle "
                  f"seq {r['seq_top1_acc_vs_oracle']:.3f} / rr "
                  f"{r['rr_top1_acc_vs_oracle']:.3f} (majority "
                  f"{r['majority_rate_test']:.3f})  keeps head 0 seq "
                  f"{r['seq_keeps_head0']:.2f} / rr {r['rr_keeps_head0']:.2f}"
                  f" (oracle {r['oracle_is_head0']:.2f})  seq != rr "
                  f"{r['order_disagree_roundrobin']:.2f}")

    (out / "config.json").write_text(json.dumps(
        {**vars(a), "fold_val_idx": [f.tolist() for f in folds],
         "n": int(len(y_days))}, indent=2, default=str))
    print(f"\nwrote {out}  ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
