#!/usr/bin/env python
"""Cascading last-layer heads with a disagreement term -- the cascade
counterpart of disagree_heads.py.

This script submits nothing and runs nothing on import. Write it, read it,
then run it yourself.

The construction
----------------
Per fold: fit the ordinary mlp_8x2 (plain MAE) on the training rows, exactly as
disagree_heads.py does. Threshold at tau = 259 d. Then a chain of heads on the
FROZEN trunk, every one of them

    pred_k(x) = z(x) . (w0 + dw_k) + (b0 + db_k)

with w0, b0 the base readout (frozen) and dw_k, db_k starting at zero:

  stage 0   head 0 is trained on H_0 = every TRAINING row the base model puts on
            the wrong side of tau
  stage k   head k is trained on H_k = the rows of H_{k-1} that head k-1 still
            misclassifies (--pool nested, the default). --pool all instead
            hands it every training row head k-1 misclassifies.

Instead of disagree_heads.py's winner-take-all, each stage fits its own rows
outright -- there is one head per stage, so there is nothing to share rows
with -- and the disagreement term pushes it away from what came before:

    L_k = mean_{i in H_k} |pred_k(x_i) - y_i|
          - lambda * mean_{i in H_k} mean_{j < k} min(|pred_k(x_i) - prev_j(x_i)|, cap)

where prev_0 is the base model and prev_1..prev_{k-1} are the earlier heads,
all frozen by the time head k trains. The cap is the same guard as in
disagree_heads.py: uncapped, the bonus is unbounded below. --disagree 0 is the
ablation: a plain cascade, same code path.

The cascade stops at --heads stages, when fewer than --min-stage-rows rows are
left, or when a stage fixes none of its rows (the next stage would be handed
the same rows; at lambda = 0 it would then learn the same head). The number of
heads can therefore differ between folds; fold_summary.csv says how many.

Each head's checkpoint is the epoch with the lowest fit term on its own stage
rows -- in-sample, as in disagree_heads.py; no validation rows are used.

Routing and scoring
-------------------
Identical to disagree_heads.py so the two runs line up: the oracle head (best
per row, needs the truth), and three deployable routers fit on the TRAINING
winners and applied to the test rows (centroid on the latent, logistic on the
head scores, logistic on the scores plus inputs). cascade_oracle is a second
ceiling in the cascade's own terms: follow the chain and take the first head
that puts the row on the correct side (the last one if none does).

cascade_stages.csv follows the chain on the test fold too, with the truth in
hand: which held-out rows would have reached stage k, and does head k fix them.
That is a diagnostic of the cascade, not a system.

--shap writes the same files disagree_heads.py --shap does (shap/*.npz,
shap_values.csv), so plots_disagree_shap.py's loaders read them unchanged.

  python cascade_heads.py --folds-from results/auc/config.json --shap \
      --out results/cascade_heads
  python cascade_heads.py --folds-from results/auc/config.json --shap \
      --disagree 0 --out results/cascade_heads_lambda0
  python plots_cascade_heads.py --dir results/cascade_heads \
      --ablation results/cascade_heads_lambda0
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
from preterm_loss import PRETERM_TAU_DAYS
from pca_latent import fit_model
from disagree_heads import (load_folds, target_affine, to_days, wrong_mask,
                            split_model, Heads, mae, acc,
                            nearest_centroid_router, router_features,
                            logistic_router, route_diagnostics,
                            explain_heads, shap_long)


# ------------------------------------------------------------ one stage --
def train_stage(Z, y_days, prev, w0, b0, scalers, a, device, seed, stage):
    """One head on its stage rows. Z (n, hidden) latents, prev (n, J) scaled
    predictions of the base and every earlier head on the same rows (fixed).

    Returns dw, db, the dynamics rows and the chosen epoch.
    """
    lo, span = target_affine(scalers)
    cap_s = a.disagree_cap / span
    yt = torch.tensor(_apply_target(y_days, scalers, True),
                      dtype=torch.float32, device=device)
    set_seed(seed + stage)
    dw = torch.zeros(w0.numel(), device=device, requires_grad=True)
    db = torch.zeros((), device=device, requires_grad=(a.delta == "both"))
    opt = torch.optim.Adam([dw] + ([db] if a.delta == "both" else []),
                           lr=a.head_lr, weight_decay=a.delta_l2)

    def forward():
        return Z @ (w0 + dw) + (b0 + db)

    dyn, best = [], {"fit": np.inf, "epoch": 0, "state": None}
    for epoch in range(1, a.head_epochs + 1):
        p = forward()
        fit = (p - yt).abs().mean()
        dis = (p.unsqueeze(1) - prev).abs().clamp(max=cap_s).mean()
        loss = fit - a.disagree * dis
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            p = forward()
            fit_ = float((p - yt).abs().mean())
            dis_ = float((p.unsqueeze(1) - prev).abs().clamp(max=cap_s).mean())
            pd_ = to_days(p.cpu().numpy(), lo, span)
            dyn.append({"stage": stage, "epoch": epoch,
                        "fit_mae_days": fit_ * span,
                        "disagree_days": dis_ * span,
                        "loss": fit_ - a.disagree * dis_,
                        "n_wrong": int(wrong_mask(pd_, y_days, a.tau).sum())})
            if fit_ < best["fit"]:
                best = {"fit": fit_, "epoch": epoch,
                        "state": (dw.detach().clone(), db.detach().clone())}
    return best["state"][0], best["state"][1], dyn, best["epoch"]


def build_cascade(Z_tr, y_tr, base_tr_s, w0, b0, scalers, a, device, seed):
    """The chain on the training rows. Returns stacked dw (K, hidden), db (K,),
    the per-stage training table, the dynamics and each stage's row set (as
    positions into the training rows)."""
    lo, span = target_affine(scalers)
    n = len(y_tr)
    prev_all = [base_tr_s]                       # scaled, (n,) each
    cur_wrong = wrong_mask(to_days(base_tr_s.cpu().numpy(), lo, span), y_tr,
                           a.tau)
    rows = np.flatnonzero(cur_wrong)
    dws, dbs, stages, dyn, sets = [], [], [], [], []
    for k in range(a.heads):
        if len(rows) < a.min_stage_rows:
            break
        r_t = torch.as_tensor(rows, device=device)
        prev = torch.stack([p[r_t] for p in prev_all], 1)
        dw, db, d, ep = train_stage(Z_tr[r_t], y_tr[rows], prev, w0, b0,
                                    scalers, a, device, seed, k)
        with torch.no_grad():
            p_all = Z_tr @ (w0 + dw) + (b0 + db)
        p_days = to_days(p_all.cpu().numpy(), lo, span)
        wrong_all = wrong_mask(p_days, y_tr, a.tau)
        still = rows[wrong_all[rows]]
        stages.append({"stage": k, "n_rows": int(len(rows)),
                       "n_fixed": int(len(rows) - len(still)),
                       "n_still_wrong": int(len(still)),
                       "mae_prev_on_rows": mae(to_days(
                           prev[:, -1].cpu().numpy(), lo, span), y_tr[rows]),
                       "mae_head_on_rows": mae(p_days[rows], y_tr[rows]),
                       "n_wrong_all_train": int(wrong_all.sum()),
                       "best_epoch": ep})
        dws.append(dw); dbs.append(db); dyn += d; sets.append(rows)
        prev_all.append(p_all)
        if len(still) == len(rows):              # fixed nothing: stop here
            break
        rows = still if a.pool == "nested" else np.flatnonzero(wrong_all)
    if not dws:
        return None
    return (torch.stack(dws), torch.stack(dbs).reshape(-1), stages, dyn, sets)


def test_chain(P_te, base_te, y_te, tau):
    """Follow the chain on the test fold with the truth in hand: rows reaching
    stage k are those the base (k=0) or head k-1 still misclassifies, nested.
    Returns the per-stage rows and the cascade_oracle prediction."""
    K = P_te.shape[1]
    reach = np.flatnonzero(wrong_mask(base_te, y_te, tau))
    out = base_te.copy()
    rows = []
    for k in range(K):
        pk = P_te[:, k]
        ok = ~wrong_mask(pk[reach], y_te[reach], tau)
        rows.append({"stage": k, "n_rows": int(len(reach)),
                     "n_fixed": int(ok.sum()),
                     "mae_prev_on_rows": mae((base_te if k == 0
                                              else P_te[:, k - 1])[reach],
                                             y_te[reach]),
                     "mae_head_on_rows": mae(pk[reach], y_te[reach])})
        out[reach] = pk[reach]                   # last stage reached answers
        reach = reach[~ok]
    return rows, out


# ------------------------------------------------------------- one fold --
def run_fold(k, tr_outer, te, X, y_days, is_preterm, cfg, a, device,
             feature_names):
    tau = a.tau
    tr, iv = train_test_split(tr_outer, test_size=a.inner_val,
                              random_state=cfg["seed"],
                              stratify=is_preterm[tr_outer])
    model, scalers, _ = fit_model(X, y_days, tr, iv, cfg, device,
                                  objective=None, tau=tau, om=1.0, s=7.0)
    model.eval()
    trunk, w0, b0 = split_model(model)
    trunk.eval()
    lo, span = target_affine(scalers)
    nf = X.shape[1]

    def tens(idx):
        return torch.tensor(_apply_features(X[idx], scalers, nf),
                            dtype=torch.float32, device=device)

    Xt = {"train": tens(tr), "test": tens(te)}
    with torch.no_grad():
        Z = {s: trunk(v) for s, v in Xt.items()}
        base_s = {s: model(v).reshape(-1) for s, v in Xt.items()}
    base = {s: to_days(v.cpu().numpy(), lo, span) for s, v in base_s.items()}
    y = {"train": y_days[tr], "test": y_days[te]}

    built = build_cascade(Z["train"], y["train"], base_s["train"], w0, b0,
                          scalers, a, device, cfg["seed"])
    n_hard = int(wrong_mask(base["train"], y["train"], tau).sum())
    if built is None:
        return None, {"fold": k, "n_hard_train": n_hard, "n_heads": 0,
                      "skipped": True}
    dW, dB, st_tr, dyn, sets = built
    K = dW.shape[0]
    heads = Heads(w0, b0, K, device)
    with torch.no_grad():
        heads.dw.copy_(dW); heads.db.copy_(dB)
        P = {s: to_days(heads(Z[s]).cpu().numpy(), lo, span) for s in Z}

    st_te, casc_or = test_chain(P["test"], base["test"], y["test"], tau)
    stages = ([{"fold": k, "split": "train", **r} for r in st_tr]
              + [{"fold": k, "split": "test", **r} for r in st_te])
    for r in dyn:
        r["fold"] = k

    # ---- routing, exactly as disagree_heads.py
    win = {s: np.argmin(np.abs(P[s] - y[s][:, None]), axis=1) for s in P}
    Zn = {s: v.cpu().numpy() for s, v in Z.items()}
    Xs = {s: v.cpu().numpy() for s, v in Xt.items()}
    w_tr = win["train"]
    cw = None if a.router_class_weight == "none" else a.router_class_weight
    routes = {"centroid": nearest_centroid_router(Zn["train"], w_tr,
                                                  Zn["test"], a.latent_scale)}
    router_info = {"centroid": {"n_classes": int(len(np.unique(w_tr))),
                                "fitted": True}}
    for nm, use_x in (("logit_scores", False), ("logit_scores_x", True)):
        routes[nm], router_info[nm] = logistic_router(
            router_features(P["train"], Xs["train"], use_x), w_tr,
            router_features(P["test"], Xs["test"], use_x),
            C=a.router_c, class_weight=cw, max_iter=a.router_max_iter,
            seed=cfg["seed"])
    router_rows = [route_diagnostics(r, win["test"], routes["centroid"], k,
                                     a.tag, nm, router_info[nm])
                   for nm, r in routes.items()]

    rows_ = np.arange(len(te))
    gmed = float(np.median(y["train"]))
    routed_const = np.array([float(np.median(y["train"][w_tr == h]))
                             if np.any(w_tr == h) else gmed for h in range(K)])
    systems = {"base": base["test"],
               "global_median": np.full(len(te), gmed),
               "heads_avg": P["test"].mean(1),
               "heads_oracle": P["test"][rows_, win["test"]],
               "cascade_oracle": casc_or}
    for nm, r in routes.items():
        suf = "" if nm == "centroid" else f"_{nm}"
        systems[f"routed_constants{suf}"] = routed_const[r]
        systems[f"heads_routed{suf}"] = P["test"][rows_, r]
    sys_rows = [{"fold": k, "variant": a.tag, "system": nm,
                 "mae": mae(p, y["test"]), "accuracy": acc(p, y["test"], tau),
                 "n_test": len(te)} for nm, p in systems.items()]

    pred_tbl = pd.DataFrame({"fold": k, "variant": a.tag, "row_idx": te,
                             "y_true_days": y["test"],
                             "pred_base_days": base["test"],
                             "winner_head": win["test"],
                             "routed_head": routes["centroid"],
                             "pred_cascade_oracle_days": casc_or})
    for nm, r in routes.items():
        pred_tbl[f"routed_head_{nm}"] = r
    for h in range(a.heads):                 # NaN for stages never reached
        pred_tbl[f"pred_head{h}_days"] = P["test"][:, h] if h < K else np.nan
    pred_tbl["pred_heads_avg_days"] = P["test"].mean(1)

    summary = {"fold": k, "variant": a.tag, "n_hard_train": n_hard,
               "n_heads": K, "skipped": False,
               "n_misclassified_test_base": int(
                   wrong_mask(base["test"], y["test"], tau).sum()),
               "n_heads_live_test": int(len(np.unique(win["test"])))}

    shap_res = None
    if a.shap:
        shap_res = explain_heads(model, heads, trunk, scalers, X[tr], X[te], a,
                                 cfg["seed"], device)
        drift = float(max(np.abs(shap_res["preds"][:, :-1] - P["test"]).max(),
                          np.abs(shap_res["preds"][:, -1] - base["test"]).max()))
        shap_res.update({"pred_drift": drift,
                         "long": shap_long(shap_res, te, y["test"], X[te],
                                           feature_names, routes, win["test"],
                                           k, a.tag)})
        summary.update({"shap_additivity_err_days": shap_res["additivity_err"],
                        "shap_pred_drift_days": drift})

    return {"stages": stages, "dyn": dyn, "systems": sys_rows,
            "preds": pred_tbl, "router": router_rows, "shap": shap_res,
            "npz": {"idx": te, "y_true": y["test"], "base": base["test"],
                    "heads": P["test"], "winner": win["test"],
                    "routes": routes}}, summary


# ----------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", default="results/cascade_heads")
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
    # the cascade (trunk always frozen)
    ap.add_argument("--heads", type=int, default=4,
                    help="maximum number of stages")
    ap.add_argument("--pool", default="nested", choices=["nested", "all"],
                    help="nested: stage k sees the rows of stage k-1 that head "
                         "k-1 still gets wrong; all: every training row head "
                         "k-1 gets wrong")
    ap.add_argument("--min-stage-rows", type=int, default=3)
    ap.add_argument("--delta", default="both", choices=["both", "weight"])
    ap.add_argument("--head-lr", type=float, default=1e-2)
    ap.add_argument("--delta-l2", type=float, default=0.0)
    ap.add_argument("--head-epochs", type=int, default=500)
    ap.add_argument("--disagree", type=float, default=0.5,
                    help="lambda on the disagreement with the base and every "
                         "earlier head; 0 = plain cascade")
    ap.add_argument("--disagree-cap", type=float, default=30.0)
    ap.add_argument("--latent-scale", default="std", choices=["std", "none"])
    ap.add_argument("--router-c", type=float, default=1.0)
    ap.add_argument("--router-class-weight", default="none",
                    choices=["none", "balanced"])
    ap.add_argument("--router-max-iter", type=int, default=2000)
    ap.add_argument("--shap", action="store_true")
    ap.add_argument("--shap-perm", type=int, default=48)
    ap.add_argument("--shap-background", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    a.tag = "cascade"

    if a.device.startswith("cuda") and not torch.cuda.is_available():
        print("warning: --device cuda but torch sees no GPU -- falling back to "
              "CPU", flush=True)
        a.device = "cpu"
    device = torch.device(a.device)
    out = Path(a.out); (out / "preds").mkdir(parents=True, exist_ok=True)
    if a.shap:
        (out / "shap").mkdir(exist_ok=True)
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
    print(f"cascade: <= {a.heads} stages, pool {a.pool}, trunk frozen, "
          f"lambda={a.disagree:g}, cap={a.disagree_cap:g} d\n", flush=True)

    acc_ = {k: [] for k in ("stages", "dyn", "systems", "preds", "router")}
    shap_long_, summaries = [], []
    t0 = time.perf_counter()
    for k, te in enumerate(folds):
        tr_outer = np.setdiff1d(np.arange(len(y_days)), te)
        res, summ = run_fold(k, tr_outer, te, X, y_days, is_preterm, cfg, a,
                             device, feature_names)
        summaries.append(summ)
        if res is None:
            print(f"fold {k}: {summ['n_hard_train']} hard rows -- skipped")
            continue
        for key in acc_:
            v = res[key]
            acc_[key].append(v if isinstance(v, pd.DataFrame)
                             else pd.DataFrame(v))
        hp = res["npz"]
        np.savez_compressed(out / "preds" / f"{a.tag}_f{k}.npz",
                            idx=hp["idx"], y_true=hp["y_true"],
                            base=hp["base"], heads=hp["heads"],
                            winner=hp["winner"],
                            **{f"route_{nm}": v
                               for nm, v in hp["routes"].items()})
        sh = res["shap"]
        if sh is not None:
            np.savez_compressed(
                out / "shap" / f"{a.tag}_f{k}.npz",
                values=sh["values"], base_values=sh["base_values"],
                stderr=sh["stderr"], preds=sh["preds"], idx=hp["idx"],
                y_true=hp["y_true"], X_raw=X[hp["idx"]], winner=hp["winner"],
                feature_names=np.asarray(feature_names),
                outputs=np.asarray([f"head{h}" for h in range(summ["n_heads"])]
                                   + ["base"]),
                **{f"route_{nm}": v for nm, v in hp["routes"].items()})
            shap_long_.append(sh["long"])
        s = {r["system"]: r for r in res["systems"]}
        st = [r for r in res["stages"] if r["split"] == "train"]
        print(f"fold {k}: {summ['n_heads']} heads, stage rows "
              f"{[r['n_rows'] for r in st]} fixed {[r['n_fixed'] for r in st]}"
              f"  |  base MAE {s['base']['mae']:.1f} -> routed "
              f"{s['heads_routed']['mae']:.1f} / logit+x "
              f"{s['heads_routed_logit_scores_x']['mae']:.1f}, cascade oracle "
              f"{s['cascade_oracle']['mae']:.1f}", flush=True)

    names = {"stages": "cascade_stages", "dyn": "training_dynamics",
             "systems": "systems", "preds": "test_predictions",
             "router": "router_diagnostics"}
    for key, nm in names.items():
        if acc_[key]:
            pd.concat(acc_[key], ignore_index=True).to_csv(out / f"{nm}.csv",
                                                           index=False)
    if shap_long_:
        pd.concat(shap_long_, ignore_index=True).to_csv(
            out / "shap_values.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "fold_summary.csv", index=False)
    if acc_["systems"]:
        agg = (pd.concat(acc_["systems"], ignore_index=True)
               .groupby("system", as_index=False)
               .agg(mae=("mae", "mean"), mae_sd=("mae", "std"),
                    accuracy=("accuracy", "mean")))
        agg.to_csv(out / "systems_summary.csv", index=False)
        print("\nPooled over folds (MAE in days):")
        for _, r in agg.sort_values("mae").iterrows():
            print(f"  {r['system']:<28} MAE {r['mae']:6.2f}  "
                  f"acc {r['accuracy']:.3f}")
    (out / "config.json").write_text(json.dumps(
        {**vars(a), "fold_val_idx": [f.tolist() for f in folds],
         "n": int(len(y_days))}, indent=2, default=str))
    print(f"\nwrote {out}  ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
