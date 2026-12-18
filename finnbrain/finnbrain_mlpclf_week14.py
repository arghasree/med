#!/usr/bin/env python
"""
FinnBrain week 14: MLP classifier, preterm (< 37 wk) vs term, with the cascade's
base architecture (mlp_8x6 = 6 hidden ReLU layers x 8 units) and training
settings (Adam, lr 1e-3, weight decay 1e-3, batch 128, <= 1000 epochs, early
stopping with patience 50 on the validation loss).  The regression head is
replaced by a single preterm logit trained with class-balanced BCE
(pos_weight = n_term / n_preterm in the training rows).

Rows / splits: as make_cascade_splits_week14.py (answered >= 50% of GW14,
GA > 14; shared lock-box test; stratified 20% of development rows = val), plus
--min-ga 32 (default): births before 32 wk are dropped, so preterm = 32..<37 wk.
Preprocessing: Prep from finnbrain_mlp_week14.py, fitted on train only
(drop > 60% missing / constant, missing indicators for > 5%, median fill,
standardize).  PCA is fitted on the train rows of that matrix.

Two models, each trained for --seeds seeds (probabilities averaged):
  * full -- MLP on all features.  Its decision surface lives in ~115 dims; the
            PCA figure shows the slice through the PC1-PC2 plane with all other
            PCs held at 0 (the training mean).  Points are projections, so they
            do not lie exactly on that slice -- read with the score
            distributions, which are exact.
  * pc2  -- the same MLP on PC1 + PC2 only.  Its boundary is exact in the plane.

Outputs: results_mlpclf/week14_ga32plus/
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from finnbrain_mlp_week14 import FORBIDDEN, LANDMARK, WAVE, Prep      # noqa: E402
from finnbrain_xgb import (PRETERM_WEEKS, TARGET, WAVE_ANSWERED_MIN,  # noqa: E402
                           baseline_features, load)
import viz_style as vs                                                 # noqa: E402
import matplotlib.pyplot as plt                                        # noqa: E402
from matplotlib.colors import LinearSegmentedColormap                  # noqa: E402

CMAP_P = LinearSegmentedColormap.from_list(
    "p", ["#2a78d6", "#9ec5f4", "#f0efec", "#f6b89c", "#eb6834"])


def make_net(n_in, width, depth):
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.ReLU()]
        d = width
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


def fit(Xtr, ytr, Xva, yva, a, seed):
    torch.manual_seed(seed)
    Xtr, Xva = torch.tensor(Xtr, dtype=torch.float32), torch.tensor(Xva, dtype=torch.float32)
    ytr, yva = torch.tensor(ytr, dtype=torch.float32), torch.tensor(yva, dtype=torch.float32)
    net = make_net(Xtr.shape[1], a.width, a.depth)
    pw = (ytr == 0).sum() / (ytr == 1).sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, weight_decay=a.wd)
    gen = torch.Generator().manual_seed(seed)
    best, best_state, bad, ep_best = float("inf"), copy.deepcopy(net.state_dict()), 0, 0
    for ep in range(a.epochs):
        net.train()
        for idx in torch.randperm(len(ytr), generator=gen).split(a.bs):
            loss = loss_fn(net(Xtr[idx]).squeeze(-1), ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            v = loss_fn(net(Xva).squeeze(-1), yva).item()
        if v < best:
            best, best_state, bad, ep_best = v, copy.deepcopy(net.state_dict()), 0, ep + 1
        else:
            bad += 1
            if bad >= a.patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, {"seed": seed, "best_epoch": ep_best, "best_val_loss": best}


def predict(nets, X):
    X = torch.tensor(np.asarray(X), dtype=torch.float32)
    with torch.no_grad():
        return np.mean([torch.sigmoid(n(X).squeeze(-1)).numpy() for n in nets], 0)


def metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"n": int(len(y)), "n_preterm": int(y.sum()),
            "roc_auc": float(roc_auc_score(y, p)),
            "average_precision": float(average_precision_score(y, p)),
            "prevalence": float(y.mean()),
            "balanced_accuracy": float(balanced_accuracy_score(y, yhat)),
            "sensitivity": float(tp / max(tp + fn, 1)),
            "specificity": float(tn / max(tn + fp, 1)),
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", default=str(HERE.parent / "data" / "FinnBrain_data"))
    ap.add_argument("--out", default=str(HERE / "results_mlpclf" / "week14_ga32plus"))
    ap.add_argument("--min-ga", type=float, default=32.0)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--val-size", type=float, default=0.2)
    ap.add_argument("--max-missing", type=float, default=0.6)
    ap.add_argument("--indicator-min", type=float, default=0.05)
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0, help="split seed")
    a = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fig_dir = out / "figures"
    t = vs.apply("light")
    c_term, c_pre = t["series"][0], t["series"][1]

    # ---------------- rows, splits (as make_cascade_splits_week14.py) -------
    other, waves = load(a.data_dir)
    ga = other[TARGET]
    pre_all = (ga < PRETERM_WEEKS).astype(int)
    _, test_ids = train_test_split(other.index.to_numpy(), test_size=a.test_size,
                                   stratify=pre_all, random_state=a.seed)
    answered = waves[WAVE].notna().mean(1) >= WAVE_ANSWERED_MIN
    elig = other.index[answered & (ga > LANDMARK) & (ga >= a.min_ga)]
    X = pd.concat([baseline_features(other, include_uncertain=False), waves[WAVE]],
                  axis=1).loc[elig]
    if FORBIDDEN & set(X.columns):
        sys.exit(f"outcome-derived columns in features: {sorted(FORBIDDEN & set(X.columns))}")
    y = pre_all.loc[elig].to_numpy()
    is_test = X.index.isin(list(test_ids))
    dev_idx = np.flatnonzero(~is_test)
    tr_idx, va_idx = train_test_split(dev_idx, test_size=a.val_size, stratify=y[dev_idx],
                                      random_state=a.seed)
    te_idx = np.flatnonzero(is_test)

    prep = Prep(a.max_missing, a.indicator_min).fit(X.iloc[tr_idx])
    Z = {k: prep.transform(X.iloc[i]) for k, i in (("train", tr_idx), ("val", va_idx),
                                                    ("test", te_idx))}
    Y = {"train": y[tr_idx], "val": y[va_idx], "test": y[te_idx]}
    pca = PCA(random_state=0).fit(Z["train"])
    S = {k: pca.transform(v) for k, v in Z.items()}
    evr = pca.explained_variance_ratio_
    flow = {k: {"n": int(len(v)), "preterm": int(v.sum())} for k, v in Y.items()}
    print(f"rows {flow}; features {Z['train'].shape[1]}")

    # ---------------- train -------------------------------------------------
    nets, res = {}, {}
    for key, get in [("full", lambda k: Z[k]), ("pc2", lambda k: S[k][:, :2])]:
        runs = [fit(get("train"), Y["train"], get("val"), Y["val"], a, s) for s in range(a.seeds)]
        nets[key] = [r[0] for r in runs]
        per_seed = []
        for (net, info) in runs:
            info.update({f"{k}_auc": float(roc_auc_score(Y[k], predict([net], get(k))))
                         for k in ("train", "val", "test")})
            per_seed.append(info)
        res[key] = {"per_seed": per_seed,
                    **{k: metrics(Y[k], predict(nets[key], get(k))) for k in ("train", "val", "test")}}
        print(key, {k: round(res[key][k]["roc_auc"], 3) for k in ("train", "val", "test")},
              "best epochs", [r["best_epoch"] for r in per_seed])

    P = {key: {k: predict(nets[key], Z[k] if key == "full" else S[k][:, :2])
               for k in ("train", "val", "test")} for key in nets}
    pd.DataFrame({"ID": np.r_[X.index[tr_idx], X.index[va_idx], X.index[te_idx]],
                  "split": sum([[k] * len(Y[k]) for k in ("train", "val", "test")], []),
                  "ga": np.r_[ga.loc[X.index[tr_idx]], ga.loc[X.index[va_idx]],
                              ga.loc[X.index[te_idx]]],
                  "preterm": np.r_[Y["train"], Y["val"], Y["test"]],
                  "PC1": np.r_[S["train"][:, 0], S["val"][:, 0], S["test"][:, 0]],
                  "PC2": np.r_[S["train"][:, 1], S["val"][:, 1], S["test"][:, 1]],
                  "p_full": np.r_[P["full"]["train"], P["full"]["val"], P["full"]["test"]],
                  "p_pc2": np.r_[P["pc2"]["train"], P["pc2"]["val"], P["pc2"]["test"]]}
                 ).to_csv(out / "predictions.csv", index=False)
    summary = {"config": vars(a), "flow": flow, "n_features": int(Z["train"].shape[1]),
               "pc1_pc2_explained_var": [float(evr[0]), float(evr[1])], **res}
    (out / "results.json").write_text(json.dumps(summary, indent=2))

    # ======================= figures =======================================
    cohort = f"GA >= {a.min_ga:g} wk; preterm = {a.min_ga:g}-<{PRETERM_WEEKS:g} wk"
    arch = f"MLP {a.depth}x{a.width}"
    splits = [("Training", "train"), ("Validation", "val"), ("Test", "test")]
    allS = np.r_[S["train"][:, :2], S["val"][:, :2], S["test"][:, :2]]
    lo, hi = np.percentile(allS, 0.5, 0), np.percentile(allS, 99.8, 0)
    pad = 0.08 * (hi - lo); lo, hi = lo - pad, hi + pad
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 300), np.linspace(lo[1], hi[1], 300))
    grid2 = np.c_[gx.ravel(), gy.ravel()]
    # full model on the PC1-PC2 plane: x = PC-scores @ components + mean (other PCs = 0)
    grid_full = grid2 @ pca.components_[:2] + pca.mean_
    surfaces = {"pc2": predict(nets["pc2"], grid2).reshape(gx.shape),
                "full": predict(nets["full"], grid_full).reshape(gx.shape)}
    titles = {"pc2": f"{arch} trained on PC1 + PC2 only (exact boundary)",
              "full": f"{arch} trained on all {Z['train'].shape[1]} features: slice through "
                      "the PC1-PC2 plane (other PCs = 0)"}

    for key in ("pc2", "full"):
        gp = surfaces[key]
        fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), sharex=True, sharey=True)
        for ax, (name, k) in zip(axes, splits):
            cf = ax.contourf(gx, gy, gp, levels=np.linspace(0, 1, 21), cmap=CMAP_P, alpha=0.55,
                             vmin=0, vmax=1)
            if gp.min() < 0.5 < gp.max():
                cs = ax.contour(gx, gy, gp, levels=[0.5], colors=[t["primary"]], linewidths=1.6)
                ax.clabel(cs, fmt={0.5: "P = 0.5"}, fontsize=7.5)
            s, yy = S[k], Y[k]
            ax.scatter(s[yy == 0, 0], s[yy == 0, 1], s=7, alpha=0.45, color=c_term, linewidths=0,
                       label=f"term (n={int((yy == 0).sum())})")
            ax.scatter(s[yy == 1, 0], s[yy == 1, 1], s=28, marker="^", color=c_pre,
                       edgecolors=t["surface"], linewidths=0.6,
                       label=f"preterm (n={int(yy.sum())})")
            m = res[key][k]
            ax.set_title(f"{name}: ROC AUC {m['roc_auc']:.3f}, sens {m['sensitivity']:.2f}, "
                         f"spec {m['specificity']:.2f}", fontsize=10)
            ax.set_xlabel(f"PC1 ({100 * evr[0]:.1f}% of variance)")
            ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
            ax.legend(fontsize=8, loc="upper left")
        axes[0].set_ylabel(f"PC2 ({100 * evr[1]:.1f}% of variance)")
        cb = fig.colorbar(cf, ax=axes, fraction=0.02, pad=0.01, ticks=[0, 0.25, 0.5, 0.75, 1])
        cb.set_label(f"P(preterm), mean of {a.seeds} seeds")
        fig.suptitle(f"Week 14 {titles[key]}\n({cohort}; points are each woman's PC1/PC2 "
                     "projection; metrics are the model's real predictions)",
                     x=0.06, y=1.06, ha="left", fontsize=11.5, fontweight="semibold")
        vs.save(fig, fig_dir, f"decision_boundary_pca_{key}",
                pd.DataFrame({"PC1": gx.ravel(), "PC2": gy.ravel(), "p_preterm": gp.ravel()}))

    # score distributions: rows = model, cols = split
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.4))
    for r, key in enumerate(("full", "pc2")):
        # scores cluster tightly around 0.5: zoom to the range this model actually uses
        allp = np.concatenate([P[key][k] for _, k in splits])
        half = max(np.abs(np.percentile(allp, [0.5, 99.5]) - 0.5).max(), 1e-3) * 1.1
        bins = np.linspace(0.5 - half, 0.5 + half, 31)
        for c, (name, k) in enumerate(splits):
            ax, p, yy = axes[r, c], np.clip(P[key][k], bins[0], bins[-1]), Y[k]
            for cls, col, lab in [(0, c_term, "term"), (1, c_pre, "preterm")]:
                ax.hist(p[yy == cls], bins=bins, density=True, histtype="stepfilled", alpha=0.35,
                        color=col)
                ax.hist(p[yy == cls], bins=bins, density=True, histtype="step", lw=1.6, color=col,
                        label=f"{lab} (n={int((yy == cls).sum())}, "
                              f"median {np.median(p[yy == cls]):.3f})")
            ax.axvline(0.5, color=t["muted"], lw=0.9, ls="--")
            m = res[key][k]
            lab = f"all {Z['train'].shape[1]} features" if key == "full" else "PC1 + PC2"
            ax.set_title(f"{arch}, {lab} -- {name}\nROC AUC {m['roc_auc']:.3f}, "
                         f"bal. acc {m['balanced_accuracy']:.2f}", fontsize=9.5)
            ax.legend(fontsize=7.5, loc="upper left")
            ax.set_xlim(bins[0], bins[-1])
            if c == 0:
                ax.set_ylabel("density")
            ax.set_xlabel(f"predicted P(preterm)  (axis zoomed to 0.5 +/- {half:.3f})")
    fig.suptitle(f"Week 14 {arch} classifier: score distributions by class ({cohort})",
                 x=0.06, ha="left", fontsize=12, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    vs.save(fig, fig_dir, "score_distributions",
            pd.read_csv(out / "predictions.csv")[["ID", "split", "preterm", "p_full", "p_pc2"]])

    # ROC
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, key in zip(axes, ("full", "pc2")):
        for (name, k), col in zip(splits, t["series"][:3]):
            fpr, tpr, _ = roc_curve(Y[k], P[key][k])
            ax.plot(fpr, tpr, color=col, label=f"{name}: AUC {res[key][k]['roc_auc']:.3f}")
        ax.plot([0, 1], [0, 1], color=t["muted"], lw=0.8, ls="--")
        ax.set_title(f"{arch}, {'all features' if key == 'full' else 'PC1 + PC2'}", fontsize=10)
        ax.set_xlabel("1 - specificity"); ax.legend(fontsize=8, loc="lower right")
        ax.set_aspect("equal")
    axes[0].set_ylabel("sensitivity")
    fig.suptitle(f"Week 14 {arch} classifier: ROC ({cohort})", x=0.06, ha="left",
                 fontsize=12, fontweight="semibold")
    fig.tight_layout()
    vs.save(fig, fig_dir, "roc", None)

    print(json.dumps({k: {s: res[k][s] for s in ("train", "val", "test")} for k in res},
                     indent=2))


if __name__ == "__main__":
    main()
