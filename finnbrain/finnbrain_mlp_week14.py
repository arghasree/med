#!/usr/bin/env python
"""
FinnBrain week 14: predict gestational age (RVKOT_YHD, weeks) with MLPs of
different depths.  Runs on a GPU if one is visible (--device auto), else CPU.

Rows and split are identical to the week-14 model in finnbrain_xgb.py:
  * women who answered >= 50% of the week-14 questionnaire and whose pregnancy
    is still ongoing at week 14 (GA > 14);
  * the same lock-box test set (20% of all IDs, stratified on preterm, seed 0).

Features: baseline variables (per5, per19_8, ABMI, smoking one-hot) + every
GW14 item.  The outcome and anything derived from it (preterm) and the clinical
variables with unclear timing (PE, rdiago244) are refused by an explicit check.

Missing data -- every step learned on the training rows of each fit only
------------------------------------------------------------------------
  1. Drop a column if > 60% missing (week 14: the 11 PRAQ items, ~80%) or
     constant.
  2. Columns > 5% missing (BNSQ22/23, AIS4/6/7, hassle3b/4b at week 14) get a
     0/1 "was missing" indicator; many of these look like skip-pattern items,
     where missing means "not applicable" rather than "unknown".
  3. Fill every remaining gap with the training median (items are ordinal, so
     the median is a valid answer on the scale).
  4. Standardize (mean 0, SD 1) with training statistics.

Model selection
---------------
  * Each config = (depth, width).  Depth = number of hidden layers
    (Linear -> ReLU -> Dropout); depth 0 is a linear model trained the same way.
  * Repeated stratified 5-fold CV on the development set.  Early stopping uses
    an inner 15% split of the fold's training rows, never the fold's test rows.
  * Final model per config: refit on the whole development set for the median
    best epoch count from CV, averaged over --final-seeds seeds.
  * Primary result = the config with the lowest CV MAE, scored once on the test
    set.  Test scores of the other depths are reported for description only;
    they must not be used to pick a depth.
  * Baselines on the same rows/preprocessing: ridge and the dev-set median.

Outputs: results_mlp/week14/

    python finnbrain_mlp_week14.py --data-dir ../data/FinnBrain_data
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import (RepeatedStratifiedKFold,
                                     StratifiedShuffleSplit, train_test_split)
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from finnbrain_xgb import (PRETERM_COL, PRETERM_WEEKS, TARGET, UNCERTAIN,  # noqa: E402
                           WAVE_ANSWERED_MIN, baseline_features, bootstrap_ci,
                           load, metrics)

LANDMARK = 14
WAVE = "GW14"
FORBIDDEN = {TARGET, PRETERM_COL, *UNCERTAIN}
CV_KEYS = ["mae", "rmse", "r2", "mae_preterm", "mae_term", "auroc", "pr_auc"]


# --------------------------------------------------------------------------
# Preprocessing (fit on training rows only)
# --------------------------------------------------------------------------

class Prep:
    def __init__(self, max_missing, indicator_min):
        self.max_missing, self.indicator_min = max_missing, indicator_min

    def fit(self, X):
        miss = X.isna().mean()
        nun = X.nunique(dropna=True)
        self.cols = X.columns[(miss <= self.max_missing) & (nun > 1)].tolist()
        self.dropped = sorted(set(X.columns) - set(self.cols))
        self.ind_cols = [c for c in self.cols if miss[c] > self.indicator_min]
        self.median = X[self.cols].median()
        Z = self._raw(X)
        self.mu, self.sd = Z.mean(0), Z.std(0)
        self.sd[self.sd == 0] = 1.0
        return self

    def _raw(self, X):
        V = X[self.cols].fillna(self.median).to_numpy(float)
        ind = X[self.ind_cols].isna().to_numpy(float)
        return np.hstack([V, ind])

    def transform(self, X):
        return ((self._raw(X) - self.mu) / self.sd).astype(np.float32)

    @property
    def feature_names(self):
        return self.cols + [f"{c}__missing" for c in self.ind_cols]


# --------------------------------------------------------------------------
# MLP
# --------------------------------------------------------------------------

def make_mlp(n_in, depth, width, dropout):
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.ReLU(), nn.Dropout(dropout)]
        d = width
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


DEVICE = torch.device("cpu")    # set in main() from --device


def _predict(net, X):
    """X: numpy array or a tensor already on DEVICE.  Returns numpy (CPU)."""
    net.eval()
    with torch.no_grad():
        Xt = X if torch.is_tensor(X) else torch.from_numpy(X).to(DEVICE)
        return net(Xt).squeeze(1).cpu().numpy()


def train_net(Xf, yf, cfg, a, seed, n_epochs, Xv=None, yv=None):
    """Train on (Xf, yf).  With a validation set: early stopping on val MAE and
    the best epoch's weights are restored.  y is standardized internally.
    All tensors live on DEVICE for the whole fit (data is small)."""
    torch.manual_seed(seed)
    y_mu, y_sd = float(yf.mean()), float(yf.std()) or 1.0
    net = make_mlp(Xf.shape[1], cfg["depth"], cfg["width"], a.dropout).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    Xt = torch.from_numpy(Xf).to(DEVICE)
    yt = torch.from_numpy(((yf - y_mu) / y_sd).astype(np.float32)).to(DEVICE)
    if Xv is not None:
        Xvt = torch.from_numpy(Xv).to(DEVICE)
        yvt = torch.from_numpy(np.asarray(yv, np.float32)).to(DEVICE)
    best, best_ep, best_state, bad = np.inf, n_epochs, None, 0
    for ep in range(1, n_epochs + 1):
        net.train()
        perm = torch.randperm(len(Xt), generator=g, device=DEVICE)
        for i in range(0, len(perm), a.batch_size):
            b = perm[i:i + a.batch_size]
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(net(Xt[b]).squeeze(1), yt[b])
            loss.backward()
            opt.step()
        if Xv is not None:
            net.eval()
            with torch.no_grad():
                v = float((net(Xvt).squeeze(1) * y_sd + y_mu - yvt).abs().mean())
            if v < best - 1e-4:
                best, best_ep, bad = v, ep, 0
                best_state = {k: t.detach().clone() for k, t in net.state_dict().items()}
            else:
                bad += 1
                if bad >= a.patience:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    return (lambda X: _predict(net, X) * y_sd + y_mu), best_ep


def fit_mlp_es(Xtr, ytr, cfg, a, seed):
    """One CV fit: preprocessing on the fold's training rows, early stopping on
    an inner stratified 15% of them."""
    prep = Prep(a.max_missing, a.indicator_min).fit(Xtr)
    strat = (ytr < PRETERM_WEEKS).astype(int)
    fi, ei = next(StratifiedShuffleSplit(1, test_size=0.15, random_state=seed)
                  .split(Xtr, strat))
    Z = prep.transform(Xtr)
    pred_fn, best_ep = train_net(Z[fi], ytr[fi], cfg, a, seed, a.max_epochs,
                                 Z[ei], ytr[ei])
    return (lambda X: pred_fn(prep.transform(X))), best_ep


def fit_mlp_final(Xd, yd, cfg, a, n_epochs):
    """Refit on all development rows for a fixed epoch count; average seeds."""
    prep = Prep(a.max_missing, a.indicator_min).fit(Xd)
    Z = prep.transform(Xd)
    fns = [train_net(Z, yd, cfg, a, a.seed + 1000 + s, n_epochs)[0]
           for s in range(a.final_seeds)]
    return lambda X: np.mean([f(prep.transform(X)) for f in fns], axis=0)


def fit_ridge(Xtr, ytr, a):
    prep = Prep(a.max_missing, a.indicator_min).fit(Xtr)
    m = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(prep.transform(Xtr), ytr)
    return lambda X: m.predict(prep.transform(X))


# --------------------------------------------------------------------------
# CV on the development set
# --------------------------------------------------------------------------

def summarize_oof(y, oof):
    per_rep = [metrics(y, oof[r]) for r in range(oof.shape[0])]
    out = {}
    for k in CV_KEYS:
        v = [pr[k] for pr in per_rep]
        out[f"cv_{k}"] = float(np.mean(v))
        out[f"cv_{k}_sd_repeats"] = float(np.std(v))
    return out


def cv_all(Xd, yd, configs, a):
    strat = (yd < PRETERM_WEEKS).astype(int)
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=a.cv_repeats,
                                          random_state=a.seed).split(Xd, strat))
    rows, oofs = [], {}
    models = [("median", None), ("ridge", None)] + [(c["name"], c) for c in configs]
    for name, cfg in models:
        t0 = time.time()
        oof = np.zeros((a.cv_repeats, len(yd)))
        epochs, fold_mae = [], []
        for si, (tr, te) in enumerate(splits):
            Xtr, ytr, Xte = Xd.iloc[tr], yd[tr], Xd.iloc[te]
            if name == "median":
                p = np.full(len(te), np.median(ytr))
            elif name == "ridge":
                p = fit_ridge(Xtr, ytr, a)(Xte)
            else:
                fn, ep = fit_mlp_es(Xtr, ytr, cfg, a, a.seed + si)
                p = fn(Xte)
                epochs.append(ep)
            oof[si // 5, te] = p
            fold_mae.append(mean_absolute_error(yd[te], p))
        row = {"model": name,
               "depth": cfg["depth"] if cfg else np.nan,
               "width": cfg["width"] if cfg else np.nan,
               **summarize_oof(yd, oof),
               "cv_mae_fold_sd": float(np.std(fold_mae)),
               "median_best_epoch": int(np.median(epochs)) if epochs else np.nan,
               "best_epochs": json.dumps(epochs)}
        rows.append(row)
        oofs[name] = oof.mean(0)
        print(f"  {name:10s} cv MAE {row['cv_mae']:.3f} (+/- {row['cv_mae_sd_repeats']:.3f})"
              f"  AUROC {row['cv_auroc']:.3f}"
              + (f"  median epoch {row['median_best_epoch']}" if epochs else "")
              + f"  ({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(rows), oofs


# --------------------------------------------------------------------------
# Figure
# --------------------------------------------------------------------------

def depth_figure(cv, test, out):
    import matplotlib.pyplot as plt
    import viz_style as vs
    t = vs.apply("light")
    mlp = cv[cv.model.str.startswith("mlp")].copy()
    widths = sorted(mlp.width.unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, label in [(axes[0], "mae", "MAE (weeks), lower is better"),
                           (axes[1], "auroc", "AUROC for preterm, higher is better")]:
        for wi, w in enumerate(widths):
            s = mlp[mlp.width == w].sort_values("depth")
            c = t["series"][wi]
            ax.errorbar(s.depth, s[f"cv_{key}"], yerr=s[f"cv_{key}_sd_repeats"], color=c,
                        marker="o", capsize=3, label=f"MLP width {int(w)} (dev CV)")
            for d, v in zip(s.depth, s[f"cv_{key}"]):
                ax.annotate(f"{v:.3f}", (d, v), xytext=(0, 7), textcoords="offset points",
                            ha="center", fontsize=7, color=t["secondary"])
        for name, ls in [("ridge", "--"), ("median", ":")]:
            v = cv.loc[cv.model == name, f"cv_{key}"].iloc[0]
            if np.isfinite(v):
                ax.axhline(v, color=t["muted"], lw=1, ls=ls)
                ax.text(ax.get_xlim()[1], v, f" {name} {v:.3f}", va="center",
                        fontsize=7, color=t["secondary"])
        ax.set_xticks(sorted(mlp.depth.unique()))
        ax.set_xlabel("number of hidden layers")
        ax.set_title(label, fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Week 14: MLP depth vs development-set CV performance "
                 "(error bars = SD over CV repeats)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    tab = mlp[["model", "depth", "width", "cv_mae", "cv_mae_sd_repeats", "cv_auroc",
               "cv_auroc_sd_repeats"]].merge(
        test[["model", "mae", "auroc"]].rename(columns={"mae": "test_mae",
                                                        "auroc": "test_auroc"}),
        on="model", how="left")
    vs.save(fig, out / "figures", "mlp_depth_cv", tab)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", default=str(HERE.parent / "data" / "FinnBrain_data"))
    ap.add_argument("--out", default=str(HERE / "results_mlp" / "week14"))
    ap.add_argument("--depths", type=int, nargs="+", default=[1, 2, 3, 4, 6])
    ap.add_argument("--widths", type=int, nargs="+", default=[64])
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--max-epochs", type=int, default=500)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--max-missing", type=float, default=0.6,
                    help="drop a column if more than this share is missing (train rows)")
    ap.add_argument("--indicator-min", type=float, default=0.05,
                    help="add a missing indicator if more than this share is missing")
    ap.add_argument("--cv-repeats", type=int, default=3)
    ap.add_argument("--final-seeds", type=int, default=5)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--device", default="auto",
                    help="auto (cuda if available), cuda, or cpu")
    a = ap.parse_args()

    t0 = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.random.seed(a.seed)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.n_jobs)
    global DEVICE
    if a.device == "auto":
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.device == "cuda" and not torch.cuda.is_available():
        sys.exit("--device cuda requested but no GPU is visible")
    DEVICE = torch.device(a.device)
    # reproducible GPU matmuls (needs CUBLAS_WORKSPACE_CONFIG, set in the job script)
    torch.use_deterministic_algorithms(True, warn_only=True)
    gpu_name = torch.cuda.get_device_name(0) if a.device == "cuda" else None
    print(f"device: {a.device}" + (f" ({gpu_name})" if gpu_name else ""), flush=True)

    # --- rows: identical to finnbrain_xgb.py, landmark 14 ---
    other, waves = load(a.data_dir)
    ga = other[TARGET]
    pre_all = (ga < PRETERM_WEEKS).astype(int)
    _, test_ids = train_test_split(other.index.to_numpy(), test_size=a.test_size,
                                   stratify=pre_all, random_state=a.seed)
    answered = waves[WAVE].notna().mean(1) >= WAVE_ANSWERED_MIN
    elig = other.index[answered & (ga > LANDMARK)]

    base = baseline_features(other, include_uncertain=False)
    X = pd.concat([base, waves[WAVE]], axis=1).loc[elig]
    leak = FORBIDDEN & set(X.columns)
    if leak:
        sys.exit(f"outcome-derived / uncertain columns in the features: {sorted(leak)}")
    y = ga.loc[elig].to_numpy()
    is_test = X.index.isin(list(test_ids))
    Xd, yd, Xt, yt = X[~is_test], y[~is_test], X[is_test], y[is_test]
    flow = {"all": len(other), "answered_week14": int(answered.sum()),
            "answered_and_ongoing": len(elig),
            "dev": len(yd), "dev_preterm": int((yd < PRETERM_WEEKS).sum()),
            "test": len(yt), "test_preterm": int((yt < PRETERM_WEEKS).sum()),
            "n_candidate_features": X.shape[1]}
    print(f"week 14 rows: {flow}", flush=True)

    # --- preprocessing as fit on the whole dev set (for the record) ---
    prep = Prep(a.max_missing, a.indicator_min).fit(Xd)
    miss = Xd.isna().mean()
    prep_info = {
        "dropped": {c: round(float(miss[c]), 4) for c in prep.dropped},
        "missing_indicator": {c: round(float(miss[c]), 4) for c in prep.ind_cols},
        "n_input_features": len(prep.feature_names),
        "n_kept_items": len(prep.cols),
        "median_imputed_any_missing": int((miss[prep.cols] > 0).sum()),
    }
    (out / "preprocessing.json").write_text(json.dumps(prep_info, indent=2))
    print(f"dev-set preprocessing: dropped {len(prep.dropped)}, "
          f"indicators for {len(prep.ind_cols)} -> {len(prep.feature_names)} inputs",
          flush=True)

    # --- CV ---
    configs = [{"name": f"mlp_d{d}_w{w}", "depth": d, "width": w}
               for w in a.widths for d in a.depths]
    print(f"\nCV: 5 folds x {a.cv_repeats} repeats, {len(configs)} MLP configs", flush=True)
    cv, oofs = cv_all(Xd, yd, configs, a)
    cv.to_csv(out / "cv_results.csv", index=False)
    mlp_cv = cv[cv.model.str.startswith("mlp")]
    best_name = mlp_cv.sort_values("cv_mae").iloc[0].model
    print(f"\nselected by CV MAE: {best_name}", flush=True)
    pd.DataFrame({"ID": Xd.index, "ga_true": yd, "oof_ridge": oofs["ridge"],
                  "oof_best_mlp": oofs[best_name]}).to_csv(
        out / "dev_oof_predictions.csv", index=False)

    # --- final fits and the test set ---
    preds = {"median": np.full(len(yt), np.median(yd)),
             "ridge": fit_ridge(Xd, yd, a)(Xt)}
    for c in configs:
        n_ep = int(mlp_cv.loc[mlp_cv.model == c["name"], "median_best_epoch"].iloc[0])
        preds[c["name"]] = fit_mlp_final(Xd, yd, c, a, max(n_ep, 1))(Xt)
    rows = []
    for name, p in preds.items():
        m = metrics(yt, p)
        if name != "median":
            m.update(bootstrap_ci(yt, p, a.n_boot, a.seed))
        rows.append({"model": name, "selected_by_cv": name == best_name, **m})
    test = pd.DataFrame(rows)
    test.to_csv(out / "test_results.csv", index=False)
    pd.DataFrame({"ID": Xt.index, "ga_true": yt,
                  "preterm_true": (yt < PRETERM_WEEKS).astype(int),
                  **{f"pred_{k}": v for k, v in preds.items()}}).to_csv(
        out / "test_predictions.csv", index=False)

    depth_figure(cv, test, out)
    (out / "config.json").write_text(json.dumps({
        **vars(a), "landmark": LANDMARK, "flow": flow, "selected": best_name,
        "forbidden_columns_checked": sorted(FORBIDDEN),
        "gpu": gpu_name, "torch": torch.__version__, "sklearn": sklearn.__version__,
        "pandas": pd.__version__, "python": sys.version.split()[0]}, indent=2,
        default=str))

    print("\n================ TEST SET ================")
    print(f"(test n={flow['test']}, preterm={flow['test_preterm']}); "
          f"primary result = {best_name} (chosen on dev CV); other rows descriptive only")
    for r in test.itertuples():
        ci = (f"  MAE CI [{r.mae_ci[0]:.2f}, {r.mae_ci[1]:.2f}]"
              f"  AUROC CI [{r.auroc_ci[0]:.2f}, {r.auroc_ci[1]:.2f}]"
              if isinstance(getattr(r, "mae_ci", None), list) else "")
        tag = " *" if r.selected_by_cv else "  "
        print(f"{tag}{r.model:12s} MAE {r.mae:.3f}  RMSE {r.rmse:.3f}  R2 {r.r2:+.3f}"
              f"  MAE-preterm {r.mae_preterm:.2f}  AUROC {r.auroc:.3f}{ci}")
    print(f"\ndone in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
