#!/usr/bin/env python
"""PCA of the LATENT space - the penultimate layer, the vector the output node
actually reads - one panel per weighted-loss cell.

The question here is not "how well does cell X score" (w1-w8 answer that) but
"did re-weighting the loss change the REPRESENTATION, or only the readout".
Those are different claims and they look different on the page:

  * readout only  - the cloud keeps its shape and the iso-prediction contours
    slide across it. This is doc section 9's degenerate case in another guise:
    the network learned the same thing and the objective moved the decision.
  * representation - the cloud itself reorganises, and preterm rows pull apart
    from term rows along a direction the neutral model did not have.

Why this refits instead of loading checkpoints
----------------------------------------------
cv_weighted.py writes predictions, not weights, so there is no saved network to
hook. Everything is reconstructed from <dir>/config.json - same architecture,
hyper-parameters, seed, fold indices, per-cell objective - and in fold mode
every refit is checked against the stored preds/*.npz. If that check does not
come back at ~1e-12 days these are not the networks the sweep scored, and the
run says so loudly rather than drawing a picture of a different model.

Two fit modes, because "the model" is really five models
--------------------------------------------------------
  --fit fold (default)  the CV models themselves. One PCA per (cell, fold),
      fitted on that fold's TRAINING-row latents and applied to its held-out
      rows: out-of-sample, and the same keep-the-scored-rows-out rule the
      scalers follow in data_preprocess. Fold k and fold j are separate
      networks whose hidden units have no correspondence, so their scores are
      never pooled into one panel; --folds all writes one figure per fold.
  --fit full            one model per cell refit on all 135 rows (same inner
      15% early-stopping split). One basis, every row, easiest to read - but
      the latents are in-sample, so it is geometry, not evidence.

What is comparable, and what is not
-----------------------------------
Nothing coordinate-wise. PC1 of one cell is not PC1 of another; across folds
not even the latent units correspond. What IS comparable is each cloud read
against its own contours: the contours are exact, because train.py's output
node is a single un-activated Linear, so its restriction to the (PC1, PC2)
plane is affine and reads directly in days.

A component's sign is arbitrary, so it is pinned rather than left to chance:
--orient pred (default) flips each of the first two components so that moving
in the + direction raises the predicted gestational age. The rule used is
written into the caption and both CSVs, because comparing panels drawn under
different orientation rules is meaningless.

This script submits nothing. Run it under Slurm (see run_pca_latent.sh):
  python pca_latent.py --dir results/weighted --fit full
  python pca_latent.py --dir results/weighted --fit fold --folds all
  python pca_latent.py --dir results/weighted --cells om1_R1_s3_neutral om1.5_R1.5_s7
  python pca_latent.py --dir results/weighted --from-cache --color ga
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

import viz_style as vs
from data_preprocess import (load_raw, make_preterm_label, _fit_scale,
                             _apply_features, _apply_target,
                             inverse_transform_gestational_age,
                             TARGET_COLUMN, DEFAULT_DATA_DIR)
from train import GestationalAgeMLP, train as train_model, set_seed, predict_scaled
from preterm_loss import ab_from_ratio, preterm_weights, make_objective
from cv_weighted import build_grid
from visualize import extract_penultimate_features, output_affine_in_pc_days


# --------------------------------------------------------------- naming --
def cell_name(om, R, s):
    """Exactly cv_weighted.py's naming, so cells line up with preds/ and the CSVs."""
    neutral = (om == 1.0 and R == 1.0)
    return f"om{om:g}_R{R:g}_s{s:g}" + ("_neutral" if neutral else "")


def latent_layer_name(depth):
    """train.py's net is depth x (Linear, ReLU, Dropout) then Linear(hidden, 1),
    so the output node reads net.{3*depth-1} - the last Dropout, an identity in
    eval mode. Same rule as visualize.penultimate_layer_name, which wants a
    checkpoint dict there is none of here.
    """
    return f"net.{3 * depth - 1}"


# ---------------------------------------------------- the output node --
class _Arr:
    """Numpy array wearing the three tensor methods the affine helper calls."""
    def __init__(self, v): self.v = v
    def detach(self): return self
    def cpu(self): return self
    def numpy(self): return self.v


class LinearView:
    """Just enough of a model for visualize.output_affine_in_pc_days: it reaches
    for `model.net[-1].weight` and `.bias` and nothing else.

    This is what lets a figure be redrawn from the cached npz with no live
    network around, which is the reason the output node is cached beside Z.
    """
    class _L:
        def __init__(self, w, b):
            self.weight = _Arr(np.asarray(w, dtype=float).reshape(1, -1))
            self.bias = _Arr(np.asarray([float(b)], dtype=float))

    def __init__(self, w, b):
        self.net = [LinearView._L(w, b)]


# ------------------------------------------------------------------ fit --
def fit_model(X, y_days, tr, inner_val, cfg, device, objective, tau, om, s):
    """cv_weighted.fit_one, handing back the model and its scalers.

    Deliberately a mirror rather than a call: fit_one returns predictions only,
    and the object it discards is the whole subject of this script. Every line
    that touches the fit - which rows the scalers see, how the weights are
    built, the seeding order, the train_model arguments - is kept identical,
    because a differently seeded network has a different latent space and there
    would be no way to tell from the picture.
    """
    nf = X.shape[1]
    scalers = _fit_scale(X[tr], y_days[tr], single_scaler=False,
                         scale_target=True, n_features=nf)[2]

    def prep(idx):
        return (torch.tensor(_apply_features(X[idx], scalers, nf), dtype=torch.float32,
                             device=device),
                torch.tensor(_apply_target(y_days[idx], scalers, True),
                             dtype=torch.float32, device=device))

    Xtr, ytr = prep(tr)
    Xiv, yiv = prep(inner_val)
    tensors = {"X_train": Xtr, "y_train": ytr, "X_val": Xiv, "y_val": yiv}
    if objective is not None:
        tensors["w_train"] = preterm_weights(
            torch.tensor(y_days[tr], dtype=torch.float32, device=device), om, s, tau)
        tensors["w_val"] = preterm_weights(
            torch.tensor(y_days[inner_val], dtype=torch.float32, device=device),
            om, s, tau)

    set_seed(cfg["seed"])
    model = GestationalAgeMLP(nf, hidden=cfg["width"], n_layers=cfg["depth"],
                              dropout=cfg["dropout"]).to(device)
    _, info = train_model(model, tensors, device,
                          epochs=cfg["epochs"], batch_size=cfg["batch_size"],
                          lr=cfg["lr"], patience=cfg["patience"],
                          lr_patience=cfg["lr_patience"],
                          early_stop=cfg["early_stop"], seed=cfg["seed"],
                          verbose_every=0, objective=objective)
    model.eval()
    return model, scalers, info


def latents_and_preds(model, X_rows, scalers, nf, layer, device):
    """Penultimate activations (dropout off) and predictions in days, same rows."""
    Xs = _apply_features(X_rows, scalers, nf)
    Z = extract_penultimate_features(model, Xs, layer, device=str(device))
    p = inverse_transform_gestational_age(predict_scaled(model, Xs, device),
                                          scalers["target_scaler"])
    return np.asarray(Z, dtype=float), np.asarray(p, dtype=float).ravel()


# ---------------------------------------------------------------- cache --
def cache_path(d, cell, tag):
    return d / "latent" / f"{cell}__{tag}.npz"


# ------------------------------------------------------------------ PCA --
def project(Z_all, fit_mask, standardize, seed):
    """Fit the rotation on `fit_mask` rows only, then project everything.

    With 8 latent dimensions and ~27 held-out rows, a PCA fitted on the rows
    you are about to look at will flatter them; this is the same rule the
    scalers follow in data_preprocess, for the same reason.
    """
    Zf = Z_all[fit_mask]
    scaler = None
    if standardize:
        scaler = StandardScaler().fit(Zf)
        Zf, Z_all = scaler.transform(Zf), scaler.transform(Z_all)
    pca = PCA(n_components=min(Zf.shape), random_state=seed).fit(Zf)
    return pca, pca.transform(Z_all), scaler


def orient(scores, slopes, mode):
    """Pin the arbitrary per-component sign. Returns (scores, slopes, flips)."""
    flips = np.ones(scores.shape[1])
    if mode == "pred":
        for i in (0, 1):
            if i < scores.shape[1] and i < len(slopes) and slopes[i] < 0:
                flips[i] = -1.0
    return scores * flips, [sl * flips[i] for i, sl in enumerate(slopes)], flips


# ---------------------------------------------------------------- panel --
def panel(ax, sc, y_true, pt, shown, t, title, evr, slopes, intercept, tau,
          color_mode, iso, grey_others, ga_range):
    """One cell's latent plane: the cloud, and the model's own contours in days."""
    x, y = sc[:, 0], sc[:, 1]
    px, py = 0.08 * max(np.ptp(x), 1e-9), 0.08 * max(np.ptp(y), 1e-9)
    xlim, ylim = (x.min() - px, x.max() + px), (y.min() - py, y.max() + py)

    if iso and float(np.hypot(slopes[0], slopes[1])) > 1e-9:
        gx, gy = np.meshgrid(np.linspace(*xlim, 80), np.linspace(*ylim, 80))
        days = intercept + gx * slopes[0] + gy * slopes[1]
        levels = np.arange(np.floor(days.min() / 5) * 5,
                           np.ceil(days.max() / 5) * 5 + 1e-9, 5)
        if len(levels) >= 2:
            cs = ax.contour(gx, gy, days, levels=levels, colors=t["grid"],
                            linewidths=0.9, zorder=1)
            ax.clabel(cs, cs.levels[::2], fmt="%.0f", fontsize=7, colors=t["muted"])
        # tau is the only level with a clinical meaning, so it is drawn heavier
        if days.min() < tau < days.max():
            ax.contour(gx, gy, days, levels=[tau], colors=[t["muted"]],
                       linewidths=1.4, linestyles=":", zorder=2)

    if grey_others and (~shown).any():
        ax.scatter(x[~shown], y[~shown], s=14, color=t["grid"], zorder=3,
                   label="training rows")

    handle = None
    if color_mode == "ga":
        handle = ax.scatter(x[shown], y[shown], c=y_true[shown], cmap=vs.CMAP_SEQ,
                            s=34, edgecolors=t["surface"], linewidths=0.6, zorder=4,
                            vmin=ga_range[0], vmax=ga_range[1])
        ax.scatter(x[shown & pt], y[shown & pt], s=94, facecolors="none",
                   edgecolors=t["series"][1], linewidths=1.0, zorder=5)
    else:
        ax.scatter(x[shown & ~pt], y[shown & ~pt], s=32, color=t["series"][0],
                   alpha=0.8, edgecolors=t["surface"], linewidths=0.7, zorder=4,
                   label="term")
        ax.scatter(x[shown & pt], y[shown & pt], s=36, color=t["series"][1],
                   alpha=0.9, edgecolors=t["surface"], linewidths=0.7, zorder=5,
                   label="preterm")

    ax.set_xlim(xlim); ax.set_ylim(ylim)
    ax.set_title(title, fontsize=9.5, color=t["secondary"])
    ax.text(0.03, 0.03,
            f"PC1 {evr[0]:.0%} / PC2 {evr[1]:.0%} of latent variance\n"
            f"{slopes[0]:+.1f} d per PC1 unit,  {slopes[1]:+.1f} d per PC2",
            transform=ax.transAxes, fontsize=7.5, va="bottom", color=t["secondary"])
    return handle


# ------------------------------------------------------------- gather --
def gather(a, d, cfg, cells, X, y_days, is_preterm, folds, device, layer, tau):
    """Refit what is needed; one record per (cell, fold-or-full).

    Each record carries the latents, the rows they belong to, the output node,
    and - in fold mode - the reproduction check against the stored predictions.
    """
    nf, n = X.shape[1], len(y_days)
    recs, t0 = [], time.perf_counter()
    for ci, cell in enumerate(cells):
        om, R, s = cell["omega"], cell["ratio"], cell["softness"]
        name = cell_name(om, R, s)
        aa, bb = ab_from_ratio(R)
        objective = None if (om == 1.0 and R == 1.0) else make_objective(aa, bb)

        if a.fit == "full":
            jobs = [("full", np.arange(n), None)]
        else:
            jobs = [(f"f{k}", np.setdiff1d(np.arange(n), va), va)
                    for k, va in enumerate(folds)
                    if a.folds == "all" or k == int(a.folds)]

        for tag, tr_outer, va in jobs:
            path = cache_path(d, name, tag)
            if a.from_cache and path.exists():
                z = np.load(path)
                recs.append({"cell": name, "tag": tag, **{k: z[k] for k in z.files}})
                continue

            if cfg["early_stop"]:
                tr, inner_val = train_test_split(
                    tr_outer, test_size=a.inner_val, random_state=cfg["seed"],
                    stratify=is_preterm[tr_outer])
            else:
                tr, inner_val = tr_outer, np.array([], dtype=int)

            model, scalers, _ = fit_model(X, y_days, tr, inner_val, cfg, device,
                                          objective, tau, om, s)
            rows = np.arange(n)                    # every row, labelled by in_fit
            Z, pred = latents_and_preds(model, X[rows], scalers, nf, layer, device)

            lin = model.net[-1]
            rec = {"cell": name, "tag": tag, "idx": rows, "Z": Z,
                   "y_true": y_days[rows], "y_pred": pred,
                   "in_fit": np.isin(rows, tr_outer),
                   "w_out": lin.weight.detach().cpu().numpy().ravel(),
                   "b_out": float(lin.bias.detach().cpu().numpy()[0]),
                   "target_min_days": float(scalers["target_scaler"].data_min_[0]),
                   "target_max_days": float(scalers["target_scaler"].data_max_[0]),
                   "repro_max_abs_d": np.nan}

            # did this refit reproduce the sweep? fold mode can be checked
            # against what cv_weighted.py wrote; a full refit has no counterpart
            ref = d / "preds" / f"{name}_{tag}.npz"
            if va is not None and ref.exists():
                z = np.load(ref)
                order = np.argsort(np.argsort(z["idx"]))   # sorted rows -> stored order
                rec["repro_max_abs_d"] = float(
                    np.abs(pred[np.sort(z["idx"])][order] - z["y_pred"]).max())

            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **{k: v for k, v in rec.items()
                                         if k not in ("cell", "tag")})
            recs.append(rec)

        print(f"[{ci + 1:>2}/{len(cells)}] {name:<22s} "
              f"{time.perf_counter() - t0:6.1f}s elapsed", flush=True)
    return recs


# ------------------------------------------------------------- figure --
def figure(recs, tau, t, a, out, stem, note):
    """One figure, one panel per cell, plus the two companion tables."""
    n = len(recs)
    ncol = max(1, min(a.ncols, n))
    nrow = int(np.ceil(n / ncol))
    W, H = 3.1 * ncol + 0.9, 3.2 * nrow + 1.5
    fig, axes = plt.subplots(nrow, ncol, figsize=(W, H), squeeze=False)
    bar = (a.color == "ga")
    # margins in inches, so a 1x2 grid and a 10x4 grid get the same header and
    # the same room for labels
    fig.subplots_adjust(left=0.85 / W, right=1 - (1.25 if bar else 0.25) / W,
                        bottom=0.60 / H, top=1 - 1.15 / H,
                        wspace=0.28, hspace=0.42)

    ga_range = (min(float(np.min(r["y_true"])) for r in recs),
                max(float(np.max(r["y_true"])) for r in recs))
    pts, summary, handle = [], [], None
    for i, r in enumerate(recs):
        ax = axes[i // ncol][i % ncol]
        Z = np.asarray(r["Z"], dtype=float)
        y_true = np.asarray(r["y_true"], dtype=float)
        y_pred = np.asarray(r["y_pred"], dtype=float)
        in_fit = np.asarray(r["in_fit"], dtype=bool)
        pt = y_true < tau

        pca, sc, scaler = project(Z, in_fit, a.standardize, a.seed)
        ck = {"scale_target": True,
              "target_min_days": float(r["target_min_days"]),
              "target_max_days": float(r["target_max_days"])}
        sx, sy, b0 = output_affine_in_pc_days(
            LinearView(r["w_out"], r["b_out"]), pca, scaler, ck, 0, 1)
        sc, (sx, sy), flips = orient(sc, [sx, sy], a.orient)

        # full mode is about every row it was fitted on; fold mode is about the
        # rows it never saw, with the training rows kept as faint context
        shown = in_fit if a.fit == "full" else ~in_fit
        evr = list(pca.explained_variance_ratio_) + [0.0, 0.0]
        h = panel(ax, sc, y_true, pt, shown, t, r["cell"], evr, (sx, sy), b0, tau,
                  a.color, not a.no_iso, grey_others=(a.fit != "full"),
                  ga_range=ga_range)
        if handle is None:
            handle = h

        auc = (roc_auc_score(pt[shown], -sc[shown, 0])
               if 0 < int(pt[shown].sum()) < int(shown.sum()) else np.nan)
        summary.append({
            "cell": r["cell"], "tag": r["tag"], "n_shown": int(shown.sum()),
            "evr_pc1": evr[0], "evr_pc2": evr[1],
            "days_per_pc1": sx, "days_per_pc2": sy, "intercept_days": b0,
            "corr_pc1_true_ga": float(np.corrcoef(sc[shown, 0], y_true[shown])[0, 1]),
            "corr_pc1_pred_ga": float(np.corrcoef(sc[shown, 0], y_pred[shown])[0, 1]),
            "auc_preterm_low_pc1": float(auc),
            "flip_pc1": float(flips[0]), "flip_pc2": float(flips[1]),
            "repro_max_abs_d": float(r.get("repro_max_abs_d", np.nan)),
            "orient": a.orient, "standardize": bool(a.standardize)})
        for j in range(len(y_true)):
            pts.append({"cell": r["cell"], "tag": r["tag"], "row": int(r["idx"][j]),
                        "pc1": float(sc[j, 0]), "pc2": float(sc[j, 1]),
                        "in_pca_fit": bool(in_fit[j]), "shown": bool(shown[j]),
                        "y_true_days": float(y_true[j]),
                        "y_pred_days": float(y_pred[j]), "preterm": bool(pt[j])})

    for i in range(n, nrow * ncol):
        axes[i // ncol][i % ncol].axis("off")
    for c in range(ncol):                      # label the lowest LIVE row per column
        live = [i for i in range(n) if i % ncol == c]
        if live:
            axes[max(live) // ncol][c].set_xlabel("PC1 of latent space")
    for rw in range(nrow):
        axes[rw][0].set_ylabel("PC2")

    if bar and handle is not None:
        cax = fig.add_axes([1 - 0.85 / W, 0.60 / H, 0.16 / W, 1 - 1.75 / H])
        fig.colorbar(handle, cax=cax, label="true GA (days); ringed = preterm")
    else:
        axes[0][0].legend(fontsize=8, loc="upper left")

    fig.text(0.008, 1 - 0.28 / H, "Latent space (penultimate layer), PCA per cell",
             ha="left", va="top", fontsize=12, fontweight="semibold")
    fig.text(0.008, 1 - 0.58 / H, note, ha="left", va="top", fontsize=9,
             color=t["muted"])

    vs.save(fig, out, stem, pd.DataFrame(pts))
    summ = pd.DataFrame(summary)
    summ.to_csv(Path(out) / f"{stem}_summary.csv", index=False)
    print(f"  wrote {stem}_summary.csv")
    return summ


# ----------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/weighted",
                    help="a cv_weighted.py output dir; its config.json is authoritative")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", default=None, help="default: <dir>/figures")
    ap.add_argument("--cells", nargs="+", default=None,
                    help="cell names as in preds/ (default: every cell in the grid)")
    ap.add_argument("--fit", default="fold", choices=["fold", "full"])
    ap.add_argument("--folds", default="0", help="fold index, or 'all' (--fit fold)")
    ap.add_argument("--color", default="class", choices=["class", "ga"])
    ap.add_argument("--orient", default="pred", choices=["pred", "none"])
    ap.add_argument("--standardize", action="store_true",
                    help="z-score the latent units before the PCA (off by "
                         "default, matching visualize.fit_pca)")
    ap.add_argument("--no-iso", action="store_true",
                    help="drop the prediction contours")
    ap.add_argument("--ncols", type=int, default=4)
    ap.add_argument("--inner-val", type=float, default=0.15,
                    help="must match the sweep, or the refits are different models")
    ap.add_argument("--seed", type=int, default=0, help="PCA solver seed only")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--from-cache", action="store_true",
                    help="reuse <dir>/latent/*.npz and refit nothing")
    ap.add_argument("--theme", default="light", choices=["light", "dark"])
    a = ap.parse_args()

    d = Path(a.dir)
    out = Path(a.out) if a.out else d / "figures"
    t = vs.apply(a.theme)
    device = torch.device(a.device)

    cfg = json.loads((d / "config.json").read_text())
    tau = float(cfg["tau_days"])
    layer = latent_layer_name(int(cfg["depth"]))

    combined, _ = load_raw(a.data_dir)
    feature_names = [c for c in combined.columns if c != TARGET_COLUMN]
    X = combined[feature_names].to_numpy(dtype=float)
    y_days = combined[TARGET_COLUMN].to_numpy(dtype=float)
    is_preterm = make_preterm_label(y_days)
    if len(y_days) != int(cfg["n_rows"]):
        raise SystemExit(f"data has {len(y_days)} rows, config.json says "
                         f"{cfg['n_rows']} - wrong --data-dir for this results dir")

    # the sweep's own splits, verbatim; recomputed only for a config that
    # predates fold_val_idx
    if "fold_val_idx" in cfg:
        folds = [np.asarray(v, dtype=int) for v in cfg["fold_val_idx"]]
    else:
        skf = StratifiedKFold(n_splits=int(cfg["n_folds"]), shuffle=True,
                              random_state=int(cfg["seed"]))
        folds = [va for _, va in skf.split(X, is_preterm)]

    grid = build_grid(cfg["omegas"], cfg["ratios"], cfg["softness"])
    if a.cells:
        want = set(a.cells)
        grid = [c for c in grid
                if cell_name(c["omega"], c["ratio"], c["softness"]) in want]
        missing = want - {cell_name(c["omega"], c["ratio"], c["softness"])
                          for c in grid}
        if missing:
            raise SystemExit(f"not cells in this grid: {sorted(missing)}")

    per_cell = 1 if a.fit == "full" else (len(folds) if a.folds == "all" else 1)
    print(f"{len(grid)} cells, --fit {a.fit}"
          f"{'' if a.fit == 'full' else ' --folds ' + a.folds}  ->  "
          f"{len(grid) * per_cell} refits"
          f"{' (0 if fully cached)' if a.from_cache else ''}")
    print(f"latent layer {layer}, {cfg['width']} units, tau = {tau:.0f} d")
    print(f"latents cached in {d / 'latent'}\n", flush=True)

    recs = gather(a, d, cfg, grid, X, y_days, is_preterm, folds, device, layer, tau)

    repro = np.array([float(r.get("repro_max_abs_d", np.nan)) for r in recs])
    if np.isfinite(repro).any():
        worst = float(np.nanmax(repro))
        print(f"\nrefit vs stored preds: worst |diff| = {worst:.2e} days")
        if worst > 1e-6:
            print("  WARNING: these are NOT the networks the sweep scored. Check "
                  "that config.json, --data-dir, --inner-val and train.py all "
                  "match the run that produced preds/ before reading anything "
                  "below as being about those models.")

    for tag in sorted({r["tag"] for r in recs}):
        sub = [r for r in recs if r["tag"] == tag]
        stem = f"pca_latent_{a.fit}" + ("" if a.fit == "full" else f"_{tag}")
        note = ("PCA fitted on all 135 rows of each cell's own full refit - "
                "in-sample latents, so read the geometry, not the generalisation"
                if a.fit == "full" else
                f"fold {tag[1:]}: PCA fitted on that fold's TRAINING latents "
                f"(grey), its held-out rows projected in")
        note += (f"\ncontours are the output node in days - exact, the last layer "
                 f"is one un-activated Linear; dotted = tau {tau:.0f} d; PC signs "
                 f"pinned by --orient {a.orient}")
        summ = figure(sub, tau, t, a, out, stem, note)
        print(summ[["cell", "evr_pc1", "days_per_pc1", "corr_pc1_true_ga",
                    "auc_preterm_low_pc1"]].round(3).to_string(index=False))

    print(f"\nfigures -> {out}")
    print("axes are per-panel: PC1 of one cell is not PC1 of another, and across "
          "folds not even the latent units correspond. Compare each cloud with "
          "its own contours, never a coordinate against a coordinate.")


if __name__ == "__main__":
    main()
