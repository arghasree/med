#!/usr/bin/env python
"""PCA of the embeddings: do preterm rows sit together, and term rows together?

One panel per representation the full run fitted:

    D0                      standardised raw features (23-d), the reference
    D1_aug / D1_noaug       SupCon encoder, 16-d
    D2_aug / D2_noaug       RnC encoder, 16-d
    D3_* / router           SupCon router encoder, 16-d
    D3_* / preterm, term    RnC head encoders, fitted on one regime's rows only

Why this refits instead of loading encoders
-------------------------------------------
run_full.py writes scores, not weights. Every encoder here is rebuilt the way
`pipeline.run_design_on_fold` rebuilt it after selection: same outer training
rows, same scaler, same seed, and the (epochs, tau, c) that fold x seed x design
actually selected, read back from per_fold.csv. Training is seeded, so the refit
should be the same network. Two checks say whether it is, per refit:

  * router AUC on the outer test rows vs per_fold.csv's `router_auc`
  * the embedding's mean per-dimension std vs collapse_diagnostics.csv
    (every component, including the D3 head encoders)

Both are printed and written to metrics.csv. If they are not ~0, these are the
same recipe but not the same weights (thread count or torch version differs
from the scoring run) -- the job script pins one thread per worker, as
run_contrastive_full.sh did.

What is drawn
-------------
PCA is fitted on the fold's TRAINING-row embeddings only, and the held-out rows
are projected into it, so the diamonds are out-of-sample. The embedding is not
rescaled before PCA: dead / near-zero units should stay near zero rather than
be inflated to unit variance. A component's sign is arbitrary, so each of PC1
and PC2 is flipped to put the training preterm centroid on its + side. Axes are
per panel; coordinates are not comparable across panels or folds.

The 2-D picture only shows what PC1-PC2 carry, so each panel also reports two
numbers computed in the FULL embedding (16-d, or 23-d for D0):

  sil   silhouette of the preterm label on training rows. 0 = no grouping,
        1 = tight separate clusters. Scale-free, so D0 is comparable.
  kNN   balanced label purity of each held-out row's k nearest TRAINING rows
        (mean over the two classes of the share of neighbours with the row's
        own label). 0.5 = chance, whatever the class balance.

lp_separation pools those over all 55 folds (seeds averaged within a fold), so
one fold's picture is never the evidence on its own.

Usage (see run_contrastive_latent_pca.sh):
  python -m contrastive.latent_pca --dir results/contrastive --n-jobs 16
  python -m contrastive.latent_pca --dir results/contrastive --from-cache --theme dark
  # smoke: one fold, one seed; the refit checks must print ~0
  python -m contrastive.latent_pca --partitions main --max-folds 1 --seeds 0 \\
      --plot main:0 --out results/contrastive/latent_pca_smoke
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import torch
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import viz_style as vs  # noqa: E402

from . import encoders as E  # noqa: E402
from . import pipeline as P  # noqa: E402
from .data import (feature_matrix, load_dataset, outer_splits,  # noqa: E402
                   validate_partitions)
from .plots import JITTER, mean_sd, subtitle  # noqa: E402

# (design, augment) in the order run_full ran them
DESIGN_RUNS = [("D0", False), ("D1", True), ("D1", False), ("D2", True),
               ("D2", False), ("D3", True), ("D3", False)]
COMPONENTS = {"D0": ["raw"], "D1": ["shared"], "D2": ["shared"],
              "D3": ["router", "preterm", "term"]}
# which Reps attributes each component reads
REPS_ATTR = {"raw": "router", "shared": "router", "router": "router",
             "preterm": "pre", "term": "term"}

LABEL_ORDER = ["D0", "D1_aug", "D1_noaug", "D2_aug", "D2_noaug",
               "D3_aug / router", "D3_noaug / router",
               "D3_aug / preterm", "D3_noaug / preterm",
               "D3_aug / term", "D3_noaug / term"]
DISPLAY = {"D0": "D0  raw features (23-d)"}

# 3 x 4 grid: augment on in row 0, off in row 1, D3 head encoders in row 2
GRID = {"D0": (0, 0), "D1_aug": (0, 1), "D2_aug": (0, 2), "D3_aug / router": (0, 3),
        "D1_noaug": (1, 1), "D2_noaug": (1, 2), "D3_noaug / router": (1, 3),
        "D3_aug / preterm": (2, 0), "D3_aug / term": (2, 1),
        "D3_noaug / preterm": (2, 2), "D3_noaug / term": (2, 3)}
LEGEND_CELL = (1, 0)

AUC_TOL = 1e-9
STD_REL_TOL = 1e-5


def label_for(dname, comp):
    return dname if comp in ("raw", "shared") else f"{dname} / {comp}"


def slug(label):
    return label.replace(" / ", "-")


def emb_key(partition, fold, seed=None, label=None):
    base = f"{partition}__f{int(fold)}"
    if seed is None:
        return base
    return f"{base}__s{int(seed)}__{slug(label)}"


# --------------------------------------------------------------------------
# Separation in the full embedding
# --------------------------------------------------------------------------

def silhouette(Z, y):
    y = np.asarray(y)
    if len(np.unique(y)) < 2 or len(y) <= 2:
        return np.nan
    try:
        return float(silhouette_score(Z, y, metric="euclidean"))
    except ValueError:
        return np.nan


def knn_purity(Z_tr, y_tr, Z_te, y_te, k):
    """Mean over classes of the share of a held-out row's k nearest training
    rows that carry its label. 0.5 is chance for any class balance."""
    k = min(int(k), len(Z_tr))
    idx = NearestNeighbors(n_neighbors=k).fit(Z_tr).kneighbors(
        Z_te, return_distance=False)
    same = (np.asarray(y_tr)[idx] == np.asarray(y_te)[:, None]).mean(axis=1)
    per_class = [same[y_te == c].mean() for c in (0, 1) if np.any(y_te == c)]
    return float(np.mean(per_class)) if per_class else np.nan


def project(Z_tr, Z_te, y_tr):
    """PCA on training rows, held-out rows projected; signs pinned so the
    training preterm centroid is on the + side of PC1 and PC2."""
    with np.errstate(divide="ignore", invalid="ignore"):
        pca = PCA(n_components=2, svd_solver="full").fit(Z_tr)
        evr = pca.explained_variance_ratio_
    S_tr, S_te = pca.transform(Z_tr), pca.transform(Z_te)
    for j in range(2):
        if S_tr[y_tr == 1, j].mean() < S_tr[y_tr == 0, j].mean():
            S_tr[:, j] *= -1.0
            S_te[:, j] *= -1.0
    return S_tr, S_te, evr


# --------------------------------------------------------------------------
# Refit one outer fold
# --------------------------------------------------------------------------

def refit_fold(partition, fold, train_idx, test_idx, X, ga, z, sel, diag,
               seeds, keep_seed, corrupt_mode, k):
    """Every design x seed on one outer fold, at the settings that fold selected.

    `sel`  {(seed, design_name): chosen settings + stored router AUC}
    `diag` {(seed, design_name, component): stored std_mean}
    Returns (metric rows, {npz key: array}) -- embeddings only for `keep_seed`.
    """
    torch.set_num_threads(1)
    X_tr_raw, X_te_raw = X[train_idx], X[test_idx]
    scaler = StandardScaler().fit(X_tr_raw)
    X_tr, X_te = scaler.transform(X_tr_raw), scaler.transform(X_te_raw)
    ga_tr, z_tr, z_te = ga[train_idx], z[train_idx], z[test_idx]
    opts = {"corrupt_mode": corrupt_mode}

    rows, embs = [], {}
    if keep_seed is not None:
        embs[emb_key(partition, fold) + "__train_idx"] = np.asarray(train_idx)
        embs[emb_key(partition, fold) + "__test_idx"] = np.asarray(test_idx)

    for seed in seeds:
        for design, augment in DESIGN_RUNS:
            dname = P.design_name(design, augment)
            chosen = sel.get((int(seed), dname))
            if chosen is None:
                print(f"  {partition} fold {fold} seed {seed} {dname}: not in "
                      f"per_fold.csv, skipped", flush=True)
                continue
            enc_cfg = ({} if design == "D0" else
                       {"epochs": chosen["epochs"], "tau": chosen["tau"],
                        "c": chosen["c"]})
            reps = P.build_reps(design, X_tr, X_te, ga_tr, z_tr, enc_cfg,
                                int(seed), augment, opts)

            router = P.fit_router(reps.router_train, z_tr, chosen["router_C"])
            auc = P._safe_auc(z_te, P.router_proba(router, reps.router_test))

            for comp in COMPONENTS[design]:
                attr = REPS_ATTR[comp]
                Z_tr = getattr(reps, f"{attr}_train")
                Z_te = getattr(reps, f"{attr}_test")
                label = label_for(dname, comp)

                with np.errstate(divide="ignore", invalid="ignore"):
                    evr = PCA(n_components=2, svd_solver="full").fit(
                        Z_tr).explained_variance_ratio_
                ref_std = diag.get((int(seed), dname, comp))
                if comp == "raw" or ref_std is None:
                    std_diff = np.nan
                else:
                    std_now = E.collapse_stats(Z_tr)["std_mean"]
                    std_diff = abs(std_now - ref_std) / max(abs(ref_std), 1e-12)

                rows.append({
                    "partition": partition, "fold": int(fold), "seed": int(seed),
                    "design": dname, "component": comp, "label": label,
                    "dim": int(Z_tr.shape[1]),
                    "epochs": chosen["epochs"], "tau": chosen["tau"],
                    "corrupt_c": chosen["c"],
                    "pc1_var": float(evr[0]), "pc2_var": float(evr[1]),
                    "sil_train": silhouette(Z_tr, z_tr),
                    "sil_test": silhouette(Z_te, z_te),
                    "knn_test": knn_purity(Z_tr, z_tr, Z_te, z_te, k),
                    "check_router_auc_absdiff": abs(auc - chosen["router_auc"]),
                    "check_std_mean_reldiff": std_diff,
                })
                if keep_seed is not None and int(seed) == int(keep_seed):
                    key = emb_key(partition, fold, seed, label)
                    embs[key + "__tr"] = Z_tr.astype(np.float64)
                    embs[key + "__te"] = Z_te.astype(np.float64)
    return rows, embs


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def fig_fold(partition, fold, seed, emb, metrics, z, ga, threshold, k, t, out):
    base = emb_key(partition, fold)
    if base + "__train_idx" not in emb:
        print(f"  skipped {partition} fold {fold}: no cached embeddings "
              f"(was it in --plot and in the refit?)")
        return
    tr_idx = np.asarray(emb[base + "__train_idx"])
    te_idx = np.asarray(emb[base + "__test_idx"])
    z_tr, z_te = z[tr_idx], z[te_idx]
    m = metrics[(metrics["partition"] == partition) & (metrics["fold"] == fold)
                & (metrics["seed"] == seed)].set_index("label")

    colours = {0: t["series"][0], 1: t["series"][1]}
    fig, axes = plt.subplots(3, 4, figsize=(14.0, 10.8))
    tables = []
    for label, (r, c) in GRID.items():
        ax = axes[r, c]
        key = emb_key(partition, fold, seed, label)
        if key + "__tr" not in emb:
            ax.set_visible(False)
            continue
        S_tr, S_te, evr = project(np.asarray(emb[key + "__tr"]),
                                  np.asarray(emb[key + "__te"]), z_tr)
        for cls in (0, 1):
            s = z_tr == cls
            ax.scatter(S_tr[s, 0], S_tr[s, 1], s=24, color=colours[cls],
                       alpha=0.65, edgecolors=t["surface"], linewidths=0.6,
                       zorder=2)
        for cls in (0, 1):
            s = z_te == cls
            ax.scatter(S_te[s, 0], S_te[s, 1], s=50, marker="D",
                       color=colours[cls], edgecolors=t["primary"],
                       linewidths=0.9, zorder=4)
        ax.set_title(DISPLAY.get(label, label), fontsize=10.5)
        ax.set_xlabel(f"PC1 ({evr[0]:.0%} of variance)", fontsize=9)
        ax.set_ylabel(f"PC2 ({evr[1]:.0%})", fontsize=9)
        ax.tick_params(labelbottom=False, labelleft=False, length=0)
        if label in m.index:
            row = m.loc[label]
            ax.text(0.98, 0.97, f"sil {row['sil_train']:+.2f}   "
                                f"kNN {row['knn_test']:.2f}",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
                    color=t["secondary"], zorder=6,
                    bbox=dict(facecolor=t["surface"], edgecolor="none",
                              alpha=0.85, pad=1.5))
        for split, idx, S in (("train", tr_idx, S_tr), ("test", te_idx, S_te)):
            tables.append(pd.DataFrame({
                "label": label, "split": split, "row": idx,
                "preterm": z[idx], "ga": ga[idx],
                "pc1": S[:, 0], "pc2": S[:, 1]}))

    ax = axes[LEGEND_CELL]
    ax.axis("off")
    handles = [
        Line2D([], [], ls="", marker="o", ms=7, color=colours[0],
               label=f"term (GA >= {threshold:g} d), training row"),
        Line2D([], [], ls="", marker="o", ms=7, color=colours[1],
               label=f"preterm (GA < {threshold:g} d), training row"),
        Line2D([], [], ls="", marker="D", ms=7, color=colours[0],
               mec=t["primary"], label="term, held-out row"),
        Line2D([], [], ls="", marker="D", ms=7, color=colours[1],
               mec=t["primary"], label="preterm, held-out row"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.0),
              fontsize=9, handletextpad=0.4)
    ax.text(0.0, 0.46,
            "PCA fitted on training rows only;\n"
            "held-out rows projected into it.\n"
            "Signs pinned: preterm centroid on +PC1, +PC2.\n\n"
            "Both numbers use the full embedding:\n"
            "sil  silhouette of the preterm label,\n"
            "       training rows (0 = no grouping)\n"
            f"kNN  held-out {k}-NN balanced label\n"
            "       purity (0.5 = chance)",
            transform=ax.transAxes, va="top", ha="left", fontsize=8.5,
            color=t["secondary"], linespacing=1.45)

    fig.suptitle(f"Embedding PCA, {partition} fold {fold}, seed {seed}: "
                 f"do preterm and term rows separate?",
                 x=0.005, ha="left", fontsize=13, fontweight="semibold")
    fig.text(0.005, 0.955, "Row 1 augment on, row 2 augment off, row 3 the D3 "
             "regime-head encoders (each fitted on one regime's rows only). "
             "Axes are per panel.", ha="left", fontsize=9,
             color=t["secondary"])
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    vs.save(fig, out, f"lp_pca_{partition}_f{fold}_s{seed}",
            pd.concat(tables, ignore_index=True) if tables else None)


def fig_separation(metrics, k, t, out):
    cols = ["sil_train", "sil_test", "knn_test"]
    fm = metrics.groupby(["partition", "fold", "label"], as_index=False)[cols].mean()
    labels = [lab for lab in LABEL_ORDER if lab in set(fm["label"])]
    specs = [("sil_train", "silhouette, training rows", 0.0, "{:+.2f}"),
             ("sil_test", "silhouette, held-out rows", 0.0, "{:+.2f}"),
             ("knn_test", f"held-out {k}-NN label purity", 0.5, "{:.2f}")]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 0.42 * len(labels) + 2.4),
                             sharey=True)
    rng = np.random.default_rng(0)
    rows = []
    for ax, (metric, title, chance, fmt) in zip(axes, specs):
        ax.axvline(chance, color=t["secondary"], lw=1.2, zorder=1)
        d0 = fm[fm["label"] == "D0"][metric].mean()
        if not np.isnan(d0):
            ax.axvline(d0, color=t["muted"], lw=1.5, ls=(0, (4, 3)), zorder=1)
        for i, lab in enumerate(labels):
            v = np.asarray(fm[fm["label"] == lab][metric], float)
            v = v[~np.isnan(v)]
            if len(v):
                ax.scatter(v, i + rng.uniform(-JITTER, JITTER, len(v)), s=14,
                           color=t["muted"], alpha=0.30, linewidths=0.0, zorder=2)
            colour = t["secondary"] if lab == "D0" else t["series"][0]
            mu, sd = mean_sd(ax, i, v, t, colour, horizontal=True)
            if not np.isnan(mu):
                ax.annotate(fmt.format(mu), (mu, i), textcoords="offset points",
                            xytext=(0, 11), ha="center", fontsize=9,
                            color=t["primary"], zorder=6)
            rows.append({"label": lab, "metric": metric, "mean": mu, "sd": sd,
                         "n_folds": int(len(v))})
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(labels)))
    axes[0].set_yticklabels(labels)
    axes[0].invert_yaxis()
    subtitle(axes[0], "one point per outer fold (seeds averaged); bar is mean "
                      "+/- 1 SD; solid line = no grouping; dashed = D0")
    fig.suptitle("Do preterm rows group together in the embedding? All folds",
                 x=0.005, ha="left", fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    vs.save(fig, out, "lp_separation", pd.DataFrame(rows))


# --------------------------------------------------------------------------

def load_selected(d):
    pf = pd.read_csv(d / "per_fold.csv")
    pf = pf[(pf["pred_type"] == "soft") & (pf["design_base"] != "REF")]
    sel = {}
    for r in pf.itertuples(index=False):
        sel[(str(r.partition), int(r.fold), int(r.seed), str(r.design))] = {
            "epochs": None if pd.isna(r.epochs) else int(r.epochs),
            "tau": None if pd.isna(r.tau) else float(r.tau),
            "c": None if pd.isna(r.corrupt_c) else float(r.corrupt_c),
            "router_C": float(r.router_C),
            "router_auc": float(r.router_auc),
        }
    cd = pd.read_csv(d / "collapse_diagnostics.csv")
    diag = {(str(r.partition), int(r.fold), int(r.seed), str(r.design),
             str(r.component)): float(r.std_mean)
            for r in cd.itertuples(index=False)}
    return sel, diag


def parse_plot(items):
    out = []
    for it in items:
        p, _, f = it.rpartition(":")
        if not p:
            raise SystemExit(f"--plot expects partition:fold, got {it!r}")
        out.append((p, int(f)))
    return out


def report_checks(metrics):
    auc = metrics["check_router_auc_absdiff"]
    std = metrics["check_std_mean_reldiff"].dropna()
    bad_auc = int((auc > AUC_TOL).sum())
    bad_std = int((std > STD_REL_TOL).sum())
    print(f"refit vs stored run: router AUC worst |diff| {auc.max():.2e} "
          f"({bad_auc} of {len(auc)} rows > {AUC_TOL:g}); embedding std_mean "
          f"worst rel diff {std.max() if len(std) else float('nan'):.2e} "
          f"({bad_std} of {len(std)} > {STD_REL_TOL:g})")
    if bad_auc or bad_std:
        print("WARNING: some refits are not the encoders the full run scored. "
              "Same recipe and seed, different weights -- check thread count "
              "and torch version against results/contrastive/config.json.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", default="results/contrastive",
                    help="the run_full output directory")
    ap.add_argument("--out", default=None, help="default: <dir>/latent_pca")
    ap.add_argument("--partitions", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None,
                    help="default: the seeds in <dir>/config.json")
    ap.add_argument("--max-folds", type=int, default=None, help="debug only")
    ap.add_argument("--plot", nargs="+",
                    default=[f"main:{i}" for i in range(5)],
                    help="partition:fold pairs to draw PCA panels for")
    ap.add_argument("--plot-seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=5, help="neighbours for kNN purity")
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--theme", choices=("light", "dark"), default="light")
    ap.add_argument("--from-cache", action="store_true",
                    help="redraw from <out>/metrics.csv + embeddings.npz; fits nothing")
    args = ap.parse_args(argv)

    d = Path(args.dir)
    out = Path(args.out) if args.out else d / "latent_pca"
    out.mkdir(parents=True, exist_ok=True)
    plot_targets = parse_plot(args.plot)

    df, meta = load_dataset()
    X, ga, z = feature_matrix(df, meta["feature_cols"])
    with open(d / "config.json") as fh:
        cfg = json.load(fh)

    if args.from_cache:
        metrics = pd.read_csv(out / "metrics.csv")
        emb = dict(np.load(out / "embeddings.npz"))
    else:
        if cfg["encoder"]["embed_activation"] != E.EMBED_ACTIVATION:
            raise SystemExit(
                f"the run used embed_activation={cfg['encoder']['embed_activation']!r} "
                f"but encoders.py now says {E.EMBED_ACTIVATION!r}; refits would "
                f"not be the scored encoders")
        parts = {k: [list(map(int, f)) for f in v]
                 for k, v in cfg["partitions"].items()}
        validate_partitions(parts, len(z))
        seeds = args.seeds if args.seeds is not None else list(cfg["seeds"])
        corrupt_mode = cfg["augment"]["corrupt_mode"]
        sel, diag = load_selected(d)

        splits = [s for s in outer_splits(parts, len(z))
                  if args.partitions is None or s[0] in args.partitions]
        if args.max_folds is not None:
            splits = splits[:args.max_folds]
        plot_set = set(plot_targets)
        n_fits = len(splits) * len(seeds) * sum(
            3 if dsg == "D3" else (0 if dsg == "D0" else 1)
            for dsg, _ in DESIGN_RUNS)
        print(f"{len(splits)} outer folds x {len(seeds)} seeds; {n_fits} encoder "
              f"refits, n_jobs={args.n_jobs}", flush=True)

        t0 = time.time()
        results = Parallel(n_jobs=args.n_jobs, verbose=5)(
            delayed(refit_fold)(
                p, f, tr, te, X, ga, z,
                {k[2:]: v for k, v in sel.items() if k[:2] == (p, f)},
                {k[2:]: v for k, v in diag.items() if k[:2] == (p, f)},
                seeds, args.plot_seed if (p, f) in plot_set else None,
                corrupt_mode, args.k)
            for p, f, tr, te in splits)
        print(f"refits done in {time.time() - t0:.0f} s", flush=True)

        metrics = pd.DataFrame([r for rows, _ in results for r in rows])
        emb = {k: v for _, e in results for k, v in e.items()}
        metrics.to_csv(out / "metrics.csv", index=False)
        np.savez_compressed(out / "embeddings.npz", **emb)
        print(f"wrote {out / 'metrics.csv'} and {out / 'embeddings.npz'}")

    report_checks(metrics)

    summary = (metrics.groupby(["partition", "fold", "label"])
               [["sil_train", "sil_test", "knn_test", "pc1_var"]].mean()
               .groupby("label").agg(["mean", "std"]))
    summary = summary.reindex([lab for lab in LABEL_ORDER if lab in summary.index])
    with pd.option_context("display.width", 160, "display.precision", 3):
        print("\nseparation in the full embedding, fold means (seeds averaged):")
        print(summary)

    t = vs.apply(args.theme)
    fig_out = out / "figures"
    threshold = float(meta["preterm_threshold"])
    for p, f in plot_targets:
        fig_fold(p, f, args.plot_seed, emb, metrics, z, ga, threshold, args.k,
                 t, fig_out)
    fig_separation(metrics, args.k, t, fig_out)


if __name__ == "__main__":
    main()
