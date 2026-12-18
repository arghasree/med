#!/usr/bin/env python
"""The AUC test: is there a preterm-vs-term signal in these 23 features at all,
and if there is, does it need a nonlinear model to reach it?

Two classifiers on the binary preterm flag (GA < 259 d), nothing else:

  logreg   logistic regression                    -> the LINEAR ceiling
  mlp      MLP, 8x2 ReLU (same width/depth and     -> the NONLINEAR ceiling
           optimiser settings as the mlp_8x2 base)

How to read the two numbers (the reading was fixed before the run):

  both ~0.60             the signal is not there. A contrastive router will
                         not find it either.
  linear 0.60, mlp 0.80  there is structure a simple model misses; representation
                         learning has a real motive.
  both ~0.85             the signal is accessible. Use the simple model - it
                         will be more stable on 135 rows.

Three things this is careful about
----------------------------------
* NO TUNING ON THE SCORED FOLD. Two modes, both honest:
    fixed   hyperparameters set before the run (LR C=1; MLP alpha=1e-4, 100
            epochs, batch 16, lr 1e-3). Nothing is chosen, so nothing leaks.
    nested  C / alpha picked by inner stratified CV on the TRAINING rows of each
            outer fold, refit on all of them, then scored once on the held-out
            fold. The outer fold never takes part in the choice.
  The scaler lives inside the sklearn pipeline, so it is refit on every inner
  and outer training set too.
* THE SPREAD IS THE RESULT, NOT A FOOTNOTE. 27 rows per fold with ~8-9 preterm
  gives a per-fold AUC standard error of ~0.12 even when AUC = 0.5. Every fold
  is reported with its Hanley-McNeil 95% CI, and the fold-to-fold range is
  printed next to the mean. A range above --swing (0.25) is flagged: at that
  point no single number is trustworthy, and that belongs in the manuscript.
* WHICH SPREAD IS NOISE. Two references so a swing can be judged, not guessed:
    --repeats     re-partition the data R more times. Separates "this fold is
                  hard" from "this partition was unlucky".
    --n-perm      label-permutation null: shuffle y, re-stratify, rerun the fixed
                  pipeline. Gives the null mean AUC (for a p-value) and the null
                  fold-to-fold swing (how wide pure noise already is at n=27).

MLP initialisation is a third source of variance, separate from the folds: each
MLP is fit with every --mlp-seeds seed, the per-fold AUC is the mean over seeds
(the expected single MLP), and the within-fold seed SD is kept beside it. The
seed-averaged-probability ensemble is saved as member 'ens' but is not the
headline - it is a different, stronger model than "an 8x2 MLP".

Outputs (--out):
  auc_folds.csv      one row per partition x fold x family x mode x member
  auc_fold_summary.csv  per fold, MLP averaged over seeds, with CI and mlp-lr gap
  auc_oof_preds.csv  out-of-fold P(preterm) per row, for ROC curves later
  auc_perm.csv       one row per label permutation (fixed mode)
  auc_summary.csv    headline and across-repeat statistics
  config.json        everything needed to rerun, incl. every partition's folds

Usage (this script submits nothing):
  python auc_ceiling.py --out results/auc --folds-from results/weighted/config.json
"""
import argparse, json, os, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler

from data_preprocess import (load_raw, make_preterm_label, TARGET_COLUMN,
                             PRETERM_THRESHOLD_DAYS, DEFAULT_DATA_DIR)

FAMILIES = ("logreg", "mlp")
MAIN = "main"                         # the partition every other script uses

# the reading zones from the plan, used only to print a verdict line
NO_SIGNAL = 0.65                      # both below this -> "not there"
ACCESSIBLE = 0.80                     # linear at/above this -> "accessible"
NONLINEAR_GAP = 0.10                  # mlp - lr at/above this -> "structure"
SAME_GAP = 0.05                       # |mlp - lr| below this -> "no difference"


# ----------------------------------------------------------------- models --
def make_model(family, param, seed, a):
    """param is C for logreg, the L2 alpha for the MLP."""
    if family == "logreg":
        clf = LogisticRegression(C=param, max_iter=5000)
    else:
        clf = MLPClassifier(hidden_layer_sizes=(a.width,) * a.depth,
                            activation="relu", solver="adam", alpha=param,
                            batch_size=a.batch_size, learning_rate_init=a.mlp_lr,
                            max_iter=a.epochs, shuffle=True, random_state=seed,
                            early_stopping=False)
    return make_pipeline(MinMaxScaler(), clf)


def fit_proba(family, param, seed, X, y, tr, te, a):
    model = make_model(family, param, seed, a)
    with warnings.catch_warnings():
        # a fixed epoch budget is the protocol, not a failure to converge
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(X[tr], y[tr])
    return model.predict_proba(X[te])[:, 1]


def member_scores(family, param, X, y, tr, te, a):
    """{member: P(preterm) on te}. Logistic regression is deterministic, so it
    has one member; the MLP has one per init seed."""
    if family == "logreg":
        return {"lr": fit_proba(family, param, None, X, y, tr, te, a)}
    return {f"s{s}": fit_proba(family, param, s, X, y, tr, te, a)
            for s in a.mlp_seeds}


def hanley_mcneil(auc, n_pos, n_neg):
    """SE and 95% CI of one AUC (Hanley & McNeil 1982). Approximate, and on the
    optimistic side at n_pos ~ 9, which is fine - even this CI is wide."""
    q1, q2 = auc / (2 - auc), 2 * auc ** 2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2)
           + (n_neg - 1) * (q2 - auc ** 2)) / (n_pos * n_neg)
    se = float(np.sqrt(max(var, 0.0)))
    return se, max(0.0, auc - 1.96 * se), min(1.0, auc + 1.96 * se)


# ------------------------------------------------------ nested selection --
def select(family, grid, X, y, tr, a):
    """Pick the hyperparameter by inner stratified CV on the training rows only.

    The grid is ordered strongest regularisation first and argmax returns the
    first maximum, so a tie goes to the simpler model.
    Returns (chosen, inner mean AUC of the chosen, {param: inner mean AUC}).
    """
    inner = StratifiedKFold(n_splits=a.n_inner, shuffle=True, random_state=a.seed)
    table = np.zeros((len(grid), a.n_inner))
    for j, (fi, hi) in enumerate(inner.split(tr, y[tr])):
        fit_rows, hold = tr[fi], tr[hi]
        for g, p in enumerate(grid):
            m = member_scores(family, p, X, y, fit_rows, hold, a)
            table[g, j] = np.mean([roc_auc_score(y[hold], s) for s in m.values()])
    means = table.mean(axis=1)
    best = int(np.argmax(means))
    return grid[best], float(means[best]), dict(zip(map(float, grid), means.round(4)))


# ------------------------------------------------------------- one fold --
def run_fold(part, k, tr, te, X, y, a):
    grids = {"logreg": sorted(a.lr_grid),                 # small C = strong L2
             "mlp": sorted(a.mlp_grid, reverse=True)}     # large alpha = strong L2
    fixed = {"logreg": a.lr_C, "mlp": a.mlp_alpha}
    y_te = y[te]
    n_pos, n_neg = int(y_te.sum()), int(len(y_te) - y_te.sum())
    rows, preds = [], []
    t0 = time.perf_counter()

    for family in FAMILIES:
        for mode in a.modes:
            if mode == "fixed":
                param, inner_auc, inner_table = fixed[family], np.nan, {}
            else:
                param, inner_auc, inner_table = select(family, grids[family],
                                                       X, y, tr, a)
            members = member_scores(family, param, X, y, tr, te, a)
            if family == "mlp":
                members["ens"] = np.mean(list(members.values()), axis=0)

            for name, p in members.items():
                auc = float(roc_auc_score(y_te, p))
                se, lo, hi = hanley_mcneil(auc, n_pos, n_neg)
                rows.append({"partition": part, "fold": k, "family": family,
                             "mode": mode, "member": name, "param": float(param),
                             "inner_auc": inner_auc,
                             "inner_table": json.dumps(inner_table),
                             "auc": auc, "se": se, "ci_lo": lo, "ci_hi": hi,
                             "n_pos": n_pos, "n_neg": n_neg,
                             "n_train": len(tr), "n_pos_train": int(y[tr].sum()),
                             # a dead-ReLU MLP outputs one constant and scores 0.5
                             # by ties; that is a fit failure, not a finding
                             "degenerate": bool(np.ptp(p) < 1e-8)})
                preds.append(pd.DataFrame({"partition": part, "fold": k,
                                           "row": te, "preterm": y_te,
                                           "family": family, "mode": mode,
                                           "member": name, "p_preterm": p}))
    return rows, preds, time.perf_counter() - t0


# ------------------------------------------------------ permutation null --
def perm_one(i, X, y, a):
    """Fixed-mode pipeline on shuffled labels. i < 0 is the unshuffled reference,
    run through exactly the same code so observed and null are comparable.

    Folds are re-stratified on the SHUFFLED labels, so every null fold still has
    ~9 preterm rows - the null has the same per-fold precision as the real run.
    One MLP seed (the first), so compare against the reference row, not against
    the seed-averaged headline.
    """
    yp = y if i < 0 else np.random.default_rng(a.perm_seed + i).permutation(y)
    skf = StratifiedKFold(n_splits=a.n_folds, shuffle=True, random_state=a.seed)
    fixed = {"logreg": (a.lr_C, None), "mlp": (a.mlp_alpha, a.mlp_seeds[0])}
    auc = {f: [] for f in FAMILIES}
    for tr, te in skf.split(X, yp):
        for f in FAMILIES:
            param, seed = fixed[f]
            auc[f].append(roc_auc_score(yp[te], fit_proba(f, param, seed, X, yp,
                                                          tr, te, a)))
    rec = {"perm": i}
    for f in FAMILIES:
        v = np.asarray(auc[f])
        rec.update({f"{f}_mean": v.mean(), f"{f}_sd": v.std(ddof=1),
                    f"{f}_range": np.ptp(v)})
    rec["gap_mean"] = float(np.mean(np.subtract(auc["mlp"], auc["logreg"])))
    return rec


# -------------------------------------------------------------- summary --
def fold_table(df):
    """One row per partition x fold x family x mode. The MLP's AUC is the mean
    over init seeds; its seed SD is kept so init noise is visible."""
    single = df[df.member != "ens"]
    ft = single.groupby(["partition", "fold", "family", "mode"], as_index=False).agg(
        auc=("auc", "mean"), seed_sd=("auc", "std"), n_pos=("n_pos", "first"),
        n_neg=("n_neg", "first"), param=("param", "first"),
        inner_auc=("inner_auc", "first"), n_degenerate=("degenerate", "sum"))
    ens = df[df.member == "ens"][["partition", "fold", "family", "mode", "auc"]]
    ft = ft.merge(ens.rename(columns={"auc": "auc_ens"}),
                  on=["partition", "fold", "family", "mode"], how="left")
    ci = [hanley_mcneil(r.auc, r.n_pos, r.n_neg) for r in ft.itertuples()]
    ft["se"], ft["ci_lo"], ft["ci_hi"] = map(list, zip(*ci))
    wide = ft.pivot_table(index=["partition", "fold", "mode"], columns="family",
                          values="auc").reset_index()
    wide["gap"] = wide["mlp"] - wide["logreg"]
    return ft.merge(wide[["partition", "fold", "mode", "gap"]],
                    on=["partition", "fold", "mode"])


def pooled_auc(preds, part, family, mode):
    """AUC over all 135 out-of-fold predictions at once, averaged over members.
    Mixes the folds' calibrations, so it is a secondary number."""
    p = preds[(preds.partition == part) & (preds.family == family)
              & (preds["mode"] == mode) & (preds.member != "ens")]
    return float(np.mean([roc_auc_score(g.preterm, g.p_preterm)
                          for _, g in p.groupby("member")]))


def summarise(ft, preds, a):
    out = []
    for mode in a.modes:
        for family in FAMILIES + ("mlp-logreg",):
            col = "gap" if family == "mlp-logreg" else "auc"
            sel = ft[(ft["mode"] == mode) &
                     (ft.family == ("mlp" if family == "mlp-logreg" else family))]
            main, allp = sel[sel.partition == MAIN][col], sel[col]
            part_means = sel.groupby("partition")[col].mean()
            rec = {"mode": mode, "family": family, "metric": col,
                   "main_mean": main.mean(), "main_sd": main.std(ddof=1),
                   "main_min": main.min(), "main_max": main.max(),
                   "main_range": main.max() - main.min(),
                   "main_folds": " ".join(f"{v:.3f}" for v in main),
                   "n_partitions": int(sel.partition.nunique()),
                   "all_mean": allp.mean(), "all_fold_sd": allp.std(ddof=1),
                   "all_p05": allp.quantile(0.05), "all_p95": allp.quantile(0.95),
                   "all_min": allp.min(), "all_max": allp.max(),
                   "partition_mean_sd": part_means.std(ddof=1)
                   if len(part_means) > 1 else np.nan}
            if family == "mlp-logreg":
                rec["main_frac_mlp_wins"] = float((main > 0).mean())
                rec["all_frac_mlp_wins"] = float((allp > 0).mean())
            else:
                rec["main_pooled_auc"] = pooled_auc(preds, MAIN, family, mode)
                picks = sel[sel.partition == MAIN].param.value_counts().sort_index()
                rec["main_params"] = ", ".join(f"{k:g}x{v}" for k, v in picks.items())
            out.append(rec)
    return pd.DataFrame(out)


def verdict(lr, mlp):
    gap = mlp - lr
    if lr < NO_SIGNAL and mlp < NO_SIGNAL:
        return ("NO SIGNAL: both near chance. A contrastive router will not find "
                "it either.")
    if gap >= NONLINEAR_GAP and mlp >= 0.70:
        return ("NONLINEAR STRUCTURE: the MLP reaches what the linear model misses. "
                "Representation learning has a real motive.")
    if lr >= ACCESSIBLE and gap < SAME_GAP:
        return ("ACCESSIBLE: the linear model already gets it. Use the simple "
                "model; it is the stable one at n=135.")
    if gap <= -SAME_GAP:
        return ("MLP BELOW LINEAR: the extra capacity costs more than it finds on "
                "~108 training rows. Nothing here argues for a nonlinear model.")
    if abs(gap) < SAME_GAP:
        return ("MODEST, LINEAR: some signal, and the MLP adds nothing to it. "
                "Between the zones - read the per-fold table, not this line.")
    return ("BETWEEN THE ZONES: a gap, but not a clean one. Read the per-fold "
            "table and the across-repeat win rate, not this line.")


def report(ft, summ, perm, a):
    for mode in a.modes:
        m = ft[(ft.partition == MAIN) & (ft["mode"] == mode)]
        lr = m[m.family == "logreg"].set_index("fold")
        mp = m[m.family == "mlp"].set_index("fold")
        print(f"\n=== {mode.upper()} "
              f"{'(hyperparameters chosen by inner CV on training rows)' if mode == 'nested' else '(no tuning at all)'}"
              f" - main partition ===")
        print(f"{'fold':>4}  {'pre/term':>8}  {'logreg AUC [95% CI]':>22}  "
              f"{'mlp AUC [95% CI]':>22}  {'seed sd':>7}  {'mlp-lr':>7}  params")
        for k in lr.index:
            r, q = lr.loc[k], mp.loc[k]
            print(f"{k:>4}  {int(r.n_pos):>3}/{int(r.n_neg):<4}  "
                  f"{r.auc:6.3f} [{r.ci_lo:.2f}, {r.ci_hi:.2f}]    "
                  f"{q.auc:6.3f} [{q.ci_lo:.2f}, {q.ci_hi:.2f}]    "
                  f"{q.seed_sd:7.3f}  {q.gap:+7.3f}  C={r.param:g} alpha={q.param:g}"
                  f"{'  [' + str(int(q.n_degenerate)) + ' dead MLP]' if q.n_degenerate else ''}")
        s = summ[summ["mode"] == mode].set_index("family")
        for f in FAMILIES:
            x = s.loc[f]
            flag = "  <-- SWING: no single number is trustworthy" \
                if x.main_range >= a.swing else ""
            print(f"  {f:>6}: mean {x.main_mean:.3f} +/- {x.main_sd:.3f} (fold sd), "
                  f"range {x.main_min:.3f}-{x.main_max:.3f} ({x.main_range:.2f})"
                  f", pooled OOF {x.main_pooled_auc:.3f}{flag}")
        g = s.loc["mlp-logreg"]
        print(f"  mlp-lr: mean {g.main_mean:+.3f}, MLP ahead on "
              f"{g.main_frac_mlp_wins:.0%} of folds")
        if s.loc["logreg"].n_partitions > 1:
            print(f"  across {int(s.loc['logreg'].n_partitions)} partitions "
                  f"({int(s.loc['logreg'].n_partitions) * a.n_folds} folds):")
            for f in FAMILIES + ("mlp-logreg",):
                x = s.loc[f]
                extra = (f", MLP ahead on {x.all_frac_mlp_wins:.0%} of folds"
                         if f == "mlp-logreg" else "")
                print(f"    {f:>10}: mean {x.all_mean:+.3f}, fold sd {x.all_fold_sd:.3f}, "
                      f"5-95% {x.all_p05:+.3f} to {x.all_p95:+.3f}, "
                      f"sd of partition means {x.partition_mean_sd:.3f}{extra}")
        print(f"  verdict: {verdict(s.loc['logreg'].main_mean, s.loc['mlp'].main_mean)}")

    if perm is not None and len(perm) > 1:
        obs, null = perm[perm.perm < 0].iloc[0], perm[perm.perm >= 0]
        n = len(null)
        print(f"\n=== LABEL-PERMUTATION NULL (fixed mode, 1 MLP seed, {n} shuffles) ===")
        for f in FAMILIES:
            p_mean = (1 + (null[f"{f}_mean"] >= obs[f"{f}_mean"]).sum()) / (n + 1)
            print(f"  {f:>6}: observed mean {obs[f'{f}_mean']:.3f} vs null 95% "
                  f"[{null[f'{f}_mean'].quantile(.025):.3f}, "
                  f"{null[f'{f}_mean'].quantile(.975):.3f}]  p = {p_mean:.3f}")
            print(f"          observed fold range {obs[f'{f}_range']:.2f}; pure noise "
                  f"swings a median {null[f'{f}_range'].median():.2f} "
                  f"(95th pct {null[f'{f}_range'].quantile(.95):.2f})")
        p_gap = (1 + (null.gap_mean >= obs.gap_mean).sum()) / (n + 1)
        print(f"  mlp-lr: observed {obs.gap_mean:+.3f} vs null 95% "
              f"[{null.gap_mean.quantile(.025):+.3f}, {null.gap_mean.quantile(.975):+.3f}]"
              f"  p = {p_gap:.3f}")
    se0, *_ = hanley_mcneil(0.5, 9, 18)
    print(f"\nfor scale: one fold with 9 preterm / 18 term has AUC SE {se0:.2f} at "
          f"AUC = 0.5, i.e. a 95% band of about +/-{1.96 * se0:.2f} from sampling alone.")


# ----------------------------------------------------------------- main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--out", default="results/auc")
    ap.add_argument("--folds-from", default=None,
                    help="a cv_weighted/cascade/knn config.json; its fold_val_idx "
                         "becomes the main partition so the AUCs line up with "
                         "every other result")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=10,
                    help="extra stratified re-partitions beyond the main one")
    ap.add_argument("--modes", nargs="+", default=["nested", "fixed"],
                    choices=["nested", "fixed"])
    ap.add_argument("--n-inner", type=int, default=5,
                    help="inner folds for nested selection (on ~108 training rows)")
    # logistic regression
    ap.add_argument("--lr-C", type=float, default=1.0, help="fixed-mode C")
    ap.add_argument("--lr-grid", type=float, nargs="+",
                    default=[0.01, 0.1, 1.0, 10.0, 100.0])
    # MLP: width/depth/optimiser match the mlp_8x2 regressor, minus dropout,
    # which sklearn's MLP does not have; L2 alpha stands in as the regulariser
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--mlp-lr", type=float, default=1e-3)
    ap.add_argument("--mlp-alpha", type=float, default=1e-4, help="fixed-mode alpha")
    ap.add_argument("--mlp-grid", type=float, nargs="+",
                    default=[10.0, 1.0, 0.1, 0.01, 1e-4])
    ap.add_argument("--mlp-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    # reading aids
    ap.add_argument("--n-perm", type=int, default=200, help="0 to skip the null")
    ap.add_argument("--perm-seed", type=int, default=12345)
    ap.add_argument("--swing", type=float, default=0.25,
                    help="flag a fold-to-fold AUC range at or above this")
    ap.add_argument("--n-jobs", type=int,
                    default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    a = ap.parse_args()

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    combined, _ = load_raw(a.data_dir)
    feature_names = [c for c in combined.columns if c != TARGET_COLUMN]
    X = combined[feature_names].to_numpy(dtype=float)
    y_days = combined[TARGET_COLUMN].to_numpy(dtype=float)
    y = make_preterm_label(y_days)

    # ---- partitions: the shared one first, then fresh re-partitions ----
    if a.folds_from:
        main_folds = [np.asarray(v, dtype=int) for v in
                      json.loads(Path(a.folds_from).read_text())["fold_val_idx"]]
        if len(main_folds) != a.n_folds:
            ap.error(f"--folds-from has {len(main_folds)} folds, --n-folds is {a.n_folds}")
    else:
        skf = StratifiedKFold(n_splits=a.n_folds, shuffle=True, random_state=a.seed)
        main_folds = [te for _, te in skf.split(X, y)]
    partitions = {MAIN: main_folds}
    for r in range(a.repeats):
        skf = StratifiedKFold(n_splits=a.n_folds, shuffle=True,
                              random_state=a.seed + 1000 + r)
        partitions[f"rep{r}"] = [te for _, te in skf.split(X, y)]

    all_idx = np.arange(len(y))
    tasks = [(part, k, np.setdiff1d(all_idx, te), te)
             for part, folds in partitions.items() for k, te in enumerate(folds)]

    print(f"n={len(y)}  features={X.shape[1]}  preterm (GA < {PRETERM_THRESHOLD_DAYS} d) "
          f"= {int(y.sum())} ({y.mean():.3f})")
    print(f"main partition preterm per fold: "
          f"{[int(y[te].sum()) for te in main_folds]} of {[len(te) for te in main_folds]}")
    print(f"classifiers: logreg (fixed C={a.lr_C:g}; grid {sorted(a.lr_grid)}), "
          f"mlp {a.width}x{a.depth} (fixed alpha={a.mlp_alpha:g}; grid "
          f"{sorted(a.mlp_grid, reverse=True)}; {len(a.mlp_seeds)} init seeds)")
    print(f"modes: {', '.join(a.modes)}  |  {len(partitions)} partitions x "
          f"{a.n_folds} folds = {len(tasks)} outer folds  |  {a.n_perm} permutations"
          f"  |  n_jobs={a.n_jobs}\n", flush=True)

    t0 = time.perf_counter()
    results = Parallel(n_jobs=a.n_jobs, verbose=0)(
        delayed(run_fold)(part, k, tr, te, X, y, a) for part, k, tr, te in tasks)
    rows = [r for res in results for r in res[0]]
    preds = pd.concat([p for res in results for p in res[1]], ignore_index=True)
    print(f"cross-validation: {time.perf_counter() - t0:.0f}s "
          f"(slowest fold {max(res[2] for res in results):.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    ft = fold_table(df)
    summ = summarise(ft, preds, a)
    df.to_csv(out / "auc_folds.csv", index=False)
    ft.to_csv(out / "auc_fold_summary.csv", index=False)
    preds.to_csv(out / "auc_oof_preds.csv", index=False)
    summ.to_csv(out / "auc_summary.csv", index=False)

    perm = None
    if a.n_perm > 0:
        t1 = time.perf_counter()
        perm = pd.DataFrame(Parallel(n_jobs=a.n_jobs)(
            delayed(perm_one)(i, X, y, a) for i in range(-1, a.n_perm)))
        perm.to_csv(out / "auc_perm.csv", index=False)
        print(f"permutation null: {time.perf_counter() - t1:.0f}s", flush=True)

    (out / "config.json").write_text(json.dumps({
        "task": "binary preterm vs term, AUC ceiling: linear vs nonlinear",
        "label": f"{TARGET_COLUMN} < {PRETERM_THRESHOLD_DAYS} days",
        "protocol": "outer stratified k-fold; 'nested' picks C/alpha by inner "
                    "stratified CV on the outer training rows only, refits, and "
                    "scores the outer fold once; 'fixed' tunes nothing. MinMax "
                    "scaler inside the pipeline.",
        "headline": "per-fold AUC; MLP = mean over init seeds. The spread across "
                    "folds is part of the result.",
        "perm_note": "fixed mode, first MLP seed, folds re-stratified on the "
                     "shuffled labels; perm = -1 is the unshuffled reference",
        "reading_zones": {"no_signal_below": NO_SIGNAL, "accessible_at": ACCESSIBLE,
                          "nonlinear_gap_at": NONLINEAR_GAP, "same_gap_below": SAME_GAP,
                          "swing_flag_at": a.swing},
        "n_rows": int(len(y)), "n_features": int(X.shape[1]),
        "n_preterm": int(y.sum()), "folds_from": a.folds_from,
        **{k: v for k, v in vars(a).items() if k not in ("data_dir", "out")},
        "partitions": {p: [v.tolist() for v in f] for p, f in partitions.items()},
        "sklearn": sklearn.__version__, "python": sys.version.split()[0],
    }, indent=2))

    report(ft, summ, perm, a)
    print(f"\ntotal {time.perf_counter() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
