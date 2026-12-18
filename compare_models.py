"""
Compare the saved MLP checkpoints against a freshly recomputed baseline.

Every checkpoint carries the split it was trained under (test_size, val_size,
seed, stratify). This script checks that those agree, rebuilds that one split
from the raw CSVs, recomputes the constant-prediction baselines from the
training fold, re-scores every saved model on all three folds, and prints a
head-to-head table sorted by capacity.

Nothing is re-trained: the weights are whatever `train.py` saved, which is the
best-epoch state, not the final one.

Error bars
----------
Both panels carry them, chosen with --errorbars:

    sd    (default) standard deviation of the per-row absolute errors -- how
          unevenly the model is wrong across patients
    se    standard error of the MAE (sd / sqrt n) -- the uncertainty on the
          plotted mean, the one to read when two bars are close
    seed  standard deviation of the fold MAE across the sweep's seeds, from
          sweep.py's sweep_summary.json (--spread-from); constant predictors
          have no seed and so no bar
    none

    python compare_models.py
    python compare_models.py models_16x1 models_64x1 --outdir comparison
    python compare_models.py sweep/best/* --errorbars seed \
        --spread-from sweep/sweep_summary.json

Outputs (in --outdir):
    comparison.csv        one row per model and per baseline, per fold,
                          including mae_sd_days / mae_se_days
    comparison.json       the same numbers plus the split that produced them
    comparison.png        test-fold MAE against capacity, with baseline lines
                          and error bars
"""

import argparse
import json
import os
import sys

import numpy as np

import train as T
from train import (
    FOLDS, COLOR_TRAIN, COLOR_VAL, COLOR_TEST, COLOR_ACCENT, COLOR_MUTED,
    collect_results, fold_stats, load_model, preprocess, save, caption,
    days_per_scaled_unit,
)
from train import plt

DEFAULT_DIRS = ("models_16x1", "models_64x1", "models_128x1",
                os.path.join("models", "big_model"))
CKPT_NAME = "mlp_gestational_age.pt"

# The split keys every checkpoint must agree on before a comparison means
# anything: different splits would put the models on different test rows.
# The run seed is deliberately not one of them -- checkpoints from a seed sweep
# differ there while sitting on identical rows.
SPLIT_KEYS = ("test_size", "val_size", "split_seed", "stratify")


def split_of(cfg):
    """The split a checkpoint was trained under.

    `split_seed` only exists in checkpoints written after the seed sweep landed;
    before that the one `seed` drove both the split and the initialisation.
    """
    out = {k: cfg.get(k) for k in SPLIT_KEYS}
    if out["split_seed"] is None:
        out["split_seed"] = cfg.get("seed")
    return out


def discover(paths):
    """Turn directories (or checkpoint paths) into (label, ckpt_path) pairs."""
    found = []
    for p in paths:
        ckpt = p if p.endswith(".pt") else os.path.join(p, CKPT_NAME)
        if not os.path.exists(ckpt):
            print(f"[skip] {p}: no {CKPT_NAME}")
            continue
        label = os.path.basename(os.path.dirname(os.path.abspath(ckpt)))
        found.append((label, ckpt))
    return found


def add_spread(stats, true_days, pred_days):
    """
    The dispersion behind a fold's MAE, which the MAE alone hides.

    `mae_sd_days` is the standard deviation of the per-row absolute errors --
    how unevenly the model is wrong across patients. `mae_se_days` is that
    divided by sqrt(n): the uncertainty on the plotted mean itself, which is
    the one to read when two bars are close.
    """
    abs_err = np.abs(np.asarray(pred_days, dtype=float)
                     - np.asarray(true_days, dtype=float))
    n = len(abs_err)
    sd = float(abs_err.std(ddof=1)) if n > 1 else 0.0
    stats["mae_sd_days"] = sd
    stats["mae_se_days"] = sd / np.sqrt(n) if n > 0 else 0.0
    return stats


def baseline_row(name, value_days, d, train_mean, train_median, span):
    """Score a constant predictor -- the same statistics used for the models."""
    per_fold = {}
    for fold in FOLDS:
        true_days = np.asarray(d.get(f"y_{fold}_days", []), dtype=float)
        if len(true_days) == 0:
            continue
        pred = np.full_like(true_days, value_days, dtype=float)
        per_fold[fold] = add_spread(
            fold_stats(true_days, pred, train_mean, train_median, span),
            true_days, pred)
    return {"label": name, "kind": "baseline", "hidden": None, "layers": None,
            "n_parameters": 0, "best_epoch": None, "folds": per_fold}


def model_row(label, ckpt_path, d, device):
    model, ckpt = load_model(ckpt_path, device=device)
    arch = ckpt["architecture"]
    cfg = ckpt.get("config", {})
    results, baselines = collect_results(model, d, device)

    n_feat_saved = arch["n_features"]
    n_feat_now = d["X_train"].shape[1]
    if n_feat_saved != n_feat_now:
        raise SystemExit(f"{label}: checkpoint expects {n_feat_saved} features, "
                         f"the rebuilt split has {n_feat_now}")

    for f in results:
        add_spread(results[f]["stats"], results[f]["true_days"],
                   results[f]["pred_days"])

    return {"label": label, "kind": "model",
            "hidden": arch["hidden"], "layers": arch["n_layers"],
            "n_parameters": arch["n_parameters"],
            "dropout": arch.get("dropout"),
            "best_epoch": ckpt.get("training_info", {}).get("best_epoch"),
            "monitored": ckpt.get("training_info", {}).get("monitored"),
            "split": split_of(cfg),
            "seed": cfg.get("seed"),
            "folds": {f: results[f]["stats"] for f in results},
            "baselines_seen_at_train_time": baselines}, ckpt


def load_seed_spread(path):
    """
    Per-architecture MAE spread across the sweep's seeds, from
    sweep.py's sweep_summary.json.

    This is a different quantity from `mae_sd_days`: it says how much the same
    architecture moves when only the initialisation changes, which is the
    number that decides whether one model really beat another or just drew a
    friendlier seed.
    """
    with open(path) as fh:
        summary = json.load(fh)
    keys = (("train", "train_mae_days"), ("val", "val_mae_days"),
            ("test", "test_mae_days"))
    out = {}
    for arch, per_seed in summary.get("runs", {}).items():
        folds = {}
        for fold, key in keys:
            vals = [r[key] for r in per_seed.values()
                    if r and r.get(key) is not None]
            if len(vals) > 1:
                folds[fold] = {"sd": float(np.std(vals, ddof=1)),
                               "mean": float(np.mean(vals)),
                               "n_seeds": len(vals)}
        if folds:
            out[arch] = folds
    return out


def error_bar(row, fold, mode):
    """The half-length of one error bar, in days. NaN when there is none."""
    if mode == "none":
        return np.nan
    stats = row["folds"].get(fold)
    if mode in ("sd", "se"):
        if not stats:
            return np.nan
        return stats.get("mae_sd_days" if mode == "sd" else "mae_se_days", np.nan)
    if mode == "seed":
        # Constant predictors have no seed to vary, so they get no bar.
        return row.get("seed_spread", {}).get(fold, {}).get("sd", np.nan)
    return np.nan


def error_bar_note(mode, rows):
    if mode == "none":
        return ""
    if mode == "sd":
        return "error bars: +/-1 SD of the per-row absolute errors"
    if mode == "se":
        return "error bars: +/-1 SE of the MAE (SD / sqrt n)"
    n = {r.get("seed_spread", {}).get("test", {}).get("n_seeds")
         for r in rows if r.get("seed_spread")}
    n = sorted(v for v in n if v)
    counted = f" across {n[0]} seeds" if len(n) == 1 else " across the sweep seeds"
    return f"error bars: +/-1 SD of the fold MAE{counted} (constant predictors have none)"


def stored_test_mae(ckpt_dir):
    """What the training run itself recorded, for a reproduction check."""
    path = os.path.join(ckpt_dir, "metrics.json")
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        m = json.load(fh)
    return m.get("folds", {}).get("test", {}).get("mae_days")


def table(rows, folds, span):
    """The printed comparison. Models by capacity, baselines underneath."""
    out = []
    models = [r for r in rows if r["kind"] == "model"]
    bases = [r for r in rows if r["kind"] == "baseline"]

    head = (f"{'model':<16}{'arch':>10}{'params':>9}{'seed':>6}{'best ep':>9}"
            + "".join(f"{f + ' MAE':>11}" for f in folds)
            + f"{'test R2':>10}{'test <=14d':>12}{'vs median':>11}")
    out.append(head)
    out.append("-" * len(head))

    for r in models:
        arch = f"{r['hidden']}x{r['layers']}"
        line = (f"{r['label']:<16}{arch:>10}{r['n_parameters']:>9,}"
                f"{str(r.get('seed', '--')):>6}{str(r['best_epoch']):>9}")
        for f in folds:
            s = r["folds"].get(f)
            line += f"{s['mae_days']:>11.2f}" if s else f"{'--':>11}"
        t = r["folds"].get("test")
        line += (f"{t['r2']:>10.3f}{100 * t['within_14_days']:>11.1f}%"
                 f"{t['improvement_over_median_pct']:>10.1f}%") if t else ""
        out.append(line)

    out.append("-" * len(head))
    for r in bases:
        line = f"{r['label']:<16}{'--':>10}{'--':>9}{'--':>6}{'--':>9}"
        for f in folds:
            s = r["folds"].get(f)
            line += f"{s['mae_days']:>11.2f}" if s else f"{'--':>11}"
        t = r["folds"].get("test")
        line += f"{t['r2']:>10.3f}{100 * t['within_14_days']:>11.1f}%{'--':>11}" if t else ""
        out.append(line)

    out.append("")
    out.append(f"  MAE in days. 1.0 scaled unit = {span:.1f} days. "
               "'vs median' is the test-fold improvement over always "
               "predicting the training median.")
    return "\n".join(out)


def figure(rows, folds, outdir, note, errorbars="sd"):
    models = [r for r in rows if r["kind"] == "model" and "test" in r["folds"]]
    bases = [r for r in rows if r["kind"] == "baseline" and "test" in r["folds"]]
    if not models:
        return []

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    # left: MAE against capacity, one line per fold, baselines as flat rules
    ax = axes[0]
    x = np.arange(len(models))
    colors = {"train": COLOR_TRAIN, "val": COLOR_VAL, "test": COLOR_TEST}
    for f in folds:
        y = [r["folds"][f]["mae_days"] if f in r["folds"] else np.nan for r in models]
        e = [error_bar(r, f, errorbars) for r in models]
        ax.errorbar(x, y, yerr=None if np.all(np.isnan(e)) else np.nan_to_num(e),
                    fmt="o-", color=colors.get(f, COLOR_MUTED), lw=1.8,
                    capsize=4, elinewidth=1.1, label=f)
    for r, ls in zip(bases, ("--", ":")):
        v = r["folds"]["test"]["mae_days"]
        ax.axhline(v, color=COLOR_ACCENT, ls=ls, lw=1.3,
                   label=f"{r['label']} (test)")
        e = error_bar(r, "test", errorbars)
        if np.isfinite(e) and e > 0:
            # the baseline's own spread, so a model inside this band is not
            # distinguishable from predicting one number for everyone
            ax.axhspan(v - e, v + e, color=COLOR_ACCENT, alpha=0.07, lw=0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['hidden']}x{r['layers']}\n{r['n_parameters']:,}p"
                        for r in models], fontsize=8)
    ax.set_xlabel("hidden units x layers")
    ax.set_ylabel("MAE (days)")
    ax.set_title("Error against capacity")
    ax.legend(fontsize=8)

    # right: test fold only, model against the two constant predictors
    ax = axes[1]
    width = 0.8 / (1 + len(bases))
    model_err = [error_bar(r, "test", errorbars) for r in models]
    bar_kw = dict(capsize=4, ecolor="#444444", error_kw={"elinewidth": 1.1})
    ax.bar(x - width, [r["folds"]["test"]["mae_days"] for r in models], width,
           color=COLOR_TEST, label="MLP (test)",
           yerr=None if np.all(np.isnan(model_err)) else np.nan_to_num(model_err),
           **bar_kw)
    for i, r in enumerate(bases):
        e = error_bar(r, "test", errorbars)
        ax.bar(x + i * width, [r["folds"]["test"]["mae_days"]] * len(models),
               width, color=COLOR_MUTED if i == 0 else COLOR_ACCENT, alpha=0.75,
               label=r["label"],
               yerr=None if not np.isfinite(e) else [e] * len(models), **bar_kw)
    for xi, r, e in zip(x - width, models, model_err):
        v = r["folds"]["test"]["mae_days"]
        ax.text(xi, v + (e if np.isfinite(e) else 0.0), f"{v:.1f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([r["label"] for r in models], fontsize=8, rotation=15)
    ax.set_ylabel("test MAE (days)")
    ax.set_title("Test fold vs constant predictions")
    # headroom so the legend never sits on top of the tallest bar or its whisker
    tops = [r["folds"]["test"]["mae_days"] + (0.0 if not np.isfinite(e) else e)
            for r, e in zip(models + bases,
                            model_err + [error_bar(b, "test", errorbars)
                                         for b in bases])]
    ax.set_ylim(0, max(tops) * 1.35)
    ax.legend(fontsize=8, loc="upper center", ncol=1 + len(bases), frameon=False)

    fig.suptitle("Saved models vs recomputed baseline", fontsize=13)
    fig.tight_layout()
    caption(fig, note)
    os.makedirs(outdir, exist_ok=True)
    return [save(fig, outdir, "comparison.png")]


def write_csv(rows, folds, path):
    cols = ["mae_days", "mae_sd_days", "mae_se_days", "medae_days", "rmse_days",
            "r2", "pearson_r", "within_7_days", "within_14_days", "bias_days",
            "improvement_over_median_pct", "preterm_accuracy",
            "preterm_sensitivity", "preterm_specificity"]
    with open(path, "w") as fh:
        fh.write("label,kind,hidden,layers,n_parameters,seed,best_epoch,fold,n,"
                 + ",".join(cols) + ",mae_sd_across_seeds_days,n_seeds\n")
        for r in rows:
            for f in folds:
                s = r["folds"].get(f)
                if not s:
                    continue
                seed_sd = r.get("seed_spread", {}).get(f, {})
                fh.write(f"{r['label']},{r['kind']},{r['hidden']},{r['layers']},"
                         f"{r['n_parameters']},{r.get('seed')},{r['best_epoch']},"
                         f"{f},{s['n']},"
                         + ",".join(f"{s.get(c, float('nan')):.6g}" for c in cols)
                         + f",{seed_sd.get('sd', '')},{seed_sd.get('n_seeds', '')}\n")
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dirs", nargs="*", default=list(DEFAULT_DIRS),
                   help="Model directories (or .pt paths). Default: the four "
                        "saved runs.")
    p.add_argument("--data-dir", default=None,
                   help="Raw CSV directory. Default: whatever train.py uses.")
    p.add_argument("--outdir", default="comparison")
    p.add_argument("--device", default=None)
    p.add_argument("--no-figures", action="store_true")
    p.add_argument("--errorbars", default="sd", choices=("sd", "se", "seed", "none"),
                   help="What the error bars show: 'sd' the standard deviation "
                        "of the per-row absolute errors, 'se' the standard "
                        "error of the MAE, 'seed' the spread of the MAE across "
                        "the sweep seeds (needs --spread-from).")
    p.add_argument("--spread-from", default=None,
                   help="sweep_summary.json from sweep.py, for --errorbars seed.")
    args = p.parse_args(argv)

    if args.errorbars == "seed" and not args.spread_from:
        raise SystemExit("--errorbars seed needs --spread-from "
                         "<sweep>/sweep_summary.json")

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    found = discover(args.dirs)
    if not found:
        raise SystemExit("no checkpoints found")

    # ---- one split, agreed on by every checkpoint -------------------------
    splits = {}
    for label, ckpt_path in found:
        cfg = torch.load(ckpt_path, map_location="cpu").get("config", {})
        splits[label] = tuple(split_of(cfg)[k] for k in SPLIT_KEYS)
    distinct = set(splits.values())
    if len(distinct) != 1:
        for label, s in splits.items():
            print(f"  {label}: " + ", ".join(f"{k}={v}" for k, v in zip(SPLIT_KEYS, s)))
        raise SystemExit("checkpoints disagree on the split; they were scored on "
                         "different rows and cannot be compared")
    split = dict(zip(SPLIT_KEYS, distinct.pop()))
    print("Split shared by all checkpoints: "
          + ", ".join(f"{k}={v}" for k, v in split.items()))

    d = preprocess(
        data_dir=args.data_dir or T.DEFAULT_DATA_DIR,
        test_size=split["test_size"], val_size=split["val_size"],
        seed=split["split_seed"], stratify=bool(split["stratify"]),
    )
    folds = [f for f in FOLDS if len(d.get(f"X_{f}", [])) > 0]
    span = days_per_scaled_unit(d["target_scaler"])

    # ---- baselines, recomputed from the training fold ---------------------
    train_days = np.asarray(d["y_train_days"], dtype=float)
    train_mean = float(train_days.mean())
    train_median = float(np.median(train_days))
    print(f"Recomputed baseline from {len(train_days)} training rows: "
          f"mean {train_mean:.2f} d, median {train_median:.2f} d, "
          f"span {span:.1f} d/scaled unit")

    rows = [
        baseline_row("always mean", train_mean, d, train_mean, train_median, span),
        baseline_row("always median", train_median, d, train_mean, train_median, span),
    ]

    # ---- the saved models -------------------------------------------------
    seed_spread = load_seed_spread(args.spread_from) if args.spread_from else {}
    if args.spread_from:
        print(f"Seed spread from {args.spread_from}: "
              + ", ".join(f"{a} n={list(v.values())[0]['n_seeds']}"
                          for a, v in sorted(seed_spread.items())))

    checks = []
    for label, ckpt_path in found:
        row, ckpt = model_row(label, ckpt_path, d, device)
        row["seed_spread"] = seed_spread.get(
            f"{row['hidden']}x{row['layers']}", {})
        rows.append(row)
        was = stored_test_mae(os.path.dirname(ckpt_path))
        now = row["folds"].get("test", {}).get("mae_days")
        if was is not None and now is not None:
            checks.append((label, was, now))
        if row["best_epoch"] is None:                # older checkpoint layout
            row["best_epoch"] = (json.load(open(os.path.join(
                os.path.dirname(ckpt_path), "metrics.json")))
                .get("training", {}).get("best_epoch")
                if os.path.exists(os.path.join(os.path.dirname(ckpt_path),
                                               "metrics.json")) else None)

    rows.sort(key=lambda r: (r["kind"] != "model", r["n_parameters"]))

    # ---- report -----------------------------------------------------------
    print()
    print(table(rows, folds, span))

    if checks:
        print("\nReproduction check (test MAE now vs what each run recorded):")
        for label, was, now in checks:
            flag = "ok" if abs(was - now) < 1e-4 else f"DIFFERS by {now - was:+.6f} d"
            print(f"  {label:<16}{was:>9.4f} -> {now:>9.4f}   {flag}")

    best = min((r for r in rows if r["kind"] == "model"),
               key=lambda r: r["folds"]["test"]["mae_days"])
    base = min((r for r in rows if r["kind"] == "baseline"),
               key=lambda r: r["folds"]["test"]["mae_days"])
    bt = best["folds"]["test"]["mae_days"]
    bb = base["folds"]["test"]["mae_days"]
    bt_sd = best["folds"]["test"].get("mae_sd_days", float("nan"))
    bt_se = best["folds"]["test"].get("mae_se_days", float("nan"))
    bb_se = base["folds"]["test"].get("mae_se_days", float("nan"))
    print(f"\nBest on test: {best['label']} ({best['hidden']}x{best['layers']}, "
          f"{best['n_parameters']:,} params) at {bt:.2f} d MAE "
          f"(SD {bt_sd:.2f}, SE {bt_se:.2f}). "
          f"Strongest baseline: {base['label']} at {bb:.2f} d "
          f"({100 * (bb - bt) / bb:+.1f}% for the model).")
    # A gap smaller than the error bars is not a result.
    gap = bb - bt
    pooled = float(np.hypot(bt_se, bb_se))
    if np.isfinite(pooled) and pooled > 0 and abs(gap) < pooled:
        print(f"  The {abs(gap):.2f} d gap is inside the +/-{pooled:.2f} d "
              f"uncertainty on the difference: on this test fold the two are "
              f"not distinguishable.")

    # ---- files ------------------------------------------------------------
    os.makedirs(args.outdir, exist_ok=True)
    csv_path = write_csv(rows, folds, os.path.join(args.outdir, "comparison.csv"))
    json_path = os.path.join(args.outdir, "comparison.json")
    with open(json_path, "w") as fh:
        json.dump({"split": split, "days_per_scaled_unit": span,
                   "baseline": {"train_mean_days": train_mean,
                                "train_median_days": train_median,
                                "n_train": int(len(train_days))},
                   "n_per_fold": {f: int(len(d[f"X_{f}"])) for f in folds},
                   "rows": rows}, fh, indent=2, default=float)
    written = [csv_path, json_path]

    if not args.no_figures:
        note = (f"split seed {split['split_seed']}, test {split['test_size']}, "
                f"val {split['val_size']}; baseline recomputed from "
                f"{len(train_days)} training rows")
        bars = error_bar_note(args.errorbars, rows)
        if bars:
            note += "\n" + bars
        written += figure(rows, folds, args.outdir, note,
                          errorbars=args.errorbars)

    print(f"\n[SAVED] {args.outdir}")
    for path in written:
        print("        ", os.path.basename(path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
