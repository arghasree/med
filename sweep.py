"""
Seed sweep, validation-based selection, then the comparison -- the whole
pipeline in one command.

    architectures x seeds  ->  train.py per cell   (sweep/runs/<arch>/seed<k>/)
    per architecture       ->  keep the run with the best VALIDATION MAE
                                                   (sweep/best/mlp_<arch>/)
    the three winners      ->  compare_models.py   (sweep/comparison/)

Why the split seed is pinned
----------------------------
`train.py --seed` drives the split, the weight initialisation and the batch
order together, so sweeping it would hand every run a different validation
fold -- and validation MAEs measured on different rows cannot be ranked
against each other. This pipeline therefore fixes `--split-seed` (one set of
train/val/test rows for the entire sweep) and varies `--seed`, so what moves
between runs is the initialisation and the batch order. That also keeps the
winners on identical test rows, which is what `compare_models.py` requires.

To ask the other question -- how much of the result is the split? -- run the
whole pipeline once per split seed:

    for s in 0 1 2; do python sweep.py --split-seed $s --outdir sweep_split$s; done

and compare the three summaries. Do not mix checkpoints from different split
seeds into one comparison.

Running it
----------
    python sweep.py
    python sweep.py --archs 16x1 64x1 128x1 --seeds 0 1 2 --split-seed 2
    python sweep.py --dry-run              # print the commands, train nothing
    python sweep.py --skip-existing        # reuse runs already on disk

Outputs (under --outdir, default `sweep`)
-----------------------------------------
    runs/<arch>/seed<k>/     every individual run, as train.py writes it
    best/mlp_<arch>/         the selected run per architecture, copied intact
    sweep_summary.csv        one row per (arch, seed): val, train and test MAE
    sweep_summary.json       the same plus the winners and the exact commands
    sweep_seeds.png          validation MAE per seed, winner marked, with the
                             across-seed mean +/- 1 SD behind it
    comparison/              compare_models.py output for the three winners,
                             its plots carrying the across-seed SD as error
                             bars (--errorbars)
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN_PY = os.path.join(HERE, "train.py")
COMPARE_PY = os.path.join(HERE, "compare_models.py")

DEFAULT_ARCHS = ("16x1", "64x1", "128x1")
DEFAULT_SEEDS = (0, 1, 2)
DEFAULT_SPLIT_SEED = 2

# What train.py writes per run; the winner is copied over wholesale so the
# selected directory is indistinguishable from a stand-alone training run.
RUN_FILES = ("mlp_gestational_age.pt", "metrics.json", "history.csv",
             "predictions.csv")


# --------------------------------------------------------------------------
# Architectures
# --------------------------------------------------------------------------

def parse_arch(text):
    """'128x1' -> (128, 1). Hidden units by layers, matching the run labels."""
    try:
        hidden, layers = text.lower().split("x")
        return int(hidden), int(layers)
    except ValueError:
        raise SystemExit(f"bad architecture {text!r}: expected <hidden>x<layers>, "
                         f"e.g. 128x1")


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def train_command(arch, seed, outdir, figdir, args):
    hidden, layers = parse_arch(arch)
    cmd = [sys.executable, TRAIN_PY,
           "--hidden", str(hidden), "--layers", str(layers),
           "--seed", str(seed), "--split-seed", str(args.split_seed),
           "--val-size", str(args.val_size), "--test-size", str(args.test_size),
           "--epochs", str(args.epochs),
           "--outdir", outdir, "--figdir", figdir]
    if args.dropout is not None:
        cmd += ["--dropout", str(args.dropout)]
    if args.data_dir:
        cmd += ["--data-dir", args.data_dir]
    if args.device:
        cmd += ["--device", args.device]
    if not args.run_figures:
        cmd += ["--no-figures"]
    if args.quiet:
        cmd += ["--quiet"]
    return cmd


def run_one(cmd, log_path, echo):
    """Run one training job, tee-ing its output to a per-run log."""
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w") as fh:
        fh.write(" ".join(cmd) + "\n\n")
        fh.write(proc.stdout)
        if proc.stderr:
            fh.write("\n--- stderr ---\n" + proc.stderr)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout[-4000:] + "\n" + proc.stderr[-4000:] + "\n")
        raise SystemExit(f"training failed ({proc.returncode}): {' '.join(cmd)}\n"
                         f"full log: {log_path}")
    if echo:
        print(f"      {time.time() - t0:.1f}s  -> {log_path}")
    return proc.stdout


def read_run(run_dir):
    """The numbers one run recorded. None if it did not produce metrics."""
    path = os.path.join(run_dir, "metrics.json")
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        m = json.load(fh)
    folds = m.get("folds", {})
    if "val" not in folds:
        raise SystemExit(
            f"{run_dir}: no validation fold in metrics.json. Selection needs "
            f"one -- rerun with --val-size greater than 0.")
    return {
        "val_mae_days": folds["val"]["mae_days"],
        "val_medae_days": folds["val"]["medae_days"],
        "val_rmse_days": folds["val"]["rmse_days"],
        "val_r2": folds["val"]["r2"],
        "train_mae_days": folds["train"]["mae_days"],
        # Carried for the record only. Selection never looks at it: the test
        # fold is scored once, by compare_models.py, after the winners are set.
        "test_mae_days": folds.get("test", {}).get("mae_days"),
        "best_epoch": m.get("training", {}).get("best_epoch"),
        "epochs_run": m.get("training", {}).get("epochs_run"),
        "n_parameters": m.get("architecture", {}).get("n_parameters"),
        "seconds": m.get("training", {}).get("seconds"),
    }


def has_run(run_dir):
    return all(os.path.exists(os.path.join(run_dir, f)) for f in RUN_FILES)


# --------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------

def select(runs, metric):
    """
    Best run per architecture on the validation fold.

    Ties break towards the lower seed, so the choice is reproducible rather
    than dict-order dependent.
    """
    winners = {}
    for arch, per_seed in runs.items():
        scored = [(r[metric], seed, r) for seed, r in sorted(per_seed.items())
                  if r and r.get(metric) is not None]
        if not scored:
            raise SystemExit(f"{arch}: no run produced {metric}")
        score, seed, row = min(scored, key=lambda t: (t[0], t[1]))
        winners[arch] = {"seed": seed, "score": score, "run": row}
    return winners


def copy_winner(src_dir, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    copied = []
    for name in RUN_FILES:
        src = os.path.join(src_dir, name)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(dst_dir, name))
            copied.append(name)
    with open(os.path.join(dst_dir, "SELECTED_FROM.txt"), "w") as fh:
        fh.write(os.path.abspath(src_dir) + "\n")
    return copied


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------

def sweep_table(runs, winners, metric, seeds):
    out = []
    head = (f"{'arch':<8}{'seed':>6}{'params':>9}{'best ep':>9}"
            f"{'train MAE':>11}{'val MAE':>10}{'val R2':>9}"
            f"{'test MAE':>11}{'':>4}")
    out.append(head)
    out.append("-" * len(head))
    for arch in runs:
        for seed in seeds:
            r = runs[arch].get(seed)
            if r is None:
                continue
            mark = "  <-- kept" if winners[arch]["seed"] == seed else ""
            test = ("--" if r["test_mae_days"] is None
                    else f"{r['test_mae_days']:.2f}")
            out.append(f"{arch:<8}{seed:>6}{r['n_parameters']:>9,}"
                       f"{str(r['best_epoch']):>9}{r['train_mae_days']:>11.2f}"
                       f"{r['val_mae_days']:>10.2f}{r['val_r2']:>9.3f}"
                       f"{test:>11}{mark}")
        spread = [runs[arch][s]["val_mae_days"] for s in seeds
                  if runs[arch].get(s)]
        if len(spread) > 1:
            out.append(f"{'':<8}{'spread':>6}{'':>9}{'':>9}{'':>11}"
                       f"{max(spread) - min(spread):>10.2f}"
                       f"   (val MAE, max - min across seeds)")
        out.append("")
    out.append(f"Selection metric: {metric} (validation fold only). "
               f"The test column is shown for the record and was not used.")
    return "\n".join(out)


def sweep_figure(runs, winners, seeds, outdir, note):
    """
    Validation MAE per seed, with the kept run marked and the across-seed
    mean +/- 1 SD behind it. The spread is the point: a winner that sits
    inside its own architecture's SD was picked by the seed, not by merit.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    archs = list(runs)
    x = np.arange(len(archs))
    fig, ax = plt.subplots(figsize=(7.5, 4.6))

    # mean +/- 1 SD of the validation MAE across seeds, drawn first so the
    # individual runs sit on top of it
    means, sds = [], []
    for a in archs:
        vals = [runs[a][s]["val_mae_days"] for s in seeds if runs[a].get(s)]
        means.append(np.mean(vals) if vals else np.nan)
        sds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
    ax.errorbar(x, means, yerr=sds, fmt="_", ms=26, color="#666666", lw=1.4,
                capsize=8, elinewidth=1.4, zorder=1,
                label="mean +/- 1 SD across seeds (val)")

    for i, seed in enumerate(seeds):
        cells = [runs[a].get(seed) or {} for a in archs]
        val = [c.get("val_mae_days", np.nan) for c in cells]
        test = [c.get("test_mae_days") or np.nan for c in cells]
        off = (i - (len(seeds) - 1) / 2) * 0.16
        ax.plot(x + off, val, "o", ms=8, color="#E69F00", alpha=0.85,
                label="validation" if i == 0 else None)
        ax.plot(x + off, test, "o", ms=6, mfc="none", color="#D55E00", alpha=0.55,
                label="test (not used for selection)" if i == 0 else None)
        for xi, v in zip(x + off, val):
            if np.isfinite(v):
                ax.annotate(str(seed), (xi, v), textcoords="offset points",
                            xytext=(0, 8), ha="center", fontsize=7, color="#555555")

    kept = [winners[a]["run"]["val_mae_days"] for a in archs]
    kept_x = [x[i] + (seeds.index(winners[a]["seed"]) - (len(seeds) - 1) / 2) * 0.16
              for i, a in enumerate(archs)]
    ax.plot(kept_x, kept, "*", ms=18, color="#009E73", zorder=5,
            label="kept (best val)")

    for xi, m, sd in zip(x, means, sds):
        if np.isfinite(m):
            ax.annotate(f"SD {sd:.2f} d", (xi, m + sd), textcoords="offset points",
                        xytext=(0, 10), ha="center", fontsize=8, color="#666666")

    ax.set_xticks(x)
    ax.set_xticklabels(archs)
    ax.set_xlabel("hidden units x layers")
    ax.set_ylabel("MAE (days)")
    ax.set_title("Seed sweep: which run each architecture keeps")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.text(0.5, -0.02, note, ha="center", va="top", fontsize=8, color="#555555")

    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "sweep_seeds.png")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def write_summary_csv(runs, winners, seeds, path):
    cols = ["train_mae_days", "val_mae_days", "val_medae_days", "val_rmse_days",
            "val_r2", "test_mae_days", "best_epoch", "epochs_run",
            "n_parameters", "seconds"]
    with open(path, "w") as fh:
        fh.write("arch,seed,kept," + ",".join(cols) + "\n")
        for arch in runs:
            for seed in seeds:
                r = runs[arch].get(seed)
                if r is None:
                    continue
                kept = int(winners[arch]["seed"] == seed)
                vals = ["" if r.get(c) is None else f"{r[c]:.6g}" for c in cols]
                fh.write(f"{arch},{seed},{kept}," + ",".join(vals) + "\n")
    return path


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--archs", nargs="+", default=list(DEFAULT_ARCHS),
                   help="Architectures as <hidden>x<layers>.")
    p.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS),
                   help="Run seeds: initialisation and batch order.")
    p.add_argument("--split-seed", type=int, default=DEFAULT_SPLIT_SEED,
                   help="Seeds the train/val/test split. Held fixed across the "
                        "whole sweep so validation MAEs are comparable.")
    p.add_argument("--outdir", default=os.path.join(HERE, "sweep"),
                   help="Root for runs, winners, summaries and the comparison.")
    p.add_argument("--select-on", default="val_mae_days",
                   choices=("val_mae_days", "val_medae_days", "val_rmse_days"),
                   help="Validation statistic the winner is chosen on.")
    # passed through to train.py
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--val-size", type=float, default=0.15)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--dropout", type=float, default=None,
                   help="Default: train.py's own.")
    p.add_argument("--data-dir", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--quiet", action="store_true",
                   help="Suppress per-epoch lines in the run logs.")
    p.add_argument("--run-figures", action="store_true",
                   help="Also write train.py's figure set for every run "
                        "(9 sets by default). Off to keep the sweep light.")
    # pipeline control
    p.add_argument("--skip-existing", action="store_true",
                   help="Reuse a run directory that already has all its files.")
    p.add_argument("--no-compare", action="store_true",
                   help="Stop after selection; skip compare_models.py.")
    p.add_argument("--errorbars", default="seed",
                   choices=("seed", "sd", "se", "none"),
                   help="Error bars on the comparison plots. 'seed' uses this "
                        "sweep's across-seed spread; 'sd'/'se' use the per-row "
                        "error spread within each fold.")
    p.add_argument("--no-figures", action="store_true",
                   help="Skip the sweep figure and the comparison figure.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print every command that would run, then exit.")
    args = p.parse_args(argv)

    if args.val_size <= 0:
        raise SystemExit("--val-size must be > 0: the whole point is selecting "
                         "on a validation fold")
    for arch in args.archs:
        parse_arch(arch)
    if len(set(args.seeds)) != len(args.seeds):
        raise SystemExit("--seeds contains duplicates")

    runs_root = os.path.join(args.outdir, "runs")
    best_root = os.path.join(args.outdir, "best")
    comp_dir = os.path.join(args.outdir, "comparison")

    print(f"Sweep: {len(args.archs)} architectures x {len(args.seeds)} seeds "
          f"= {len(args.archs) * len(args.seeds)} runs")
    print(f"  architectures : {', '.join(args.archs)}")
    print(f"  run seeds     : {', '.join(str(s) for s in args.seeds)}")
    print(f"  split seed    : {args.split_seed} (fixed -- identical rows "
          f"for every run)")
    print(f"  selecting on  : {args.select_on}")
    print(f"  outdir        : {args.outdir}\n")

    # ---- 1. train ---------------------------------------------------------
    commands = []
    runs = {arch: {} for arch in args.archs}
    for arch in args.archs:
        print(f"[{arch}]")
        for seed in args.seeds:
            run_dir = os.path.join(runs_root, arch, f"seed{seed}")
            fig_dir = os.path.join(run_dir, "figures")
            cmd = train_command(arch, seed, run_dir, fig_dir, args)
            commands.append(cmd)

            if args.dry_run:
                print("   ", " ".join(cmd))
                continue
            if args.skip_existing and has_run(run_dir):
                print(f"    seed {seed}: reusing {run_dir}")
            else:
                print(f"    seed {seed}: training", flush=True)
                run_one(cmd, os.path.join(run_dir, "train.log"), echo=True)
            runs[arch][seed] = read_run(run_dir)

    if args.dry_run:
        spread = (["--spread-from", os.path.join(args.outdir, "sweep_summary.json")]
                  if args.errorbars == "seed" else [])
        print("\n   ", " ".join([sys.executable, COMPARE_PY]
                                + [os.path.join(best_root, f"mlp_{a}")
                                   for a in args.archs]
                                + ["--outdir", comp_dir,
                                   "--errorbars", args.errorbars] + spread))
        print("\n(dry run: nothing was trained)")
        return 0

    # ---- 2. select on the validation fold ---------------------------------
    winners = select(runs, args.select_on)
    print()
    print(sweep_table(runs, winners, args.select_on, args.seeds))

    best_dirs = []
    print("\nKept per architecture:")
    for arch in args.archs:
        w = winners[arch]
        src = os.path.join(runs_root, arch, f"seed{w['seed']}")
        dst = os.path.join(best_root, f"mlp_{arch}")
        copy_winner(src, dst)
        best_dirs.append(dst)
        print(f"  {arch:<8} seed {w['seed']}  {args.select_on} "
              f"{w['score']:.2f} d  ->  {dst}")

    # ---- 3. summaries -----------------------------------------------------
    os.makedirs(args.outdir, exist_ok=True)
    written = [write_summary_csv(runs, winners, args.seeds,
                                 os.path.join(args.outdir, "sweep_summary.csv"))]
    summary_path = os.path.join(args.outdir, "sweep_summary.json")
    with open(summary_path, "w") as fh:
        json.dump({
            "archs": args.archs,
            "seeds": args.seeds,
            "split_seed": args.split_seed,
            "val_size": args.val_size,
            "test_size": args.test_size,
            "epochs": args.epochs,
            "select_on": args.select_on,
            "runs": {a: {str(s): r for s, r in runs[a].items()} for a in runs},
            "winners": {a: {"seed": winners[a]["seed"],
                            "score": winners[a]["score"],
                            "dir": os.path.join(best_root, f"mlp_{a}")}
                        for a in winners},
            "commands": [" ".join(c) for c in commands],
        }, fh, indent=2, default=float)
    written.append(summary_path)

    if not args.no_figures:
        note = (f"split seed {args.split_seed}, val {args.val_size}, "
                f"test {args.test_size}; seeds vary initialisation and batch "
                f"order only")
        written.append(sweep_figure(runs, winners, args.seeds, args.outdir, note))

    print(f"\n[SAVED] {args.outdir}")
    for path in written:
        print("        ", os.path.basename(path))

    # ---- 4. compare the winners ------------------------------------------
    if args.no_compare:
        return 0

    # The sweep knows something a stand-alone comparison cannot: how far each
    # architecture moves on seed alone. Hand that over as the error bars.
    cmd = [sys.executable, COMPARE_PY] + best_dirs + ["--outdir", comp_dir]
    if args.errorbars == "seed":
        cmd += ["--errorbars", "seed", "--spread-from", summary_path]
    else:
        cmd += ["--errorbars", args.errorbars]
    if args.data_dir:
        cmd += ["--data-dir", args.data_dir]
    if args.device:
        cmd += ["--device", args.device]
    if args.no_figures:
        cmd += ["--no-figures"]

    print(f"\n{'=' * 78}\nComparison of the {len(best_dirs)} selected models\n"
          f"{'=' * 78}\n")
    proc = subprocess.run(cmd, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"comparison failed ({proc.returncode}): {' '.join(cmd)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
