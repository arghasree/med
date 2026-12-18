#!/bin/bash
#SBATCH --job-name=finnbrain_cascade14_plots
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=0:20:00
#SBATCH --output=/scratch/arghasre/olson/finnbrain/logs/finnbrain_cascade14_plots_%j.out
#SBATCH --error=/scratch/arghasre/olson/finnbrain/logs/finnbrain_cascade14_plots_%j.err

# Figures for the (cancelled) week-14 cascade run, using only the seeds that
# finished.  logs.json and summary.csv are rewritten after each completed seed,
# so they hold exactly the finished seeds; a half-done seed (e.g. only
# cascade_full_seed3.pt, no router / per-sample files) is ignored.
#   1. summary_agg.csv  (mean +/- sd over finished seeds; never written because the run was cancelled)
#   2. all cascade_router figures, once per router mode (per-sample plots use --plot_seed)
# Usage:  sbatch run_cascade_plots_week14.sh [run_name] [plot_seed]

set -euo pipefail
module load StdEnv/2023 python/3.10.13
source /scratch/arghasre/BGD_venv/bin/activate
export MPLCONFIGDIR="$SLURM_TMPDIR/mpl"

RUN_NAME=${1:-week14_mlp8x6}
PLOT_SEED=${2:-0}
FB=/scratch/arghasre/olson/finnbrain
export RUN_DIR=$FB/results_cascade/runs/$RUN_NAME
export PLOT_DIR=$FB/results_cascade/plots/$RUN_NAME
export PLOT_SEED

cd /scratch/arghasre/olson          # parent of the cascade_router package
python - <<'PY'
import json, os
from pathlib import Path
import pandas as pd
from cascade_router import plots
from cascade_router.run import summarise

run_dir, plot_dir = Path(os.environ["RUN_DIR"]), Path(os.environ["PLOT_DIR"])
seed = int(os.environ["PLOT_SEED"])
summary = pd.read_csv(run_dir / "summary.csv")
logs = json.loads((run_dir / "logs.json").read_text())

seeds = sorted(summary.seed.unique().tolist())
modes = [m for m, per in logs["router"].items()
         if all((run_dir / f"per_sample_{m}_seed{s}.csv").exists() for s in seeds) and per]
print(f"finished seeds: {seeds}")
print(f"router modes with all finished seeds: {modes}")
partial = sorted(int(p.stem.split("seed")[1]) for p in run_dir.glob("cascade_full_seed*.pt"))
skipped = [s for s in partial if s not in seeds]
if skipped:
    print(f"ignored (unfinished) seeds: {skipped}")
if seed not in seeds:
    seed = seeds[0]

agg = summarise(summary)
agg.insert(0, "n_seeds", len(seeds))
agg.to_csv(run_dir / "summary_agg.csv", index=False)
(run_dir / "seeds_used_for_plots.json").write_text(json.dumps(
    {"finished_seeds": seeds, "ignored_seeds": skipped, "modes": modes, "per_sample_plot_seed": seed}, indent=2))
pd.set_option("display.width", 200)
print(f"\nTEST split, mean (sd) over {len(seeds)} seeds, MAE in days:")
print(agg[agg.split == "test"].drop(columns=["split", "n_seeds"]).to_string(index=False, float_format=lambda v: f"{v:.2f}"))

for m in modes:
    out = plot_dir / m
    n = len(plots.make_all(run_dir, out, mode=m, seed=seed))
    print(f"{m}: wrote {n} plot files to {out}")
PY
