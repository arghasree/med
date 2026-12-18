# #!/bin/bash
# #SBATCH --job-name=knn_router
# #SBATCH --account=aip-guzdial
# #SBATCH --cpus-per-task=4
# #SBATCH --mem=8G
# #SBATCH --time=1:00:00
# #SBATCH --output=/scratch/arghasre/olson/logs/knn_%j.out
# #SBATCH --error=/scratch/arghasre/olson/logs/knn_%j.err

# # Local-error routing over the cascade's heads, and the comparison against the
# # routers that came before it.
# #
# # Cost is dominated by the out-of-fold calibration table: 1 + n_inner base fits
# # per outer fold, i.e. 30 mlp_8x2 fits on <= 108 rows. CPU on purpose, same as
# # run_cascade.sh - a network this size does not reach a GPU's floor.

# set -euo pipefail
# module --force purge
# module load StdEnv/2023 python/3.11.5
# source /home/arghasre/scratch/BGD_venv/bin/activate
# cd /scratch/arghasre/olson
# mkdir -p logs

# 0. the refactor that let knn_router.py reuse build_cascade / trust_region_route
#    must not have moved cascade_last_layer.py's own numbers. Rerun it into a
#    scratch directory and diff the summary against the committed one.
python cascade_last_layer.py --out results/_cascade_recheck \
    --omega 1.5 --ratio 1.5 --softness 7 \
    --distance nn --radius-pct 95 \
    --folds-from results/weighted/config.json
diff <(cut -d, -f1- results/cascade/cascade_summary.csv) \
     <(cut -d, -f1- results/_cascade_recheck/cascade_summary.csv) \
  && echo "[ok] cascade summary unchanged by the refactor" \
  || echo "[WARN] cascade summary MOVED - the refactor changed behaviour, stop here"

# 1. the router. Same folds, same base model, same cascade as results/cascade;
#    the only thing that differs is who gets asked.
python knn_router.py --out results/knn \
    --omega 1.5 --ratio 1.5 --softness 7 \
    --k 15 --sigma auto --min-neighbors 3 \
    --calibrate oof train --n-inner 5 --sweep \
    --folds-from results/weighted/config.json

# 2. the figures: k1 system comparison, k2 the decision table, k3 who answers,
#    k4 whether E_h(z) predicts anything, k5 the (K, sigma) surface, k6 the
#    in-sample calibration leak. Reads the CSVs, refits nothing.
python plots_knn.py --dir results/knn --fold 0

# 3. the picture w8 draws, base against the local-error router
python plot_w8_cell.py --dir results/knn --cells base knn \
    --no-neutral --name knn_pred_vs_true

# 4. sensitivity: K = 3 (the worked example in the write-up) and a fixed
#    bandwidth, to show the headline is not resting on the 'auto' rule
python knn_router.py --out results/knn_k3 \
    --omega 1.5 --ratio 1.5 --softness 7 \
    --k 3 --sigma 0.5 --n-inner 5 \
    --folds-from results/weighted/config.json
