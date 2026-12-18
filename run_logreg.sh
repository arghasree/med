#!/bin/bash
#SBATCH --job-name=logreg_router
#SBATCH --account=aip-guzdial
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=1:00:00
#SBATCH --output=/scratch/arghasre/olson/logs/logreg_%j.out
#SBATCH --error=/scratch/arghasre/olson/logs/logreg_%j.err

# The soft router: a logistic regression's class probability used as a blend
# weight between the base model and the first cascade head.
#
#     yhat = (1 - p) * f_base(x) + p * f_head1(x),   p = P(term | x)
#
# Cost is 5 base fits plus the cascade heads - the same work run_cascade.sh
# does. The logistic regressions are on <= 108 rows and cost nothing next to
# that, and the (C, T) sweep refits no network at all. CPU on purpose.
#
# NOT SUBMITTED. Set the env lines, then: sbatch run_logreg.sh

set -euo pipefail
module --force purge
module load StdEnv/2023 python/3.11.5
source /home/arghasre/scratch/BGD_venv/bin/activate
cd /scratch/arghasre/olson
mkdir -p logs

# 1. the headline: p from a logistic regression on the 8-d frozen latent - the
#    same space the trust-region and local-error routers measure in, so the
#    routers differ in their rule and not in their ruler. Same folds, same base
#    model, same cascade as results/cascade.
python logreg_router.py --out results/logreg \
    --omega 1.5 --ratio 1.5 --softness 7 \
    --features latent --C 1.0 --sweep \
    --folds-from results/weighted/config.json

# 2. every figure: l1 systems, l2 is p any good, l3 where p lands, l4 the blend
#    drawn per row, l5 the tau quadrants, l6 the temperature surface, l7 what it
#    bought, l8 what it reads, l9 p on the latent plane, l10 the subgroups.
#    Reads the CSVs, refits nothing.
python plots_logreg.py --dir results/logreg --fold 0

# 3. the picture w8 draws, base against the blend
python plot_w8_cell.py --dir results/logreg --cells base soft \
    --no-neutral --name logreg_pred_vs_true

# 4. the same router reading the 23 raw features instead of the latent. This is
#    the linear classifier auc_ceiling.py already scored, so its AUC is a known
#    quantity - if it routes as well as the latent one, the backbone is not
#    contributing anything the router needed.
python logreg_router.py --out results/logreg_raw \
    --omega 1.5 --ratio 1.5 --softness 7 \
    --features raw --C 1.0 --sweep \
    --folds-from results/weighted/config.json
python plots_logreg.py --dir results/logreg_raw --fold 0

# 5. sensitivity: a re-based p. 'balanced' changes what p MEANS - it is no
#    longer P(term) but a prevalence-corrected score - so the blend is no longer
#    a posterior average. Run as a check, not as the headline.
python logreg_router.py --out results/logreg_balanced \
    --omega 1.5 --ratio 1.5 --softness 7 \
    --features latent --C 1.0 --class-weight balanced \
    --folds-from results/weighted/config.json
