#!/bin/bash
#SBATCH --account=aip-guzdial
#SBATCH --job-name=ptb_train
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=/scratch/arghasre/olson/train-%j.out
#SBATCH --error=/scratch/arghasre/olson/train-%j.err

set -euo pipefail
module load StdEnv/2023 python/3.11 scipy-stack/2025a

PROJ=/scratch/arghasre/olson
cd "$PROJ"

python -c "import numpy, sklearn, torch; print('numpy', numpy.__version__, '| sklearn', sklearn.__version__, '| torch', torch.__version__)"

echo; echo "########## 1. DEFAULT: 4x512 ReLU MLP, dropout 0.3, MAE loss ##########"
python train.py

echo; echo "########## 2. NOTEBOOK-STYLE: no validation fold, full budget ##########"
python train.py --val-size 0 --no-early-stop --epochs 300 \
    --outdir "$PROJ/models_noval" --figdir "$PROJ/figures_noval"

echo; echo "########## 3. SEED SWEEP: how much of the test MAE is the split? ##########"
for s in 0 1 2 3 4; do
    python train.py --seed "$s" --quiet --no-save --no-figures 2>/dev/null \
        | awk -v s="$s" '/^  test /{printf "  seed %s -> test MAE %s days (median baseline %s)\n", s, $3, $0}' \
        | head -1
done

echo; echo "ALL RUNS COMPLETED"
