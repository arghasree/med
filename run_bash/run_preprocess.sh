#!/bin/bash
#SBATCH --account=aip-guzdial
#SBATCH --job-name=ptb_preprocess
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=/scratch/arghasre/Mashfiq/Arghasree/David_olson/preprocess-%j.out
#SBATCH --error=/scratch/arghasre/Mashfiq/Arghasree/David_olson/preprocess-%j.err

set -euo pipefail
module load StdEnv/2023 python/3.11 scipy-stack/2025a

PROJ=/scratch/arghasre/Mashfiq/Arghasree/David_olson
VENV=$PROJ/venv

if [ ! -d "$VENV" ]; then
    echo "[setup] creating venv at $VENV"
    virtualenv --no-download "$VENV"
    source "$VENV/bin/activate"
    pip install --no-index --upgrade pip
    pip install --no-index scikit-learn joblib
else
    source "$VENV/bin/activate"
fi

python -c "import numpy, pandas, sklearn, joblib; print('numpy', numpy.__version__, '| pandas', pandas.__version__, '| sklearn', sklearn.__version__, '| joblib', joblib.__version__)"

cd "$PROJ"

echo; echo "########## 1. DEFAULT (stratified, scale after split) ##########"
python data_preprocess.py

echo; echo "########## 2. WITH A VALIDATION FOLD ##########"
python data_preprocess.py --val-size 0.15 --outdir "$PROJ/processed_with_val"

echo; echo "########## 3. NOTEBOOK BEHAVIOUR, for comparison ##########"
python data_preprocess.py --no-stratify --scale-before-split --single-scaler --no-save

echo; echo "########## 4. SEED SWEEP: is the preterm share stable? ##########"
for s in 0 1 2 3 4 5 6 7; do
    python data_preprocess.py --seed $s --no-save 2>/dev/null | awk -v s=$s '/^  test  /{printf "  stratified   seed %d -> test preterm %s (%s rows)\n", s, $5, $4}'
    python data_preprocess.py --seed $s --no-stratify --no-save 2>/dev/null | awk -v s=$s '/^  test  /{printf "  unstratified seed %d -> test preterm %s (%s rows)\n", s, $5, $4}'
done

echo; echo "ALL RUNS COMPLETED"
