#!/bin/bash
#SBATCH --job-name=go-final
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=12 --mem=200G
#SBATCH --time=01:00:00
# Final scoring from cached embeddings and rank features to submission.csv (CPU only, about 25 minutes on 12 cores).
set -euo pipefail
: "${GO_WORK:?set GO_WORK}"
export OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12
python -B src/scoring/soft_assign.py selftest
python -B src/pipeline/run_final.py --config configs/final_system.json --workers 12
