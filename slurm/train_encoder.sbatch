#!/bin/bash
#SBATCH --job-name=go-encoder
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=12 --mem=96G --gpus-per-node=1
#SBATCH --time=20:00:00
# One style encoder of family A on one GPU. Resubmitting the same command resumes from last.pt.
#   sbatch --export=ALL,NAME=open80k96,ARGS="--seed 62 --symmetry-augment --open-prob 0.8 --k-moves 96 --epochs 30" slurm/train_encoder.sbatch
# With external players (train3.py): add  SCRIPT=train3.py  and  --ext-store $GO_WORK/external/ext-store --ext-frac 0.5 --ext-loss separate
set -euo pipefail
: "${GO_WORK:?set GO_WORK}" "${NAME:?set NAME}"
SCRIPT=${SCRIPT:-train2.py}
python -B src/encoders/$SCRIPT --store "$GO_WORK/store" --run-dir "$GO_WORK/runs/run-p3-$NAME" ${ARGS:-}
