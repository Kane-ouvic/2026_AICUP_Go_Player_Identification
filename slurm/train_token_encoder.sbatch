#!/bin/bash
#SBATCH --job-name=go-kx
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=12 --mem=96G --gpus-per-node=1
#SBATCH --time=06:00:00
# One HumanSL-token encoder (family B: train_kg.py; family C: train_kg2.py with external players).
#   sbatch --export=ALL,NAME=kx50RjE150,ARGS="--ext-tokens $GO_WORK/ext-tokens --ext-frac 0.5 --ext-loss joint --dropout 0.3 --k-moves 96 --epochs 150 --seed 130" slurm/train_token_encoder.sbatch
# After training the script embeds the harness games and the real new-pool games with best_few.pt.
set -euo pipefail
: "${GO_WORK:?set GO_WORK}" "${NAME:?set NAME}"
df -BG --output=avail /dev/shm | tail -1      # the DataLoader workers need shared memory
python -B src/katago/train_kg2.py --tokens "$GO_WORK/tokens" --run-dir "$GO_WORK/kx-runs/$NAME" --name "$NAME" ${ARGS:-}
