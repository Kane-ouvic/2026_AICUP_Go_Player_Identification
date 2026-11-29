#!/bin/bash
#SBATCH --job-name=go-tokens
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=96 --mem=760G --gpus-per-node=8
#SBATCH --time=04:00:00
# Frozen-HumanSL move tokens, one process per GPU (rank r of WORLD). For several nodes use WORLD = 8 x nodes and OFFSET.
set -euo pipefail
: "${GO_WORK:?set GO_WORK}"
WORLD=${WORLD:-8}; OFFSET=${OFFSET:-0}
for i in $(seq 0 7); do
  CUDA_VISIBLE_DEVICES=$i python -B src/katago/kg_tokens.py --rank $((OFFSET + i)) --world "$WORLD" --out "$GO_WORK/tokens" \
    --groups real,harness,train --workers 11 &
done
wait
