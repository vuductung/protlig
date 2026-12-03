#!/usr/bin/env bash
# usage: ./run_seeds.sh [extra options], e.g. ./run_seeds.sh --p 0.2 --weight_decay 0.01
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
PY=.venv/bin/python
THREADS=3          # set to (performance cores) / 3

for seed in 0 1 2; do
  $PY -m molhiv.training --seed "$seed" --num_threads "$THREADS" --num_workers 0 "$@" \
      > "logs/seed_${seed}_$(date +%H%M%S).log" 2>&1 &
done
wait
echo "all seeds finished"