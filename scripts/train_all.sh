#!/usr/bin/env bash
# Trains every agent, JOBS at a time (default 4). Finished runs are skipped.
set -euo pipefail
export OMP_NUM_THREADS=1
for variant in ppo ppo_shield sac sac_shield ppo_blind ppo_nominal ppo_nse; do
  for seed in 0 1 2 3 4; do
    [ -f "results/models/${variant}_${seed}.zip" ] || echo "$variant $seed"
  done
done | xargs -P "${JOBS:-4}" -L 1 python -m mmrl.train
