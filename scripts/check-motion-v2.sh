#!/bin/bash
# Evaluate selected checkpoints as the local 2,000-update job produces them.
set -euo pipefail
cd "$(dirname "$0")/.."
out=runs/v2
run=$out/lafan40
for update in 400 1000 1500 2000; do
    id=$(printf '%06d' "$update")
    while [[ ! -s "$run/ckpt/actor_$id.npz" ]]; do
        if [[ -e "$run/HALTED" || -e "$run/DIVERGED" || -e "$run/DONE" ]] || grep -q '^rise ' "$out/status"; then
            echo "Training ended before checkpoint $id" >&2
            exit 1
        fi
        sleep 60
    done
    if [[ -f "$out/candidate-$id/verify.log" ]] && grep -q ' / 120 passed' "$out/candidate-$id/verify.log"; then
        continue
    fi
    if bash scripts/evaluate-motion-v2.sh "$update" >"$out/check-$id.log" 2>&1; then
        echo "$update passed the sequence tests"
    else
        echo "$update needs review. Inspect $out/check-$id.log"
    fi
done
