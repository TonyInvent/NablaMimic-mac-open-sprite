#!/bin/bash
# Run four development batches and two independent seeds.
set -euo pipefail
cd "$(dirname "$0")/.."
export SPRITE_PYTHON="$PWD/.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1
unset SPRITE_BUNDLE
base=${1:-runs/v2/v2-selected}
mkdir "$base"
failed=0
for seed in 17732 39126 91247 81276 27182 31415; do
    dest="$base/$seed"
    "$SPRITE_PYTHON" -m sprite.candidate 1000 "$dest" --tuned --seed "$seed"
    (
        cd "$dest"
        "$SPRITE_PYTHON" -m motion_controller.wrist_audit bundle wrists.json >audit.log
        bash opensprite-motion.sh --verify trials.jsonl --workers 5 >verify.log || test -s verify.log
        tail -1 verify.log
        if bash opensprite-motion.sh --sim --record bundle/replay.npz >simulation.json; then
            bash opensprite-motion.sh --replay >replay.json
            for axis in left_wrist_roll left_wrist_pitch right_wrist_roll; do
                "$SPRITE_PYTHON" -m motion_controller.wrist_trace bundle "$axis.csv" --joint "$axis"
            done
            bash opensprite-motion.sh --endurance >endurance.json
        fi
    )
    grep -q "^120 / 120 passed$" "$dest/verify.log" && test -s "$dest/endurance.json" || failed=1
done
exit "$failed"
