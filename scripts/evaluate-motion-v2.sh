#!/bin/bash
# Run on a saved EMA checkpoint. Preserve failures and never control hardware.
set -euo pipefail
cd "$(dirname "$0")/.."
export SPRITE_PYTHON="$PWD/.venv/bin/python"
unset SPRITE_BUNDLE
export PYTHONDONTWRITEBYTECODE=1
update=${1:?Provide a saved update}
[[ $update =~ ^[1-9][0-9]*$ ]]
run=runs/v2/lafan40
id=$(printf '%06d' "$update")
dest=runs/v2/candidate-$id
opts=()
if [[ ${2:-} == --tuned ]]; then
    opts=(--tuned)
    dest="$dest-tuned"
fi
test -f "$run/ckpt/actor_$id.npz"
if [[ ! -f "$run/eval_$id/onnx/contract.json" ]]; then
    "$SPRITE_PYTHON" -m sprite.rise_export "$update"
fi
"$SPRITE_PYTHON" -m sprite.candidate "$update" "$dest" ${opts[@]+"${opts[@]}"}
cd "$dest"
"$SPRITE_PYTHON" -m motion_controller.wrist_audit bundle wrists.json >audit.log
fail=0
bash opensprite-motion.sh --verify trials.jsonl --workers 5 >verify.log || fail=1
if bash opensprite-motion.sh --sim --record bundle/replay.npz >simulation.json; then
    bash opensprite-motion.sh --replay >replay.json
    "$SPRITE_PYTHON" -m motion_controller.wrist_trace bundle left-roll.csv
    "$SPRITE_PYTHON" -m motion_controller.wrist_trace bundle left-pitch.csv --joint left_wrist_pitch
    bash opensprite-motion.sh --endurance >endurance.json || fail=1
else
    fail=1
fi
cat audit.log
tail -1 verify.log
exit "$fail"
