#!/usr/bin/env bash
# Select the local training environment or the prepared Jetson CPU runtime.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ -z ${SPRITE_PYTHON:-} ]]; then
    if [[ -x .venv/bin/python ]]; then
        SPRITE_PYTHON="$PWD/.venv/bin/python"
    elif [[ -x $HOME/open_sprite_runtime/.venv/bin/python ]]; then
        SPRITE_PYTHON="$HOME/open_sprite_runtime/.venv/bin/python"
    else
        SPRITE_PYTHON=python3
    fi
fi
export PYTHONDONTWRITEBYTECODE=1
bundle="${SPRITE_BUNDLE:-$PWD/bundle}"
if [[ ! -d "$bundle" && -z ${SPRITE_BUNDLE:-} ]]; then bundle="$PWD/runs/controller/bundle"; fi
mode="${1:---replay}"
if (($#)); then shift; fi
case "$mode" in
    --build)
        "$SPRITE_PYTHON" -m motion_controller.build "$bundle" "$@"
        "$SPRITE_PYTHON" -m motion_controller.cli "$bundle" sim --record "$bundle/replay.npz"
        exec "$SPRITE_PYTHON" -m motion_controller.cli "$bundle" replay ;;
    --replay|--sim|--endurance|--xbox|--shadow|--shadow-xbox)
        exec "$SPRITE_PYTHON" -m motion_controller.cli "$bundle" "${mode#--}" "$@" ;;
    --verify)
        exec "$SPRITE_PYTHON" -m motion_controller.verify "$bundle" "$@" ;;
    *)
        echo "Usage: bash opensprite-motion.sh --replay|--sim|--endurance|--xbox|--shadow|--shadow-xbox|--build|--verify" >&2
        echo "Offline or shadow only. No motor output." >&2
        exit 2 ;;
esac
