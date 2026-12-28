#!/usr/bin/env bash
# Jetson 253 entry point. This build has no powered transport.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
case "${1:-}" in
    --status|--check-xbox|--simulate|--qualify) [[ $# == 1 ]] || exit 64 ;;
    "") echo "Powered start unavailable. Use --status, --check-xbox, --simulate or --qualify." >&2; exit 3 ;;
    *) echo "Usage: bash xbox.sh --status | --check-xbox | --simulate | --qualify" >&2; exit 64 ;;
esac
[[ $(hostname -s) == tony-jetson && $(uname -m) == aarch64 && $EUID != 0 ]]
py="$HOME/open_sprite_runtime/.venv/bin/python"
release="$HOME/opensprite-motion/releases/opensprite-motion-v2.1.1-tBcJ4JCN"
export PYTHONPATH="$PWD/simdeps" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NABLA_RISE_THREADS=2
sha256sum --quiet -c build/rt.sha256
echo "Verified disabled-only build. Powered start blocked."
if [[ $1 == --check-xbox ]]; then
    "$py" -B - "$release" <<'PY'
import json,sys
from bridge import Config
from sling_feedback import check_xbox
Config(sys.argv[1])
print(json.dumps(check_xbox(), allow_nan=False))
PY
    exit 0
fi
if [[ $1 == --status ]]; then
    if [[ -c /dev/input/js0 ]]; then echo "Joystick device present"; else echo "Joystick device absent"; fi
    "$py" -B - "$release" <<'PY'
import sys,mujoco
from bridge import Config,require
cfg=Config(sys.argv[1])
require(mujoco.__version__=="3.17.0","Wrong simulation version")
print("Release verified,",len(cfg.motors),"motor channels, MuJoCo",mujoco.__version__)
PY
    exit 0
fi
exec 8>build/rise-session.lock
flock -n 8 || { echo "Rise test already active"; exit 1; }
run=$(mktemp -d build/session-XXXXXXXX)
echo "Diagnostics: $PWD/$run"
capture=base
if [[ $1 == --qualify ]]; then
    [[ -c /dev/input/js0 ]] || { echo "Xbox offline";exit 1; }
    [[ -t 0 && -t 1 ]] || { echo "Run disabled qualification at an operator terminal";exit 1; }
    [[ -S /run/open-sprite-cpu-frequency/lease.sock ]]
    if [[ $(ulimit -r) != 50 ]]; then sudo prlimit --pid "$$" --rtprio=50:50; fi
    taskset -c 2 chrt --fifo 50 true
    taskset -c 3 "$py" -B capture_supine.py "$release" --poll-disabled | tee "$run/capture.log"
    capture=$(grep -m1 "^$PWD/build/supine-" "$run/capture.log")
    "$py" -B tests/audit_supine.py "$capture" > "$run/baseline-audit.log"
    "$py" -B pose_geometry.py "$release" --capture "$capture" --out "$capture/geometry.json"
    echo "Running XSoma zero-gain commissioning with Nabla rise and a deadline fault."
    taskset -c 3 "$py" -B qualify_xsoma.py --poll-disabled "$release" "$capture" "$run/xsoma" | tee "$run/xsoma.log"
    echo "XSoma disabled TX audit passed. Starting separate feedback and fault-latch checks."
    for trial in normal delay; do
        taskset -c 3 "$py" -B qualify_rise.py "$release" "$capture" "$trial" --poll-disabled --rt-threads 2 --model-feedback | tee "$run/$trial.log"
        out=$(grep -m1 "^$PWD/build/link-" "$run/$trial.log")
        "$py" -B tests/audit_supine.py "$out" > "$run/$trial-audit.log"
        "$py" -B pose_geometry.py "$release" --capture "$out" --out "$out/geometry.json"
        if [[ $trial == normal ]]; then
            taskset -c 4 "$py" -B tests/inner_capture.py "$release" "$out"
        fi
    done
    echo "All live disabled checks passed. Simulation follows separately."
fi
taskset -c 4 "$py" -B tests/geometry_check.py "$release" "$run/estimate.json"
taskset -c 4 "$py" -B rise_loop.py "$release" "$capture" --report "$run/loop.json" || {
    echo "Dynamic simulation failed. See $PWD/$run/loop.json. No power authorization." >&2
    exit 2
}
echo "Diagnostic sequence completed. No power authorization."
