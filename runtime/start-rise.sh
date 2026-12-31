#!/usr/bin/env bash
# One interactive session. No automatic arming or restart.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
mode=${1:---check}
[[ $# -le 1 && $EUID -ne 0 && $(hostname -s) == tony-jetson && $(uname -m) == aarch64 ]]
case "$mode" in
    --check|--check-operator|--qualify|--qualify-stop10|--start) ;;
    *) echo "Usage: start-rise.sh [--check | --check-operator | --qualify | --qualify-stop10 | --start]" >&2; exit 64 ;;
esac
sha256sum --quiet -c build/rise.sha256
py="$HOME/open_sprite_runtime/.venv/bin/python"
release="$PWD/toe-v1"
echo "10912c96ecbc5c73853c6eff0ed746bbf76dcc9b3b92ef5bdf897404a1d537a3  $release/SHA256SUMS" | sha256sum --quiet -c -
# This hash identifies the Jetson powered build with NABLA_ANKLE_GEOMETRY.
echo "020eeabf576e3765777b20e2f71dc4c3c114f20b5b89bca3a6e1977655626ad1  build/rise_can" | sha256sum --quiet -c -
echo "Recovery 09 / MacMimic Xbox Toe Clearance V1 / Pocket Funk. FreeCAD ankles, powered-capable build."
export PYTHONPATH="$PWD/simdeps" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NABLA_RISE_THREADS=2
exec 8>build/rise-session.lock
flock -n 8 || { echo "Another test is running"; exit 1; }
out=$(mktemp -d build/rise-run-XXXXXXXX)
echo "Evidence directory: $PWD/$out"
if [[ $mode == --check ]]; then
    echo "Offline check only. No device access."
    exec taskset -c 4 "$py" -B rise_session.py --check "$release" last-capture "$out"
fi
if [[ ! -t 0 || ! -t 1 ]]; then
    echo "Preflight stopped. Run from an interactive terminal on the Jetson or over SSH." >&2
    exit 1
fi
if [[ ! -c /dev/input/js0 ]]; then
    echo "Preflight stopped. Xbox device /dev/input/js0 is missing. Reconnect the controller and rerun the test." >&2
    exit 1
fi
if [[ ! -S /run/open-sprite-cpu-frequency/lease.sock ]]; then
    echo "Preflight stopped. CPU frequency lease socket /run/open-sprite-cpu-frequency/lease.sock is missing." >&2
    exit 1
fi
if [[ $mode == --check-operator ]]; then
    echo "Xbox input check only. No CAN access or motor enable."
    exec taskset -c 3 "$py" -B rise_session.py "$mode" "$release" last-capture "$out"
fi
if [[ $mode == --start ]]; then
    if [[ ! -s build/qualified.json ]]; then
        echo "No saved qualification. Run --qualify first." >&2
        exit 1
    fi
else
    # A failed or interrupted qualification must not leave a stale pass.
    "$py" -B -c 'from pathlib import Path; Path("build/qualified.json").unlink(missing_ok=True)'
fi
if [[ $(ulimit -r) != 50 ]]; then sudo prlimit --pid "$$" --rtprio=50:50; fi
taskset -c 2 chrt --fifo 50 true
echo "Checking IMU, Xbox and disabled drives. Keep the robot face up and controls neutral."
if [[ $mode == --start ]]; then
    taskset -c 3 "$py" -B capture_supine.py "$release" --poll-disabled > "$out/capture.log"
else
    taskset -c 3 "$py" -B capture_supine.py "$release" --poll-disabled | tee "$out/capture.log"
fi
capture=$(grep -m1 "^$PWD/build/supine-" "$out/capture.log")
"$py" -B tests/audit_supine.py "$capture" > "$out/baseline-audit.log"
"$py" -B pose_geometry.py "$release" --capture "$capture" --out "$capture/geometry.json" | tee "$out/geometry.log" > /dev/null
if [[ $mode != --start ]]; then
    cat "$out/geometry.log"
    taskset -c 3 "$py" -B qualify_xsoma.py --poll-disabled "$release" "$capture" "$out/xsoma" | tee "$out/qualify.log"
fi
exec taskset -c 3 "$py" -B rise_session.py "$mode" "$release" "$capture" "$out"
