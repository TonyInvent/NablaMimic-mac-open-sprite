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
release="$PWD/mac_mimic"
echo "Walking and standing use MacMimic S49 100k. Recovery 09 and Pocket Funk use v2.1.1."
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
    echo "Interactive start requires a fresh Xbox Menu hold and release on this Jetson after preflight."
fi
if [[ $(ulimit -r) != 50 ]]; then sudo prlimit --pid "$$" --rtprio=50:50; fi
taskset -c 2 chrt --fifo 50 true
echo "Disabled preflight. Keep the robot face up and the Xbox neutral."
taskset -c 3 "$py" -B capture_supine.py "$release" --poll-disabled | tee "$out/capture.log"
capture=$(grep -m1 "^$PWD/build/supine-" "$out/capture.log")
"$py" -B tests/audit_supine.py "$capture" > "$out/baseline-audit.log"
"$py" -B pose_geometry.py "$release" --capture "$capture" --out "$capture/geometry.json"
taskset -c 3 "$py" -B qualify_xsoma.py --poll-disabled "$release" "$capture" "$out/xsoma" | tee "$out/qualify.log"
exec taskset -c 3 "$py" -B rise_session.py "$mode" "$release" "$capture" "$out"
