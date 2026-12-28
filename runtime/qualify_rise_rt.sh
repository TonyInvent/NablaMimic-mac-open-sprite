#!/usr/bin/env bash
# Four finite, disabled diagnostic trials. Never run Python or the probe as root.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
[[ $(hostname -s) == tony-jetson && $(uname -m) == aarch64 && $EUID != 0 ]]
py="$HOME/open_sprite_runtime/.venv/bin/python"
release="$HOME/opensprite-motion/releases/opensprite-motion-v2.1.1-tBcJ4JCN"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
[[ -c /dev/input/js0 ]] || { echo "Xbox offline"; exit 1; }
sha256sum --quiet -c build/rt.sha256
[[ -S /run/open-sprite-cpu-frequency/lease.sock ]]
if [[ $(ulimit -r) != 50 ]]; then
    sudo prlimit --pid "$$" --rtprio=50:50
fi
[[ $(ulimit -r) == 50 ]]
taskset -c 2 chrt --fifo 50 true
batch=$(mktemp -d build/rt-batch-XXXXXXXX)
echo "Disabled rise diagnostics: $batch"
for trial in normal delay; do
    for threads in 1 2; do
        name="$trial-$threads"
        echo "Starting $name"
        log="$batch/$name.log"
        if ! taskset -c 3 "$py" -B qualify_rise.py "$release" base "$trial" --poll-disabled --rt-threads "$threads" >"$log" 2>&1; then
            tail -n 12 "$log"
            exit 1
        fi
        out=$(grep -m1 "^$PWD/build/link-" "$log")
        "$py" -B tests/audit_supine.py "$out" >>"$log"
        "$py" -B - "$out" "$threads" "$trial" <<'PY'
import json,sys
from pathlib import Path
r=json.loads((Path(sys.argv[1])/"report.json").read_text())
o=r["observer"]
t=r["transport"]
if not (r["capture_passed"] and r["disabled_observed"]==31 and o["passed"]
        and o["schedule"]["threads"]==int(sys.argv[2]) and o["trial"]==sys.argv[3]
        and t["enable_attempts"]==t["nonzero_gain_or_feedforward_tx"]==0
        and not r["pose"]["motor_hard_exceptions"]):
    raise RuntimeError("Disabled check failed")
print(sys.argv[1],o["latch"],o["end_to_end_ms"])
PY
        echo "$name $out" >>"$batch/completed"
    done
done
echo "All four disabled trials finished"
