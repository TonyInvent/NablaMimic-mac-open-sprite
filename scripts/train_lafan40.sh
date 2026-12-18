#!/bin/bash
# Train on all 40 complete clips, then evaluate EMA and the exported policy.
set -euo pipefail
cd "$(dirname "$0")/.."
py=.venv/bin/python
run=runs/lafan40
case "${1:-}" in
  "") args=(--config configs/opensprite_lafan40.toml) ;;
  --resume) args=(--resume) ;;
  --evaluate) args=() ;;
  *) echo "Usage: $0 [--resume|--evaluate]" >&2; exit 2 ;;
esac
if (( ${#args[@]} )); then
  "$py" -u -m sprite.train --out "$run" "${args[@]}"
fi
test "$(cat "$run/DONE")" = 2000
"$py" -u -m sprite.evaluate "$run" 2000
"$py" -u -m sprite.export "$run/eval_002000" "$run/onnx"
"$py" -u -m sprite.replay "$run/onnx"
"$py" - "$run" <<'PY'
import json
from pathlib import Path
import sys
run = Path(sys.argv[1])
ev = json.loads((run/"eval_002000/evaluation.json").read_text())
onnx = json.loads((run/"onnx/replay.json").read_text())
if (len(ev['clips']) != 40 or [x['clip'] for x in ev['clips']] != [x['clip'] for x in onnx]
        or any(sum(x["total"] for x in rows) != 441080 for rows in (ev["clips"], onnx))):
    raise ValueError("Incomplete evaluation")
summary = dict(update=2000, clips=40, mean_return=ev["mean_return"], ema_completed=ev["completed"],
               onnx_completed=sum(x["completed"] for x in onnx))
(run/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
print(summary)
PY
