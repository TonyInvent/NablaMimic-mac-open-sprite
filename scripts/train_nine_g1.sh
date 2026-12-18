#!/bin/bash
# One local run. Keep training and the final CPU evaluation in the run directory.
set -euo pipefail
cd "$(dirname "$0")/.."
py=.venv/bin/python
out=runs/nine-g1
case "${1:-}" in
  "") options=(--config configs/nine_g1.toml) ;;
  --resume) options=(--resume) ;;
  *) echo "Usage: $0 [--resume]" >&2; exit 2 ;;
esac
"$py" -u -m sprite.train --out "$out" "${options[@]}"
target=$("$py" -c 'import sys, tomllib; print(tomllib.load(open(sys.argv[1], "rb"))["run"]["updates"])' "$out/config.resolved.toml")
test "$(cat "$out/DONE")" = "$target"
printf -v evaluation '%s/eval_%06d' "$out" "$target"
"$py" -u -m sprite.evaluate "$out" "$target"
"$py" -u -m sprite.export "$evaluation" "$out/onnx"
"$py" -u -m sprite.replay "$out/onnx"
