#!/bin/bash
# Each trainer receives an isolated, process-local simulation profile.
set -euo pipefail
cd "$(dirname "$0")/.."
root=runs/v2
mkdir -p "$root"
xs=${XSOMA_ROOT:-../xsoma-open-sprite}
xm=${XMIMIC_ROOT:-../xmimic-open-sprite}
case "${1:-}" in
  dance)
    exec "$xm/.venv/bin/python" -u -m sprite.v2 xmimic.mac.train --robot opensprite \
      --motion-dir "$xm/results/opensprite/pocket-funk/reference.npz" \
      --seed 49 --iters 1000 --envs 768 --wm-batch 512 --pi-batch 256 --log-dir "$root/dance" ;;
  walk)
    exec "$xs/.venv/bin/python" -u -m sprite.v2 xsoma.opensprite.train --log-dir "$root/walk" \
      --iters 1000 --terrain mix --seed 50 --arm-swing ;;
  rise)
    exec .venv/bin/python -u -m sprite.v2 sprite.train --config configs/opensprite_lafan40.toml --out "$root/lafan40" ;;
  resume)
    exec .venv/bin/python -u -m sprite.v2 sprite.train --resume --out "$root/lafan40" ;;
  *) echo "Usage: $0 dance|walk|rise|resume" >&2; exit 2 ;;
esac
