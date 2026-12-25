#!/bin/bash
# Train separate offline walking and dance policies, leaving all v2 assets alone.
set -euo pipefail
cd "$(dirname "$0")/.."
root=runs/recovery
mkdir -p "$root"
xs=${XSOMA_ROOT:-../xsoma-open-sprite}
xm=${XMIMIC_ROOT:-../xmimic-open-sprite}
case "${1:-}" in
  walk)
    test ! -e "$root/walk"
    "$xs/.venv/bin/python" -u -m sprite.recovery_profile xsoma.opensprite.train --log-dir "$root/walk" \
      --iters 1000 --terrain mix --seed 50 --arm-swing ;;
  dance)
    test ! -e "$root/dance"
    "$xm/.venv/bin/python" -u -m sprite.recovery_profile xmimic.mac.train --robot opensprite \
      --motion-dir "$xm/results/opensprite/pocket-funk/reference.npz" \
      --seed 49 --iters 1000 --envs 768 --wm-batch 512 --pi-batch 256 --log-dir "$root/dance" ;;
  *) exit 2 ;;
esac
.venv/bin/python -m sprite.recovery_profile "$1"
