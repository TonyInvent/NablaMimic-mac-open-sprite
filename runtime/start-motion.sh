#!/usr/bin/env bash
# OpenSprite v2.1.1 on 253. A powered request still requires both operator confirmations.
set -euo pipefail
cd -P "$(dirname "$0")"
echo "85753e62377eab45f9c07a24a8ad18946056441b32b4628d4a939821130ab4bf  build/rise.sha256" | sha256sum --quiet -c -
mode=${1:---check}
case "$mode" in
    --check|--check-operator|--qualify|--start) ;;
    *) echo "Usage: start-motion.sh [--check | --check-operator | --qualify | --start]" >&2; exit 64 ;;
esac
[[ $# -le 1 ]] || exit 64
if [[ "$mode" == --start ]]; then
    echo "v2.1.1 with rise and post-dance settling. Keep LT and A released with sticks centered while settling."
    echo "Recovery 09, MacMimic Xbox Toe Clearance V1 and Pocket Funk. Powered movement is possible after confirmation."
    echo "Keep the sticks centered and LT and A released through rise and transfer."
    echo "Hold LT with centered sticks to arm. Release LT to brake. Hold A at rest for 2 seconds to dance."
    echo "LB+RB for 1 second requests motor disable. Link loss does not cancel a dance."
fi
exec bash start-rise.sh "$mode"
