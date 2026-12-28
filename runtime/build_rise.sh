#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
case "${1:-}" in
    ""|--qualification-only) ;;
    --powered-geometry)
        [[ ${NABLA_ANKLE_GEOMETRY:-0} == 1 ]] || { echo "Set NABLA_ANKLE_GEOMETRY=1 for this build" >&2; exit 2; }
        ;;
    *) echo "Unknown rise build mode" >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || exit 2
src="$HOME/xsoma-opensprite/swing-1000-v2/runtime/native/src"
mkdir -p build
stage=$(mktemp -d build/xsoma-src-XXXXXXXX)
cp "$src"/*.hpp "$src/sprite_can_shadow.cpp" "$stage/"
cp native/{fault_manager.hpp,pd_payload.inc,ankle.hpp,ankle_geometry.hpp,ankle_linkage.inc,ankle_coefficients.hpp} "$stage/"
(
    cd "$stage"
    sha256sum -c <<'SUMS'
c2b8969f2c5a800f4eb9d8f0eb2715c0003274e05cd406f33d2582646c9ffec3  sprite_can_shadow.cpp
6a8eea1b6ae196aa59c68fb27bae39341bd1c4fa0363627ea1c2450d3be2cceb  action_tx_trace.hpp
1fc7cbd04a40b08f1b3a48b0db8c214beb24d763d106813c0e0d449c9df6a37b  operator_disable.hpp
SUMS
    patch --batch --fuzz=0 -p1 < ../../native/xsoma-rise.patch
    patch --batch --fuzz=0 -p1 < ../../native/ankle.patch
)
flags=()
ankle_flags=()
if [[ ${NABLA_ANKLE_GEOMETRY:-0} == 1 ]]; then
    [[ ${1:-} == --qualification-only || ${1:-} == --powered-geometry ]] || {
        echo "Select --qualification-only or --powered-geometry explicitly" >&2
        exit 2
    }
    ankle_flags+=(-DNABLA_ANKLE_GEOMETRY)
fi
if [[ ${1:-} == --qualification-only ]]; then flags+=(-DNABLA_QUALIFICATION_ONLY); fi
g++ -std=c++17 "${ankle_flags[@]}" -O3 -Wall -Wextra "${flags[@]}" "$stage/sprite_can_shadow.cpp" -o "$stage/rise_can"
g++ -std=c++17 "${ankle_flags[@]}" -O2 -Wall -Wextra -I"$stage" tests/rise_transport.cpp -o "$stage/test_transport"
profile="$HOME/xsoma-opensprite/swing-1000-v2/sim2real/build/jetson253/trial-WobMJO/disabled/motors.tsv"
echo "20436269e374ca5671ba6dc439f1611dfee33789b93812590804cfd2cdcf21d4  $profile" | sha256sum -c -
"$stage/test_transport" "$profile"
if [[ -f build/session-profile/motors.tsv ]]; then
    "$stage/test_transport" build/session-profile/motors.tsv
fi
mv "$stage/rise_can" build/rise_can
