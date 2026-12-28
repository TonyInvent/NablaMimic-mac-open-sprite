#!/usr/bin/env bash
# Exercise the deployed build recipe with a private HOME and no CAN device access.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ $# != 1 || ! -f "$1/sprite_can_shadow.cpp" ]]; then
    echo "Usage: bash tests/build_transport_offline.sh /path/to/xsoma/jetson/runtime/native/src" >&2
    exit 2
fi
umask 077
mkdir -p build
stage=$(mktemp -d "$PWD/build/transport-offline-XXXXXXXX")
echo "Offline build directory $stage"
base="$stage/home/xsoma-opensprite/swing-1000-v2"
profile="$base/sim2real/build/jetson253/trial-WobMJO/disabled"
work="$stage/runtime"
mkdir -p "$profile" "$base/runtime/native/src" "$work/tests" "$work/build/session-profile"
cp "$1"/*.hpp "$1/sprite_can_shadow.cpp" "$base/runtime/native/src/"
cp -R native hardware "$work/"
cp build_rise.sh "$work/"
cp tests/rise_transport.cpp "$work/tests/"
echo "cf225ddaee1ab8d5cef9b25193bae1aeab70311b2f892a4762c3645568235782  tests/fixtures/rise-motors.tsv" | sha256sum -c -
echo "850bfefb763eee4666129a269fac5d68c7be6dd23df085bb00a88ece30e6c56b  tests/fixtures/xsoma-joints.tsv" | sha256sum -c -
echo "7c65565811f7bc429da21aa011743f704888a373d113cf4f72969d59ea962736  tests/fixtures/rise-joints.tsv" | sha256sum -c -
cp tests/fixtures/xsoma-joints.tsv "$profile/joints.tsv"
cp tests/fixtures/rise-joints.tsv "$work/build/session-profile/joints.tsv"
cp tests/fixtures/xsoma-motors.tsv "$profile/motors.tsv"
cp tests/fixtures/rise-motors.tsv "$work/build/session-profile/motors.tsv"
HOME="$stage/home" NABLA_ANKLE_GEOMETRY=1 bash "$work/build_rise.sh" --qualification-only
