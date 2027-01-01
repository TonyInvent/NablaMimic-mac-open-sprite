#!/usr/bin/env bash
# Stage a pinned offline test in a fresh directory. No device access or service changes.
set -euo pipefail
umask 077
tag=opensprite-motion-v1
asset=opensprite-motion-253.tar.gz
sha=bb9b68c03b4fce35af7f90cc66bd3db01e1dbba5f47b50df2f17c2e2d79b1a9e
if [[ ${1:-} == --adaptive-rise ]]; then
    tag=opensprite-motion-v2.2-rc1
    asset=adaptive-rise-offline.tar.gz
    sha=52bc4249626161d3ed329a934af0cf42ef283c661ecea9f98981c9e9e0d4dc92
    echo "Adaptive rise with MacMimic Toe Clearance V1. Offline replay only."
    shift
elif [[ ${1:-} == --v2.1.1 ]]; then
    tag=opensprite-motion-v2.1.1
    asset=opensprite-motion-v2.1.1.tar.gz
    sha=3b7766d50e3a18e90ba98cf33bae7f64b31604ba8811e32a4a0dc00091f07f3b
    echo "Offline wrists 8/0.35. The native fault manager expects 10/0.50."
    shift
elif [[ ${1:-} == --v2.1 ]]; then
    echo "Historical 10/0.50 wrist profile. Use --v2.1.1 for 8/0.35."
    tag=opensprite-motion-v2.1
    asset=opensprite-motion-v2.1.tar.gz
    sha=8a464882c5c1346101af61eda0e7f3e505a988b0781e6b25e3811484704045b7
    shift
elif [[ ${1:-} == --v2 ]]; then
    tag=opensprite-motion-v2
    asset=opensprite-motion-v2.tar.gz
    sha=185c782b98f303374d4bbe2a9219a4becd6d5b2d155dd084247906046feead9d
    shift
fi
echo "Selected $tag ($asset)"
url="https://github.com/TonyInvent/NablaMimic-mac-open-sprite/releases/download/$tag/$asset"
root="${SPRITE_STAGE_ROOT:-$HOME/opensprite-motion/releases}"
export SPRITE_PYTHON="${SPRITE_PYTHON:-$HOME/open_sprite_runtime/.venv/bin/python}"
unset SPRITE_BUNDLE PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
if (( $# != 0 )) && [[ $# != 2 || $1 != --archive ]]; then
    echo "Usage: bash scripts/stage-motion-253.sh [--v2|--v2.1|--v2.1.1|--adaptive-rise] [--archive FILE]" >&2
    exit 2
fi
if [[ "$SPRITE_PYTHON" != /* || ! -x "$SPRITE_PYTHON" ]]; then
    echo "Set SPRITE_PYTHON to the absolute path of a prepared Python interpreter." >&2
    exit 1
fi
"$SPRITE_PYTHON" -I - <<'PY'
import platform, sys
if sys.version_info < (3, 10):
    sys.exit("Python 3.10 or newer required")
import numpy, onnxruntime
print(platform.machine(), platform.python_version(), "NumPy", numpy.__version__, "ORT", onnxruntime.__version__)
if "CPUExecutionProvider" not in onnxruntime.get_available_providers():
    sys.exit("ONNX Runtime CPU provider required")
PY
hash=(sha256sum)
if ! command -v sha256sum >/dev/null; then hash=(shasum -a 256); fi
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
if (( $# == 2 )); then
    cp -- "$2" "$scratch/$asset"
else
    curl -fLsS --proto '=https' --proto-redir '=https' --retry 3 --connect-timeout 20 "$url" -o "$scratch/$asset"
fi
(cd "$scratch"; printf '%s  %s\n' "$sha" "$asset" | "${hash[@]}" -c -)
mkdir -p "$root"
release=$(mktemp -d "$root/$tag-XXXXXXXX")
echo "Staging at $release"
tar -xzf "$scratch/$asset" -C "$release"
cd "$release"
"${hash[@]}" -c SHA256SUMS
bash opensprite-motion.sh --replay | tee replay.json
echo "Offline replay passed in $PWD"
