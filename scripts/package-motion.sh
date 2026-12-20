#!/usr/bin/env bash
# Build a complete, versioned directory without copying a training environment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
bundle="${SPRITE_BUNDLE:-runs/controller/bundle}"
dest="${1:-runs/controller/opensprite-motion-253.tar.gz}"
[[ ! -e "$dest" ]] || { echo "Choose a new destination" >&2; exit 1; }
mkdir -p "$(dirname "$dest")"
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
mkdir -p "$scratch"/{motion_controller,bundle}
cp motion_controller/*.py "$scratch/motion_controller/"
cp opensprite-motion.sh docs/opensprite-motion.md LICENSE NOTICE THIRD_PARTY_NOTICES.md "$scratch/"
cp "$bundle"/{manifest.json,profile.npz,scene.mjb,starts.npy,replay.npz,velocity.onnx,dance.onnx} "$scratch/bundle/"
export SPRITE_PYTHON="${SPRITE_PYTHON:-$PWD/.venv/bin/python}"
"$SPRITE_PYTHON" -m motion_controller.compact "$bundle/rise.onnx" "$scratch/bundle"
SPRITE_BUNDLE="$scratch/bundle" bash "$scratch/opensprite-motion.sh" --replay
(cd "$scratch"; shasum -a 256 opensprite-motion.sh opensprite-motion.md LICENSE NOTICE THIRD_PARTY_NOTICES.md motion_controller/*.py bundle/* >SHA256SUMS)
COPYFILE_DISABLE=1 tar -C "$scratch" -czf "$dest" .
echo "$dest"
