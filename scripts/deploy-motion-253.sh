#!/usr/bin/env bash
# Stage a new release. Never overwrite a working installation or start a powered session.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
host=${1:?Supply the verified Jetson user@host}
archive=${2:-runs/controller/opensprite-motion-253.tar.gz}
[[ "$host" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_-]*@[a-zA-Z0-9][a-zA-Z0-9.-]*$ && -f "$archive" ]] || exit 2
opts=(-o StrictHostKeyChecking=yes -o BatchMode=yes -o ConnectTimeout=8)
ssh "${opts[@]}" "$host" 'test "$(hostname -s)" = tony-jetson && test "$(uname -m)" = aarch64 && test -x "$HOME/open_sprite_runtime/.venv/bin/python"'
ssh "${opts[@]}" "$host" 'set -eu
umask 077
mkdir -p "$HOME/opensprite-motion/releases"
release=$(mktemp -d "$HOME/opensprite-motion/releases/omc-XXXXXXXX")
echo "Staging at $release"
cd "$release"
tar xzf -
sha256sum -c SHA256SUMS
bash opensprite-motion.sh --replay
echo "Verified offline at $release"' < "$archive"
