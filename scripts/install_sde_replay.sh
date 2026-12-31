#!/usr/bin/env bash
# Install the pinned Intel Software Development Emulator in the job workspace.
set -euo pipefail
dest=${RUNNER_TEMP:?}/cke-sde
mkdir -p "$dest"
curl -fsSL --retry 3 https://downloadmirror.intel.com/934942/sde-external-10.17.0-2026-12-02-lin.tar.xz -o "$dest/archive.tar.xz"
echo "9c6d0d012648cb50eadb63d9fcb5813ae0d5dd253ac86201618e88742dfe5a30d6d184c8255243cb8a2047d6c36c772f40aa6fca5676c2858c30ef6b667cda43  $dest/archive.tar.xz" | sha512sum --check
tar -xJf "$dest/archive.tar.xz" --strip-components=1 -C "$dest"
"$dest/sde64" -spr -- /bin/true
echo "$dest" >> "${GITHUB_PATH:?}"
