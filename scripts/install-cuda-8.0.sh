#!/bin/bash
# Install the CUDA 8.0 toolkit only into a private prefix. No driver is installed.
# Usage: scripts/install-cuda-8.0.sh [PREFIX] [CACHE_DIR]
set -euo pipefail

PREFIX=${1:-$HOME/cuda-8.0}
CACHE=${2:-${CUDA_INSTALL_CACHE:-$HOME/.cache/cuda-8.0-install}}
URL=https://developer.nvidia.com/compute/cuda/8.0/Prod2/local_installers/cuda_8.0.61_375.26_linux-run
FILE=cuda_8.0.61_375.26_linux-run
MD5=33e1bd980e91af4e55f3ef835c103f9b
SHA256=9ceca9c2397f841024e03410bfd6eabfd72b384256fbed1c1e4834b5b0ce9dc4

for tool in wget md5sum sha256sum perl; do
  command -v "$tool" >/dev/null || { echo "missing tool: $tool" >&2; exit 2; }
done
mkdir -p "$CACHE"
RUN=$CACHE/$FILE
if [ ! -f "$RUN" ]; then
  echo "Downloading CUDA 8.0 GA2 installer (about 1.5 GB)"
  wget -O "$RUN.part" "$URL"
  mv "$RUN.part" "$RUN"
fi
echo "$MD5  $RUN" | md5sum -c -
echo "$SHA256  $RUN" | sha256sum -c -

if [ -f "$PREFIX/version.txt" ] && grep -q 'CUDA Version 8.0' "$PREFIX/version.txt"; then
  echo "CUDA 8.0 toolkit already installed at $PREFIX"
  exit 0
fi
if [ -e "$PREFIX" ]; then
  echo "refusing to overwrite existing prefix: $PREFIX" >&2
  exit 2
fi

EXTRACT=$CACHE/extract
TOOLKIT_RUN=$EXTRACT/cuda-linux64-rel-8.0.61-21551265.run
TOOLKIT_DIR=$CACHE/toolkit-payload
if [ ! -f "$TOOLKIT_RUN" ]; then
  mkdir -p "$EXTRACT"
  sh "$RUN" --extract="$EXTRACT"
fi
[ -f "$TOOLKIT_RUN" ] || { echo "CUDA toolkit runfile missing from extracted installer" >&2; exit 2; }
if [ ! -f "$TOOLKIT_DIR/install-linux.pl" ]; then
  sh "$TOOLKIT_RUN" --noexec --keep --target "$TOOLKIT_DIR"
fi
[ -f "$TOOLKIT_DIR/install-linux.pl" ] || { echo "CUDA toolkit payload did not extract" >&2; exit 2; }

mkdir -p "$(dirname "$PREFIX")"
(cd "$TOOLKIT_DIR" && perl -I. install-linux.pl -noprompt -prefix="$PREFIX")
[ -f "$PREFIX/version.txt" ] && grep -q 'CUDA Version 8.0' "$PREFIX/version.txt" || {
  echo "CUDA 8.0 installation did not produce the expected version.txt" >&2
  exit 1
}
echo "Installed CUDA 8.0 toolkit at $PREFIX (no driver installed)."
