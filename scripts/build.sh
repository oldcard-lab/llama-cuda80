#!/bin/bash
# Fetch llama.cpp v1.0.0, apply this patch series and build its CUDA backend for Fermi.
# Usage: scripts/build.sh [WORK_DIR] [TOOLKIT_DIR]
# TOOLKIT_DIR is the overlay made by scripts/make-toolkit.sh.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
WORK=$(mkdir -p "${1:-work}" && cd "${1:-work}" && pwd)
CUDA_DIR=${2:-$HOME/cuda-8.0-clang}
ARCH=${CMAKE_CUDA_ARCHITECTURES:-21}
V=${CLANG_VERSION:-22}
JOBS=${JOBS:-$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 2)}
TARGETS=${TARGETS:-llama-cli llama-server llama-completion llama-perplexity llama-bench test-backend-ops}
UPSTREAM=https://github.com/ggml-org/llama.cpp.git
BASE_TAG=v1.0.0
BASE_COMMIT=b1b770d90d94cad9e9ea5b993bdbc383a522fb28
MARKER=llama-cuda80-series

case "$ARCH" in 20|21) ;; *) echo "CMAKE_CUDA_ARCHITECTURES must be 20 or 21" >&2; exit 2 ;; esac
for tool in "clang-$V" "clang++-$V" "ld.lld-$V" cmake ninja git python3; do
  command -v "$tool" >/dev/null || { echo "missing tool: $tool"; exit 2; }
done
[ -f "$CUDA_DIR/version.txt" ] && grep -q 'CUDA Version 8.0' "$CUDA_DIR/version.txt" || {
  echo "CUDA 8.0 clang toolkit not found at $CUDA_DIR (see scripts/install-cuda-8.0.sh and scripts/make-toolkit.sh)" >&2
  exit 2
}
[ -x "$CUDA_DIR/bin/fatbinary" ] || { echo "fatbinary wrapper missing or not executable: $CUDA_DIR/bin/fatbinary" >&2; exit 2; }

SRC=$WORK/llama.cpp
if [ ! -d "$SRC/.git" ]; then git clone --branch "$BASE_TAG" --depth 1 "$UPSTREAM" "$SRC"; fi
if ! git -C "$SRC" merge-base --is-ancestor "$BASE_COMMIT" HEAD 2>/dev/null; then
  echo "$SRC is not based on llama.cpp $BASE_TAG ($BASE_COMMIT)" >&2
  exit 3
fi
PSUM=$(cat "$HERE"/patches/*.patch | sha256sum | cut -d' ' -f1)
MARK="$SRC/.git/$MARKER"
if [ "$(git -C "$SRC" rev-parse HEAD)" = "$BASE_COMMIT" ]; then
  git -C "$SRC" -c user.name=oldcard-lab -c user.email=oldcard-lab@localhost am --keep-cr "$HERE"/patches/*.patch
  echo "$PSUM" > "$MARK"
elif [ "$(cat "$MARK" 2>/dev/null || true)" != "$PSUM" ]; then
  echo "$SRC has a different or partial llama-cuda80 series; use a fresh work directory" >&2
  exit 4
fi
# The marker only records which patch files were applied; a later commit or edit in $SRC would keep it. Build only
# the exact published tree, with no uncommitted changes to tracked files.
WANT=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["tree"])' "$HERE/patches/MANIFEST.json")
HAVE=$(git -C "$SRC" rev-parse 'HEAD^{tree}')
[ "$HAVE" = "$WANT" ] || { echo "$SRC tree $HAVE is not the series tree $WANT; use a fresh work directory" >&2; exit 4; }
[ -z "$(git -C "$SRC" status --porcelain --untracked-files=no)" ] || {
  echo "$SRC has uncommitted changes to tracked files; use a fresh work directory" >&2; exit 4; }

BUILD=$SRC/build
cmake -S "$SRC" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="clang-$V" -DCMAKE_CXX_COMPILER="clang++-$V" \
  -DCMAKE_CUDA_COMPILER="clang++-$V" -DCMAKE_CUDA_HOST_COMPILER="clang++-$V" \
  -DCUDAToolkit_ROOT="$CUDA_DIR" -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
  -DCMAKE_CUDA_FLAGS="--cuda-path=$CUDA_DIR --no-cuda-version-check -Wno-unknown-cuda-version -DGGML_CUDA_FERMI" \
  -DCMAKE_EXE_LINKER_FLAGS="--ld-path=$(command -v "ld.lld-$V") -Wl,--disable-new-dtags" \
  -DCMAKE_SHARED_LINKER_FLAGS="--ld-path=$(command -v "ld.lld-$V") -Wl,--disable-new-dtags" \
  -DCMAKE_BUILD_RPATH="$CUDA_DIR/lib64" \
  -DGGML_CUDA=ON -DGGML_NATIVE=ON -DGGML_CUDA_GRAPHS=OFF -DGGML_CUDA_FA=OFF \
  -DGGML_CUDA_NCCL=OFF -DGGML_CUDA_NO_VMM=ON \
  -DLLAMA_BUILD_HTML=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON
cmake --build "$BUILD" -j "$JOBS" --target $TARGETS
echo "Built llama.cpp in $BUILD (sm_$ARCH)"
