#!/bin/bash
# Make a clang-compatible overlay. CUDA 8.0 supplies runtime, libraries, ptxas and libdevice;
# only cuda_fp16.h and cuda_fp16.hpp are taken from CUDA 10.2.
# Usage: scripts/make-toolkit.sh CUDA8_DIR CUDA102_DIR [OUTPUT_DIR]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CUDA8=${1:-}
CUDA102=${2:-}
OUT=${3:-$HOME/cuda-8.0-clang}
if [[ -z $CUDA8 || -z $CUDA102 ]]; then
  echo "usage: $0 CUDA8_DIR CUDA102_DIR [OUTPUT_DIR]" >&2
  exit 2
fi
[ -d "$CUDA8" ] && [ -d "$CUDA102" ] || { echo "both toolkit directories must exist" >&2; exit 2; }
CUDA8=$(cd "$CUDA8" && pwd)
CUDA102=$(cd "$CUDA102" && pwd)
command -v python3 >/dev/null || { echo "missing tool: python3" >&2; exit 2; }
for path in "$CUDA8/version.txt" "$CUDA8/bin/fatbinary" "$CUDA8/include/device_functions.h" \
            "$CUDA8/include/device_functions.hpp" "$CUDA8/include/cuda_fp16.h" \
            "$CUDA102/include/cuda_fp16.h" "$CUDA102/include/cuda_fp16.hpp"; do
  [ -f "$path" ] || { echo "required toolkit file missing: $path" >&2; exit 2; }
done
grep -q 'CUDA Version 8.0' "$CUDA8/version.txt" || { echo "not a CUDA 8.0 toolkit: $CUDA8" >&2; exit 2; }
grep -q 'CUDA Version 10.2' "$CUDA102/version.txt" || { echo "not a CUDA 10.2 toolkit: $CUDA102" >&2; exit 2; }
[ ! -e "$OUT" ] || { echo "output exists; refusing to overwrite: $OUT" >&2; exit 2; }

mkdir -p "$OUT/include"
for entry in "$CUDA8"/*; do
  name=$(basename "$entry")
  [[ $name == include || $name == bin ]] && continue
  ln -s "$(cd "$(dirname "$entry")" && pwd)/$name" "$OUT/$name"
done
ln -s "$(cd "$CUDA8" && pwd)" "$OUT/cuda8"
mkdir -p "$OUT/bin"
for entry in "$CUDA8"/bin/*; do
  name=$(basename "$entry")
  [[ $name == fatbinary ]] && continue
  ln -s "$entry" "$OUT/bin/$name"
done
for header in "$CUDA8"/include/*; do
  ln -s "$header" "$OUT/include/$(basename "$header")"
done
for header in cuda_fp16.h cuda_fp16.hpp; do
  [ -e "$OUT/include/$header" ] && unlink "$OUT/include/$header"  # CUDA 8.0 has cuda_fp16.h only, not .hpp
  ln -s "$(cd "$CUDA102/include" && pwd)/$header" "$OUT/include/$header"
done

for header in device_functions.h device_functions.hpp; do
  # The loop above linked this header to CUDA 8.0's copy: remove the link first, or writing the edited
  # header would go through it and modify the CUDA 8.0 installation itself.
  unlink "$OUT/include/$header"
  python3 - "$CUDA8/include/$header" "$OUT/include/$header" <<'PY'
import re
import sys

source, destination = sys.argv[1:]
with open(source, encoding="utf-8") as stream:
    text = stream.read()
patterns = [
    r"^__DEVICE_FUNCTIONS_STATIC_DECL__ unsigned short __float2half_rn\(float f\);\n",
    r"^__DEVICE_FUNCTIONS_STATIC_DECL__ float __half2float\(unsigned short h\);\n",
    r"^__DEVICE_FUNCTIONS_STATIC_DECL__ unsigned short __float2half_rn\(float f\)\n\{\n  return __nv_float2half_rn\(f\);\n\}\n",
    r"^__DEVICE_FUNCTIONS_STATIC_DECL__ float __half2float\(unsigned short h\)\n\{\n  return __nv_half2float\(h\);\n\}\n",
]
removed = 0
for pattern in patterns:
    text, count = re.subn(pattern, "", text, flags=re.M)
    removed += count
if removed != 2:
    sys.exit("%s: expected to remove two unsigned-short half helpers, removed %d" % (source, removed))
with open(destination, "w", encoding="utf-8", newline="\n") as stream:
    stream.write("/* CUDA 8.0 header with conflicting unsigned-short half helpers removed. */\n")
    stream.write(text)
PY
done
install -m 755 "$HERE/fatbinary-cuda8-wrapper.sh" "$OUT/bin/fatbinary"
echo "Created CUDA 8.0 clang toolkit overlay at $OUT"
