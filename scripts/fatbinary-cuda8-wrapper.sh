#!/bin/bash
# Translate clang's CUDA 11+ fatbinary options to CUDA 8.0 syntax.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
FATBIN=${CUDA8_FATBINARY:-$HERE/../cuda8/bin/fatbinary}
args=()
for arg in "$@"; do
  if [[ $arg == --image3=* ]]; then
    spec=${arg#--image3=}
    kind=$(sed -n 's/.*kind=\([a-z]*\).*/\1/p' <<<"$spec")
    sm=$(sed -n 's/.*sm=\([0-9]*\).*/\1/p' <<<"$spec")
    file=${spec#*file=}
    if [[ -z $kind || -z $sm || $file == "$spec" ]]; then
      echo "unsupported fatbinary argument: $arg" >&2
      exit 2
    fi
    if [[ $kind == ptx ]]; then profile=compute_$sm; else profile=sm_$sm; fi
    args+=("--image=profile=$profile,file=$file")
  else
    args+=("$arg")
  fi
done
exec "$FATBIN" "${args[@]}"
