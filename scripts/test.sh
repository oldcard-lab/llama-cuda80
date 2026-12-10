#!/bin/bash
# Run a short Fermi GPU self-test. Supply a small GGUF model and a plain-text perplexity fixture.
# Usage: scripts/test.sh [WORK_DIR] MODEL.gguf TEXT_FILE
set -euo pipefail
WORK=${1:-work}
MODEL=${2:-}
TEXT=${3:-}
B=$WORK/llama.cpp/build/bin
if [[ -z $MODEL || -z $TEXT ]]; then
  echo "usage: $0 [WORK_DIR] MODEL.gguf TEXT_FILE" >&2
  exit 2
fi
for path in "$B/test-backend-ops" "$B/llama-completion" "$B/llama-perplexity" "$MODEL" "$TEXT"; do
  [[ -f $path ]] || { echo "required file missing: $path" >&2; exit 2; }
done
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$WORK/llama.cpp/build/bin:${CUDA_DIR:-$HOME/cuda-8.0-clang}/lib64"
fail=0
step() {
  local name=$1; shift
  echo "== $name"
  if "$@"; then echo "PASS: $name"; else echo "FAIL: $name"; fail=1; fi
}
# test-backend-ops exits 0 when an op runs no cases, so a pass also needs "N/N tests passed" with N > 0.
ops_step() {
  local op=$1 out rc=0 pm
  echo "== test-backend-ops $op"
  out=$("$B/test-backend-ops" -b CUDA0 -o "$op" 2>&1) || rc=$?
  pm=$(printf '%s\n' "$out" | grep -oE '^ *[0-9]+/[0-9]+ tests passed' | head -1 | grep -oE '[0-9]+/[0-9]+' || true)
  printf '%s\n' "$out" | grep -E 'tests passed|backends passed' || true
  if [ "$rc" -eq 0 ] && [ -n "$pm" ] && [ "${pm%/*}" = "${pm#*/}" ] && [ "${pm%/*}" -gt 0 ]; then
    echo "PASS: test-backend-ops $op ($pm)"
  else
    echo "FAIL: test-backend-ops $op (exit $rc, passed ${pm:-none})"; fail=1
  fi
}
for op in MUL_MAT MUL_MAT_ID IM2COL CONV_2D; do
  ops_step "$op"
done

echo "== greedy generation"
GEN_OUT=$(mktemp); GEN_LOG=$GEN_OUT.log
# generated text (stdout) and log (stderr) are kept apart: pass only with generated words on stdout, the model
# offloaded to the GPU, and no CUDA or load error in the log
if "$B/llama-completion" -m "$MODEL" -ngl 99 -fa 0 -c 256 -ub 32 -t 1 -no-cnv \
   -p 'The old graphics card ran' -n 24 --temp 0 --no-display-prompt -v >"$GEN_OUT" 2>"$GEN_LOG" &&
   grep -q '[[:alpha:]]' "$GEN_OUT" && grep -q -E 'layer +[0-9]+ assigned to device CUDA0' "$GEN_LOG" &&
   ! grep -q -E 'CUDA error|failed to (load|create|initialize|allocate)' "$GEN_LOG"; then
  echo "PASS: greedy generation"
else
  echo "FAIL: greedy generation"
  tail -5 "$GEN_OUT"; tail -20 "$GEN_LOG"
  fail=1
fi
unlink "$GEN_LOG"
rm -f "$GEN_OUT"
# -b 256: the default 2048-token batch needs a ~300 MiB compute buffer, too much next to a model on a 1 GB card
step "perplexity" "$B/llama-perplexity" -m "$MODEL" -f "$TEXT" -ngl 99 -fa 0 -c 256 -b 256 --chunks 16 -t 1
exit "$fail"
