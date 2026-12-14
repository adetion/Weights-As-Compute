#!/usr/bin/env bash
# Build the C hot-path kernels into csrc/libsdq.{dylib,so}.
set -euo pipefail
cd "$(dirname "$0")/.."

CC="${CC:-cc}"
case "$(uname -s)" in
  Darwin) OUT="csrc/libsdq.dylib"; EXTRA="";;
  *)      OUT="csrc/libsdq.so";    EXTRA="-fPIC";;
esac

# shellcheck disable=SC2086
"$CC" -O3 $EXTRA -shared -o "$OUT" csrc/sdq_kernels.c -lm
echo "built $OUT"
