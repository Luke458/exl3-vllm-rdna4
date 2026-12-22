#!/usr/bin/env bash
# Build the ROCm fork's kernel extension natively (host ROCm, no container) against a venv's torch.
#   build_ext_native.sh <out-dir> [python]      python defaults to .venv-vllm/bin/python
# A fresh copy of the pinned fork with the experimental profile
# patches (tools/prepare_backend.py) plus the plugin kernel patches (vllm_plugin/patches/exl3-fork).
# vendor/ is never modified.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
OUT=$(realpath -m "$1")
PY=${2:-$ROOT/.venv-vllm/bin/python}
[ -x "$PY" ] || { echo "python not found: $PY" >&2; exit 1; }
WORK=$(mktemp -d "${TMPDIR:-/tmp}/exl3build.XXXXXX")
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$OUT"
SRC_ARGS=()
[ -d "$ROOT/vendor/rocm_exl3/.git" ] && SRC_ARGS=(--source "$ROOT/vendor/rocm_exl3")
python3 "$ROOT/tools/prepare_backend.py" --profile experimental --vendor "$WORK/src" "${SRC_ARGS[@]}"
: > "$OUT/patches.txt"
for p in "$ROOT"/vllm_plugin/patches/exl3-fork/*.patch; do
  [ -e "$p" ] || continue
  (cd "$WORK/src" && git apply "$p") && echo "applied $(basename "$p") $(sha256sum "$p" | cut -c1-16)" \
    | tee -a "$OUT/patches.txt"
done
# torch >= 2.14 headers use C++20 (operator<=> / std::strong_ordering); the fork's setup.py pins c++17
"$PY" -c "import sys, torch; sys.exit(0 if tuple(map(int, torch.__version__.split('.')[:2])) >= (2, 14) else 1)" \
  && sed -i 's/-std=c++17/-std=c++20/g' "$WORK/src/setup.py" && echo "setup.py: -std=c++20 (torch >= 2.14)"
(cd "$WORK/src" && find exllamav3/exllamav3_ext setup.py -type f | sort | xargs sha256sum | sha256sum) \
  | tee "$OUT/source_tree.sha256"
# source tree of the tested native build (2026-12-22: fork pin, patches 0001-0015, C++20, torch 2.14)
TESTED=60fd405772ec35d937dde904559752fe855e001ac35f722dd061083d066075c4
grep -q "^$TESTED " "$OUT/source_tree.sha256" && echo "source tree matches the tested build" \
  || echo "WARNING: source tree differs from the tested build ($TESTED)"
"$PY" -c "import torch; print('torch', torch.__version__, 'hip', torch.version.hip)" | tee "$OUT/torch.txt"
# EXL3_SLIM_SERVING=1 (default): omits unused cooperative GEMM, fused MoE, quantizer, and graph-GEMV fatbin
# kernels and trims DevCtx locks/workspace (-24 MiB permanent non-torch VRAM, ~2x faster build; =0 for full build).
(cd "$WORK/src" && EXL3_BACKEND=rocm EXL3_SLIM_SERVING="${EXL3_SLIM_SERVING:-1}" PYTORCH_ROCM_ARCH=gfx1201 \
  MAX_JOBS="${MAX_JOBS:-12}" "$PY" setup.py build_ext -b "$OUT")
sha256sum "$OUT"/exllamav3_ext*.so | tee "$OUT/binary.sha256"
