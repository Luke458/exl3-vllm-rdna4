"""Octave sparse attention with exact recent/sink rows keyed by logical position (for HiSparse).

vLLM's RDNA4 Octave sparse kernel (`csrc/attention/octave_rdna4/geometry.hip`, `sparse_row` and
`sparse_wmma`) reads exact FP16 copies of the 64 most recent rows and the 4 sink rows from hash tables
tagged by the cache slot each row was written to. HiSparse attends over rows copied elsewhere (the hot
buffer, a staged prefix, re-admitted resident pages), so those tags are unusable there, and dropping the
exact rows costs about 40% more KL against FP16 (0.0226 vs 0.0159 mean KL, octave_k3v4).

This module builds a copy of that kernel whose exact lookup goes through a per-request ring keyed by
logical position instead (csrc/octave_exact/exact_ring.h), as the `torch.ops.exl3_octave.decode_sparse_ring`
op. The copy is made at build time from the installed vLLM's source with a few asserted text edits, so an
upstream change to the kernel fails the build instead of silently diverging; only the exact lookup and the
launcher's signature change. The namespace is renamed so nothing collides with vLLM's own `_C` symbols.

Build once per vLLM/torch version (JIT, cached under ~/.cache/torch_extensions):
    python -m vllm_plugin.exl3rocm.octave_exact      # or on first use
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent / "csrc" / "octave_exact"
_LOADED: dict[str, bool] = {}


def upstream_dir() -> Path:
    env = os.environ.get("EXL3_OCTAVE_SRC")
    if env:
        return Path(env)
    import vllm

    return Path(vllm.__file__).resolve().parent.parent / "csrc" / "attention" / "octave_rdna4"


def _sub(text: str, old: str, new: str, count: int = 1) -> str:
    found = text.count(old)
    if found != count:
        raise RuntimeError(f"octave_exact: expected {count} match(es) of {old[:70]!r}..., found {found}; "
                           "vLLM's octave_rdna4 kernel changed, update octave_exact.py")
    return text.replace(old, new)


_RING_LOOKUP = r'''
// exl3: exact rows from the per-request ring keyed by logical position (exact_ring.h).
template <class T>
__device__ __forceinline__ const T* ring_lookup(const exl3_octave::ExactRing& e, int q, int index, int pos,
                                                int qpos, int kv, int kv_heads) {
  if (e.data == nullptr) return nullptr;
  const int row = e.rows_of_q[q];
  const int lp = e.logical ? e.logical[int64_t(q) * e.logical_stride + index] : pos;
  if (row < 0 || row >= e.rows || lp < 0 || qpos < lp) return nullptr;
  const int64_t base = int64_t(row) * (e.recent + exl3_octave::kExactSinks);
  int entry = -1;
  if (qpos - lp < exl3_octave::kExactWindow && e.tags[base + (lp & (e.recent - 1))] == lp)
    entry = lp & (e.recent - 1);
  else if (lp < exl3_octave::kExactSinks && e.tags[base + e.recent + lp] == lp)
    entry = e.recent + lp;
  return entry < 0 ? nullptr
                   : static_cast<const T*>(e.data) + ((base + entry) * kv_heads + kv) * (2 * LD);
}

// QSA selects logical positions, including holes.'''


def patch_geometry(src: str) -> str:
    """vLLM's geometry.hip -> the ring-lookup variant (namespace exl3_octave)."""
    s = _sub(src, '#include "kernels.h"', '#include "kernels.h"\n#include "exact_ring.h"')
    s = _sub(s, "// QSA selects logical positions, including holes.", _RING_LOOKUP)
    sig = "const int32_t* positions, Shadow recent, Shadow sinks, int heads,"
    s = _sub(s, sig, "const int32_t* positions, exl3_octave::ExactRing ring, int heads,", count=3)
    # sparse_row: slot-tagged exact lookup -> ring
    s = _sub(s, '''      const T* exact = nullptr;
      if (positions && positions[q] >= pos) {
        const int r = slot_id & (recent.entries - 1),
                  s = slot_id & (sinks.entries - 1);
        if (positions[q] - pos < 64 && recent.tags[r] == slot_id)
          exact = static_cast<const T*>(recent.data) +
                  (int64_t(r) * cache.heads + kv) * (2 * LD);
        else if (pos < 4 && sinks.tags[s] == slot_id)
          exact = static_cast<const T*>(sinks.data) +
                  (int64_t(s) * cache.heads + kv) * (2 * LD);
      }''', '''      (void)slot_id;
      const T* exact = positions ? ring_lookup<T>(ring, q, index, pos, positions[q], kv, cache.heads)
                                 : nullptr;''')
    s = _sub(s, "positions, recent, sinks, heads, scale, blockIdx.x,", "positions, ring, heads, scale, blockIdx.x,")
    # sparse_wmma early exit on empty splits & trailing/internal -1 padding tiles (EXL3_OCTAVE_EARLY_EXIT=1)
    if os.environ.get("EXL3_OCTAVE_EARLY_EXIT", "1") != "0":
        s = _sub(s, '''  __shared__ int live_cols[16], query_unsafe[4], kv_unsafe[4];''',
                 '''  __shared__ int live_cols[16], query_unsafe[4], kv_unsafe[4], split_last[4];''')
        s = _sub(s, '''  if (req < 0 || req >= requests || begin >= end) {
    fallback();
    return;
  }
  const int qpos = positions ? positions[q] : -1;''',
                 '''  if (req < 0 || req >= requests || begin >= end) {
    fallback();
    return;
  }
  // exl3: fast-path uniform tail check (1 scalar load -> 0 overhead when split is full at long ctx);
  // when tail is -1 padding, scan [begin, end) in parallel to exit empty splits and trim trailing tiles.
  const int32_t* row_scan = indices + int64_t(q) * index_stride;
  int eff_end = end;
  if (row_scan[end - 1] < 0) {
    int last_idx = begin - 1;
    for (int idx = begin + tid; idx < end - 1; idx += 128) {
      if (row_scan[idx] >= 0) last_idx = idx;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      last_idx = max(last_idx, __shfl_xor(last_idx, off, 32));
    }
    if (lane == 0) split_last[wave] = last_idx;
    matrix_lds_barrier();
    const int split_last_valid = max(max(split_last[0], split_last[1]), max(split_last[2], split_last[3]));
    if (split_last_valid < begin) {
      for (int h = wave; h < group; h += 4) {
        const int64_t output_row = int64_t(q) * heads + kv * group + h;
        float* dst = splits == 1 ? out + output_row * LD
                                 : partial + (output_row * splits + split) * Partial;
#pragma unroll
        for (int i = 0; i < F::VL; ++i) dst[lane + 32 * i] = 0.f;
        if (splits > 1 && lane == 0) {
          dst[LD] = -INFINITY;
          dst[LD + 1] = 0.f;
        }
      }
      return;
    }
    eff_end = split_last_valid + 1;
  }
  if (tid < 16) {
    s.mx[tid] = -INFINITY;
    s.mass[tid] = 0.f;
  }
  const int qpos = positions ? positions[q] : -1;''')
        s = _sub(s, '''  for (int base = begin; base < end; base += 16) {
    bool kv_safe = true;
    for (int t = wave; t < 16; t += 4) {
      const int pos = base + t < end ? row[base + t] : -1;''',
                 '''  for (int base = begin; base < eff_end; base += 16) {
    bool kv_safe = true;
    for (int t = wave; t < 16; t += 4) {
      const int pos = base + t < eff_end ? row[base + t] : -1;''')

    # sparse_wmma
    s = _sub(s, '''        const T* exact = nullptr;
        if (qpos >= pos) {
          const int r = slot_id & (recent.entries - 1),
                    h = slot_id & (sinks.entries - 1);
          if (qpos - pos < 64 && recent.tags[r] == slot_id)
            exact = static_cast<const T*>(recent.data) +
                    (int64_t(r) * cache.heads + kv) * (2 * LD);
          else if (pos < 4 && sinks.tags[h] == slot_id)
            exact = static_cast<const T*>(sinks.data) +
                    (int64_t(h) * cache.heads + kv) * (2 * LD);
        }''', '''        (void)slot_id;
        const T* exact = positions ? ring_lookup<T>(ring, q, base + t, pos, qpos, kv, cache.heads)
                                   : nullptr;''')
    # launcher
    s = _sub(s, "int octave_rdna4::geometry::launch_decode_sparse(", "int octave_rdna4::geometry::launch_decode_sparse_ring(")
    s = _sub(s, '''    const int32_t* positions, Shadow recent, Shadow sinks, int tokens,
    int heads, int splits, float scale, int dtype, int format,
    hipStream_t stream) {''', '''    const int32_t* positions, exl3_octave::ExactRing ring, int tokens,
    int heads, int splits, float scale, int dtype, int format,
    hipStream_t stream) {''')
    s = _sub(s, '''pages, mapping, indices, index_stride, topk, sgn, positions,
              recent, sinks, heads, scale);''', '''pages, mapping, indices, index_stride, topk, sgn, positions,
              ring, heads, scale);''')
    s = _sub(s, '''pages, mapping, indices, index_stride, topk, sgn, positions, recent,
            sinks, heads, scale, use_wmma);''', '''pages, mapping, indices, index_stride, topk, sgn, positions, ring,
            heads, scale, use_wmma);''')
    return s


def patch_kernels_h(src: str) -> str:
    s = _sub(src, "\nnamespace geometry {\n", '''
struct ExactRing;
namespace geometry {
int launch_decode_sparse_ring(float* out, float* partial, Activation q, PagedCache cache, const int32_t* table,
                              int64_t table_stride, int columns, int requests, int pages, const int32_t* mapping,
                              const int32_t* indices, int64_t index_stride, int topk, const uint32_t* sgn,
                              const int32_t* positions, ExactRing ring, int tokens, int heads, int splits,
                              float scale, int dtype, int format, hipStream_t stream);
''')
    return s


def _rename(text: str) -> str:
    return re.sub(r"\boctave_rdna4\b", "exl3_octave", text)


def prepare_sources(out_dir: Path) -> list[Path]:
    """Write the patched kernel sources into out_dir; return the files to compile."""
    up = upstream_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "geometry_ring.hip": _rename(patch_geometry((up / "geometry.hip").read_text())),
        "kernels.h": _rename(patch_kernels_h((up / "kernels.h").read_text())),
        "split_merge.cuh": _rename((up / "split_merge.cuh").read_text()),
        "exact_ring.h": (HERE / "exact_ring.h").read_text(),
        "binding.cpp": (HERE / "binding.cpp").read_text(),
        "ring_store.hip": (HERE / "ring_store.hip").read_text(),
    }
    for name, text in files.items():
        path = out_dir / name
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
    return [out_dir / "binding.cpp", out_dir / "geometry_ring.hip", out_dir / "ring_store.hip"]


def _build_dir() -> Path:
    up = upstream_dir()
    h = hashlib.sha256()
    for name in ("geometry.hip", "kernels.h", "split_merge.cuh"):
        h.update((up / name).read_bytes())
    for name in ("exact_ring.h", "binding.cpp", "ring_store.hip"):
        h.update((HERE / name).read_bytes())
    h.update(Path(__file__).read_bytes())
    h.update(f"early_exit={int(os.environ.get('EXL3_OCTAVE_EARLY_EXIT', '1') != '0')}".encode())
    h.update(torch.__version__.encode())
    root = Path(os.environ.get("EXL3_OCTAVE_EXACT_BUILD", Path.home() / ".cache" / "exl3rocm" / "octave_exact"))
    return root / h.hexdigest()[:16]


def load(verbose: bool = False) -> bool:
    """Build (if needed) and load the op; True when torch.ops.exl3_octave.decode_sparse_ring is usable."""
    if "ok" in _LOADED:
        return _LOADED["ok"]
    _LOADED["ok"] = False
    if not torch.version.hip:
        return False
    out = _build_dir()
    lib = out / "exl3_octave_exact.so"
    if not lib.exists():
        from torch.utils import cpp_extension

        sources = prepare_sources(out / "src")
        arch = os.environ.get("PYTORCH_ROCM_ARCH", "gfx1201")
        cpp_extension.load(
            name="exl3_octave_exact",
            sources=[str(p) for p in sources],
            extra_cflags=["-O3", "-std=c++20"],
            # torch adds -D__HIP_NO_HALF_CONVERSIONS__ etc. for extensions; vLLM's build (and this kernel) does not
            extra_cuda_cflags=["-O3", "-std=c++20", f"--offload-arch={arch}", "-fno-gpu-rdc",
                               "-U__HIP_NO_HALF_CONVERSIONS__", "-U__HIP_NO_HALF_OPERATORS__",
                               "-U__HIP_NO_HALF2_OPERATORS__", "-U__HIP_NO_BFLOAT16_CONVERSIONS__"],
            extra_include_paths=[str(out / "src")],
            build_directory=str(out),
            is_python_module=False,
            is_standalone=False,
            keep_intermediates=False,
            verbose=verbose,
        )
        built = out / "exl3_octave_exact.so"
        if not built.exists():
            raise RuntimeError(f"octave_exact: build produced no {built}")
    else:
        torch.ops.load_library(str(lib))
    _LOADED["ok"] = hasattr(torch.ops.exl3_octave, "decode_sparse_ring") and hasattr(torch.ops.exl3_octave,
                                                                                     "ring_store")
    return _LOADED["ok"]


if __name__ == "__main__":
    print("exl3_octave.decode_sparse_ring available:", load(verbose=True), "build dir:", _build_dir())
