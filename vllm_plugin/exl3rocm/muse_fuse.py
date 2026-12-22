"""EXL3_MUSE_FUSE=1 (default; 0 = one kernel per op): fused small kernels of a Muse Glimmer decoder layer.

A decoded step runs ~26 small kernels per layer, each ~1.5-2 us of launch-bound work. Three Triton kernels replace 14:
- sandwich_norm: post-norm, residual add and the next pre-norm (3 kernels, twice per layer);
- qk_norm_rope: per-head RMS norm of q and k, the query scale and NeoX RoPE (6-7 kernels);
- gate_mul: sigmoid(gate) * attention output (2 kernels).
Intermediate results are rounded to the input dtype where the separate kernels round them.
"""

from __future__ import annotations

import os

import torch

_ON = os.environ.get("EXL3_MUSE_FUSE", "1") != "0"
_k = None


def enabled(x: torch.Tensor) -> bool:
    return _ON and x.is_cuda and x.dtype == torch.float16 and x.ndim == 2 and x.stride(-1) == 1 and x.shape[0] > 0


def _kernels():
    global _k
    if _k is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _sandwich_norm(h_ptr, r_ptr, w1_ptr, w2_ptr, out_ptr, norm_ptr, D, SH, SR, SO, EPS1, EPS2, BLOCK: tl.constexpr):
            row = tl.program_id(0).to(tl.int64)
            o = tl.arange(0, BLOCK)
            m = o < D
            half = h_ptr.dtype.element_ty
            h = tl.load(h_ptr + row * SH + o, mask=m, other=0.0).to(tl.float32)
            w1 = tl.load(w1_ptr + o, mask=m, other=0.0).to(tl.float32) + 1.0
            h = (h * tl.rsqrt(tl.sum(h * h, 0) / D + EPS1) * w1).to(half).to(tl.float32)
            r = tl.load(r_ptr + row * SR + o, mask=m, other=0.0).to(tl.float32)
            r = (r + h).to(half)
            tl.store(out_ptr + row * SO + o, r, mask=m)
            r = r.to(tl.float32)
            w2 = tl.load(w2_ptr + o, mask=m, other=0.0).to(tl.float32) + 1.0
            tl.store(norm_ptr + row * SO + o, (r * tl.rsqrt(tl.sum(r * r, 0) / D + EPS2) * w2).to(half), mask=m)

        @triton.jit
        def _qk_norm_rope(x_ptr, out_ptr, rope_ptr, pos_ptr, SX, SO, NQ, QSCALE, EPS, DIM: tl.constexpr, ROPE: tl.constexpr):
            row = tl.program_id(0).to(tl.int64)
            hd = tl.program_id(1)
            c = tl.arange(0, DIM // 2)
            half = x_ptr.dtype.element_ty
            src = x_ptr + row * SX + hd * DIM
            a = tl.load(src + c).to(tl.float32)
            b = tl.load(src + DIM // 2 + c).to(tl.float32)
            s = tl.rsqrt(tl.sum(a * a + b * b, 0) / DIM + EPS)
            a = (a * s).to(half).to(tl.float32)
            b = (b * s).to(half).to(tl.float32)
            if hd < NQ:
                a = (a * QSCALE).to(half).to(tl.float32)
                b = (b * QSCALE).to(half).to(tl.float32)
            if ROPE:
                p = tl.load(pos_ptr + row).to(tl.int64) * DIM
                cos = tl.load(rope_ptr + p + c).to(tl.float32)
                sin = tl.load(rope_ptr + p + DIM // 2 + c).to(tl.float32)
                a, b = a * cos - b * sin, b * cos + a * sin
            dst = out_ptr + row * SO + hd * DIM
            tl.store(dst + c, a.to(half))
            tl.store(dst + DIM // 2 + c, b.to(half))

        @triton.jit
        def _gate_mul(g_ptr, x_ptr, y_ptr, D, SG, SX, SY, BLOCK: tl.constexpr):
            row = tl.program_id(0).to(tl.int64)
            o = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
            m = o < D
            half = x_ptr.dtype.element_ty
            g = tl.load(g_ptr + row * SG + o, mask=m, other=0.0).to(tl.float32)
            g = (1.0 / (1.0 + tl.exp(-g))).to(half).to(tl.float32)
            x = tl.load(x_ptr + row * SX + o, mask=m, other=0.0).to(tl.float32)
            tl.store(y_ptr + row * SY + o, (g * x).to(half), mask=m)

        _k = (_sandwich_norm, _qk_norm_rope, _gate_mul)
    return _k


def sandwich_norm(h: torch.Tensor, residual: torch.Tensor, post, pre) -> tuple[torch.Tensor, torch.Tensor]:
    """residual + post(h), pre(residual + post(h)); post, pre: GemmaRMSNorm."""
    M, D = h.shape
    out, normed = torch.empty_like(h), torch.empty_like(h)  # two allocations: normed is freed long before out
    _kernels()[0][(M,)](h, residual, post.weight, pre.weight, out, normed, D, h.stride(0), residual.stride(0), out.stride(0),
                        post.variance_epsilon, pre.variance_epsilon, BLOCK=1 << (D - 1).bit_length(), num_warps=8)
    return out, normed


def qk_norm_rope(qkv: torch.Tensor, nq: int, nk: int, dim: int, scale: float, eps: float, rope, positions):
    """qkv: [M, >= (nq + nk) * dim], q then k heads. Returns normalized (and rotated, unless rope is None) q and k."""
    M = qkv.shape[0]
    out = torch.empty((M, (nq + nk) * dim), dtype=qkv.dtype, device=qkv.device)
    cache = rope._match_cos_sin_cache_dtype(qkv) if rope is not None else qkv
    _kernels()[1][(M, nq + nk)](qkv, out, cache, positions, qkv.stride(0), out.stride(0), nq, scale, eps, DIM=dim,
                                ROPE=rope is not None, num_warps=1)
    return out.split([nq * dim, nk * dim], dim=-1)


def gate_mul(gate: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """sigmoid(gate) * x"""
    M, D = x.shape
    y = torch.empty((M, D), dtype=x.dtype, device=x.device)
    _kernels()[2][(M, -(-D // 512))](gate, x, y, D, gate.stride(0), x.stride(0), y.stride(0), BLOCK=512, num_warps=4)
    return y
