"""EXL3_MUSE_FUSE=1 (default; 0 = one kernel per op): fused small kernels of a Muse Glimmer decoder layer.

A decoded step runs ~26 small kernels per layer, each ~1.5-2 us of launch-bound work. Three Triton kernels replace 14:
- sandwich_norm: post-norm, residual add and the next pre-norm (3 kernels, twice per layer);
- qk_norm_rope: per-head RMS norm of q and k, the query scale and NeoX RoPE (6-7 kernels);
- qk_norm_rope_cache (EXL3_MUSE_KV_FUSE=1): same plus direct paged K/V cache write on unquantized/fp8 layers (-39 launches/step on Muse SWA);
- gate_mul: sigmoid(gate) * attention output (2 kernels; absorbed into exl3_gemv_mrw_gate_mul at M=3..16).
Intermediate results are rounded to the input dtype where the separate kernels round them.
"""

from __future__ import annotations

import os

import torch

_ON = os.environ.get("EXL3_MUSE_FUSE", "1") != "0"
_KV_FUSE_ON = os.environ.get("EXL3_MUSE_KV_FUSE", "1") != "0"
_k = None
_kv_op_ready = False


def enabled(x: torch.Tensor) -> bool:
    return _ON and x.is_cuda and x.dtype == torch.float16 and x.ndim == 2 and x.stride(-1) == 1 and x.shape[0] > 0


def _kernels():
    global _k
    if _k is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _to_kv(x, ref_ptr):
            if ref_ptr.dtype.element_ty.is_fp8():
                x = tl.clamp(x.to(tl.float32), -448.0, 448.0)
            return x.to(ref_ptr.dtype.element_ty)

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

        @triton.jit(do_not_specialize=["M", "NUM_SLOTS", "SX", "SO", "BS", "HS", "TS", "KVS"])
        def _qk_norm_rope_cache(
            x_ptr, q_out_ptr, rope_ptr, pos_ptr, slots_ptr, cache_ptr,
            M, NUM_SLOTS, SX, SO, BS, HS, TS, KVS,
            QSCALE, EPS,
            NQ: tl.constexpr, NK: tl.constexpr, DIM: tl.constexpr, PAGE: tl.constexpr, ROPE: tl.constexpr,
        ):
            row = tl.program_id(0).to(tl.int64)
            hd = tl.program_id(1)
            if row >= M:
                return
            c = tl.arange(0, DIM // 2)
            half = x_ptr.dtype.element_ty
            if hd < NQ:
                src = x_ptr + row * SX + hd * DIM
                a = tl.load(src + c).to(tl.float32)
                b = tl.load(src + DIM // 2 + c).to(tl.float32)
                s = tl.rsqrt(tl.sum(a * a + b * b, 0) / DIM + EPS)
                a = (a * s).to(half).to(tl.float32)
                b = (b * s).to(half).to(tl.float32)
                a = (a * QSCALE).to(half).to(tl.float32)
                b = (b * QSCALE).to(half).to(tl.float32)
                if ROPE:
                    p = tl.load(pos_ptr + row).to(tl.int64) * DIM
                    cos = tl.load(rope_ptr + p + c).to(tl.float32)
                    sin = tl.load(rope_ptr + p + DIM // 2 + c).to(tl.float32)
                    a, b = a * cos - b * sin, b * cos + a * sin
                dst = q_out_ptr + row * SO + hd * DIM
                tl.store(dst + c, a.to(half))
                tl.store(dst + DIM // 2 + c, b.to(half))
            else:
                kvh = hd - NQ
                slot = tl.load(slots_ptr + row, mask=row < NUM_SLOTS, other=-1).to(tl.int64)
                if slot < 0:
                    return
                k_src = x_ptr + row * SX + (NQ + kvh) * DIM
                a = tl.load(k_src + c).to(tl.float32)
                b = tl.load(k_src + DIM // 2 + c).to(tl.float32)
                s = tl.rsqrt(tl.sum(a * a + b * b, 0) / DIM + EPS)
                a = (a * s).to(half).to(tl.float32)
                b = (b * s).to(half).to(tl.float32)
                if ROPE:
                    p = tl.load(pos_ptr + row).to(tl.int64) * DIM
                    cos = tl.load(rope_ptr + p + c).to(tl.float32)
                    sin = tl.load(rope_ptr + p + DIM // 2 + c).to(tl.float32)
                    a, b = a * cos - b * sin, b * cos + a * sin
                v_src = x_ptr + row * SX + (NQ + NK + kvh) * DIM
                v1 = _to_kv(tl.load(v_src + c), cache_ptr)
                v2 = _to_kv(tl.load(v_src + DIM // 2 + c), cache_ptr)
                cdst = (slot // PAGE) * BS + (slot % PAGE) * TS + kvh * HS
                tl.store(cache_ptr + cdst + c, _to_kv(a.to(half), cache_ptr))
                tl.store(cache_ptr + cdst + DIM // 2 + c, _to_kv(b.to(half), cache_ptr))
                tl.store(cache_ptr + cdst + KVS + c, v1)
                tl.store(cache_ptr + cdst + KVS + DIM // 2 + c, v2)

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

        _k = (_sandwich_norm, _qk_norm_rope, _gate_mul, _qk_norm_rope_cache)
    return _k


def _kv_layout(layer):
    """Supported paged KV layout (page, block_stride, head_stride, token_stride, kv_stride) or None."""
    from . import dflash

    lay = dflash._kv_cache_layout(layer)
    if lay is not None:
        return lay
    if getattr(layer, "kv_cache_dtype", "auto") not in dflash._FUSED_KV_DTYPES:
        return None
    if getattr(layer, "kv_sharing_target_layer_name", None) is not None:
        return None
    c = getattr(layer, "kv_cache", None)
    if not isinstance(c, torch.Tensor) or c.ndim != 5 or c.numel() == 0 or c.stride(-1) != 1:
        return None
    hd = int(layer.head_size)
    nkv = int(layer.num_kv_heads)
    if c.shape[0] == 2 and c.shape[3] == nkv and c.shape[4] == hd:
        # [2, num_blocks, block_size, num_kv_heads, head_size]
        return int(c.shape[2]), int(c.stride(1)), int(c.stride(3)), int(c.stride(2)), int(c.stride(0))
    return None


def _ensure_kv_cache_op():
    global _kv_op_ready
    if _kv_op_ready:
        return torch.ops.exl3rocm.muse_qk_norm_rope_cache
    if hasattr(torch.ops.exl3rocm, "muse_qk_norm_rope_cache"):
        _kv_op_ready = True
        return torch.ops.exl3rocm.muse_qk_norm_rope_cache

    from . import dflash

    @torch.library.custom_op(
        "exl3rocm::muse_qk_norm_rope_cache",
        mutates_args=(),
        schema="(Tensor qkv, Tensor cos_sin_cache, Tensor positions, int nq, int nk, int dim, "
               "float qscale, float eps, bool use_rope, str layer_name) -> Tensor",
    )
    def muse_qk_norm_rope_cache(qkv, cos_sin_cache, positions, nq, nk, dim, qscale, eps, use_rope, layer_name):
        from vllm.model_executor.layers.attention.attention import get_attention_context

        _, layer, _, slot_mapping = get_attention_context(layer_name)
        M = int(qkv.shape[0])
        q_out = torch.empty((M, nq * dim), dtype=qkv.dtype, device=qkv.device)
        if M == 0:
            return q_out
        layout = _kv_layout(layer)
        if layout is None or slot_mapping is None:
            c = getattr(layer, "kv_cache", None)
            if slot_mapping is not None and isinstance(c, torch.Tensor) and c.numel() > 0:
                raise RuntimeError(
                    f"exl3rocm: EXL3_MUSE_KV_FUSE=1 unsupported KV cache shape {tuple(c.shape)} "
                    f"on {layer_name} (set EXL3_MUSE_KV_FUSE=0)"
                )
            slot_mapping = positions[:0]
            kv_cache = qkv.new_empty(1, nk, 1, 2 * dim)
            page, bs, hs, ts, kvs = 1, nk * 2 * dim, 2 * dim, 2 * dim, dim
        else:
            page, bs, hs, ts, kvs = layout
            kv_cache = dflash._typed_kv(layer)
        _kernels()[3][(M, nq + nk)](
            qkv, q_out, cos_sin_cache, positions, slot_mapping, kv_cache,
            M, int(slot_mapping.numel()), int(qkv.stride(0)), int(q_out.stride(0)),
            bs, hs, ts, kvs,
            qscale, eps,
            NQ=nq, NK=nk, DIM=dim, PAGE=page, ROPE=use_rope,
            num_warps=2,
        )
        return q_out

    @muse_qk_norm_rope_cache.register_fake
    def _(qkv, cos_sin_cache, positions, nq, nk, dim, qscale, eps, use_rope, layer_name):
        return qkv.new_empty((qkv.shape[0], nq * dim))

    _kv_op_ready = True
    return torch.ops.exl3rocm.muse_qk_norm_rope_cache


def can_fuse_kv(attn) -> bool:
    """Whether a MuseGlimmerAttention's Attention layer supports fused qk_norm_rope + paged KV cache write."""
    if not (_ON and _KV_FUSE_ON):
        return False
    ok = attn.__dict__.get("_exl3_muse_kv_fuse_ok")
    if ok is None:
        from . import dflash
        bname = attn.attn_backend.get_name()
        hd = int(attn.head_size)
        ok = attn.__dict__["_exl3_muse_kv_fuse_ok"] = bool(
            bname in ("TRITON_ATTN", "ROCM_SEGMENTED_ATTN")
            and not attn.attn_backend.forward_includes_kv_cache_update
            and getattr(attn, "kv_cache_dtype", "auto") in dflash._FUSED_KV_DTYPES
            and getattr(attn, "kv_sharing_target_layer_name", None) is None
            and getattr(getattr(attn, "impl", None), "dcp_world_size", 1) == 1
            and getattr(attn, "v_scale", None) is None
            and hd > 0 and (hd & (hd - 1)) == 0
        )
    return ok


def qk_norm_rope_cache(qkv: torch.Tensor, nq: int, nk: int, dim: int, scale: float, eps: float,
                       rope, positions: torch.Tensor, layer_name: str) -> torch.Tensor:
    """Fused QK-norm + query scale + NeoX RoPE + paged K/V scatter; returns normalized/rotated q [M, nq * dim]."""
    op = _ensure_kv_cache_op()
    cache = rope._match_cos_sin_cache_dtype(qkv) if rope is not None else qkv
    return op(qkv, cache, positions, nq, nk, dim, float(scale), float(eps), rope is not None, layer_name)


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
