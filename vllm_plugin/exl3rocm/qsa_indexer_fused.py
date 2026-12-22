"""EXL3_QSA_INDEXER_FUSE=1 (default; 0 = vLLM's path): fused QSA indexer prepare + output-gate kernel for Octave KV.

vLLM's ROCm QSA backend has a fused Triton kernel (`amd/ops/qsa_prepare.py`) that collapses the QSA indexer's
~15 kernels (q_layernorm, mRoPE, k group-compress, k_layernorm, mRoPE, 3x cache stores, gather/index/elementwise)
together with main-attention QKV norm/RoPE/KV-store into one launch. However, `Qwen4ExpQSAAttention` disables
`use_fused_qsa_prepare` whenever the main KV cache is Octave (`octave_k3v4`), because Octave packs main K/V through
`do_kv_cache_update` instead. That also threw away the indexer fusion, leaving ~150+ tiny indexer kernels per token
across Qwen4's 10 QSA layers (plus MTP's QSA layer).

This module runs the indexer-only half of `qsa_prepare` in one Triton launch (with fp16-safe pooled-key rounding
and cos/sin dtype matching), leaving Octave's main K/V packing and `qsa_fused.py` untouched. Compatible with both
GPU KV and HiSparse host KV (`main_outputs=None`).

Also fuses `flat_output * torch.sigmoid(gate)` (2 elementwise kernels -> 1 Triton launch per QSA layer) and skips
redundant `output.zero_()` when Octave's `decode_sparse` overwrites all rows (`EXL3_QSA_GATE_FUSE=1`).
"""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger

logger = init_logger("vllm.exl3rocm")
ENV = "EXL3_QSA_INDEXER_FUSE"
ENV_GATE = "EXL3_QSA_GATE_FUSE"

_k = None


def _kernels():
    global _k
    if _k is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _norm_rope(
            x,
            pos_t,
            pos_h,
            pos_w,
            cos_sin_ptr,
            cos_sin_stride,
            norm_weight_ptr,
            eps,
            IS_MROPE: tl.constexpr,
            MROPE_H: tl.constexpr,
            MROPE_W: tl.constexpr,
        ):
            """Gemma RMSNorm + selected-axis NeoX RoPE on register rows (mirrors amd/ops/qsa_prepare.py)."""
            TILE_T: tl.constexpr = x.shape[0]
            TILE_H: tl.constexpr = x.shape[1]
            D: tl.constexpr = x.shape[2]
            ROWS: tl.constexpr = TILE_T * TILE_H
            HALF: tl.constexpr = D // 2
            QUARTER: tl.constexpr = D // 4
            pairs = tl.arange(0, QUARTER)
            if IS_MROPE:
                h_mask = ((pairs % 3) == 1) & (pairs <= 3 * MROPE_H)
                w_mask = ((pairs % 3) == 2) & (pairs <= 3 * MROPE_W)
                t_mask = ~(h_mask | w_mask)
                base = cos_sin_ptr + pairs[None, :]
                pos_rows = (pos_t, pos_h, pos_w)
                axis_masks = (t_mask, h_mask, w_mask)
                cos = tl.zeros((TILE_T, QUARTER), dtype=cos_sin_ptr.dtype.element_ty)
                sin = tl.zeros((TILE_T, QUARTER), dtype=cos_sin_ptr.dtype.element_ty)
                for axis in tl.static_range(3):
                    cos += tl.load(
                        base + pos_rows[axis][:, None] * cos_sin_stride,
                        mask=axis_masks[axis][None, :],
                        other=0,
                    )
                    sin += tl.load(
                        base + pos_rows[axis][:, None] * cos_sin_stride + QUARTER,
                        mask=axis_masks[axis][None, :],
                        other=0,
                    )
            else:
                cos = tl.load(cos_sin_ptr + pos_t[:, None] * cos_sin_stride + pairs[None, :])
                sin = tl.load(
                    cos_sin_ptr + pos_t[:, None] * cos_sin_stride + QUARTER + pairs[None, :]
                )

            cos = tl.reshape(
                tl.broadcast_to(cos[:, None, :], (TILE_T, TILE_H, QUARTER)),
                (ROWS, QUARTER),
            )
            sin = tl.reshape(
                tl.broadcast_to(sin[:, None, :], (TILE_T, TILE_H, QUARTER)),
                (ROWS, QUARTER),
            )
            x = tl.reshape(x, (ROWS, D)).to(tl.float32)
            weight = tl.load(norm_weight_ptr + tl.arange(0, D)).to(tl.float32) + 1.0
            rrms = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
            y = (x * rrms[:, None] * weight[None, :]).to(cos.dtype)
            rotated, passthrough = tl.split(
                tl.permute(tl.reshape(y, (ROWS, 2, HALF)), (0, 2, 1))
            )
            r0, r1 = tl.split(tl.permute(tl.reshape(rotated, (ROWS, 2, QUARTER)), (0, 2, 1)))
            out0 = r0 * cos - r1 * sin
            out1 = r1 * cos + r0 * sin
            rotated = tl.reshape(tl.permute(tl.join(out0, out1), (0, 2, 1)), (ROWS, HALF))
            result = tl.reshape(tl.permute(tl.join(rotated, passthrough), (0, 2, 1)), (ROWS, D))
            return tl.reshape(result, (TILE_T, TILE_H, D))

        @triton.jit(
            do_not_specialize=[
                "num_tokens",
                "num_state_blocks",
                "num_compressed_blocks",
                "num_k_work",
            ]
        )
        def _qsa_index_prepare_kernel(
            q_ptr,
            q_stride_token,
            k_ptr,
            k_stride_token,
            pos_ptr,
            pos_stride_axis,
            pos_stride_token,
            cos_sin_ptr,
            q_norm_weight_ptr,
            k_norm_weight_ptr,
            eps,
            q_out_ptr,
            q_out_stride_token,
            q_out_stride_head,
            state_cache_ptr,
            state_cache_stride_block,
            state_cache_stride_token,
            state_slots_ptr,
            state_table_ptr,
            state_table_stride_req,
            query_start_loc_ptr,
            logical_positions_ptr,
            compressed_slots_ptr,
            k_work_metadata_ptr,
            compressed_cache_ptr,
            compressed_cache_stride_block,
            compressed_cache_stride_token,
            num_tokens,
            num_state_blocks,
            num_compressed_blocks,
            num_k_work,
            HQ: tl.constexpr,
            D: tl.constexpr,
            TILE_T_Q: tl.constexpr,
            TILE_H_Q: tl.constexpr,
            COMPRESS_RATIO: tl.constexpr,
            STATE_SIZE: tl.constexpr,
            COMP_PAGE_SIZE: tl.constexpr,
            IS_2D_POSITIONS: tl.constexpr,
            IS_K_MROPE: tl.constexpr,
            CACHE_HAS_ROPE_POS: tl.constexpr,
            MROPE_H: tl.constexpr,
            MROPE_W: tl.constexpr,
        ):
            pid = tl.program_id(0)
            if pid >= num_k_work:
                q_pid = pid - num_k_work
                num_head_tiles: tl.constexpr = tl.cdiv(HQ, TILE_H_Q)
                token_tile = q_pid // num_head_tiles
                head_tile = q_pid % num_head_tiles
                tokens = (token_tile * TILE_T_Q + tl.arange(0, TILE_T_Q)).to(tl.int64)
                heads = head_tile * TILE_H_Q + tl.arange(0, TILE_H_Q)
                valid_tokens = tokens < num_tokens
                valid_heads = heads < HQ
                dims = tl.arange(0, D)
                mask = valid_tokens[:, None, None] & valid_heads[None, :, None]
                x = tl.load(
                    q_ptr
                    + tokens[:, None, None] * q_stride_token
                    + heads[None, :, None] * D
                    + dims[None, None, :],
                    mask=mask,
                    other=0.0,
                )
                pos_t = tl.load(pos_ptr + tokens * pos_stride_token, mask=valid_tokens, other=0)
                if IS_2D_POSITIONS:
                    pos_h = tl.load(
                        pos_ptr + pos_stride_axis + tokens * pos_stride_token,
                        mask=valid_tokens,
                        other=0,
                    )
                    pos_w = tl.load(
                        pos_ptr + 2 * pos_stride_axis + tokens * pos_stride_token,
                        mask=valid_tokens,
                        other=0,
                    )
                else:
                    pos_h = pos_t
                    pos_w = pos_t
                y = _norm_rope(
                    x,
                    pos_t,
                    pos_h,
                    pos_w,
                    cos_sin_ptr,
                    D // 2,
                    q_norm_weight_ptr,
                    eps,
                    IS_2D_POSITIONS,
                    MROPE_H,
                    MROPE_W,
                )
                tl.store(
                    q_out_ptr
                    + tokens[:, None, None] * q_out_stride_token
                    + heads[None, :, None] * q_out_stride_head
                    + dims[None, None, :],
                    y.to(q_out_ptr.dtype.element_ty),
                    mask=mask,
                )
                return

            # K work: one work item per completed compression group; work_in_request == 0 also
            # commits the request's current raw-K suffix to the circular buffer.
            work_metadata = tl.load(k_work_metadata_ptr + pid * 2 + tl.arange(0, 2))
            request, work_in_request = tl.split(work_metadata)
            if request < 0:
                return

            query_start = tl.load(query_start_loc_ptr + request)
            query_end = tl.load(query_start_loc_ptr + request + 1)
            query_len = query_end - query_start
            chunk_end = tl.load(logical_positions_ptr + query_end - 1)
            chunk_start = chunk_end - query_len + 1
            num_groups = (chunk_end + 1) // COMPRESS_RATIO - chunk_start // COMPRESS_RATIO
            dims = tl.arange(0, D)

            if work_in_request < num_groups:
                first_boundary = (
                    (chunk_start + COMPRESS_RATIO) // COMPRESS_RATIO
                ) * COMPRESS_RATIO - 1
                end_position = first_boundary + work_in_request * COMPRESS_RATIO
                boundary_token = query_start + end_position - chunk_start
                valid_token = (
                    (boundary_token >= query_start)
                    & (boundary_token < query_end)
                    & (boundary_token < num_tokens)
                )
                compressed_slot = tl.load(
                    compressed_slots_ptr + boundary_token,
                    mask=valid_token,
                    other=-1,
                )
                valid = (
                    valid_token
                    & (compressed_slot >= 0)
                    & (compressed_slot < num_compressed_blocks * COMP_PAGE_SIZE)
                )
                state_block = tl.load(state_table_ptr + request * state_table_stride_req)
                # Upstream #75342 (e4ea001a): block 0 is the null block and never holds valid ring state.
                state_block_valid = (state_block > 0) & (state_block < num_state_blocks)
                safe_state_block = tl.maximum(state_block, 0).to(tl.int64)
                group_offsets = tl.arange(0, COMPRESS_RATIO)
                source_positions = end_position - (COMPRESS_RATIO - 1) + group_offsets
                source_in_chunk = source_positions >= chunk_start
                source_in_cache = source_positions < chunk_start
                source_tokens = query_start + source_positions - chunk_start
                source_tokens_valid = (
                    (source_tokens >= query_start)
                    & (source_tokens < query_end)
                    & (source_tokens < num_tokens)
                )
                current_base = (
                    k_ptr
                    + tl.maximum(source_tokens, 0).to(tl.int64)[:, None] * k_stride_token
                )
                cached_base = (
                    state_cache_ptr
                    + safe_state_block * state_cache_stride_block
                    + (source_positions % STATE_SIZE)[:, None] * state_cache_stride_token
                )
                if CACHE_HAS_ROPE_POS:
                    current_base = tl.multiple_of(current_base, (4, 4))
                    cached_base = tl.multiple_of(cached_base, (4, 4))
                else:
                    current_base = tl.multiple_of(current_base, (8, 8))
                    cached_base = tl.multiple_of(cached_base, (8, 8))
                from_chunk = valid & source_in_chunk[:, None] & source_tokens_valid[:, None]
                from_cache = valid & source_in_cache[:, None] & state_block_valid
                current = tl.load(current_base + dims[None, :], mask=from_chunk, other=0.0)
                cached = tl.load(cached_base + dims[None, :], mask=from_cache, other=0.0)
                source = tl.where(source_in_chunk[:, None], current, cached).to(tl.float32)
                # Match the unfused path's model-dtype (fp16/bf16) pooled tensor before RMSNorm.
                pooled = (
                    (tl.sum(source, axis=0) / COMPRESS_RATIO)
                    .to(k_ptr.dtype.element_ty)
                    .to(tl.float32)
                )

                first_position = end_position - (COMPRESS_RATIO - 1)
                if CACHE_HAS_ROPE_POS:
                    first_in_chunk = first_position >= chunk_start
                    first_token = query_start + first_position - chunk_start
                    first_token_valid = (
                        (first_token >= query_start)
                        & (first_token < query_end)
                        & (first_token < num_tokens)
                    )
                    safe_first_token = tl.maximum(first_token, 0)
                    load_current_position = first_in_chunk & first_token_valid
                    first_pos_t = tl.load(
                        pos_ptr + safe_first_token * pos_stride_token,
                        mask=load_current_position,
                        other=0,
                    )
                    if IS_2D_POSITIONS:
                        first_pos_h = tl.load(
                            pos_ptr + pos_stride_axis + safe_first_token * pos_stride_token,
                            mask=load_current_position,
                            other=0,
                        )
                        first_pos_w = tl.load(
                            pos_ptr
                            + 2 * pos_stride_axis
                            + safe_first_token * pos_stride_token,
                            mask=load_current_position,
                            other=0,
                        )
                    else:
                        first_pos_h = first_pos_t
                        first_pos_w = first_pos_t
                    tail = (
                        state_cache_ptr
                        + safe_state_block * state_cache_stride_block
                        + (first_position % STATE_SIZE) * state_cache_stride_token
                        + D
                    ).to(tl.pointer_type(tl.int64))
                    load_cached_position = ~first_in_chunk & state_block_valid
                    cached_pos_t = tl.load(tail, mask=load_cached_position, other=0)
                    cached_pos_h = tl.load(tail + 1, mask=load_cached_position, other=0)
                    cached_pos_w = tl.load(tail + 2, mask=load_cached_position, other=0)
                    pos_t = tl.where(first_in_chunk, first_pos_t.to(tl.int64), cached_pos_t)
                    pos_h = tl.where(first_in_chunk, first_pos_h.to(tl.int64), cached_pos_h)
                    pos_w = tl.where(first_in_chunk, first_pos_w.to(tl.int64), cached_pos_w)
                else:
                    pos_t = first_position
                    pos_h = first_position
                    pos_w = first_position
                y = _norm_rope(
                    tl.reshape(pooled, (1, 1, D)),
                    pos_t + tl.arange(0, 1),
                    pos_h + tl.arange(0, 1),
                    pos_w + tl.arange(0, 1),
                    cos_sin_ptr,
                    D // 2,
                    k_norm_weight_ptr,
                    eps,
                    IS_K_MROPE,
                    MROPE_H,
                    MROPE_W,
                )
                compressed_block = (compressed_slot // COMP_PAGE_SIZE).to(tl.int64)
                compressed_row = compressed_slot % COMP_PAGE_SIZE
                tl.store(
                    compressed_cache_ptr
                    + compressed_block * compressed_cache_stride_block
                    + compressed_row * compressed_cache_stride_token
                    + dims,
                    tl.reshape(y, (D,)).to(compressed_cache_ptr.dtype.element_ty),
                    mask=valid,
                )

            if work_in_request == 0:
                tl.debug_barrier()
                num_state_rows = tl.minimum(query_len, STATE_SIZE)
                for state_offset in tl.range(0, num_state_rows):
                    token = (query_end - num_state_rows + state_offset).to(tl.int64)
                    valid_token = (
                        (token >= query_start) & (token < query_end) & (token < num_tokens)
                    )
                    slot = tl.load(state_slots_ptr + token, mask=valid_token, other=-1)
                    valid_slot = (
                        valid_token & (slot >= 0) & (slot < num_state_blocks * STATE_SIZE)
                    )
                    safe_slot = tl.maximum(slot, 0)
                    state_row = (
                        state_cache_ptr
                        + (safe_slot // STATE_SIZE).to(tl.int64) * state_cache_stride_block
                        + (safe_slot % STATE_SIZE) * state_cache_stride_token
                    )
                    k = tl.load(
                        k_ptr + tl.maximum(token, 0) * k_stride_token + dims,
                        mask=valid_slot,
                        other=0.0,
                    )
                    tl.store(state_row + dims, k, mask=valid_slot)
                    if CACHE_HAS_ROPE_POS:
                        pos_t = tl.load(
                            pos_ptr + tl.maximum(token, 0) * pos_stride_token,
                            mask=valid_slot,
                            other=0,
                        )
                        if IS_2D_POSITIONS:
                            pos_h = tl.load(
                                pos_ptr
                                + pos_stride_axis
                                + tl.maximum(token, 0) * pos_stride_token,
                                mask=valid_slot,
                                other=0,
                            )
                            pos_w = tl.load(
                                pos_ptr
                                + 2 * pos_stride_axis
                                + tl.maximum(token, 0) * pos_stride_token,
                                mask=valid_slot,
                                other=0,
                            )
                        else:
                            pos_h = pos_t
                            pos_w = pos_t
                        tail = (state_row + D).to(tl.pointer_type(tl.int64))
                        tl.store(tail, pos_t.to(tl.int64), mask=valid_slot)
                        tl.store(tail + 1, pos_h.to(tl.int64), mask=valid_slot)
                        tl.store(tail + 2, pos_w.to(tl.int64), mask=valid_slot)

        @triton.jit
        def _mul_sigmoid_kernel(x_ptr, g_ptr, y_ptr, n_elements, BLOCK: tl.constexpr):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            m = offs < n_elements
            x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
            g = tl.load(g_ptr + offs, mask=m, other=0.0).to(tl.float32)
            sig = tl.sigmoid(g).to(y_ptr.dtype.element_ty).to(tl.float32)
            tl.store(y_ptr + offs, (x * sig).to(y_ptr.dtype.element_ty), mask=m)

        _k = (_qsa_index_prepare_kernel, _mul_sigmoid_kernel)
    return _k


def mul_sigmoid(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Fused x * sigmoid(gate) in one Triton launch (replaces 2 elementwise launches per QSA layer)."""
    if x.numel() != gate.numel() or x.dtype != gate.dtype:
        return x * torch.sigmoid(gate)
    if not x.is_contiguous():
        x = x.contiguous()
    if not gate.is_contiguous():
        gate = gate.contiguous()
    n = x.numel()
    y = torch.empty_like(x)
    if n:
        BLOCK = 1024 if n >= 1024 else 256
        _kernels()[1][((n + BLOCK - 1) // BLOCK,)](x, gate, y, n, BLOCK=BLOCK)
    return y


def qsa_index_prepare(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    eps: float,
    q_out: torch.Tensor,
    state_cache: torch.Tensor,
    state_slots: torch.Tensor,
    state_block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_cache: torch.Tensor,
    compressed_slots: torch.Tensor,
    k_work_metadata: torch.Tensor,
    *,
    compress_ratio: int,
    mrope_section: tuple[int, int, int] | None,
    rope_pos_offset: int | None,
) -> None:
    """Run the QSA indexer Q-norm/RoPE + K-compress/norm/RoPE + state/compressed cache stores in one launch."""
    import triton

    num_tokens = q.shape[0]
    if num_tokens == 0:
        return
    num_q_heads, head_dim = q_out.shape[1:]
    is_2d_positions = positions.ndim == 2
    is_k_mrope = bool(mrope_section)
    cache_has_rope_pos = rope_pos_offset is not None
    if is_2d_positions:
        pos_stride_axis, pos_stride_token = positions.stride()
    else:
        pos_stride_axis, pos_stride_token = 0, positions.stride(0)
    section = mrope_section if mrope_section is not None else (0, 0, 0)
    if num_tokens <= 4096:
        TILE_T_Q, TILE_H_Q = 2, 2
    else:
        TILE_T_Q, TILE_H_Q = 2, 4
    num_k_work = k_work_metadata.shape[0]
    num_q_work = triton.cdiv(num_tokens, TILE_T_Q) * triton.cdiv(num_q_heads, TILE_H_Q)
    _kernels()[0][(num_k_work + num_q_work,)](
        q,
        q.stride(0),
        k,
        k.stride(0),
        positions,
        pos_stride_axis,
        pos_stride_token,
        cos_sin_cache,
        q_norm_weight,
        k_norm_weight,
        eps,
        q_out,
        q_out.stride(0),
        q_out.stride(1),
        state_cache,
        state_cache.stride(0),
        state_cache.stride(1),
        state_slots,
        state_block_table,
        state_block_table.stride(0),
        query_start_loc,
        logical_positions,
        compressed_slots,
        k_work_metadata,
        compressed_cache,
        compressed_cache.stride(0),
        compressed_cache.stride(1),
        num_tokens,
        state_cache.shape[0],
        compressed_cache.shape[0],
        num_k_work,
        HQ=num_q_heads,
        D=head_dim,
        TILE_T_Q=TILE_T_Q,
        TILE_H_Q=TILE_H_Q,
        COMPRESS_RATIO=compress_ratio,
        STATE_SIZE=state_cache.shape[1],
        COMP_PAGE_SIZE=compressed_cache.shape[1],
        IS_2D_POSITIONS=is_2d_positions,
        IS_K_MROPE=is_k_mrope,
        CACHE_HAS_ROPE_POS=cache_has_rope_pos,
        MROPE_H=section[1],
        MROPE_W=section[2],
        num_warps=1,
    )


def _can_use_fused_index(indexer, raw_metadata, compressed_metadata, positions) -> bool:
    if not getattr(indexer, "use_fused_pre_indexer", False):
        return False
    km = getattr(compressed_metadata, "k_work_metadata", None)
    if km is None or km.ndim != 2 or km.shape[1] != 2 or km.shape[0] == 0:
        return False
    raw_cache = indexer.raw_key_cache
    if raw_cache.cache_rope_positions and raw_cache.rope_position_offset != indexer.index_head_dim:
        return False
    if positions.ndim == 2 and not getattr(indexer.rotary_emb, "mrope_section", None):
        return False
    cs = getattr(indexer.rotary_emb, "cos_sin_cache", None)
    if cs is None or cs.shape[-1] * 2 != indexer.index_head_dim:
        return False
    return True


def install():
    fuse_idx = os.environ.get(ENV, "1") != "0"
    fuse_gate = os.environ.get(ENV_GATE, "1") != "0"
    if not fuse_idx and not fuse_gate:
        return
    try:
        from vllm.models.qwen4_exp.amd import qsa, qsa_indexer
    except Exception as e:  # pragma: no cover
        logger.info("exl3rocm: %s: Qwen4 QSA modules not importable (%s)", ENV, e)
        return

    if fuse_idx:
        idx_cls = qsa_indexer.QSAIndexer
        if not getattr(idx_cls, "_exl3_qsa_index_fuse", False):
            orig_fwd = idx_cls.forward

            def forward(self, hidden_states, positions, out=None, *, attn, qkv=None,
                        slot_mapping=None, gate_out=None):
                if getattr(attn, "use_fused_qsa_prepare", False):
                    return orig_fwd(self, hidden_states, positions, out, attn=attn, qkv=qkv,
                                    slot_mapping=slot_mapping, gate_out=gate_out)
                metadata = self._metadata()
                if metadata is None:
                    return orig_fwd(self, hidden_states, positions, out, attn=attn, qkv=qkv,
                                    slot_mapping=slot_mapping, gate_out=gate_out)
                raw_metadata, compressed_metadata = metadata
                num_tokens = raw_metadata.num_actual_tokens
                pos = positions[..., :num_tokens]
                if num_tokens == 0 or not _can_use_fused_index(self, raw_metadata, compressed_metadata, pos):
                    return orig_fwd(self, hidden_states, positions, out, attn=attn, qkv=qkv,
                                    slot_mapping=slot_mapping, gate_out=gate_out)
                hs = hidden_states[:num_tokens]
                projected_q, raw_keys = self.project(hs)
                cos_sin_cache = self.rotary_emb._match_cos_sin_cache_dtype(projected_q)
                if not cos_sin_cache.is_contiguous():
                    cos_sin_cache = cos_sin_cache.contiguous()
                q = projected_q.new_empty(
                    num_tokens,
                    self.index_n_heads,
                    self.index_head_dim,
                    dtype=self.indexer_dtype,
                )
                raw_cache = self.raw_key_cache
                qsa_index_prepare(
                    projected_q,
                    raw_keys,
                    pos,
                    cos_sin_cache,
                    self.q_layernorm.weight,
                    self.k_layernorm.weight,
                    self.q_layernorm.variance_epsilon,
                    q,
                    raw_cache.kv_cache,
                    raw_metadata.slot_mapping,
                    raw_metadata.block_table,
                    raw_metadata.query_start_loc,
                    raw_metadata.logical_positions,
                    self.compressed_key_cache.kv_cache,
                    compressed_metadata.slot_mapping,
                    compressed_metadata.k_work_metadata,
                    compress_ratio=self.compress_ratio,
                    mrope_section=getattr(self.rotary_emb, "mrope_section", None),
                    rope_pos_offset=(
                        raw_cache.rope_position_offset if raw_cache.cache_rope_positions else None
                    ),
                )
                logger.info_once(
                    "exl3rocm: %s=1: Qwen4 QSA indexer runs fused Triton prepare (%s=0 to disable)",
                    ENV, ENV,
                )
                if self.skip_topk:
                    if out is None:
                        raise RuntimeError("QSA top-k reuse requires an output buffer")
                    return out, None
                return self._select(q, compressed_metadata, out), None

            idx_cls.forward = forward
            idx_cls._exl3_qsa_index_fuse = True

    if fuse_gate:
        attn_cls = qsa.Qwen4ExpQSAAttention
        if not getattr(attn_cls, "_exl3_qsa_gate_fuse", False):
            orig_attn_fwd = attn_cls.forward
            from vllm.platforms import current_platform

            def attn_forward(self, positions, hidden_states):
                if self.use_fused_qsa_prepare:
                    return orig_attn_fwd(self, positions, hidden_states)
                qkv, _ = self.qkv_proj(hidden_states)
                num_tokens = hidden_states.shape[0]
                encoded_layer_name = qsa._encode_layer_name(self.layer_name)
                q, k, v, gate = self._project_qkv_gate(qkv, positions)
                query = q.view(num_tokens, self.num_heads, self.head_dim)
                key = k.view(num_tokens, self.num_kv_heads, self.head_dim)
                value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
                attn_output = torch.empty_like(query)
                if current_platform.opaque_attention_op():
                    torch.ops.vllm.qwen4_exp_qsa_with_output(
                        hidden_states,
                        positions,
                        query,
                        key,
                        value,
                        attn_output,
                        encoded_layer_name,
                    )
                else:
                    qsa.qwen4_exp_qsa_with_output(
                        hidden_states,
                        positions,
                        query,
                        key,
                        value,
                        attn_output,
                        encoded_layer_name,
                    )
                flat_output = attn_output.view(num_tokens, -1)
                if gate is not None:
                    flat_output = mul_sigmoid(flat_output, gate)
                output, _ = self.o_proj(flat_output)
                return output

            attn_cls.forward = attn_forward
            attn_cls._exl3_qsa_gate_fuse = True
