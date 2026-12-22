"""EXL3_GDN_DECODE_FUSE=1: Qwen4 GDN decode core in one Triton launch.

At decode a GDN layer ran, after the qkvz/ba projections: the conv1d state update (causal_conv1d_update), the
gated delta-rule recurrent step (vLLM's packed decode kernel, or its fused MTP update kernel when verifying
drafts) and the gated RMSNorm, three launches of 1.5-7 us each, two of them shorter than a graph node costs.
Here one program per value head does all three. It holds a whole value head, so the norm needs no second pass.
Its value channels' conv state is its own; the q and k channels are shared by the value heads of one key head,
and the last of those programs to have read their old conv window (an atomic counter, reset by that program)
writes the new one, so no program can see a window rewritten under it.

The arithmetic follows vLLM's kernels step for step (fp16 conv products accumulated in fp32, the same rounding
to fp16 between the steps, the spec path's per-token state stores and accepted-token offsets); reductions may be
ordered differently, so results can differ from vLLM's in the last bits.
"""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger("vllm.exl3rocm")
ENV = "EXL3_GDN_DECODE_FUSE"
NUM_WARPS = int(os.environ.get("EXL3_GDN_DECODE_FUSE_WARPS", "4"))
# EXL3_GDN_DECODE_BA=1 (default): in_proj_ba (a plain fp16 [2*HV, hidden] GEMV, one more graph node per GDN layer)
# is computed inside the fused kernel: each program dots its head's two weight rows with the layer input.
BA_ENV = "EXL3_GDN_DECODE_BA"


@triton.jit
def _replay_ring(h, row0, n, row_stride, K: tl.constexpr, V: tl.constexpr, RW: tl.constexpr):
    """Advance one value head's state h [V, K] by the first n draft tokens stored in the ring (n may be 0).

    Each ring row holds what the window's recurrent step used for that token: the normalised k, the conv output
    v, the decay and beta, so the state equals the per-token state the kernel would otherwise have stored."""
    o_k = tl.arange(0, K)
    o_v = tl.arange(0, V)
    for j in range(n):
        pr = row0 + j * row_stride
        k = tl.load(pr + o_k)
        v = tl.load(pr + K + o_v)
        decay = tl.load(pr + K + V)
        beta = tl.load(pr + K + V + 1)
        h *= decay
        v = (v - tl.sum(h * k[None, :], 1)) * beta
        h += v[:, None] * k[None, :]
    return h


@triton.jit
def _gdn_decode_fused_kernel(
    qkvz,  # [tokens, 2*H*K + 2*HV*V] fp16: q, k, v (pre-conv), z
    stride_qkvz,
    ba,  # [tokens, 2*HV]: b, a (unused with BA_X)
    stride_ba,
    xh,  # BA_X: the layer input [tokens, HID], fp16
    stride_xh,
    w_ba,  # BA_X: in_proj_ba's weight [2*HV, HID] (b rows, then a rows)
    conv_state,  # [slots, L, DIM] token-major (vLLM's SD layout)
    stride_cs_slot,
    conv_w,  # [DIM, W] (W = 4)
    A_log,
    dt_bias,
    ssm,  # [slots, HV, V, K]
    stride_ssm_slot,
    state_idx,  # non-spec: [requests]; spec: [requests, T_MAX]
    stride_idx,
    cu_seqlens,  # spec: [requests + 1]
    num_accepted,  # spec: [requests]
    norm_w,  # [V]
    out,  # [tokens, HV*V]
    stride_out,
    ctr,  # [requests * H] int32, zero between launches
    ring,  # REPLAY: [T_MAX - 1, HV, RW] fp32, this layer's draft-token inputs (see gdn_spec_replay)
    scale,
    eps,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    L: tl.constexpr,  # conv state length (W - 1, plus the draft tokens with spec decode)
    LP: tl.constexpr,  # L rounded up to a power of 2
    T_MAX: tl.constexpr,  # spec: state_indices.shape[1]; non-spec: 1
    SPEC: tl.constexpr,
    SIGMOID_GATE: tl.constexpr,
    HID: tl.constexpr,
    TP: tl.constexpr,  # T_MAX rounded up to a power of 2
    BA_X: tl.constexpr,  # compute this head's b and a from xh (in_proj_ba folded in) instead of loading ba
    REPLAY: tl.constexpr = False,  # spec decode with one state slot: replay accepted drafts from the ring
    RW: tl.constexpr = 1,  # ring row width (K + V + 4: k, v, decay, beta, padding)
    CS_ALIGN: tl.constexpr = 1,  # guaranteed element alignment of conv_state.stride(0) (e.g. 8 for 16B fp16)
    SSM_ALIGN: tl.constexpr = 1,  # guaranteed element alignment of ssm.stride(0) (e.g. 4 for 16B fp32)
):
    # One program per (value head, request). The G = HV / H value heads of a key head share its q and k
    # channels: each reads their conv window, and the last of them to have read it (atomic counter, reset by
    # that program) writes the new q/k conv state. Value channels belong to one program.
    # Reconstruct full strides from alignment-divided integers so Triton preserves vector load alignment even
    # when HMA page padding makes stride % 16 != 0 (otherwise ssm loads scalarize and spill 976 B/thread!).
    stride_cs = stride_cs_slot.to(tl.int64) * CS_ALIGN
    stride_ssm = stride_ssm_slot.to(tl.int64) * SSM_ALIGN
    G: tl.constexpr = HV // H
    DIM: tl.constexpr = 2 * H * K + HV * V
    i_hv = tl.program_id(0)
    i_n = tl.program_id(1)
    i_h = i_hv // G

    o_k = tl.arange(0, K)
    o_v = tl.arange(0, V)
    ch_q = i_h * K + o_k
    ch_k = H * K + i_h * K + o_k
    ch_v = 2 * H * K + i_hv * V + o_v

    if SPEC:
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        S = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
        accepted = tl.load(num_accepted + i_n).to(tl.int64)
        conv_slot = tl.load(state_idx + i_n * stride_idx).to(tl.int64)
        has_src = (accepted > 0) & (accepted <= T_MAX)
        if REPLAY:
            # slot 0 holds the state after the previous window's first token; the accepted drafts after it are
            # replayed from the ring below
            src = tl.where(has_src, conv_slot, 0)
        else:
            src = tl.load(state_idx + i_n * stride_idx + accepted - 1, mask=has_src, other=0).to(tl.int64)
        off = accepted - 1
    else:
        bos = i_n.to(tl.int64)
        S = 1
        conv_slot = tl.load(state_idx + i_n).to(tl.int64)
        src = conv_slot
        off = 0
    if S <= 0:
        return
    # vLLM's conv kernel shortens the state window for requests with fewer tokens than T_MAX.
    Ln = L - (T_MAX - S)
    NOLD = Ln - S  # leading new-state entries that come from the old state

    # ---- conv1d state: read the old window, then rewrite it ----
    if conv_slot != 0:
        cs = conv_state + conv_slot * stride_cs
        cq0 = tl.load(cs + (off + 0) * DIM + ch_q)
        cq1 = tl.load(cs + (off + 1) * DIM + ch_q)
        cq2 = tl.load(cs + (off + 2) * DIM + ch_q)
        ck0 = tl.load(cs + (off + 0) * DIM + ch_k)
        ck1 = tl.load(cs + (off + 1) * DIM + ch_k)
        ck2 = tl.load(cs + (off + 2) * DIM + ch_k)
        cv0 = tl.load(cs + (off + 0) * DIM + ch_v)
        cv1 = tl.load(cs + (off + 1) * DIM + ch_v)
        cv2 = tl.load(cs + (off + 2) * DIM + ch_v)
        # new state: [old[off + 1 + i] for i < NOLD] + [x_0 .. x_{S-1}]
        o_l = tl.arange(0, LP)
        keep = o_l < NOLD
        is_x = (o_l >= NOLD) & (o_l < Ln)
        xrow = bos + o_l - NOLD
        old_v = tl.load(cs + (off + 1 + o_l)[:, None] * DIM + ch_v[None, :], mask=keep[:, None], other=0.0)
        x_v = tl.load(qkvz + xrow[:, None] * stride_qkvz + ch_v[None, :], mask=is_x[:, None], other=0.0)
        old_q = tl.load(cs + (off + 1 + o_l)[:, None] * DIM + ch_q[None, :], mask=keep[:, None], other=0.0)
        x_q = tl.load(qkvz + xrow[:, None] * stride_qkvz + ch_q[None, :], mask=is_x[:, None], other=0.0)
        old_k = tl.load(cs + (off + 1 + o_l)[:, None] * DIM + ch_k[None, :], mask=keep[:, None], other=0.0)
        x_k = tl.load(qkvz + xrow[:, None] * stride_qkvz + ch_k[None, :], mask=is_x[:, None], other=0.0)
        tl.debug_barrier()
        wr = (o_l < Ln)[:, None]
        tl.store(cs + o_l[:, None] * DIM + ch_v[None, :], tl.where(keep[:, None], old_v, x_v), mask=wr)
        if G > 1:
            # release: this program's q/k window loads are complete before the count
            last = tl.atomic_add(ctr + i_n * H + i_h, 1, sem="acq_rel") == G - 1
        else:
            last = True
        if last:
            tl.store(cs + o_l[:, None] * DIM + ch_q[None, :], tl.where(keep[:, None], old_q, x_q), mask=wr)
            tl.store(cs + o_l[:, None] * DIM + ch_k[None, :], tl.where(keep[:, None], old_k, x_k), mask=wr)
            if G > 1:
                tl.atomic_xchg(ctr + i_n * H + i_h, 0, sem="relaxed")
    else:
        cq0 = tl.zeros([K], dtype=qkvz.dtype.element_ty)
        cq1 = cq0
        cq2 = cq0
        ck0 = cq0
        ck1 = cq0
        ck2 = cq0
        cv0 = tl.zeros([V], dtype=qkvz.dtype.element_ty)
        cv1 = cv0
        cv2 = cv0

    wq0 = tl.load(conv_w + ch_q * 4 + 0)
    wq1 = tl.load(conv_w + ch_q * 4 + 1)
    wq2 = tl.load(conv_w + ch_q * 4 + 2)
    wq3 = tl.load(conv_w + ch_q * 4 + 3)
    wk0 = tl.load(conv_w + ch_k * 4 + 0)
    wk1 = tl.load(conv_w + ch_k * 4 + 1)
    wk2 = tl.load(conv_w + ch_k * 4 + 2)
    wk3 = tl.load(conv_w + ch_k * 4 + 3)
    wv0 = tl.load(conv_w + ch_v * 4 + 0)
    wv1 = tl.load(conv_w + ch_v * 4 + 1)
    wv2 = tl.load(conv_w + ch_v * 4 + 2)
    wv3 = tl.load(conv_w + ch_v * 4 + 3)

    # ---- recurrent state ----
    p_h = (i_hv * V + o_v)[:, None] * K + o_k[None, :]
    h = tl.load(ssm + src * stride_ssm + p_h, mask=src > 0, other=0.0).to(tl.float32)
    neg_A = -tl.exp(tl.load(A_log + i_hv).to(tl.float32))
    bias = tl.load(dt_bias + i_hv).to(tl.float32)
    nw = tl.load(norm_w + o_v).to(tl.float32)
    if BA_X:
        # in_proj_ba's two outputs for this head and all of the request's tokens at once (one load, one reduction
        # each, overlapping the state loads): fp32 dots rounded to fp16, as the GEMM's output is
        o_hid = tl.arange(0, HID)
        o_t = tl.arange(0, TP)
        xt = tl.load(xh + (bos + o_t)[:, None] * stride_xh + o_hid[None, :], mask=(o_t < S)[:, None], other=0.0)
        wb = tl.load(w_ba + i_hv * HID + o_hid)
        wa = tl.load(w_ba + (HV + i_hv) * HID + o_hid)
        b_all = tl.sum(xt.to(tl.float32) * wb.to(tl.float32)[None, :], 1).to(xh.dtype.element_ty).to(tl.float32)
        a_all = tl.sum(xt.to(tl.float32) * wa.to(tl.float32)[None, :], 1).to(xh.dtype.element_ty).to(tl.float32)
    if REPLAY:
        h = _replay_ring(h, ring + i_hv * RW, tl.where(src > 0, tl.minimum(tl.maximum(off, 0), T_MAX - 1), 0),
                         HV * RW, K, V, RW)
        tl.debug_barrier()  # every ring row is read before this window's rows overwrite it

    for t in range(S):
        row = bos + t
        p_x = qkvz + row * stride_qkvz
        xq = tl.load(p_x + ch_q)
        xk = tl.load(p_x + ch_k)
        xv = tl.load(p_x + ch_v)
        # conv (vLLM causal_conv1d_update: fp16 products, fp32 sum, SiLU, rounded to the activation dtype)
        aq = tl.zeros([K], dtype=tl.float32)
        aq += cq0 * wq0
        aq += cq1 * wq1
        aq += cq2 * wq2
        aq += xq * wq3
        ak = tl.zeros([K], dtype=tl.float32)
        ak += ck0 * wk0
        ak += ck1 * wk1
        ak += ck2 * wk2
        ak += xk * wk3
        av = tl.zeros([V], dtype=tl.float32)
        av += cv0 * wv0
        av += cv1 * wv1
        av += cv2 * wv2
        av += xv * wv3
        q = (aq / (1 + tl.exp(-aq))).to(qkvz.dtype.element_ty).to(tl.float32)
        k = (ak / (1 + tl.exp(-ak))).to(qkvz.dtype.element_ty).to(tl.float32)
        v = (av / (1 + tl.exp(-av))).to(qkvz.dtype.element_ty).to(tl.float32)
        cq0 = cq1
        cq1 = cq2
        cq2 = xq
        ck0 = ck1
        ck1 = ck2
        ck2 = xk
        cv0 = cv1
        cv1 = cv2
        cv2 = xv

        # gated delta rule (vLLM fused_gdn_decode_post_conv_mtp / packed decode)
        if BA_X:
            b_in = tl.sum(tl.where(o_t == t, b_all, 0.0))
            a_in = tl.sum(tl.where(o_t == t, a_all, 0.0))
        else:
            b_in = tl.load(ba + row * stride_ba + i_hv).to(tl.float32)
            a_in = tl.load(ba + row * stride_ba + HV + i_hv).to(tl.float32)
        xa = a_in + bias
        beta = tl.sigmoid(b_in)
        if SPEC:
            q = q * tl.rsqrt(tl.sum(q * q) + 1e-6) * scale
            k = k * tl.rsqrt(tl.sum(k * k) + 1e-6)
            decay = tl.exp(neg_A * tl.where(xa <= 20.0, tl.log(1 + tl.exp(xa)), xa))
        else:
            q = q / tl.sqrt(tl.sum(q * q) + 1e-6)
            k = k / tl.sqrt(tl.sum(k * k) + 1e-6)
            q = q * scale
            decay = tl.exp(neg_A * tl.where(xa <= 20.0, tl.log(1.0 + tl.exp(xa)), xa))
        if REPLAY:
            if t > 0:
                pr = ring + (t - 1) * HV * RW + i_hv * RW
                tl.store(pr + o_k, k)
                tl.store(pr + K + o_v, v)
                tl.store(pr + K + V, decay)
                tl.store(pr + K + V + 1, beta)
        h *= decay
        v = (v - tl.sum(h * k[None, :], 1)) * beta
        h += v[:, None] * k[None, :]
        o = tl.sum(h * q[None, :], 1).to(out.dtype.element_ty)
        if src <= 0:
            o = tl.zeros([V], dtype=out.dtype.element_ty)
        if REPLAY:
            if t == 0:
                tl.store(ssm + conv_slot * stride_ssm + p_h, h.to(ssm.dtype.element_ty), mask=src > 0)
        elif SPEC:
            dst = tl.load(state_idx + i_n * stride_idx + t).to(tl.int64)
            tl.store(ssm + dst * stride_ssm + p_h, h.to(ssm.dtype.element_ty), mask=(dst > 0) & (src > 0))

        # gated RMSNorm of this value head
        of = o.to(tl.float32)
        rstd = tl.rsqrt(tl.sum(of * of) / V + eps)
        y = of * rstd * nw
        z = tl.load(p_x + DIM + i_hv * V + o_v).to(tl.float32)
        if SIGMOID_GATE:
            y *= tl.sigmoid(z)
        else:
            y *= z * tl.sigmoid(z)
        tl.store(out + row * stride_out + i_hv * V + o_v, y.to(out.dtype.element_ty))

    if not SPEC:
        tl.store(ssm + src * stride_ssm + p_h, h.to(ssm.dtype.element_ty), mask=src > 0)


_CTR = {}


def _counters(device, n):
    """Zeroed int32 counters, one per (request, key head); kernels leave them zero. Allocated outside capture."""
    c = _CTR.get(device)
    if c is None or c.numel() < n:
        assert not torch.cuda.is_current_stream_capturing(), "gdn_decode_fused: counters must exist before capture"
        c = torch.zeros(max(n, 4096), dtype=torch.int32, device=device)
        _CTR[device] = c
    return c


def gdn_decode_fused(qkvz, ba, conv_state, conv_w, A_log, dt_bias, ssm, state_idx, norm_w, out, *, H, scale, eps,
                     sigmoid_gate=False, cu_seqlens=None, num_accepted=None, num_requests=None, x=None, w_ba=None,
                     ring=None):
    """qkvz [tokens, q k v z], ba [tokens, b a], conv_state [slots, L, DIM] (SD layout), conv_w [DIM, 4],
    ssm [slots, HV, V, K], state_idx [requests] (non-spec) or [requests, T_MAX] with cu_seqlens / num_accepted
    (spec decode); out [tokens, HV*V] receives the norm output (the out_proj input).
    With ba None, x [tokens, hidden] and w_ba [2*HV, hidden] (fp16, no bias): the kernel computes b and a itself.
    ring [T_MAX - 1, HV, K + V + 4] fp32 (spec decode only): one state slot per request; only state_idx[:, 0] is read
    and the window length comes from the conv state (see gdn_spec_replay)."""
    HV, V, K = ssm.shape[1:]
    spec = cu_seqlens is not None
    n = num_requests if num_requests is not None else state_idx.shape[0]
    L = conv_state.shape[1]
    replay = ring is not None
    T_MAX = (L - 2 if replay else state_idx.shape[1]) if spec else 1
    if replay:
        assert spec and n == 1 and ring.shape == (T_MAX - 1, HV, K + V + 4) and ring.dtype == torch.float32
    assert conv_w.shape[-1] == 4 and conv_w.stride(0) == 4 and conv_state.stride(2) == 1
    assert conv_state.stride(1) == qkvz.shape[1] - HV * V
    ba_x = ba is None
    if ba_x:
        hid = x.shape[1]
        assert x.stride(1) == 1 and w_ba.shape == (2 * HV, hid) and w_ba.is_contiguous() and hid & (hid - 1) == 0
        ba = x
    else:
        hid, x, w_ba = 1, ba, ba
    assert qkvz.stride(1) == 1 and ba.stride(1) == 1 and out.stride(1) == 1
    assert ssm.stride(3) == 1 and ssm.stride(2) == K and ssm.stride(1) == V * K
    assert qkvz.shape[1] == 2 * H * K + 2 * HV * V and HV % H == 0
    cs_s0 = conv_state.stride(0)
    ssm_s0 = ssm.stride(0)
    cs_align = 8 if cs_s0 % 8 == 0 else (4 if cs_s0 % 4 == 0 else 1)
    ssm_align = 4 if ssm_s0 % 4 == 0 else (2 if ssm_s0 % 2 == 0 else 1)
    ctr = _counters(qkvz.device, n * H)
    _gdn_decode_fused_kernel[(HV, n)](
        qkvz, qkvz.stride(0), ba, ba.stride(0), x, x.stride(0), w_ba,
        conv_state, cs_s0 // cs_align, conv_w, A_log, dt_bias,
        ssm, ssm_s0 // ssm_align, state_idx, state_idx.stride(0),
        cu_seqlens if spec else state_idx, num_accepted if spec else state_idx,
        norm_w, out, out.stride(0), ctr, ring if replay else ctr, scale, eps,
        H=H, HV=HV, K=K, V=V, L=L, LP=triton.next_power_of_2(L), T_MAX=T_MAX, SPEC=spec,
        SIGMOID_GATE=sigmoid_gate, HID=hid, TP=triton.next_power_of_2(T_MAX), BA_X=ba_x,
        REPLAY=replay, RW=K + V + 4 if replay else 1,
        CS_ALIGN=cs_align, SSM_ALIGN=ssm_align, num_warps=NUM_WARPS)
    return out


def _layer_ok(layer) -> bool:
    """Static requirements of the fused path, checked once per layer."""
    ok = getattr(layer, "_exl3_gdn_fuse_ok", None)
    if ok is None:
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
        w = layer.conv1d.weight
        ok = (
            not layer.gqa_interleaved_layout
            and layer.beta_scale == 1.0
            and layer.conv1d.bias is None
            and layer.activation in ("silu", "swish")
            and w.dim() == 3 and w.shape[2] == 4 and w.is_contiguous()
            and layer.head_k_dim == 128 and layer.head_v_dim == 128
            and layer.num_v_heads % layer.num_k_heads == 0 and layer.tp_size == 1
            and layer.norm.activation in ("silu", "swish", "sigmoid")
            and getattr(layer.norm, "norm_before_gate", False)
            and getattr(layer.norm, "bias", None) is None
            and not getattr(layer, "use_replayssm", False)
            and not is_conv_state_dim_first()
        )
        layer._exl3_gdn_fuse_ok = ok
        if not ok:
            logger.info("exl3rocm: %s: layer %s keeps vLLM's GDN decode path", ENV, layer.prefix)
    return ok


def _decode_plan(layer, num_tokens):
    """(state_idx, cu_seqlens, num_accepted, num_requests, num_actual_tokens) for a decode-only batch, or None."""
    from vllm.forward_context import get_forward_context
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
    md = get_forward_context().attn_metadata
    md = md.get(layer.prefix) if isinstance(md, dict) else None
    if not isinstance(md, GDNAttentionMetadata) or md.num_prefills != 0:
        return None
    n_act = md.num_actual_tokens
    if not 0 < n_act <= num_tokens:
        return None
    if md.spec_sequence_masks is None:
        if md.num_decodes <= 0 or md.non_spec_state_indices_tensor is None:
            return None
        return md.non_spec_state_indices_tensor[:n_act], None, None, n_act, n_act
    if md.num_decodes != 0 or md.num_spec_decodes <= 0 or md.spec_state_indices_tensor is None \
            or md.spec_query_start_loc is None or md.num_accepted_tokens is None:
        return None
    n = md.num_spec_decodes
    st = md.spec_state_indices_tensor[:n]
    if st.size(1) > 16:
        return None
    return st, md.spec_query_start_loc[:n + 1], md.num_accepted_tokens[:n], n, n_act


def _spec_decode_batch(layer) -> bool:
    from vllm.forward_context import get_forward_context
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
    md = get_forward_context().attn_metadata
    md = md.get(layer.prefix) if isinstance(md, dict) else None
    return isinstance(md, GDNAttentionMetadata) and md.num_spec_decodes > 0


def _ba_weight(layer):
    """in_proj_ba's weight when the fused kernel can compute it: unquantized fp16 [2*HV, hidden], no bias."""
    w = getattr(layer, "_exl3_gdn_ba_w", False)
    if w is False:
        w = None
        p = layer.in_proj_ba
        qm = type(getattr(p, "quant_method", None)).__name__
        pw = getattr(p, "weight", None)
        hid = pw.shape[1] if isinstance(pw, torch.Tensor) and pw.dim() == 2 else 0
        if (qm == "UnquantizedLinearMethod" and pw.dtype == torch.float16 and pw.is_contiguous()
                and pw.shape[0] == 2 * layer.num_v_heads and hid & (hid - 1) == 0 and hid <= 8192
                and getattr(p, "bias", None) is None):
            w = pw
        layer._exl3_gdn_ba_w = w
    return w


_logged = [False]


def _prune_gdn_prefill_spilling_configs() -> int:
    """Backport upstream #74616 (ce92dca8) for ROCm too: prune 2-warp spilling Triton autotune
    configs in FLA GDN prefill kernels (`chunk_delta_h`, `chunk_o`) so cold-cache autotuning
    never triggers permanent ROCr wave-scratch VRAM allocations."""
    if os.environ.get("EXL3_GDN_PRUNE_SPILL", "1") == "0":
        return 0
    pruned = 0
    try:
        from vllm.third_party.flash_linear_attention.ops import chunk_delta_h, chunk_o

        def _unwrap_autotuner(k):
            while k is not None and not hasattr(k, "configs") and hasattr(k, "fn"):
                k = k.fn
            return k

        k_h = _unwrap_autotuner(getattr(chunk_delta_h, "chunk_gated_delta_rule_fwd_kernel_h_blockdim64", None))
        if k_h is not None and hasattr(k_h, "configs"):
            before = len(k_h.configs)
            k_h.configs = [
                c for c in k_h.configs
                if not (c.num_warps == 2 and c.kwargs.get("BV") == 64)
            ]
            pruned += before - len(k_h.configs)

        k_o = _unwrap_autotuner(getattr(chunk_o, "chunk_fwd_kernel_o", None))
        if k_o is not None and hasattr(k_o, "configs"):
            before = len(k_o.configs)
            k_o.configs = [
                c for c in k_o.configs
                if not (c.num_warps == 2 and c.kwargs.get("BK") == 128 and c.kwargs.get("BV") == 128)
            ]
            pruned += before - len(k_o.configs)
        if pruned > 0:
            logger.info_once(
                "exl3rocm: EXL3_GDN_PRUNE_SPILL=1: pruned %d spilling 2-warp GDN prefill autotune configs",
                pruned,
            )
    except Exception as e:  # noqa: BLE001
        logger.debug("exl3rocm: GDN prefill spill prune skipped (%s)", e)
    return pruned


def install():
    _prune_gdn_prefill_spilling_configs()
    if os.environ.get(ENV, "1") == "0":
        return
    try:
        from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as qgdn
        from vllm.platforms import current_platform
    except Exception as e:  # pragma: no cover
        logger.info("exl3rocm: %s: QwenGatedDeltaNet not importable (%s)", ENV, e)
        return
    if not current_platform.is_rocm():
        return
    cls = qgdn.QwenGatedDeltaNetAttention
    if getattr(cls, "_exl3_gdn_decode_fuse", False):
        return
    orig_forward_cuda = cls.forward_cuda
    from . import gdn_spec_replay
    gdn_spec_replay.install()

    def forward_cuda(self, hidden_states, qkvz_input=None):
        plan = None
        if not torch.cuda.is_current_stream_capturing():
            _counters(hidden_states.device, 4096)  # before any capture
            if gdn_spec_replay.active():
                gdn_spec_replay.ring_for(self)
        if hidden_states.dtype == torch.float16 and self._ba_stream is None and _layer_ok(self):
            plan = _decode_plan(self, hidden_states.size(0))
        if plan is None:
            if gdn_spec_replay.active() and _spec_decode_batch(self):
                raise RuntimeError(f"{gdn_spec_replay.ENV}=1 needs the fused GDN decode path for verify windows, "
                                   f"which layer {self.prefix} cannot take; set {gdn_spec_replay.ENV}=0")
            return orig_forward_cuda(self, hidden_states, qkvz_input=qkvz_input)
        st, cu, acc, n_req, n_act = plan
        ring = gdn_spec_replay.ring_for(self) if cu is not None and gdn_spec_replay.active() else None
        num_tokens = hidden_states.size(0)
        mixed_qkvz, _ = self.in_proj_qkvz(hidden_states if qkvz_input is None else qkvz_input)
        mixed_qkvz = mixed_qkvz.view(num_tokens, -1)
        w_ba = _ba_weight(self) if os.environ.get(BA_ENV, "1") != "0" and hidden_states.stride(-1) == 1 else None
        if w_ba is None:
            ba, _ = self.in_proj_ba(hidden_states)
            ba = ba.view(num_tokens, -1)
        else:
            ba = None
        conv_w = self.conv1d.weight.view(self.conv1d.weight.size(0), self.conv1d.weight.size(2))
        core = torch.empty((num_tokens, self.num_v_heads * self.head_v_dim), dtype=hidden_states.dtype,
                           device=hidden_states.device)
        if n_act < num_tokens:
            core[n_act:].zero_()
        gdn_decode_fused(mixed_qkvz, ba, self.kv_cache[0], conv_w, self.A_log, self.dt_bias, self.kv_cache[1], st,
                         self.norm.weight, core, H=self.num_k_heads, scale=self.head_k_dim ** -0.5,
                         eps=self.norm.eps, sigmoid_gate=self.norm.activation == "sigmoid", cu_seqlens=cu,
                         num_accepted=acc, num_requests=n_req, x=hidden_states, w_ba=w_ba, ring=ring)
        if not _logged[0]:
            _logged[0] = True
            logger.info("exl3rocm: %s=1: GDN decode conv + recurrent + gated norm in one launch (%s=0 to disable)%s",
                        ENV, ENV, f", with in_proj_ba ({BA_ENV}=0 to disable)" if w_ba is not None else "")
        output, _ = self.out_proj(core)
        return output

    cls.forward_cuda = forward_cuda
    cls._exl3_gdn_decode_fuse = True
