"""
EXL3 linear on ROCm as an opaque torch custom op, so torch.compile and vLLM graph
capture treat it as one node. Kernels come from the exllamav3 ROCm fork's extension
(`exllamav3_ext`, built against the serving image's torch).

One call computes one checkpoint tensor ("group"): y = had(had(x * suh) @ W_inner) * svh.
Routing mirrors the fork's validated gfx1201 serving path:
  rows == 1          -> exl3_gemm (split-K GEMV)
  rows  > 1          -> reconstruct fp16 W_inner + hgemm, with standalone Hadamards
(The fork forces multi-row calls through reconstruction on gfx1201; routing small M
to the 0011 WMMA GEMM is a separate, measured step.)
"""
from __future__ import annotations

import os
from typing import Optional

import torch

_ext = None
GEMM_MAX_ROWS = int(os.environ.get("EXL3_GEMM_MAX_ROWS", "1"))
# widest Qwen4 non-lm_head layer is 8192 (q_proj / in_proj_qkv / ple.kv_proj -> 32 MiB shared recon buffer
# instead of 68 MiB at 17408; lm_head slices at 8192 only on M > 16 calls like prompt_logprobs).
RECON_SLICE_N = int(os.environ.get("EXL3_RECON_SLICE_N", "8192"))
# and at most this many fp16 weights per slice: Muse Glimmer's down_proj (19968 x 6656) otherwise held a 253 MiB buffer.
# 19968 x 1664 = 63 MiB = 6656 x 4992 (4 slices of its gate / up / down); above every Qwen4 slice, which stays as it was.
RECON_MAX_ELEMS = int(os.environ.get("EXL3_RECON_MAX_ELEMS", str(19968 * 1664)))


def recon_slice_n(k: int) -> int:
    """Output columns rebuilt at once for a layer with k inputs (a multiple of 128)."""
    return min(RECON_SLICE_N, max(128, RECON_MAX_ELEMS // k // 128 * 128))
# rows 2..MR_MAX use the multi-row GEMV when the extension has it (patch 0002)
MR_MAX = int(os.environ.get("EXL3_MR_MAX", "16"))
# rows 2..ROWWISE_MAX the multi-row GEMV cannot take (it is mul1-only: mcg checkpoints such as
# Qwen4-35B-A3B) run the m=1 GEMV once per row instead of reconstructing the fp16 weight. MTP-1
# verify (M=2) otherwise reconstructed every projection and the 248k-row lm_head each step
# (41-49 tok/s vs ~80 without MTP). Each row is bitwise equal to the m=1 decode path.
ROWWISE_MAX = int(os.environ.get("EXL3_ROWWISE_MAX", "4"))


def _has_mr(E):
    return hasattr(E, "exl3_gemv_mr")


# rows 2..MRF_MAX use the fused multi-row GEMV (fork patch 0006 + streaming-LDS extension up to M=16: both
# Hadamards in the kernel, mcg or mul1, one launch per call; each row bitwise == the m=1 path).
# Extensions limited to M<=8 decline M>8 and fall through cleanly. EXL3_MR_FUSED=0 restores previous dispatch.
MRF_MAX = int(os.environ.get("EXL3_MRF_MAX", "16"))
_MRF_ON = os.environ.get("EXL3_MR_FUSED", "1") != "0"
# EXL3_TORCH_HGEMM=1 (default): use torch.mm (PyTorch's already-loaded hipBLASLt handle) instead of
# exllamav3_ext's hgemm_recon (which calls hipblasGemmEx + DevCtx::get_ws 16 MiB raw cudaMalloc, loading
# a second ~26 MiB rocBLAS context -> +42 MiB permanent non-torch VRAM for bitwise-identical output).
_TORCH_HGEMM = os.environ.get("EXL3_TORCH_HGEMM", "1") != "0"
_MRF_HETERO = os.environ.get("EXL3_MRF_HETERO", "1") != "0"
_mr_counters: dict = {}


# one-token modules of several matrices sharing K but not width (GDN in_proj_qkv + in_proj_z, attention q + k + v):
# one launch for all groups (fork patch 0010), each column bitwise as the per-group exl3_gemm. EXL3_GEMV_GROUPS=0
# restores one launch per group.
_GG_ON = os.environ.get("EXL3_GEMV_GROUPS", "1") != "0"
_gg_ok: dict = {}


def _gemv_groups_ok(E, k, widths, K, mcg, mul1):
    key = (k, tuple(widths), tuple(K), mcg, mul1)
    ok = _gg_ok.get(key)
    if ok is None:
        ok = _gg_ok[key] = (_GG_ON and hasattr(E, "exl3_gemv_groups") and len(set(K)) == 1
                            and E.exl3_gemv_groups_supported(k, list(widths), K[0], mcg, mul1))
    return ok


def _has_mrf(E):
    return _MRF_ON and hasattr(E, "exl3_gemv_mr_fused")


# rows MRW_MIN..16 use the WMMA multi-row GEMV (fork patch 0015, mcg only): one matrix instruction per trellis tile for
# all rows, input rotated once per call instead of once per block. 8 rows cost ~1.1x one row (fused GEMV: 2.4x at 3 bpw).
# Rows agree with the m=1 GEMV to fp16 rounding, not bitwise. EXL3_MRW=0 restores the fused GEMV.
MRW_MIN = int(os.environ.get("EXL3_MRW_MIN", "3"))
_MRW_ON = os.environ.get("EXL3_MRW", "1") != "0"
_MRW_FUSE_ON = os.environ.get("EXL3_MRW_FUSE", "1") != "0"
_mrw_scratch: dict = {}


def _get_mrw_scratch(device, numel: int) -> torch.Tensor:
    """Reuse one persistent rotated-input scratch tensor per device (grown outside CUDA graph capture)."""
    dev = torch.device(device)
    buf = _mrw_scratch.get(dev)
    if buf is None or buf.numel() < numel:
        if torch.cuda.is_current_stream_capturing():
            return torch.empty(numel, dtype=torch.float16, device=dev)
        # Round up to at least 256 KiB (131072 halves) so early small layers don't reallocate repeatedly
        alloc = max(numel, 131072)
        buf = torch.empty(alloc, dtype=torch.float16, device=dev)
        _mrw_scratch[dev] = buf
    return buf[:numel]


def _mrw(E, x2, trellis, y, suh, svh, K, mcg, mul1):
    """Run the WMMA multi-row GEMV for groups sharing K; False (nothing launched) when it does not apply."""
    M, k = x2.shape
    if not (_MRW_ON and MRW_MIN <= M <= 16 and mcg and hasattr(E, "exl3_gemv_mrw")):
        return False
    scratch = _get_mrw_scratch(x2.device, E.exl3_gemv_mrw_scratch(M, k, len(trellis)))
    return E.exl3_gemv_mrw(x2, trellis, y, suh, svh, K, mcg, mul1, reserve_mr_counters(x2.device), scratch)


def mrw_fused_ok(layer, m: int) -> bool:
    """Whether a single-group unpadded EXL3 linear can take patch 0017's fused silu_mul / gate_mul MRW path."""
    if not (_MRW_ON and _MRW_FUSE_ON and MRW_MIN <= m <= 16):
        return False
    ok = layer.__dict__.get("_exl3_mrw_fused_ok")
    if ok is None:
        E = ext()
        n = getattr(layer, "exl3_n", None)
        ok = layer.__dict__["_exl3_mrw_fused_ok"] = bool(
            n and len(n) == 1 and n[0] % 128 == 0
            and getattr(layer, "exl3_out_n", None) is None
            and getattr(layer, "bias", None) is None
            and getattr(layer, "exl3_is_mcg", False) and not getattr(layer, "exl3_is_mul1", False)
            and layer.exl3_trellis_0.shape[0] * 16 % 128 == 0
            and hasattr(E, "exl3_gemv_mrw_silu_mul") and hasattr(E, "exl3_gemv_mrw_gate_mul")
        )
    return ok


@torch.library.custom_op("exl3rocm::mrw_silu_mul", mutates_args=())
def _mrw_silu_mul_op(gate_up: torch.Tensor, trellis: torch.Tensor, suh: torch.Tensor, svh: torch.Tensor,
                     K: int, mcg: bool, mul1: bool) -> torch.Tensor:
    E = ext()
    M, k2 = gate_up.shape
    k = k2 // 2
    n = svh.shape[0]
    y = torch.empty((M, n), dtype=torch.float16, device=gate_up.device)
    scratch = _get_mrw_scratch(gate_up.device, E.exl3_gemv_mrw_scratch(M, k, 1))
    ok = E.exl3_gemv_mrw_silu_mul(gate_up, trellis, y, suh, svh, K, mcg, mul1,
                                  reserve_mr_counters(gate_up.device), scratch)
    assert ok, "exl3rocm: exl3_gemv_mrw_silu_mul declined a supported shape"
    return y


@_mrw_silu_mul_op.register_fake
def _(gate_up, trellis, suh, svh, K, mcg, mul1):
    return gate_up.new_empty((gate_up.shape[0], svh.shape[0]), dtype=torch.float16)


@torch.library.custom_op("exl3rocm::mrw_gate_mul", mutates_args=())
def _mrw_gate_mul_op(gate: torch.Tensor, x: torch.Tensor, trellis: torch.Tensor, suh: torch.Tensor,
                     svh: torch.Tensor, K: int, mcg: bool, mul1: bool) -> torch.Tensor:
    E = ext()
    M, k = x.shape
    n = svh.shape[0]
    y = torch.empty((M, n), dtype=torch.float16, device=x.device)
    scratch = _get_mrw_scratch(x.device, E.exl3_gemv_mrw_scratch(M, k, 1))
    ok = E.exl3_gemv_mrw_gate_mul(gate, x, trellis, y, suh, svh, K, mcg, mul1,
                                  reserve_mr_counters(x.device), scratch)
    assert ok, "exl3rocm: exl3_gemv_mrw_gate_mul declined a supported shape"
    return y


@_mrw_gate_mul_op.register_fake
def _(gate, x, trellis, suh, svh, K, mcg, mul1):
    return x.new_empty((x.shape[0], svh.shape[0]), dtype=torch.float16)


def mrw_silu_mul(gate_up: torch.Tensor, down_layer) -> torch.Tensor:
    """Fused silu(gate) * up + Hadamard rotation + down_proj WMMA GEMV (patch 0017)."""
    return torch.ops.exl3rocm.mrw_silu_mul(
        gate_up, down_layer.exl3_trellis_0, down_layer.exl3_suh_0, down_layer.exl3_svh_0,
        down_layer.exl3_K[0], down_layer.exl3_is_mcg, down_layer.exl3_is_mul1,
    )


def mrw_gate_mul(gate: torch.Tensor, attn_out: torch.Tensor, o_layer) -> torch.Tensor:
    """Fused sigmoid(gate) * attn_out + Hadamard rotation + o_proj WMMA GEMV (patch 0017)."""
    return torch.ops.exl3rocm.mrw_gate_mul(
        gate, attn_out, o_layer.exl3_trellis_0, o_layer.exl3_suh_0, o_layer.exl3_svh_0,
        o_layer.exl3_K[0], o_layer.exl3_is_mcg, o_layer.exl3_is_mul1,
    )


def _has_mrf_hetero(E):
    return _MRF_HETERO and bool(getattr(E, "EXL3_GEMV_MR_FUSED_HETERO", False))


def reserve_mr_counters(device):
    """Completion counters of the fused multi-row GEMV: allocated (zeroed) at load time, never during capture.
    4 groups x 4096 128-column groups covers every Qwen4 module (lm_head: 1,940)."""
    device = torch.device(device)
    if device not in _mr_counters:
        _mr_counters[device] = torch.zeros(4 * 4096, dtype=torch.int32, device=device)
    return _mr_counters[device]


# EXL3_DEBUG_MEM=N: log torch allocator stats every N embedding calls (eager steps only)
_DEBUG_MEM = int(os.environ.get("EXL3_DEBUG_MEM", "0"))
_DEBUG_MEM_STATE = {"n": 0}

# timing-only debug switch: quantized linears return zeros without running kernels
_DEBUG_SKIP = os.environ.get("EXL3_DEBUG_SKIP_LINEAR") == "1"


def ext():
    global _ext
    if _ext is None:
        import exllamav3_ext  # noqa: F401  (standalone torch extension module)
        _ext = exllamav3_ext
    return _ext


_wbuf: dict = {}


def reserve_weight_buffer(device, numel):
    """Grow the shared reconstruction buffer at load time, so graph capture never allocates it."""
    device = torch.device(device)
    buf = _wbuf.get(device)
    if buf is None or buf.numel() < numel:
        _wbuf[device] = torch.empty(numel, dtype=torch.float16, device=device)


def _weight_buffer(device, numel):
    reserve_weight_buffer(device, numel)
    return _wbuf[torch.device(device)][:numel]


def _recon_mm(E, xh, trellis, n, n0, n1, out, K, mcg, mul1):
    """out = xh @ W[:, n0:n1], the weight slice rebuilt in the shared buffer."""
    k = xh.shape[-1]
    w = _weight_buffer(xh.device, k * (n1 - n0)).view(k, n1 - n0)
    if n0 == 0 and n1 == n:
        E.reconstruct(w, trellis, K, mcg, mul1)
    else:
        E.reconstruct_slice(w, trellis, K, mcg, mul1, n0)
    if _TORCH_HGEMM:
        torch.mm(xh, w, out=out)
    else:
        E.hgemm_recon(xh, w, out)


def _recon_linear(E, x2, trellis, y, suh, svh, K, mcg, mul1, inplace=False):
    """Many rows (prefill): rebuild the fp16 weight slice by slice, then torch.mm. y: contiguous [M, n].
    inplace: x2 may be overwritten (its rotation then needs no second buffer)."""
    k, n = x2.shape[-1], svh.shape[0]
    xh = x2 if inplace else torch.empty_like(x2)
    E.had_r_128(x2, xh, suh, None, 1.0)
    step = recon_slice_n(k)
    for n0 in range(0, n, step):
        n1 = min(n0 + step, n)
        _recon_mm(E, xh, trellis, n, n0, n1, y if n1 - n0 == n else y[:, n0:n1], K, mcg, mul1)
    E.had_r_128(y, y, None, svh, 1.0)


def swiglu_prefill(x2, gate_up, down):
    """down(silu(gate(x)) * up(x)) for many rows without ever holding gate and up whole: they are computed one column
    slice at a time into the activation, which down then rotates in place. Each weight is still rebuilt once.
    gate_up, down: Exl3LinearMethod layers. x2: contiguous fp16 [M > 16, k]."""
    E = ext()
    mcg, mul1 = gate_up.exl3_is_mcg, gate_up.exl3_is_mul1
    M, k = x2.shape
    n = gate_up.exl3_n[0]
    act = torch.empty((M, n), dtype=torch.float16, device=x2.device)
    xg, xu = torch.empty_like(x2), torch.empty_like(x2)
    E.had_r_128(x2, xg, gate_up.exl3_suh_0, None, 1.0)
    E.had_r_128(x2, xu, gate_up.exl3_suh_1, None, 1.0)
    step = recon_slice_n(k)
    for n0 in range(0, n, step):
        n1 = min(n0 + step, n)
        halves = []
        for xh, tr, sv, K in ((xg, gate_up.exl3_trellis_0, gate_up.exl3_svh_0, gate_up.exl3_K[0]),
                              (xu, gate_up.exl3_trellis_1, gate_up.exl3_svh_1, gate_up.exl3_K[1])):
            o = torch.empty((M, n1 - n0), dtype=torch.float16, device=x2.device)
            _recon_mm(E, xh, tr, n, n0, n1, o, K, mcg, mul1)
            E.had_r_128(o, o, None, sv[n0:n1], 1.0)
            halves.append(o)
        torch.mul(torch.nn.functional.silu(halves[0], inplace=True), halves[1], out=act[:, n0:n1])
        del halves, o
    del xg, xu
    y = torch.empty((M, down.exl3_n[0]), dtype=torch.float16, device=x2.device)
    _recon_linear(E, act, down.exl3_trellis_0, y, down.exl3_suh_0, down.exl3_svh_0, down.exl3_K[0],
                  down.exl3_is_mcg, down.exl3_is_mul1, inplace=True)
    return y


@torch.library.custom_op("exl3rocm::linear", mutates_args=())
def exl3_linear(x: torch.Tensor, trellis: torch.Tensor, suh: torch.Tensor, svh: torch.Tensor,
                K: int, mcg: bool, mul1: bool) -> torch.Tensor:
    E = ext()
    k = x.shape[-1]
    n = svh.shape[0]
    x2 = x.reshape(-1, k)
    if x2.dtype != torch.float16:
        x2 = x2.to(torch.float16)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M = x2.shape[0]
    y = torch.empty((M, n), dtype=torch.float16, device=x.device)
    if M == 0:
        return y.view(*x.shape[:-1], n)
    if M <= GEMM_MAX_ROWS:
        xh = torch.empty_like(x2)
        E.exl3_gemm(x2, trellis, y, suh, xh, svh, -1, mcg, mul1, 0)
    elif _mrw(E, x2, [trellis], y, [suh], [svh], K, mcg, mul1):
        pass
    elif M <= MRF_MAX and _has_mrf(E) and E.exl3_gemv_mr_fused(x2, [trellis], y, [suh], [svh], K, mcg, mul1, 1,
                                                                reserve_mr_counters(x.device)):
        pass  # launched (returns False, launching nothing, for shapes it does not take)
    elif M <= MR_MAX and _has_mr(E) and E.exl3_gemv_mr_supported(M, k, n, K, mcg, mul1):
        # decode-once multi-row GEMV: each row bitwise == the m=1 GEMV (spec-decode verify)
        E.exl3_gemv_mr(x2, trellis, y, suh, torch.empty_like(x2), svh, K, mcg, mul1)
    elif M <= ROWWISE_MAX:
        xh = torch.empty_like(x2)
        for r in range(M):
            E.exl3_gemm(x2[r:r + 1], trellis, y[r:r + 1], suh, xh[r:r + 1], svh, -1, mcg, mul1, 0)
    else:
        _recon_linear(E, x2, trellis, y, suh, svh, K, mcg, mul1)
    return y.view(*x.shape[:-1], n)


@exl3_linear.register_fake
def _(x, trellis, suh, svh, K, mcg, mul1):
    return x.new_empty((*x.shape[:-1], svh.shape[0]), dtype=torch.float16)


@torch.library.custom_op("exl3rocm::linear_groups", mutates_args=())
def exl3_linear_groups(x: torch.Tensor, trellis: list[torch.Tensor], suh: list[torch.Tensor],
                       svh: list[torch.Tensor], K: list[int], mcg: bool, mul1: bool,
                       ptrs_trellis: Optional[torch.Tensor] = None, ptrs_suh: Optional[torch.Tensor] = None,
                       ptrs_svh: Optional[torch.Tensor] = None) -> torch.Tensor:
    """A fused vLLM module made of several checkpoint tensors (e.g. in_proj_qkv + in_proj_z),
    each with its own K / suh / svh. The concatenation happens inside this opaque op on
    purpose: an Inductor-traced torch.cat of per-group outputs, fused with a later slice of
    the concatenated tensor, read the slice's source buffer with the concatenated row stride
    and ran off its end (GPU page fault, experiments/0017).

    ptrs_* = int64 device tensors of per-group data pointers, given when all groups
    share K and width (gate/up): at M=1 one grouped exl3_mgemm computes every group, and
    its (groups, 1, n) output is already the concatenated (1, groups*n) row."""
    k = x.shape[-1]
    widths = [s.shape[0] for s in svh]
    if _DEBUG_SKIP:
        return torch.zeros((*x.shape[:-1], sum(widths)), dtype=torch.float16, device=x.device)
    x2 = x.reshape(-1, k)
    if x2.dtype != torch.float16:
        x2 = x2.to(torch.float16)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    M = x2.shape[0]
    if len(trellis) == 1:
        return exl3_linear(x, trellis[0], suh[0], svh[0], K[0], mcg, mul1)
    E = ext()
    ng = len(trellis)
    if M == 1 and ptrs_trellis is not None:
        y = torch.empty((ng, 1, widths[0]), dtype=torch.float16, device=x.device)
        xh = torch.empty((ng, 1, k), dtype=torch.float16, device=x.device)
        E.exl3_mgemm(x2.view(1, 1, k), ptrs_trellis, y, ptrs_suh, xh, ptrs_svh,
                     None, None, K[0], -1, mcg, mul1, -1, -1, 0, 1, None, None)
        return y.view(*x.shape[:-1], ng * widths[0])
    y = torch.empty((M, sum(widths)), dtype=torch.float16, device=x.device)
    if M == 1 and _gemv_groups_ok(E, k, widths, K, mcg, mul1):
        E.exl3_gemv_groups(x2, list(trellis), list(suh), list(svh), y, K[0], mcg, mul1, reserve_mr_counters(x.device))
        return y.view(*x.shape[:-1], sum(widths))
    if M == 1:
        # a column slice of a single row is contiguous: write each group in place
        xh = torch.empty_like(x2)
        n0 = 0
        for t, su, sv, w in zip(trellis, suh, svh, widths):
            E.exl3_gemm(x2, t, y[:, n0:n0 + w], su, xh, sv, -1, mcg, mul1, 0)
            n0 += w
        return y.view(*x.shape[:-1], n0)
    if M <= MRF_MAX and _has_mrf(E) and all(E.exl3_gemv_mr_fused_supported(M, k, w, kk, mcg, mul1)
                                             for w, kk in zip(widths, K)):
        # fused multi-row GEMV: homogeneous groups match the m=1 path's split-K wave counts; when the
        # extension supports heterogeneous widths (flat-block dispatch), also merge unequal widths sharing K
        # (in_proj_qkv + in_proj_z, QSA q+k+v, lm_head column groups) into a single launch.
        bszm = ng if ptrs_trellis is not None else 1
        counters = reserve_mr_counters(x.device)
        hetero = _has_mrf_hetero(E)
        i, n0 = 0, 0
        while i < ng:
            j = i + 1
            while j < ng and j - i < 4 and K[j] == K[i] and (hetero or widths[j] == widths[i]):
                j += 1
            ok = (_mrw(E, x2, list(trellis[i:j]), y[:, n0:], list(suh[i:j]), list(svh[i:j]), K[i], mcg, mul1)
                  or E.exl3_gemv_mr_fused(x2, list(trellis[i:j]), y[:, n0:], list(suh[i:j]), list(svh[i:j]), K[i],
                                          mcg, mul1, bszm, counters))
            assert ok, "exl3rocm: fused multi-row GEMV declined a supported shape"
            n0 += sum(widths[i:j])
            i = j
        return y.view(*x.shape[:-1], n0)
    if M <= MR_MAX and _has_mr(E) and all(E.exl3_gemv_mr_supported(M, k, w, kk, mcg, mul1)
                                           for w, kk in zip(widths, K)):
        # multi-row GEMV writes each group straight into its (row-strided) column slice; runs of
        # consecutive groups with equal (K, width) share one grouped launch (gate/up, k/v). The
        # split-K wave count follows the module's m=1 path so rows stay bitwise equal to it:
        # grouped mgemm (bszm = group count) when ptrs are given, single-matrix GEMVs otherwise.
        grouped = hasattr(E, "exl3_gemv_mr_grouped")
        bszm = ng if ptrs_trellis is not None else 1
        xh = torch.empty((min(ng, 4), M, k), dtype=torch.float16, device=x.device)
        i, n0 = 0, 0
        while i < ng:
            j = i + 1
            while grouped and j < ng and j - i < 4 and K[j] == K[i] and widths[j] == widths[i]:
                j += 1
            if j - i > 1:
                E.exl3_gemv_mr_grouped(x2, list(trellis[i:j]), y[:, n0:], list(suh[i:j]), xh,
                                       list(svh[i:j]), K[i], mcg, mul1, bszm)
            else:
                E.exl3_gemv_mr(x2, trellis[i], y[:, n0:n0 + widths[i]], suh[i], xh[0], svh[i], K[i], mcg, mul1)
            n0 += sum(widths[i:j])
            i = j
        return y.view(*x.shape[:-1], n0)
    if M <= ROWWISE_MAX:  # see ROWWISE_MAX: the m=1 path (grouped mgemm or per-group GEMV) per row
        for r in range(M):
            y[r:r + 1].copy_(exl3_linear_groups(x2[r:r + 1], trellis, suh, svh, K, mcg, mul1,
                                                ptrs_trellis, ptrs_suh, ptrs_svh).view(1, -1))
        return y.view(*x.shape[:-1], sum(widths))
    n0 = 0
    for t, su, sv, kk, w in zip(trellis, suh, svh, K, widths):
        y[:, n0:n0 + w].copy_(exl3_linear(x2, t, su, sv, kk, mcg, mul1))
        n0 += w
    return y.view(*x.shape[:-1], n0)


@exl3_linear_groups.register_fake
def _(x, trellis, suh, svh, K, mcg, mul1, ptrs_trellis=None, ptrs_suh=None, ptrs_svh=None):
    return x.new_empty((*x.shape[:-1], sum(s.shape[0] for s in svh)), dtype=torch.float16)


def linear_groups_of(layers, x: torch.Tensor) -> torch.Tensor:
    """Several Exl3LinearMethod layers applied to one input, outputs concatenated: one launch per 4 groups."""
    ls = [(m, i) for m in layers for i in range(len(m.exl3_n))]
    return torch.ops.exl3rocm.linear_groups(
        x, [getattr(m, f"exl3_trellis_{i}") for m, i in ls], [getattr(m, f"exl3_suh_{i}") for m, i in ls],
        [getattr(m, f"exl3_svh_{i}") for m, i in ls], [m.exl3_K[i] for m, i in ls],
        layers[0].exl3_is_mcg, layers[0].exl3_is_mul1)


@torch.library.custom_op("exl3rocm::fp8_embedding", mutates_args=())
def fp8_embedding(weight: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Row gather from a float8_e4m3fn table, cast to fp16. Opaque on purpose: Inductor
    lowered the inline view/index/cast by materializing a full 1.19 GiB copy of the table
    (OOM when the MTP drafter compiled; experiments/0019)."""
    if _DEBUG_MEM:
        _DEBUG_MEM_STATE["n"] += 1
        if _DEBUG_MEM_STATE["n"] % _DEBUG_MEM == 0 and not torch.cuda.is_current_stream_capturing():
            import sys
            print(f"[exl3mem] step {_DEBUG_MEM_STATE['n']} tokens {ids.numel()} alloc "
                  f"{torch.cuda.memory_allocated() >> 20} MiB reserved {torch.cuda.memory_reserved() >> 20} MiB "
                  f"max_alloc {torch.cuda.max_memory_allocated() >> 20} MiB", file=sys.stderr, flush=True)
    flat = ids.reshape(-1)
    rows = weight.view(torch.uint8).index_select(0, flat)
    return rows.view(torch.float8_e4m3fn).to(torch.float16).view(*ids.shape, weight.shape[1])


@fp8_embedding.register_fake
def _(weight, ids):
    return weight.new_empty((*ids.shape, weight.shape[1]), dtype=torch.float16)
