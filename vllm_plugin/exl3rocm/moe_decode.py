"""EXL3_MOE_DECODE=1 (default): the whole Qwen4 MoE block in a short fixed kernel sequence at decode.

vLLM's MoE runner, for one token, runs the shared expert (gate/up GEMV, silu_mul, down GEMV), then its 2048->1
gate GEMM, a sigmoid and a multiply, the router GEMM, the top-k kernel, the routed experts (moe_ops: slot
indices, gate/up GEMV, silu_mul, down GEMV, weighted sum) and the final add: ~22 kernels, ~100 us per layer on
the 9070 XT, most of it per-kernel latency rather than bytes. For blocks of at most `Exl3Experts.chunk_tokens`
tokens this forward runs instead:

    router GEMM -> shared gate/up GEMV -> silu_mul -> shared down GEMV
    -> route (softmax, top-k, renormalize, slot indices; Triton)
    -> routed gate/up GEMV -> silu_mul -> routed down GEMV
    -> combine (weighted sum + sigmoid(x . shared_gate) * shared; Triton)

With fork patch 0009 (EXL3_MOE_SHARED_FUSED=1, default when the extension has it), a one-token step runs the
shared expert as extra slots of the routed expert launches: router GEMM -> route -> gate/up GEMV (routed and
shared) -> down GEMV (routed and shared, SiLU-mul in its prologue) -> combine. Every value is bitwise that of the
sequence above.

Same math as the runner's path (fp32 softmax/top-k, ties to the lower expert index; the shared gate's dot and
sigmoid in fp32 instead of an fp16 GEMM output). Used only when the block matches what it reproduces: EXL3
routed experts, an unfused shared expert with a sigmoid gate, softmax top-k with renormalization, no routed
scaling, one GPU, no EPLB or sequence parallelism. Anything else, and larger batches (prefill), take vLLM's path.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import torch

from vllm.logger import init_logger

logger = init_logger("vllm.exl3rocm")

ENV = "EXL3_MOE_DECODE"
SHARED_ENV = "EXL3_MOE_SHARED_FUSED"
DEDUP_SHARED_ENV = "EXL3_MOE_DEDUP_SHARED"
ROUTER_FUSE_ENV = "EXL3_MOE_ROUTER_FUSE"
ROUTER_FUSE = os.environ.get(ROUTER_FUSE_ENV, "1") != "0"

_sf_buffers: dict = {}
_router_scratch: dict = {}
_ROUTER_HIP_LOADED: dict[str, bool] = {}
_ROUTER_HIP_SRC = Path(__file__).resolve().parent / "csrc" / "moe_router" / "moe_router.hip"


def _router_build_dir() -> Path:
    h = hashlib.sha256()
    h.update(_ROUTER_HIP_SRC.read_bytes())
    h.update(torch.__version__.encode())
    root = Path(
        os.environ.get(
            "EXL3_MOE_ROUTER_HIP_BUILD",
            Path.home() / ".cache" / "exl3rocm" / "moe_router",
        )
    )
    return root / h.hexdigest()[:16]


def load_hip_router(verbose: bool = False) -> bool:
    """JIT-build (once per torch version) and load `torch.ops.exl3_moe_router.{fused_route,fused_route_dedup}`."""
    if "ok" in _ROUTER_HIP_LOADED:
        return _ROUTER_HIP_LOADED["ok"]
    _ROUTER_HIP_LOADED["ok"] = False
    if not torch.version.hip or not _ROUTER_HIP_SRC.is_file():
        return False
    try:
        out = _router_build_dir()
        lib = out / "exl3_moe_router.so"
        if not lib.exists():
            from torch.utils import cpp_extension

            src_dir = out / "src"
            src_dir.mkdir(parents=True, exist_ok=True)
            src_dst = src_dir / "moe_router.hip"
            src_text = _ROUTER_HIP_SRC.read_text()
            if not src_dst.exists() or src_dst.read_text() != src_text:
                src_dst.write_text(src_text)
            arch = os.environ.get("PYTORCH_ROCM_ARCH", "gfx1201")
            cpp_extension.load(
                name="exl3_moe_router",
                sources=[str(src_dst)],
                extra_cflags=["-O3", "-std=c++20"],
                extra_cuda_cflags=[
                    "-O3",
                    "-std=c++20",
                    f"--offload-arch={arch}",
                    "-fno-gpu-rdc",
                ],
                build_directory=str(out),
                with_cuda=True,
                is_python_module=False,
                is_standalone=False,
                keep_intermediates=False,
                verbose=verbose,
            )
            if not lib.exists():
                raise RuntimeError(f"moe_router: build produced no {lib}")
        else:
            torch.ops.load_library(str(lib))
        _ROUTER_HIP_LOADED["ok"] = (
            hasattr(torch.ops.exl3_moe_router, "fused_route")
            and hasattr(torch.ops.exl3_moe_router, "fused_route_dedup")
        )
        if _ROUTER_HIP_LOADED["ok"]:
            logger.info_once(
                "exl3rocm: %s=1: native gfx1201 HIP fused MoE router+softmax+top8+dedup kernel loaded",
                ROUTER_FUSE_ENV,
            )
    except Exception as e:
        logger.warning("exl3rocm: native HIP moe_router failed to load (%s); falling back to gate+Triton", e)
        _ROUTER_HIP_LOADED["ok"] = False
    return _ROUTER_HIP_LOADED["ok"]


def reserve_router_scratch(device) -> tuple[torch.Tensor, torch.Tensor]:
    """Shared ~64 KiB L2-hot scratch (part [4, 16, 256] fp32, ctr [1] int32)."""
    dev = torch.device(device)
    sc = _router_scratch.get(dev)
    if sc is None:
        assert not torch.cuda.is_current_stream_capturing(), "moe_router scratch must be allocated before capture"
        part = torch.empty((4, 16, 256), dtype=torch.float32, device=dev)
        ctr = torch.zeros((1,), dtype=torch.int32, device=dev)
        sc = _router_scratch[dev] = (part, ctr)
    return sc


def _plain_router_weight(runner, ex) -> torch.Tensor | None:
    if not (ROUTER_FUSE and ex.E == 256 and ex.H == 2048 and ex.top_k == 8):
        return None
    gate = getattr(runner, "gate", None)
    if gate is None or getattr(gate, "bias", None) is not None:
        return None
    w = getattr(gate, "weight", None)
    qm = getattr(gate, "quant_method", None)
    if (not isinstance(w, torch.Tensor) or not w.is_cuda or w.dtype != torch.float16
            or not w.is_contiguous() or tuple(w.shape) != (256, 2048)):
        return None
    if qm is not None and type(qm).__name__ != "UnquantizedLinearMethod":
        return None
    if not load_hip_router():
        return None
    reserve_router_scratch(w.device)
    return w

# EXL3_MOE_DEFER_COMBINE=1 (default): a decode MoE block returns its output buffer with the combine (weighted sum of
# the routed outputs + sigmoid(x . gate) * shared) not yet launched. Its consumer, the next hyper-connection
# combine_and_mix (hc_decode.py), runs the combine and the HC combine + RMSNorm in one kernel (moe_combine_hc_norm,
# bitwise the two kernels it replaces). Every other path that could read the buffer runs the deferred combine first
# (flush_pending): GatedResidual.combine, the fallbacks of combine_and_mix, the next MoE block.
DEFER_ENV = "EXL3_MOE_DEFER_COMBINE"
_pending: list = [None]  # (out, args, launch) of the one deferred combine
_consumer: list = [False]  # set by hc_decode.install(): GatedResidual consumes or flushes deferred combines
_ck = None


def _defer(out, args, launch):
    flush_pending()
    if not _consumer[0] or os.environ.get(DEFER_ENV, "1") == "0":
        launch()
        return out
    _pending[0] = (out, args, launch)
    return out


def flush_pending():
    """Launch a deferred combine, if any (its output buffer then holds the block output)."""
    p = _pending[0]
    if p is not None:
        _pending[0] = None
        p[2]()


def take_pending(t):
    """The deferred combine whose output buffer is `t` (removed from the queue), else None after flushing."""
    p = _pending[0]
    if p is None:
        return None
    if p[0].data_ptr() == t.data_ptr() and p[0].shape == t.shape and p[0].stride() == t.stride():
        _pending[0] = None
        return p
    flush_pending()
    return None


def _combine_hc_kernel():
    global _ck
    if _ck is None:
        import triton
        import triton.language as tl

        @triton.jit
        def moe_combine_hc_norm(d_ptr, w_ptr, o_ptr, sh_ptr, x_ptr, g_ptr, sh_stride, x_stride, o_stride,
                                res_ptr, inj_ptr, nw_ptr, out_ptr, y_ptr, stride_res, stride_inj, stride_out,
                                stride_y, HC_DIM: tl.constexpr, HC: tl.constexpr, K: tl.constexpr, HP: tl.constexpr,
                                W_SHARED: tl.constexpr, EPS: tl.constexpr, BLOCK_SIZE: tl.constexpr):
            # moe_ops.moe_combine_shared (block = fp16(sum_j w_j d_j + sigmoid(x . g) * shared)) followed by vLLM's
            # _hc_combine_norm_kernel (ops/hc.py) on that block, same arithmetic and rounding points; program
            # (row, stream) recomputes the block for its stream, stream 0 also stores it.
            HC_PAD: tl.constexpr = triton.next_power_of_2(HC)
            NUM_TILES: tl.constexpr = triton.cdiv(HC_DIM, BLOCK_SIZE)
            NUM_TILES_PAD: tl.constexpr = triton.next_power_of_2(NUM_TILES)
            row = tl.program_id(0).to(tl.int64)
            stream = tl.program_id(1)

            hs = tl.arange(0, HP)
            t = tl.program_id(0)  # int32 offsets as moe_combine_shared: the same load width and reduction order
            xv = tl.load(x_ptr + t * x_stride + hs, mask=hs < HC_DIM, other=0.0).to(tl.float32)
            gv = tl.load(g_ptr + hs, mask=hs < HC_DIM, other=0.0).to(tl.float32)
            gate = 1.0 / (1.0 + tl.exp(-tl.sum(xv * gv, 0)))

            offs_hc = tl.arange(0, HC_PAD)
            mask_hc = offs_hc < HC
            tile_ids = tl.arange(0, NUM_TILES_PAD)
            offs_inner = tile_ids[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
            mask_inner = offs_inner < HC_DIM
            offs = stream * HC_DIM + offs_inner
            w_offs = offs_inner if W_SHARED else offs

            res = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0)
            inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
            acc = gate * tl.load(sh_ptr + t * sh_stride + offs_inner, mask=mask_inner, other=0.0).to(tl.float32)
            # moe_combine_shared compiles to gate*shared, then one FMA per routed output in order, the last one
            # with its fp16 store as v_fma_mix{lo,hi}_f16 (one rounding from the exact a*b+c to fp16). Spelled
            # out here: on the 2-D tile the compiler would contract gate*shared into the first FMA instead, and
            # round the last sum to fp32 before fp16.
            for j in tl.static_range(K - 1):
                wj = tl.load(w_ptr + t * K + j).to(tl.float32)
                acc = tl.fma(wj, tl.load(d_ptr + (t * K + j) * HC_DIM + offs_inner, mask=mask_inner, other=0.0), acc)
            wl = tl.load(w_ptr + t * K + K - 1).to(tl.float32) + tl.zeros_like(acc)
            dl = tl.load(d_ptr + (t * K + K - 1) * HC_DIM + offs_inner, mask=mask_inner, other=0.0)
            bits = tl.inline_asm_elementwise("v_mov_b32 $0, 0\n v_fma_mixlo_f16 $0, $1, $2, $3", "=&v,v,v,v",
                                             [wl, dl, acc], dtype=tl.int32, is_pure=True, pack=1)
            block = (bits & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
            if stream == 0:
                tl.store(o_ptr + t * o_stride + offs_inner, block, mask=mask_inner)

            inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
            inj = tl.sum(tl.where(offs_hc == stream, inj, 0.0))
            out = (res.to(tl.float32) + block.to(tl.float32) * inj).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + row * stride_out + offs, out, mask=mask_inner)
            out = out.to(tl.float32)
            sum_sq = tl.sum(tl.sum(out * out, axis=1), axis=0)
            rrms = tl.rsqrt(sum_sq / HC_DIM + EPS)
            w = tl.load(nw_ptr + w_offs, mask_inner, other=0.0)
            y = out * rrms
            y += y * w.to(tl.float32)
            tl.store(y_ptr + row * stride_y + offs, y, mask_inner)

        _ck = moe_combine_hc_norm
    return _ck


def moe_combine_hc_norm(pend, residual, injection, norm_weight, eps, hc_count):
    """The deferred MoE combine `pend` (take_pending) + vLLM's hc_combine_norm: (new residual, normed input)."""
    o, a, _ = pend
    N, DIM = residual.shape
    H = DIM // hc_count
    assert H == a["H"] and N == a["T"] and residual.stride(1) == 1 and injection.stride(1) == 1
    assert norm_weight.is_contiguous() and norm_weight.numel() in (H, DIM)
    out = residual.new_empty(residual.shape)
    y = residual.new_empty(residual.shape)
    _combine_hc_kernel()[(N, hc_count)](
        a["d"], a["w"], o, a["sh"], a["x"], a["g"], a["sh"].stride(0), a["x"].stride(0), o.stride(0),
        residual, injection, norm_weight, out, y, residual.stride(0), injection.stride(0), out.stride(0),
        y.stride(0), HC_DIM=H, HC=hc_count, K=a["k"], HP=1 << (H - 1).bit_length(),
        W_SHARED=norm_weight.numel() == H, EPS=eps, BLOCK_SIZE=512, num_warps=4)
    return out, y


class _SharedFused:
    """One-token MoE block in 4 kernels besides the router GEMM (fork patch 0009): route, one gate/up launch for
    the routed and shared experts, one down launch for both with the SiLU-mul in its input stage, combine.
    Bitwise equal to the shared expert's own GEMVs + vLLM silu_and_mul followed by Exl3Experts.forward_decode."""

    @classmethod
    def make(cls, block, ex):
        """An instance when the block's shared expert fits the fused launches, else None (reason logged)."""
        if os.environ.get(SHARED_ENV, "1") == "0":
            return None
        from .ops import ext
        E = ext()
        reasons = []
        if not hasattr(E, "exl3_moe_shared_mgemv"):
            reasons.append("extension without fork patch 0009")
        se = block.shared_expert
        gu, dn = getattr(se, "gate_up_proj", None), getattr(se, "down_proj", None)
        H, I = ex.H, ex.I
        if getattr(gu, "exl3_mgemm_ptrs", None) is None or list(getattr(gu, "exl3_n", [])) != [I, I]:
            reasons.append("shared gate/up is not an EXL3 gate+up pair of the experts' width")
        elif list(getattr(dn, "exl3_n", [])) != [H] or dn.exl3_trellis_0.shape[0] * 16 != I:
            reasons.append("shared down is not one EXL3 matrix [I -> H]")
        elif not (gu.exl3_is_mcg and not gu.exl3_is_mul1 and dn.exl3_is_mcg and not dn.exl3_is_mul1):
            reasons.append("shared expert codebook is not mcg")
        if type(getattr(se, "act_fn", None)).__name__ != "SiluAndMul":
            reasons.append(f"shared activation {type(getattr(se, 'act_fn', None)).__name__} is not SiluAndMul")
        if not (ex.gu_fusable and ex.cb_gate == (True, False) and ex.cb_up == (True, False)
                and ex.cb_down == (True, False)):
            reasons.append("routed experts' gate/up not fused or codebook not mcg")
        if not reasons and not (E.exl3_moe_shared_mgemv_supported(H, I, ex.K_gate, gu.exl3_K[0], True, False)
                                and E.exl3_moe_shared_mgemv_supported(I, H, ex.K_down, dn.exl3_K[0], True, False)):
            reasons.append(f"bits routed {ex.K_gate}/{ex.K_down}, shared {gu.exl3_K[0]}/{dn.exl3_K[0]} not built")
        if reasons:
            logger.info("exl3rocm: %s: one-token MoE keeps the separate shared expert: %s", SHARED_ENV,
                        "; ".join(reasons))
            return None
        logger.info_once("exl3rocm: %s=1: one-token MoE runs the shared expert inside the routed expert launches "
                         "(fork patch 0009)", SHARED_ENV)
        return cls(ex, gu, dn, E)

    def __init__(self, ex, gu, dn, E):
        dev = dn.exl3_trellis_0.device
        self.E = E
        self.K_gu, self.K_d = gu.exl3_K[0], dn.exl3_K[0]
        self.gu_ptrs = tuple(gu.exl3_mgemm_ptrs)
        self.dn_ptrs = tuple(torch.tensor([getattr(dn, f"exl3_{t}_0").data_ptr()], dtype=torch.long, device=dev)
                             for t in ("trellis", "suh", "svh"))
        key = (dev, ex.H, ex.I)
        if key not in _sf_buffers:
            # shared by the blocks of a device (they run one after another on one stream); the counters are
            # left zero by every launch
            _sf_buffers[key] = (torch.empty((2, ex.I), dtype=torch.float16, device=dev),
                                torch.empty((1, ex.H), dtype=torch.float16, device=dev),
                                torch.zeros(4096, dtype=torch.int32, device=dev),
                                torch.empty((32, ex.I), dtype=torch.float16, device=dev),
                                torch.empty((16, ex.H), dtype=torch.float16, device=dev))
        self.sh_gu, self.sh_out, self.counters, self.sh_gu_mr, self.sh_out_mr = _sf_buffers[key]
        assert (2 + 2 * ex.top_k) * (ex.I // 128) <= 4096 and (1 + ex.top_k) * (ex.H // 128) <= 4096
        self.has_dedup_shared = (
            os.environ.get(DEDUP_SHARED_ENV, "1") != "0"
            and hasattr(E, "exl3_mgemv_dedup_shared")
            and hasattr(E, "exl3_mgemv_dedup_shared_supported")
            and E.exl3_mgemv_dedup_shared_supported(ex.H, ex.I, ex.K_gate, self.K_gu, True, False)
            and E.exl3_mgemv_dedup_shared_supported(ex.I, ex.H, ex.K_down, self.K_d, True, False)
        )
        # 16 with the segment kernel (fork patch 0013), else 8
        self.max_t = (int(E.exl3_mgemv_dedup_shared_max_t(ex.H, ex.I))
                      if hasattr(E, "exl3_mgemv_dedup_shared_max_t") else 8)
        if self.has_dedup_shared:
            logger.info_once("exl3rocm: %s=1: multi-token MoE (T=2..%d) fuses shared+routed dedup + Hadamards + SiLU",
                             DEDUP_SHARED_ENV, self.max_t)

    def can_mr(self, ex, T: int) -> bool:
        S = T * ex.top_k
        return (self.has_dedup_shared and 2 <= T <= self.max_t and ex._can_dedup(T, self.max_t)
                and (2 + 2 * S) * (ex.I // 128) <= self.counters.numel()
                and (1 + S) * (ex.H // 128) <= self.counters.numel())

    def forward_mr(self, ex, x, logits, gate_w, router_w=None):
        from .moe_ops import _triton_kernels, triton_cdiv
        T, H, I, k = x.shape[0], ex.H, ex.I, ex.top_k
        S = T * k
        if x.dtype != torch.float16:
            x = x.to(torch.float16)
        x = x.contiguous()
        ws = ex.ws
        w = ws.w[:T].view(T, k)
        u_exp, u_cnt = ws.u_exp[:S], ws.u_cnt[:S]
        u_slot = ws.u_slot[:S * T].view(S, T)
        tk = _triton_kernels()
        if router_w is not None:
            logger.info_once(
                "exl3rocm: %s=1: fused HIP WMMA MoE router+softmax+top8+dedup active",
                ROUTER_FUSE_ENV,
            )
            part, ctr = reserve_router_scratch(x.device)
            torch.ops.exl3_moe_router.fused_route_dedup(x, router_w, part, ctr, w, u_exp, u_cnt, u_slot)
        else:
            lg = logits if logits.is_contiguous() else logits.contiguous()
            s_pad = max(16, 1 << (S - 1).bit_length())
            tk[5][(1,)](lg, w, ws.idx, u_exp, u_cnt, u_slot,
                        T_CONST=T, E=ex.E, TOPK=k, S_PAD=s_pad, WRITE_IDX=False, num_warps=4)
        gu = ws.gu[:2 * S].view(2 * S, I)
        sh_gu = self.sh_gu_mr[:2 * T].view(2, T, I)
        ok = self.E.exl3_mgemv_dedup_shared(
            x, x, u_exp, u_cnt, u_slot,
            ex.ptr_gu[0], ex.ptr_gu[1], ex.ptr_gu[2],
            *self.gu_ptrs, gu, sh_gu, self.counters,
            T, k, ex.E, ex.K_gate, self.K_gu, True, False, False, 0.0)
        d = ws.d[:S].view(S, H)
        sh_out = self.sh_out_mr[:T]
        pd = ex.ptr["down"]
        ok = ok and self.E.exl3_mgemv_dedup_shared(
            gu, sh_gu, u_exp, u_cnt, u_slot,
            pd[0], pd[1], pd[2],
            *self.dn_ptrs, d, sh_out, self.counters,
            T, k, 0, ex.K_down, self.K_d, True, False, True, ex.act_limit)
        assert ok, "exl3rocm: fused dedup shared-expert MoE launch declined a checked shape"
        out = torch.empty((T, H), dtype=torch.float16, device=x.device)
        BLOCK = 256

        def launch():
            tk[3][(T, triton_cdiv(H, BLOCK))](
                d, w, out, sh_out, x, gate_w, H, out.stride(0), sh_out.stride(0), x.stride(0),
                K=k, BLOCK=BLOCK, HP=1 << (H - 1).bit_length())
        return _defer(out, dict(d=d, w=w, sh=sh_out, x=x, g=gate_w, k=k, T=T, H=H), launch)

    def __call__(self, ex, x, logits, gate_w, router_w=None):
        from .moe_ops import _triton_kernels, triton_cdiv
        H, I, k = ex.H, ex.I, ex.top_k
        S = k
        if x.dtype != torch.float16:
            x = x.to(torch.float16)
        x = x.contiguous()
        ws = ex.ws
        w = ws.w[:1].view(1, k)
        tk = _triton_kernels()
        if router_w is not None:
            logger.info_once(
                "exl3rocm: %s=1: fused HIP WMMA MoE router+softmax+top8+dedup active",
                ROUTER_FUSE_ENV,
            )
            part, ctr = reserve_router_scratch(x.device)
            torch.ops.exl3_moe_router.fused_route(x, router_w, part, ctr, w, ws.idx[0, :2 * S])
        else:
            lg = logits if logits.is_contiguous() else logits.contiguous()
            tk[2][(1,)](lg, w, ws.idx, S, E=ex.E, TOPK=k, DOUBLE=True)
        gu = ws.gu[:2 * S].view(2 * S, I)
        ok = self.E.exl3_moe_shared_mgemv(x, x, ws.idx[0, :2 * S], ex.ptr_gu[0], ex.ptr_gu[1], ex.ptr_gu[2],
                                          *self.gu_ptrs, gu, self.sh_gu, self.counters,
                                          ex.K_gate, self.K_gu, True, False, False, 0.0)
        d = ws.d[:S].view(S, H)
        pd = ex.ptr["down"]
        ok = ok and self.E.exl3_moe_shared_mgemv(gu, self.sh_gu, ws.idx[0, :S], pd[0], pd[1], pd[2],
                                                 *self.dn_ptrs, d, self.sh_out, self.counters,
                                                 ex.K_down, self.K_d, True, False, True, ex.act_limit)
        assert ok, "exl3rocm: fused shared-expert MoE launch declined a checked shape"
        out = torch.empty((1, H), dtype=torch.float16, device=x.device)
        BLOCK = 256
        sh_out = self.sh_out

        def launch():
            tk[3][(1, triton_cdiv(H, BLOCK))](
                d, w, out, sh_out, x, gate_w, H, out.stride(0), sh_out.stride(0), x.stride(0),
                K=k, BLOCK=BLOCK, HP=1 << (H - 1).bit_length())
        return _defer(out, dict(d=d, w=w, sh=sh_out, x=x, g=gate_w, k=k, T=1, H=H), launch)


def _eligible(block):
    """The block's Exl3Experts when the fast path reproduces this block's MoE, else None (reason logged once)."""
    runner = getattr(block, "experts", None)
    routed = getattr(runner, "routed_experts", None)
    ex = getattr(routed, "exl3_experts", None)
    reasons = []
    if ex is None:
        reasons.append("routed experts are not EXL3")
    se = getattr(block, "shared_expert", None)
    if se is None or getattr(se, "expert_gate", None) is None:
        reasons.append("no unfused shared expert with a gate")
    elif getattr(getattr(se.expert_gate, "weight", None), "shape", None) is None \
            or tuple(se.expert_gate.weight.shape) != (1, getattr(ex, "H", -1)):
        reasons.append("unexpected shared expert gate shape")
    router = getattr(runner, "router", None)
    if type(router).__name__ != "FusedTopKRouter" or getattr(router, "scoring_func", None) != "softmax" \
            or not getattr(router, "renormalize", False) or getattr(router, "eplb_state", None) is not None:
        reasons.append(f"router {type(router).__name__} is not softmax top-k with renormalization")
    elif ex is not None and getattr(router, "top_k", None) != ex.top_k:
        reasons.append("router top_k differs from the experts'")
    if getattr(runner, "routed_scaling_factor", 1.0) != 1.0:
        reasons.append("routed_scaling_factor != 1")
    if getattr(runner, "gate", None) is None:
        reasons.append("runner holds no gate")
    if getattr(block, "is_sequence_parallel", False) or getattr(block, "tp_size", 1) != 1 \
            or getattr(block, "ep_size", 1) != 1 or getattr(block, "enable_eplb", False):
        reasons.append("parallel MoE")
    if getattr(block, "replicate_shared_expert", False):
        reasons.append("replicated shared expert")
    if reasons:
        logger.info("exl3rocm: %s: MoE block uses vLLM's path: %s", ENV, "; ".join(reasons))
        return None
    logger.info_once("exl3rocm: %s=1: Qwen4 MoE blocks run the fused decode path (EXL3_MOE_DECODE=0 to disable)", ENV)
    return ex


def install():
    if os.environ.get(ENV, "1") == "0":
        return
    try:
        from vllm.models.qwen4_exp.amd import model as qmodel
    except Exception as e:  # pragma: no cover
        logger.info("exl3rocm: %s: Qwen4 model not importable (%s)", ENV, e)
        return
    cls = qmodel.Qwen4ExpSparseMoeBlock
    if getattr(cls, "_exl3_moe_decode", False):
        return
    orig = cls.forward

    def forward(self, hidden_states, already_sequence_parallel: bool = False):
        flush_pending()
        st = self.__dict__.get("_exl3_md")
        if st is None:
            ex = _eligible(self)
            sf = _SharedFused.make(self, ex) if ex is not None else None
            rw = _plain_router_weight(self.experts, ex) if (ex is not None and sf is not None) else None
            st = self.__dict__["_exl3_md"] = (ex, sf, rw)
        ex, sf, rw = st
        T = hidden_states.shape[0] if hidden_states.dim() == 2 else -1
        if ex is None or already_sequence_parallel or T < 1:
            return orig(self, hidden_states, already_sequence_parallel)
        wide = sf is not None and T > 1 and not ex.decode_ready(T) and sf.can_mr(ex, T)   # 9..16 tokens: forward_mr only
        if not (ex.decode_ready(T) or wide):
            return orig(self, hidden_states, already_sequence_parallel)
        x = hidden_states
        runner = self.experts
        if sf is not None:
            if T == 1:
                if rw is not None and x.dtype == torch.float16:
                    return sf(ex, x, None, self.shared_expert.expert_gate.weight, router_w=rw)
                logits, _ = runner.gate(x)
                return sf(ex, x, logits, self.shared_expert.expert_gate.weight)
            if sf.can_mr(ex, T):
                if rw is not None and x.dtype == torch.float16 and T <= 16:
                    return sf.forward_mr(ex, x, None, self.shared_expert.expert_gate.weight, router_w=rw)
                logits, _ = runner.gate(x)
                return sf.forward_mr(ex, x, logits, self.shared_expert.expert_gate.weight)
        logits, _ = runner.gate(x)
        se = self.shared_expert
        gu, _ = se.gate_up_proj(x)
        shared, _ = se.down_proj(se.act_fn(gu))
        return ex.forward_decode(x, logits, shared, se.expert_gate.weight)

    cls.forward = forward
    cls._exl3_moe_decode = True
