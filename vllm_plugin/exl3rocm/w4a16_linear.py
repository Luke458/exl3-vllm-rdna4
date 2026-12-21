"""W4A16 group-64 asymmetric INT4 linear kernel (native gfx1201 HIP WMMA) for dense draft models (DFlash2).

Storage format per [N, K] weight (N % 16 == 0, K % 64 == 0; 4.5 bpw total):
  - ``wq``: uint8 [N, K // 2] contiguous; each 4-byte word packs 8 uint4 values [q0..q7]:
        byte[i] = q[i] | (q[i + 4] << 4)  for i in 0..3
  - ``sz``: fp16  [N, K // 64, 2] contiguous; per-group (scale, min) so w = q * scale + min.

Used by ``dflash.py`` (``EXL3_DFLASH_INT4=1``) to compress DFlash2's dense linears from
521 MiB fp16 / 265 MiB INT8 down to ~147–172 MiB (-93 to -118 MiB extra VRAM headroom on 16 GB cards)
while accelerating M=1..16 drafter GEMMs on gfx1201 via native `v_wmma_f32_16x16x16_f16`.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

from vllm.logger import init_logger

logger = init_logger("vllm.exl3rocm")

GROUP_SIZE = 64

_HIP_LOADED: dict[str, bool] = {}
_HIP_SRC = Path(__file__).resolve().parent / "csrc" / "w4a16" / "w4a16_g64.hip"
_splitk_ws: dict[torch.device, torch.Tensor] = {}
_splitk_ctr: dict[torch.device, torch.Tensor] = {}
_dequant_ws: dict[torch.device, torch.Tensor] = {}
_DEQUANT_WS_ELEMS = 2 * 1024 * 1024  # 4 MiB fp16 shared prefill/profiling dequant scratch


def _hip_build_dir() -> Path:
    h = hashlib.sha256()
    h.update(_HIP_SRC.read_bytes())
    h.update(torch.__version__.encode())
    root = Path(
        os.environ.get(
            "EXL3_W4A16_HIP_BUILD",
            Path.home() / ".cache" / "exl3rocm" / "w4a16_g64",
        )
    )
    return root / h.hexdigest()[:16]


def load_hip_w4a16(verbose: bool = False) -> bool:
    """JIT-build (once per torch version) and load `torch.ops.exl3_w4a16.g64_linear`."""
    if "ok" in _HIP_LOADED:
        return _HIP_LOADED["ok"]
    _HIP_LOADED["ok"] = False
    if not torch.version.hip or not _HIP_SRC.is_file():
        return False
    try:
        out = _hip_build_dir()
        lib = out / "exl3_w4a16_g64.so"
        if not lib.exists():
            from torch.utils import cpp_extension

            src_dir = out / "src"
            src_dir.mkdir(parents=True, exist_ok=True)
            src_dst = src_dir / "w4a16_g64.hip"
            src_text = _HIP_SRC.read_text()
            if not src_dst.exists() or src_dst.read_text() != src_text:
                src_dst.write_text(src_text)
            arch = os.environ.get("PYTORCH_ROCM_ARCH", "gfx1201")
            cpp_extension.load(
                name="exl3_w4a16_g64",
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
                raise RuntimeError(f"w4a16_g64: build produced no {lib}")
        else:
            torch.ops.load_library(str(lib))
        _HIP_LOADED["ok"] = hasattr(torch.ops.exl3_w4a16, "g64_linear")
        if _HIP_LOADED["ok"]:
            logger.info_once("exl3rocm: native gfx1201 HIP W4A16 g64 WMMA kernel loaded")
    except Exception as e:
        logger.warning("exl3rocm: native HIP w4a16_g64 failed to load (%s)", e)
        _HIP_LOADED["ok"] = False
    return _HIP_LOADED["ok"]


def reserve_splitk_ws(device: torch.device | str, numel: int = 4 * 16 * 512, max_tiles: int = 1024) -> tuple[torch.Tensor, torch.Tensor]:
    """Shared tiny L2-hot Split-K workspace (~128 KiB) + self-resetting counters (call before capture)."""
    dev = torch.device(device)
    buf = _splitk_ws.get(dev)
    if buf is None or buf.numel() < numel:
        assert not torch.cuda.is_current_stream_capturing(), "w4a16 Split-K ws must be reserved before capture"
        _splitk_ws[dev] = torch.empty(numel, dtype=torch.float32, device=dev)
    ctr = _splitk_ctr.get(dev)
    if ctr is None or ctr.numel() < max_tiles:
        assert not torch.cuda.is_current_stream_capturing(), "w4a16 Split-K ctr must be reserved before capture"
        _splitk_ctr[dev] = torch.zeros(max_tiles, dtype=torch.int32, device=dev)
    return _splitk_ws[dev], _splitk_ctr[dev]


def reserve_dequant_ws(device: torch.device | str) -> torch.Tensor:
    """Shared 4 MiB fp16 scratch for M > 16 chunked dequant (avoids transient caching-allocator spikes)."""
    dev = torch.device(device)
    buf = _dequant_ws.get(dev)
    if buf is None:
        buf = _dequant_ws[dev] = torch.empty(_DEQUANT_WS_ELEMS, dtype=torch.float16, device=dev)
    return buf


def quantize_w4a16_g64(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Asymmetric group-64 uint4 quantization of [N, K] weight -> (wq uint8 [N, K//2], sz fp16 [N, K//64, 2]).
    Processes rows in small <=2 MiB fp32 chunks to avoid load-time caching-allocator spikes."""
    n, k = w.shape
    if n % 16 != 0 or k % GROUP_SIZE != 0:
        raise ValueError(f"w4a16_g64 requires N % 16 == 0 and K % {GROUP_SIZE} == 0, got {(n, k)}")
    packed = torch.empty((n, k // 2), dtype=torch.uint8, device=w.device)
    sz = torch.empty((n, k // GROUP_SIZE, 2), dtype=torch.float16, device=w.device)
    chunk_n = min(n, max(64, (2 * 1024 * 1024) // (k * 4)))
    for n0 in range(0, n, chunk_n):
        n1 = min(n0 + chunk_n, n)
        wf = w[n0:n1].float().reshape(n1 - n0, k // GROUP_SIZE, GROUP_SIZE)
        mn_h = wf.amin(dim=2).to(torch.float16)
        mx = wf.amax(dim=2)
        sc_h = ((mx - mn_h.float()) / 15.0).clamp_min(1e-8).to(torch.float16)
        wf.sub_(mn_h.float().unsqueeze(2)).div_(sc_h.float().unsqueeze(2).clamp_min(1e-8))
        q = wf.round_().clamp_(0, 15).to(torch.uint8).reshape(n1 - n0, k // 8, 8)
        packed[n0:n1] = (q[:, :, :4] | (q[:, :, 4:] << 4)).reshape(n1 - n0, k // 2)
        sz[n0:n1, :, 0] = sc_h
        sz[n0:n1, :, 1] = mn_h
    return packed, sz


def dequantize_w4a16_g64(wq: torch.Tensor, sz: torch.Tensor) -> torch.Tensor:
    """Dequantize (wq uint8 [N, K//2], sz fp16 [N, K//64, 2]) -> fp16 [N, K]."""
    n, half_k = wq.shape
    k = half_k * 2
    if wq.is_cuda and load_hip_w4a16() and hasattr(torch.ops.exl3_w4a16, "g64_dequant"):
        out = torch.empty((n, k), dtype=torch.float16, device=wq.device)
        torch.ops.exl3_w4a16.g64_dequant(wq.contiguous(), sz.contiguous(), out)
        return out
    p = wq.reshape(n, k // 8, 4)
    lo = (p & 0x0F).to(torch.float16)
    hi = ((p >> 4) & 0x0F).to(torch.float16)
    q = torch.cat((lo, hi), dim=-1).reshape(n, k // GROUP_SIZE, GROUP_SIZE)
    sc = sz[:, :, 0:1]
    mn = sz[:, :, 1:2]
    return (q * sc + mn).reshape(n, k)


def _w4a16_g64_linear_impl(
    x: torch.Tensor,
    wq: torch.Tensor,
    sz: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    n, half_k = wq.shape
    k = half_k * 2
    x2 = x.reshape(-1, k)
    if x2.dtype != torch.float16:
        x2 = x2.to(torch.float16)
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    m = x2.shape[0]
    y = torch.empty((m, n), dtype=torch.float16, device=x.device)
    if m == 0:
        return y.view(*x.shape[:-1], n)

    if x2.is_cuda and 1 <= m <= 16 and load_hip_w4a16():
        ws, ctr = reserve_splitk_ws(x.device)
        torch.ops.exl3_w4a16.g64_linear(x2, wq, sz, bias, ws, ctr, y)
        return y.view(*x.shape[:-1], n)

    # Prefill / large-M / CPU fallback: dequantize in <=4 MiB chunks into one shared buffer
    b_h = bias.to(torch.float16) if bias is not None else None
    if x2.is_cuda and load_hip_w4a16() and hasattr(torch.ops.exl3_w4a16, "g64_dequant"):
        buf = reserve_dequant_ws(x.device)
        chunk_n = min(n, max(16, (_DEQUANT_WS_ELEMS // k) & ~15))
        for n0 in range(0, n, chunk_n):
            n1 = min(n0 + chunk_n, n)
            w_view = buf[: (n1 - n0) * k].view(n1 - n0, k)
            torch.ops.exl3_w4a16.g64_dequant(wq[n0:n1], sz[n0:n1], w_view)
            b_slice = b_h[n0:n1] if b_h is not None else None
            y[:, n0:n1] = F.linear(x2, w_view, b_slice)
        return y.view(*x.shape[:-1], n)

    chunk_n = min(n, max(64, (2 * 1024 * 1024) // k))
    for n0 in range(0, n, chunk_n):
        n1 = min(n0 + chunk_n, n)
        w_f16 = dequantize_w4a16_g64(wq[n0:n1], sz[n0:n1])
        b_slice = b_h[n0:n1] if b_h is not None else None
        y[:, n0:n1] = F.linear(x2, w_f16, b_slice)
    return y.view(*x.shape[:-1], n)


if not hasattr(torch.ops.exl3rocm, "w4a16_g64_linear"):
    @torch.library.custom_op("exl3rocm::w4a16_g64_linear", mutates_args=())
    def w4a16_g64_linear(
        x: torch.Tensor,
        wq: torch.Tensor,
        sz: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return _w4a16_g64_linear_impl(x, wq, sz, bias)

    @w4a16_g64_linear.register_fake
    def _(x, wq, sz, bias=None):
        return x.new_empty((*x.shape[:-1], wq.shape[0]), dtype=torch.float16)
else:
    w4a16_g64_linear = torch.ops.exl3rocm.w4a16_g64_linear


class W4A16G64LinearMethod:
    """Drop-in post-load LinearMethod for dense draft layers quantized to group-64 asymmetric uint4."""

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return torch.ops.exl3rocm.w4a16_g64_linear(x, layer.exl3_wq4, layer.exl3_sz4, bias)
