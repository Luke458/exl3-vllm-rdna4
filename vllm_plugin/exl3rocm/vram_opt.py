"""VRAM-efficiency hooks for ROCm / 16 GB desktop GPUs.

1. `EXL3_SHARED_CAPTURE_STREAM=1` (default): reuse a single process-wide non-default CUDA/HIP stream
   across all sequential `graph_capture(device, stream=None)` blocks (target model, MTP prefill,
   MTP decode, DFlash). Upstream `speculator.capture()` left `stream=None`, creating 2 extra capture
   streams — each spawning its own 25 MiB hipBLASLt handle (~50 MiB permanent non-torch VRAM) and
   stranding warmup caching-allocator blocks on dead streams.
2. `EXL3_ROCM_TRITON_TOPK_TOPP=1` / `EXL3_HISPARSE_TRITON_SORT=1`: delegates to `topk_topp_rdna4.install()`
   to avoid loading libtorch_hip's ~64-70 MiB `torch.sort` GPU code object.
"""

from __future__ import annotations

import functools
import logging
import os

import torch

logger = logging.getLogger("vllm.exl3rocm")

SHARED_STREAM_ENV = "EXL3_SHARED_CAPTURE_STREAM"

_CAPTURE_STREAMS: dict[int, torch.cuda.Stream] = {}


def _shared_capture_stream(device: torch.device) -> torch.cuda.Stream:
    dev = torch.device(device)
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    s = _CAPTURE_STREAMS.get(idx)
    if s is None:
        s = _CAPTURE_STREAMS[idx] = torch.cuda.Stream(device=dev)
    return s


def _install_shared_capture_stream() -> bool:
    if os.environ.get(SHARED_STREAM_ENV, "1") == "0":
        return False
    try:
        from vllm.distributed import parallel_state as ps
    except Exception as e:  # noqa: BLE001
        logger.debug("exl3rocm: %s: parallel_state unavailable (%s)", SHARED_STREAM_ENV, e)
        return False
    if getattr(ps.graph_capture, "_exl3_shared_stream", False):
        return True

    orig_graph_capture = ps.graph_capture

    @functools.wraps(orig_graph_capture)
    def graph_capture(device: torch.device, stream: torch.cuda.Stream | None = None):
        if stream is None and torch.cuda.is_available():
            stream = _shared_capture_stream(device)
        return orig_graph_capture(device, stream=stream)

    graph_capture._exl3_shared_stream = True
    ps.graph_capture = graph_capture

    # Also update modules that bound `graph_capture` via `from vllm.distributed.parallel_state import graph_capture`.
    for mod_name in (
        "vllm.v1.worker.gpu.cudagraph_utils",
        "vllm.benchmarks.forward.capture",
        "vllm.benchmarks.forward.pipeline",
    ):
        try:
            mod = __import__(mod_name, fromlist=["graph_capture"])
            if getattr(mod, "graph_capture", None) is orig_graph_capture:
                mod.graph_capture = graph_capture
        except Exception:  # noqa: BLE001
            pass

    logger.info("exl3rocm: %s=1: sharing one CUDA/HIP graph-capture stream across target and speculator "
                "(%s=0 to disable)", SHARED_STREAM_ENV, SHARED_STREAM_ENV)
    return True


def install() -> None:
    _install_shared_capture_stream()
    from . import topk_topp_rdna4, upstream_fixes
    topk_topp_rdna4.install()
    upstream_fixes.install()
