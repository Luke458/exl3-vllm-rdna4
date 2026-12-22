"""EXL3_VISION_STREAM=1: run the Qwen3-VL vision tower on the GPU with its weights in pinned host memory.

The tower's bf16/fp16 weights take 0.83 GiB of VRAM for a model that runs only when a new image arrives. Here the
tower loads on the GPU as usual; its first forward (vLLM's startup encoder pass, before the KV cache is allocated)
first moves the parameters of every block and merger to pinned host memory and releases the freed VRAM, so the
startup pass itself runs streamed and the startup peak does not hold the whole tower next to the encoder
activations. From then on each of those modules copies its weights to the GPU right before it runs
(its forward is wrapped; stream-ordered, from pinned memory) and drops them right after, so VRAM holds one module's weights (~30 MiB)
plus the activations. The patch embedding and the position table stay on the GPU (a few MiB; the table is read
directly, not through a forward call). A 1 MP image re-reads the 0.83 GiB over PCIe per encode (~35 ms at
~25 GB/s) instead of taking ~15 s on the CPU (vision_cpu.py).

Vision encoder CUDA graphs must stay off (vLLM's default, `cudagraph_mm_encoder=False`): the weights move per
call. Mutually exclusive with EXL3_VISION_CPU (which takes precedence).
"""

import functools
import os

import torch
from vllm.logger import init_logger

logger = init_logger("vllm.exl3rocm")

ENV = "EXL3_VISION_STREAM"


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1" and os.environ.get("EXL3_VISION_CPU", "0") != "1"


def _streamed_modules(tower):
    """The tower's modules whose weights are streamed: transformer blocks, merger, deepstack mergers."""
    mods = list(tower.blocks)
    if getattr(tower, "merger", None) is not None:
        mods.append(tower.merger)
    mods.extend(getattr(tower, "deepstack_merger_list", None) or [])
    return mods


def _quantized_vision(quant_config) -> bool:
    """True when the checkpoint stores vision linears in EXL3 (cannot be built/loaded on CPU)."""
    mods = getattr(quant_config, "modules", None)
    return isinstance(mods, dict) and any(k.startswith("visual.") for k in mods)


def _stream_module(mod, device) -> int:
    """Move `mod`'s parameters to pinned host memory and stream them in around each forward. Returns bytes."""
    params = [p for p in mod.parameters() if p.device.type in (device.type, "cpu")]
    hosts = []
    nbytes = 0
    for p in params:
        if p.device.type == "cpu" and p.data.is_pinned():
            h = p.data
        else:
            h = torch.empty(p.shape, dtype=p.dtype, device="cpu", pin_memory=True)
            h.copy_(p.data)
        hosts.append(h)
        nbytes += h.numel() * h.element_size()
    for p, h in zip(params, hosts):
        p.data = h

    inner = mod.forward

    # wrap the instance's forward, not module hooks: vLLM's compile decorator calls `self.forward` directly
    @functools.wraps(inner)
    def forward(*args, **kwargs):
        for p, h in zip(params, hosts):
            p.data = h.to(device, non_blocking=True)
        try:
            return inner(*args, **kwargs)
        finally:
            for p, h in zip(params, hosts):
                p.data = h  # the GPU copy returns to the caching allocator (same sizes every call: reused)

    mod.forward = forward
    return nbytes


def _move_buffers_to(mod, device) -> None:
    for sub in mod.modules():
        for k, buf in list(sub._buffers.items()):
            if isinstance(buf, torch.Tensor) and buf.device != device:
                sub._buffers[k] = buf.to(device)


def _convert(tower) -> None:
    device = tower.patch_embed.proj.weight.device
    if device.type != "cuda":
        return
    had_gpu_weights = any(
        p.device.type == "cuda" for m in _streamed_modules(tower) for p in m.parameters()
    )
    if had_gpu_weights:
        torch.cuda.synchronize()
    moved = sum(_stream_module(m, device) for m in _streamed_modules(tower))
    if had_gpu_weights:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()  # once, at startup: hand the freed weights' segments back for the KV cache
    logger.info("exl3rocm: %s: %.0f MiB of vision weights %s in pinned host memory; streamed to the GPU "
                "per block", ENV, moved / 2**20, "moved to" if had_gpu_weights else "loaded directly")


def _stream_exl3_module(mod, device) -> int:
    """`_stream_module` for a block whose linears are EXL3: their weights are buffers (exl3_trellis_* / suh / svh)."""
    slots = [(sub._buffers, k) for sub in mod.modules() for k in list(sub._buffers)
             if k.startswith(("exl3_trellis_", "exl3_suh_", "exl3_svh_"))]
    for sub in mod.modules():  # grouped one-row launches read weights through stored addresses, which now change
        if getattr(sub, "exl3_mgemm_ptrs", None) is not None:
            sub.exl3_mgemm_ptrs = None
    hosts, nbytes = [], 0
    for d, k in slots:
        h = torch.empty(d[k].shape, dtype=d[k].dtype, device="cpu", pin_memory=True)
        h.copy_(d[k])
        d[k] = h
        hosts.append(h)
        nbytes += h.numel() * h.element_size()
    inner = mod.forward

    @functools.wraps(inner)
    def forward(*args, **kwargs):
        for (d, k), h in zip(slots, hosts):
            d[k] = h.to(device, non_blocking=True)
        try:
            return inner(*args, **kwargs)
        finally:
            for (d, k), h in zip(slots, hosts):
                d[k] = h

    mod.forward = forward
    return nbytes


def _install_muse() -> None:
    """Muse Glimmer's 50 vision blocks (1.35 GiB at 6 bpw), streamed the same way from the first encoder pass on."""
    from .muse_glimmer import MuseGlimmerVisionBlock, MuseGlimmerVisionEncoder as cls
    if getattr(cls, "_exl3_vision_stream", False):
        return
    block_init = MuseGlimmerVisionBlock.__init__

    @functools.wraps(block_init)
    def __init__(self, *args, **kwargs):
        # EXL3 buffers in host memory from the start: with a drafter loading next, the whole tower does not fit in VRAM
        device = torch.get_default_device()
        with torch.device("cpu"):
            block_init(self, *args, **kwargs)
        for p in self.parameters():  # norms and biases stay on the GPU
            p.data = p.data.to(device)

    MuseGlimmerVisionBlock.__init__ = __init__
    orig_forward = cls.forward

    @functools.wraps(orig_forward)
    def forward(self, *args, **kwargs):
        if getattr(self, "_exl3_streamed", False):
            return orig_forward(self, *args, **kwargs)
        self._exl3_streamed = True
        device = self.conv1_linear.weight.device
        torch.cuda.synchronize()
        moved = sum(_stream_exl3_module(b, device) for b in self.transformer)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        logger.info("exl3rocm: %s: %.0f MiB of Muse vision weights in pinned host memory; streamed per block",
                    ENV, moved / 2**20)
        out = orig_forward(self, *args, **kwargs)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()  # the startup pass's activations
        return out

    cls.forward = forward
    cls._exl3_vision_stream = True


def install():
    """Patch Qwen3_VisionTransformer.__init__ and forward (no-op unless EXL3_VISION_STREAM=1)."""
    if not enabled():
        return
    try:
        _install_muse()
    except Exception as e:  # a transformers without Muse Glimmer
        logger.debug("exl3rocm: Muse vision streaming not installed: %s", e)
    try:
        from vllm.model_executor.models import qwen3_vl
    except Exception as e:  # pragma: no cover
        logger.warning("exl3rocm: %s=1 but qwen3_vl is not importable (%s)", ENV, e)
        return
    cls = qwen3_vl.Qwen3_VisionTransformer
    if getattr(cls, "_exl3_vision_stream", False):
        return
    orig_init = cls.__init__
    orig_forward = cls.forward

    def __init__(self, *args, **kwargs):
        host_init = (
            os.environ.get("EXL3_VISION_STREAM_HOST_INIT", "1") != "0"
            and torch.cuda.is_available()
            and not _quantized_vision(kwargs.get("quant_config"))
        )
        if not host_init:
            orig_init(self, *args, **kwargs)
            return
        dev = torch.get_default_device()
        if dev.type != "cuda":
            orig_init(self, *args, **kwargs)
            return
        # Build the 843 MiB tower on CPU so its weights never touch GPU allocator segments during load;
        # keep only patch_embed, pos_embed, input_norm, rotary_pos_emb and module buffers (~10 MiB) on GPU.
        with torch.device("cpu"):
            orig_init(self, *args, **kwargs)
        for attr in ("patch_embed", "input_norm", "pos_embed", "rotary_pos_emb"):
            sub = getattr(self, attr, None)
            if sub is not None:
                sub.to(dev)
        for m in _streamed_modules(self):
            _move_buffers_to(m, dev)

    def forward(self, x, grid_thw, *args, **kwargs):
        if not getattr(self, "_exl3_streamed", False):
            # weights are final by the first forward; converting before it keeps the startup encoder pass streamed
            self._exl3_streamed = True
            _convert(self)
            out = orig_forward(self, x, grid_thw, *args, **kwargs)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()  # and the startup pass's activation segments (a 1 MP dummy image)
            return out
        return orig_forward(self, x, grid_thw, *args, **kwargs)

    cls.__init__ = __init__
    cls.forward = forward
    cls._exl3_vision_stream = True
    logger.info("exl3rocm: %s=1: Qwen3-VL vision tower weights will be streamed from host memory", ENV)
