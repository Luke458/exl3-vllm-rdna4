"""DFlash2 drafter taps for Qwen4 (``--speculative-config '{"method": "dflash", "model": ...}'``).

A DFlash/DFlash2 drafter reads hidden states of a few target layers (``dflash_config.target_layer_ids``).
vLLM collects them through the EAGLE-3 interface (``SupportsEagle3``): the runner calls
``set_aux_hidden_state_layers`` with ``target_layer_ids + 1`` and the forward returns
``(hidden_states, [aux, ...])``. vLLM's Qwen4 model (``vllm/models/qwen4_exp/amd/model.py``) does not
implement that interface, so this module adds it.

Which tensor: Qwen4 carries ``hc_count`` residual streams (hyper-connections), so "the hidden state of
layer L" is ambiguous. The Qwen4 DFlash2 checkpoint (RadixArk/Qwen4-35B-A3B-Dflash2, trained with
SGLang's Qwen4 taps) reads each tap layer's *next* layer input after the hyper-connection mix and the
per-stream GemmaRMSNorm, right before its attention: ``block_input`` of
``layers[L + 1].attn_hyper_connection.mix`` / ``combine_and_mix``, shape [tokens, hidden]. (Strata's
docs/QWEN4_35B.md section 13 documents the same choice as ``--draft-tap block-input``.) vLLM's ``+1``
already names that layer, so the taps wrap the attention-side hyper-connection of the requested layers.

Also here, for the drafter itself:
- its embedding and lm_head share the EXL3 target's (placeholders instead of a dense 970 MiB lm_head copy);
- the Qwen4 config guard accepts the "dflash" method;
- the drafter runs in fp16 with its residual stream scaled by 1/64 (bf16-trained, it overflows fp16 otherwise);
- the candidate selector's two codebooks (242 MiB) live in pinned host memory.

Measured on the 16 GB card (2026-12-07, docs/QWEN4.md "DFlash2"): it works, but with 2-3 draft tokens it does
not beat MTP-1 overall (faster on code, slower on prose), so no serve profile uses it.
``EXL3_DFLASH_TAPS=0`` leaves the model untouched.
"""

from __future__ import annotations

import copy
import dataclasses
import functools
import inspect
import logging
import os

logger = logging.getLogger("vllm.exl3rocm")


def _decoder(model):
    lm = getattr(model, "language_model", None)
    return (lm if lm is not None else model).model


def _wrap_tap(fn, out: list, hc=None):
    @functools.wraps(fn)
    def tapped(*args, **kwargs):
        result = fn(*args, **kwargs)
        t = result[1]
        # block_input is freshly allocated unless hc_two_stage_max_tokens > 0 (bf16 workspace reuse)
        need_clone = (
            os.environ.get("EXL3_DFLASH_ZERO_CLONE", "1") == "0"
            or (hc is not None and getattr(hc, "hc_two_stage_max_tokens", 0) > 0)
        )
        out.append(t.clone() if need_clone else t)
        return result

    tapped._exl3_tap = True
    return tapped


def set_aux_hidden_state_layers(self, layers) -> None:
    dec = _decoder(self)
    taps = tuple(sorted(set(int(i) for i in layers)))
    if any(i < 0 or i >= len(dec.layers) for i in taps):
        raise ValueError(f"DFlash taps {taps} outside the model's {len(dec.layers)} layers")
    out = getattr(dec, "_exl3_tap_out", None)
    if out is None:
        out = dec._exl3_tap_out = []
    for i in taps:
        hc = dec.layers[i].attn_hyper_connection
        for name in ("mix", "combine_and_mix"):
            fn = getattr(hc, name)
            if not getattr(fn, "_exl3_tap", False):
                setattr(hc, name, _wrap_tap(fn, out, hc=hc))
    dec._exl3_taps = taps
    logger.info("exl3rocm: DFlash taps at the attention input of layers %s (after the HC mix)", list(taps))


def get_eagle3_default_aux_hidden_state_layers(self) -> tuple[int, ...]:
    raise RuntimeError("Qwen4 DFlash taps come from the drafter's dflash_config.target_layer_ids")


def _wrap_forward(orig):
    @functools.wraps(orig)
    def forward(self, *args, **kwargs):
        dec = _decoder(self)
        taps = getattr(dec, "_exl3_taps", None)
        if not taps:
            return orig(self, *args, **kwargs)
        out = dec._exl3_tap_out
        out.clear()
        hidden = orig(self, *args, **kwargs)
        from vllm.sequence import IntermediateTensors

        if isinstance(hidden, IntermediateTensors):
            out.clear()
            return hidden
        if len(out) != len(taps):
            n = len(out)
            out.clear()
            raise RuntimeError(f"DFlash taps: captured {n} of {len(taps)} layers (a fused forward skipped the "
                               "hyper-connection mix?)")
        aux = list(out)
        out.clear()
        return hidden, aux

    forward._exl3_dflash = True
    return forward


def _allow_dflash_method() -> None:
    """vLLM's Qwen4 config check accepts only the native MTP and n-gram proposers; let ``dflash``
    through (the check is skipped for it, everything else in it still runs)."""
    from vllm.model_executor.models import config as mc

    cls = getattr(mc, "Qwen4ExpForConditionalGenerationConfig", None)
    if cls is None or getattr(cls.verify_and_update_config, "_exl3_dflash", False):
        return
    orig = cls.verify_and_update_config

    def verify_and_update_config(vllm_config) -> None:
        spec = vllm_config.speculative_config
        if spec is None or spec.method != "dflash":
            return orig(vllm_config)
        vllm_config.speculative_config = None
        try:
            orig(vllm_config)
        finally:
            vllm_config.speculative_config = spec

    verify_and_update_config._exl3_dflash = True
    cls.verify_and_update_config = staticmethod(verify_and_update_config)


_EXL3_TARGET = {"on": False}


def _target_is_exl3() -> bool:
    """The drafter is built under its own model/quant config, so remember whether the target asked
    Exl3Config for its layers (it is always built first)."""
    return _EXL3_TARGET["on"]


def _note_exl3_target(plugin) -> None:
    orig = plugin.Exl3Config.get_quant_method
    if getattr(orig, "_exl3_dflash", False):
        return

    @functools.wraps(orig)
    def get_quant_method(self, layer, prefix):
        _EXL3_TARGET["on"] = True
        return orig(self, layer, prefix)

    get_quant_method._exl3_dflash = True
    plugin.Exl3Config.get_quant_method = get_quant_method


def _drafter_placeholders() -> None:
    """The DFlash drafter builds a full fp16 ``embed_tokens`` and ``lm_head`` (248320 x 2048, ~0.95 GiB
    each) that vLLM then replaces with the target's (the drafter declares neither as its own). Build
    them as 0-size placeholders instead, as the MTP drafter's (``SharedPlaceholderMethod``): any use
    raises, so a vLLM that stopped sharing them fails loudly instead of running a garbage head."""
    if os.environ.get("EXL3_DRAFTER_PLACEHOLDERS", "1") == "0":
        return
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, VocabParallelEmbedding
    from vllm.model_executor.models import qwen3_dflash

    from . import plugin

    _note_exl3_target(plugin)
    drafter = qwen3_dflash.DFlashQwen3ForCausalLM
    if not getattr(drafter.__init__, "_exl3_dflash", False):
        orig_init = drafter.__init__

        @functools.wraps(orig_init)  # vLLM inspects the signature for vllm_config
        def __init__(self, *args, **kwargs):
            if getattr(self.__class__, "has_own_lm_head", False) or getattr(self.__class__, "has_own_embed_tokens", False):
                return orig_init(self, *args, **kwargs)
            prev = plugin._BUILDING_DRAFTER["on"], plugin._BUILDING_DRAFTER.get("dflash", False)
            plugin._BUILDING_DRAFTER["on"] = plugin._BUILDING_DRAFTER["dflash"] = True
            try:
                orig_init(self, *args, **kwargs)
            finally:
                plugin._BUILDING_DRAFTER["on"], plugin._BUILDING_DRAFTER["dflash"] = prev

        __init__._exl3_dflash = True
        drafter.__init__ = __init__

    orig = VocabParallelEmbedding.__init__
    if getattr(orig, "_exl3_dflash", False):
        return

    @functools.wraps(orig)
    def vpe_init(self, *args, **kwargs):
        if plugin._BUILDING_DRAFTER.get("dflash") and (type(self) is VocabParallelEmbedding or isinstance(self, ParallelLMHead)):
            # The drafter is built under its own config (no quant_config), so pass the placeholder as
            # the quant_method keyword. (Not via inspect.signature: earlier hooks wrap this __init__ as
            # (*args, **kwargs), so a bound "quant_method" would be dropped.) quant_config is the 6th
            # positional parameter of VocabParallelEmbedding.__init__ after self.
            qc = args[5] if len(args) > 5 else kwargs.get("quant_config")
            if _target_is_exl3() and qc is None and kwargs.get("quant_method") is None:
                kwargs["quant_method"] = plugin.SharedPlaceholderMethod(None)
        return orig(self, *args, **kwargs)

    vpe_init._exl3_dflash = True
    VocabParallelEmbedding.__init__ = vpe_init


_STAGE_MIN_BYTES = 64 * 2**20


def _stage_large_drafter_linears() -> None:
    """Build a drafter's large linears in host memory; ``_quantize_dflash_drafter`` then moves them to the GPU one at a
    time, already quantized. Muse Glimmer's drafter is 5.2 GiB in fp16 and would not fit beside its target before
    quantization. Only weights >= 64 MiB are staged, so the Qwen4 drafter (largest: 40 MiB fc) loads as before.
    ``EXL3_DFLASH_STAGE=0`` disables."""
    if os.environ.get("EXL3_DFLASH_STAGE", "1") == "0" or (
            os.environ.get("EXL3_DFLASH_INT4", "1") == "0" and os.environ.get("EXL3_DFLASH_INT8", "1") == "0"):
        return
    import torch
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    from . import plugin

    orig = UnquantizedLinearMethod.create_weights
    if getattr(orig, "_exl3_stage", False):
        return

    @functools.wraps(orig)
    def create_weights(self, layer, input_size_per_partition, output_partition_sizes, *args, **kwargs):
        nbytes = 2 * input_size_per_partition * sum(output_partition_sizes)
        if not plugin._BUILDING_DRAFTER.get("dflash") or nbytes < _STAGE_MIN_BYTES:
            return orig(self, layer, input_size_per_partition, output_partition_sizes, *args, **kwargs)
        with torch.device("cpu"):
            orig(self, layer, input_size_per_partition, output_partition_sizes, *args, **kwargs)
        layer._exl3_staged = True

    create_weights._exl3_stage = True
    UnquantizedLinearMethod.create_weights = create_weights


def _host_codebooks(model) -> None:
    """DFlash2's candidate selector keeps two [vocab, rank] codebooks (2 x 121 MiB fp16 for Qwen4)
    but a draft step reads only the rows of its ~16 candidates per position. Keep them in pinned host
    memory and let the selector kernel read them through a UVA view (fixed address, safe in captured
    graphs), as HostEmbeddingMethod does for the input embedding. ``EXL3_DFLASH_HOST_CODEBOOKS=0``
    keeps them on the GPU."""
    if os.environ.get("EXL3_DFLASH_HOST_CODEBOOKS", "1") == "0":
        return
    import torch
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    sel = getattr(getattr(model, "model", None), "candidate_selector", None)
    if sel is None or getattr(sel, "_exl3_host_codebooks", False):
        return
    moved = 0
    sel._exl3_host = {}
    for name in ("predecessor_codebook", "successor_codebook"):
        p = getattr(sel, name)
        if not p.is_cuda:
            continue
        host = torch.empty(p.shape, dtype=p.dtype, device="cpu", pin_memory=True)
        host.copy_(p.detach())
        sel._exl3_host[name] = host  # keeps the pinned pages alive
        setattr(sel, name, torch.nn.Parameter(get_accelerator_view_from_cpu_tensor(host), requires_grad=False))
        moved += host.numel() * host.element_size()
        del p
    sel._exl3_host_codebooks = True
    torch.cuda.empty_cache()
    logger.info("exl3rocm: DFlash candidate codebooks in pinned host memory (%.0f MiB of VRAM freed)", moved / 2**20)


def _apply_residual_scale(model, model_cls, scale: float) -> None:
    import torch

    inner = getattr(model, "model", None)
    if scale == 1 or not isinstance(inner, model_cls) or getattr(inner, "_exl3_residual_scale", 1.0) != 1.0:
        return
    dtype = next(inner.layers[0].parameters()).dtype
    if dtype != torch.float16:
        return
    with torch.no_grad():
        for layer in inner.layers:
            layer.self_attn.o_proj.weight.mul_(1.0 / scale)
            layer.mlp.down_proj.weight.mul_(1.0 / scale)
            for norm in (layer.input_layernorm, layer.post_attention_layernorm):
                norm.variance_epsilon /= scale * scale
        inner.norm.variance_epsilon /= scale * scale
    inner._exl3_residual_scale = scale
    logger.info("exl3rocm: DFlash drafter runs in fp16 with its residual stream scaled by 1/%g", scale)


def _quantize_dflash_drafter(model) -> None:
    """Post-load quantization of the DFlash2 drafter's dense fp16 linears + ``_fused_kv_weight``:
    - ``EXL3_DFLASH_INT4=1`` (default): group-64 asymmetric uint4 via native gfx1201 HIP WMMA
      (``w4a16_linear.py``), shrinking ~521 MiB fp16 -> ~147–172 MiB (frees ~93–118 MiB more VRAM
      than INT8 and cuts drafter GEMMs further). Set ``EXL3_DFLASH_INT4_KEEP_FC=1`` (default) to keep
      the 5-layer-concat ``fc`` projection and tiny <=2 MiB projections at INT8 g128 to preserve
      acceptance rate; set ``=0`` to quantize every eligible linear to INT4.
    - ``EXL3_DFLASH_INT4=0`` & ``EXL3_DFLASH_INT8=1``: group-128 int8 via ``w8a16_linear.py`` (~265 MiB).
    - Both ``0``: keep fp16."""
    use_int4 = os.environ.get("EXL3_DFLASH_INT4", "1") != "0"
    use_int8 = os.environ.get("EXL3_DFLASH_INT8", "1") != "0"
    if not (use_int4 or use_int8):
        return
    import torch
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

    from . import w4a16_linear, w8a16_linear

    inner = getattr(model, "model", None)
    if inner is None or getattr(inner, "_exl3_dflash_int8", False):
        return

    if use_int4 and not w4a16_linear.load_hip_w4a16():
        use_int4 = False
    keep_fc = os.environ.get("EXL3_DFLASH_INT4_KEEP_FC", "1") != "0"
    m8 = w8a16_linear.W8A16G128LinearMethod()
    m4 = w4a16_linear.W4A16G64LinearMethod() if use_int4 else None

    n_mod4 = n_mod8 = 0
    bytes_before = bytes_after = 0
    max_ws8 = 0
    dev = None
    gpu = inner.norm.weight.device

    def quantize8(w):  # staged (host) weights are quantized on the host: the fp32 copies of a large fc need > 1.5 GiB
        return tuple(x.to(gpu) for x in w8a16_linear.quantize_w8a16_g128(w))
    with torch.no_grad():
        for name, mod in inner.named_modules():
            if not isinstance(mod, LinearBase):
                continue
            if not isinstance(getattr(mod, "quant_method", None), UnquantizedLinearMethod):
                continue
            w = getattr(mod, "weight", None)
            staged = getattr(mod, "_exl3_staged", False)
            if w is None or not (w.is_cuda or staged) or w.ndim != 2 or w.dtype != torch.float16:
                if staged:
                    raise RuntimeError(f"exl3rocm: staged drafter weight {name} cannot be quantized")
                continue
            n, k = w.shape
            if k % w8a16_linear.GROUP_SIZE != 0 or n * k < 256 * w8a16_linear.GROUP_SIZE:
                if staged:
                    mod.weight.data = w.data.to(gpu)
                continue
            dev = gpu
            bytes_before += w.numel() * w.element_size()
            # Keep `fc` (5-layer concat) and tiny <=2 MiB linears at INT8 when keep_fc=True
            want_int4 = (
                use_int4
                and n % 16 == 0
                and k % w4a16_linear.GROUP_SIZE == 0
                and not (keep_fc and (name == "fc" or name.endswith(".fc") or w.nbytes <= 2 * 1024 * 1024))
            )
            if want_int4:
                wq4, sz4 = w4a16_linear.quantize_w4a16_g64(w.data.to(gpu))
                bytes_after += wq4.nbytes + sz4.nbytes
                mod.register_buffer("exl3_wq4", wq4, persistent=False)
                mod.register_buffer("exl3_sz4", sz4, persistent=False)
                mod.quant_method = m4
                n_mod4 += 1
            elif use_int8:
                wq, sc_t = quantize8(w.data)
                bytes_after += wq.nbytes + sc_t.nbytes
                _, _, _, sk, _ = w8a16_linear._pick_config(16, n, k)
                if sk > 1:
                    max_ws8 = max(max_ws8, sk * 16 * n)
                mod.register_buffer("exl3_wq", wq, persistent=False)
                mod.register_buffer("exl3_sc_t", sc_t, persistent=False)
                mod.quant_method = m8
                n_mod8 += 1
            else:
                bytes_after += w.numel() * w.element_size()
                if staged:
                    mod.weight.data = w.data.to(gpu)
                continue
            if "weight" in mod._parameters:
                del mod._parameters["weight"]

        fkv = getattr(inner, "_fused_kv_weight", None)
        if fkv is not None and not fkv.is_cuda:  # built from staged qkv weights
            fkv = inner._fused_kv_weight = fkv.to(gpu)
        if fkv is not None and fkv.is_cuda and fkv.ndim == 2 and fkv.dtype == torch.float16 \
                and fkv.shape[1] % w8a16_linear.GROUP_SIZE == 0:
            n, k = fkv.shape
            dev = fkv.device
            bytes_before += fkv.numel() * fkv.element_size()
            if use_int4 and n % 16 == 0 and k % w4a16_linear.GROUP_SIZE == 0:
                wq4, sz4 = w4a16_linear.quantize_w4a16_g64(fkv)
                bytes_after += wq4.nbytes + sz4.nbytes
                inner._exl3_fused_kv_wq4 = wq4
                inner._exl3_fused_kv_sz4 = sz4
                inner._fused_kv_weight = None
                n_mod4 += 1
            elif use_int8:
                wq, sc_t = w8a16_linear.quantize_w8a16_g128(fkv)
                bytes_after += wq.nbytes + sc_t.nbytes
                _, _, _, sk, _ = w8a16_linear._pick_config(16, n, k)
                if sk > 1:
                    max_ws8 = max(max_ws8, sk * 16 * n)
                inner._exl3_fused_kv_wq = wq
                inner._exl3_fused_kv_sc = sc_t
                inner._fused_kv_weight = None
                n_mod8 += 1
            else:
                bytes_after += fkv.numel() * fkv.element_size()

    if n_mod4 == 0 and n_mod8 == 0:
        return
    if dev is not None:
        if n_mod4 > 0:
            w4a16_linear.reserve_splitk_ws(dev)
        if max_ws8 > 0:
            w8a16_linear.reserve_splitk_ws(dev, max_ws8)
    inner._exl3_dflash_int8 = True
    torch.cuda.empty_cache()
    freed_mib = (bytes_before - bytes_after) / 2**20
    logger.info(
        "exl3rocm: DFlash drafter quantized: %d W4A16-g64 + %d W8A16-g128 linears "
        "(%.0f -> %.0f MiB, %.0f MiB VRAM freed)",
        n_mod4, n_mod8, bytes_before / 2**20, bytes_after / 2**20, freed_mib,
    )


_FUSED_KV_DTYPES = ("auto", "float16", "bfloat16", "fp8")  # fp8 = cast without scales, as vLLM's own fp8 KV


def _typed_kv(attn):
    """The layer's kv_cache as the Triton kernels store it: fp8 caches are allocated as bytes."""
    c = attn.kv_cache
    if attn.kv_cache_dtype != "fp8":
        return c
    from vllm.platforms import current_platform

    return c.view(current_platform.fp8_dtype())


def _kv_cache_layout(attn) -> tuple[int, int, int, int, int] | None:
    """Return ``(page_size, block_stride, head_stride, token_stride, kv_stride)`` for supported
    unquantized 4D paged KV caches (``TRITON_ATTN`` and ``ROCM_SEGMENTED_ATTN``), else None."""
    import torch

    if getattr(attn, "kv_cache_dtype", "auto") not in _FUSED_KV_DTYPES:
        return None
    if getattr(attn, "kv_sharing_target_layer_name", None) is not None:
        return None
    impl = getattr(attn, "impl", None)
    if impl is None or getattr(impl, "dcp_world_size", 1) != 1:
        return None
    c = getattr(attn, "kv_cache", None)
    if not isinstance(c, torch.Tensor) or c.ndim != 4 or c.numel() == 0 or c.stride(-1) != 1:
        return None
    bname = attn.attn_backend.get_name()
    hd = int(attn.head_size)
    nkv = int(attn.num_kv_heads)
    if bname == "TRITON_ATTN" and c.shape[3] == 2 * hd:
        if c.shape[1] == nkv:
            # Logical [num_blocks, num_kv_heads, block_size, 2 * head_size]
            return int(c.shape[2]), int(c.stride(0)), int(c.stride(1)), int(c.stride(2)), hd
        if c.shape[2] == nkv:
            # Logical [num_blocks, block_size, num_kv_heads, 2 * head_size]
            return int(c.shape[1]), int(c.stride(0)), int(c.stride(2)), int(c.stride(1)), hd
    if bname == "ROCM_SEGMENTED_ATTN" and c.shape[1] == 2 and c.shape[3] == nkv * hd:
        # [num_blocks, 2, block_size, num_kv_heads * head_size]
        return int(c.shape[2]), int(c.stride(0)), hd, int(c.stride(2)), int(c.stride(1))
    return None


_dflash_triton_kernels = None


def _get_dflash_triton_kernels():
    global _dflash_triton_kernels
    if _dflash_triton_kernels is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _to_kv(x, ref_ptr):
            # fp8 e4m3 has no infinity: out-of-range casts would store NaN
            if ref_ptr.dtype.element_ty.is_fp8():
                x = tl.clamp(x.to(tl.float32), -448.0, 448.0)
            return x.to(ref_ptr.dtype.element_ty)

        @triton.jit(do_not_specialize=["ROWS", "NUM_SLOTS", "SLOT_LAYER_STRIDE", "BLOCK_STRIDE", "HEAD_STRIDE", "TOKEN_STRIDE", "KV_STRIDE"])
        def _dflash_context_kv_kernel(
            kv_ptr,          # [ROWS, LAYERS, 2, HEADS, DIM] contiguous
            k_norm_ptr,      # [LAYERS, DIM] contiguous
            pos_ptr,         # [ROWS] int32/int64
            rope_ptr,        # [max_pos, DIM] fp16/bf16/fp32
            cache_ptrs,      # [LAYERS] int64 raw pointers to each layer's kv_cache
            cache_ref_ptr,   # typed pointer carrier for cache dtype
            slots_ptr,       # [NUM_SLOTS] (or base of [LAYERS, SLOT_LAYER_STRIDE] rows) int64
            ROWS,
            NUM_SLOTS,
            SLOT_LAYER_STRIDE,
            BLOCK_STRIDE,
            HEAD_STRIDE,
            TOKEN_STRIDE,
            KV_STRIDE,
            LAYERS: tl.constexpr,
            HEADS: tl.constexpr,
            DIM: tl.constexpr,
            HALF: tl.constexpr,
            PAGE: tl.constexpr,
            EPS: tl.constexpr,
        ):
            # 1 program per (4 rows, layer * kv_head): K RMSNorm + NeoX RoPE + paged K/V scatter.
            r = tl.program_id(0).to(tl.int64) * 4 + tl.arange(0, 4)
            lh = tl.program_id(1)
            layer = lh // HEADS
            head = lh % HEADS
            c = tl.arange(0, HALF)

            r_ok = (r < ROWS) & (r < NUM_SLOTS)
            slot = tl.load(
                slots_ptr + layer.to(tl.int64) * SLOT_LAYER_STRIDE + r,
                mask=r_ok,
                other=-1,
            ).to(tl.int64)
            valid = r_ok & (slot >= 0)
            m = valid[:, None]

            base_k = (
                r[:, None] * (LAYERS * 2 * HEADS * DIM)
                + (layer * 2 * HEADS + head) * DIM
            )
            k1 = tl.load(kv_ptr + base_k + c[None, :], mask=m, other=0.0).to(tl.float32)
            k2 = tl.load(kv_ptr + base_k + HALF + c[None, :], mask=m, other=0.0).to(tl.float32)
            ss = tl.sum(k1 * k1 + k2 * k2, axis=1)
            rrms = tl.rsqrt(ss / DIM + EPS)[:, None]
            w1 = tl.load(k_norm_ptr + layer * DIM + c).to(tl.float32)[None, :]
            w2 = tl.load(k_norm_ptr + layer * DIM + HALF + c).to(tl.float32)[None, :]
            # Match unfused RMSNorm rounding before RoPE
            k1 = (k1 * rrms * w1).to(kv_ptr.dtype.element_ty).to(tl.float32)
            k2 = (k2 * rrms * w2).to(kv_ptr.dtype.element_ty).to(tl.float32)

            pos = tl.load(pos_ptr + r, mask=valid, other=0).to(tl.int64)
            cos = tl.load(rope_ptr + pos[:, None] * DIM + c[None, :], mask=m, other=1.0).to(tl.float32)
            sin = tl.load(rope_ptr + pos[:, None] * DIM + HALF + c[None, :], mask=m, other=0.0).to(tl.float32)
            rk1 = _to_kv(k1 * cos - k2 * sin, cache_ref_ptr)
            rk2 = _to_kv(k2 * cos + k1 * sin, cache_ref_ptr)

            base_v = base_k + HEADS * DIM
            v1 = _to_kv(tl.load(kv_ptr + base_v + c[None, :], mask=m, other=0.0), cache_ref_ptr)
            v2 = _to_kv(tl.load(kv_ptr + base_v + HALF + c[None, :], mask=m, other=0.0), cache_ref_ptr)

            cache = tl.load(cache_ptrs + layer).to(tl.pointer_type(cache_ref_ptr.dtype.element_ty))
            dst = (
                (slot[:, None] // PAGE) * BLOCK_STRIDE
                + (slot[:, None] % PAGE) * TOKEN_STRIDE
                + head * HEAD_STRIDE
            )
            tl.store(cache + dst + c[None, :], rk1, mask=m)
            tl.store(cache + dst + HALF + c[None, :], rk2, mask=m)
            tl.store(cache + dst + KV_STRIDE + c[None, :], v1, mask=m)
            tl.store(cache + dst + KV_STRIDE + HALF + c[None, :], v2, mask=m)

        @triton.jit(do_not_specialize=["M", "NUM_SLOTS", "QKV_STRIDE", "Q_OUT_STRIDE",
                                       "BLOCK_STRIDE", "HEAD_STRIDE", "TOKEN_STRIDE", "KV_STRIDE"])
        def _dflash_qknorm_rope_cache_kernel(
            qkv_ptr,         # [M, (NH + 2*NKV) * DIM]
            q_norm_ptr,      # [DIM]
            k_norm_ptr,      # [DIM]
            rope_ptr,        # [max_pos, DIM]
            pos_ptr,         # [M]
            slots_ptr,       # [NUM_SLOTS] int64
            cache_ptr,       # 4D paged kv_cache
            q_out_ptr,       # [M, NH * DIM]
            M,
            NUM_SLOTS,
            QKV_STRIDE,
            Q_OUT_STRIDE,
            BLOCK_STRIDE,
            HEAD_STRIDE,
            TOKEN_STRIDE,
            KV_STRIDE,
            NH: tl.constexpr,
            NKV: tl.constexpr,
            DIM: tl.constexpr,
            HALF: tl.constexpr,
            PAGE: tl.constexpr,
            EPS: tl.constexpr,
        ):
            # 1 program per (token, head): h < NH writes normed+RoPE Q to q_out;
            # h >= NH writes normed+RoPE K and raw V directly into paged kv_cache.
            row = tl.program_id(0).to(tl.int64)
            h = tl.program_id(1)
            if row >= M:
                return
            c = tl.arange(0, HALF)
            pos = tl.load(pos_ptr + row).to(tl.int64)
            cos = tl.load(rope_ptr + pos * DIM + c).to(tl.float32)
            sin = tl.load(rope_ptr + pos * DIM + HALF + c).to(tl.float32)

            if h < NH:
                src = row * QKV_STRIDE + h * DIM
                x1 = tl.load(qkv_ptr + src + c).to(tl.float32)
                x2 = tl.load(qkv_ptr + src + HALF + c).to(tl.float32)
                rrms = tl.rsqrt(tl.sum(x1 * x1 + x2 * x2, axis=0) / DIM + EPS)
                w1 = tl.load(q_norm_ptr + c).to(tl.float32)
                w2 = tl.load(q_norm_ptr + HALF + c).to(tl.float32)
                n1 = (x1 * rrms * w1).to(qkv_ptr.dtype.element_ty).to(tl.float32)
                n2 = (x2 * rrms * w2).to(qkv_ptr.dtype.element_ty).to(tl.float32)
                rq1 = (n1 * cos - n2 * sin).to(q_out_ptr.dtype.element_ty)
                rq2 = (n2 * cos + n1 * sin).to(q_out_ptr.dtype.element_ty)
                dst = row * Q_OUT_STRIDE + h * DIM
                tl.store(q_out_ptr + dst + c, rq1)
                tl.store(q_out_ptr + dst + HALF + c, rq2)
            else:
                kvh = h - NH
                slot = tl.load(slots_ptr + row, mask=row < NUM_SLOTS, other=-1).to(tl.int64)
                if slot < 0:
                    return
                k_src = row * QKV_STRIDE + (NH + kvh) * DIM
                v_src = row * QKV_STRIDE + (NH + NKV + kvh) * DIM
                k1 = tl.load(qkv_ptr + k_src + c).to(tl.float32)
                k2 = tl.load(qkv_ptr + k_src + HALF + c).to(tl.float32)
                rrms = tl.rsqrt(tl.sum(k1 * k1 + k2 * k2, axis=0) / DIM + EPS)
                w1 = tl.load(k_norm_ptr + c).to(tl.float32)
                w2 = tl.load(k_norm_ptr + HALF + c).to(tl.float32)
                n1 = (k1 * rrms * w1).to(qkv_ptr.dtype.element_ty).to(tl.float32)
                n2 = (k2 * rrms * w2).to(qkv_ptr.dtype.element_ty).to(tl.float32)
                rk1 = _to_kv(n1 * cos - n2 * sin, cache_ptr)
                rk2 = _to_kv(n2 * cos + n1 * sin, cache_ptr)
                v1 = _to_kv(tl.load(qkv_ptr + v_src + c), cache_ptr)
                v2 = _to_kv(tl.load(qkv_ptr + v_src + HALF + c), cache_ptr)
                dst = (
                    (slot // PAGE) * BLOCK_STRIDE
                    + (slot % PAGE) * TOKEN_STRIDE
                    + kvh * HEAD_STRIDE
                )
                tl.store(cache_ptr + dst + c, rk1)
                tl.store(cache_ptr + dst + HALF + c, rk2)
                tl.store(cache_ptr + dst + KV_STRIDE + c, v1)
                tl.store(cache_ptr + dst + KV_STRIDE + HALF + c, v2)

        _dflash_triton_kernels = (triton, _dflash_context_kv_kernel, _dflash_qknorm_rope_cache_kernel)
    return _dflash_triton_kernels


def _register_dflash_qknorm_op():
    import torch

    if hasattr(torch.ops.exl3rocm, "dflash_qknorm_rope_cache"):
        return torch.ops.exl3rocm.dflash_qknorm_rope_cache

    @torch.library.custom_op(
        "exl3rocm::dflash_qknorm_rope_cache",
        mutates_args=(),
        schema="(Tensor qkv, Tensor q_norm_w, Tensor k_norm_w, Tensor cos_sin_cache, "
               "Tensor positions, int q_size, float eps, str layer_name) -> Tensor",
    )
    def dflash_qknorm_rope_cache(
        qkv,
        q_norm_w,
        k_norm_w,
        cos_sin_cache,
        positions,
        q_size,
        eps,
        layer_name,
    ):
        from vllm.model_executor.layers.attention.attention import get_attention_context

        _, layer, kv_cache, slot_mapping = get_attention_context(layer_name)
        M = int(qkv.shape[0])
        q_out = torch.empty((M, q_size), dtype=qkv.dtype, device=qkv.device)
        if M == 0:
            return q_out
        layout = _kv_cache_layout(layer)
        hd = int(layer.head_size)
        nh = q_size // hd
        nkv = int(layer.num_kv_heads)
        if layout is None or slot_mapping is None:
            # Dummy/profiling run before KV cache exists: run Q norm + RoPE only, skip KV write
            slot_mapping = positions[:0]
            kv_cache = qkv.new_empty(1, nkv, 1, 2 * hd)
            page, bs, hs, ts, kvs = 1, nkv * 2 * hd, 2 * hd, 2 * hd, hd
        else:
            page, bs, hs, ts, kvs = layout
            kv_cache = _typed_kv(layer)
        _, _, qk_kernel = _get_dflash_triton_kernels()
        qk_kernel[(M, nh + nkv)](
            qkv, q_norm_w, k_norm_w, cos_sin_cache, positions, slot_mapping, kv_cache, q_out,
            M, int(slot_mapping.numel()), int(qkv.stride(0)), int(q_out.stride(0)),
            bs, hs, ts, kvs,
            NH=nh, NKV=nkv, DIM=hd, HALF=hd // 2, PAGE=page, EPS=eps,
            num_warps=4,
        )
        return q_out

    @dflash_qknorm_rope_cache.register_fake
    def _(qkv, q_norm_w, k_norm_w, cos_sin_cache, positions, q_size, eps, layer_name):
        return qkv.new_empty((qkv.shape[0], q_size))

    return torch.ops.exl3rocm.dflash_qknorm_rope_cache


def _resolve_context_slots(slot_mapping, num_layers: int):
    """Return ``(base_slots_tensor, slot_layer_stride)`` when every layer's
    context slot mapping is either the same 1D contiguous tensor (stride 0) or
    an evenly strided row of the same backing buffer (e.g. ``make_slot_mappings``
    for multi-group DFlash2), else ``(None, 0)``."""
    if slot_mapping is None:
        return None, 0
    if isinstance(slot_mapping, (list, tuple)):
        if len(slot_mapping) != num_layers or num_layers == 0:
            return None, 0
        s0 = slot_mapping[0]
        if s0 is None or s0.ndim != 1 or s0.stride(0) != 1:
            return None, 0
        if num_layers == 1:
            return s0, 0
        es = s0.element_size()
        base_ptr = s0.data_ptr()
        base_store = s0.untyped_storage().data_ptr()
        step_bytes = slot_mapping[1].data_ptr() - base_ptr
        if step_bytes < 0 or (step_bytes % es) != 0:
            return None, 0
        for i, s in enumerate(slot_mapping[1:], start=1):
            if (
                s is None
                or s.ndim != 1
                or s.shape != s0.shape
                or s.stride() != s0.stride()
                or s.dtype != s0.dtype
                or s.untyped_storage().data_ptr() != base_store
                or (s.data_ptr() - base_ptr) != i * step_bytes
            ):
                return None, 0
        return s0, step_bytes // es
    if slot_mapping.ndim != 1 or slot_mapping.stride(0) != 1:
        return None, 0
    return slot_mapping, 0


def _patch_dflash_context_kv() -> None:
    """Use quantized ``_exl3_fused_kv_wq4`` / ``_exl3_fused_kv_wq`` inside ``_project_context_kv_token_major``,
    and when ``EXL3_DFLASH_KV_FUSE=1`` (default), fuse:
      - all draft layers' context K RMSNorm + NeoX RoPE + paged KV scatter into 1 Triton launch (-8 nodes/step);
      - each draft layer's query q_norm + k_norm + NeoX RoPE + KV write into 1 Triton launch (-15 nodes/step)."""
    from vllm.model_executor.models import qwen3_dflash

    model_cls = qwen3_dflash.DFlashQwen3Model
    orig = model_cls._project_context_kv_token_major
    if not getattr(orig, "_exl3_dflash_int8", False):
        @functools.wraps(orig)
        def _project_context_kv_token_major(self, context_states, num_ctx, num_layers, num_kv_heads, head_dim):
            wq4 = getattr(self, "_exl3_fused_kv_wq4", None)
            if wq4 is not None:
                import torch
                from . import w4a16_linear  # noqa: F401

                normed = self._normalize_context_states(context_states)
                all_kv_flat = torch.ops.exl3rocm.w4a16_g64_linear(normed, wq4, self._exl3_fused_kv_sz4, self._fused_kv_bias)
                return all_kv_flat.view(num_ctx, num_layers, 2, num_kv_heads, head_dim)
            wq = getattr(self, "_exl3_fused_kv_wq", None)
            if wq is None:
                return orig(self, context_states, num_ctx, num_layers, num_kv_heads, head_dim)
            import torch
            from . import w8a16_linear  # noqa: F401

            normed = self._normalize_context_states(context_states)
            all_kv_flat = torch.ops.exl3rocm.w8a16_g128_linear(normed, wq, self._exl3_fused_kv_sc, self._fused_kv_bias)
            return all_kv_flat.view(num_ctx, num_layers, 2, num_kv_heads, head_dim)

        _project_context_kv_token_major._exl3_dflash_int8 = True
        model_cls._project_context_kv_token_major = _project_context_kv_token_major

    if os.environ.get("EXL3_DFLASH_KV_FUSE", "1") == "0":
        return

    import torch
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding

    _register_dflash_qknorm_op()

    # 1. Fuse precompute_and_store_context_kv across all draft layers into 1 Triton kernel
    orig_pre = model_cls.precompute_and_store_context_kv
    if not getattr(orig_pre, "_exl3_kv_fuse", False):
        @functools.wraps(orig_pre)
        def precompute_and_store_context_kv(self, context_states, context_positions, context_slot_mapping=None):
            L = int(getattr(self, "_num_attn_layers", 0))
            slots, slot_layer_stride = _resolve_context_slots(context_slot_mapping, L)
            if (
                slots is not None
                and context_states.is_cuda
                and getattr(self, "_rope_is_neox", False)
                and getattr(self, "_rope_head_size", 0) == getattr(self, "_head_dim", -1)
                and getattr(self.layers[0].self_attn, "v_scale", None) is None
                and (getattr(self, "_head_dim", 0) & (getattr(self, "_head_dim", 0) - 1)) == 0
            ):
                attns = self._attn_layers
                lay0 = _kv_cache_layout(attns[0])
                if lay0 is not None and all(
                    _kv_cache_layout(a) == lay0 and a.kv_cache.dtype == attns[0].kv_cache.dtype
                    for a in attns[1:]
                ):
                    num_ctx = int(context_states.shape[0])
                    hd = int(self._head_dim)
                    nkv = int(self._num_kv_heads)
                    all_kv = self._project_context_kv_token_major(context_states, num_ctx, L, nkv, hd)
                    if all_kv.is_contiguous() and num_ctx > 0:
                        ptrs_key = tuple(a.kv_cache.data_ptr() for a in attns)
                        if getattr(self, "_exl3_ctx_cache_key", None) != ptrs_key:
                            if torch.cuda.is_current_stream_capturing():
                                return orig_pre(self, context_states, context_positions, context_slot_mapping)
                            self._exl3_ctx_cache_ptrs = torch.tensor(
                                ptrs_key, dtype=torch.int64, device=all_kv.device
                            )
                            self._exl3_ctx_cache_key = ptrs_key
                        triton, ctx_kernel, _ = _get_dflash_triton_kernels()
                        page, bs, hs, ts, kvs = lay0
                        ctx_kernel[(triton.cdiv(num_ctx, 4), L * nkv)](
                            all_kv,
                            self._k_norm_weights,
                            context_positions,
                            self._rope_cos_sin_cache,
                            self._exl3_ctx_cache_ptrs,
                            _typed_kv(attns[0]),
                            slots,
                            num_ctx,
                            int(slots.numel()),
                            int(slot_layer_stride),
                            bs, hs, ts, kvs,
                            LAYERS=L, HEADS=nkv, DIM=hd, HALF=hd // 2, PAGE=page, EPS=float(self._rms_norm_eps),
                            num_warps=4,
                        )
                        if not getattr(self, "_exl3_ctx_kv_logged", False):
                            self._exl3_ctx_kv_logged = True
                            logger.info(
                                "exl3rocm: EXL3_DFLASH_KV_FUSE=1: fused %d-layer DFlash2 context KV active (slot_layer_stride=%d)",
                                L, slot_layer_stride,
                            )
                        return
            return orig_pre(self, context_states, context_positions, context_slot_mapping)

        precompute_and_store_context_kv._exl3_kv_fuse = True
        model_cls.precompute_and_store_context_kv = precompute_and_store_context_kv

    # 2. Fuse DFlashQwen3Attention.forward: q_norm + k_norm + NeoX RoPE + KV write -> 1 Triton launch
    from vllm.model_executor.layers.attention.attention import unified_attention_with_output

    attn_cls = qwen3_dflash.DFlashQwen3Attention
    orig_attn_fwd = attn_cls.forward
    if not getattr(orig_attn_fwd, "_exl3_kv_fuse", False):
        @functools.wraps(orig_attn_fwd)
        def fused_attn_forward(self, positions, hidden_states):
            ok = self.__dict__.get("_exl3_qk_fuse_ok")
            if ok is None:
                rope = self.rotary_emb
                hd = int(self.head_dim)
                bname = self.attn.attn_backend.get_name()
                ok = (
                    bname in ("TRITON_ATTN", "ROCM_SEGMENTED_ATTN")
                    and not self.attn.attn_backend.forward_includes_kv_cache_update
                    and self.attn.kv_cache_dtype in _FUSED_KV_DTYPES
                    and self.attn.kv_sharing_target_layer_name is None
                    and getattr(self.attn.impl, "dcp_world_size", 1) == 1
                    and self.v_scale is None
                    and type(self.q_norm) is RMSNorm and self.q_norm.has_weight
                    and type(self.k_norm) is RMSNorm and self.k_norm.has_weight
                    and self.q_norm.variance_epsilon == self.k_norm.variance_epsilon
                    and isinstance(rope, RotaryEmbedding)
                    and rope.is_neox_style
                    and rope.rotary_dim == hd
                    and hd > 0 and (hd & (hd - 1)) == 0
                )
                self.__dict__["_exl3_qk_fuse_ok"] = ok
            if ok and hidden_states.is_cuda:
                qkv, _ = self.qkv_proj(hidden_states)
                q = torch.ops.exl3rocm.dflash_qknorm_rope_cache(
                    qkv,
                    self.q_norm.weight,
                    self.k_norm.weight,
                    self.rotary_emb.cos_sin_cache,
                    positions,
                    int(self.q_size),
                    float(self.q_norm.variance_epsilon),
                    self.attn.layer_name,
                )
                attn_out = torch.empty((q.shape[0], self.q_size), dtype=q.dtype, device=q.device)
                unified_attention_with_output(
                    q.view(-1, self.num_heads, self.head_dim),
                    None,
                    None,
                    attn_out.view(-1, self.num_heads, self.head_dim),
                    self.attn.layer_name,
                )
                if not getattr(attn_cls, "_exl3_qk_logged", False):
                    attn_cls._exl3_qk_logged = True
                    logger.info("exl3rocm: EXL3_DFLASH_KV_FUSE=1: fused DFlash2 query QK-norm + NeoX RoPE + KV write active")
                output, _ = self.o_proj(attn_out)
                return output
            return orig_attn_fwd(self, positions, hidden_states)

        fused_attn_forward._exl3_kv_fuse = True
        attn_cls.forward = fused_attn_forward


def _patch_dflash_swa_page_fit() -> None:
    """Backport upstream #70677 (542a4ceb): fit DFlash2 sliding-window draft pages inside the
    target's hybrid page (`mamba_page_size_padded`) so a draft page never pads target KV pages."""
    if os.environ.get("EXL3_DFLASH_SWA_PAGE_FIT", "1") == "0":
        return
    try:
        from vllm.model_executor.layers.attention import attention as attn_mod
    except Exception:
        return
    cls = attn_mod.Attention
    orig = cls.get_kv_cache_config
    if getattr(orig, "_exl3_swa_fit", False):
        return

    @functools.wraps(orig)
    def get_kv_cache_config(self, vllm_config):
        if (
            self.is_draft_layer
            and self.sliding_window is not None
            and not self.attn_backend.is_mla()
        ):
            hybrid_page = getattr(vllm_config.cache_config, "mamba_page_size_padded", None)
            if hybrid_page is not None:
                from vllm.v1.kv_cache_interface import AttentionSpec, get_kv_quant_mode

                block_size = vllm_config.cache_config.block_size
                quant_mode = get_kv_quant_mode(self.kv_cache_dtype)
                kv_cache_spec = self.attn_backend.customize_spec(
                    AttentionSpec(
                        block_size=1,
                        num_kv_heads=self.num_kv_heads,
                        head_size=self.head_size,
                        head_size_v=self.head_size_v,
                        dtype=self.kv_cache_torch_dtype,
                        kv_quant_mode=quant_mode,
                    )
                )
                sw_per_token = kv_cache_spec.real_page_size_bytes
                if sw_per_token * block_size > hybrid_page:
                    sw_block_size = attn_mod._largest_kernel_block_within(
                        self.attn_backend,
                        sw_per_token,
                        hybrid_page,
                        block_size,
                        kv_cache_spec,
                        divisor_of=block_size,
                        layer_name=self.layer_name,
                    )
                    if not getattr(cls, "_exl3_swa_fit_logged", False):
                        cls._exl3_swa_fit_logged = True
                        logger.info(
                            "exl3rocm: EXL3_DFLASH_SWA_PAGE_FIT=1: draft SWA layers use %d-token blocks "
                            "(%d B <= %d B hybrid page)",
                            sw_block_size, sw_block_size * sw_per_token, hybrid_page,
                        )
                    spec = AttentionSpec(
                        block_size=sw_block_size,
                        num_kv_heads=self.num_kv_heads,
                        head_size=self.head_size,
                        head_size_v=self.head_size_v,
                        dtype=self.kv_cache_torch_dtype,
                        kv_quant_mode=quant_mode,
                        page_size_padded=None if hybrid_page == sw_block_size * sw_per_token else hybrid_page,
                    )
                    spec_config = vllm_config.speculative_config
                    if spec_config is not None and spec_config.speculator_config.projects_context_kv:
                        return attn_mod.DFlashSlidingWindowManager.layer_config(
                            spec,
                            sliding_window=self.sliding_window,
                            num_speculative_tokens=vllm_config.num_speculative_tokens,
                            max_in_flight_steps=vllm_config.max_concurrent_batches,
                            num_lookahead_tokens=vllm_config.num_lookahead_tokens,
                        )
                    return attn_mod.SlidingWindowManager.layer_config(
                        spec, sliding_window=self.sliding_window
                    )
        return orig(self, vllm_config)

    get_kv_cache_config._exl3_swa_fit = True
    cls.get_kv_cache_config = get_kv_cache_config


def _patch_draft_kv_dtype() -> None:
    """``--speculative-config '{"kv_cache_dtype": ...}'`` names the drafter's KV format, but a drafter whose layers all have
    a sliding window still inherited the target's ``--kv-cache-dtype-skip-layers sliding_window`` and stayed fp16. Drop the
    target's skip list for the drafter when its format is set explicitly."""
    from vllm.config import get_current_vllm_config
    from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Attention as cls

    orig = cls.__init__
    if getattr(orig, "_exl3_draft_kv", False):
        return
    sig = inspect.signature(orig)

    @functools.wraps(orig)
    def __init__(self, *args, **kwargs):
        ba = sig.bind(self, *args, **kwargs)
        cc = ba.arguments.get("cache_config")
        spec = get_current_vllm_config().speculative_config
        if cc is not None and cc.kv_cache_dtype_skip_layers and spec is not None and spec.kv_cache_dtype is not None:
            cc = copy.copy(cc)
            cc.kv_cache_dtype_skip_layers = []
            ba.arguments["cache_config"] = cc
        orig(*ba.args, **ba.kwargs)

    __init__._exl3_draft_kv = True
    cls.__init__ = __init__


def _keep_offload_window(cfg, vllm_config):
    """KV offload to host RAM: back one more prefix-cache step of the drafter's window.
    vLLM backs (and so stores) only the drafter blocks a request of L tokens can read, from L - window on, but the
    offloading connector asks for the full window below the hit, which lies up to one block-size step below L. That
    lookup always missed, so no conversation was ever restored from RAM while a DFlash drafter was loaded."""
    from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager

    params = getattr(getattr(cfg, "manager_config", None), "params", None)
    if vllm_config.kv_transfer_config is None or not isinstance(params, DFlashSlidingWindowManager.Params):
        return cfg
    # tail_tokens = window + num_speculative_tokens * max_in_flight_steps, the only use of num_speculative_tokens
    extra = vllm_config.cache_config.block_size + 16
    n = params.num_speculative_tokens + -(-extra // params.max_in_flight_steps)
    return dataclasses.replace(cfg, manager_config=cfg.manager_config.replace_params(num_speculative_tokens=n))


def _patch_offload_store_mask() -> None:
    """Second half of _keep_offload_window: store the extra step too. The store mask keeps only what a request ending
    at the boundary itself reads; widen it by the margin _keep_offload_window put into the tail (none = unchanged)."""
    from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager as M

    orig = M.reachable_block_mask.__func__
    if getattr(orig, "_exl3_offload_window", False):
        return

    @functools.wraps(orig)
    def reachable_block_mask(cls, start_block, end_block, alignment_tokens, block_size, manager_config, *args, **kwargs):
        params = manager_config.params
        margin = params.tail_tokens - params.sliding_window
        if alignment_tokens is not None and margin >= alignment_tokens + 16:
            manager_config = manager_config.replace_params(sliding_window=params.sliding_window + alignment_tokens + 16)
        return orig(cls, start_block, end_block, alignment_tokens, block_size, manager_config, *args, **kwargs)

    reachable_block_mask._exl3_offload_window = True
    M.reachable_block_mask = classmethod(reachable_block_mask)


def _patch_draft_window_shared_page() -> None:
    """Quantized target KV with fp16 window layers (--kv-cache-dtype-skip-layers sliding_window) shares one page size.
    vLLM sizes the target's window blocks to fit that page but gives a drafter's window layers the primary block size,
    and then pads every page up to the drafter's: with Muse Glimmer (int4, 272 bytes/token) and its drafter (4 KiB/token)
    256k of context asked for 13.4 GiB instead of ~1.2. Give the drafter's window layers a smaller block that fits the
    shared page (needs --block-size 256 there). ``EXL3_DRAFT_SHARED_PAGE=0`` disables."""
    if os.environ.get("EXL3_DRAFT_SHARED_PAGE", "1") == "0":
        return
    from vllm.model_executor.layers.attention.attention import Attention

    orig = Attention.get_kv_cache_config
    if getattr(orig, "_exl3_shared_page", False):
        return

    @functools.wraps(orig)
    def get_kv_cache_config(self, vllm_config):
        cfg = _keep_offload_window(orig(self, vllm_config), vllm_config)
        shared = vllm_config.cache_config.skip_page_size_padded
        spec = getattr(cfg, "spec", None)
        if not (shared and spec is not None and getattr(self, "is_draft_layer", False) and self.sliding_window is not None):
            return cfg
        per_token = spec.real_page_size_bytes // spec.block_size
        block = shared // per_token // 16 * 16  # kernel blocks are multiples of 16
        if block < 16 or spec.block_size <= block:
            return cfg
        while spec.block_size % block:
            block -= 16
        padded = None if block * per_token == shared else shared
        return dataclasses.replace(cfg, spec=dataclasses.replace(spec, block_size=block, page_size_padded=padded))

    get_kv_cache_config._exl3_shared_page = True
    Attention.get_kv_cache_config = get_kv_cache_config


def _patch_dflash_ctx_limit_slot() -> None:
    """Backport upstream #71874 (91413427): never assign a writable KV slot to a DFlash query
    position at or past `max_model_len` (prevents overwriting an earlier clamped block)."""
    if os.environ.get("EXL3_UPSTREAM_FIXES", "1") == "0":
        return
    try:
        from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dsp
        from . import upstream_fixes
    except Exception:
        return
    upstream_fixes.patch_triton_kernel_source(
        dsp,
        "_prepare_dflash_inputs_kernel",
        "q_resident = is_query & (q_block_id != 0)",
        "q_resident = is_query & (q_block_id != 0) & (query_pos < max_model_len)",
        tag="dflash_ctx_limit_slot",
    )


def _patch_dflash2_draft_vocab() -> None:
    """Score only the target lm_head's pruned draft vocab groups in ``DFlash2Qwen3ForCausalLM.compute_candidates``
    and map the top-k candidate indices back to global vocabulary IDs for ``CandidateSelector``.
    Saves ~66% of DFlash2's lm_head + topk time (~0.7 ms/step at N=5). ``EXL3_DFLASH_DRAFT_VOCAB=0`` disables."""
    if os.environ.get("EXL3_DFLASH_DRAFT_VOCAB", "1") == "0":
        return
    if os.environ.get("EXL3_DRAFT_VOCAB_BLOCKS", "640") == "0":
        return
    try:
        from vllm.model_executor.models import qwen3_dflash2
    except Exception:
        return
    import torch

    from . import plugin

    cls = qwen3_dflash2.DFlash2Qwen3ForCausalLM
    orig = getattr(cls, "compute_candidates", None)
    if orig is None or getattr(orig, "_exl3_dflash_dv", False):
        return

    @functools.wraps(orig)
    def compute_candidates(self, hidden_states):
        lm = self.lm_head
        lp = self.candidate_logits_processor
        if (
            getattr(lm, "exl3_draft_groups", None) is None
            or getattr(lm, "tp_size", 1) != 1
            or (lp.scale <= 0.0 and lp.scale != 1.0)
        ):
            return orig(self, hidden_states)
        from . import ops  # noqa: F401

        sub = plugin._draft_logits(lm, hidden_states)
        cols = lm.exl3_draft_cols
        vocab = lp.org_vocab_size
        if sum(lm.exl3_n) > vocab:
            sub = sub.masked_fill((cols >= vocab)[None, :], float("-inf"))
        k = self.model.candidate_selector.top_k
        values, local_ids = torch.topk(sub, k, dim=-1)
        ids = cols[local_ids].to(torch.int64)
        values = values.float()
        if lp.scale != 1.0:
            values = values * lp.scale
        if lp.soft_cap is not None:
            values = torch.tanh(values / lp.soft_cap) * lp.soft_cap
        return ids, values

    compute_candidates._exl3_dflash_dv = True
    cls.compute_candidates = compute_candidates


def _residual_scale_fix() -> None:
    """Run a bf16-trained DFlash drafter in fp16 (the target's dtype) without overflow.

    The Qwen4 DFlash2 drafter's layer-0 MLP produces activations past fp16's 65504 (its down_proj
    input reaches ~7e3; the output overflows to inf/NaN, so every draft is rejected). Every residual
    contribution of a DFlash layer is linear in its o_proj / down_proj output (the grouped-conv
    ``finish`` is linear in its input) and every norm on the residual stream is an RMSNorm, so the
    whole residual stream can carry a constant factor 1/s exactly: scale the input embeddings, the
    o_proj and down_proj weights by 1/s and the residual norms' epsilon by 1/s^2. The final norm
    removes the factor before the candidate head. ``EXL3_DFLASH_SCALE`` (default 64; 1 = off)."""
    scale = float(os.environ.get("EXL3_DFLASH_SCALE", "64") or 1)
    from vllm.model_executor.models import qwen3_dflash
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dsp

    model_cls = qwen3_dflash.DFlashQwen3Model
    if not getattr(model_cls.forward, "_exl3_dflash", False):
        orig_fwd = model_cls.forward

        @functools.wraps(orig_fwd)
        def forward(self, input_ids, positions, input_embeds=None):
            s = getattr(self, "_exl3_residual_scale", 1.0)
            if s != 1.0:
                if input_embeds is None:
                    input_embeds = self.embed_input_ids(input_ids)
                input_embeds = input_embeds * (1.0 / s)
            return orig_fwd(self, input_ids, positions, input_embeds)

        forward._exl3_dflash = True
        model_cls.forward = forward

    _patch_dflash_context_kv()

    spec_cls = dsp.DFlashSpeculator
    if getattr(spec_cls.load_model, "_exl3_dflash", False):
        return
    orig_load = spec_cls.load_model

    @functools.wraps(orig_load)
    def load_model(self, target_model):
        orig_load(self, target_model)
        _host_codebooks(self.model)
        _apply_residual_scale(self.model, model_cls, scale)
        _quantize_dflash_drafter(self.model)

    load_model._exl3_dflash = True
    spec_cls.load_model = load_model

    if os.environ.get("EXL3_DFLASH_KV_FUSE", "1") != "0" and not getattr(spec_cls.capture, "_exl3_ctx_ptrs", False):
        orig_capture = spec_cls.capture

        @functools.wraps(orig_capture)
        def capture(self):
            import torch

            inner = getattr(self.model, "model", None)
            attns = getattr(inner, "_attn_layers", None)
            if attns and all(isinstance(getattr(a, "kv_cache", None), torch.Tensor) and a.kv_cache.numel() > 0 for a in attns):
                ptrs_key = tuple(a.kv_cache.data_ptr() for a in attns)
                inner._exl3_ctx_cache_ptrs = torch.tensor(ptrs_key, dtype=torch.int64, device=attns[0].kv_cache.device)
                inner._exl3_ctx_cache_key = ptrs_key
            return orig_capture(self)

        capture._exl3_ctx_ptrs = True
        spec_cls.capture = capture


def install() -> None:
    if os.environ.get("EXL3_DFLASH_TAPS", "1") == "0":
        return
    try:
        from vllm.models.qwen4_exp.amd import model as m
    except Exception as e:  # not a ROCm build, or a vLLM without Qwen4
        logger.debug("exl3rocm: DFlash taps not installed: %s", e)
        return
    _allow_dflash_method()
    _drafter_placeholders()
    _stage_large_drafter_linears()
    _residual_scale_fix()
    _patch_dflash2_draft_vocab()
    _patch_dflash_swa_page_fit()
    _patch_dflash_ctx_limit_slot()
    _patch_draft_window_shared_page()
    _patch_draft_kv_dtype()
    _patch_offload_store_mask()
    for cls in (m.Qwen4ExpForCausalLM, m.Qwen4ExpForConditionalGeneration):
        if getattr(cls.forward, "_exl3_dflash", False):
            continue
        cls.supports_eagle3 = True
        cls.has_own_lm_head = False
        cls.has_own_embed_tokens = False
        cls.set_aux_hidden_state_layers = set_aux_hidden_state_layers
        cls.get_eagle3_default_aux_hidden_state_layers = get_eagle3_default_aux_hidden_state_layers
        cls.forward = _wrap_forward(cls.forward)
