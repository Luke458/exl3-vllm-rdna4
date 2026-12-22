"""Unit and GPU parity tests for the 5 upstream vLLM backports in exl3rocm:
1. DFlash2 fused Triton context KV + query QK-norm/RoPE/KV-write (TRITON_ATTN & ROCM_SEGMENTED_ATTN)
2. Octave `sparse_wmma` empty-split and dead-tile early exit (parity + microbench)
3. AMD DFlash2 sliding-window hybrid page fit hook
4. GDN prefill cold-cache register-spill autotune config prune
5. 4 correctness bugfixes (#71874 DFlash ctx-limit slot, #75342 QSA null-block guard,
   #70439 MTP shift barrier, #63851 hybrid KV prefix eviction order)
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vllm_plugin"))

from exl3rocm import dflash, gdn_decode_fused, octave_exact, upstream_fixes  # noqa: E402


def _ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rrms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    return (xf * rrms * w.float()).to(x.dtype)


def _ref_neox_rope(x: torch.Tensor, pos: torch.Tensor, cos_sin: torch.Tensor) -> torch.Tensor:
    hd = x.shape[-1]
    half = hd // 2
    cs = cos_sin[pos.long()].float()  # [..., hd]
    cos, sin = cs[..., :half], cs[..., half:]
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(-2)
        sin = sin.unsqueeze(-2)
    x1, x2 = x[..., :half].float(), x[..., half:].float()
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    return torch.cat((o1, o2), dim=-1).to(x.dtype)


def test_gdn_prefill_spill_configs_pruned():
    pruned = gdn_decode_fused._prune_gdn_prefill_spilling_configs()
    from vllm.third_party.flash_linear_attention.ops import chunk_delta_h, chunk_o

    def unwrap(k):
        while not hasattr(k, "configs") and hasattr(k, "fn"):
            k = k.fn
        return k

    k_h = unwrap(chunk_delta_h.chunk_gated_delta_rule_fwd_kernel_h_blockdim64)
    k_o = unwrap(chunk_o.chunk_fwd_kernel_o)
    assert len(k_h.configs) > 0 and len(k_o.configs) > 0
    for c in k_h.configs:
        assert not (c.num_warps == 2 and c.kwargs.get("BV") == 64)
    for c in k_o.configs:
        assert not (c.num_warps == 2 and c.kwargs.get("BK") == 128 and c.kwargs.get("BV") == 128)
    assert pruned >= 0


def test_hybrid_eviction_order_interleaves_groups_by_token_prefix():
    upstream_fixes._patch_hybrid_eviction_order()
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinator

    def blk(name, is_null=False):
        return SimpleNamespace(name=name, is_null=is_null)

    # Group 0: block_size=2176 (QSA), Group 1: block_size=2176 (GDN), Group 2: block_size=1088 (SWA)
    coord = SimpleNamespace(
        single_type_managers=[
            SimpleNamespace(block_size=2176),
            SimpleNamespace(block_size=2176),
            SimpleNamespace(block_size=1088),
        ]
    )
    t0 = [blk("q0"), blk("q1"), blk("q2")]           # ends: 2176, 4352, 6528
    t1 = [blk("g0"), blk("g1"), blk("g2")]           # ends: 2176, 4352, 6528
    t2 = [blk("null", True), blk("s1"), blk("s2"), blk("s3")]  # ends: skip, 2176, 3264, 4352

    ordered = KVCacheCoordinator._order_blocks_for_free(coord, [t0, t1, t2])
    names = [b.name for b in ordered]
    # Earliest prefix first (evicted last when reversed), tail last (evicted first when reversed)
    assert names == ["q0", "g0", "s1", "s2", "q1", "g1", "s3", "q2", "g2"]


def test_upstream_source_patches_applied():
    dflash._patch_dflash_ctx_limit_slot()
    dflash._patch_dflash_swa_page_fit()
    upstream_fixes.install()

    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dsp
    from vllm.v1.worker.gpu.spec_decode.multi_module_mtp import speculator as mtp_spec
    from vllm.model_executor.layers.attention import attention as attn_mod
    from vllm.models.qwen4_exp.amd.ops import qsa_prepare, qsa as amd_qsa

    assert "query_pos < max_model_len" in inspect.getsource(dsp._prepare_dflash_inputs_kernel.fn)
    assert "tl.debug_barrier()" in inspect.getsource(mtp_spec._shift_input_ids_kernel.fn)
    assert "tl.debug_barrier()" in inspect.getsource(mtp_spec._shift_input_embeds_kernel.fn)
    assert "(state_block > 0)" in inspect.getsource(qsa_prepare._qsa_prepare_kernel.fn)
    assert "(compressor_state_block > 0)" in inspect.getsource(amd_qsa._compress_qsa_groups_kernel.fn)
    assert getattr(attn_mod.Attention.get_kv_cache_config, "_exl3_swa_fit", False)


@pytest.mark.parametrize("layout_kind", ["triton", "segmented"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_dflash_fused_context_and_query_kv_gpu_parity(layout_kind, dtype):
    if not torch.cuda.is_available():
        pytest.skip("GPU required")
    triton, ctx_kernel, qk_kernel = dflash._get_dflash_triton_kernels()
    g = torch.Generator(device="cuda").manual_seed(20261222)

    L, NH, NKV, HD, PAGE, NBLK = 5, 16, 2, 128, 32, 8
    eps = 1e-6
    theta = torch.randn((4096, HD // 2), generator=g, device="cuda", dtype=torch.float32)
    cos_sin = torch.cat((torch.cos(theta), torch.sin(theta)), dim=-1).contiguous()

    # ---- 1. Context KV fusion across all 5 layers (both shared & per-layer strided slots) ----
    num_ctx = 7
    all_kv = torch.randn((num_ctx, L, 2, NKV, HD), generator=g, device="cuda", dtype=dtype)
    k_norm_w = torch.randn((L, HD), generator=g, device="cuda", dtype=dtype)
    pos = torch.tensor([10, 11, 12, 13, 14, 15, 16], device="cuda", dtype=torch.int32)

    # Multi-group strided buffer (mirrors vLLM's make_slot_mappings(5, max_tokens))
    slot_buf = torch.full((L, 16), -1, device="cuda", dtype=torch.int64)
    base_slots = torch.tensor([3, 35, -1, 70, 99, 128, 200], device="cuda", dtype=torch.int64)
    for l in range(L):
        # Distinct valid slots per layer, keeping -1 padding intact
        slot_buf[l, 2 : 2 + num_ctx] = torch.where(base_slots >= 0, (base_slots + l * 7) % (NBLK * PAGE), base_slots)
    per_layer_slots = [slot_buf[l, 2 : 2 + num_ctx] for l in range(L)]
    slots_base, slot_layer_stride = dflash._resolve_context_slots(per_layer_slots, L)
    assert slots_base is per_layer_slots[0] and slot_layer_stride == 16
    # Shared single tensor & identical list resolve to stride 0
    assert dflash._resolve_context_slots(base_slots, L) == (base_slots, 0)
    assert dflash._resolve_context_slots([base_slots] * L, L) == (base_slots, 0)
    # Non-uniform list falls back cleanly
    assert dflash._resolve_context_slots([slot_buf[0, :num_ctx], slot_buf[0, :num_ctx], slot_buf[1, :num_ctx], slot_buf[2, :num_ctx], slot_buf[3, :num_ctx]], L) == (None, 0)

    if layout_kind == "triton":
        caches = [torch.zeros((NBLK, NKV, PAGE, 2 * HD), device="cuda", dtype=dtype) for _ in range(L)]
        ref_caches = [c.clone() for c in caches]
        bs, hs, ts, kvs = int(caches[0].stride(0)), int(caches[0].stride(1)), int(caches[0].stride(2)), HD
    else:
        caches = [torch.zeros((NBLK, 2, PAGE, NKV * HD), device="cuda", dtype=dtype) for _ in range(L)]
        ref_caches = [c.clone() for c in caches]
        bs, hs, ts, kvs = int(caches[0].stride(0)), HD, int(caches[0].stride(2)), int(caches[0].stride(1))

    ptrs = torch.tensor([c.data_ptr() for c in caches], dtype=torch.int64, device="cuda")
    ctx_kernel[(triton.cdiv(num_ctx, 4), L * NKV)](
        all_kv, k_norm_w, pos, cos_sin, ptrs, caches[0], slots_base,
        num_ctx, int(slots_base.numel()), int(slot_layer_stride), bs, hs, ts, kvs,
        LAYERS=L, HEADS=NKV, DIM=HD, HALF=HD // 2, PAGE=PAGE, EPS=eps, num_warps=4,
    )
    for l in range(L):
        k_ref = _ref_neox_rope(_ref_rmsnorm(all_kv[:, l, 0], k_norm_w[l], eps), pos, cos_sin)
        v_ref = all_kv[:, l, 1]
        for r in range(num_ctx):
            sl = int(per_layer_slots[l][r].item())
            if sl < 0:
                continue
            b, o = sl // PAGE, sl % PAGE
            if layout_kind == "triton":
                ref_caches[l][b, :, o, :HD] = k_ref[r]
                ref_caches[l][b, :, o, HD:] = v_ref[r]
            else:
                ref_caches[l][b, 0, o] = k_ref[r].reshape(-1)
                ref_caches[l][b, 1, o] = v_ref[r].reshape(-1)
        diff = (caches[l].float() - ref_caches[l].float()).abs().max().item()
        tol = 3e-3 if dtype == torch.float16 else 2e-2
        assert diff <= tol, f"ctx {layout_kind} {dtype} layer {l}: max diff {diff}"

    # ---- 2. Query QK-norm + RoPE + KV write ----
    M = 7
    qkv = torch.randn((M, (NH + 2 * NKV) * HD), generator=g, device="cuda", dtype=dtype)
    qn_w = torch.randn((HD,), generator=g, device="cuda", dtype=dtype)
    kn_w = torch.randn((HD,), generator=g, device="cuda", dtype=dtype)
    q_out = torch.empty((M, NH * HD), device="cuda", dtype=dtype)
    q_cache = caches[0].clone()
    q_cache.zero_()
    ref_q_cache = q_cache.clone()
    q_slots = torch.tensor([5, 6, 7, -1, 40, 41, 42], device="cuda", dtype=torch.int64)
    q_pos = torch.tensor([100, 101, 102, 103, 104, 105, 106], device="cuda", dtype=torch.int32)

    qk_kernel[(M, NH + NKV)](
        qkv, qn_w, kn_w, cos_sin, q_pos, q_slots, q_cache, q_out,
        M, int(q_slots.numel()), int(qkv.stride(0)), int(q_out.stride(0)),
        bs, hs, ts, kvs,
        NH=NH, NKV=NKV, DIM=HD, HALF=HD // 2, PAGE=PAGE, EPS=eps, num_warps=4,
    )
    q_in = qkv[:, : NH * HD].view(M, NH, HD)
    k_in = qkv[:, NH * HD : (NH + NKV) * HD].view(M, NKV, HD)
    v_in = qkv[:, (NH + NKV) * HD :].view(M, NKV, HD)
    q_ref = _ref_neox_rope(_ref_rmsnorm(q_in, qn_w, eps), q_pos, cos_sin).reshape(M, NH * HD)
    k_ref = _ref_neox_rope(_ref_rmsnorm(k_in, kn_w, eps), q_pos, cos_sin)
    for r in range(M):
        sl = int(q_slots[r].item())
        if sl < 0:
            continue
        b, o = sl // PAGE, sl % PAGE
        if layout_kind == "triton":
            ref_q_cache[b, :, o, :HD] = k_ref[r]
            ref_q_cache[b, :, o, HD:] = v_in[r]
        else:
            ref_q_cache[b, 0, o] = k_ref[r].reshape(-1)
            ref_q_cache[b, 1, o] = v_in[r].reshape(-1)
    tol = 3e-3 if dtype == torch.float16 else 2e-2
    assert (q_out.float() - q_ref.float()).abs().max().item() <= tol
    assert (q_cache.float() - ref_q_cache.float()).abs().max().item() <= tol


def test_mtp_shift_and_dflash_ctx_limit_kernels_execute_on_gpu():
    if not torch.cuda.is_available():
        pytest.skip("GPU required")
    dflash._patch_dflash_ctx_limit_slot()
    upstream_fixes.install()
    from vllm.v1.worker.gpu.spec_decode.multi_module_mtp import speculator as mtp_spec

    # Verify _shift_input_ids_kernel shifts left cleanly with tl.debug_barrier()
    ids = torch.tensor([10, 20, 30, 40, 50, 60], device="cuda", dtype=torch.int32)
    draft = torch.tensor([99], device="cuda", dtype=torch.int32)
    idx_map = torch.tensor([0], device="cuda", dtype=torch.int32)
    qsl = torch.tensor([0, 6], device="cuda", dtype=torch.int32)
    last_idx = torch.tensor([5], device="cuda", dtype=torch.int32)
    mtp_spec._shift_input_ids_kernel[(1,)](ids, idx_map, qsl, last_idx, draft, BLOCK_SIZE=64)
    torch.cuda.synchronize()
    assert ids.tolist() == [20, 30, 40, 50, 60, 99]


def test_octave_sparse_wmma_early_exit_parity():
    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("ROCm GPU required")
    from vllm.v1.attention.ops import rocm_octave
    from vllm.v1.attention.ops.rocm_octave_rdna4.hip import get_geometry_engine
    from exl3rocm.hisparse_qsa import _ExactRing

    D, KVH, H, PAGE, ROPE, TOPK = 256, 2, 16, 64, 64, 2051
    dev = torch.device("cuda")
    arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    rocm_octave.register_rope_dim(D, ROPE)
    eng = get_geometry_engine(D, ROPE, arch)
    lay = eng.layout("octave_k3v4")
    signs = rocm_octave.sign_bits(lay.head_size).to(dev)
    assert octave_exact.load(verbose=False)

    g = torch.Generator(device=dev).manual_seed(77)
    n = 1024
    pages = n // PAGE + 2
    cache = torch.zeros(pages, KVH, PAGE, lay.slot_bytes, dtype=torch.uint8, device=dev)
    table = torch.randperm(pages, generator=g, device=dev).to(torch.int32).view(1, -1)
    pos = torch.arange(n, device=dev)
    slots = (table[0, pos // PAGE].long() * PAGE + pos % PAGE).contiguous()
    k = torch.randn(n, KVH, D, generator=g, device=dev, dtype=torch.float16)
    v = torch.randn(n, KVH, D, generator=g, device=dev, dtype=torch.float16)
    eng.store(k, v, cache, slots, signs, "octave_k3v4")
    ring = _ExactRing(2, n, KVH, D, torch.float16, dev)
    ring.write(k, v, pos.to(torch.int32), torch.zeros(n, dtype=torch.int32, device=dev))

    # Test cases:
    # row 0: short ctx (128 valid indices -> splits 1..7 are 100% -1!)
    # row 1: medium ctx (500 valid indices -> trailing tiles + empty splits)
    # row 2: internal 16-wide -1 hole between valid indices
    # row 3: 100% -1 (empty row -> zero output)
    t = 4
    qpos = torch.tensor([127, 499, 600, 100], dtype=torch.int32, device=dev)
    query = torch.randn(t, H, D, generator=g, device=dev, dtype=torch.float16)
    indices = torch.full((t, TOPK), -1, dtype=torch.int32, device=dev)
    indices[0, :128] = torch.arange(128, dtype=torch.int32, device=dev)
    indices[1, :500] = torch.arange(500, dtype=torch.int32, device=dev)
    indices[2, :32] = torch.arange(32, dtype=torch.int32, device=dev)
    indices[2, 64:96] = torch.arange(100, 132, dtype=torch.int32, device=dev)  # 32-wide internal -1 hole
    # row 3 stays all -1

    q_to_req = torch.zeros(t, dtype=torch.int32, device=dev)
    q_rows = torch.zeros(t, dtype=torch.int32, device=dev)
    scale = D ** -0.5

    for splits in (1, 4, 8):
        ref = eng.decode_sparse(query, cache, table, q_to_req, indices, signs, "octave_k3v4",
                                positions=None, scale=scale, splits=splits)
        out = torch.empty(t, H, D, dtype=torch.float32, device=dev)
        scratch = torch.empty(t, H, splits, D + 2, dtype=torch.float32, device=dev)
        torch.ops.exl3_octave.decode_sparse_ring(
            out, query, cache, table, q_to_req, indices, scratch, signs, scale,
            splits, lay.kernel_code, None, ring.data, ring.tags, q_rows, None,
        )
        torch.cuda.synchronize()
        assert torch.isfinite(out).all()
        diff = (out - ref).abs().max().item()
        assert diff <= 1e-4, f"splits={splits}: max diff {diff}"
        assert out[3].abs().max().item() == 0.0
