"""Tests for Qwen4 PLE optimizations in exl3rocm.qwen4_ngram:
- CPU vs GPU bit-exact parity of `compute_ple_ngram_ids_cpu` against vLLM's Triton `ple_ngram_ids`
- Double-buffered async prefill lookahead hit/miss behavior and exact staging parity
- Compact `int8row` (`130 B/row`) sidecar quantization, detection, and fused GPU gather-dequant parity
"""
from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vllm_plugin"))

from exl3rocm import qwen4_ngram as qn  # noqa: E402


def test_cpu_ngram_hash_matches_gpu_ple_ngram_ids_bitexact():
    if not torch.cuda.is_available():
        pytest.skip("GPU required")
    from vllm.models.qwen4_exp.common.ops.ple import ple_ngram_ids

    rng = np.random.default_rng(20261221)
    # Real Qwen4-like large prime multipliers (trigger int64 wraparound), 16 heads (2-gram + 3-gram)
    mult = np.array([1000000007, 1000000009, 265443576113], dtype=np.int64)
    sizes = np.array([10000224] * 16, dtype=np.int64)
    offsets = np.cumsum(np.concatenate([[0], sizes[:-1]])).astype(np.int64)
    eos_id = 248044
    hpn = 8

    for T, ctx_vals in [
        (1, [eos_id, eos_id]),
        (2, [eos_id, 42]),
        (7, [eos_id, 100]),
        (1024, [12345, 67890]),
        (1024, [eos_id, eos_id]),
        (513, [248044, 17]),
    ]:
        toks = rng.integers(0, 248320, size=T, dtype=np.int32)
        # Inject EOS tokens mid-chunk to verify EOS boundary propagation
        if T >= 10:
            toks[0] = eos_id
            toks[5] = eos_id
            toks[T // 2] = eos_id
        ctx = np.array(ctx_vals, dtype=np.int32)

        cpu_ids = qn.compute_ple_ngram_ids_cpu(toks, ctx, mult, sizes, offsets, eos_id, hpn)

        gpu_out = torch.empty((T, 16), dtype=torch.int64, device="cuda")
        ple_ngram_ids(
            input_ids=torch.from_numpy(toks).cuda(),
            query_start_loc=torch.tensor([0, T], dtype=torch.int32, device="cuda"),
            ngram_context=torch.from_numpy(ctx[None, :]).cuda(),
            layer_multipliers=torch.from_numpy(mult).cuda(),
            ngram_heads_vocab_sizes=torch.from_numpy(sizes).cuda(),
            ngram_heads_offsets=torch.from_numpy(offsets).cuda(),
            eos_token_id=eos_id,
            heads_per_ngram=hpn,
            output=gpu_out,
        )
        torch.cuda.synchronize()
        assert np.array_equal(cpu_ids, gpu_out.cpu().numpy()), f"Mismatch for T={T}, ctx={ctx_vals}"


def test_int8_sidecar_roundtrip_and_gpu_gather_dequant(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("GPU required")
    sys.path.insert(0, str(ROOT / "vllm_plugin" / "tools"))
    import quantize_ple_int8 as qtool

    rng = torch.Generator().manual_seed(7)
    num_rows, dim = 2048, 128
    bf16 = (torch.randn((num_rows, dim), generator=rng) * 0.25).to(torch.bfloat16)
    packed = qtool.quantize_rows_int8(bf16)  # [2048, 130] uint8

    # Write a minimal valid sidecar safetensors file
    sidecar = tmp_path / qn._INT8_SIDECAR_NAME
    hdr = {
        "__metadata__": {
            "format": qn._INT8_FORMAT,
            "row_dim": str(dim),
            "row_bytes": str(dim + 2),
            "num_rows": str(num_rows),
        },
        "ple_int8_rows": {
            "dtype": "U8",
            "shape": [num_rows, dim + 2],
            "data_offsets": [0, packed.nbytes],
        },
    }
    hb = json.dumps(hdr).encode()
    with open(sidecar, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(packed.tobytes())

    found = qn.find_int8_sidecar([str(tmp_path)], num_rows, dim)
    assert found is not None
    sc_path, sc_off, sc_rb = found
    assert sc_rb == 130

    src = qn.ShardedRowSource([(sc_path, sc_off, num_rows)], sc_rb)
    # Gather a realistic batch with duplicates via both foreground and background paths
    ids = torch.randint(0, num_rows, (4096,), generator=rng, dtype=torch.int64)
    u_np, inv_np = np.unique(ids.numpy(), return_inverse=True)
    uids = torch.from_numpy(u_np)
    inv = torch.from_numpy(inv_np).cuda()
    rows_fg = torch.empty((uids.numel(), sc_rb), dtype=torch.uint8)
    rows_bg = torch.empty((uids.numel(), sc_rb), dtype=torch.uint8)
    src.gather_sorted(uids, rows_fg, background=False)
    src.gather_sorted(uids, rows_bg, background=True)
    assert torch.equal(rows_fg, rows_bg)

    out_gpu = torch.empty((ids.numel(), dim), dtype=torch.bfloat16, device="cuda")
    qn._ple_int8_gather_dequant_gpu(rows_fg.cuda(), inv, out_gpu, dim)
    torch.cuda.synchronize()

    # Exact comparison against CPU int8row dequant + accuracy vs original bf16
    raw_ref = packed[ids.numpy()]
    q = raw_ref[:, :dim].view(np.int8).astype(np.float32)
    sc = raw_ref[:, dim:].copy().view(np.float16).astype(np.float32)
    expected = torch.from_numpy(q * sc).to(torch.bfloat16)
    assert torch.equal(out_gpu.cpu().view(torch.int16), expected.view(torch.int16))

    orig = bf16[ids].float()
    rel_l2 = (orig - out_gpu.cpu().float()).norm() / orig.norm()
    assert rel_l2 < 0.015


def test_real_checkpoint_multi_chunk_lookahead_exact():
    """Verify end-to-end multi-chunk lookahead matches synchronous GPU staging bit-for-bit on the real checkpoint."""
    if not torch.cuda.is_available():
        pytest.skip("GPU required")
    ng = Path(os.environ.get("MODEL_DIR", Path.home() / "models/qwen4-35b-a3b-unbound-exl3-16gb")) / "ngram_embedding.safetensors"
    if not ng.is_file():
        pytest.skip("Unbound EXL3 checkpoint not present")
    from vllm.models.qwen4_exp.common.ops.ple import ple_ngram_ids

    locs = qn.read_safetensors_header(str(ng))
    pfx = "model.language_model.layers.1.ple.ple_embedding"
    with open(ng, "rb") as f:
        def _read_i64(k):
            loc = locs[k]
            f.seek(loc.start)
            return np.frombuffer(f.read(loc.end - loc.start), dtype=np.int64).copy()
        mult = _read_i64(f"{pfx}.layer_multipliers")
        sizes = _read_i64(f"{pfx}.ngram_heads_vocab_sizes")
        offs = _read_i64(f"{pfx}.ngram_heads_offsets")
    shards = []
    for i in range(128):
        loc = locs[f"{pfx}.ngram_embedding.shard_{i}.weight"]
        shards.append((loc.path, loc.start, int(loc.shape[0])))

    src = qn.ShardedRowSource(shards, 256)
    rng = np.random.default_rng(123)
    prompt = rng.integers(0, 248320, size=2560, dtype=np.int32)
    eos_id = 248044

    # Compare 3 chunks (1024, 1024, 512): CPU lookahead ids vs GPU ple_ngram_ids
    for start, L in [(0, 1024), (1024, 1024), (2048, 512)]:
        ctx = np.array(
            [int(prompt[start - 2]) if start >= 2 else eos_id, int(prompt[start - 1]) if start >= 1 else eos_id],
            dtype=np.int32,
        )
        toks = prompt[start : start + L]
        cpu_ids = qn.compute_ple_ngram_ids_cpu(toks, ctx, mult, sizes, offs, eos_id, 8)
        gpu_ids = torch.empty((L, 16), dtype=torch.int64, device="cuda")
        ple_ngram_ids(
            input_ids=torch.from_numpy(toks).cuda(),
            query_start_loc=torch.tensor([0, L], dtype=torch.int32, device="cuda"),
            ngram_context=torch.from_numpy(ctx[None, :]).cuda(),
            layer_multipliers=torch.from_numpy(mult).cuda(),
            ngram_heads_vocab_sizes=torch.from_numpy(sizes).cuda(),
            ngram_heads_offsets=torch.from_numpy(offs).cuda(),
            eos_token_id=eos_id,
            heads_per_ngram=8,
            output=gpu_ids,
        )
        torch.cuda.synchronize()
        assert np.array_equal(cpu_ids, gpu_ids.cpu().numpy())
        # Verify background gather matches foreground gather byte-for-byte
        u = torch.from_numpy(np.unique(cpu_ids.reshape(-1)))
        fg = torch.empty((u.numel(), 256), dtype=torch.uint8)
        bg = torch.empty((u.numel(), 256), dtype=torch.uint8)
        src.gather_sorted(u, fg, background=False)
        src.gather_sorted(u, bg, background=True)
        assert torch.equal(fg, bg)


def test_page_cache_embedding_lookahead_pingpong_hit_and_miss(tmp_path):
    """Exercise Qwen4ExpPLEPageCacheEmbedding double-buffered lookahead hits, misses, and bit-exact staging."""
    if not torch.cuda.is_available():
        pytest.skip("GPU required")
    from vllm.models.qwen4_exp.common.ops.ple import ple_ngram_ids

    num_rows, dim, heads = 4096, 128, 16
    rng = torch.Generator().manual_seed(99)
    raw = (torch.randn((num_rows, dim), generator=rng) * 0.25).to(torch.bfloat16).contiguous()
    raw_bytes = raw.view(torch.uint8).numpy().tobytes()

    sf_path = tmp_path / "ple_test.safetensors"
    hdr = {
        "shard_0.weight": {
            "dtype": "BF16",
            "shape": [num_rows, dim],
            "data_offsets": [0, len(raw_bytes)],
        }
    }
    hb = json.dumps(hdr).encode()
    with open(sf_path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(raw_bytes)
    data_off = 8 + len(hb)

    emb_cls = qn._embedding_cls()
    emb = emb_cls.__new__(emb_cls)
    torch.nn.Module.__init__(emb)
    emb.embedding_dim = dim
    emb._heads = heads
    emb._max_tokens = 1024
    emb._row_dtype = torch.bfloat16
    emb._row_bytes = dim * 2
    emb._src_row_bytes = dim * 2
    emb._int8_sidecar = False
    emb._source = qn.ShardedRowSource([(str(sf_path), data_off, num_rows)], dim * 2)
    emb._active_slot = 0
    emb._la_exec = None
    emb._la_pending = None
    emb._la_hits = 0
    emb._la_misses = 0
    emb._alloc_buffers(torch.device("cuda"))

    np_rng = np.random.default_rng(77)
    mult = np.array([1000000007, 1000000009, 265443576113], dtype=np.int64)
    sizes = np.array([num_rows // heads] * heads, dtype=np.int64)
    offsets = np.cumsum(np.concatenate([[0], sizes[:-1]])).astype(np.int64)
    eos_id = 248044
    prompt = np_rng.integers(0, 248320, size=2560, dtype=np.int32)

    # First collect ground truth from synchronous stage_rows across 3 chunks
    expected_chunks = []
    for start, L in [(0, 1024), (1024, 1024), (2048, 512)]:
        ctx = np.array(
            [int(prompt[start - 2]) if start >= 2 else eos_id, int(prompt[start - 1]) if start >= 1 else eos_id],
            dtype=np.int32,
        )
        ids = torch.empty((L, heads), dtype=torch.int64, device="cuda")
        ple_ngram_ids(
            input_ids=torch.from_numpy(prompt[start : start + L]).cuda(),
            query_start_loc=torch.tensor([0, L], dtype=torch.int32, device="cuda"),
            ngram_context=torch.from_numpy(ctx[None, :]).cuda(),
            layer_multipliers=torch.from_numpy(mult).cuda(),
            ngram_heads_vocab_sizes=torch.from_numpy(sizes).cuda(),
            ngram_heads_offsets=torch.from_numpy(offsets).cuda(),
            eos_token_id=eos_id,
            heads_per_ngram=8,
            output=ids,
        )
        emb.stage_rows(ids)
        torch.cuda.synchronize()
        expected_chunks.append(emb._staging[:L].clone())

    # Now replay chunks 1 and 2 via schedule_lookahead + try_consume_lookahead ping-pong
    for idx, (start, L) in enumerate([(1024, 1024), (2048, 512)], start=1):
        ctx = np.array([int(prompt[start - 2]), int(prompt[start - 1])], dtype=np.int64)
        key = ("req-1", start, L)
        emb.schedule_lookahead(key, prompt[start : start + L], ctx, mult, sizes, offsets, eos_id, 8)
        assert emb.try_consume_lookahead(key, L) is True
        torch.cuda.synchronize()
        assert torch.equal(emb._staging[:L].view(torch.int16), expected_chunks[idx].view(torch.int16))

    assert emb._la_hits == 2
    assert emb._la_misses == 0

    # Key mismatch must cleanly miss and increment _la_misses
    ctx = np.array([int(prompt[1022]), int(prompt[1023])], dtype=np.int64)
    emb.schedule_lookahead(("req-1", 1024, 1024), prompt[1024:2048], ctx, mult, sizes, offsets, eos_id, 8)
    assert emb.try_consume_lookahead(("req-2", 1024, 1024), 1024) is False
    assert emb._la_misses == 1
