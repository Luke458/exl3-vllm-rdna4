"""GPU parity, HIP-graph stress test, and full DFlash2 33-linear cold-DRAM benchmark for
native gfx1201 HIP WMMA `exl3_w4a16::g64_linear` vs Triton `w8a16_g128_linear`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vllm_plugin"))

from exl3rocm import w4a16_linear, w8a16_linear  # noqa: E402


DFLASH2_SHAPES = [
    ("fc", 2048, 10240),
    ("gate_up", 12288, 2048),
    ("down", 2048, 6144),
    ("q_o", 2048, 2048),
    ("conv", 512, 2048),
    ("kv_sel", 256, 2048),
    ("fused_kv", 2560, 2048),
    ("muse_gate", 19968, 6656),
    ("muse_down", 6656, 19968),
    ("muse_kv", 1024, 6656),
]


def test_w4a16_python_dequant_matches_tiled_layout():
    w = torch.randn(48, 192) * 0.04
    wq, sz = w4a16_linear.quantize_w4a16_g64(w.half())
    d = w4a16_linear.dequantize_w4a16_g64(wq, sz)
    assert (d.float() - w).abs().max() < 0.6 * (w.max() - w.min()) / 15
    half = w4a16_linear.dequantize_w4a16_g64(wq[16:48], sz[16:48])
    assert torch.equal(half, d[16:48])


def test_w4a16_g64_hip_parity_and_graph_capture():
    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("ROCm GPU required")
    assert w4a16_linear.load_hip_w4a16(verbose=False)

    g = torch.Generator(device="cuda").manual_seed(20261224)
    for name, N, K in DFLASH2_SHAPES:
        w = (torch.randn((N, K), generator=g, device="cuda", dtype=torch.float16) * 0.04).contiguous()
        bias = (torch.randn((N,), generator=g, device="cuda", dtype=torch.float16) * 0.02).contiguous()
        wq, sz = w4a16_linear.quantize_w4a16_g64(w)
        w_deq = w4a16_linear.dequantize_w4a16_g64(wq, sz)
        rel_q = (w.float() - w_deq.float()).norm() / w.float().norm()
        assert rel_q < 0.11, f"{name}: quantization error too high ({rel_q:.4f})"

        for M in (1, 4, 6, 8, 12, 32):
            x = torch.randn((M, K), generator=g, device="cuda", dtype=torch.float16)
            for b in (None, bias):
                ref = F.linear(x.float(), w_deq.float(), b.float() if b is not None else None).half()
                got = torch.ops.exl3rocm.w4a16_g64_linear(x, wq, sz, b)
                torch.cuda.synchronize()
                assert torch.isfinite(got).all()
                diff = (got.float() - ref.float()).abs().max().item()
                rel = (got.float() - ref.float()).norm().item() / max(1e-6, ref.float().norm().item())
                tol = max(5e-3, 3e-3 * ref.float().abs().max().item())
                assert diff <= tol and rel <= 1e-3, f"{name} M={M} bias={b is not None}: max diff {diff} (tol {tol:.4f}), rel {rel:.5f}"

    # 500x HIP graph stress test
    w256 = (torch.randn((256, 2048), generator=g, device="cuda", dtype=torch.float16) * 0.04).contiguous()
    wq256, sz256 = w4a16_linear.quantize_w4a16_g64(w256)
    x6 = torch.randn((6, 2048), generator=g, device="cuda", dtype=torch.float16)
    y_e = torch.ops.exl3rocm.w4a16_g64_linear(x6, wq256, sz256, None)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y_g = torch.ops.exl3rocm.w4a16_g64_linear(x6, wq256, sz256, None)
    for _ in range(500):
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(y_g.view(torch.int16), y_e.view(torch.int16))


if __name__ == "__main__":
    assert w4a16_linear.load_hip_w4a16(verbose=True)
    w8a16_linear.reserve_splitk_ws("cuda", 16 * 16 * 12288)

    # Build a full 5-layer DFlash2 drafter (32 linears + _fused_kv_weight = 521 MiB fp16 -> 265 MiB INT8 -> 147 MiB INT4)
    full_shapes = [("fc", 2048, 10240), ("sel", 256, 2048), ("fused_kv", 2560, 2048)]
    for l in range(5):
        full_shapes += [
            (f"L{l}.q", 2048, 2048), (f"L{l}.k", 256, 2048), (f"L{l}.v", 256, 2048),
            (f"L{l}.o", 2048, 2048), (f"L{l}.ac", 512, 2048), (f"L{l}.mc", 512, 2048),
            (f"L{l}.gu", 12288, 2048), (f"L{l}.dn", 2048, 6144),
        ]

    layers_i8, layers_i4 = [], []
    b8 = b4 = 0
    for name, N, K in full_shapes:
        w = (torch.randn((N, K), device="cuda", dtype=torch.float16) * 0.04).contiguous()
        wq8, sc8 = w8a16_linear.quantize_w8a16_g128(w)
        wq4, sz4 = w4a16_linear.quantize_w4a16_g64(w)
        layers_i8.append((K, wq8, sc8))
        layers_i4.append((K, wq4, sz4))
        b8 += wq8.nbytes + sc8.nbytes
        b4 += wq4.nbytes + sz4.nbytes
        del w
    torch.cuda.empty_cache()

    _w = torch.randn((4096, 4096), device="cuda", dtype=torch.float16)
    for _ in range(20):
        _ = _w @ _w
    torch.cuda.synchronize()
    del _w

    print(f"Full 5-layer DFlash2 GEMMs ({len(full_shapes)} linears): INT8={b8/2**20:.1f} MiB vs INT4={b4/2**20:.1f} MiB (freed {(b8-b4)/2**20:.1f} MiB)")
    print(f"{'M':>2s}  {'Triton INT8 (ms)':>16s}  {'HIP INT4 (ms)':>14s}  {'Speedup':>8s}  {'Saved (ms)':>11s}  {'INT4 BW (GB/s)':>14s}")
    for M in (4, 6, 8):
        xs = {K: torch.randn((M, K), device="cuda", dtype=torch.float16) for K in (2048, 6144, 10240)}

        def bench(fn) -> float:
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            for _ in range(5):
                g.replay()
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(40):
                g.replay()
            e1.record()
            torch.cuda.synchronize()
            return e0.elapsed_time(e1) / 40.0

        t8 = bench(lambda: [torch.ops.exl3rocm.w8a16_g128_linear(xs[K], wq, sc, None) for K, wq, sc in layers_i8])
        t4 = bench(lambda: [torch.ops.exl3rocm.w4a16_g64_linear(xs[K], wq, sz, None) for K, wq, sz in layers_i4])
        bw4 = (b4 / 1e9) / (t4 / 1e3)
        print(f"{M:2d}  {t8:16.3f}  {t4:14.3f}  {t8/t4:7.2f}x  {t8-t4:10.3f}  {bw4:14.1f}")
