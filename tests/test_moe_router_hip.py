"""GPU parity, NaN graph-capture stress test, and 40-layer cold-DRAM benchmark for
native gfx1201 HIP `exl3_moe_router::{fused_route, fused_route_dedup}`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vllm_plugin"))
_EXT_DIR = Path(os.environ.get("EXL3_EXT_DIR", str(Path.home() / "models" / "exl3ext-main")))
if _EXT_DIR.is_dir() and str(_EXT_DIR) not in sys.path:
    sys.path.insert(0, str(_EXT_DIR))

from exl3rocm import moe_decode, moe_ops  # noqa: E402


def test_hip_fused_router_route_parity_and_nan_capture():
    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("ROCm GPU required")
    assert moe_decode.load_hip_router(verbose=False)
    part, ctr = moe_decode.reserve_router_scratch("cuda")
    tk = moe_ops._triton_kernels()

    g = torch.Generator(device="cuda").manual_seed(20261223)
    w_gate = (torch.randn((256, 2048), generator=g, device="cuda", dtype=torch.float16) * 0.08).contiguous()

    # T == 1 parity
    x1 = torch.randn((1, 2048), generator=g, device="cuda", dtype=torch.float16)
    lg_ref = F.linear(x1, w_gate).contiguous()
    w_ref = torch.empty((1, 8), dtype=torch.float32, device="cuda")
    idx_ref = torch.empty((1, 16), dtype=torch.int64, device="cuda")
    tk[2][(1,)](lg_ref, w_ref, idx_ref, 8, E=256, TOPK=8, DOUBLE=True)

    w_hip = torch.empty((1, 8), dtype=torch.float32, device="cuda")
    idx_hip = torch.empty((16,), dtype=torch.int64, device="cuda")
    torch.ops.exl3_moe_router.fused_route(x1, w_gate, part, ctr, w_hip, idx_hip)
    torch.cuda.synchronize()

    assert torch.equal(idx_hip, idx_ref[0]), f"T=1 idx mismatch: {idx_hip[:8]} vs {idx_ref[0, :8]}"
    assert (w_hip - w_ref).abs().max().item() <= 2e-3
    assert ctr.item() == 0

    # T in 2..16 parity (including shared experts across tokens)
    for T in (2, 3, 4, 5, 6, 8, 12, 16):
        S = T * 8
        s_pad = max(16, 1 << (S - 1).bit_length())
        # Perturb base vector slightly so tokens share some experts and differ on others
        base = torch.randn((1, 2048), generator=g, device="cuda", dtype=torch.float16)
        x = (base + 0.4 * torch.randn((T, 2048), generator=g, device="cuda", dtype=torch.float16)).contiguous()
        lg_ref = F.linear(x, w_gate).contiguous()

        w_ref = torch.empty((T, 8), dtype=torch.float32, device="cuda")
        idx_dummy = torch.empty((1, 2 * S), dtype=torch.int64, device="cuda")
        ue_ref = torch.empty(S, dtype=torch.int64, device="cuda")
        uc_ref = torch.empty(S, dtype=torch.int32, device="cuda")
        us_ref = torch.empty((S, T), dtype=torch.int32, device="cuda")
        tk[5][(1,)](lg_ref, w_ref, idx_dummy, ue_ref, uc_ref, us_ref,
                    T_CONST=T, E=256, TOPK=8, S_PAD=s_pad, WRITE_IDX=False, num_warps=4)

        w_hip = torch.empty((T, 8), dtype=torch.float32, device="cuda")
        ue_hip = torch.empty(S, dtype=torch.int64, device="cuda")
        uc_hip = torch.empty(S, dtype=torch.int32, device="cuda")
        us_hip = torch.empty((S, T), dtype=torch.int32, device="cuda")
        torch.ops.exl3_moe_router.fused_route_dedup(x, w_gate, part, ctr, w_hip, ue_hip, uc_hip, us_hip)
        torch.cuda.synchronize()

        assert torch.equal(ue_hip, ue_ref), f"T={T}: u_exp mismatch"
        assert torch.equal(uc_hip, uc_ref), f"T={T}: u_cnt mismatch"
        U = int((uc_ref > 0).sum().item())
        for u in range(U):
            c = int(uc_ref[u].item())
            assert torch.equal(us_hip[u, :c], us_ref[u, :c]), f"T={T} u={u}: u_slot mismatch"
        assert (w_hip - w_ref).abs().max().item() <= 2e-3
        assert ctr.item() == 0

    # NaN safety + 500x HIP graph replay stress test
    x_nan = torch.full((6, 2048), float("nan"), dtype=torch.float16, device="cuda")
    w_hip = torch.empty((6, 8), dtype=torch.float32, device="cuda")
    ue_hip = torch.empty(48, dtype=torch.int64, device="cuda")
    uc_hip = torch.empty(48, dtype=torch.int32, device="cuda")
    us_hip = torch.empty((48, 6), dtype=torch.int32, device="cuda")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.ops.exl3_moe_router.fused_route_dedup(x_nan, w_gate, part, ctr, w_hip, ue_hip, uc_hip, us_hip)
    for _ in range(500):
        graph.replay()
    torch.cuda.synchronize()
    assert ctr.item() == 0
    assert (ue_hip[:8] == torch.arange(8, device="cuda")).all()
    assert (uc_hip[:8] == 6).all()
    assert (ue_hip[8:] == -1).all()
    assert (uc_hip[8:] == 0).all()


if __name__ == "__main__":
    assert moe_decode.load_hip_router(verbose=True)
    part, ctr = moe_decode.reserve_router_scratch("cuda")
    tk = moe_ops._triton_kernels()

    # 80 independent 1.0 MiB routers = 80 MiB > 64 MiB Infinity Cache (cold DRAM!)
    RING = 80
    ws = [torch.randn((256, 2048), device="cuda", dtype=torch.float16) * 0.05 for _ in range(RING)]

    _w = torch.randn((4096, 4096), device="cuda", dtype=torch.float16)
    for _ in range(20):
        _ = _w @ _w
    torch.cuda.synchronize()
    del _w

    print(f"Cold-DRAM HIP-graph benchmark (ring={RING} x 1.0 MiB = {RING} MiB, projected to 40 MoE layers):")
    print(f"{'T':>2s}  {'gate+Triton (us)':>16s}  {'FusedHIP (us)':>14s}  {'Speedup':>8s}  {'40-layer saved (ms)':>20s}")
    for T in (1, 2, 4, 6, 8):
        S = T * 8
        s_pad = max(16, 1 << (S - 1).bit_length())
        x = torch.randn((T, 2048), device="cuda", dtype=torch.float16)
        w_out = torch.empty((T, 8), dtype=torch.float32, device="cuda")
        idx_out = torch.empty((1, 2 * S), dtype=torch.int64, device="cuda")
        u_exp = torch.empty(S, dtype=torch.int64, device="cuda")
        u_cnt = torch.empty(S, dtype=torch.int32, device="cuda")
        u_slot = torch.empty((S, T), dtype=torch.int32, device="cuda")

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
            for _ in range(30):
                g.replay()
            e1.record()
            torch.cuda.synchronize()
            return (e0.elapsed_time(e1) / 30) * 1000.0 / RING

        def run_old():
            for i in range(RING):
                lg = F.linear(x, ws[i])
                if T == 1:
                    tk[2][(1,)](lg, w_out, idx_out, S, E=256, TOPK=8, DOUBLE=True)
                else:
                    tk[5][(1,)](lg, w_out, idx_out, u_exp, u_cnt, u_slot,
                                T_CONST=T, E=256, TOPK=8, S_PAD=s_pad, WRITE_IDX=False, num_warps=4)

        def run_new():
            for i in range(RING):
                if T == 1:
                    torch.ops.exl3_moe_router.fused_route(x, ws[i], part, ctr, w_out, idx_out[0, :2 * S])
                else:
                    torch.ops.exl3_moe_router.fused_route_dedup(x, ws[i], part, ctr, w_out, u_exp, u_cnt, u_slot)

        t_old = bench(run_old)
        t_new = bench(run_new)
        print(f"{T:2d}  {t_old:16.2f}  {t_new:14.2f}  {t_old/t_new:7.2f}x  {(t_old - t_new)*40/1000.0:19.3f}ms")
