"""GPU parity, HIP-graph replay stress test, and 81-site cold-DRAM microbenchmark for:
1. `exl3_hc::up_mix_int8` vs Triton `hc_up_mix_int8` / `hc_up_mix_mr`
2. `exl3_hc::fused_du_int8` (MODE 0/1/2) vs 3-kernel path (`hc_combine_norm` + `w8a16_g128` + `up_mix_int8`)
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vllm_plugin"))

from exl3rocm import hc_decode, w8a16_linear  # noqa: E402


def _ref_up_mix_int8(d: torch.Tensor, x: torch.Tensor, wq: torch.Tensor, sc: torch.Tensor, hc: int = 4, r: int = 256):
    M, D = x.shape
    h = D // hc
    lr = (d[:, :r].float() / hc)
    lr = (lr * torch.sigmoid(lr)).half().float()
    wf = wq.float() * sc.float()[:, None]
    g = (lr @ wf.t()).half().float().view(M, hc, h)
    xv = x.float().view(M, hc, h)
    return (torch.sigmoid(g) * xv).sum(dim=1).div(hc).half()


def _ref_down_g128(xn: torch.Tensor, wq_dn: torch.Tensor, sc_dn_t: torch.Tensor):
    n, k = wq_dn.shape
    sc = sc_dn_t.transpose(0, 1).float().unsqueeze(2)
    w = (wq_dn.reshape(n, k // 128, 128).float() * sc).reshape(n, k)
    return (xn.float() @ w.t()).half()


def _ref_grouped_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6):
    M = x.shape[0]
    xv = x.float().view(M, 4, 2048)
    rrms = torch.rsqrt((xv * xv).mean(dim=-1, keepdim=True) + eps)
    wv = w.float().view(1, 1, 2048) if w.numel() == 2048 else w.float().view(1, 4, 2048)
    y = xv * rrms
    return (y + y * wv).view(M, 8192).half()


def test_hip_up_mix_int8_parity_and_graph_capture():
    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("ROCm GPU required")
    assert hc_decode.load_hip_up_mix(verbose=False)

    g = torch.Generator(device="cuda").manual_seed(20261221)
    w_fp16 = (torch.randn((8192, 256), generator=g, device="cuda", dtype=torch.float16) * 0.2).contiguous()
    wq, sc = hc_decode.quantize_up_weight_int8(w_fp16)

    for M in (1, 2, 3, 4, 5, 6, 7, 8, 12):
        d = torch.randn((M, 272), generator=g, device="cuda", dtype=torch.float16)
        x = torch.randn((M, 8192), generator=g, device="cuda", dtype=torch.float16)

        y_ref = _ref_up_mix_int8(d, x, wq, sc)

        hc_decode.UP_HIP = False
        y_triton = hc_decode.up_mix(d, x, (wq, sc), 4, 256) if M <= 8 else y_ref

        hc_decode.UP_HIP = True
        y_hip = hc_decode.up_mix(d, x, (wq, sc), 4, 256)
        torch.cuda.synchronize()

        diff_ref = (y_hip.float() - y_ref.float()).abs().max().item()
        diff_tri = (y_hip.float() - y_triton.float()).abs().max().item()
        assert torch.isfinite(y_hip).all()
        assert diff_ref <= 2e-3, f"M={M}: max diff vs ref = {diff_ref}"
        assert diff_tri <= 2e-3, f"M={M}: max diff vs triton = {diff_tri}"

    d = torch.randn((4, 272), generator=g, device="cuda", dtype=torch.float16)
    x = torch.randn((4, 8192), generator=g, device="cuda", dtype=torch.float16)
    y_eager = hc_decode.up_mix(d, x, (wq, sc), 4, 256)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y_cap = hc_decode.up_mix(d, x, (wq, sc), 4, 256)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(y_cap.view(torch.int16), y_eager.view(torch.int16))


def test_hip_fused_du_int8_parity_and_graph_stress():
    if not torch.cuda.is_available() or not torch.version.hip:
        pytest.skip("ROCm GPU required")
    assert hc_decode.load_hip_up_mix(verbose=False)
    assert hc_decode._HIP_LOADED.get("fused_du", False)

    g = torch.Generator(device="cuda").manual_seed(20261222)
    w_dn_fp16 = (torch.randn((272, 8192), generator=g, device="cuda", dtype=torch.float16) * 0.05).contiguous()
    w_up_fp16 = (torch.randn((8192, 256), generator=g, device="cuda", dtype=torch.float16) * 0.2).contiguous()
    wq_dn, sc_dn_t = w8a16_linear.quantize_w8a16_g128(w_dn_fp16)
    wq_up, sc_up = hc_decode.quantize_up_weight_int8(w_up_fp16)
    nw_full = (torch.randn((8192,), generator=g, device="cuda", dtype=torch.float16) * 0.1).contiguous()
    nw_shared = (torch.randn((2048,), generator=g, device="cuda", dtype=torch.float16) * 0.1).contiguous()
    eps = 1e-6

    for M in (1, 2, 4, 6, 8, 12):
        res = torch.randn((M, 8192), generator=g, device="cuda", dtype=torch.float16)
        blk = torch.randn((M, 2048), generator=g, device="cuda", dtype=torch.float16)
        pinj = torch.randn((M, 4), generator=g, device="cuda", dtype=torch.float16)

        for mode, nw, has_inj in [
            (0, nw_full, True),
            (0, nw_full, False),
            (1, nw_full, True),
            (1, nw_shared, False),
            (2, nw_full, True),
            (2, nw_shared, True),
            (2, nw_full, False),
        ]:
            if mode == 0:
                xn_ref = _ref_grouped_norm(res, nw, eps)
                res_ref = res
            elif mode == 1:
                xn_ref = _ref_grouped_norm(res, nw, eps)
                res_ref = res
            else:
                gain = 2.0 * torch.sigmoid(pinj.float() / 4.0)
                res_ref = (res.float().view(M, 4, 2048) + blk.float().view(M, 1, 2048) * gain[:, :, None]).view(M, 8192).half()
                xn_ref = _ref_grouped_norm(res_ref, nw, eps)

            d_ref = _ref_down_g128(xn_ref, wq_dn, sc_dn_t)
            y_ref = _ref_up_mix_int8(d_ref, xn_ref, wq_up, sc_up)
            inj_ref = d_ref[:, 256:260] if has_inj else None

            res_got, y_got, inj_got = hc_decode.fused_du(
                mode, res, blk, pinj, nw, (wq_dn, sc_dn_t), (wq_up, sc_up), has_inj, eps,
                xn_override=xn_ref if mode == 0 else None,
            )
            torch.cuda.synchronize()

            assert torch.isfinite(y_got).all()
            if mode == 2:
                rdiff = (res_got.float() - res_ref.float()).abs().max().item()
                assert rdiff <= 2e-3, f"mode={mode} M={M}: res diff={rdiff}"
            ydiff = (y_got.float() - y_ref.float()).abs().max().item()
            assert ydiff <= 8e-3, f"mode={mode} M={M} inj={has_inj}: y diff={ydiff}"
            if has_inj:
                idiff = (inj_got.float() - inj_ref.float()).abs().max().item()
                assert idiff <= 8e-3, f"mode={mode} M={M}: inj diff={idiff}"

    # Stress-test 500x back-to-back HIP graph replays (verifies self-resetting grid barriers!)
    res = torch.randn((6, 8192), generator=g, device="cuda", dtype=torch.float16)
    blk = torch.randn((6, 2048), generator=g, device="cuda", dtype=torch.float16)
    pinj = torch.randn((6, 4), generator=g, device="cuda", dtype=torch.float16)
    r_e, y_e, i_e = hc_decode.fused_du(2, res, blk, pinj, nw_full, (wq_dn, sc_dn_t), (wq_up, sc_up), True, eps)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        r_g, y_g, i_g = hc_decode.fused_du(2, res, blk, pinj, nw_full, (wq_dn, sc_dn_t), (wq_up, sc_up), True, eps)
    for _ in range(500):
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(r_g.view(torch.int16), r_e.view(torch.int16))
    assert torch.equal(y_g.view(torch.int16), y_e.view(torch.int16))
    assert torch.equal(i_g.view(torch.int16), i_e.view(torch.int16))
    _, _, bar = hc_decode.reserve_fused_du_scratch(res.device)
    assert bar.sum().item() == 0


if __name__ == "__main__":
    assert hc_decode.load_hip_up_mix(verbose=True)
    from vllm.models.qwen4_exp.amd.ops.hc import hc_combine_norm

    RING = 40  # 40 x 4.33 MB = 173 MB > 64 MB Infinity Cache
    dn_pairs, up_pairs, nws = [], [], []
    for _ in range(RING):
        wd = torch.randint(-127, 127, (272, 8192), device="cuda", dtype=torch.int8)
        sd = (torch.rand((64, 272), device="cuda", dtype=torch.float16) * 0.005 + 0.001)
        wu = torch.randint(-127, 127, (8192, 256), device="cuda", dtype=torch.int8)
        su = (torch.rand(8192, device="cuda", dtype=torch.float16) * 0.01 + 0.001)
        nw = (torch.randn(8192, device="cuda", dtype=torch.float16) * 0.1)
        dn_pairs.append((wd, sd))
        up_pairs.append((wu, su))
        nws.append(nw)
    w8a16_linear.reserve_splitk_ws("cuda", 16 * 16 * 272)
    hc_decode.reserve_fused_du_scratch("cuda")

    _w = torch.randn((4096, 4096), device="cuda", dtype=torch.float16)
    for _ in range(20):
        _ = _w @ _w
    torch.cuda.synchronize()
    del _w

    print(f"Cold-DRAM HIP-graph 81-site projection (ring={RING}, 4.33 MB/site = {RING*4.33:.0f} MB):")
    print(f"{'M':>2s}  {'3-kernel (us)':>14s}  {'FusedDU M2 (us)':>15s}  {'Speedup':>8s}  {'Saved/81 (ms)':>14s}  {'FusedDU M0 (us)':>15s}")
    for M in (1, 2, 4, 6, 8):
        res = torch.randn((M, 8192), device="cuda", dtype=torch.float16)
        blk = torch.randn((M, 2048), device="cuda", dtype=torch.float16)
        pinj = torch.randn((M, 4), device="cuda", dtype=torch.float16)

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

        def run_3k():
            hc_decode.UP_HIP = True
            for i in range(RING):
                r_out, xn = hc_combine_norm(res, blk, pinj, nws[i], 1e-6, 4)
                d = torch.ops.exl3rocm.w8a16_g128_linear(xn, dn_pairs[i][0], dn_pairs[i][1], None)
                _ = hc_decode.up_mix(d, xn, up_pairs[i], 4, 256)

        def run_m2():
            for i in range(RING):
                hc_decode.fused_du(2, res, blk, pinj, nws[i], dn_pairs[i], up_pairs[i], True, 1e-6)

        def run_m0():
            for i in range(RING):
                hc_decode.fused_du(0, res, blk, pinj, nws[i], dn_pairs[i], up_pairs[i], True, 1e-6, xn_override=res)

        t3 = bench(run_3k)
        tm2 = bench(run_m2)
        tm0 = bench(run_m0)
        saved_81 = (t3 - tm2) * 41 / 1000.0 + ((t3 - 3.5) - tm0) * 40 / 1000.0
        print(f"{M:2d}  {t3:14.2f}  {tm2:15.2f}  {t3/tm2:7.2f}x  {saved_81:13.3f}ms  {tm0:15.2f}")
