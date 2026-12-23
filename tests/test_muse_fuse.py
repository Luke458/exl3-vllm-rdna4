"""Fused Muse Glimmer kernels against the separate steps they replace."""
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vllm_plugin"))
from exl3rocm import muse_fuse  # noqa: E402

gpu = pytest.mark.skipif(not (torch.cuda.is_available() and torch.version.hip), reason="ROCm GPU required")


def _norm(x, eps, w=None):
    x = x.float()
    y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return (y if w is None else y * (w.float() + 1)).half()


def _close(a, b, ulp=2e-3):
    assert torch.isfinite(a).all()
    assert ((a.float() - b.float()).norm() / b.float().norm()).item() < ulp


@gpu
@pytest.mark.parametrize("rows", [1, 8, 1024])
def test_sandwich_norm(rows):
    torch.manual_seed(0)
    D = 6656
    h, r = torch.randn(rows, D, device="cuda").half() * 3, torch.randn(rows, D, device="cuda").half() * 20
    n = [NS(weight=torch.randn(D, device="cuda").half() * 0.3, variance_epsilon=e) for e in (1e-8, 1e-5)]
    out, normed = muse_fuse.sandwich_norm(h, r, *n)
    want = r + _norm(h, 1e-8, n[0].weight)
    _close(out, want)
    _close(normed, _norm(want, 1e-5, n[1].weight))


@gpu
@pytest.mark.parametrize("rope", [False, True])
def test_qk_norm_rope(rope):
    torch.manual_seed(0)
    M, nq, nk, d = 8, 32, 2, 128
    x = torch.randn(M, (nq + 2 * nk + nq) * d, device="cuda").half() * 5
    pos = torch.randint(0, 5000, (M,), device="cuda")
    ang = torch.arange(5000, device="cuda")[:, None] / 1e4 ** (torch.arange(0, d, 2, device="cuda") / d)
    cache = torch.cat([ang.cos(), ang.sin()], -1).half()
    q, k = muse_fuse.qk_norm_rope(x, nq, nk, d, 0.7, 1e-5, NS(_match_cos_sin_cache_dtype=lambda _: cache) if rope else None, pos)
    for got, i, n, s in ((q, 0, nq, 0.7), (k, nq, nk, 1.0)):
        w = _norm(x[:, i * d:(i + n) * d].view(M, n, d), 1e-5) * s
        if rope:
            c, sn = cache[pos][:, None].float().chunk(2, -1)
            a, b = w.float().chunk(2, -1)
            w = torch.cat([a * c - b * sn, b * c + a * sn], -1).half()
        _close(got.reshape(M, n, d), w)


@gpu
def test_gate_mul():
    torch.manual_seed(0)
    g, x = (torch.randn(8, 4096 + 64, device="cuda").half() * 4 for _ in range(2))
    _close(muse_fuse.gate_mul(g, x), torch.sigmoid(g) * x)


@gpu
@pytest.mark.parametrize("rope", [False, True])
@pytest.mark.parametrize("layout_5d", [False, True])
def test_qk_norm_rope_cache(rope, layout_5d):
    torch.manual_seed(1)
    M, nq, nk, d, page, nblk = 8, 32, 2, 128, 16, 4
    x = torch.randn(M, (nq + 2 * nk + nq) * d, device="cuda").half() * 4
    pos = torch.randint(0, 2000, (M,), device="cuda")
    ang = torch.arange(2000, device="cuda")[:, None] / 1e4 ** (torch.arange(0, d, 2, device="cuda") / d)
    rope_cache = torch.cat([ang.cos(), ang.sin()], -1).half()
    slots = torch.tensor([0, 5, 16, 31, -1, 40, 41, 63], dtype=torch.int64, device="cuda")

    q_ref, k_ref = muse_fuse.qk_norm_rope(
        x, nq, nk, d, 0.7, 1e-5, NS(_match_cos_sin_cache_dtype=lambda _: rope_cache) if rope else None, pos
    )
    v_ref = x[:, (nq + nk) * d:(nq + 2 * nk) * d].view(M, nk, d)
    k_ref_v = k_ref.view(M, nk, d)

    if layout_5d:
        kv = torch.zeros((2, nblk, page, nk, d), dtype=torch.float16, device="cuda")
        bs, hs, ts, kvs = kv.stride(1), kv.stride(3), kv.stride(2), kv.stride(0)
    else:
        kv = torch.zeros((nblk, page, nk, 2 * d), dtype=torch.float16, device="cuda")
        bs, hs, ts, kvs = kv.stride(0), kv.stride(2), kv.stride(1), d

    q_out = torch.empty((M, nq * d), dtype=torch.float16, device="cuda")
    muse_fuse._kernels()[3][(M, nq + nk)](
        x, q_out, rope_cache, pos, slots, kv,
        M, int(slots.numel()), int(x.stride(0)), int(q_out.stride(0)),
        bs, hs, ts, kvs,
        0.7, 1e-5,
        NQ=nq, NK=nk, DIM=d, PAGE=page, ROPE=rope,
        num_warps=2,
    )
    _close(q_out, q_ref, ulp=1e-4)
    for r, sl in enumerate(slots.tolist()):
        if sl < 0:
            continue
        blk, off = divmod(sl, page)
        if layout_5d:
            _close(kv[0, blk, off], k_ref_v[r], ulp=1e-4)
            _close(kv[1, blk, off], v_ref[r], ulp=1e-4)
        else:
            _close(kv[blk, off, :, :d], k_ref_v[r], ulp=1e-4)
            _close(kv[blk, off, :, d:], v_ref[r], ulp=1e-4)
