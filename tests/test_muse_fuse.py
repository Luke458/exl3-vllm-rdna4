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
