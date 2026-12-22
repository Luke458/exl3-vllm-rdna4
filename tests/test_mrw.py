"""WMMA multi-row GEMV (fork patch 0015): dispatch with a fake extension (CPU), and on the GPU its outputs against the
fused GEMV, plus the column-sliced SwiGLU prefill against the plain one. GPU part: PYTHONPATH=<ext dir>."""
import importlib
import types

import pytest
import torch

ops = importlib.import_module("vllm_plugin.exl3rocm.ops")
try:
    import exllamav3_ext as E
except Exception:
    E = None
gpu = pytest.mark.skipif(E is None or not torch.cuda.is_available() or not hasattr(E, "exl3_gemv_mrw"),
                         reason="needs a GPU and the extension with patch 0015")


class FakeExt:
    def __init__(self):
        self.calls = []

    def exl3_gemv_mrw_scratch(self, m, k, groups):
        return groups * k * (8 if m <= 8 else 16)

    def exl3_gemv_mrw(self, x, B, C, suh, svh, K, mcg, mul1, counters, scratch):
        self.calls.append(("mrw", x.shape[0], len(B), scratch.numel()))
        C[:, :sum(s.shape[0] for s in svh)] = 3.0
        return True

    def exl3_gemv_mr_fused_supported(self, *a):
        return True

    def exl3_gemv_mr_fused(self, x, B, C, suh, svh, K, mcg, mul1, bszm, counters):
        self.calls.append(("fused", x.shape[0], len(B)))
        C[:, :sum(s.shape[0] for s in svh)] = 1.0
        return True


def tensors(k, n, K, dev="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.randint(-32768, 32767, (k // 16, n // 16, 16 * K), dtype=torch.int16, generator=g)
    s = lambda d: (torch.randint(0, 2, (d,), generator=g) * 2 - 1).to(torch.float16) * 0.5
    return t.to(dev), s(k).to(dev), s(n).to(dev)


@pytest.mark.parametrize("m,mcg,kind", [(2, True, "fused"), (3, True, "mrw"), (16, True, "mrw"), (8, False, "fused")])
def test_dispatch(monkeypatch, m, mcg, kind):
    fake = FakeExt()
    monkeypatch.setattr(ops, "ext", lambda: fake)
    monkeypatch.setattr(ops, "_mr_counters", {})
    t, su, sv = tensors(256, 384, 3)
    ops.exl3_linear(torch.ones(m, 256, dtype=torch.float16), t, su, sv, 3, mcg, not mcg)
    assert fake.calls[0][:3] == (kind, m, 1)
    fake.calls.clear()
    y = ops.exl3_linear_groups(torch.ones(m, 256, dtype=torch.float16), [t, t], [su, su], [sv, sv], [3, 3], mcg, not mcg)
    assert y.shape == (m, 768) and [c[:3] for c in fake.calls] == [(kind, m, 2)]


def test_recon_slices():
    assert ops.recon_slice_n(2048) == 8192          # Qwen4 unchanged
    assert ops.recon_slice_n(19968) == 1664 and ops.recon_slice_n(6656) == 4992
    assert ops.recon_slice_n(10**9) == 128


@gpu
@pytest.mark.parametrize("K", range(1, 9))
@pytest.mark.parametrize("m,k,widths", [(2, 1024, (512,)), (5, 640, (1280, 256, 128)), (8, 2048, (384, 384)), (13, 1920, (640,))])
def test_matches_fused(K, m, k, widths):
    dev = "cuda"
    gs = [tensors(k, n, K, dev, i) for i, n in enumerate(widths)]
    tr, su, sv = map(list, zip(*gs))
    x = torch.randn(m, k, dtype=torch.float16, device=dev)
    cnt = torch.zeros(4096, dtype=torch.int32, device=dev)
    a, b = (torch.full((m, sum(widths) + 128), 7.0, dtype=torch.float16, device=dev) for _ in range(2))
    assert E.exl3_gemv_mr_fused(x, tr, a, su, sv, K, True, False, 1, cnt)
    scratch = torch.empty(E.exl3_gemv_mrw_scratch(m, k, len(tr)), dtype=torch.float16, device=dev)
    assert E.exl3_gemv_mrw(x, tr, b, su, sv, K, True, False, cnt, scratch)
    assert (b[:, sum(widths):] == 7.0).all() and not cnt.any()
    assert (a.float() - b.float()).norm() < 1e-3 * a.float().norm()


@gpu
def test_swiglu_prefill(monkeypatch):
    monkeypatch.setattr(ops, "RECON_MAX_ELEMS", 512 * 384)
    dev = "cuda"
    (tg, sg, vg), (tu, su, vu), (td, sd, vd) = tensors(512, 1024, 3, dev, 1), tensors(512, 1024, 4, dev, 2), tensors(1024, 512, 3, dev, 3)
    base = dict(exl3_is_mcg=True, exl3_is_mul1=False)
    gu = types.SimpleNamespace(exl3_trellis_0=tg, exl3_suh_0=sg, exl3_svh_0=vg, exl3_trellis_1=tu, exl3_suh_1=su, exl3_svh_1=vu,
                               exl3_n=[1024, 1024], exl3_K=[3, 4], **base)
    dn = types.SimpleNamespace(exl3_trellis_0=td, exl3_suh_0=sd, exl3_svh_0=vd, exl3_n=[512], exl3_K=[3], **base)
    x = torch.randn(40, 512, dtype=torch.float16, device=dev) * 0.05
    x0 = x.clone()
    y = ops.swiglu_prefill(x, gu, dn)
    h = ops.exl3_linear_groups(x, [tg, tu], [sg, su], [vg, vu], [3, 4], True, False)
    r = ops.exl3_linear(torch.nn.functional.silu(h[:, :1024]) * h[:, 1024:], td, sd, vd, 3, True, False)
    assert torch.equal(x, x0) and r.isfinite().all()
    assert (y.float() - r.float()).norm() < 2e-3 * r.float().norm()
