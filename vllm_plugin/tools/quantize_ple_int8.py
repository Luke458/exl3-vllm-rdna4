#!/usr/bin/env python3
"""Quantize a Qwen4 checkpoint's 38.15 GiB BF16 PLE n-gram table into a compact 19.37 GiB
`ngram_embedding_int8.safetensors` sidecar (`format: "exl3_ple_int8row"`).

Each row packs 128 signed int8 values + 1 little-endian fp16 scale inline (`130 B/row` vs `256 B/row`
BF16), cutting host page-cache memory in half so the full table stays resident on a 62 GB desktop
while halving PCIe H2D staging bandwidth.

Usage:
    python3 vllm_plugin/tools/quantize_ple_int8.py ~/models/qwen4-35b-a3b-unbound-exl3-16gb
    python3 vllm_plugin/tools/quantize_ple_int8.py ~/models/qwen4-35b-a3b-unbound-exl3-16gb --verify
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import struct
import time

import numpy as np
import torch

_SHARD_RE = re.compile(r"ngram_embedding\.shard_(\d+)\.weight$")
_INT8_FORMAT = "exl3_ple_int8row"
_SIDECAR_NAME = "ngram_embedding_int8.safetensors"


def discover_ple_shards(model_dir: str) -> list[tuple[int, str, int, int, int, str]]:
    """Return sorted list of `(shard_idx, path, data_offset, rows, row_dim, dtype)`."""
    found: dict[int, tuple[str, int, int, int, str]] = {}
    # Prefer dedicated ngram_embedding.safetensors if present, else scan all shards.
    ng = os.path.join(model_dir, "ngram_embedding.safetensors")
    files = [ng] if os.path.isfile(ng) else sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    for p in files:
        if os.path.basename(p) == _SIDECAR_NAME:
            continue
        with open(p, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(hlen))
        base = 8 + hlen
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            m = _SHARD_RE.search(name)
            if not m:
                continue
            idx = int(m.group(1))
            s, e = info["data_offsets"]
            rows, dim = int(info["shape"][0]), int(info["shape"][1])
            found[idx] = (p, base + s, rows, dim, info["dtype"])
    if not found:
        raise FileNotFoundError(f"No ngram_embedding.shard_*.weight tensors found in {model_dir}")
    idxs = sorted(found)
    if idxs != list(range(len(idxs))):
        raise ValueError(f"Non-contiguous PLE shard indices: {idxs[:5]}..{idxs[-5:]} ({len(idxs)} shards)")
    return [(i, *found[i]) for i in idxs]


def quantize_rows_int8(bf16_rows: torch.Tensor) -> np.ndarray:
    """Quantize `[R, D]` BF16/FP16/FP32 rows -> `[R, D + 2]` uint8 (`[D int8 | 2B fp16 scale]`)."""
    wf = bf16_rows.float()
    sc = (wf.abs().amax(dim=1) / 127.0).clamp_min(1e-8)
    sc_h = sc.to(torch.float16)
    # Quantize against the rounded fp16 scale so dequantized values match storage exactly.
    q = torch.round(wf / sc_h.float()[:, None]).clamp(-127, 127).to(torch.int8)
    out = torch.empty((bf16_rows.shape[0], bf16_rows.shape[1] + 2), dtype=torch.uint8, device=bf16_rows.device)
    out[:, : bf16_rows.shape[1]] = q.view(torch.uint8)
    out[:, bf16_rows.shape[1] :] = sc_h.view(torch.uint8).reshape(-1, 2)
    return out.cpu().numpy()


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert Qwen4 BF16 PLE shards to compact int8row sidecar.")
    ap.add_argument("model_dir", help="Checkpoint directory containing ngram_embedding.safetensors or shards")
    ap.add_argument("--out", default="", help=f"Output file (default: <model_dir>/{_SIDECAR_NAME})")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Quantization device")
    ap.add_argument("--batch-rows", type=int, default=262_144, help="Rows per streaming quantization batch")
    ap.add_argument("--verify", action="store_true", help="Sample rows after writing and report reconstruction error")
    args = ap.parse_args()

    model_dir = os.path.realpath(args.model_dir)
    out_path = os.path.realpath(args.out) if args.out else os.path.join(model_dir, _SIDECAR_NAME)
    shards = discover_ple_shards(model_dir)
    row_dim = shards[0][4]
    src_dtype = shards[0][5]
    if src_dtype != "BF16":
        raise ValueError(f"Expected BF16 PLE shards, got {src_dtype}")
    total_rows = sum(s[3] for s in shards)
    row_bytes = row_dim + 2
    data_bytes = total_rows * row_bytes

    header = {
        "__metadata__": {
            "format": _INT8_FORMAT,
            "row_dim": str(row_dim),
            "row_bytes": str(row_bytes),
            "num_rows": str(total_rows),
            "nshards": str(len(shards)),
            "rows_per_shard": str(shards[0][3]),
            "source_dtype": src_dtype,
        },
        "ple_int8_rows": {
            "dtype": "U8",
            "shape": [total_rows, row_bytes],
            "data_offsets": [0, data_bytes],
        },
    }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header to 64-byte alignment for clean page/vector alignment.
    pad = (-((8 + len(hdr_bytes)) % 64)) % 64
    if pad:
        hdr_bytes += b" " * pad

    tmp_path = out_path + ".tmp"
    dev = torch.device(args.device)
    t0 = time.perf_counter()
    print(
        f"Quantizing {len(shards)} BF16 PLE shards ({total_rows:,} rows x {row_dim}, "
        f"{total_rows * row_dim * 2 / 2**30:.2f} GiB) -> {out_path} ({data_bytes / 2**30:.2f} GiB) on {dev}"
    )

    with open(tmp_path, "wb") as out_f:
        out_f.write(struct.pack("<Q", len(hdr_bytes)))
        out_f.write(hdr_bytes)
        done = 0
        for idx, path, off, rows, dim, _ in shards:
            assert dim == row_dim
            with open(path, "rb") as in_f:
                in_f.seek(off)
                rem = rows
                while rem > 0:
                    take = min(rem, args.batch_rows)
                    raw = in_f.read(take * row_dim * 2)
                    t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(take, row_dim)
                    packed = quantize_rows_int8(t.to(dev) if dev.type == "cuda" else t)
                    out_f.write(packed.tobytes())
                    rem -= take
                    done += take
            if (idx + 1) % 16 == 0 or idx + 1 == len(shards):
                dt = time.perf_counter() - t0
                print(f"  shard {idx + 1:3d}/{len(shards)}  ({done / total_rows * 100:5.1f}%, {dt:.1f}s)")

    os.replace(tmp_path, out_path)
    print(f"Wrote {out_path} ({os.path.getsize(out_path) / 2**30:.2f} GiB) in {time.perf_counter() - t0:.1f}s")

    if args.verify:
        rng = np.random.default_rng(42)
        sample_shards = sorted({0, len(shards) // 2, len(shards) - 1})
        max_abs = 0.0
        sq_err = 0.0
        sq_ref = 0.0
        cos_sum = 0.0
        cos_n = 0
        out_data_off = 8 + len(hdr_bytes)
        with open(out_path, "rb") as qf:
            for si in sample_shards:
                _, path, off, rows, dim, _ = shards[si]
                r_ids = rng.integers(0, rows, size=256)
                with open(path, "rb") as sf:
                    for r in r_ids:
                        sf.seek(off + int(r) * dim * 2)
                        ref = torch.frombuffer(bytearray(sf.read(dim * 2)), dtype=torch.bfloat16).float()
                        global_r = si * shards[0][3] + int(r)
                        qf.seek(out_data_off + global_r * row_bytes)
                        pk = np.frombuffer(qf.read(row_bytes), dtype=np.uint8)
                        q = pk[:dim].view(np.int8).astype(np.float32)
                        sc = float(pk[dim:].view(np.float16)[0])
                        rec = torch.from_numpy(q * sc)
                        diff = (ref - rec).abs()
                        max_abs = max(max_abs, float(diff.max()))
                        sq_err += float((diff * diff).sum())
                        sq_ref += float((ref * ref).sum())
                        denom = float(ref.norm() * rec.norm())
                        if denom > 0:
                            cos_sum += float(torch.dot(ref, rec)) / denom
                            cos_n += 1
        rel_l2 = (sq_err / max(sq_ref, 1e-12)) ** 0.5
        print(f"Verify ({cos_n} sampled rows): rel_L2={rel_l2:.5f}  max_abs={max_abs:.5f}  mean_cos={cos_sum / max(cos_n, 1):.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
