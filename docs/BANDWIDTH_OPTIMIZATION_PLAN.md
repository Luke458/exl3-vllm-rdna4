# Qwen4-35B-A3B EXL3 Bandwidth Optimization Plan (RX 9070 XT / gfx1201)

*Audit and roadmap written 2026-12-08 against HEAD `fc38404` and traces `experiments/0030-vllm-main/{p6_plain.json,p6_mtp2.json,tr.log,bm.log,mr_fused_test.log}`.*

---

## 1. Ground-Truth Bandwidth & Ceiling Math

`docs/QWEN4.md` estimates ~2.1 GiB of active weights per decode token. Summing the actual Qwen4-35B-A3B checkpoint shapes (40 layers = 30 GDN + 10 QSA; `H=2048`, `E=256`, `top_k=8`, `moe_I=512`, `shared_I=512`, 4-way HC `8192 <-> 256`; requantized rev `550992c5` with 20L 2/2/3b + 20L 3/3/3b routed experts, 6 bpw dense, 8 bpw / fp16 HC) gives the true active weight footprint at `M=1`:

| Component | Active bytes / tok (`M=1`) | Share | `p6_plain.json` (`hc=0`) | Effective BW |
|---|---:|---:|---:|---:|
| GDN projections (30L, 6 bpw) | 755 MB | 30% | \multirow{3}{*}{2.79 ms (dense EXL3)} | **359 GB/s** |
| QSA projections (10L, 6 bpw) | 214 MB | 8% | | |
| Shared experts (40L, 6 bpw) | 94 MB | 4% | (gate+up in `mgemv`) | |
| `lm_head` (2048 → 248320, 6 bpw) | 381 MB | 15% | 0.62 ms | **616 GB/s** |
| HC up (81× 256 → 8192 fp16) | 340 MB | 13% | 0.72 ms (`hc_up_mix`) | **471 GB/s** |
| HC down (81× 8192 → 272) | 361 MB (`hc=0`) / 193 MB (`hc=down`) | 14% / 8% | 0.78 ms (`wvSplitK`, `hc=0`) | **462 GB/s** |
| Routers + GDN `in_proj_ba` (fp16) | 50 MB | 2% | ~0.21 ms (`wvSplitK`) | ~240 GB/s |
| **Routed experts (40L × 8/256, 2.67 bpw)** | **336 MB** | **13%** | **1.94 ms** (`mgemv` w/ shared up) | **205 GB/s** |
| **Total weights** (+ ~63 MB GDN state R+W) | **2.53 GB** (`hc=0`) / **2.36 GB** (`hc=down`) | 100% | **8.80 ms** active / **10.1 ms** wall | **251 GB/s** |

### Hardware Ceilings on RX 9070 XT (`644.6 GB/s` spec, `~545 GB/s` sustained copy)
- **Plain `M=1` ceiling:** **~215 tok/s** (`hc=0`, 4.64 ms) / **~231 tok/s** (`hc=down`, 4.34 ms) at sustained copy BW (~255–273 tok/s at spec peak). Currently at **99 tok/s (46% of copy BW)**.
- **Speculative decoding ceiling:** **86% of active per-token weights are dense** (~2.05 GB); only **14% (~336 MB)** are routed experts. Amortizing the dense weights across 2.3–3.5 accepted tokens can surpass the `M=1` bandwidth ceiling (**~250–350+ tok/s**).

---

## 2. Audit of Current Walls (Plain, MTP-1/2/3, DFlash2)

### Wall 1 — Patch 0005 (`exl3_mgemv`): 32×/128× redundant input Hadamard + dead LDS
- Measured in `experiments/0030-vllm-main/tr.log` and `bm.log` (layer 30, `T=1`):
  - Gate+up (`k=2048, n=512, 16 slots = 512 blocks`): `rotate = 10.06–23.3 us` vs `dot = 4.48–9.18 us` — **~69% of block time** is spent redundantly running `had_hf_r_128_inner` 32× per expert before trellis loads begin.
  - Down (`k=512, n=2048, 8 slots = 1024 blocks`): `rotate = 2.44–6.4 us` vs `dot = 1.64–3.2 us` (**128× redundant rotation** per expert), with occupancy capped at ~356 blocks (~11/WGP) instead of 512.
- **Dead LDS bug** (`0005-gemv-fused-had-in.patch`): `exl3_gemv_smem_bytes_splitk(warps)` still reserves `warps * 832` bytes of unused `sh_b_dq` + `sh_b_quant` when `lds_core == false`, wasting **3.3 / 6.7 / 13.3 KiB** per block (4/8/16 warps) and cutting WGP occupancy on `down`, `gdn_out`, `o_proj`, and `hc_down`.
- *Note: concurrent agent is actively instrumenting and fixing `exl3_mgemv` (`trace_moe.py` / `exl3ext-dev`).*

### Wall 2 — Patch 0006 (`exl3_gemv_mr_fused`): `[M, K]` LDS explosion causes the MTP-3 cliff & breaks DFlash2
- `docs/QWEN4.md` step times: `10.1 ms` (plain) → `14.0 ms` (MTP-1) → `16.7 ms` (MTP-2) → **`21.7 ms` (MTP-3, +5.0 ms jump)**.
- Root cause (`0006-gemv-mr-fused.patch:283-296`): `red + m * k * 2 <= 60 KiB`:
  - `M=3` (MTP-2): `hc_down` (`k=8192, W=16`) takes **53.2 KiB LDS/block** → 1 block/WGP (**1.12 ms** for 160 MB = **143 GB/s**). `gdn_out`/`o_proj` (`k=4096, W=8`) takes **26 KiB** → 2 blocks/WGP (**1.07 ms**).
  - `M=4` (MTP-3): `hc_down` needs `69.6 KiB > 60 KiB` → `exl3_gemv_mr_fused_supported` returns `false` → `ops.py:114` silently falls back to **4× rowwise `exl3_gemm`** (320 launches, ~3.4 ms, +2.3 ms of the MTP-3 cliff).
  - `M=5..8` (DFlash2 4–7 drafts): `hc_down` and `gdn_out`/`o_proj` (`M=7..8`) fall past `ROWWISE_MAX=4` into **full FP16 `reconstruct` + `hgemm`**.
- **Plugin-side misses in `p6_mtp2.json`:**
  - `qwen4.py:122` (`linear_dense_tail`): at `M > 1`, allocates a temporary and launches `y[:, :n].copy_(...)` (**80 extra kernels = 192 µs + 80 graph nodes**), even though `exl3_gemv_mr_fused` already supports strided `C` (`ldc`). Also `_tail_dot` computes all **16 rows** when **12 of them are literal zero padding** (only 4 are `block_inject`, wasting 15.7 MB of zero reads/step).
  - MTP `fc_hidden` runs on `[4*M, 2048]` (`12` rows at `M=3` > `MRF_MAX=8`), falling back to 3-launch `exl3_gemv_mr_splitk_kernel<5,2,4,16>` (**53 µs**).

### Wall 3 — Spec-decode MoE scaling: zero cross-token expert deduplication
- `moe_ops.py` expands `T` tokens into `T * 8` independent slots (`2 * T * 8` for gate+up) via `index_select`. In `p6_mtp2.json`, routed experts jump from **1.94 ms (`M=1`) → 4.01 ms (`M=3`)** (25.5% of total MTP-2 GPU time).

### Wall 4 — MTP-specific glue overhead (`p6_mtp2.json`)
- **GDN spec-decode path (+240 kernels/step, ~1.0–1.1 ms):** vLLM’s Triton GDN spec-decode path (`fused_sigmoid_gating_delta_rule_update_kernel`) emits **8 extra small PyTorch `elementwise`/`CatArrayBatchedCopy`/`copyBuffer` kernels per GDN layer** compared to plain decode.
- **Draft `lm_head`:** 216 µs per draft step (432 µs at MTP-2, 648 µs at MTP-3) scoring 656/1940 blocks (34% of vocab).

### Wall 5 — DFlash2 status & blockers
- Never re-benchmarked after Dec 7 (predates all decode fusions, patch 0005, and patch 0006).
- Needs `N=4..7` drafts (`M=5..8` verify) to amortize its **395M FP16 drafter (757 MiB weights → ≥1.4 ms theoretical, ~2.5–3.5 ms actual)**, which currently hits Walls 1–3 *and* runs out of VRAM on GDN spec-decode rollback states (`30L × (1+N) × 2 MiB ≈ 480 MiB` at `N=7`).
- `dflash.py:47` clones 5 tap tensors per target forward.

### Wall 6 — Remaining non-GEMV overhead & kernel count (`p6_plain.json`)
- **Ungrouped same-`x` projections:** `in_proj_qkv` (8192) + `in_proj_z` (4096) in 30 GDN layers, and `q` (8192) + `k` (512) + `v` (512) + `index_qk` (640) in 10 QSA layers launch separately (+60 launches/step).
- **QSA indexer + Octave glue:** 48 kernels per QSA layer (~20+ tiny PyTorch/Triton kernels around `sparse_wmma`, `store`, `window_store` = ~250 kernels / ~0.85 ms across 10 layers).
- **Hyper-connections:** `hc_up` (340 MB fp16, 0.72–0.83 ms) + `hc_down` (361 MB fp16 or 193 MB EXL3-8b, 0.78–1.58 ms) + `_hc_combine_norm_kernel` (0.13 ms) = **1.6–2.5 ms/step** (18–28% of active GPU time).
- **Graph dispatch gap:** `10.1 ms - 8.80 ms = 1.30 ms` across 1,210 kernels (~1.1 µs net per node + ~80 µs PLE CPU gather).
- **MCG codebook hash:** Do *not* split `0xCBAC1FED` on 6-bit bandwidth-bound layers (already regressed in `bench_gemv_mcg.log`). Only re-test on 2–3 bpw routed experts *after* Wall 1 is resolved.

---

## 3. Phased Build-Out Roadmap & Coordination

> **Concurrency / Coordination Note:** Another agent is currently working on the `exl3-fork` C++/HIP extension (`exl3_mgemv` in `vllm_plugin/patches/exl3-fork/` and `~/models/exl3ext-dev`). All GPU jobs MUST acquire `flock /tmp/claude-1000/gpu.lock` and stay below the 15,900 MiB VRAM watchdog. To avoid merge conflicts, this session prioritizes **disjoint `vllm_plugin/exl3rocm/` Python/Triton modules** first, then coordinates on `exl3-fork` patches only when the tree is clean.

### Phase 1A — Disjoint Plugin Fusions & Bandwidth Cuts (Immediate, zero conflict with `exl3-fork` work)
1. **Zero-copy `linear_dense_tail` + 4-row-only inject tail (`exl3rocm/qwen4.py`)**
   - At `M > 1`, pass `y[:, :n]` directly into `exl3_gemv_mr_fused` (eliminates 80 temp allocs + 80 `copy_` kernels = ~200 µs + 80 graph nodes in MTP / `2x64k-host`).
   - Compute only the 4 real `block_inject` rows in `_tail_dot` and zero-fill the 12 padding columns (or skip them where unused), eliminating 15.7 MB of zero weight reads per step (~150–200 µs saved).
   - Gate with existing `EXL3_HC_EXL3=down`; bitwise/numeric verification test.
2. **W8A16 per-row INT8 `hc_up` inside `hc_up_mix.kd` (`exl3rocm/hc_decode.py`, `exl3rocm/qwen4.py`)**
   - Quantize the dequantized `input_mix_weight_up` (originally 8-bit EXL3 in checkpoint) to symmetric per-row `int8` + `fp16` scale (`EXL3_HC_UP_INT8=1`, default on or opt-in after KL check).
   - Cuts `hc_up` DRAM reads in HALF (**340 MB → 170 MB**, **-0.30 to -0.40 ms/step** in plain & MTP) AND **frees ~165 MiB VRAM** across all profiles!
   - Verify KL divergence against FP16 `hc_up` and relative error.
3. **Fuse GDN spec-decode glue kernels (`exl3rocm/gdn_spec_decode.py`, `EXL3_GDN_SPEC_FUSE=1`)**
   - Audit the 8 extra PyTorch kernels per GDN layer around `fused_sigmoid_gating_delta_rule_update_kernel` in `vendor/vllm-main/vllm/models/qwen4_exp/amd/`.
   - Collapse pre-GDN and post-GDN elementwise/cat/copy chains into 1–2 Triton kernels (**-240 graph nodes, ~1.0 ms/step saved** on MTP-1/2/3 and DFlash2!).
4. **Fuse QSA indexer decode kernels (`exl3rocm/qsa_indexer_fused.py`, `EXL3_QSA_INDEXER_FUSE=1`)**
   - Audit the ~15 tiny PyTorch/Triton ops per QSA layer in `vendor/vllm-main/vllm/models/qwen4_exp/amd/{qsa.py,qsa_indexer.py}`.
   - Fuse Q/K norm + index/gather + mRoPE + compress + store glue (**-120 to -180 graph nodes, ~0.4–0.6 ms/step saved** in BOTH plain and MTP!).

### Phase 1B — EXL3 HIP Kernel Upgrades (`vllm_plugin/patches/exl3-fork/`, coordinated with concurrent agent)
5. **Fix Wall 1 (`exl3_mgemv` + dead LDS):**
   - Zero dead LDS (`sh_b_dq`/`sh_b_quant`) when `!lds_core`.
   - Eliminate 32×/128× redundant input Hadamard via 128-col-group block tiling (in-block `had_out`, zero atomics) and/or fused `had_out(g/u) + silu_mul + had_in(down)` (`had_hf_r_128_guad_inner`).
   - Target: routed experts **205 GB/s → ~450+ GB/s** (**-1.0 ms** plain, **-2.2 to -2.5 ms** MTP-2/3).
6. **Fix Wall 2 (`exl3_gemv_mr_fused` streaming-K + heterogeneous groups):**
   - Replace whole-`[M, K]` LDS staging with streaming 128-element K-chunk rotation (or pre-allocated L2-resident `A_had` when `m * k * 2 > 8 KiB`) so `hc_down` (`k=8192`) and `gdn_out`/`o_proj` (`k=4096`) run at full occupancy for `M=2..8` (and lift `MRF_MAX` to 16 for MTP `fc_hidden`).
   - Add heterogeneous-width group batching (`in_proj_qkv + in_proj_z`, `q + k + v + index_qk`: -60 launches/step).

### Phase 2 — Spec-Decode Scaling (MTP-2 / MTP-3 → 210–250+ tok/s)
7. **Cross-token expert deduplication (`exl3_mgemv_mr`)**
   - First measure real distinct-expert counts per layer at `T=2, 3, 4, 8` on Qwen4 decode.
   - Graph-safe 1-block GPU micro-bucketizer + multi-row `exl3_mgemv_mr` decoding each unique active expert once across all tokens routed to it.
8. **Draft `lm_head` tuning & fused argmax**
   - Sweep `EXL3_DRAFT_VOCAB_BLOCKS` (256 / 384 / 512 vs 640) on acceptance vs latency; fuse top-1 argmax into the draft `lm_head` epilogue.

### Phase 3 — DFlash2 Re-evaluation & Compression (Target: 250–320+ tok/s)
9. **Re-benchmark DFlash2 after Phases 1–2** (with `M=4..8` fixed and expert dedup active).
10. **Quantize DFlash2 drafter (395M params) to INT4 / EXL3 (~220 MiB vs 757 MiB FP16):** cuts draft step from ~2.5–3.5 ms to <1.0 ms and frees ~530 MiB VRAM for `N=5..7` GDN spec states.
11. **Cut GDN spec-decode state VRAM** (investigate fp16 state or single-checkpoint replay instead of `1+N` full snapshots) and remove `.clone()` copies in `dflash.py:47`.

### Phase 4 — Final Bandwidth & Host Gap Polish
12. **Profile Octave’s fixed ~8% decode overhead vs FP8** (`sparse_wmma` + `store` + `window_store` = 406 µs).
13. **Re-test 2–3 bpw `mcg` decode ALU** *only* after Wall 1 is fixed.
14. **Root-cause the "two speed modes" (99 vs 84 tok/s, ~2 ms inter-step gap):** profile PLE CPU `np.unique` + mmap gather overlap and host submission jitter.

---

## 4. Target Progression Summary

| Milestone | Plain `64k` | `mtp1-64k` / MTP-2 | MTP-3 | DFlash2 (`N=5..7`) |
|---|---:|---:|---:|---:|
| Baseline (`fc38404`) | 99 tok/s (10.1 ms) | 124 / 136 tok/s | 119 tok/s (cliff) | ~75–100 tok/s (pre-0005/0006) |
| After Phase 1A (Plugin fusions + W8A16 `hc_up`) | ~112–120 tok/s | ~145–165 tok/s | ~135–145 tok/s | ~110–130 tok/s |
| After Phase 1B (HIP `mgemv` + `mr_fused` fixes) | ~135–155 tok/s | ~190–225 tok/s | ~200–240 tok/s | ~160–210 tok/s |
| After Phase 2 (MoE dedup + draft head) | ~145–165 tok/s | ~215–250 tok/s | ~235–275 tok/s | ~210–260 tok/s |
| After Phase 3 (Quantized DFlash2 + GDN state) | ~150–170 tok/s | ~220–255 tok/s | ~240–280 tok/s | **~260–330+ tok/s** |

---

## 5. Implemented Work & Verified Results (2026-12-08)

### 5.1 Phase 1A — Plugin Fusions & W8A16 `hc_up` (Landed in `vllm_plugin/exl3rocm/`)
1. **Zero-copy `linear_dense_tail` + active-rows-only `_tail_dot`** ([qwen4.py](../vllm_plugin/exl3rocm/qwen4.py), [plugin.py](../vllm_plugin/exl3rocm/plugin.py))
   - Writes `exl3_gemv_mr_fused` and rowwise `exl3_gemm` directly into strided column slice `y[:, :n]` (zero copy; removes 80 temp buffers + 80 copies in MTP / `2x64k-host`).
   - `_tail_dot` (`BLOCK=2048, num_warps=8`, extended to `M <= 8`) reads only `active_tail=4` loaded inject rows instead of 16 and zero-fills padding rows `[4, 16)` in-kernel (100% bitwise exact vs full 16-row matmul).
2. **W8A16 per-row INT8 `hc_up` + multi-row weight reuse (`M=2..8`)** ([hc_decode.py](../vllm_plugin/exl3rocm/hc_decode.py), `EXL3_HC_UP_INT8=1` default)
   - Quantizes `GatedResidual.input_mix_weight_up` (`[8192, 256]`) post-load to symmetric per-row `int8` + `fp16` scale and drops the FP16 weight (**frees 154–174 MiB VRAM** across the 81–84 HC sites). Prefill uses one shared 4 MiB in-place dequant scratch buffer.
   - Multi-row `hc_up_mix_mr` (`M_CONST` specialized; `BLOCK_H=8` for `M=3,4`) loads each weight tile once across `M` rows.
   - Cold-DRAM HIP-graph microbenchmark (`ring=48`, 192 MiB FP16 / 96 MiB INT8):
     - `M=1`: `10.01 → 6.72 µs` (1.49×) | `M=2`: `9.83 → 6.98 µs` (1.41×) | `M=3`: `10.65 → 7.60 µs` (1.40×) | `M=4`: `12.01 → 8.71 µs` (1.38×) | `M=8`: `25.77 → 14.61 µs` (1.76×).
   - **Perplexity check (24,356 tokens, 4-file repo corpus, `--ppl`):** `4.35661 (FP16) → 4.35862 (INT8)` (**+0.00046 nats / +0.046%**, symmetric across chunks: 6 improved, 6 slightly higher).
3. **ROCm Triton fused GDN spec-decode enabled for FP16** ([gdn_spec_decode.py](../vllm_plugin/exl3rocm/gdn_spec_decode.py), `EXL3_GDN_SPEC_FUSE=1` default)
   - Hooks `QwenGatedDeltaNetAttention._fused_gdn_decode_unsupported_reason` and `forward_cuda` on ROCm to allow `torch.float16` through `fused_gdn_decode_post_conv_mtp_triton`.
   - GPU unit test (`T=2,3,4`): state diff `0.000e+00`, output diff `0.0–1.2e-4` (1 ULP fp16), **3.1× faster** per layer (`210 → 67 µs` eager; `9.96 µs` in HIP graph).
4. **Fused QSA indexer prepare + `mul_sigmoid` output gate** ([qsa_indexer_fused.py](../vllm_plugin/exl3rocm/qsa_indexer_fused.py), `EXL3_QSA_INDEXER_FUSE=1`, `EXL3_QSA_GATE_FUSE=1` defaults)
   - Runs indexer Q/K RMSNorm + MRoPE + group compression + circular-buffer update in one Triton kernel (`4.24 µs/layer` in HIP graph), keeping Octave KV update and HiSparse intact.
   - `mul_sigmoid` fuses `flat_output * torch.sigmoid(gate)` (`0.000e+00` bitwise exact).
   - **Impact on full MTP-2 step trace** (`p6_mtp2.json` vs `p1a_mtp2_on.json`): **1,841 → 1,252 kernels (-589 kernels / -32%)**, active GPU time **15.67 → 14.02 ms (-1.65 ms)**.
   - **HiSparse compatibility:** 8k needle test with HiSparse + Octave + MTP-1 + Phase 1A passed **5/5** (`121.6 tok/s` decode).

### 5.2 Phase 1B & Phase 2 — Streaming-LDS `exl3_gemv_mr_fused` + Graph-Safe MoE Expert Dedup
- **Real-model MoE cross-token expert overlap measured on Qwen4-35B-A3B** (40 layers × 95 decode tokens, prose + code):
  - `T=2` (16 slots): `12.77` distinct (**20.3%** DRAM save)
  - `T=3` (24 slots): `16.67` distinct (**30.6%** DRAM save)
  - `T=4` (32 slots): `20.18` distinct (**37.0%** DRAM save)
  - `T=6` (48 slots): `26.07` distinct (**45.7%** DRAM save)
  - `T=8` (64 slots): `31.69` distinct (**50.5%** DRAM save)
- **Exported C++/HIP fork patch:** [0008-streaming-mrf-and-moe-dedup.patch](../vllm_plugin/patches/exl3-fork/0008-streaming-mrf-and-moe-dedup.patch) (kept in `patches/exl3-fork-experimental/` so it does not collide with the concurrent agent's `0007` patch; tested in isolated `/tmp/exl3ext-p1b2`).
  1. **Dead-LDS removal** (`exl3_gemv_kernel_rdna.hip.h`, `exl3_gemv_rdna.hip`, `exl3_mgemv_rdna.hip`): eliminates unused `sh_b_dq`/`sh_b_quant` LDS when `!lds_core`.
  2. **Streaming-LDS `exl3_gemv_mr_fused` (`M=2..16`)** (`exl3_gemv_mr_rdna.hip`, `EXL3_GEMV_MRF_STREAM=1`, plugin `EXL3_MRF_MAX=16` in [ops.py](../vllm_plugin/exl3rocm/ops.py)): streams 128-element Hadamard chunks per warp with overlapped `sh_a`/`sh_red`, capping LDS at `12–32 KiB` independent of `K` and extending `MR` to 16 (covers MTP `fc_hidden` `M=12, 16`). **22/22 shapes bitwise exact (`max_err=0.00e+00`)** vs `m=1`. Cold-DRAM `hc_down M=4`: `14.32 µs` (`1.15 ms` vs ~3.4 ms fallback); `gdn_out M=3`: `18.53 µs` (`340 GB/s`, down from `26.8 µs`).
  3. **Graph-safe deduplicated MoE (`exl3_mgemv_dedup` + Triton `moe_dedup_ids`)** (`exl3_mgemv_rdna.hip`, [moe_ops.py](../vllm_plugin/exl3rocm/moe_ops.py), `EXL3_MOE_DEDUP=1` default when extension supports it, `_MOE_DEDUP_MIN_T=2`): parallel `moe_route` + 1-block `moe_dedup_ids` + flat 1-warp-per-slot `had_in`/`had_out` + weight-reusing `exl3_mgemv_dedup_dot_kernel_splitk` (`u_cnt==0` early exit). **100% bitwise exact (`max_err=0.00e+00`)** across `T=1..8` and NaN graph-capture safe.
     - Cold-DRAM HIP-graph 40-layer MoE microbenchmark:
       - `T=2`: `3.30 → 2.72 ms` (**1.21×**, -0.58 ms)
       - `T=3`: `3.85 → 3.04 ms` (**1.27×**, -0.81 ms)
       - `T=4`: `4.84 → 3.81 ms` (**1.27×**, -1.03 ms)
       - `T=8`: `8.60 → 5.79 ms` (**1.49×**, -2.81 ms)

### 5.3 Phase 3 — W8A16 G128 INT8 DFlash2 + `hc_down`, Draft-Vocab `compute_candidates`, Hetero `mr_fused` & `STREAM_THRESH_KB=4`
1. **Single-kernel Triton WMMA + Fused Split-K W8A16 G128 linear** ([w8a16_linear.py](../vllm_plugin/exl3rocm/w8a16_linear.py), `torch.ops.exl3rocm.w8a16_g128_linear`)
   - Symmetric group-128 INT8 (`wq [N, K]`, coalesced group-major `sc_t [K//128, N]`), chosen after auditing the real `Qwen4-35B-A3B-Dflash2` checkpoint where `fc.weight` (`[2048, 10240]`, concatenating 5 target layers) has 2.3× lower RMSE at `G=128` (`0.00935` vs `0.02162` per-row).
   - Completion-counter Split-K epilogue (`tl.store(..., cache_modifier=".cg")` + `tl.debug_barrier()` + `tl.atomic_add(..., sem="acq_rel", scope="gpu")` + `tl.atomic_xchg(..., 0)`) eliminates the second `splitk_reduce_kernel` launch (**-90 launches/step** on MTP-3, **-114 launches/step** on DFlash2). Stress-tested 8,100× under HIP graph replay (`max_rel <= 6.5e-4`, zero residual counters).
2. **W8A16 G128 INT8 DFlash2 drafter + draft-vocab `compute_candidates` + zero-clone taps** ([dflash.py](../vllm_plugin/exl3rocm/dflash.py), `EXL3_DFLASH_INT8=1`, `EXL3_DFLASH_DRAFT_VOCAB=1`, `EXL3_DFLASH_ZERO_CLONE=1` defaults)
   - Quantizes all 33 dense FP16 DFlash2 linears (including `_fused_kv_weight`) post-load after `_residual_scale_fix` (`521 → 265 MiB`, **256 MiB VRAM freed**), cutting drafter GEMMs **3.78×** (`2.54 ms → 0.67 ms`, `down_proj` `183 → 26.3 µs`, `fc` `159 → 40.9 µs` / `512 GB/s`).
   - Patches `DFlash2Qwen3ForCausalLM.compute_candidates` to score only target `lm_head`'s pruned `exl3_draft_groups` (`83,968 / 248,320` cols = 33.8%) and remap top-k candidate IDs back to global vocabulary indices for `CandidateSelector`, cutting draft `lm_head` + `topk` from `1.07 ms → 0.33 ms` (**-0.74 ms/step**) with zero acceptance drop.
   - Removes 5 tap `.clone()` copies/step when `hc_two_stage_max_tokens == 0`, cutting graph capture activation memory from `0.22 → 0.12 GiB`.
3. **W8A16 G128 INT8 `hc_down` eliminating the `M >= 5` `swmmac_gemm` cliff** ([hc_decode.py](../vllm_plugin/exl3rocm/hc_decode.py), `EXL3_HC_DOWN_INT8=1` default when `EXL3_HC_EXL3=0`)
   - Profiling `p3_dflash_n5.json` revealed vLLM's `rocm_unquantized_gemm_impl` switches from `wvSplitK` (`M <= 4`, `~11.9 µs`) to `swmmac_gemm` (`M = 5..8`), where the 81 dense FP16 `hc_down` (`[272, 8192]`) layers spiked to **`36.65 µs/call`** (`2.40 ms/step`).
   - Quantizing dense `hc_down` to W8A16 G128 runs in **`8.16–8.21 µs`** single-kernel across `M = 1..8` (**4.46× faster** than `swmmac` at `M = 5, 6`, **1.35× faster** than `wvSplitK` at `M = 4`), frees another **`~178 MiB` VRAM** (**340+ MiB combined** with `hc_up` INT8, making `EXL3_HC_EXL3=0` smaller than baseline `hc=down`!), and keeps 24,356-token perplexity within noise (`4.35661 → 4.3632`, **+0.00150 nats / +0.15%**).
4. **Heterogeneous-width flat-block `exl3_gemv_mr_fused` + `EXL3_GEMV_MRF_STREAM_THRESH_KB=4`** (`0008b-mrf-hetero-and-4k-stream.diff`, [ops.py](../vllm_plugin/exl3rocm/ops.py), `EXL3_MRF_HETERO=1`)
   - Flat-block group dispatch (`blk_off`, `ctr_off`, `size_n`, `EXL3_GEMV_MR_FUSED_HETERO` capability attr) merges unequal-width groups sharing `K` (`in_proj_qkv` 8192 + `in_proj_z` 4096, QSA `q+k+v`, and `lm_head` `[81920, 164352, 2048]` / `[81920, 2048]`) into single launches with zero idle CTAs (**-43 launches/step**, bitwise exact on `gdn_qkvz` & `qsa_qkv`).
   - Sweeping `EXL3_GEMV_MRF_STREAM_THRESH_KB` (`0..48 KiB`) disproved the 30 KiB hypothesis: keeping LDS streaming active at **`4 KiB`** maximizes CU occupancy on `gfx1201` across all multi-row sizes (`M=4 2048->4096`: `31.1 → 19.2 µs`; `M=6 2048->8192`: `66.6 → 41.0 µs`; `M=4 lm_head`: `220.7 µs` / **`570 GB/s`**; `M=6 lm_head`: `367.8 → 260.4 µs` / `483 GB/s`).
   - Sweeping `EXL3_DRAFT_VOCAB_BLOCKS` on MTP-3 (`384` vs `640`): `384` dropped acceptance (`1905/3501` vs `1933/3420`) and net speed (`181.93` vs `186.28 tok/s`), confirming **`640`** as optimal.

### 5.4 Phase 4 — Unified `0001`–`0010` + `MR=6` / Pipelined `0008` + Fused Shared+Routed Multi-Token MoE (`exl3_mgemv_dedup_shared`)
1. **Unified [0008-streaming-mrf-and-moe-dedup.patch](../vllm_plugin/patches/exl3-fork/0008-streaming-mrf-and-moe-dedup.patch) cleanly rebased atop `HEAD` (`0001`–`0007` + `0009` + `0010`, verified via `git apply --check`):**
   - **`MR=6` / `MAX_SLOTS=6` + `0007` software-pipelined trellis loads (`Exl3WordRec`/`Exl3WordSeq`)** in both `exl3_gemv_mr_fused` (`exl3_gemv_dot_chunk_mr_lds` & `exl3_gemv_dot_tile_direct_mr_lds`) and `exl3_mgemv_dedup`, plus batched `exl3_had_in_chunk_mr` using `0007`'s `exl3_had_r_128_vals` (loads `suh` once per chunk across all `m` rows).
   - **Grid-aware streaming LDS heuristic (`exl3_gemv_mrf_stream_thresh`)**: keeps `!splitk` (`lm_head`, 3,880 blocks) streaming at `4 KiB` (`586–602 GB/s`), small grids (`<= 128` blocks: `gdn_out`, `o_proj`, `shared_gate_up`) non-streaming up to `48 KiB` (avoiding pipeline flushes when occupancy is already grid-limited — `shared_gate_up` `18.1 → 9.9 µs`, `gdn_out M=3` `20.0 → 16.7 µs`), and larger grids (`> 128` blocks: `gdn_qkvz`, `qsa_qkv`) streaming above `16 KiB`.
   - **Bitwise GPU parity on unified `/tmp/exl3ext-unified`:** 40/40 single-group MRF + 9/9 hetero MRF + all `exl3_mgemv_dedup` (`K=2,3,4,6,7`, `T=1..8`) + real-checkpoint `test_gemv_groups.py` (320/320 at `497–526 GB/s`), `test_moe_shared.py` (64/64), and `test_mr_fused.py` (39/39 at up to `610 GB/s`) — all **100% bitwise equal** (`nz_ctr=0`).
2. **Fused Shared + Deduplicated Routed Multi-Token MoE (`exl3_mgemv_dedup_shared` + single-block `moe_route_dedup`)** ([moe_ops.py](../vllm_plugin/exl3rocm/moe_ops.py), [moe_decode.py](../vllm_plugin/exl3rocm/moe_decode.py), `EXL3_MOE_DEDUP_SHARED=1` default):
   - Extends `0009`'s 1-token shared+routed MoE fusion to multi-token speculative verification (`2 <= T <= 8`), cutting each MoE layer from **13 kernels down to 4** (`moe_route_dedup` → fused `gate+up` → fused `silu+down` → `moe_combine_shared`, **-360+ launches/step**).
   - Fuses input Hadamard into LDS (overlapped with `sh_red`), on-the-fly SiLU-mul (`exl3_dedup_act_routed` / `exl3_dedup_act_shared`) inside `down`, and 4-warp parallel output Hadamard via completion counters; keeps `cnt==1` (~60% of routed experts) and `cnt==2` (~25%) on lean register fast paths.
   - Uses **non-streaming `<= 16 KiB` LDS** on `T <= 4` (`4–5` blocks/CU) and **per-warp streaming `5–8 KiB` LDS** on `gate+up` for `T >= 5` (`MR >= 6`, `4×` lower LDS -> full CU occupancy while `cnt==1` stays non-streaming inside the same `5–8 KiB` budget).
   - **Verified 100% bitwise equal** across `(K_r, K_s) = (2,6), (3,6), (3,7), (4,6)` × `T = 2..8` (realistic, all-same, disjoint, and NaN logits, `nz_ctr=0`). Cold-DRAM 40L full MoE (shared + routed): `T=2` `2.67 ms`, `T=3` `2.93 ms`, `T=4` `3.70 ms`, `T=5` `4.28 ms`, `T=6` `4.35 ms`, `T=8` `5.83 ms`.

### 5.5 Verified End-to-End Qwen4-35B-A3B Benchmarks (`--bench-mtp 512`, 6 prompts / 3,066 tokens, `octave_k3v4`, low CPU load)

| Configuration | Weights VRAM | Card Peak | Total tok/s | Prompt 1 (Code) | Prompt 4 (Math) | `[code]` / `[chat]` | Step Time & Acceptance |
|---|---:|---:|---:|---:|---:|---:|---|
| Plain `M=1` (`hc=down`, Baseline) | 12.26 GiB | — | 92.53 tok/s | 97.42 tok/s | 97.96 tok/s | — | 10.81 ms/step |
| Plain `M=1` (`hc=0`, Phase 3 1k-W8A16) | 12.10 GiB | 15,190 MiB | 103.08 tok/s | 107.39 tok/s | 107.24 tok/s | — | 9.70 ms/step |
| **Plain `M=1` (Unified `0001`–`0010` + `hc=0` INT8)** | **12.10 GiB** | **15,224 MiB** | **129.34 tok/s (+39.8%)** | **129.38 tok/s** | **129.47 tok/s** | — | **7.73 ms/step** |
| MTP-2 Baseline (`exl3ext-main`, `hc=down`) | 12.64 GiB | — | 137.35 tok/s | 155.32 tok/s | 163.74 tok/s | — | 1723 / 2700 |
| MTP-2 Phase 3 (1k-W8A16 + KB=4 + hetero) | 12.46 GiB | 15,674 MiB | 184.68 tok/s | 213.44 tok/s | 218.89 tok/s | 202.4 / 186.8 | 12.66 ms/step, 1760 / 2622 |
| MTP-2 Unified (pre-4C) | 12.46 GiB | 15,711 MiB | 190.09 tok/s | 218.43 tok/s | 224.16 tok/s | — | 12.30 ms/step, 1760 / 2622 |
| **MTP-2 Phase 4C (Unified + `dedup_shared`)** | **12.46 GiB** | **15,753 MiB** | **208.05 tok/s (+51.5%)** | **239.21 tok/s** | **245.30 tok/s** | **230.2 / 211.4** | **11.24 ms/step**, 1760 / 2622 (2.34 tok/step) |
| MTP-3 Baseline (`fc38404`, LDS cliff) | 12.64 GiB | — | ~119 tok/s | — | — | — | ~21.7 ms/step |
| MTP-3 Phase 3 (1k-W8A16 + KB=4 + hetero) | 12.46 GiB | 15,680 MiB | 190.27 tok/s | 234.50 tok/s | 245.41 tok/s | 216.0 / 198.7 | 14.17 ms/step, 1932 / 3411 |
| MTP-3 Unified (pre-4C) | 12.46 GiB | 15,704 MiB | 197.33 tok/s | 242.04 tok/s | 254.48 tok/s | — | 13.68 ms/step, 1932 / 3411 |
| **MTP-3 Phase 4C (Unified + `dedup_shared`)** | **12.46 GiB** | **15,714 MiB** | **208.68 tok/s (+75.4%!!)** | **255.25 tok/s** | **268.53 tok/s** | **236.6 / 217.8** | **12.92 ms/step**, 1932 / 3411 (2.70 tok/step) |
| MTP-4 Phase 3 (FP16 `hc_down` `swmmac` cliff) | 12.63 GiB | 15,840 MiB | 144.99 tok/s | 176.61 tok/s | 226.79 tok/s | 184.1 / 149.3 | 19.84 ms/step, 2007 / 4264 |
| MTP-4 Phase 3 (1k-W8A16 `hc_down`) | 12.46 GiB | 15,754 MiB | 163.36 tok/s | 212.15 tok/s | 224.21 tok/s | 199.0 / 174.2 | 18.25 ms/step, 2044 / 4112 |
| MTP-4 Unified (`MR=6` + `0007`, pre-4C) | 12.46 GiB | 15,788 MiB | 191.26 tok/s | 235.67 tok/s | 246.22 tok/s | 225.0 / 201.0 | 15.60 ms/step, 2044 / 4112 |
| **MTP-4 Phase 4C (Unified + streaming `dedup_shared`)** | **12.46 GiB** | **15,790 MiB** | **199.82 tok/s (+37.8%)** | **245.79 tok/s** | **256.41 tok/s** | **233.8 / 209.5** | **14.93 ms/step**, 2044 / 4112 (2.99 tok/step) |
| DFlash2 `N=5` Phase 2 (`hc=down`, FP16 drafter) | 12.58 GiB | 15,727 MiB | 108.95 tok/s | 206.26 tok/s | 187.76 tok/s | 205.4 / 113.3 | 26.05 ms/step, 1997 / 5400 |
| DFlash2 `N=5` Phase 3 (1k-W8A16) | 12.37 GiB | 15,472 MiB | 183.67 tok/s | 254.88 tok/s | 275.71 tok/s | 246.0 / 199.8 | 15.94 ms/step, 2026 / 5235 |
| DFlash2 `N=5` Unified (`MR=6` + `0007`, pre-4C) | 12.37 GiB | 15,487 MiB | 191.96 tok/s | 266.94 tok/s | 288.64 tok/s | 257.1 / 209.3 | 15.25 ms/step, 2026 / 5235 |
| **DFlash2 `N=5` Phase 4C (Unified + streaming `dedup_shared`)** | **12.37 GiB** | **15,487 MiB** | **198.66 tok/s (+82.3%!!)** | **275.91 tok/s** | **298.17 tok/s** | **265.9 / 216.1** | **14.74 ms/step**, 2026 / 5235 (2.93 tok/step) |
| DFlash2 `N=7` Phase 3 (1k-W8A16) | 12.37 GiB | 15,698 MiB | 150.57 tok/s | 226.16 tok/s | 257.61 tok/s | 239.9 / 176.6 | 20.34 ms/step, 2073 / 7007 |
| **DFlash2 `N=7` Phase 4C (Unified + streaming `dedup_shared`)** | **12.37 GiB** | **15,699 MiB** | **174.14 tok/s (+15.7%)** | **260.41 tok/s** | **288.47 tok/s** | **252.1 / 184.7** | **17.59 ms/step**, 2073 / 7007 (3.07 tok/step) |

- **Recommended profiles on 16 GB RX 9070 XT:**
  - **Best all-round:** **MTP-3 (`EXL3_HC_EXL3=0`)** — **`208.68 tok/s`** overall (`12.92 ms/step`, Code `255.3`, Math `268.5`, `12.46 GiB` weights); **MTP-2** matches it closely at **`208.05 tok/s`** (`11.24 ms/step`) with slightly lower per-step latency on low-acceptance prose.
  - **Best for Code & Math:** **DFlash2 `N=5` (`EXL3_HC_EXL3=0`)** — **`198.66 tok/s`** overall, **`275.9 tok/s`** Code P1, **`298.2 tok/s`** Math P4, **`265.9 tok/s`** `[code]`, **`12.37 GiB`** weights (`15,487 MiB` card peak).

### 5.6 Remaining Promotion & Polish Items
1. **Promote `0008` + rebuild `~/models/exl3ext-main` (when coordinating with concurrent agent):**
   - Move [0008-streaming-mrf-and-moe-dedup.patch](../vllm_plugin/patches/exl3-fork/0008-streaming-mrf-and-moe-dedup.patch) into `vllm_plugin/patches/exl3-fork/` (slot `0008` is already reserved and verified to apply cleanly on `0001`–`0007` + `0009` + `0010`), rebuild `~/models/exl3ext-main`, and update `serve-qwen4.sh` profiles to default to `EXL3_HC_EXL3=0` (plus a `dflash2-n5` profile).
2. **Optional next micro-optimizations (diminishing returns — now near RX 9070 XT roofline):**
   - Replace vLLM's `swmmacGemmSplitK` on the 70 tiny FP16 `router`/`in_proj_ba` GEMMs at `M = 5..8` (`0.45 ms` vs `0.23 ms` in `wvSplitK` -> `~0.20 ms/step` on DFlash2 `N=5` / MTP-4).
   - Investigate the remaining `0.51–0.61 ms` in Octave `sparse_wmma` (`10–13x`, `39–61 µs/layer`) and `0.66–0.98 ms` in `hc_up_mix_mr` (native HIP `fdot2` INT8 kernel could approach `450+ GB/s` -> `~0.35–0.50 ms/step`).
