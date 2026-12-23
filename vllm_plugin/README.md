# exl3rocm: EXL3 weights in vLLM on the RX 9070 XT (gfx1201)

An out-of-tree vLLM quantization plugin that serves EXL3 (trellis-quantized)
checkpoints on RDNA4: Muse Glimmer 1.5 30B (see [its page](../docs/models/muse-glimmer.md)) and Qwen4-35B-A3B (dense EXL3 layers, EXL3 MoE experts, hyper-connections, the PLE n-gram
table) on **vLLM main** (commit `7f302bd`), built natively for gfx1201 by `tools/build_vllm_main.sh`.

Qwen3.8-27B was first released with this plugin on the community
[vllm-rocm-rdna4](https://github.com/Capicua25x/vllm-rocm-rdna4) 0.28.0 image; that release, with its launchers and
measurements, is [Luke458/qwen38-27b-exl3-rdna4](https://github.com/Luke458/qwen38-27b-exl3-rdna4). The plugin's
Qwen3.8-27B code paths on vLLM main remain; their launcher and the 2026-12-06/07 measurements are in this
repository's history (commit `8fd395e`).

It reuses the kernels of the pinned ROCm fork (`vendor/rocm_exl3`, plus `patches/exl3-fork/`). The plugin
structure is adapted from [0xSero/exl3xpu](https://github.com/0xSero/exl3xpu) (MIT).

Status: experimental. The launcher defaults to the Unbound checkpoint (`Luke6allo/Qwen4-35B-A3B-Unbound-EXL3-16GB`, 2.92 bpw, updated MTP head included). Also tested with Mia-AiLab's Qwen4-35B-A3B EXL3 16 GB on vLLM main
(text, reasoning and tool-call parsing; served with Qwen's updated MTP head spliced in, see
[`docs/QWEN4.md`](../docs/QWEN4.md#checkpoint-upgrade-2026-12-08); the EXL3 codebook is read per module, so a
`mul1` head loads into the `mcg` model).

## Layout

| path | what |
|---|---|
| `exl3rocm/plugin.py` | `exl3` quantization config, per-checkpoint-tensor ("group") linear method, fp8 / host embedding methods, EXL3 FusedMoE method, vLLM patches |
| `exl3rocm/ops.py` | opaque torch custom ops over the compiled kernel extension (incl. `EXL3_MRF_MAX=16`, `EXL3_MRF_HETERO=1`, `EXL3_GEMV_GROUPS=1`, `EXL3_MRW=1`, `EXL3_MRW_FUSE=1`, `EXL3_RECON_SLICE_N=8192`, `EXL3_TORCH_HGEMM=1`) |
| `exl3rocm/moe_ops.py` | routed-expert compute for EXL3 MoE layers (graph-safe GEMV + deduplicated multi-token `exl3_mgemv_dedup` + single-block `moe_route_dedup`, batched reconstruct for prefill with `EXL3_TORCH_HGEMM=1` + `EXL3_MOE_SHARE_WBUF=1`) |
| `exl3rocm/moe_decode.py`, `exl3rocm/csrc/moe_router/moe_router.hip` | whole-block Qwen4 MoE fast path (`EXL3_MOE_DECODE=1`, `EXL3_MOE_DEFER_COMBINE=1`): native gfx1201 HIP WMMA fused router + wave-parallel softmax/top-8/dedup (`EXL3_MOE_ROUTER_FUSE=1`), `0009` 1-token shared+routed fusion (`EXL3_MOE_SHARED_FUSED=1`), and `0008`/`0013` `T=2..16` fused shared+dedup-routed MoE (`EXL3_MOE_DEDUP_SHARED=1`) |
| `exl3rocm/w8a16_linear.py` | single-kernel Triton WMMA + completion-counter Split-K W8A16 group-128 INT8 linear and `M=1..3` `w8a16_rows_kernel` (`EXL3_W8A16_ROWS=1`) |
| `exl3rocm/w4a16_linear.py`, `exl3rocm/csrc/w4a16/w4a16_g64.hip` | native gfx1201 HIP WMMA asymmetric group-64 W4A16 INT4 linear, weights stored in the order the 16x16 matrix tiles read them (one Muse drafter layer 1,181 -> 434 µs) (`EXL3_DFLASH_INT4=1`, `EXL3_DFLASH_INT4_KEEP_FC=1`) + chunked 4 MiB `g64_dequant` prefill path (-100 MiB VRAM vs INT8 DFlash2) |
| `exl3rocm/hc_decode.py`, `exl3rocm/csrc/hc_up_mix/hc_up_mix.hip` | co-resident 64-WG native gfx1201 HIP WMMA fused HC combine/norm + W8A16 g128 down + INT8 up-mix (`EXL3_HC_FUSED_DU=1`), standalone HIP `hc_up_mix_int8` (`EXL3_HC_UP_HIP=1`), per-row INT8 up (`EXL3_HC_UP_INT8=1`), deferred MoE combine + `hc_combine_norm`, and W8A16 g128 `hc_down` (`EXL3_HC_DOWN_INT8=1`) |
| `exl3rocm/gdn_decode_fused.py` | single-launch Triton GDN decode (`EXL3_GDN_DECODE_FUSE=1`, `EXL3_GDN_DECODE_BA=1`): `in_proj_ba` + conv1d + delta-rule + gated RMSNorm with alignment-preserved HMA strides (0-byte spill), plus ROCm GDN prefill register-spill autotune config pruning (`EXL3_GDN_PRUNE_SPILL=1`, upstream `#74616`) |
| `exl3rocm/gdn_spec_replay.py` | GDN spec replay (`EXL3_GDN_SPEC_REPLAY=1`, one sequence with drafts): one recurrent-state slot per GDN layer instead of 1 + drafts; the fused decode kernel stores each draft's step inputs (k, v, decay, beta) in a per-layer ring and replays the accepted ones, and vLLM's prefix-cache state copies are rewritten to replay them (93 / 155 fewer KV blocks per 256k request with MTP-3 / DFlash2 `N=5`, +8-10% decode) |
| `exl3rocm/gdn_spec_decode.py` | enables ROCm Triton `fused_gdn_decode_post_conv_mtp_triton` for FP16 speculative verification (`EXL3_GDN_SPEC_FUSE=1`) |
| `exl3rocm/qsa_indexer_fused.py` | fused QSA indexer Q/K RMSNorm + MRoPE + compression + ring write (`EXL3_QSA_INDEXER_FUSE=1`) and `mul_sigmoid` output gate (`EXL3_QSA_GATE_FUSE=1`) |
| `exl3rocm/vram_opt.py`, `exl3rocm/upstream_fixes.py` | shared CUDA/HIP graph-capture stream (`EXL3_SHARED_CAPTURE_STREAM=1`), top-k/top-p/sort installer, and upstream correctness backports (`EXL3_UPSTREAM_FIXES=1`: `#70439` MTP shift barrier, `#75342` QSA ring null-block guard, `#63851` hybrid KV eviction order, `#71874` DFlash ctx-limit slot) |
| `exl3rocm/topk_topp_rdna4.py` | 64-split RDNA4 Triton top-k/top-p sampler (`EXL3_ROCM_TRITON_TOPK_TOPP=1`) and HiSparse int32 sort (`EXL3_HISPARSE_TRITON_SORT=1`), eliminating `torch.sort` GPU code objects |
| `exl3rocm/qwen4.py` | EXL3 dequantization of Qwen4's hyper-connection weights into dense/INT8 tensors while loading |
| `exl3rocm/qwen4_ngram.py`, `tools/quantize_ple_int8.py` | Qwen4's 38 GiB PLE n-gram table served from checkpoint files through the page cache (ROCm) with overlapped multi-chunk prefill lookahead (`EXL3_PLE_LOOKAHEAD=1`) and optional 19.4 GiB `int8row` PLE sidecar (`EXL3_PLE_INT8=auto`) |
| `exl3rocm/octave.py` | Octave KV exact-window tables sized by `max_num_seqs` (elided under HiSparse via `EXL3_HISPARSE_DROP_WTAB=1`) |
| `exl3rocm/vision_cpu.py` | `EXL3_VISION_CPU=1`: the Qwen3-VL vision tower on the CPU in fp32 (the `vision-64k` / `vision-128k` profiles) |
| `exl3rocm/dflash.py` | DFlash2 drafter support for Qwen4 (target taps, shared EXL3 head, fp16 residual scaling, host codebooks, W4A16-g64 INT4 `EXL3_DFLASH_INT4=1` + `EXL3_DFLASH_INT4_KEEP_FC=1` / W8A16-g128 INT8 `EXL3_DFLASH_INT8=1`, 1-launch 5-layer context KV + per-layer query QK-norm/RoPE/KV-write fusion `EXL3_DFLASH_KV_FUSE=1`, SWA hybrid page fit `EXL3_DFLASH_SWA_PAGE_FIT=1` `#70677`, ctx-limit guard `#71874`, draft-vocab `compute_candidates` `EXL3_DFLASH_DRAFT_VOCAB=1`, zero-clone taps `EXL3_DFLASH_ZERO_CLONE=1`) |
| `exl3rocm/muse_fuse.py` | Muse Glimmer decode: post-norm + add + pre-norm, q/k norm + RoPE (plus direct paged K/V cache write on SWA layers via `EXL3_MUSE_KV_FUSE=1`), and the output gate as one Triton kernel each (`EXL3_MUSE_FUSE=1`); q, k, v and gate projections share one launch (`EXL3_MUSE_FUSE_GATE=1`) |
| `tools/serve_bench.py` | decode benchmark against a running server: four fixed prompts, ms/step and tokens/step from `/metrics` |
| `exl3rocm/vision_stream.py` | `EXL3_VISION_STREAM=1`: the vision tower on the GPU with its weights constructed and loaded directly in pinned host memory (`EXL3_VISION_STREAM_HOST_INIT=1`), streamed in block by block per image |
| `exl3rocm/hisparse_qsa.py` | Qwen4 QSA main K/V in pinned host RAM through vLLM's HiSparse on the AMD/Octave path (the `*-host` profiles, with MTP-1..3 or DFlash2); slim `128`-row per-layer + shared `2048`-row prefill exact ring (`EXL3_HISPARSE_SLIM_RING=1`), shared prefill staging, chunked resident gather, allocator trim, exact-ring reset on request admission (prefix caching); env: `EXL3_HISPARSE_EXACT=0`, `EXL3_HISPARSE_SLIM_RING=0`, `EXL3_HISPARSE_TRIM_MIB`, `EXL3_HISPARSE_PERSISTENT_STAGING=0`, `EXL3_HISPARSE_MEMLOG=N` |
| `exl3rocm/hisparse_resolver.py`, `exl3rocm/csrc/hisparse_resolver/resolver.hip` | L2-scratch HiSparse residency resolver (`EXL3_HISPARSE_L2_RESOLVER=1`): moves `hash_keys`, `hash_vals`, and `lru_out` out of RDNA4's 64 KiB LDS into `< 0.5 MiB` L2-hot per-request global scratch (LDS drops to 2.3–4.9 KiB), unlocking 256k MTP-3 and DFlash2 `N=5`; JIT-built into `~/.cache/exl3rocm/hisparse_resolver/` |
| `exl3rocm/phase_temperature.py` | Zero-sync GPU phase-aware sampling (`EXL3_THINK_TEMPERATURE=0.90`, `EXL3_ANSWER_TEMPERATURE=0.6`): raises temperature inside `<think>` and cools after `</think>` |
| `exl3rocm/octave_exact.py`, `exl3rocm/csrc/octave_exact/` | Octave sparse attention with exact recent/sink rows keyed by logical position (for HiSparse's hot and staged rows) + `sparse_wmma` empty-split/trailing-padding early exit (`EXL3_OCTAVE_EARLY_EXIT=1`): vLLM's `geometry.hip` patched at build time, JIT-built on first use into `~/.cache/exl3rocm` |
| `exl3rocm/kv_dequant.py` | Triton gather + dequantize of 8-bit and 4-bit KV blocks for prefill attention |
| `exl3rocm/kv_int4.py` | 4-bit KV cache (`int4_per_token_head`): cache write, decode / MTP-verify attention, prefill |
| `exl3rocm/kv_means.pt` | per-layer K/V channel means that center the 4-bit cache (from `tools/calib_kv_means.py`) |
| `run_exl3_native.sh` | native launcher (vLLM main in `.venv-vllm`, no container); `../serve-qwen4.sh` wraps it |
| `tools/build_vllm_main.sh` | native build: vLLM main at the pinned commit, torch 2.14.0+rocm7.2 venv, amdsmi, plugin, extension |
| `native/` | build inputs: tested package lock, constraints / overrides, build requirements, CMake stubs for hipFile and hipSPARSELt |
| `tools/build_ext_native.sh` | build the kernel extension natively against a venv's torch (C++20 for torch 2.14) |
| `tools/splice_mtp_head.py` | replace a checkpoint's MTP head (`mtp.*` tensors) with another file's, e.g. Qwen's updated head from turboderp's EXL3 repo |
| `tools/bench_client.py` | single-stream decode benchmark (OpenAI API) |
| `tools/check_octave_exact.py` | GPU check: the exact-ring kernel and ring store against vLLM's stock Octave sparse kernel |
| `tools/check_hisparse_resolver.py` | GPU parity & microbenchmark: L2-scratch HiSparse resolver vs stock LDS and CPU reference (MTP-2, MTP-3, DFlash2 `N=5`/`N=7`) |
| `tools/longctx_bench.py`, `tools/concurrency_bench.py` | long-prompt prefill/decode, concurrent streams |
| `tools/calib_kv_means.py` | recompute `kv_means.pt` (written for the 0.28 image: adapt its model path) |
| `patches/exl3-fork/` | kernel patches `0001`–`0017` on the pinned fork (decode GEMV, multi-row verify GEMV, graph-safe fused Hadamards, lane-0 reduction fix, RDNA4 issue-rate pipelining, streaming hetero MRF + fused shared/dedup multi-token MoE, 1-token shared MoE, mixed-width grouped GEMV, rotation-overlap prefetch, slim serving VRAM build, segment multi-token MoE, fused MoE prefill, WMMA multi-row GEMV, 1–8 bpw RDNA4 dequant trim + adaptive/paired/fused MRW + DPP MoE WMMA) |
| `tests/sweep_op.py` | fault-isolation sweep of the op over every checkpoint shape |
| `tests/offline_probe.py` | offline load + greedy generation, options as JSON |

## Quick start

See the [top-level quickstart](../README.md#quickstart) and the model pages in [`docs/models/`](../docs/models) for the full commands. In short:

```bash
vllm_plugin/tools/build_vllm_main.sh                              # vLLM + plugin + extension (~/models/exl3ext-main)
vllm_plugin/run_exl3_native.sh <model-dir> qwen4-35b-a3b <flags>    # or ../serve-qwen4.sh <profile>
```

The launcher binds `127.0.0.1:8000`. `run_exl3_native.sh` uses `VENV` (default `.venv-vllm`, where the plugin
is installed editable) and `EXL3_EXT_DIR` (default `~/models/exl3ext-main`), keeps vLLM's and Triton's caches in
`~/.cache/vllm-main-exl3`, and passes the environment through.

## Qwen4-35B-A3B on vLLM main (updated 2026-12-22)

Profiles, flags and measurements are in `../serve-qwen4.sh`, [`docs/BANDWIDTH_OPTIMIZATION_PLAN.md`](../docs/BANDWIDTH_OPTIMIZATION_PLAN.md), and [`docs/QWEN4.md`](../docs/QWEN4.md#16-gb-profiles).
Common flags: `--max-num-seqs 1 --max-num-batched-tokens 1024 --tokenizer-mode hf
--reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4`, with `VLLM_USE_BREAKABLE_CUDAGRAPH=1`,
`EXL3_EXPANDABLE_SEGMENTS=0`, `EXL3_HC_EXL3=0`, `HSA_SCRATCH_SINGLE_LIMIT=33554432`, `HIPBLASLT_WORKSPACE_SIZE=4096`
(torch's hipBLASLt workspace per GEMM stream: 4 MiB instead of 76), `EXL3_QSA_LOGITS_MIB=32`, and the native HIP
decode / W4A16-g64 DFlash2 / PLE lookahead defaults (`EXL3_HC_FUSED_DU=1`, `EXL3_MOE_ROUTER_FUSE=1`,
`EXL3_DFLASH_INT4=1`, `EXL3_PLE_LOOKAHEAD=1`). All `*-host` profiles enable prefix caching and
`"indexer_kv_dtype":"fp8"`; non-host profiles pass `--no-enable-prefix-caching`. Text profiles add
`--language-model-only` and `EXL3_TEXT_ONLY=1`.
"Peak" is the launcher's VRAM budget on the Unbound checkpoint (2.92 bpw; measured process `fdinfo` in brackets;
4-prompt decode suite measured 2026-12-22 for the top four speculative profiles, 137k needle + image peaks from
2026-12-12); desktop headroom is `15,900 MiB − peak`. GPU-only profiles were measured on the stock checkpoint before
2026-12-12 and are listed at that peak + 473 MiB; the stock checkpoint peaks ~470 MiB lower in every profile.

| profile | KV flags | spec / mode flags | peak (fdinfo) | decode |
|---|---|---|---:|---|
| `vision-dflash2-n6-256k-host` *(default w/ DFlash2)* | `octave_k3v4`, `262144`, `463470592` (`fp8` idx) | DFlash2 `N=6` INT4, `[1,7]`, HiSparse 2 GiB host + PC, `device_buffer_size` 15232 (L2 resolver), streamed vision | 14,605 MiB v1.1 / 14,879 v2.0 (**14,170** / **14,451** 4-prompt) | **282.2 tok/s** v2.0 incoai (**387 math / 316 SQL**, 13.91 ms/step); **273.3** v1.1 RadixArk (**13.51 ms/step**) |
| `vision-dflash2-256k-host` | `octave_k3v4`, `262144`, `450101248` (`fp8` idx) | DFlash2 `N=5` INT4, `[1,6]`, HiSparse 2 GiB host + PC, `device_buffer_size` 13056 (L2 resolver), streamed vision | 14,590 MiB (**14,154** 4-prompt) | **247.2 tok/s** INT4 / **259.0** INT8 (13.59 ms/step, pre-backports) |
| `vision-dflash2-n7-256k-host` | `octave_k3v4`, `262144`, `476839936` (`fp8` idx) | DFlash2 `N=7` INT4, `[1,8]`, HiSparse 2 GiB host + PC, `device_buffer_size` 17408 (L2 resolver), streamed vision | 14,625 MiB (**14,184** 4-prompt) | **251.1 tok/s** served (**372 math**, 14.95 ms/step, pre-backports) |
| `vision-mtp3-256k-host` *(fallback default)* | `octave_k3v4`, `262144`, `463470592` (`fp8` idx) | MTP-3, `[1,4]`, HiSparse 2 GiB host + PC, `device_buffer_size` 10880 (L2 resolver), streamed vision | 14,645 MiB v1.1 / 14,919 v2.0 (**14,244** / **14,517** 4-prompt) | **248.0 tok/s** v2.0 (**193 prose / 297 math**, 12.56 ms/step); **250.8** v1.1 (**12.22 ms/step**) |
| `vision-mtp2-256k-host` | `octave_k3v4`, `262144`, `436731904` (`fp8` idx) | MTP-2, `[1,3]`, HiSparse 2 GiB host + PC, `device_buffer_size` 6528, streamed vision | 14,610 MiB (**14,520** at 28 MiB less KV) | **190.5 tok/s** served (233 code, pre-Wave 2) |
| `vision-dflash2-128k-host` | `octave_k3v4`, `131072`, `405536768` (`fp8` idx) | DFlash2 `N=5` INT4 at 128k | 14,460 MiB (~14,395 120k) | **195.2+ tok/s** served (287+ code) |
| `vision-mtp2-128k-host` | `octave_k3v4`, `131072`, `369885184` (`fp8` idx) | MTP-2, `[1,3]`, HiSparse 2 GiB host + PC, `device_buffer_size` 6528, streamed vision | 14,440 MiB (**14,345** at 28 MiB less KV) | **190.4 tok/s** served (232 code) |
| `mtp2-128k-host` | `octave_k3v4`, `131072`, `369885184` (`fp8` idx) | MTP-2, `[1,3]`, HiSparse 2 GiB host + PC, `device_buffer_size` 6528 | 14,375 MiB (**14,281** at 28 MiB less KV) | **192.3 tok/s** served (242 code) |
| `256k-host` | `octave_k3v4`, `262144`, `566231040` (`fp8` idx) | `--enable-prefix-caching`, HiSparse 2 GiB host, `[1]` | 14,280 MiB (**14,207**) | **124.8 tok/s** served, 136.9 offline |
| `vision-256k-host` | `octave_k3v4`, `262144`, `566231040` (`fp8` idx) | as `256k-host`, streamed vision | 14,320 MiB (**14,246**) | **120.4 tok/s** served |
| `mtp3-64k` | `octave_k3v4`, `65536`, `629145600` | MTP-3, `[1,4]` | 15,334 MiB | **208.7 tok/s** offline (stock) (255 code / 269 math) |
| `mtp2-64k` | `octave_k3v4`, `65536`, `629145600` | MTP-2, `[1,3]` | 15,333 MiB | **208.1 tok/s** offline (stock) (239 code / 245 math) |
| `dflash2-16k` | `octave_k3v4`, `16384`, `680000000` | DFlash2 `N=5` INT4, `[1,6]` | 15,018 MiB | **198.7+ tok/s** offline (stock) (**276 code / 298 math**) |
| `dflash2-n7-16k` | `octave_k3v4`, `16384`, `870000000` | DFlash2 `N=7` INT4, `[1,8]` | 15,230 MiB | **174.1+ tok/s** offline (stock) (260 code / 288 math) |
| `mtp4-32k` | `octave_k3v4`, `32768`, `680000000` | MTP-4, `[1,5]` | 15,421 MiB | **199.8 tok/s** offline (stock) (246 code / 256 math) |
| `64k` | `octave_k3v4`, `65536`, `503316480` | plain GPU-only, `[1]` | ~14,743 MiB | **137.6 tok/s** offline (stock) |
| `fp8-48k` | `fp8`, `49152`, `704643072` | plain GPU-only, `[1]` | ~14,858 MiB | 8-bit KV alternative |

HiSparse with MTP-3 & DFlash2: stock vLLM's residency resolver needs `4 * (2 * (rows * 2,051 + 1) + 3 * ceil(ring / 32) + 7) + 2 * ring`
bytes of LDS per block (`rows` = decode query length, `ring` = `hisparse_config.device_buffer_size`), which on 64 KiB
RDNA4 caps Qwen4 at MTP-2 (`ring <= 6,153`). `exl3rocm/hisparse_resolver.py` (`EXL3_HISPARSE_L2_RESOLVER=1`) replaces
it with `csrc/hisparse_resolver/resolver.hip`, moving `hash_keys`, `hash_vals`, and `lru_out` to `< 0.5 MiB` L2-hot
global scratch (LDS drops to 2.3–4.9 KiB) and unlocking `vision-mtp3-256k-host` (`ring=10,880`) and
`vision-dflash2-*-host` (`N=5..7`, `ring=13,056..17,408`).

`serve-qwen4.sh --list` shows every profile, including `mtp1-64k`, `mtp1-128k-host`, `128k`, `160k`, `2x64k-host`, and `vision-*`.

Qwen4 switches (defaults in parentheses):
- `EXL3_HOST_EMBEDDING` (auto: on for Qwen4): input embedding in pinned host memory, read through UVA (-966 MiB VRAM);
- `EXL3_PLE_MMAP` (1): n-gram table from the checkpoint mmaps; 0 keeps vLLM's pinned table, which the plugin
  refuses to allocate unless `EXL3_ALLOW_PINNED_PLE=1` (it pins 38 GiB of host RAM);
- `EXL3_PLE_HOST_UNIQUE` (1): dedup the step's n-gram ids with `np.unique` on the host instead of
  `torch.unique` (saves ~37 MiB of GPU code objects; same host sync);
- `EXL3_MOE_LARGE_M` (192): token count above which eager MoE steps use the batched expert-group path;
  `EXL3_MOE_FUSED_M` (32): the same threshold while the fused prefill kernels (patch 0014) are available;
- `EXL3_MOE_HOST_SORT` (1): that path sorts and counts expert assignments with numpy on the host (saves ~65 MiB of
  GPU code objects; the path already synced once);
- `EXL3_MOE_PREFILL` (1, also read by the extension): with patch 0014 the batched path runs a layer's routed experts
  in two fused kernels (`exl3_moe_prefill`: in-register trellis decode, WMMA, fused rotations / silu, int64
  fixed-point combine) with the accumulator and activations in the shared recon buffer; 4.6x faster per 1,024-token
  chunk, exact and deterministic. `0` (or an extension without it) uses the expert-group path below;
- `EXL3_MOE_DEVICE_ROUTE` (1): the fused path sorts the expert assignments on the device (`exl3_moe_route`), so
  prefill never waits on the host; `0` sorts them with numpy (one sync per layer);
- `EXL3_MOE_EXACT_COMBINE` (1): the expert-group path adds each group's weighted output into an int64 2^-32
  fixed-point accumulator with integer atomics (exact, order-independent, ~20x faster than the fp32 `index_add_`
  atomics `0` restores); needs `EXL3_MOE_HOST_SORT=1`;
- `EXL3_ROWWISE_MAX` (4): linear layers on 2..N rows that the multi-row GEMV cannot take (it is `mul1`-only) run the
  single-row GEMV per row instead of reconstructing the fp16 weight; this made MTP pay off on `mcg` checkpoints
  before the decode fusions (now MTP is no faster than plain decode);
- `EXL3_HC_EXL3` (0): 0 dequantizes hyper-connection weights at load (the fp16 `hc_up` / `hc_down` parameters live in host
  memory from construction, so loading and quantizing them leaves no fp16-sized holes in the caching allocator:
  -470 MiB reserved after init at 256k) and quantizes `hc_up` (per-row INT8, `EXL3_HC_UP_INT8=1`) and `hc_down` (group-128 W8A16 single-kernel Triton WMMA, `EXL3_HC_DOWN_INT8=1`), freeing ~340 MiB over fp16 (~160–180 MiB smaller than `down`) while running faster across `M=1..8` (+0.0015 nats PPL over 24k tokens); `down` keeps `hc_down` as EXL3; `all` keeps both as EXL3;
- `EXL3_DFLASH_INT4` (1), `EXL3_DFLASH_INT4_KEEP_FC` (1), `EXL3_DFLASH_INT8` (1), `EXL3_DFLASH_KV_FUSE` (1), `EXL3_DFLASH_SWA_PAGE_FIT` (1), `EXL3_DFLASH_DRAFT_VOCAB` (1), `EXL3_DFLASH_ZERO_CLONE` (1): native gfx1201 HIP WMMA W4A16-g64 asymmetric INT4 quantization of DFlash2 linears (keeping `fc` + small <=2 MiB projections at INT8 g128 by default; -100 MiB VRAM vs INT8, -361 MiB vs fp16), 1-launch 5-layer Triton context KV + per-layer query QK-norm/RoPE/KV-write fusion (upstream `#72349`), sliding-window hybrid page fit (`#70677`), draft-vocab pruned `compute_candidates` (-0.74 ms/step), and zero-clone tap capture;
- `EXL3_OCTAVE_EARLY_EXIT` (1), `EXL3_GDN_PRUNE_SPILL` (1), `EXL3_UPSTREAM_FIXES` (1): Octave `sparse_wmma` empty-split / trailing-padding early exit (1.93× at `ctx=128`, 1.15× at `ctx=256`, `max |diff| = 0`), ROCm GDN prefill spilling 2-warp autotune config prune (`#74616`), and 4 upstream correctness backports (`#71874` DFlash ctx-limit slot, `#75342` QSA ring null-block guard, `#70439` MTP in-place shift `tl.debug_barrier()`, `#63851` interleaved hybrid KV prefix-cache eviction order);
- `EXL3_HC_UP_HIP` (1), `EXL3_HC_FUSED_DU` (1), `EXL3_MOE_ROUTER_FUSE` (1): native gfx1201 HIP WMMA kernels fusing HC combine/norm + down + up-mix into one 64-WG co-resident launch and fusing MoE router GEMV + wave-parallel softmax/top-8/dedup into one launch (-0.58 ms/step on MTP-3, -0.97 ms/step on DFlash2 N=5);
- `EXL3_PLE_LOOKAHEAD` (1), `EXL3_PLE_INT8` (auto): overlapped multi-chunk PLE prefill `posix_fadvise` prefetch and auto-detection of `ngram_embedding_int8.safetensors` (`tools/quantize_ple_int8.py`, 19.4 GiB vs 38.2 GiB);
- `EXL3_GDN_SPEC_FUSE` (1): enables ROCm Triton `fused_gdn_decode_post_conv_mtp_triton` for FP16 speculative decode (3.1× faster GDN verify);
- `EXL3_QSA_INDEXER_FUSE` (1), `EXL3_QSA_GATE_FUSE` (1): fuses QSA indexer Q/K RMSNorm + MRoPE + compression + ring update and `mul_sigmoid` output gate;
- `EXL3_MOE_DEDUP` (1), `EXL3_MOE_DEDUP_SHARED` (1): cross-token routed-expert deduplication and fused shared+routed multi-token MoE for `T=2..8` (patch 0008), `T=2..16` when the extension has patch 0013;
- `EXL3_MOE_SEG` (1, read by the extension): patch 0013's segment kernel for the fused multi-token MoE; `0` falls back to the patch 0008 kernel (`T <= 8`);
- `EXL3_MRF_MAX` (16), `EXL3_MRF_HETERO` (1): extends `exl3_gemv_mr_fused` up to `M=16` and merges unequal-width groups sharing `K` into one flat-block launch;
- `EXL3_QSA_LOGITS_BUFFER` (1): eager QSA indexer prefill writes its fp32 logits into one persistent buffer
  (`max_num_batched_tokens x max_model_len / 4`, at most 128 MiB) instead of a new allocation per step, which kept
  growing the allocator's reserved memory at long context; `EXL3_QSA_LOGITS_MIB` (unset: vLLM's 128) lowers vLLM's
  per-call chunk limit and with it this buffer (the serve script sets 32: -96 MiB, prefill speed unchanged);
- `EXL3_QSA_SHARED_TOPK` (1): the target model's QSA layers share one top-k index buffer (8 MiB each at 1,024
  tokens); each layer writes it and reads it back within its own forward. The MTP layer keeps its own;
- `EXL3_QSA_SCORE_NOSPEC` (1): compile vLLM's QSA scoring kernel once, without Triton's integer specialization of
  its row, column and request counts and logits stride. Each specialization was a separate compile mid-serving
  (225 variants accumulated in the Triton cache) with its own register spill size (360-484 bytes per lane);
- `EXL3_OCTAVE_TABLES` (1): with an Octave KV cache, size the QSA layers' fp16 exact-window tables by
  `max_num_seqs` (2,048 + 256 entries at one sequence instead of 16,384 + 2,048; -302 MiB peak) instead of
  upstream's 256-sequence size; `EXL3_OCTAVE_WINDOW_ENTRIES` / `EXL3_OCTAVE_SINK_ENTRIES` (powers of two) set
  the sizes directly;
- `EXL3_WARMUP_LOGPROBS` (0): vLLM's sampler warmup without logprobs, so `torch.topk`'s code objects (26 MiB) only
  load if a request asks for logprobs; 1 restores vLLM's warmup;
- VRAM efficiency switches (all `1` by default unless noted; `=0` restores the previous path; details in `docs/QWEN4.md`):
  - `EXL3_HISPARSE_DROP_WTAB` (1): elide unused Octave slot-tagged `_wtab`/`_stab` shadow tables when HiSparse's exact ring is active (`-50 MiB` at 1 seq / `-99 MiB` at 2 seq, `-11` kernels/step);
  - `EXL3_HISPARSE_SLIM_RING` (1): shrink per-layer persistent HiSparse exact rings to 128 recent + 4 sink rows (`2.84 MiB` total) plus one shared 2,048-row prefill scratch ring (`4.0 MiB`, total `6.84` vs `44.2 MiB`, `-37 MiB`);
  - `EXL3_RECON_SLICE_N` (`8192`): EXL3 dense reconstruction scratch width (`-36 MiB` vs `17408`);
  - `EXL3_SHARED_CAPTURE_STREAM` (1): share one CUDA/HIP graph-capture stream across target and speculator (avoids extra capture streams and hipBLASLt handles);
  - `EXL3_VISION_STREAM_HOST_INIT` (1): construct and load streamed vision tower weights directly in pinned host memory (eliminates the 843 MiB GPU load spike and caching-allocator holes);
  - `EXL3_ROCM_TRITON_TOPK_TOPP` (1) & `EXL3_HISPARSE_TRITON_SORT` (1): 64-split RDNA4 Triton top-k/top-p sampler (`112.8 µs` at `B=3, V=248k`) and HiSparse int32 sort, preventing `torch.sort` GPU code objects from loading (`-37 to -64 MiB` non-torch VRAM);
  - `EXL3_TORCH_HGEMM` (1): use PyTorch `torch.mm` / `torch.bmm` (`hipBLASLt`) instead of `exllamav3_ext`'s `hgemm_recon` / `hgemm_batched` for prefill dense/MoE GEMMs (`-42 MiB` permanent non-torch VRAM by avoiding a second rocBLAS context and `DevCtx::get_ws`, 0.0 max diff);
  - `EXL3_MOE_SHARE_WBUF` (1): reuse `ops._wbuf` (32 MiB) for large-M MoE prefill weight reconstruction instead of separate variable-sized `Wbuf` allocations (`-32 MiB` prefill peak/fragmentation);
  - `EXL3_SLIM_SERVING` (1, build-time in `tools/build_ext_native.sh`): patch `0012` omits 52 unused cooperative GEMM/quantizer TUs and shrinks `DevCtx` lock/workspace allocations (`-24 MiB` permanent non-torch VRAM, `70M -> 51M` `.so`, 2× faster build);
- `EXL3_TRIM_CACHED_MB` (0, off): release allocator-cached memory above this many MiB after a step. Off by default
  because after each `empty_cache` later prefill steps leave ~4 MiB more VRAM outside torch (docs/QWEN4.md);
- decode fusions, all on by default (`=0` restores vLLM's path; measurements in docs/QWEN4.md, "Decode fusions" & "Fewer nodes per layer"):
  `EXL3_GDN_DECODE_FUSE` + `EXL3_GDN_DECODE_BA` (single-launch Triton GDN conv1d + delta-rule + gated RMSNorm + `in_proj_ba` with alignment-preserved HMA strides),
  `EXL3_GDN_SPEC_REPLAY` (one GDN recurrent state per layer during speculative decoding, accepted drafts replayed from a ring; the speculative host profiles' KV budgets assume it, so with `=0` they no longer hold the full context),
  `EXL3_MOE_DECODE` + `EXL3_MOE_DEFER_COMBINE` (Qwen4 MoE layer at up to 8 tokens, deferring combine into `hc_combine_norm`; `EXL3_MOE_FUSED_COMBINE` covers the plain MoE path too),
  `EXL3_W8A16_ROWS` (`M=1..3` row-parallel W8A16 kernel for `hc_down`),
  `EXL3_GEMMA_NORM` (GemmaRMSNorm without residual as one Triton kernel), `EXL3_FUSED_QK_NORM` (vLLM's fused q/k
  norm + RoPE + gate kernel, which vLLM enables only on CUDA), `EXL3_HC_DECODE` (hyper-connection SiLU + up GEMM +
  gate-mix in one kernel at up to `EXL3_HC_DECODE_MAX_TOKENS`=8 tokens; `EXL3_HC_FUSE_DOWN=1` also fuses the
  combine + norm + dense down GEMV, slower so off).

Patch 0005 (`0005-gemv-fused-had-in.patch`) runs the decode GEMVs' Hadamard transforms inside the GEMV kernels
(the input rotation of the single-matrix GEMV, both rotations of the expert multi-matrix GEMV), bitwise equal to
the separate kernels; `EXL3_GEMV_FUSED_HAD_IN=0`, `EXL3_MGEMV_FUSED_HAD_IN=0` and `EXL3_MGEMV_FUSED_HAD_OUT=0`
switch the parts off, `EXL3_GEMV_FUSED_HAD_IN_MAX_TILES` caps the first by output width. An extension built
before it still works; decode is ~10% slower.

Patch 0006 (`0006-gemv-mr-fused.patch`) adds `exl3_gemv_mr_fused`, the multi-row GEMV for 2-8 tokens (MTP verify,
two sequences) with both Hadamard transforms inside, for `mcg` and `mul1`; each row is bitwise equal to the m = 1
path. `ops.py` uses it for dense linears at 2-8 rows (`EXL3_MR_FUSED=0` switches it off) with a counter buffer
allocated at load time. MTP decode 97 -> 124 tok/s (`mtp1-64k`), two requests 89 -> 139 tok/s combined. An
extension without it still works.

Patch 0007 (`0007-gemv-decode-pipeline.patch`) makes the decode GEMVs issue their weight decoding faster (16-bit
codebook hash in scheduled inline asm, `ubfe` bitfields, software-pipelined weight loads, DPP Hadamard shuffles),
bitwise equal to the build without it: plain decode 99 -> 102 tok/s offline, MTP with 2 drafts 138 -> 155.

Patch 0008 (`0008-streaming-mrf-and-moe-dedup.patch`) extends `exl3_gemv_mr_fused` to `M=2..16` with `MR=6`
specialization, grid-aware streaming LDS (`EXL3_GEMV_MRF_STREAM=1`, `EXL3_GEMV_MRF_STREAM_THRESH_KB`), flat-block
heterogeneous-width group launches (`EXL3_GEMV_MR_FUSED_HETERO`), batched streaming Hadamard (`exl3_had_r_128_vals`),
and `0007`-style ping-pong pipelined trellis loads; removes dead LDS staging when `!lds_core`; and adds
`exl3_mgemv_dedup` plus `exl3_mgemv_dedup_shared` (fusing shared+deduplicated-routed MoE, LDS input Hadamard,
on-the-fly SiLU-mul, and completion-counter output Hadamard into 2 launches for `T=2..8`, with streaming `5–8 KiB`
LDS on `gate+up` for `T >= 5`). Bitwise equal on every shape; pushes MTP-2/3 to **208–209 tok/s** and DFlash2 `N=5`
to **199 tok/s** (276 code / 298 math).

Patch 0009 (`0009-moe-shared-fused.patch`) adds `exl3_moe_shared_mgemv`: at one token, `moe_decode.py` runs the
shared expert as extra slots of the routed expert launches (gate/up in one, SiLU-mul + down in another), 4 kernels
per MoE layer instead of 8, bitwise equal (`EXL3_MOE_SHARED_FUSED=0` switches it off). Patch 0010
(`0010-gemv-groups.patch`) adds `exl3_gemv_groups`: `ops.py` runs a one-token module of several matrices with mixed
widths (GDN in_proj_qkv + in_proj_z, attention q + k + v) in one launch, bitwise equal (`EXL3_GEMV_GROUPS=0`).
Together 102 -> 115.5 tok/s plain offline. An extension without them still works.

Patch 0011 (`0011-gemv-rotation-overlap.patch`) overlaps the first trellis group's memory loads with the fused LDS
input Hadamard rotation and groups 2–3-bit tile prefetches in sets of 8 (`+1.2%` plain decode offline, bitwise equal).

Patch 0012 (`0012-slim-serving-vram.patch`, enabled by default via `EXL3_SLIM_SERVING=1` in `tools/build_ext_native.sh`)
omits 52 unused cooperative GEMM / quantizer translation units (`comp_units_rdna/` and `exl3_gemv_graph_dot_kernel*`)
and shrinks `DevCtx` lock/workspace allocations (`MAX_TILES_C` `1M -> 128k`, `WORKSPACE_SIZE` `16 -> 4 MiB`), retaining
100% generality across all `K=1..8` and codebooks (`base`/`mcg`/`mul1`) while cutting permanent non-torch VRAM by
**24 MiB** (`67 -> 43 MiB`, `-18 MiB` fatbin + `-6 MiB` locks) and doubling extension build speed (`120 -> 68` TUs).

Patch 0013 (`0013-moe-segment-multirow.patch`) adds `exl3_moe_seg_kernel` behind `exl3_mgemv_dedup_shared`: one
block per (matrix, 128 columns) instead of per 16-column tile, so each warp rotates its input chunks once for all of
its column tiles, keeps the trellis words in a register ring, and the block rotates the outputs in LDS (no completion
counters). Products use `fdot2` up to 4 rows and gfx12 WMMA from 5. Verify windows of `T=2..16` tokens
(`exl3_mgemv_dedup_shared_max_t`); outputs agree with patch 0008 to fp16 rounding. MoE time per layer drops 30-45% at
`T=6..8` and ~50% at `T=16`: DFlash2 `N=7` +7.7%, `N=5` +2.8%, MTP-3 +4.4%, two concurrent `N=4` requests +18.6%
(see `docs/QWEN4.md`, segment MoE kernel). `EXL3_MOE_SEG=0` turns it off. Without it, or with an extension that
lacks the patch, the plugin keeps the `T <= 8` limit.

Patch 0014 (`0014-moe-prefill-fused.patch`, new unit `rocm/quant/exl3_moe_prefill_rdna.hip`) adds `exl3_moe_route`
and `exl3_moe_prefill` for the eager batched MoE path (prefill chunks). One block sorts the assignments by expert on
the device into 64-row work items; a gate/up kernel (16 warps, 256 columns of gate and of up per block) rotates the
token rows into LDS, decodes each trellis tile in registers once for all rows and multiplies with gfx12 WMMA, then
fuses the output rotations, silu and down's input rotation; a down kernel adds the weighted rows into an int64
2^-32 fixed-point accumulator (exact, order-independent). No fp16 weight copy, no host sync, no scratch. Per
1,024-token chunk the MoE layer takes 1.40 ms instead of 6.5 ms; 7k prefill 2.0x, 137k needle 79.6 -> 45.8 s with
the same VRAM peak (see `docs/QWEN4.md`, prefill MoE). Bits 2-4 and gate/up of equal width; `EXL3_MOE_PREFILL=0`
or anything else falls back to the expert-group path.

Patch 0015 (`0015-gemv-mr-wmma.patch`, new unit `rocm/quant/exl3_gemv_mrw_rdna.hip`) adds `exl3_gemv_mrw`, the
multi-row GEMV on WMMA (2–16 rows, mcg): one launch rotates the input, one decodes each trellis tile once and multiplies
all rows with a single matrix instruction. Its cost is nearly flat in rows: a 6656 × 19968 layer at 3 bpw takes 108 µs for
8 rows and 117 for 16 (before: 242 and 451; one row: 98). Rows match the one-row GEMV to fp16 rounding, not bitwise. Used
from 3 rows on; `EXL3_MRW=0` restores the fused GEMV, `EXL3_MRW_MIN` moves the threshold. Muse Glimmer + DFlash2:
50.8 → 74.5 tok/s (N=3 → N=7); Qwen4 + DFlash2 N=6: 185.9 → 202.9 tok/s.

Patch 0016 (`0016-gemv-mrw-3bit-trim.patch`) removes instructions from the 3-bit decode of that kernel. It runs at the card's
power limit, so this is what makes it faster: -2.6% on one layer, 31.3 -> 30.8 ms per Muse step. Same results.

Patch 0017 (`0017-rdna-dq-mrw-moe-opt.patch`) optimizes all three hot RDNA4 decode paths:
- `exl3_dq_rdna.hip.h`: drops dead `& 0xffff` masks and `ubfe` under `EXL3_MCG_ASM` (1–8 bpw), replaces 64-bit shifts with full-rate `v_alignbyte` + VOP2 shifts at 3 and 6 bpw, zero-shift 8 bpw, 1-shift 5 bpw, and `dq2x4` via `decode_3inst_8` at 7 bpw (replacing quarter-rate `v_mul_lo_u32` on Qwen4's 40 shared experts and MTP head).
- `exl3_gemv_mrw_rdna.hip{.h}`: pairs consecutive tiles in `exl3_mrw_dot` (hiding inline-asm decode→swap→WMMA dependencies), adds shape-adaptive `(W, CT, NT)` dispatch (`(4,2,2)` for wide 576–4095 tiles, `(8,1,1)` for narrow `<576` tiles, `(4,1,1)` for `lm_head`), and adds fused `exl3_gemv_mrw_silu_mul` / `exl3_gemv_mrw_gate_mul` (`EXL3_MRW_FUSE=1`, absorbing `SiluAndMul` + `gate_mul` into `had_in` on Muse Glimmer's 52 layers).
- `exl3_mgemv_rdna.hip`: replaces 4× `ds_bpermute` + 8 selects in `exl3_moe_seg_kernel`'s WMMA path with 4× zero-LDS `v_cndmask_b32_e64_dpp` + 2-tile pairing and lowers the WMMA threshold from `cnt >= 5` to `cnt >= 3` (dropping `MODE=4`, `256 -> 230` VGPRs, -12..17% on Qwen4 MoE).
Combined with `EXL3_MUSE_KV_FUSE=1` (`muse_fuse.qk_norm_rope_cache`, -39 `reshape_and_cache_flash` launches/step), Muse Glimmer `vision-dflash-256k` drops `31.0 -> 28.96 ms/step` (**+7.0%** on a 16-prompt panel, `122.3 tok/s` `serve_bench.py`, plain `42.4 -> 43.1 tok/s`), Qwen4 `vision-dflash2-n6-256k-host` drops `12.72 -> 12.26 ms/step` (**+3.8%** on the 16-prompt panel), and `vision-mtp3-256k-host` drops `12.55 -> 12.05 ms/step` (**+5.2%**), all at equal or lower VRAM.

`EXL3_RECON_MAX_ELEMS` (33226752) caps the buffer that prefill rebuilds fp16 weights in (63 MiB; Muse's `down_proj` needed
253 MiB). Qwen4's slices are below the cap.

The kernel extension must include `patches/exl3-fork/0004-block-reduce-broadcast-lane0.patch`: without it the
gated shared-expert merge is wrong on AMD and MoE outputs are 20-40% off (see `docs/QWEN4.md`, finding 1).

## Other plugin features (from the Qwen3.8 release)

These came with the Qwen3.8-27B release and are still in the plugin; the numbers below were measured on
Qwen3.8-27B with the vLLM 0.28 image. That release's serving profiles and its other measurements are in
[Luke458/qwen38-27b-exl3-rdna4](https://github.com/Luke458/qwen38-27b-exl3-rdna4).

**KV cache.** `int8_per_token_head` stores one scale per token and head. Its teacher-forced logits match fp16 KV
(KL 0.0018 vs 0.0055 on the decode path, both 128/128 top-1), and it holds 1.35x as many tokens. Per-tensor
`fp8` is 5x worse (KL 0.029, 127/128 top-1) because the checkpoint has no KV scales. vLLM's Triton attention is slow
on prefill with 8-bit KV, so for prefill chunks the plugin dequantizes the sequence's KV blocks into a persistent fp16
buffer (`exl3rocm/kv_dequant.py`) and runs the fp16 kernel on them. Decode reads int8 directly.
That prefill call also gets its own tiling. For head size 256 the image gives gfx1201 a decode-oriented
`BLOCK_M` of 16, which with 6 query heads per KV head is 2 query tokens per program, so each 816-token chunk
re-reads its context ~400 times. The plugin sets `BLOCK_M` 128, 8 warps and 2 stages around the prefill call
only. That makes the kernel 2.2x faster at 16–32k context with bit-identical output, and whole prefills
1.11x faster at 16k, 1.2x at 32k and 1.34x at 61k (int8 and int4), with decode unchanged.
`EXL3_PREFILL_TILING=0` turns it off (experiments/0027).

**4-bit KV cache** (`--kv-cache-dtype int4_per_token_head`). It
takes half the bytes of int8. Because the GDN state pages cost the same, a KV page holds 1,616 tokens instead of 816.
vLLM has this format, but its path was
unusable here. Its Hadamard transforms ran as a PyTorch butterfly, and its MTP verify step was not split across
the context (38 ms per attention layer at 32k). The plugin replaces the whole path with `exl3rocm/kv_int4.py`
and keeps the cache format:
- the rotations run as small Triton GEMMs;
- a split-KV fp16-dot kernel handles decode and MTP verify (0.3 ms per layer at 32k, vs 0.5 ms for int8);
- prefill uses the same fp16 dequantize path as int8;
- the cache write centers K and V with calibrated per-layer means, which is exact, and picks each row's 4-bit
  range with a small clip search.

Accuracy against an fp16 cache on 2 × 16k tokens of held-out text (prose / code, 256-token prefill scoring):
- int4: KL 0.0023 / 0.0027, top-1 98.7%, NLL +0.2%;
- vLLM's int4: KL 0.0035 / 0.0039;
- int8: 0.00007.

**Exact rows** (ideas from BeeLlama.cpp's KVarN sinks and KV precision tail). Each sequence's first 4 tokens and
each request's newest 128 tokens are also kept in fp16 and used in place of their 4-bit rows. The tail is a
per-request ring keyed by the V2 model runner's request slot, with position tags so MTP rollbacks and
prefix-cache hits stay correct. It costs ~60 MB and ~5 µs per layer at short context. Decoding the same text
token by token (16-token steps), int4 KL goes from 0.0024 / 0.0027 to **0.0009 / 0.0012**, with top-1 at
99.2% / 99.1%. Without the V2 runner only the sinks apply.

Speed is within ~1–2% of int8 at short context and faster at long context: without MTP, 36.8 vs 34.4 tok/s at
27k. MTP-3 decodes at 106.8 vs 108.2 tok/s over 16 prompts, with acceptance 3.40 vs 3.44. Switches:
- `EXL3_KV_INT4=0` uses vLLM's int4 path;
- `EXL3_KV_MEANS=0` (or a path) disables or replaces the centering means;
- `EXL3_KV_INT4_CLIP=1` turns off the clip search;
- `EXL3_KV_INT4_SINKS` / `EXL3_KV_INT4_TAIL` set the exact rows (defaults 4 / 128; 0 turns them off).

Details are in experiments/0024.

**Memory.** Model load is 10.86 GiB with MTP and 10.66 GiB without. vLLM always shares the target's embedding and lm_head with the MTP drafter, so the
plugin gives the drafter 0-size placeholders instead of loading them a second time (−0.8 GiB). The vision `attn.qkv`
runs as EXL3 (the checkpoint's bf16 copy is dropped, −0.12 GiB; `EXL3_VISION_QKV_BF16=1` restores it). The launcher caps
image size at 1 MP (`EXL3_MAX_PIXELS`); `EXL3_TEXT_ONLY=1` skips the vision tower. The pruned MTP draft head
reads the first 640 and last 16 vocabulary blocks of the lm_head in place: the lm_head is stored as three column
groups, so no copy is kept (−0.2 GiB). Qwen3.5's rotary cache is clamped to max-model-len + 4096 positions instead
of 262,144 (−0.1 GiB; `EXL3_ROPE_CLAMP=0` disables it), and the logits are bit-identical.
`tests/mem_account.py` breaks down a loaded engine's memory.

Fused vLLM modules are stored as their checkpoint tensors ("groups"), because EXL3 checkpoints
can mix bitrates inside fused modules (Qwen3.8-27B's does). Multi-group outputs are assembled inside a single
opaque op. Never `torch.cat` per-group outputs in traced code: Inductor mis-strided such a
cat + slice and faulted the GPU.
