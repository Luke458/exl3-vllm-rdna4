# exl3rocm: EXL3 weights in vLLM on the RX 9070 XT (gfx1201)

An out-of-tree vLLM quantization plugin that serves EXL3 (trellis-quantized)
checkpoints on RDNA4. It runs on two bases:
- **vLLM main** (commit `7f302bd`), built natively for gfx1201 by `tools/build_vllm_main.sh`: Qwen4-35B-A3B
  (dense EXL3 layers, EXL3 MoE experts, hyper-connections, the PLE n-gram table) and Qwen3.8-27B;
- legacy: the community [vllm-rocm-rdna4](https://github.com/Capicua25x/vllm-rocm-rdna4) **0.28.0** image
  (podman), where Qwen3.8-27B was first released
  ([Luke458/qwen38-27b-exl3-rdna4](https://github.com/Luke458/qwen38-27b-exl3-rdna4)). Its scripts are kept but
  no longer maintained.

It reuses the kernels of the pinned ROCm fork (`vendor/rocm_exl3`, plus `patches/exl3-fork/`). The plugin
structure is adapted from [0xSero/exl3xpu](https://github.com/0xSero/exl3xpu) (MIT).

Status: experimental. The launcher defaults to the Unbound checkpoint (`Luke6allo/Qwen4-35B-A3B-Unbound-EXL3-16GB`, 2.92 bpw, updated MTP head included). Also tested with Mia-AiLab's Qwen4-35B-A3B EXL3 16 GB on vLLM main
(text, reasoning and tool-call parsing; served with Qwen's updated MTP head spliced in, see
[`docs/QWEN4.md`](../docs/QWEN4.md#checkpoint-upgrade-2026-12-08); the EXL3 codebook is read per module, so a
`mul1` head loads into the `mcg` model) and GestaltLabs' Qwen3.8-27B EXL3
11.5 GB on vLLM main and 0.28 (text, single images, reasoning and tool-call parsing; 0.28 measurements in
[`docs/VLLM_PORT_ASSESSMENT.md`](../docs/VLLM_PORT_ASSESSMENT.md) and [`docs/DECODE_TRACE.md`](../docs/DECODE_TRACE.md)).

## Layout

| path | what |
|---|---|
| `exl3rocm/plugin.py` | `exl3` quantization config, per-checkpoint-tensor ("group") linear method, fp8 / host embedding methods, EXL3 FusedMoE method, vLLM patches |
| `exl3rocm/ops.py` | opaque torch custom ops over the compiled kernel extension (incl. `EXL3_MRF_MAX=16`, `EXL3_MRF_HETERO=1`, `EXL3_GEMV_GROUPS=1`, `EXL3_RECON_SLICE_N=8192`, `EXL3_TORCH_HGEMM=1`) |
| `exl3rocm/moe_ops.py` | routed-expert compute for EXL3 MoE layers (graph-safe GEMV + deduplicated multi-token `exl3_mgemv_dedup` + single-block `moe_route_dedup`, batched reconstruct for prefill with `EXL3_TORCH_HGEMM=1` + `EXL3_MOE_SHARE_WBUF=1`) |
| `exl3rocm/moe_decode.py`, `exl3rocm/csrc/moe_router/moe_router.hip` | whole-block Qwen4 MoE fast path (`EXL3_MOE_DECODE=1`, `EXL3_MOE_DEFER_COMBINE=1`): native gfx1201 HIP WMMA fused router + wave-parallel softmax/top-8/dedup (`EXL3_MOE_ROUTER_FUSE=1`), `0009` 1-token shared+routed fusion (`EXL3_MOE_SHARED_FUSED=1`), and `0008`/`0013` `T=2..16` fused shared+dedup-routed MoE (`EXL3_MOE_DEDUP_SHARED=1`) |
| `exl3rocm/w8a16_linear.py` | single-kernel Triton WMMA + completion-counter Split-K W8A16 group-128 INT8 linear and `M=1..3` `w8a16_rows_kernel` (`EXL3_W8A16_ROWS=1`) |
| `exl3rocm/w4a16_linear.py`, `exl3rocm/csrc/w4a16/w4a16_g64.hip` | native gfx1201 HIP WMMA asymmetric group-64 W4A16 INT4 linear (`EXL3_DFLASH_INT4=1`, `EXL3_DFLASH_INT4_KEEP_FC=1`) + chunked 4 MiB `g64_dequant` prefill path (-100 MiB VRAM vs INT8 DFlash2) |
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
| `exl3rocm/vision_stream.py` | `EXL3_VISION_STREAM=1`: the vision tower on the GPU with its weights constructed and loaded directly in pinned host memory (`EXL3_VISION_STREAM_HOST_INIT=1`), streamed in block by block per image |
| `exl3rocm/hisparse_qsa.py` | Qwen4 QSA main K/V in pinned host RAM through vLLM's HiSparse on the AMD/Octave path (the `*-host` profiles, with MTP-1..3 or DFlash2); slim `128`-row per-layer + shared `2048`-row prefill exact ring (`EXL3_HISPARSE_SLIM_RING=1`), shared prefill staging, chunked resident gather, allocator trim, exact-ring reset on request admission (prefix caching); env: `EXL3_HISPARSE_EXACT=0`, `EXL3_HISPARSE_SLIM_RING=0`, `EXL3_HISPARSE_TRIM_MIB`, `EXL3_HISPARSE_PERSISTENT_STAGING=0`, `EXL3_HISPARSE_MEMLOG=N` |
| `exl3rocm/hisparse_resolver.py`, `exl3rocm/csrc/hisparse_resolver/resolver.hip` | L2-scratch HiSparse residency resolver (`EXL3_HISPARSE_L2_RESOLVER=1`): moves `hash_keys`, `hash_vals`, and `lru_out` out of RDNA4's 64 KiB LDS into `< 0.5 MiB` L2-hot per-request global scratch (LDS drops to 2.3–4.9 KiB), unlocking 256k MTP-3 and DFlash2 `N=5`; JIT-built into `~/.cache/exl3rocm/hisparse_resolver/` |
| `exl3rocm/phase_temperature.py` | Zero-sync GPU phase-aware sampling (`EXL3_THINK_TEMPERATURE=0.90`, `EXL3_ANSWER_TEMPERATURE=0.6`): raises temperature inside `<think>` and cools after `</think>` |
| `exl3rocm/octave_exact.py`, `exl3rocm/csrc/octave_exact/` | Octave sparse attention with exact recent/sink rows keyed by logical position (for HiSparse's hot and staged rows) + `sparse_wmma` empty-split/trailing-padding early exit (`EXL3_OCTAVE_EARLY_EXIT=1`): vLLM's `geometry.hip` patched at build time, JIT-built on first use into `~/.cache/exl3rocm` |
| `exl3rocm/kv_dequant.py` | Triton gather + dequantize of 8-bit and 4-bit KV blocks for prefill attention |
| `exl3rocm/kv_int4.py` | 4-bit KV cache (`int4_per_token_head`): cache write, decode / MTP-verify attention, prefill |
| `exl3rocm/kv_means.pt` | per-layer K/V channel means that center the 4-bit cache (from `tools/calib_kv_means.py`) |
| `run_exl3_native.sh` | native launcher (vLLM main in `.venv-vllm`, no container); `../serve-qwen4.sh` and `../serve.sh` wrap it |
| `run_exl3_server.sh` | legacy: podman launcher for the vLLM 0.28 image |
| `tools/build_vllm_main.sh` | native build: vLLM main at the pinned commit, torch 2.14.0+rocm7.2 venv, amdsmi, plugin, extension |
| `native/` | build inputs: tested package lock, constraints / overrides, build requirements, CMake stubs for hipFile and hipSPARSELt |
| `tools/build_ext_native.sh` | build the kernel extension natively against a venv's torch (C++20 for torch 2.14) |
| `tools/build_ext_in_image.sh` | legacy: build the kernel extension against the 0.28 image's torch |
| `tools/splice_mtp_head.py` | replace a checkpoint's MTP head (`mtp.*` tensors) with another file's, e.g. Qwen's updated head from turboderp's EXL3 repo |
| `tools/run_base_server.sh` | launcher for unquantized models (engine baselines) |
| `tools/bench_client.py` | single-stream decode benchmark (OpenAI API) |
| `tools/check_octave_exact.py` | GPU check: the exact-ring kernel and ring store against vLLM's stock Octave sparse kernel |
| `tools/check_hisparse_resolver.py` | GPU parity & microbenchmark: L2-scratch HiSparse resolver vs stock LDS and CPU reference (MTP-2, MTP-3, DFlash2 `N=5`/`N=7`) |
| `tools/longctx_bench.py`, `tools/concurrency_bench.py` | long-prompt prefill/decode, concurrent streams |
| `tools/mem_probe.sh` | start a profile, report KV capacity and peak VRAM under stress |
| `tools/calib_kv_means.py` | recompute `kv_means.pt` (run inside the image) |
| `patches/exl3-fork/` | kernel patches `0001`–`0014` on the pinned fork (decode GEMV, multi-row verify GEMV, graph-safe fused Hadamards, lane-0 reduction fix, RDNA4 issue-rate pipelining, streaming hetero MRF + fused shared/dedup multi-token MoE, 1-token shared MoE, mixed-width grouped GEMV, rotation-overlap prefetch, slim serving VRAM build, segment multi-token MoE, fused MoE prefill) |
| `patches/vllm-0.28.0-rdna4/` | legacy: vLLM 0.28 GDN metadata patch, mounted over the image by `run_exl3_server.sh` (main has the fix) |
| `tests/xcheck_ext.py` | bitwise cross-check of two extension builds |
| `tests/sweep_op.py` | fault-isolation sweep of the op over every checkpoint shape |
| `tests/offline_probe.py` | offline load + greedy generation, options as JSON |

## Quick start

See the [top-level quickstart](../README.md#quickstart-qwen4-35b-a3b) for the full commands. In short:

```bash
# vLLM main, native
vllm_plugin/tools/build_vllm_main.sh                              # vLLM + plugin + extension (~/models/exl3ext-main)
vllm_plugin/run_exl3_native.sh <model-dir> qwen4-35b-a3b <flags>    # or ../serve-qwen4.sh <profile>
vllm_plugin/run_exl3_native.sh <model-dir> qwen38-27b-exl3 <flags>  # or ../serve.sh <profile>

# legacy: vLLM 0.28 image (Qwen3.8)
vllm_plugin/tools/build_ext_in_image.sh ~/models/exl3ext        # fresh pinned fork + patches, built in the image
vllm_plugin/run_exl3_server.sh <model-dir> qwen38-27b-exl3 <0.28 profile flags below>
```

Both launchers bind `127.0.0.1:8000`. `run_exl3_native.sh` uses `VENV` (default `.venv-vllm`, where the plugin
is installed editable) and `EXL3_EXT_DIR` (default `~/models/exl3ext-main`), keeps vLLM's and Triton's caches in
`~/.cache/vllm-main-exl3`, and passes the environment through. `run_exl3_server.sh` installs the plugin into the
container at start and forwards every `EXL3_*` environment variable. `tests/xcheck_ext.py` compares two extension
builds bit for bit.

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
| `vision-dflash2-n6-256k-host` *(default w/ DFlash2)* | `octave_k3v4`, `262144`, `463470592` (`fp8` idx) | DFlash2 `N=6` INT4, `[1,7]`, HiSparse 2 GiB host + PC, `device_buffer_size` 15232 (L2 resolver), streamed vision | 14,605 MiB (**14,170** 4-prompt) | **273.3 tok/s** served (**372 math / 320 SQL**, **13.51 ms/step**) |
| `vision-dflash2-256k-host` | `octave_k3v4`, `262144`, `450101248` (`fp8` idx) | DFlash2 `N=5` INT4, `[1,6]`, HiSparse 2 GiB host + PC, `device_buffer_size` 13056 (L2 resolver), streamed vision | 14,590 MiB (**14,154** 4-prompt) | **247.2 tok/s** INT4 / **259.0** INT8 (13.59 ms/step, pre-backports) |
| `vision-dflash2-n7-256k-host` | `octave_k3v4`, `262144`, `476839936` (`fp8` idx) | DFlash2 `N=7` INT4, `[1,8]`, HiSparse 2 GiB host + PC, `device_buffer_size` 17408 (L2 resolver), streamed vision | 14,625 MiB (**14,184** 4-prompt) | **251.1 tok/s** served (**372 math**, 14.95 ms/step, pre-backports) |
| `vision-mtp3-256k-host` *(fallback default)* | `octave_k3v4`, `262144`, `463470592` (`fp8` idx) | MTP-3, `[1,4]`, HiSparse 2 GiB host + PC, `device_buffer_size` 10880 (L2 resolver), streamed vision | 14,645 MiB (**14,244** 4-prompt / 14,577 137k) | **250.8 tok/s** served (**253 code / 288 math**, **12.22 ms/step**) |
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

The kernel extension must include `patches/exl3-fork/0004-block-reduce-broadcast-lane0.patch`: without it the
gated shared-expert merge is wrong on AMD and MoE outputs are 20-40% off (see `docs/QWEN4.md`, finding 1).

## Qwen3.8-27B on vLLM main (measured 2026-12-06/07)

Common flags (what `../serve.sh` passes): `--max-num-batched-tokens 1024 --mamba-ssm-cache-dtype float16
--max-num-seqs 4 --speculative-config '{"method":"mtp","num_speculative_tokens":3}' --reasoning-parser qwen3
--enable-auto-tool-choice --tool-call-parser qwen3_coder`. Per profile:

| profile | flags | KV tokens | server peak | decode prose / code / story | long prompt |
|---|---|---:|---:|---|---|
| `32k`, vision | `--kv-cache-dtype int8_per_token_head --max-model-len 32768 --kv-cache-memory-bytes 1760000000` | 33,332 | 14,718 MiB (25k prompt + 1 MP image) | 80.7 / 102.3 / 68.2 tok/s | 25,119 tokens at 1,314 tok/s |
| `48k-int4`, text-only | `--kv-cache-dtype int4_per_token_head --max-model-len 49152 --kv-cache-memory-bytes 1580000000` | 53,248 | 14,540 MiB at 37k | 80.7 / 100.3 / 63.1 tok/s | 36,871 tokens at 1,319 tok/s |
| `64k-int4`, text-only | `--kv-cache-dtype int4_per_token_head --max-model-len 65536 --kv-cache-memory-bytes 1870000000` | 70,055 | 14,367 MiB at 25k (51-61k not run) | 80.5 / 100.0 / 62.8 tok/s | 25k tokens at 1,402 tok/s |

Model load is 10.86 GiB with MTP and vision (10.52 GiB text-only). MTP's mean acceptance length was 2.4-3.0.
Offline without MTP (int8), decode is 43.6 tok/s at short context and 38.4 at 25k. The 32k vision profile fits
while the desktop uses about 1.2 GiB of VRAM or less (a run next to a 1.6 GiB desktop crossed the card limit).
The 4-stream stress of the 0.28 measurements was not run on main.

Compared with vLLM 0.28 (section below):

| | vLLM 0.28 | vLLM main |
|---|---|---|
| 32k int8: KV tokens / decode prose-code-story / peak | 35,108 / 80-99-65 / 14,755 MiB (+4 streams) | 33,332 / 80.7-102.3-68.2 / 14,718 MiB |
| 48k int4: pool / tokens / decode | 1.46 GB / 53,426 / ~80 | 1.58 GB / 53,248 / 80.7-100.3-63.1 (1.46 GB refuses to start) |
| 64k int4: pool / tokens / decode | 1.76 GB / 70,217 / ~80 | 1.87 GB / 70,055 / 80.5-100.0-62.8 |
| no MTP, int8, single stream | 42 tok/s | 43.6 tok/s (offline) |
| KV page | 816 tokens | 832 tokens |

Differences on main:
- **Graphs:** main runs Qwen3.5-family models eagerly on ROCm with breakable CUDA graphs, enabled by vLLM
  itself; no torch.compile, so no text-only compile-cache split is needed and no flag is required.
- **KV headroom:** the 0.28 stall described below (a prompt near max-model-len with no spare KV pages) does not
  happen on main; a pool with 0 spare blocks worked. The int4 profiles still need slightly larger pools on main
  (vLLM refuses to start 48k-int4 with the 0.28 value).
- **Prefill tiling:** the plugin's `BLOCK_M` 128 override gains only ~3% on main, whose own default tile for
  head size 256 is already `BLOCK_M` 32.
- **GDN metadata:** the fix that `patches/vllm-0.28.0-rdna4/` mounted into the image is native in main.
- **Dropped profiles:** 0.28's `40k` and `64k` (no MTP, 8 streams) were not measured on main and are not in
  `serve.sh`; the `128k` / `256k` profiles for 32 GB cards stay, untested, with pools sized by the 0.28 page math.

## Legacy: serving profiles on the vLLM 0.28 image (Qwen3.8-27B EXL3 11.5 GB, measured 2026-09-26)

These are the measurements of the 0.28 release, run with `run_exl3_server.sh` (the 0.28 release's `serve.sh`).
Several notes below (KV headroom, the 0.28 cannot-disable-MTP limitation, the text-only compile cache) apply to
0.28 only.

Common flags: `--max-num-batched-tokens 1024 --mamba-ssm-cache-dtype float16 --kv-cache-dtype int8_per_token_head`.
The vision tower is loaded in every profile. "Server peak" is the server's own VRAM (whole card minus the desktop
baseline) under a near-max-length prompt, a 1 MP image and 4 concurrent streams (`tools/mem_probe.sh`). Your
desktop's VRAM comes on top of it, and the card has 16,304 MiB, so keep the total below ~16,100 MiB.

| profile | extra flags | KV tokens | server peak | decode | long prompt |
|---|---|---:|---:|---|---|
| **single user, MTP-3, 32k** | `--max-model-len 32768 --max-num-seqs 4 --kv-cache-memory-bytes 1760000000 --speculative-config '{"method":"mtp","num_speculative_tokens":3}'` | 35,108 | **14,755 MiB** | **~80 tok/s** (prose 80 / code 99 / story 65) | 27k tokens at 1.3k tok/s |
| single user, MTP-3, 40k | same with `--max-model-len 40960 --kv-cache-memory-bytes 2050000000` | 44,063 | 15,122 MiB | ~78 tok/s | 40k tokens at 0.95k tok/s |
| multi-user / long context | `--max-model-len 65536 --max-num-seqs 8 --kv-cache-memory-bytes 2600000000` | 72,238 | 15,171 MiB | 42 tok/s; **199 tok/s** total at 8 streams | 60k tokens at 0.83k tok/s |
| **4-bit KV, MTP-3, 48k** | 32k's MTP flags with `--kv-cache-dtype int4_per_token_head --max-model-len 49152 --kv-cache-memory-bytes 1460000000` | 53,426 | ~14,800 MiB (14,665 at a 41k prompt + image before the exact rows) | ~80 tok/s; 72 at 41k | 41k tokens at 0.96k tok/s |
| **4-bit KV, MTP-3, 64k** | same with `--max-model-len 65536 --kv-cache-memory-bytes 1760000000` | 70,217 | 14.5–14.8 GiB text-only at 53–62k; ~15,300 MiB with vision (est.) | ~80 tok/s; 63–68 at 53–62k | 51k tokens at 1.16k tok/s; 61k at 1.1k |

The 40k and 64k profiles fit with a desktop of up to ~0.9 GiB of VRAM, and the 32k profile with up to ~1.3 GiB.
The long-prompt figures of the 40k, 64k and 48k-int4 rows were measured before the prefill attention tiling
(see "KV cache" below), which made 27k-token prompts 1.2x and 51–61k-token prompts 1.35x faster; the
61k figure is offline without MTP. The
MTP 2- and 4-stream totals (111 and 124 tok/s) and the plain 2- and 4-stream totals (70 and 128 tok/s) were
measured with the earlier 16k/2,048-batch settings, which use the same decode kernels.

**32 GB cards (Radeon AI PRO R9700, same gfx1201 chip):** untested. `../serve.sh` has `128k` (`--max-model-len 131072
--kv-cache-memory-bytes 5250000000`, ~18,700 MiB estimated peak) and `256k` (`--max-model-len 262144
--kv-cache-memory-bytes 9900000000`, ~23,800 MiB) MTP profiles, sized with the same KV page math (28,853,760-byte
pages, at least 3 spare). See the [top-level README](../README.md#32-gb-cards-radeon-ai-pro-r9700).

**Why 1,024-token batches.** Prefix caching puts vLLM's GDN state cache in "align" mode, where prefill
chunks round down to whole 816-token KV pages. A 2,048 budget gives 1,632-token chunks and a 1,024 budget
gives 816-token chunks. The smaller chunks cut the per-step activation peak by ~380 MiB and were also
faster: 1.5–1.6k tok/s at 1.6–6.5k-token prompts (vs 1.3–1.4k) and 1.0k tok/s at 32k (vs 0.9k).

**KV headroom.** vLLM 0.28 sizes the pool so that exactly one max-model-len request fits, but in align mode a
prompt near max-model-len needs a few more pages. With none spare, a 31.5k prompt at max-model-len 32768
**stalled forever** at 94.6% KV usage. The profiles above leave 3 spare pages, and the plugin logs a warning
(with the KV size or context length that would fit) when a configuration leaves fewer.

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

Do not set `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`: it caused a GPU memory-access fault here.

**4-bit KV cache** (`--kv-cache-dtype int4_per_token_head`, profiles `48k-int4` / `64k-int4` in `serve.sh`). It
takes half the bytes of int8. Because the GDN state pages cost the same, a KV page holds 1,616 tokens instead of 816.
So 64k with MTP fits in the 32k profile's pool, and 48k fits in less. vLLM has this format, but its path was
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

**Text-only compile cache.** torch.compile's cache key does not cover the multimodal settings, and a graph
compiled with `EXL3_TEXT_ONLY=1` fails when a vision-enabled server with the same flags loads it
(`'NoneType' object has no attribute 'size'`). The launcher therefore gives text-only runs their own cache
(`~/.cache/vllm-rdna4-exl3-textonly`).

**Memory.** Model load is 10.86 GiB with MTP and 10.66 GiB without. vLLM always shares the target's embedding and lm_head with the MTP drafter, so the
plugin gives the drafter 0-size placeholders instead of loading them a second time (−0.8 GiB). The vision `attn.qkv`
runs as EXL3 (the checkpoint's bf16 copy is dropped, −0.12 GiB; `EXL3_VISION_QKV_BF16=1` restores it). The launcher caps
image size at 1 MP (`EXL3_MAX_PIXELS`); `EXL3_TEXT_ONLY=1` skips the vision tower. The pruned MTP draft head
reads the first 640 and last 16 vocabulary blocks of the lm_head in place: the lm_head is stored as three column
groups, so no copy is kept (−0.2 GiB). Qwen3.5's rotary cache is clamped to max-model-len + 4096 positions instead
of 262,144 (−0.1 GiB; `EXL3_ROPE_CLAMP=0` disables it), and the logits are bit-identical.
`tests/mem_account.py` breaks down a loaded engine's memory.

Prefill is GEMM-bound: at 16k tokens the fp16 GEMMs after EXL3 reconstruction take 54% of GPU time
(`hgemm_recon` ~136 TFLOPS), reconstruction 12%, attention 19% before the tiling above (~10% after, estimated), and all
GDN kernels together ~3%. Decode with
MTP stays at 84–95 tok/s with 5–12k-token contexts and ~60 tok/s near 40k. vLLM 0.28 cannot switch speculation
off by batch size (`disable_by_batch_size` is not in V1), so there are two profiles.

**Vision, reasoning and tools** (verified 2026-09-25): the vision tower uses EXL3 6-bit throughout, with the MLP built
at the EXL3-padded width. A synthetic test image (red circle, blue square, "42") was described
correctly. Add `--reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder` for separated
thinking and OpenAI tool calls (both verified).

Launcher defaults (all measured, see `docs/DECODE_TRACE.md`): `GPU_MAX_HW_QUEUES=1`, the V2 model runner,
the GDN metadata patch, the fused output Hadamard, and a pruned MTP draft head (`EXL3_DRAFT_VOCAB_BLOCKS=640`).

Fused vLLM modules are stored as their checkpoint tensors ("groups"), because this checkpoint
mixes bitrates inside fused modules. Multi-group outputs are assembled inside a single
opaque op. Never `torch.cat` per-group outputs in traced code: Inductor mis-strided such a
cat + slice and faulted the GPU.
