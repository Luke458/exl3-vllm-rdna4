# Qwen4-35B-A3B EXL3 on vLLM main (gfx1201): technical notes

How [Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB) (revision
`550992c508ec102309bb4e80b0c2bc3053c1a780`, with Qwen's updated MTP head spliced in: see
[Checkpoint upgrade](#checkpoint-upgrade-2026-12-08); measurements before 2026-12-08 used revision
`7bcdef51fda6862f8fbf13c7f3f2928d0b5c5ad5`), an EXL3 quant of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B),
runs in vLLM main (commit `7f302bd2a97bb2d2ad904207a5729c855963070f`) on an RX 9070 XT (gfx1201, 16 GB) through the
`exl3rocm` plugin. All numbers were measured on 2026-12-06/07 on one card that also drives a desktop (550-790 MiB
of VRAM in use by the desktop during the measurements, subtracted from the "server peak" figures; the card reports
16,304 MiB). They come from single runs, so expect a few percent of noise.

- [Architecture mapping](#architecture-mapping)
- [Plugin pieces](#plugin-pieces)
- [Findings](#findings)
- [Octave KV cache](#octave-kv-cache)
- [Memory](#memory) and [16 GB profiles](#16-gb-profiles)
- [Streamed vision tower](#streamed-vision-tower), [CPU vision tower](#cpu-vision-tower), [DFlash2 drafter](#dflash2-drafter)
- [256k: K/V in host RAM (HiSparse)](#256k-kv-in-host-ram-hisparse)
- [Open issues](#open-issues)
- [Standalone exllamav3 path](#standalone-exllamav3-path)

## Architecture mapping

Qwen4-35B-A3B (`Qwen4MoeForConditionalGeneration`, `model_type` `qwen4_moe`) is a hybrid MoE model: 40 decoder
layers, hidden size 2,048, of which every fourth is full attention (10 layers, with a QSA sparse indexer,
budget 2,048 tokens) and the rest Gated DeltaNet linear attention (30 layers). Every layer has 256 routed experts
(top 8, intermediate size 512) plus a gated shared expert (512), and the residual stream is a 4-way
hyper-connection (low rank 256). Layer 1 also has a PLE (per-layer embedding) block fed by a hashed 3-gram
table. There is one MTP layer and a vision tower.

vLLM support for the model came with [vLLM PR #71659](https://github.com/vllm-project/vllm/pull/71659) ("Add Qwen4
MoE"). vLLM maps `qwen4_moe` to its `Qwen4ExpConfig` and on ROCm builds the model from
`vllm/models/qwen4_exp/amd/{model,mtp}.py`. Hyper-connections, GDN (FLA), QSA attention, the indexer and the PLE
gather are Triton on that path, so nothing in it is CUDA-only on gfx1201. The AITER / FlyDSL paths (including
`--monokernel`) need CDNA and stay off. What vLLM cannot do by itself is load EXL3 weights; the plugin
supplies that.

| part | checkpoint (EXL3 quant) | vLLM main (ROCm path) | plugin |
|---|---|---|---|
| routed experts (40 layers x 256) | EXL3 `mcg` codebook, gate / up / down at 2 / 2 / 4 bits (2.67 bpw) | `FusedMoE` with a quant method | `Exl3MoEMethod` over `moe_ops.Exl3Experts` (below) |
| shared expert, attention, GDN projections, QSA indexer, PLE projections | EXL3 6 bpw | linear layers, some merged (`in_proj_qkvz`, `qkv_proj`, shared `gate_up`) | per-checkpoint-tensor EXL3 linear method (as for Qwen3.8); PLE `key_proj` + `value_proj` registered as fused `kv_proj` |
| hyper-connection `input_mix_weight_down` / `_up` (80 sites) | EXL3 8 bpw | built with `quant_config=None`; `down` is merged with the dense `block_inject_weight` plus padding rows | dequantized to dense fp16 while loading (below) |
| PLE n-gram table | 128 shards x [1,250,028 x 128] bf16 = 38.15 GiB | `EngramConfig.cpu_offload=True`: pins the whole table in host RAM | served from the checkpoint files through the page cache (below) |
| input embedding | bf16 [248,320 x 2,048] (0.95 GiB as fp16) | GPU tensor | pinned host memory read through UVA (below) |
| `lm_head` | EXL3 6 bpw | `ParallelLMHead` | EXL3 linear method |
| MTP layer | EXL3, experts 2 / 2 / 3 bits; checkpoint prefix `mtp.layers.40.*` | `amd/mtp.py` | key remap (subtract `num_hidden_layers`), shared embedding / lm_head placeholders |
| vision tower | bf16 (+0.84 GiB) | loaded unless `--language-model-only`; vLLM's `Qwen3VLProcessor` preprocesses images | loaded only in the `vision-32k` profile (`EXL3_TEXT_ONLY=0`) |

Smaller fixes in `plugin.py`: the checkpoint's config has `"seed": null`, which vLLM's ROCm PLE layer passes to
`int()`, so the plugin sets 1234 (the seed only derives the PLE layer multipliers, which the checkpoint stores
and loading overwrites); MoE shared experts run on the main stream (below); and the tokenizer falls back to the
checkpoint's `tokenizer.json`. The checkpoint names `Qwen4Tokenizer` but ships neither `tokenization_qwen4.py` nor
`processing_qwen4.py`, so when `tokenizer_class` is `Qwen4Tokenizer` and the `.py` file is missing, the plugin loads
`tokenizer.json` as a fast tokenizer. The launchers still pass `--tokenizer-mode hf`: vLLM's default `qwen4`
tokenizer mode rejects chat requests ("requires native chat encoding").

## Plugin pieces

**EXL3 FusedMoE method** (`exl3rocm/moe_ops.py`, used by `Exl3MoEMethod` in `plugin.py`). Each expert is three
EXL3 tensors, stacked per layer as `[E, ...]` so vLLM's expert loader can copy expert `e` into row `e`. The
forward takes vLLM's router output (top-k ids and fp32 weights) and returns the weighted routed sum; vLLM adds
the shared expert. There are two paths, both built only from kernels the ROCm fork runs on gfx1201:
- small M (decode, short chunks): tokens in chunks of up to 128 expert slots, gate and up in one multi-matrix
  GEMV launch when they fit (two otherwise), SiLU-mul, down GEMV in fp32, then a batched multiply with the router
  weights. No host syncs and
  no allocations, so it is captured in CUDA/HIP graphs and replays bit-identically. 0.11 ms per layer at M=1.
- large M (eager prefill, M > 192 by default, `EXL3_MOE_LARGE_M`): assignments sorted by expert, experts grouped,
  each group reconstructed to fp16 and multiplied with batched GEMMs. One host sync for the per-expert counts.
  The two paths break even at about M = 200.

Relative error against an fp32 reference is at most 9.8e-4 (layer 0 and the MTP layer). The fork's fused
`exl3_moe` kernel is not used: the fork itself steers gfx12 away from it and its barriers assume co-residency.
The extension's GEMV parameter block is one per device, so the plugin keeps the shared expert on the main
stream (vLLM may otherwise run it on an aux stream concurrently with the routed experts, and the two would race
on that block).

**Hyper-connection dequant transform** (`exl3rocm/qwen4.py`). vLLM merges `input_mix_weight_down` with the dense
`block_inject_weight` and padding rows into one unquantized parameter, so these groups cannot stay EXL3.
`dequant_hc_weights` runs as a weights transform from the quantization config's checkpoint weight mapper. It
turns each `trellis` / `suh` / `svh` / `mcg` group into a dense `<base>.weight` before vLLM's name mapping, so the
model's own stacked-parameter rules apply unchanged. It is idempotent and buffers groups that span checkpoint
files. Relative error against the fork's reconstruction is 4.6e-4. Cost: about 0.65 GiB of fp16 instead of
about 0.33 GiB of EXL3.

**Page-cache n-gram table** (`exl3rocm/qwen4_ngram.py`). vLLM's ROCm default pins all 38.15 GiB of the table in
host RAM. Its disk-offload class is CUDA/XPU-only, and it reads rows with one Python `os.preadv` per row (a
4,096-token step needs 65k rows). The plugin rebinds the PLE layer's pinned-table class to one that allocates
nothing. Its weight loader records each shard's file and byte offset and drops the tensor. Before every forward
or graph replay (never inside capture), it hashes the step's n-gram ids on the GPU with vLLM's own kernel, runs
`torch.unique` (one host sync, unavoidable because decode ids hash tokens just sampled on the GPU), gathers the
unique rows on the CPU from read-only mmaps of the checkpoint files, does one async H2D copy and expands them
into a staging buffer at a fixed address. The forward's custom op returns a view of that buffer, so captured
graphs replay correctly. A warm 4k-token gather takes about 2 ms and a decode step about 80 µs. The rows stay
in the page cache, which the kernel can reclaim, and nothing is pinned. If the patch cannot be installed, the
pinned class refuses to load rather than pin 38 GiB. `EXL3_PLE_MMAP=0` turns the page-cache table off, and
`EXL3_ALLOW_PINNED_PLE=1` then lets vLLM's pinned class load.

**Cold n-gram rows (2026-12-11).** New text hashes to n-gram rows that have never been read, and a DFlash2 draft
that gets rejected makes new ones every step. Each such row was a separate 4 KiB page fault, served from the NVMe
one at a time (~100 µs each). With the shards evicted from the page cache, DFlash2 N=5 ran at 113.6 tok/s instead
of 197.4: a verify step gathers ~96 rows, which took 12.8 ms. This was the "bimodal" DFlash2 speed of earlier runs
(77-184 tok/s with identical settings): the first run over new prompts was slow and repeats were fast. Before it
reads any row, the gather now calls `posix_fadvise(WILLNEED)` for every row, so the disk gets them all at once
(`ShardedRowSource._prefetch`, `EXL3_PLE_PREFETCH=0` to disable):

| cold gather | before | after |
|---|---:|---:|
| 96 rows (one DFlash2 N=5 step), CPU only | 12.8 ms | 1.8 ms |
| 16k rows (one 1,024-token prefill chunk), CPU only | 521 ms | 187 ms |
| DFlash2 N=5 decode, offline 6-prompt bench | 113.6 tok/s | 182.8 tok/s |
| 3,510-token prefill, first pass | 1,005 tok/s | 1,380 tok/s |

Warm runs are unchanged (DFlash2 197.4 -> 197.2 tok/s; prefill 1,647 -> 1,630 tok/s), at ~0.6 µs per warm row.
Benchmarks that repeat their prompts run warm, so they overstate speed on new text; check page-cache residency
of the n-gram shards (`mincore`) before comparing runs.

**Host input embedding** (`HostEmbeddingMethod` in `plugin.py`). The fp16 embedding table (0.95 GiB) lives in
pinned host memory and the GPU reads it through a UVA view, the way exllamav3 keeps it on the host. A step reads
only its tokens' rows over PCIe (4 KiB each) without a host sync, and the view's address is fixed, so the lookup
is safe in captured graphs. It saved 966 MiB of VRAM. On by default for Qwen4 (`EXL3_HOST_EMBEDDING=0/1`
forces it).

**QSA logits buffer** (`install_qsa_logits_buffer` in `qwen4.py`). The QSA indexer's paged scoring allocates fp32
logits of `[chunk rows, context / 4]` per call, 47 MiB per step at 48k. Each prefill step asks for a slightly larger
block than the cached ones, so the caching allocator mapped a new segment every step or two (+330 MiB reserved over a
48k prefill). Eager prefill calls now take a view of one persistent buffer sized for the largest call
(`max_num_batched_tokens x max_model_len / 4`, capped at vLLM's 128 MiB chunk limit: 36 MiB at 36k, 48 MiB at
48k, 72 MiB at 72k). Decode and captured calls are unchanged. `EXL3_QSA_LOGITS_BUFFER=0` turns it off.

**Octave exact-window tables** (`exl3rocm/octave.py`). With an Octave KV cache, every QSA layer keeps fp16 shadow
tables sized upstream for 256 sequences, ~36 MiB per layer whatever the context; the module sizes them by
`max_num_seqs` (details and switches in [Octave KV cache](#octave-kv-cache)).

**CPU vision tower** (`exl3rocm/vision_cpu.py`, `EXL3_VISION_CPU=1`, used by the `vision-64k` / `vision-128k`
profiles). Details in [CPU vision tower](#cpu-vision-tower).

**DFlash2 drafter support** (`exl3rocm/dflash.py`). Lets vLLM's DFlash2 speculator run against the EXL3 Qwen4
target. Not used by any profile; see [DFlash2 drafter](#dflash2-drafter).

**Cached-memory trim** (`plugin.py`, off by default). Without expandable segments (see below), memory freed after
long prefills stays in the caching allocator. `EXL3_TRIM_CACHED_MB=<MiB>` releases it after any step that leaves
more than that much cached but unused. It used to default to 256. With the QSA buffer, reserved memory no longer
grows with context, and each trim had a cost: after a trim, every later prefill step left another 4 MiB of VRAM
outside the torch allocator (+390 MiB over two 48k prefills). No HSA allocation call is involved and the cause is
unknown. Trimming also cost 4% prefill at 21k.

## Findings

These are not specific to Qwen4 and may save others time.

**1. `block_reduce_sum_broadcast_f` lane-0 bug (exllamav3, all AMD GPUs).** In `exllamav3_ext/reduction.cuh`, the
final step of the block reduction has every lane of warp 0 store its value to `shared[0]`. On NVIDIA the
surviving write happens to be lane 0's, which holds the full sum; on RDNA it is the last lane's partial sum. The
reduction backs `add_sigmoid_gate_proj` (`z += x * sigmoid(y @ w)`), which `BlockSparseMLP` uses to merge the
gated shared expert whenever a batch has at most 32 rows, that is every decode step and every short prefill
chunk. On AMD the gate was therefore garbage and MoE layer outputs were 20-40% off; the model still produced
plausible text for a while, which made it hard to spot. The fix is one line:

```diff
-        shared[0] = v;
+        if (lane_id == 0) shared[0] = v;
```

It is [`vllm_plugin/patches/exl3-fork/0004-block-reduce-broadcast-lane0.patch`](../vllm_plugin/patches/exl3-fork/0004-block-reduce-broadcast-lane0.patch),
verified standalone for 32- to 1,024-thread blocks. It affects every MoE model in the fork that uses the gated
shared expert (Qwen3.5 / Qwen3.8-Next / Qwen4).

**2. Expandable segments corrupted live weights.** The fork turns on PyTorch's `expandable_segments` allocator
option at import unless `PYTORCH_CUDA_ALLOC_CONF` is set (`EXL3_EXPANDABLE_SEGMENTS=0` opts out). With the ROCm
torch builds used here, releasing memory then overwrote weights that were still in use. A checksum watch over
all 93,192 weight tensors of the standalone Qwen4 model found 5 EXL3 `trellis` tensors changed (for example
`layers.0.linear_attn.in_proj_qkv.trellis`) right after the first `torch.cuda.empty_cache()`, and the next forward
crashed in the MoE router (`bincount only supports 1-d non-negative integral inputs`). With
`EXL3_EXPANDABLE_SEGMENTS=0`, three forwards with `empty_cache()` between them changed nothing. On the vLLM 0.28
route, `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True` had already caused a GPU memory-access fault. Every
launcher in this repo now turns the option off.

**3. torch 2.14 needs C++20 for extensions.** torch 2.14's headers use `operator<=>` and `std::strong_ordering`,
and the fork's `setup.py` pins `-std=c++17`, so the extension does not compile against it.
`vllm_plugin/tools/build_ext_native.sh` switches the flag to `-std=c++20` when torch is 2.14 or newer; the
kernels needed no other change.

**4. Building vLLM main natively on a ROCm 10.2 host with the torch 2.14.0+rocm7.2 wheels.** vLLM main's
build-system pins torch 2.14.0. The build hit three blockers, all handled by
`vllm_plugin/tools/build_vllm_main.sh`:
- **hipFile:** torch's `LoadHIP.cmake` requires a `hipfile` CMake package when ROCm is 7.14 or newer, and the host's
  ROCm 10.2 SDK does not ship hipFile. Neither torch's exported targets nor vLLM use it, so an empty package
  satisfies `find_package` (`vllm_plugin/native/cmake-stubs/hipfile`).
- **hipSPARSELt:** torch_hip's exported link interface names `roc::hipsparselt`, which the host SDK lacks
  (CMake error in torch's `Caffe2Targets.cmake`). torch ships its own `libhipsparselt.so` and vLLM never calls it,
  so an empty `INTERFACE IMPORTED` target is enough (`cmake-stubs/hipsparselt`). Both are passed with
  `-Dhipfile_DIR` / `-Dhipsparselt_DIR` in `CMAKE_ARGS`.
- **amdsmi:** vLLM's ROCm platform imports the `amdsmi` Python package. The host has it only in the system
  Python's site-packages (a different Python version than the venv's 3.12), and there is no PyPI release for this
  ROCm. The bindings are pure Python over `libamd_smi.so` (ctypes), so the build script packages the host's copy
  with the `pyproject.toml` from vLLM's `tools/vllm-rocm/amdsmi/` and installs it into the venv; the library
  itself resolves through the dynamic linker.

The result reports torch `2.14.0+rocm7.2` (HIP 7.2.53211) and vLLM `0.35.0rc1.dev340+g7f302bd2a.rocm102`. Mixing the
host's ROCm 10.2 compiler with the wheel's ROCm 7.2 runtime worked for vLLM's kernels and the fork's extension.
The vLLM compile took 686 s at `MAX_JOBS=8`.

**5. btrfs zstd compression makes the first requests slow.** The PLE table is read as random 4 KiB rows from
the checkpoint files. On btrfs with `compress=zstd` (the test machine's mount default), a row that is not in the
page cache costs a read and decompression of the compressed extent around it, so the first requests after a start,
which touch many new rows, are slow. A cold server (page cache dropped for the checkpoint), first round of requests,
on the compressed vs an uncompressed copy of the same files:

| request | compressed | uncompressed |
|---|---:|---:|
| 3,521-token prompt + 200 tokens | 9.46 s | 6.65 s |
| first tool call (201-token prompt, 26 tokens) | 4.67 s | 0.90 s |
| first 300-token decode (including its prefill) | 51.5 tok/s | 66.9 tok/s |

The second round is the same on both (~5.1 s for the long request, ~78 tok/s), and so is the model load time
(17.2-17.5 s cold), because the GPU weights are read sequentially. A restart on the compressed copy without dropping
the page cache was just as slow in its first round (9.78 s for the long request), so a warm cache does not reliably
hide it. The fix is to store the checkpoint uncompressed: on btrfs, create the directory with `chattr +m` (no
compression for files created in it) and download into it, or copy an existing download into it (the attribute
does not rewrite existing files). The standalone runs saw the same effect: their first 3,510-token prefill took
31-33 s (107-115 tok/s) against 2.1 s (about 1.7k tok/s) for the repeat, though that also included first-use
kernel compilation.

**6. MTP was slow because the multi-row GEMV is mul1-only.** MTP verify steps run the target model on 2-4 rows
(one per draft token plus one). The fork's multi-row GEMV only supports the `mul1` codebook, and this checkpoint
uses `mcg`, so every verify-step linear layer fell back to reconstructing its full fp16 weight and running a dense
GEMM, including the 248k-row `lm_head`. In a profile, `reconstruct_kernel` plus hipBLASLt took about 55% of GPU
time, and MTP-1 decoded at 41-58 tok/s against ~80 without MTP. `ops.py` now runs the single-row GEMV once per row
for 2-4 rows (`EXL3_ROWWISE_MAX`, default 4), which is bitwise equal to the M=1 path. MTP-1 now decodes at 83-90
tok/s offline and 82 tok/s through the server, with 74-78% of drafts accepted (mean acceptance length 1.72-1.78).
MTP-2 fits only at 8k context (per-position acceptance 0.846 / 0.436, 72-79 tok/s), and MTP-3 did not fit at 8k.
The MTP head adds 0.31 GiB of weights (model load 12.68 vs 12.37 GiB). Any `mcg` checkpoint served with MTP or with
small batches through the fork's multi-row GEMV is affected the same way.

**7. Smaller things.**
- vLLM main's default for this model on ROCm is torch.compile with piecewise graphs, which needed about 1 GiB more
  and did not fit. `VLLM_USE_BREAKABLE_CUDAGRAPH=1` (eager code, breakable CUDA graphs) fits, and all the numbers here
  were measured with it.
- **ROCr scratch.** ROCr reserves about 140 MiB of scratch memory per queue. `HSA_SCRATCH_SINGLE_LIMIT=33554432`
  (32 MiB) saves about 110 MiB of server VRAM with no measurable speed loss; `0` saves about 150 MiB but cut decode
  to 59-69 tok/s. Every Qwen4 profile sets the 32 MiB limit.
- **Graph capture sizes.** With one sequence and no MTP, graphs are only ever replayed at batch size 1, so the text
  and vision profiles pass `--compilation-config '{"cudagraph_capture_sizes":[1]}'` (56 MiB less graph memory). The
  MTP profile keeps vLLM's sizes, since its verify steps run several rows.
- `TORCH_BLAS_PREFER_HIPBLASLT=0` saved no memory and slowed decode.
- A first `octave_k3v4` attempt (2026-12-06, before the table sizing and the QSA buffer) crossed the 15,900 MiB
  watchdog line with a 45k-token prompt at 49k context and decoded at 48-73 tok/s. Octave is now the default KV
  cache; see the next section for what changed.

## Octave KV cache

The profiles use vLLM main's Octave KV cache (`--kv-cache-dtype octave_k3v4`; upstream design notes in
`vendor/vllm-main/docs/design/rocm_octave.md` after the build). It is part of vLLM, not of this plugin; the plugin
only resizes two of its tables.

**Format.** One 248-byte slot per token and KV head (3.88 bits per value). K is split into four 64-dim blocks,
each rotated (random signs, then a Walsh-Hadamard transform) and scaled on its own: the block holding the 64
rotary dims gets 4-bit codes, the three NoPE blocks 3-bit codes. V is rotated as one 256-dim block with 4-bit
codes. The 3-bit codes index an eight-level codebook (hence the name). The format needs head size 256 with 64 rotary dims
(`partial_rotary_factor = 0.25`), which is Qwen4's attention shape.

**Why it works with QSA.** Qwen4's full-attention layers use QSA: an indexer scores the context and decode attends
to a selected subset of positions. On RDNA4, vLLM's QSA backend for Qwen4 (`vllm/models/qwen4_exp/amd/qsa.py`) has
native packed sparse-attention kernels that read the selected positions straight from the Octave cache, and its
dense prefill kernels either stream the packed prefix or unpack it into a shared workspace, depending on chunk and
prefix size. The cache never has to be kept at full precision. The kernels keep the most recent 64 and the first 4
selected positions exact by reading them from fp16 shadow tables, so the local window and the attention sinks
are not quantized.

**Shadow tables and `octave.py`.** Upstream sizes those tables for 256 sequences: 16,384 window + 2,048 sink
entries of `[kv_heads, 2 x head_dim]` fp16 per QSA layer, about 36 MiB per layer and 0.35-0.4 GiB over the 10
attention layers plus the MTP layer, whatever the context length. They are direct-mapped by cache slot
(`entry = slot & (entries - 1)`, valid while its tag matches), and upstream documents them as lossy by design: "a
lost entry only means the token is read from the packed cache instead". `octave.py` wraps `Qwen4ExpQSAImpl.__init__`
and sizes them by `max_num_seqs`: window 32 x 64 entries per sequence (at least 2,048), sinks 64 x 4 per sequence
(at least 256), so 2,048 + 256 at one sequence. That keeps the last 64 tokens of a 1,024-token chunk collision-free.
Measured at 48k: peak 302 MiB lower (15,207 to 14,905 MiB), decode and recall unchanged. `EXL3_OCTAVE_TABLES=0`
keeps upstream's sizes; `EXL3_OCTAVE_WINDOW_ENTRIES` / `EXL3_OCTAVE_SINK_ENTRIES` set them (powers of two).

**Measurements** (offline engine, one sequence, capture size 1, 32 MiB scratch limit; recall test: five
four-digit codes hidden at 5-95% depth of a long prompt; "peak" is the server's own VRAM, card peak minus the
desktop baseline; logs in `experiments/0030-vllm-main`):

| run | KV pool | KV tokens | long prompt | peak | decode | prefill (long prompt) | recall | log |
|---|---:|---:|---:|---:|---|---:|---|---|
| fp8, 48k (before the memory round) | 672 MiB | 50,846 | 45,124 | 14,774 MiB | 72-73 tok/s | 1,504 tok/s | 5/5 | `oc_fp8_48k` |
| Octave, 48k, upstream tables | 672 MiB | 90,624 | 45,124 | 15,207 MiB | 72 tok/s | 1,742 tok/s | 5/5 | `oc_octave_k3v4_48k` |
| Octave, 48k, tables sized | 672 MiB | 90,624 | 45,124 | 14,905 MiB | 72 tok/s | 1,739 tok/s | 5/5 | `oc_k3v4_48k_tab_hc0` |
| Octave, 80k, upstream tables | 600 MiB | 92,026 | (killed) | > 15,221 MiB | | | | `oc_k3v4_80k_cap` |
| Octave, 88k, tables sized, no QSA buffer | 672 MiB | 103,915 | (killed) | > 15,119 MiB | | | | `oc_k3v4_88k`, `_notrim` |
| Octave, 64k, no QSA buffer | 550 MiB | 78,643 | 62,140 | 14,854-14,884 MiB | 71-72 tok/s | 1,719-1,732 tok/s | 5/5 | `oc_k3v4_64k`, `_b` |
| `64k` profile | 480 MiB | 68,812 | 62,140 | **14,431 MiB** | 72 tok/s | 1,744 tok/s | 5/5 | `oc_64k_safe` |
| `128k` profile | 900 MiB | 145,840 | 125,208 | **14,921 MiB** | 71-73 tok/s | 1,740 tok/s | 5/5 | `oc_k3v4_128k` |
| `160k` profile (`EXL3_HC_EXL3=down`) | 1,150 MiB | 192,416 | 154,816 | **14,928 MiB** | 70-71 tok/s | 1,689 tok/s | 5/5 | `oc_k3v4_160k_hc` |
| MTP-1, 32k, no QSA buffer | 384 MiB | 33,897 | 30,083 | 14,927 MiB | 86-91 tok/s | 1,656 tok/s | 5/5 | `oc_mtp1_32k` |
| `mtp1-64k` profile (`down`) | 600 MiB | 69,905 | 62,140 | **14,815 MiB** | 80-85 tok/s | 1,638 tok/s | 5/5 | `oc_mtp1_64k` |

The 80k and 88k runs were stopped by the test watchdog (card VRAM over 15,900 MiB) during the long prompt's
prefill. At 88k the QSA indexer's per-step logits (fp32, `[1,024, context / 4]`, 86 MiB per call at 88k) kept
mapping new allocator segments, which is what the [QSA logits buffer](#plugin-pieces) fixed; with it, 128k and
160k fit below the 88k run's peak. Rows marked "no QSA buffer" or "before the memory round" predate those
changes; the profile rows use the memory-round defaults (QSA buffer, no trim, host-side sort and unique).

**Quality.** The upstream design notes list Octave's quality evaluation as TBD, so it was measured here as
KL divergence of the next-token distribution against an fp16 KV cache, teacher-forced
(`experiments/0030-vllm-main/kv_kl.py`, results in `kl_results.md`). How it was run:
- 36 probes: 28 short prompts (27-161 tokens: prose, code, maths, chat, raw-text continuation) and 8 long ones
  (6.9k-28k tokens: source code, docs, licence texts, a 5-needle haystack).
- fp16 KV generated a greedy continuation of up to 512 tokens per probe. Each format then replayed it with every
  sampled token forced to the reference token, so each of the 17,205 scored positions is a real decode step
  reading that format's cache.
- KL is computed over the reference's top 32 tokens plus a tail bucket (a lower bound; converged to within 1%
  against top 20 and top 64).

| KV cache | mean KL, short (13,334 positions) | mean KL, long (3,871) | mean KL, all | top-1 agreement, all |
|---|---:|---:|---:|---:|
| fp16, second run (noise floor) | 0.00000 | 0.00458 | 0.00103 | 99.53% |
| fp8 | 0.01124 | 0.00659 | 0.01020 | 97.55% |
| `octave_k3v4` (the profiles) | 0.01651 | 0.01396 | 0.01593 | 97.04% |
| `octave_k3v4` without the exact window (`EXL3_OCTAVE_EXACT=0`) | 0.02416 | 0.01704 | 0.02256 | 96.37% |
| `octave_k3v4`, K/V in host RAM (`256k-host`'s path, exact ring) | 0.01651 | 0.01374 | 0.01588 | 96.99% |
| `octave_k3v4`, K/V in host RAM, no exact ring | 0.02309 | 0.01558 | 0.02140 | 96.48% |
| `octave_k3v4`, K/V in host RAM, exact ring, scored request starts from a prefix-cache hit | | 0.01362 | | 96.75% (long) |
| `octave_k3v3` | 0.01923 | 0.01782 | 0.01892 | 96.73% |
| `octave_k3v3_compact` | 0.02008 | 0.01939 | 0.01993 | 96.61% |

- `octave_k3v4` has about 1.6x fp8's KL overall and 2.1x on long prompts, with 0.5 points lower top-1 agreement.
- fp8 comes out close to the fp8 figure Strata publishes for its own engine (0.0080 there, 0.0102 here; different
  model build and evaluation, so only ratios carry over). Strata's int8-K/4-bit-V cache (0.0101) and q4_0 (0.0113)
  sit about 1.1-1.4x its fp8; Octave's 1.6x is in the same range.
- Long prompts are not bit-reproducible even with fp16 KV: a second fp16 run differs from the first, with KL
  0.0046 and 97.9% top-1 agreement. Short prompts fit in one 1,024-token prefill chunk and repeat bit for bit.
  Against that floor, fp8's long-prompt KL is barely above noise, and Octave's is about 3x it.
- Most of the short-prompt KL comes from open-ended prose and chat, which score 0.02-0.08 for every format, fp8
  included. Code, maths and raw-text continuations stay at 0.001-0.01. Median KL is below 0.0002 everywhere.
- Recall: five codes found at every length up to 155k tokens; on the 28k needle probe Octave's KL is 0.012
  against a 0.0047 floor.

**Speed vs fp8.** Same harness, current defaults, 48k profile, back to back (`ab_fp8.log`, `ab_octave_k3v4.log`):
fp8 decodes at 78-80 tok/s and Octave at 72.5-73 (about 8% slower), the same gap at a 23-token prompt as at 3.5k,
so it is a fixed per-step cost of the Octave attention path rather than cache reads. Prefill is faster with Octave
(1,642 vs 1,417 tok/s at 3.5k; 1,740 vs 1,504 at 45k). (An earlier side-by-side under the old defaults showed both
at 72-73: the cached-memory trim slowed fp8 then.) The `fp8-48k` profile is there for 8-bit KV.

## Memory

Estimated from the checkpoint layout (GiB): routed experts 10.15, other EXL3 and dense tensors 1.06, input
embedding 0.95 (fp16, now on the host), `lm_head` 0.36, hyper-connection matrices 0.65 (dense fp16). Text-only
13.16 with the embedding on the GPU; MTP adds 0.29 and the vision tower 0.83.

Measured:

| what | value |
|---|---:|
| model load, text-only, embedding on GPU | 13.27-13.32 GiB |
| model load, text-only, host embedding (profiles) | **12.37-12.38 GiB** |
| model load with the MTP head | 12.68 GiB |
| model load with the vision tower | 13.22 GiB |
| CUDA/HIP graph capture (vLLM's default sizes) | 0.28 GiB; 56 MiB less with capture size 1 only |
| startup with a warm page cache (server start to `Application startup complete`) | ~30 s |

**Memory outside the torch allocator.** About 0.6 GiB of the server's VRAM at steady state is not in torch's
allocator. Most of it is GPU code objects that are loaded into VRAM when a kernel is first used, and they stay
for the life of the process:

- libtorch_hip: 37 translation units, 233 MiB, before the changes below.
- hipBLASLt: 90 MiB at vLLM's handle setup, about 20 MiB more on the first prefill GEMM. A plain process uses
  the same amount.
- exllamav3_ext: 27 MiB.

The rest is hipBLASLt workspaces (3 x 25 MiB), exllamav3_ext buffers (20 MiB), the `Exl3Experts` pointer tables and
ROCr scratch (capped, see finding 7). These were found with an `LD_PRELOAD` shim over the HIP/HSA allocation and
code-object APIs that logs Python stacks (`experiments/0030-vllm-main/allocshim/`). Three avoidable loads now run
on the host or are skipped:

| what | VRAM | change | switch |
|---|---:|---|---|
| MoE prefill path: `torch.argsort` + `bincount` of the expert assignments | ~65 MiB | numpy on the host; this path already synced once | `EXL3_MOE_HOST_SORT=0` |
| PLE n-gram dedup: `torch.unique(return_inverse)` | ~37 MiB | `np.unique` on the host; same sync as before | `EXL3_PLE_HOST_UNIQUE=0` |
| vLLM's sampler warmup with `logprobs=5, prompt_logprobs=1` (`torch.topk`) | 26 MiB | warmup without logprobs; loads only if a request asks for logprobs | `EXL3_WARMUP_LOGPROBS=1` |

Together they cut loaded code objects from 377 to 296 MiB. The sampler's top-k/top-p sort (~64 MiB) is still
loaded. vLLM only uses its Triton top-k/top-p kernel on CDNA3/4, so gfx1201 falls back to `torch.sort`.

**Hyper-connection weights at EXL3 size** (`EXL3_HC_EXL3`, default `0`). The checkpoint stores the
hyper-connection matrices as 8-bit EXL3; by default they are dequantized to fp16 (0.65 GiB).
`EXL3_HC_EXL3=down` keeps `input_mix_weight_down` (256 of its 272 rows) as EXL3 and runs it with the fused-had
GEMV plus a small Triton dot kernel for the 16 dense inject and pad rows, which are written in place into the
merged output. The custom op `exl3rocm::linear_dense_tail` is graph-safe. Effect:

- About 155 MiB less weight memory and 300 MiB lower peak.
- Decode 3% slower (77-78 vs 80 tok/s), prefill 1.5% slower.
- Rel err 4.7e-4 against the dequantized weights.
- Greedy output differs by one or two words in the sky answer.

The first version used a hipBLASLt GEMM for the tail rows (48 us per call) and cost 21-23% decode.
`EXL3_HC_EXL3=all` also keeps `input_mix_weight_up` as EXL3. Its K=8 GEMV is 2x slower than the dense GEMM,
costing about 9% decode.

### 16 GB profiles

`serve-qwen4.sh` (one sequence, 1,024-token prefill chunks, no prefix caching, 32 MiB scratch limit, capture size 1
except MTP; memory-round plugin defaults). "Peak" is the server's own VRAM (card peak minus the desktop baseline,
788 MiB) with the prompt shown. "Desktop allowance" is 15,900 MiB, the line the test watchdog enforced on the
16,304 MiB card, minus the peak.

| profile | KV cache | context | KV tokens | `EXL3_HC_EXL3` | peak | desktop allowance | decode | prefill |
|---|---|---:|---:|---|---:|---:|---|---|
| `64k` | Octave, 480 MiB | 65,536 | 68,812 | `0` | **14,431 MiB** (62k prompt) | 1,469 MiB | 72 tok/s | 1,744 tok/s at 62k |
| `128k` | Octave, 900 MiB | 131,072 | 145,840 | `0` | **14,921 MiB** (125k) | 979 MiB | 71-73 tok/s | 1,740 tok/s at 125k |
| `160k` | Octave, 1,150 MiB | 163,840 | 192,416 | `down` | **14,928 MiB** (155k) | 972 MiB | 70-71 tok/s | 1,689 tok/s at 155k |
| `256k-host` (default until 2026-12-09; prefix caching) | Octave, 540 MiB GPU + 2 GiB host | 262,144 | 262,144 | `down` | **14,590 MiB** (250k prompt + 2 cached follow-ups) | 1,310 MiB | 67-68 tok/s; 62-63 tok/s at 250k | 1,420-1,580 tok/s at 250k |
| `vision-256k-host` (GPU tower, weights streamed from host; prefix caching) | Octave, 540 MiB GPU + 2 GiB host | 262,144 | 262,144 | `down` | **14,711 MiB** (3 images, 250k prompt, follow-ups) | 1,189 MiB | 62-67 tok/s | 1,436 tok/s at 250k |
| `mtp1-128k-host` (prefix caching, graphs for 1-2 tokens) | Octave, 440 MiB GPU + 2 GiB host | 131,072 | 131,072 | `down` | **15,054 MiB** (125k prompt + 2 cached follow-ups) | 846 MiB | 78-87 tok/s; 80 tok/s at 125k | 1,544 tok/s at 125k |
| `2x64k-host` (two sequences, prefix caching, graphs for 1-2) | Octave, 500 MiB GPU + 2 GiB host | 65,536 | 65,536 each | `down` | **14,960 MiB** (two 60k prompts at once, follow-ups) | 940 MiB | 67 tok/s; 94.5 tok/s combined | ~1,540 tok/s combined at 60k |
| `mtp1-64k` | Octave, 600 MiB | 65,536 | 69,905 | `down` | **14,815 MiB** (62k) | 1,085 MiB | 80-85 tok/s (91 at 30k on a 32k run); mean acceptance length 1.80 | 1,638 tok/s at 62k |
| `vision-32k` | Octave, 300 MiB | 32,768 | 35,498 | `down` | **14,810 MiB** (server, image request) | 1,090 MiB | ~70 tok/s through the server (300 tokens incl. prefill) | |
| `vision-64k` (CPU tower) | Octave, 480 MiB | 65,536 | 68,812 | `0` | **14,540 MiB** (62k prompt) | 1,360 MiB | 71-72 tok/s | 1,722 tok/s at 62k |
| `vision-128k` (CPU tower) | Octave, 900 MiB | 131,072 | 145,840 | `0` | **14,990 MiB** (126k prompt, after 1 MP images) | 910 MiB | | |
| `fp8-48k` | fp8, 672 MiB | 49,152 | 50,846 | `0` | **14,545 MiB** (48.8k) | 1,355 MiB | 79-80 tok/s | 1,514 tok/s at 48.8k |

Decode speeds in this table predate the [decode fusions](#decode-fusions) (2026-12-08), which made decode
31-38% faster without MTP and 5-20% with it (`64k` 99 tok/s, `256k-host` 90.5, `mtp1-64k` 96, `mtp1-128k-host` 91).

#### Vision + MTP-2 with host K/V (2026-12-09; updated in [VRAM efficiency pass](#vram-efficiency-pass-2026-12-09-plugin-hooks-fp8-indexer-and-patch-0012))

Before the VRAM efficiency pass below (which dropped `vision-mtp2-256k-host` to 14,290 MiB fdinfo / 180.6 tok/s and made it the new default), `vision-mtp2-128k-host`, `vision-mtp2-256k-host` and `mtp2-128k-host` were measured with streamed GPU vision tower, MTP-2
(graphs for 1 and 3 tokens), HiSparse 2 GiB host K/V with prefix caching, `device_buffer_size` 6,153. Measured through
the server (`experiments/0030-vllm-main/run_profile.sh` with `LONG=`, `IMAGE=1`, `BENCH=1` and one sampled request);
peak = card peak minus desktop baseline, with the server processes' own fdinfo VRAM in brackets:

| profile | context | KV pool | peak | decode (median, `bench_client.py`) | long prompt |
|---|---:|---:|---:|---:|---|
| `vision-mtp2-128k-host` | 130,048 | 600 MiB | 14,602 MiB (14,543) | 166.5 tok/s | 127,939-token needle 5/5 in 83.9 s, follow-ups 1.4-1.7 s |
| `vision-mtp2-256k-host` | 259,072 | 720 MiB | 14,842 MiB (14,759) | 167.6 tok/s | 257,987-token needle 5/5 in 180.5 s, follow-up 1.6 s |
| `mtp2-128k-host` | 130,048 | 600 MiB | 14,604 MiB (14,544) | 155.8 tok/s | 127,939-token needle 5/5 |

The contexts stop short of 128k / 256k because the plugin's KV check wants one full request to fit the pool
(below that vLLM can stall a prompt near `max_model_len`). MTP-3 cannot run with HiSparse: its residency resolver
keeps `4 * (2 * (rows * 2,051 + 1) + 3 * ceil(ring / 32) + 7) + 2 * ring` bytes of LDS per block, 65,682 bytes at 4
rows even with a 1-row ring; MTP-2 fits up to a 6,153-row ring (63,882 bytes). The old `mtp3-128k-host` profile
failed at startup and was replaced by `mtp2-128k-host`.

VRAM work for these profiles (64k vision + MTP-2 server-own fdinfo 14,647 -> 14,412 MiB):

- INT8 hyper-connections loaded without fp16 holes: the fp16 `hc_up` / `hc_down` parameters are host tensors from
  construction, are loaded there, and are quantized on the GPU one at a time. Before, each layer's freed fp16
  weight left a hole in a 20 MiB allocator segment (~330 MiB unreturnable; reserved after init 13,678 -> 13,206 MiB
  at 256k).
- The streamed vision tower converts before vLLM's startup encoder pass, so that pass no longer holds the whole
  tower next to its activations.
- One top-k index buffer for the 40 target QSA layers (MTP keeps its own), one compiled QSA scoring kernel (Triton
  had specialized it on row / column / request counts: 5-6 variants per run, some compiled mid-serving, each with a
  different spill size), a 32 MiB QSA logits chunk limit (`EXL3_QSA_LOGITS_MIB`) and a 4 MiB hipBLASLt workspace
  (`HIPBLASLT_WORKSPACE_SIZE=4096`; torch's default is 76 MiB per GEMM stream). Prefill speed is unchanged
  (64k needle 1,473-1,530 tok/s, 128k 1,483).

What stays outside torch (~690 MiB with the 32 MiB scratch limit, flat from 64k to 256k): GPU code objects in VRAM
(~400 MiB; the sampler's top-k/top-p path alone loads ~70 MiB of sort/topk kernels, which greedy-only tests never
see), five hipBLASLt handles at 25 MiB (one per stream or thread that runs a GEMM, three of them from graph-capture
streams), and ROCr scratch, which keeps the old buffer each time a larger spill size arrives. Priming scratch at its
largest size first, `HSA_SCRATCH_MEM`, `HSA_NO_SCRATCH_RECLAIM` and `hipExtLimitScratchCurrent` changed nothing.

`vision-32k` was measured through the OpenAI server (`srv_oc_vis32k_hc`): the image request named all three
shapes and colors, and chat and tool calls worked. The 3.5k-token prefill runs at about 1.6k tok/s in every Octave
profile (1,330-1,350 with fp8).

Earlier fp8-only measurements (fp8 KV, same settings unless noted):

| setting | context | KV pool | KV tokens | peak | decode | prefill |
|---|---:|---:|---:|---:|---|---|
| fp8, 36k | 36,864 | 576 MiB | 41,672 | 14,443 MiB (34,893-token prompt; 14,722 before memory round 3) | 78-81 tok/s | 1,514 tok/s at 34.9k; 1,331-1,350 at 3.5k |
| fp8, 72k (offline) | 73,728 | 1,008 MiB | 82,944 | **14,901 MiB** (69,763-token prompt) | 79-80 tok/s | 1,514 tok/s at 69.8k |
| fp8, 32k | 32,768 | 512 MiB | 35,888 | 14,787 MiB (31,406-token prompt, before the scratch limit and capture sizes) | 79-80 tok/s | 1,480 tok/s at 31.4k |
| fp8, MTP-1, 16k | 16,384 | 480 MiB | 18,311 | 14,872 MiB (server, 3.5k prompts) | 83-90 tok/s offline, 82 through the server | ~1,330 tok/s at 3.5k |
| fp8, vision, 16k | 16,384 | 336 MiB | 18,904 | 15,085 MiB (server, with an image) | 78 tok/s through the server | |

With `EXL3_HC_EXL3=down`, the fp8 peaks are 14,135 MiB at 36k and 14,233 MiB at 48k, and decode runs at 77-78
tok/s. Memory round 3 measurements were made offline (`offline_mem.py`, fp8, capture size 1, 788 MiB desktop). The
prefill figures are for the second long prompt after start; the first ran at 1.1-1.3k tok/s while kernels
compiled. Earlier measurements without the scratch limit: 40,960 tokens (640 MiB pool) peaked at 15,100 MiB and
57,344 tokens (800 MiB) at 15,321 MiB.

## Streamed vision tower

`EXL3_VISION_STREAM=1` (`exl3rocm/vision_stream.py`, the `vision-256k-host` profile) runs the vision tower on the
GPU but keeps its weights in pinned host memory. The tower loads and runs vLLM's startup encoder pass (a dummy 1 MP
image, before the KV cache exists) on the GPU as usual; that pass then moves the parameters of the 27 blocks, the
merger and the deepstack mergers (843 MiB) to pinned host memory and releases the VRAM. Afterwards each of those
modules copies its weights in (stream-ordered, from pinned memory) right before it runs and drops them right after.
The patch embedding and the position table stay on the GPU. The wrap is on each module's `forward`, not module
hooks, because vLLM's compile decorator on the vision blocks calls `self.forward` directly.

Measured at 256k with host K/V and prefix caching (`hs_vstream_256k`): a 640x480 image request took 1.0 s and a
1 MP one 1.2 s (encode, prefill and 60 tokens; the CPU tower needs ~15 s for the 1 MP encode alone), all three
answers correct; allocated VRAM after startup was 13,391 MiB vs 13,382 text-only; peak 14,711 MiB with images, a
250k needle (5/5) and cached follow-ups, vs 14,726 with the CPU tower. Through the server (`srv_vstream_256k_host`)
the image request took 1.7 s the first time (77 tokens) and 1.0 s cached. Encoder CUDA graphs must stay off (vLLM's
default), since the weights move on every call.

## CPU vision tower

`EXL3_VISION_CPU=1` (`exl3rocm/vision_cpu.py`; the `vision-64k` and `vision-128k` profiles set it) runs the
Qwen3-VL vision tower on the CPU, so its 0.83 GiB of bf16 weights and its activations never touch VRAM. The
vision profiles then fit wherever the text profiles do. `vision-32k` keeps the tower on the GPU, for fast image
encoding.

How it works:
- The tower is built under `torch.device("cpu")` in fp32, so the loader copies the bf16 checkpoint straight into
  fp32 host tensors. On an AVX2 CPU without bf16/fp16 GEMM, fp32 was about 6x faster than either 16-bit type
  (`EXL3_VISION_CPU_DTYPE` selects another).
- Its linears get a plain `F.linear` method, its custom ops run their native paths, and ViT attention runs torch
  SDPA per image.
- The embeddings are copied back to the GPU in the model dtype.
- Threads: physical cores by default (`EXL3_VISION_CPU_THREADS`).
- A checkpoint with EXL3-quantized vision linears keeps the tower on the GPU, with a warning.

Measured on a Ryzen 5 5600X (6 cores), offline (`vis_cpu_64k.log`, `vis_cpu_128k.log`, `vis_cpu_160k_hc.log`) and
through `serve-qwen4.sh vision-64k` (`e2e_vis64k_img.log`; prefill: `vis_prefill_64k.log`):

| image | tokens | CPU encode | GPU encode |
|---|---:|---:|---:|
| 1 MP (1024x1024) | 1,024 | 14.6-15.1 s | 0.10 s |
| 0.5 MP | 512 | 6.3 s | 0.04 s |
| 640x480 | 300 | 3.3-3.5 s | 0.03 s |

- **Accuracy.** Against the GPU tower, the CPU embeddings have cosine similarity 0.99997 (per-token minimum 0.994)
  and relative L2 error 0.8%. The test image's shapes and colors were named correctly every time.
- **Cost.** Process RSS grows by about 2 GiB (fp32 weights and activations).
- **Encoder cache.** vLLM caches the encoder output, so a repeated image is not encoded again.
- **Peaks and speed.** Peaks are close to the text profiles: 14,540 MiB at 64k with a 62k prompt, and 14,990 at
  128k after 1 MP images. Prefill (1,722 tok/s at 62k) and decode (71-72 tok/s) are the same as text-only. Recall
  was 5/5 at 62k, 126k and 156k tokens.
- **No 160k vision profile.** A 160k run (`EXL3_HC_EXL3=down`) peaked at 15,020 MiB, leaving the desktop only
  880 MiB.
- **Server check.** Through the server, chat, tool calls, a 3.5k-token summary and the image request all worked,
  and the 300-token decode ran at 71.6 tok/s.

## DFlash2 drafter

[RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) is a 5-layer, 395M-param
bf16 block drafter that reads the target's attention inputs at layers 20/24/28/32/36. vLLM main runs it as
`--speculative-config '{"method": "dflash", "model": <dir>, "num_speculative_tokens": N, "kv_cache_dtype": "auto"}'`.
The drafter keeps its own fp16 KV cache, because Octave has no head-size-128 backend. Strata (docs/QWEN4_35B.md
there) taps the same tensors.

`exl3rocm/dflash.py` adds what was missing:
- **Taps.** vLLM's Qwen4 model does not implement the EAGLE-3 aux-hidden-state interface. The module adds it, and
  the taps take `block_input` from the attention-side hyper-connection mix.
- **Config guard.** The Qwen4 config guard rejects the "dflash" method; the module lets it through.
- **Shared weights.** The drafter is built without a quant config, so it would make a dense 970 MiB lm_head copy.
  The module gives its embedding and lm_head placeholders, so it shares the EXL3 target's (+757 MiB instead of
  +1.7 GiB).
- **fp16 overflow.** The drafter runs in the target's fp16 and overflows: layer 0's MLP output reaches inf, so
  every draft was rejected. The fix multiplies the residual stream by 1/64 throughout. That is exact, because every
  residual-stream norm is an RMSNorm, with its epsilon scaled by 1/64². With it, acceptance went from 0 to about
  4 tokens per 7-token draft.
- **Codebooks on the host.** The candidate selector's two codebooks (242 MiB) live in pinned host memory, read
  through a UVA view.

Results, 32k context, Octave KV, `EXL3_HC_EXL3=down`, CUDA graphs. Decode in tok/s, offline; acceptance is
accepted tokens per draft position (`df_cmp_*.log`, `df_final.log`, `df_32k_n3.log`):

| speculator | sky | code | story | chat | acceptance by position | peak |
|---|---:|---:|---:|---:|---|---:|
| MTP, 1 token | 80.5 | 90.6 | 66.1 | 79.7 | 76% | 14,557 MiB |
| MTP, 2 tokens | 77.3 | 89.7 | 60.8 | 78.9 | 75% / 36% | 14,693 MiB |
| MTP, 3 tokens | 62.4 | 81.1 | 51.9 | 68.2 | 74% / 36% / 11% | 14,727 MiB |
| DFlash2, 2 tokens | 79.3 | 95.3 | 62.0 | 78.8 | 68% / 44% | 14,782 MiB |
| DFlash2, 3 tokens | 75.2-75.3 | 100.5-100.6 | 44.6-54.6 | 62.1-76.2 | 68% / 43% / 25% | 14,799-14,965 MiB |

- **Verdict.** DFlash2 is faster on code (+10% at 3 tokens) and slower or equal on prose. It needs an extra 0.8 GB
  download and a little more VRAM. MTP-1 stays the speculative profile, and no profile uses DFlash2.
- **Why verification limits it.** Each target verify step of 3-4 tokens runs the EXL3 GEMV kernels per token,
  and the GDN layers' spec-decode state costs fixed KV per draft token (~30 layers x (1+n) x 2 MiB). With 7 tokens
  that did not fit at 8k.
- **Recall.** With 3 tokens at 32k, recall was 5/5 on a 30k prompt (14,965 MiB peak).

## 256k: K/V in host RAM (HiSparse)

vLLM main's HiSparse (experimental) keeps a sparse-attention model's main K/V in pinned host memory. The GPU keeps
a write-back page cache of recent pages ("resident"), a per-request "hot" buffer with the rows the indexer
selected, and the indexer's own keys; each decode step copies in only the selected rows that are missing, and
prefill stages each layer's prefix from the host. vLLM wires it for the NVIDIA Qwen4 QSA backend. Its ROCm
runtime and kernels build for gfx1201, but the AMD QSA owner (the one with the Octave cache) never calls them.
`exl3rocm/hisparse_qsa.py` adds that wiring, following the NVIDIA path: the main K/V spec gets the SPARSE cache
role, each QSA layer builds its HiSparse index group, the metadata builder adds HiSparse's batch fields, and
`_run_qsa` runs Octave sparse attention over the resident view, the hot buffer or the staged prefix. It is enabled
by `--kv-transfer-config '{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":
{"host_pool_gib":2}}'` (the `host2` mode in `serve-qwen4.sh`). Per token and QSA layer, the 496-byte Octave row
moves to the host and the 64-byte indexer key stays on the GPU.

What it took beyond the wiring (logs `hs_*.log` in experiments/0030-vllm-main):
- **FULL decode graphs.** HiSparse captures decode as FULL CUDA graphs, so the decode path cannot branch in
  Python on per-step residency; a first version did, the capture froze one branch, and recall fell to 0-2/5. As
  upstream, pure decode now always goes through the hot buffer.
- **Exact rows by logical position.** Octave's exact recent/sink rows are found by the cache slot a token was
  written to, and hot or staged rows are read from other slots. Without them KL rises by about 35% (table above).
  `exl3rocm/octave_exact.py` builds a copy of vLLM's sparse kernel (`geometry.hip`, patched at build time with
  asserted edits, compiled on first use in ~15 s) whose exact lookup goes through a per-request ring keyed by
  logical position; one more small kernel fills the ring. On the written slots it is bit-identical to the stock
  kernel, and on scrambled hot rows it matches the stock kernel's result on the written slots
  (`vllm_plugin/tools/check_octave_exact.py`). It costs 4 MiB per layer at one sequence and no measurable decode
  time (67.9 vs 68.0 tok/s; 65.0-65.5 vs 65.8 at 60k). With it, KL equals the GPU cache's (0.0159).
- **Allocator.** Upstream allocates each layer's prefill staging buffer (the whole prefix, ~126 MiB at 256k) per
  chunk; the sizes grow every chunk, so the allocator kept mapping new segments until the watchdog fired. The
  plugin stages into one buffer shared by all layers. Upstream's `gather_resident_rows` also builds a temporary
  as large as the resident part of the prefix (42 MiB per layer at 85k tokens), a little larger every step: with
  MTP at 128k, torch's reserved memory grew 40-60 MiB every ~4 chunks while allocated stayed flat (found with
  `EXL3_HISPARSE_MEMLOG=1` and an allocator history, `EXL3_HISPARSE_MEMSNAP=<file>`). The plugin gathers in
  fixed 32k-row pieces; reserved then stays flat through a 250k prefill, and the peak fell by 284 MiB (MTP,
  128k) and 466 MiB (`256k-host`, 15,014 to 14,548). Releasing the cache more often made things worse (the
  [outside-torch growth](#open-issues) after `empty_cache`); prefill steps still release it past 512 MiB free,
  which no longer happens.
- **GPU pool size.** HiSparse's logged "GPU + host KV cache size" is about 1.3x optimistic for one long request.
  Each 2,112-token page keeps one indexer block, and holds 5 resident blocks (one per QSA group) until its host
  copy completes, with about two pages in flight; the request's linear-attention state takes ~33 blocks. Short of
  about 33 + C / 2,112 + 31 blocks (~2.07 MiB each) the scheduler preempts the request and re-prefills it from the
  start, forever: a 360 MiB pool stalled at ~200k. 440 MiB (213 blocks) runs 256k.

| run | GPU pool | host pool | prompt | peak | decode | prefill | recall | log |
|---|---:|---:|---:|---:|---|---:|---|---|
| 64k, graphs (`down`) | 300 MiB | 1 GiB | 60,029 | 14,234 MiB | 67-68 tok/s; 65 at 60k | 1,664 tok/s | 5/5 | `hs_ab1` |
| `256k-host` (`down`), before the gather fix | 440 MiB | 2 GiB | 249,989 | 15,014 MiB | 68 tok/s; 62 at 250k | 1,577 tok/s | 5/5 | `hs_g256h` |
| `256k-host` (`down`) | 440 MiB | 2 GiB | 249,989 | **14,548 MiB** | 67 tok/s; 63 at 250k | 1,580 tok/s | 5/5 | `hs_g256h_chunk` |
| `256k-host` through the server | 440 MiB | 2 GiB | 3.5k | 14,308 MiB | 60-67 tok/s (300 tokens incl. prefill) | | chat, tools ok | `srv_256k_host` |
| MTP-1, 64k | 300 MiB | 1 GiB | 60,029 | 14,775 MiB | 79-88 tok/s; 80 at 60k | 1,573 tok/s | 5/5 | `hs_mtp_g1` |
| MTP-1, 128k, no prefix caching | 340 MiB | 2 GiB | 125,208 | 14,931 MiB | 78-87 tok/s; 80 at 125k | 1,566 tok/s | 5/5 | `hs_mtp_128k_chunk` |
| MTP-1, 256k, no prefix caching | 460 MiB | 2 GiB | 249,989 | 15,125 MiB | 79-87 tok/s; 78 at 250k | 1,498 tok/s | 5/5 | `hs_mtp_256k` |
| MTP-1, 256k, through the server | 460 MiB | 2 GiB | 3.5k | 14,903 MiB | 58-67 tok/s (300 tokens incl. prefill); acceptance length 1.70-1.73 | | chat, tools ok | `srv_mtp1_256k_host` |

**MTP.** The MTP layer has its own QSA attention; the plugin's wrapper covers it like the 10 target layers (its
own HiSparse index group and exact ring), and upstream's hot buffer already holds the 2-token verify step
(`device_buffer_size` 6,153 rows). Nothing else was needed. Draft acceptance matches MTP on a GPU cache (76% on
the short prompts), and the 11th layer only moves the host pool from 102 to 93 blocks per GiB. MTP costs ~580
MiB at 256k (15,125 vs 14,548 MiB) and turns 62-63 tok/s at 250k into 78.

**Prefix caching.** HiSparse supports vLLM's prefix cache, including the linear-attention checkpoints it needs
for this hybrid model (the GDN state is kept at 2,112-token block boundaries, so hits are whole blocks). The exact
ring needed one change: a request that starts after a cached prefix never writes those positions, so it could
read the previous occupant of its ring row. The plugin hooks the model runner's `RequestState.add_request` (its
rows are HiSparse's state rows): the row's recent entries are cleared, and its 4 sink entries kept only when
both requests start with the same 4 tokens, since K/V at positions 0-3 depend on nothing else; the 63 positions
before the hit are read packed until new tokens replace them. Measured (`hs_pc_*.log`):

| run | pool | first turn | follow-up turns | peak |
|---|---:|---|---|---:|
| 64k, 60k needle | 300 MiB | 39.9 s prefill, 5/5 | 59,136 of ~60,100 tokens cached, 0.64-0.77 s, 5/5 | 14,328 MiB |
| 256k, 250k needle | 540 MiB | 176.5 s prefill (busy desktop), 5/5 | 249,216 of ~250,100 cached, 1.4 s, 5/5 | 14,590 MiB |
| 256k, CPU vision tower, 1 MP image first | 540 MiB | 175.9 s, 5/5 | 249,216 cached, 0.75 s, 5/5 | 14,726 MiB |

KL with the scored request starting from a cache hit (`--prefix-caching` in `kv_kl.py`: each long probe is
warmed first; 6,336-27,456 tokens cached) is 0.01362 on the long probes, vs 0.01374 without a hit and 0.01558
without the ring. Prefill is about 4% slower with prefix caching (1,504 vs 1,563 tok/s at 60k, back to back) and
decode the same; prefix caching needs a slightly larger pool (0.47 instead of 0.43 GiB minimum at 256k; 540 MiB
used). Through the server, `256k-host` and `vision-256k-host` answered chat, tool calls and (vision) the test
image correctly; the repeated 3.5k prompt hit the cache (4.3 instead of 5.7-6.0 s).

**Two requests at once** (`--max-num-seqs 2`, 32k each, 320 MiB pool, prefix caching): two different 30k
haystacks generated together both recalled 5/5, and two 300-token decodes ran at 78.6 tok/s combined (one
stream: ~67; the EXL3 MoE kernels are per token). At 2 x 64k (`2x64k-host`: 500 MiB pool, graphs for batch sizes
1-2) two 60k haystacks recalled 5/5 each, two decodes ran at 94.5 tok/s combined, and the peak was 14,960 MiB
(`hs_meas_2x64k`); through the server the launcher's `--max-num-seqs 2` took effect and chat and tools worked.

**MTP with prefix caching** (`mtp1-128k-host`): 125k needle 5/5, both follow-ups cached (124,608 tokens), peak
15,054 MiB with a 440 MiB pool and graphs for 1-2 tokens (one sequence verifies at most 2 tokens per step, so the
default size-4 graph is never used; dropping it saved ~266 MiB at the short-prompt peak at 32k and no decode
speed: code 86.9 vs 87.1 tok/s). 512-token prefill chunks would save ~200 MiB more but cost a third of the prefill
speed (1,009 vs ~1,500 tok/s), so the profile keeps 1,024. At 256k MTP with prefix caching needs a pool of at
least 0.55 GiB (about 15.3 GiB peak with margin), too little desktop room for a profile.

Limits: one or two requests at a time; MTP with prefix caching only to 128k; HiSparse itself is marked
experimental upstream.

## Decode fusions

Decode was limited by the number of kernels, not by memory bandwidth. A token reads ~2.1 GiB of weights, so the
9070 XT's 640 GB/s would allow ~290 tok/s, and the dense EXL3 GEMVs alone already run at 490-610 GB/s. But a
graph-mode step ran 2,253 kernels, and on this card a graph node costs at least 2.37 µs even when it does almost
nothing (`bench_graph_nodes.py`): ~5 ms of a 14 ms step. Four plugin modules cut the count to 1,663 kernels per
token, and a kernel patch to 1,242 (traces `prof_graph_32k.json`, `prof_graph2_32k.json`, `prof_graph3_32k.json`,
summarised by `trace_kernels.py`):

| module | what it replaces | kernels per token |
|---|---|---:|
| `moe_decode.py` (`EXL3_MOE_DECODE`) | MoE layer at up to 8 tokens: vLLM's router (fp32 softmax + top-k), slot indexing, the fp32 bmm combine and the shared-expert gate become one routing kernel (softmax, top-k, renormalise, slot ids) and one combine kernel that also adds `sigmoid(x·g)·shared` | -10 per layer |
| `gemma_norm.py` (`EXL3_GEMMA_NORM`) | GemmaRMSNorm without residual: vLLM's C++ RMSNorm takes no fp32 weight, so the IR op ran its PyTorch fallback, ~10 kernels per call | -9 per call |
| `qsa_fused.py` (`EXL3_FUSED_QK_NORM`) | the attention layers' q/k split + norm + partial RoPE + gate copy; vLLM has a Triton kernel for it but enables it only on CUDA | ~-20 per attention layer |
| `hc_decode.py` (`EXL3_HC_DECODE`) | hyper-connection mixing at up to 8 tokens: SiLU, the up GEMM [256 -> 8192] and the gate-mix in one kernel | -2 per call, 80 calls |
| fork patch 0005 (`EXL3_GEMV_FUSED_HAD_IN`, `EXL3_MGEMV_FUSED_HAD_IN`, `EXL3_MGEMV_FUSED_HAD_OUT`) | the EXL3 GEMVs' separate Hadamard kernels: the input rotation of every single-matrix GEMV, both rotations of the expert multi-matrix GEMV | -421 |

All are on by default and each has a `=0` switch. Measurements (2026-12-08; offline: `offline_qwen4.py
--bench-decode 512`, median of 3 greedy 512-token decodes, `64k` flags; server: `bench_client.py` median):

| setup | decode before | plugin modules | + patch 0005 |
|---|---:|---:|---:|
| offline, 64k | 73.6 tok/s | 90.7 tok/s | **98.8 tok/s** |
| server `64k` | 72 tok/s | 90.9 tok/s | **99.2 tok/s** |
| server `256k-host` | 69.1 tok/s | 83.1 tok/s | **90.5 tok/s** |
| server `mtp1-64k` (acceptance length 1.70-1.72) | 80-85 tok/s | 90.8 tok/s | **95.9 tok/s** |
| server `mtp1-128k-host` (acceptance length 1.69-1.81) | 78-87 tok/s | 81.4 tok/s | **91.2 tok/s** |
| server `2x64k-host`, two 300-token requests at once (incl. prefill) | 80.2 tok/s combined | 90.9 tok/s | 90.6 tok/s |

Steps per module, offline at 64k: MoE 73.6 -> 79.6; then q/k kernel 82.4 -> 87.0 and norm 82.4 -> 89.1, both
90.7; HC up-mix 88.2 -> 90.9; patch 0005's dense input rotation 89.6 -> 91.7 and its expert rotations -> 98.8.
MTP no longer paid at this point: it verified two tokens per step by running each weight GEMV once per row, so a
step cost nearly two plain steps, and the fusions only shortened the plain step. Two-sequence steps gained little
from patch 0005 for the same reason. Patch 0006 fixed both ([below](#multi-row-verify-fork-patch-0006)).

Quality: KL against fp16 KV over the 36 probes is 0.01550 with all four (top-1 97.11%), against 0.01593 (97.04%)
before; the kernels keep the original fp16 rounding points, and the fused q/k kernel differs from the eager
chain by at most one fp16 ulp. The server's own VRAM at the smoke-test peak went down 85-220 MiB (the PyTorch
norm fallback's fp32 temporaries are gone); the profile peaks above, measured near the context limit, were not
re-measured.

Two things did not pay and are off: a kernel fusing the HC combine, norm and dense down GEMV
(`EXL3_HC_FUSE_DOWN=1`, 3 tok/s slower: each program recomputes the 8192-wide norm), and splitting the mcg
codebook hash's 32-bit multiply into 16-bit halves to avoid the quarter-rate `v_mul_lo_u32` (bitwise equal,
2 tok/s slower).

One bug on the way: CUDA graph capture runs the model on uninitialised inputs, and NaN router logits made the
routing kernel's top-k return expert id E, a pointer past the expert tables. That faulted during capture only
with MTP and HiSparse together, where the capture inputs happened to hold NaN. The kernel now treats NaN as 0 and
clamps ids (`test_moe_decode.py` covers NaN and inf rows).

**Patch 0005** (`vllm_plugin/patches/exl3-fork/0005-gemv-fused-had-in.patch`). The fork ran each decode
GEMV's Hadamard transforms as separate kernels: 180 input rotations, and 121 input plus 121 output rotations
for the expert GEMVs, per token. The fork's comment said the input transform had to stay separate "since its
output is needed grid-wide". But the input is a few KiB, so now every block rotates the whole input itself
into LDS with the same helper (so the values are bitwise those of the old kernel), syncs once and runs the
unchanged dot on the LDS copy. The barrier-free dot core reads A through buffer descriptors, which cannot
address LDS, so it got a compile-time switch to read A with plain loads. The expert GEMV's output rotation uses
the single-matrix GEMV's completion-counter pattern: the block that completes a slot's 128-column group rotates
it, with the routing weight folded into the scale. Since the input kernel also published the parameter block
that the later kernels read, block (0, 0) of the dot kernel now does that, and the dot kernel takes C and the
indices from its own arguments. Every output of `bench_gemv.py` (11 dense shapes) and `test_moe_decode.py`
(24 MoE decodes) is bitwise equal to the old build. The redundant per-block rotation costs ~1 µs on 512-block
GEMVs in eager back-to-back calls, but in graphs the saved node wins at every width (`EXL3_GEMV_FUSED_HAD_IN_MAX_TILES`
can cap it). One trap: the fork's Hadamard helpers index their scale array by `blockIdx.y`, written for 1-D
grids; the expert GEMV's grid is 2-D (y = slot), so the scale pointer is offset by `-blockIdx.y * 128`. Without
that the outputs went to NaN.

What is left (1,242 kernels, 9.55 ms of kernel time in a ~10 ms step): the 149 small fp16 GEMMs (HC down
projections and routers, `wvSplitK`, ~1 ms), the HC combine-norm (79), and the GDN layers' recurrent and conv
kernels. The weight GEMVs now take 5.7 of the 9.55 ms.

## Checkpoint upgrade (2026-12-08)

Two upstream changes landed after our download, and the served checkpoint now combines both.

**Mia-AiLab's requantization** (revision `550992c508`, 2026-12-06 19:56 UTC). The routed experts were 2/2/4 bits
(gate/up/down) in all 40 layers. Now 20 layers (mostly early) are 2/2/3 and 20 (mostly late) are 3/3/3: the same
2.667 bpw and the same bytes (52.09 GiB of tensors), and every other tensor keeps its layout. Shards 1-9 are
unchanged, so an update needs only shards 10-13. The model card reports KL to BF16 0.04855 -> 0.03877 and top-1
agreement 93.38% -> 94.26%. Our own check could not use our KL harness, whose reference is our own quant with exact
K/V (a BF16 35B model does not fit in 16 GB). Instead, `offline_qwen4.py --ppl` scores held-out text: this repo's
docs and plugin code, never model-generated text, 43,890 tokens in 23 chunks of up to 2,048. Perplexity fell
4.799 -> 4.746 (mean NLL -0.0110, bootstrap 95% CI -0.018..-0.004, 17/23 chunks better). Two runs of the old quant
differ by 0.0012, so the change is ~9x the run-to-run noise. Decode speed is unchanged (98.6-99 tok/s, plain 64k,
fast mode; see below).

**Qwen's updated MTP head** (Qwen/Qwen4-35B-A3B commit `e45bb9529f`, 2026-12-07: "Update MTP weights", main weights
unchanged). Mia-AiLab's upgrade predates it and carries the old head. turboderp's EXL3 repo re-uploaded its
branches the same day with the new head as a separate file (`mtp3.safetensors`: 3-bit experts, 7-bit attention,
`mul1` codebook, 348 MiB). [`vllm_plugin/tools/splice_mtp_head.py`](../vllm_plugin/tools/splice_mtp_head.py) builds
the served directory: it rewrites the two shards that held MTP tensors without them (all other tensors
byte-identical, checked), adds the head file and repoints the index. The plugin now takes the EXL3 codebook per
module (`Exl3Config.codebooks`), since the head is `mul1` and the model `mcg`.

To compare heads without the quantizer as a confounder, turboderp's pre-update head (inside its 2026-12-04
upload, fetched with HTTP range requests) went into the same model. `offline_qwen4.py --bench-mtp 512` (6 varied
prompts, greedy) gives:

| head | drafts | accepted at position 1 / 2 / 3 | tokens per step |
|---|---:|---|---:|
| old (turboderp) | 1 | 77% | 1.77 |
| new | 1 | 76% | 1.76 |
| old | 2 | 79%, 54% of those | 2.21 |
| new | 2 | 78%, 70% | 2.32 |
| old | 3 | 79%, 51%, 29% | 2.32 |
| new | 3 | 77%, 69%, 67% | 2.65 |

The new head is no better at the first draft; it was trained to chain ("multi-steps"), so the later drafts are.
Speed on the served checkpoint (same bench, fast mode, two interleaved rounds):

| setup | decode | tokens per step |
|---|---:|---:|
| plain | 98.7 tok/s | 1 |
| MTP, 1 draft | 99.5 tok/s | 1.78 |
| MTP, 2 drafts | 95.3 tok/s | 2.28 |
| MTP, 3 drafts | 85.2 tok/s | 2.57 |

Each extra draft cost ~0.6 of a plain step, mostly the verify step running the rowwise GEMV path per row; fork patch
0006 removed most of that ([below](#multi-row-verify-fork-patch-0006)).
All profiles were re-checked on the served checkpoint through `serve-qwen4.sh` (2026-12-08, short prompts: chat,
tool call, decode bench, an image for vision-256k-host): 256k-host 90.6 tok/s, 64k 100.0, mtp1-64k 97.3
(acceptance 1.67-1.74), mtp1-128k-host 92.9, 2x64k-host 88.8 combined. The new head is ~50 MiB larger (EXL3 fc
projections, dense hyper-connection mixes, more bits); the MTP profiles' peaks in the launcher add that to the
long-prompt measurements made with the old head. Code
and maths prompts reach 108-114 tok/s with 2 drafts, prose falls to ~82 (all before patch 0006).

**Two speed modes.** Identical decode runs come out at either ~99 or ~81-86 tok/s; within a slow run the speed
also varies by prompt. Per-kernel GPU time is the same in both (9.56 ms per token, torch profiler), and GPU clocks
are at their top levels (sclk ~3,320 MHz, mclk 1,258 MHz, sampled at 10 Hz), so the ~2 ms gap is outside the
kernels. Ruled out: SMT placement (`taskset -c 0-5`) and the watchdog's `rocm-smi` polling (now replaced by the
sysfs counter anyway). Slow runs cluster in time windows (most runs between 11:03 and 11:31 and between 11:43 and
12:00 were slow) while the GPU is idle between our jobs, which points at other load on the machine. Speed comparisons
here come from interleaved runs within one mode.

## Multi-row verify (fork patch 0006)

MTP's verify step and a two-sequence decode step run the model on 2-4 tokens at once. The plugin ran each dense
EXL3 GEMV once per token for those (the fork's multi-row GEMV of patch 0002 took only the `mul1` codebook, and
the checkpoint is `mcg`), each with its own Hadamard kernels. Patch 0006
(`vllm_plugin/patches/exl3-fork/0006-gemv-mr-fused.patch`) adds `exl3_gemv_mr_fused`: 2-8 rows, `mcg` or `mul1`,
one launch per call. Every block rotates all rows' inputs into LDS (60 KiB limit, so k = 4096 takes up to 6 rows),
reads each weight tile once for all rows, and the last block of each 128-column group applies the output rotation
for every row (completion counters, a 64 KiB int32 buffer the plugin allocates at load time, outside graph
capture). It uses the m = 1 GEMV's arithmetic and split-K decision, so every row is bitwise equal to the m = 1 path:
37/37 cases on the checkpoint's tensors (`experiments/0030-vllm-main/test_mr_fused.py`: lm_head, GDN, attention,
indexer, shared expert, MTP head, grouped gate/up; m = 2, 3, 4, 8). Per call it is 2-4x faster than one GEMV per
row (lm_head at m = 4: 2,507 -> 733 us; q_proj 95 -> 36 us). `EXL3_MR_FUSED=0` restores the previous dispatch;
an extension without the patch falls back automatically. The routed experts already had their own multi-token path.

Offline, 32k context, 6 prompts x 512 tokens, two interleaved rounds (the first in the slow mode, the second fast),
build before -> after:

| setup | slow round | fast round | tokens per step |
|---|---:|---:|---:|
| plain | 84.2 | 99.1 | 1 |
| MTP, 1 draft | 88.0 -> **126.9** | 99.7 -> **126.6** | 1.78 |
| MTP, 2 drafts | 83.6 -> **136.8** | 94.5 -> **136.0** | 2.28 |
| MTP, 3 drafts | 81.9 -> 118.6 | 84.7 -> 118.6 | 2.57 |

Draft and acceptance counts are identical before and after (1,728 drafts / 1,341 accepted at 1 draft), as bitwise
equality requires. A step costs 14.0 ms with 1 draft, 16.7 ms with 2 and 21.7 ms with 3, against 10.1 ms plain;
the jump to 3 drafts is not yet profiled. The patched runs came out the same in both rounds (126.9 and 126.6).

Server (`serve-qwen4.sh`, short prompts, same requests as the re-check above): mtp1-64k 97.3 -> 123.6 tok/s,
mtp1-128k-host 92.9 -> 115.3, 2x64k-host 88.8 -> 139.2 combined, 64k 100.0 -> 99.3 (unchanged: one-token steps do
not use it). Same outputs and acceptance; server peaks within 130 MiB of the earlier runs. Two drafts are faster
still offline (136 tok/s) but need more K/V for the draft slots than the 64k profiles leave; the MTP profiles keep
one draft for now.

## Decode issue rate and fewer launches (fork patches 0007, 0009, 0010)

After patch 0006 a plain decode step ran 1,210 kernels in 8.5 ms of GPU time (9.8 ms per token at ~101 tok/s,
64k profile trace), while the weight bytes need ~3.6 ms at 600 GB/s. Three patches, each bitwise equal to the
build before it, take it to 115.5 tok/s offline:

| setup (offline, 32k, 6 prompts x 512 tokens) | patches 0001-0006 | + 0007 | + 0009 | + 0010 |
|---|---:|---:|---:|---:|
| plain | 98.9 | 102.1 | 109.3-110.0 | **115.5** |
| MTP, 2 drafts | 137.8 | 155.4 | 155.3 | **155.3** |

Draft and acceptance counts are identical in every column (1,350 drafts, 1,016 / 707 accepted per position).
MTP gains less because its verify steps (3 tokens) take the multi-row path, which 0009 and 0010 do not change.

Server (`serve-qwen4.sh`, `bench_client.py` median, same requests as for patch 0006), before -> after:
`64k` 99.3 -> **116.2** tok/s, `256k-host` 90.5 -> **105.7**, `mtp1-64k` 123.6 -> **132.7**, `mtp1-128k-host`
115.3 -> **126.9**, `2x64k-host` 139.5 -> **150.5-151.1** combined in 4 of 6 runs (119-121 in the other two, the
first two of the new build; the old build gave 138.8-139.6 in 5 of 5). Same greedy outputs; the servers' smoke-test
peaks are between 112 MiB lower and 15 MiB higher than before.

**Patch 0007** (`0007-gemv-decode-pipeline.patch`): the EXL3 GEMVs are limited by instruction issue on gfx1201,
not by memory: decoding a weight (the codebook hash, the bitfield extraction) costs more VALU cycles than the
memory system needs to deliver its bits. The patch issues the same arithmetic faster:
- the mcg codebook hash for 8 weights at a time in 16-bit multiply-adds (`v_mad_u32_u16`, `v_mad_u16`,
  `v_bfi_b32`, all full rate) instead of the quarter-rate 32-bit multiply, as inline asm that keeps dependent
  instructions at least 4 issue slots apart: a VALU op reading the result of the op just before it runs at
  quarter rate, and the compiler inserts no `s_delay_alu` around inline asm (measured; one asm statement per
  instruction made the GEMVs 25% slower);
- bitfield windows with `v_bfe_u32` (`__builtin_amdgcn_ubfe`) instead of shift and mask;
- software-pipelined weight loads in the dot loop: the trellis words of the next group of tiles are in flight
  while the current group decodes;
- DPP lane permutes for the Hadamard butterflies;
- the expert and multi-row GEMVs' input rotations issue 4 chunks' loads before transforming any.

Per call, cache-hot: q_proj 27.8 -> 21.9 us, GDN in_proj_qkv 27.6 -> 21.8, o_proj 19 -> 16; one MoE layer (graph
replay) 57.5 -> 47 us. lm_head went 625 -> 634 us (+1.4%, not understood). Bitwise checks: the dense GEMV shapes of
`bench_gemv.py` (11), MoE layers 0 and 30 (`bench_moe.py`), the multi-row GEMV (`test_mr_fused.py`, 37).

**Patch 0009** (`0009-moe-shared-fused.patch`, `EXL3_MOE_SHARED_FUSED`): at one token a MoE layer ran 8 kernels
besides the router GEMM: shared gate/up, shared SiLU-mul (vLLM's), shared down, route, routed gate/up, routed
SiLU-mul, routed down, combine. `exl3_moe_shared_mgemv` makes the shared expert's gate and up two more slots of
the routed gate/up launch and its down a ninth slot of the routed down launch, whose blocks compute their
slot's SiLU-mul while loading the input rotation. Each slot keeps its own bit width (2/3-bit routed, 6-bit
shared), output type (fp32 routed down, fp16 shared) and activation formula (exllamav3's half2 SiLU for the
routed slots, vLLM's float SiLU rounded to half for the shared one), so every value is bitwise that of the old
sequence: 40 layers x 32 inputs, the block output and every intermediate (`test_moe_shared.py`). One layer's
graph time went 64.1 -> 46.0 us (mean of 40), four kernels fewer. A side effect: the routed gate/up launch had
512 blocks of 128 threads, and on gfx1201 a launch of 65,536 threads, or a few blocks fewer, cannot finish in
under ~16.5 us even when every block exits at once (any block size or grid shape, eager or graph; 508 or 513
blocks of 128 take ~2.7 us; longer kernels are unaffected). With the shared slots it has 576 blocks. Only
one-token steps use it; MTP verify and two-sequence steps keep the previous path. The plugin side is
`moe_decode._SharedFused`.

**Patch 0010** (`0010-gemv-groups.patch`, `EXL3_GEMV_GROUPS`): a vLLM module made of several checkpoint tensors
that share the input and bit width but not the width (GDN `in_proj_qkv` 8192 + `in_proj_z` 4096, attention
q 8192 + k 512 + v 512) ran one GEMV launch per tensor at one token, each with its own ramp-up and tail.
`exl3_gemv_groups` covers every 16-column tile of every tensor with one 1-D grid: each block rotates the input
with its tensor's scales, runs the same split-K dot and the block completing a 128-column group applies the
output rotation. Each column is bitwise that of the per-tensor GEMV (`test_gemv_groups.py`: 240 GDN and 80
attention cases). With the weights cold, per layer: GDN 46.3 -> 35.9 us (407 -> 525 GB/s), attention q/k/v
48.1 -> 28.6 us. The plugin side is a branch in `ops.exl3_linear_groups`.

Patch numbering: 0008 (a streaming multi-row GEMV and expert deduplication for multi-token steps) is still in
`patches/exl3-fork-experimental/`, rebased onto 0007; it applies before or after 0009 and 0010.

What is left in a plain step (~1,000 kernels): the dense 6-bit GEMVs run at 330-525 GB/s in the model (lm_head,
long enough to hide ramp-up and tail, at 618), the routed expert GEMVs at ~270 GB/s, and the hyper-connection
mixing (fp16 down projections and the up-mix kernel) takes ~1.8 ms.

## Fewer nodes per layer (2026-12-09: plugin fusions and patch 0011)

A decode step is still a chain of dependent graph nodes, and each costs ~2.4 µs before it does any work. A GDN
layer ran 17 kernels in an MTP-2 verify step. Four plugin changes and one fork patch remove nodes or shorten the
ones left:

| change | switch | what it does | per layer (graph replay) |
|---|---|---|---|
| `gdn_decode_fused.py` | `EXL3_GDN_DECODE_FUSE` | one Triton program per value head runs the conv1d state update, the gated delta-rule step (vLLM's packed decode kernel at one token, its fused MTP kernel in verify steps) and the gated RMSNorm | T=1 17.6 -> 12.2 µs, T=3 23.8 -> 19.7 (`in_proj_ba` included) |
| the same kernel | `EXL3_GDN_DECODE_BA` | also computes `in_proj_ba` (a plain fp16 [64, 2048] GEMV): each program dots its head's b and a rows with the layer input | T=1 12.2 -> 9.4 µs, T=3 19.7 -> 17.0 |
| `moe_decode.py` + `hc_decode.py` | `EXL3_MOE_DEFER_COMBINE` | the MoE block returns before its combine kernel; the next hyper-connection `combine_and_mix` runs the combine and `hc_combine_norm` as one kernel (any other consumer runs the combine first) | 5.9 -> 4.1 µs, bitwise |
| `w8a16_linear.w8a16_rows_kernel` | `EXL3_W8A16_ROWS` | the hyper-connection down projection [272, 8192] int8 at 1-3 rows: one weight row per program over the whole K, no Split-K workspace or completion counters | M=1 8.0 -> 6.4 µs, M=3 8.2 -> 7.6 (80 calls per step) |
| `gdn_spec_replay.py` (2026-12-12) | `EXL3_GDN_SPEC_REPLAY` | in verify steps the same kernel keeps one recurrent state per layer and replays accepted drafts from a 1 KiB-per-head ring instead of storing a state per draft ([GDN spec replay](#gdn-spec-replay-2026-12-12)) | MTP-3 +10%, DFlash2 +8% end to end; 93 / 155 fewer KV blocks |
| fork patch 0011 | | the EXL3 GEMVs that rotate their input into LDS start the first trellis group's loads before the rotation; a scheduling barrier keeps each prefetch group's loads where they are written; 2-3-bit tiles prefetch in groups of 8 | bitwise; plain +1.2% end to end |

All are on by default; each `=0` restores the old path. The GDN kernel's last-arriving program of each key head
(an atomic counter it resets) writes the shared q/k conv state, so no program waits on another. Its arithmetic
follows vLLM's kernels step for step (fp16 conv products summed in fp32, the same fp16 rounding between steps, the
spec path's per-token state stores and accepted-token offsets); conv state is bitwise, outputs differ in the last
bits from reduction order (`test_gdn_fuse.py`). The deferred combine matches `moe_combine_shared` +
`hc_combine_norm` bitwise only with explicit `tl.fma` in the original order: on the 2-D tile the compiler contracted
the multiply-adds differently (`test_moe_hc_defer.py`). Patch 0011 changes only the one-row kernels and the
multi-row dense GEMV: in the multi-token MoE kernels it measured 0.4-0.7 µs slower per launch, so they keep the
0010 code (dedup MoE bitwise and at main's speed, `bench_dedup.py`; 11 dense shapes bitwise, `bench_gemv.py`).

End to end (offline 32k, `--bench-decode 512`, interleaved rounds, each change against the build before it):

| change | plain tok/s | MTP-2 tok/s |
|---|---|---|
| GDN decode fused | 131.1 -> 133.3 | 180.9 -> 187.8 |
| + MoE combine deferred | 133.3 -> 135.5 | 187.8 -> 187.3 (acceptance 2.13 -> 2.09) |
| + HC down rows kernel | 133.5 -> 135.9 | 189.5 -> 193.0 |
| + `in_proj_ba` folded in | 135.7 -> 136.8 | 193.2 -> 191.9 tok/s, steps/s +1.2% (acceptance 2.20 -> 2.16) |
| + patch 0011 (vs 0001-0010) | 136.0 -> 137.6 | 192.9 -> 193.7 |

MTP-2 speed tracks acceptance, which moves ±0.03 between identical runs (prefill of the prompt is not bitwise
reproducible run to run); steps per second is the cleaner measure there.

Quality (`kv_kl.py`, teacher-forced KL against the fp16-KV reference, Octave `k3v4`, 17,205 positions):

| state | mean KL | top-1 |
|---|---:|---:|
| before | 0.13075 | 91.03% |
| + GDN fused, combine deferred | 0.13104 | 91.05% |
| + HC down rows kernel | 0.13235 | 91.07% |
| + `in_proj_ba` folded in | 0.13126 | 90.99% |

Per probe, the rows kernel moved KL by 0.0032 on average (23 up, 13 down), the GDN kernel by 0.0034: the size of any
last-bit perturbation. With the combine deferred, every short probe's logprobs are bitwise those without it; the
long probe's 6.9k-token prefill differs between two runs of the same configuration.

Tried and dropped: the routing kernel (`moe_route_dedup`, ~7 µs at three tokens) at 1-8 warps and as a
token-parallel top-k over a [T, 256] tile (7.8 µs): its time is not in the reductions. Still open: Octave's
`sparse_wmma` costs 29-39 µs per attention layer even at ~100 tokens of context (every split walks its unused index
slots, and exact-window rows are re-rotated per tile), ~0.3-0.4 ms per step in vLLM's kernel; an MTP step also runs
~85 eager GPU operations outside the graphs (30 metadata copies, Model Runner V2 input preparation and rejection
sampling); `hc_up_mix` (6.4-6.9 µs at one row) is at the floor for streaming its 2 MiB in one graph node.

## VRAM efficiency pass (2026-12-09: plugin hooks, FP8 indexer, and patch 0012)

On Qwen4-35B-A3B, every **64 MiB** of VRAM reclaimed equals one full routed MoE layer upgraded from `2/2/3` to `3/3/3`
bits (or additional desktop / context headroom on a 16 GB card). A full-stack VRAM reclamation pass targeted every
avoidable allocation both inside and outside PyTorch's caching allocator, with zero quality regression and a `=0` kill
switch on every hook:

| change | switch | VRAM saved | notes |
|---|---|---:|---|
| Elide unused Octave `_wtab`/`_stab` shadow tables under HiSparse (`octave.py`, `hisparse_qsa.py`) | `EXL3_HISPARSE_DROP_WTAB` | **-50 MiB** (1 seq) / **-99 MiB** (2 seq) | HiSparse uses its own logical-position exact ring; also removes 11 `window_store` launches/step |
| Slim HiSparse `_ExactRing` (`hisparse_qsa.py`) | `EXL3_HISPARSE_SLIM_RING` | **-37 MiB** | `11 × 2048` (`44.2 MiB`) -> `11 × 128` persistent (`2.84 MiB`) + 1 shared `2048`-entry prefill scratch (`4.0 MiB`) |
| Shrink EXL3 recon scratch width (`ops.py`) | `EXL3_RECON_SLICE_N=8192` | **-36 MiB** | `17408 -> 8192` columns |
| Shared graph-capture stream (`vram_opt.py`) | `EXL3_SHARED_CAPTURE_STREAM` | **-10 to -50 MiB** | avoids extra per-capture streams and duplicate hipBLASLt handles |
| Host-constructed streamed vision tower (`vision_stream.py`) | `EXL3_VISION_STREAM_HOST_INIT` | **~15–25 MiB** steady-state | eliminates the 843 MiB GPU load spike and caching-allocator segment holes |
| 64-split RDNA4 Triton top-k/top-p sampler & HiSparse int32 sort (`topk_topp_rdna4.py`) | `EXL3_ROCM_TRITON_TOPK_TOPP`, `EXL3_HISPARSE_TRITON_SORT` | **-37 to -64 MiB** non-torch | avoids loading `torch.sort` GPU code objects; `112.8 µs` at `B=3, V=248k` (faster than `torch.sort`: `0.41 s` vs `0.51 s` on sampled requests); 15/15 GPU tests pass |
| Packed FP8 QSA compressed indexer (`indexer_kv_dtype="fp8"` in `serve-qwen4.sh`) | `--attention-config` | **-52 to -64 MiB** @ 128k, **-120 to -128 MiB** @ 256k | vLLM HMA doubles indexer packing (`2,176 -> 4,352` tok/block); allows full `131,072` / `262,144` contexts in `548` / `600 MiB` GPU KV pools |
| PyTorch `hipBLASLt` prefill GEMMs (`ops.py`, `moe_ops.py`) | `EXL3_TORCH_HGEMM` | **-42 MiB** permanent non-torch | replaces `hgemm_recon`/`hgemm_batched` with `torch.mm`/`torch.bmm`, eliminating a second `rocBLAS` context (`-26 MiB`) and `DevCtx::get_ws` (`-16 MiB`); 0.0 max diff, identical prefill speed |
| Shared MoE prefill `Wbuf` (`moe_ops.py`) | `EXL3_MOE_SHARE_WBUF` | **-32 MiB** prefill peak | reuses `ops._wbuf` (32 MiB) instead of variable-sized per-step `Wbuf` allocations |
| Slim serving extension (`0012-slim-serving-vram.patch`) | `EXL3_SLIM_SERVING=1` (build-time) | **-24 MiB** permanent non-torch | omits 52 unused cooperative GEMM / quantizer TUs (`70M -> 51M` `.so`, `120 -> 68` TUs) and shrinks `DevCtx` locks/workspace (`-18 MiB` fatbin + `-6 MiB` locks); keeps all `K=1..8` and codebooks |

**HiSparse HMA register-spill fix in `gdn_decode_fused.py`:** Under HiSparse HMA, Mamba page padding (+2.26%) made
`conv_state.stride(0)` and `ssm.stride(0)` non-multiples of 16 elements, causing Triton to drop `tt.divisibility = 16`,
scalarize `128 × 128` fp32 `ssm` loads, and spill **976 B/thread** (`vgpr_count = 256`). Under `serve-qwen4.sh`'s
`HSA_SCRATCH_SINGLE_LIMIT=33554432`, that triggered dynamic scratch alloc/free across all 30 GDN layers every decode
step (`167.8 -> 104.2 tok/s`, `+35 MiB` VRAM). Passing alignment-divided strides (`cs_s0 // cs_align`,
`ssm_s0 // ssm_align`) and multiplying by `CS_ALIGN`/`SSM_ALIGN` (`tl.int64`) inside the kernel eliminated the spill
completely (`976 -> 0 B/thread`, `256 -> 224` VGPRs), raising `vision-mtp2-*` median served decode from `166.5–167.6`
to **`180.2–180.6 tok/s`** (`212 tok/s` code). Also zeroed padded rows (`if n_act < num_tokens: core[n_act:].zero_()`)
and fixed `plugin.py`'s false-positive `0 spare blocks` warning on HiSparse HMA.

**FP8 QSA indexer KL check (`kv_kl.py --indexer-kv-dtype fp8`, `kl_score_hs_fp8idx.log`):** Across 7 long probes
(`11k–28k` tokens, 3,359 scored positions) with HiSparse + Octave `k3v4` + slim exact ring, mean KL was **`0.05977`**
(top-1 **`93.54%`**), an average per-probe delta of **`+0.0005`** against fp16 indexer (3 probes lower, 4 higher by
`0.001–0.003`, within run-to-run prefill noise), with `proc_fdinfo_vram_peak_mib = 13,456 MiB` and only `75 MiB`
caching-allocator overhead (`12,813` allocated / `12,888` reserved).

**End-to-end server verification (`serve-qwen4.sh` unmodified via `run_profile.sh`, `IMAGE=1 BENCH=1`, 128k / 258k
needle + 2 cached follow-ups + 640×480 image + sampled top-k/top-p + `bench_client.py`):**

| profile | before -> after context | KV pool | before -> after `fdinfo` peak | server peak | before -> after served decode | needle + follow-ups | log |
|---|---:|---:|---:|---:|---|---|---|
| `vision-mtp2-128k-host` | 130,048 -> **131,072** (`1.22×`) | 600 -> **548 MiB** | 14,543 -> **14,176 MiB** (**-367 MiB**) | 14,410 MiB | 166.5 -> **180.2 tok/s** (212.1 code) | 128k `5/5` (84.5 s), follow-ups 2.2 / 1.6 s | `final_vm2_128k` |
| `vision-mtp2-256k-host` *(new default)* | 259,072 -> **262,144** (`1.17×`) | 720 -> **600 MiB** | 14,759 -> **14,290 MiB** (**-469 MiB**) | 14,448 MiB | 167.6 -> **180.6 tok/s** (212.2 code) | 258k `5/5` (181.0 s), follow-ups 2.0 / 1.8 s | `final_vm2_256k` |

Because `vision-mtp2-256k-host` now peaks `253 MiB` lower in `fdinfo` (`154 MiB` lower in `server_own`) than the
previous 128k default while serving the full 262,144-token context with `1,450 MiB` of desktop headroom (`1,610 MiB`
against `fdinfo`), `serve-qwen4.sh` now defaults to `vision-mtp2-256k-host`.

## Segment MoE kernel for verify windows (2026-12-11: patch 0013)

The multi-token MoE kernel of patch 0008 (`exl3_mgemv_dedup_shared`) gave every 16-column tile its own block. Each
block re-read and re-rotated all of its rows' inputs (32 times per gate/up matrix), and the output Hadamard needed
completion counters. At `T=8` that overhead alone (~19 µs of a 49 µs gate+up) was more than the weights' DRAM time.
TensorFold (same chip) verifies 16 rows in one WMMA pass, which pointed at this kernel.

Patch 0013 adds `exl3_moe_seg_kernel` behind the same entry point:
- one block per (matrix, 128-column segment), its warps split into column groups x K slices;
- a warp rotates each 128-element input chunk once for all of its column tiles and streams the trellis words
  through a register ring;
- the block sums the K slices and rotates the outputs in LDS, with no counters;
- products use `fdot2` for 1-4 rows and gfx12 WMMA for 5-16;
- layouts are gate+up 8 warps x 8 tiles (`T <= 8`) or 8 x 4 (`T > 8`, LDS), and down 4 x 8.

`exl3_mgemv_dedup_shared_max_t` reports 16, and the plugin then sends verify windows of 9-16 tokens (concurrent
requests) to it too; the routing kernel packs 16 tokens into its 64-bit slot mask.

Per layer (graph-timed, `U` distinct experts, layer 20: routed K 2/2/3, shared K 6):

| T | U | gate+up, 0008 -> 0013 | down, 0008 -> 0013 |
|---|---:|---:|---:|
| 4 | 16 | 39.2 -> 31.7 µs | 27.9 -> 20.0 µs |
| 6 | 25 | 48.7 -> 41.2 µs | 39.7 -> 27.0 µs |
| 8 | 30 | 62.9 -> 48.2 µs | 58.1 -> 31.3 µs |
| 16 | 50 | 148.6 -> 87.4 µs (two `T=8` calls) | 128.7 -> 56.7 µs |

Layer 21 (routed K 3/3/3) gives the same picture, and `T=2..3` gains 5-25%. End to end, offline 6-prompt bench
(512 tokens, greedy). Step time = decode time / drafts, mean of 2 runs:

| config | patch 0008 kernel | patch 0013 kernel |
|---|---:|---:|
| MTP-3 | 207.1 tok/s, 12.95 ms/step | **216.3 tok/s**, 12.50 ms/step |
| DFlash2 `N=5` | 197.2 tok/s, 14.48 ms/step | **202.7 tok/s**, 13.80 ms/step |
| DFlash2 `N=7` | 169.7 tok/s, 17.53 ms/step | **182.8 tok/s**, 16.16 ms/step |
| 2 concurrent DFlash2 `N=4` (10-row windows), aggregate | 220.8 tok/s | **261.9 tok/s** |

Accuracy:
- Kernel outputs agree with patch 0008 to fp16 rounding: gate/up rms ~3-5e-5 relative, because the summation order
  differs. Down from the same input is within 1e-7, and bit-equal when every row takes the `fdot2` path.
- Acceptance stays within 1.2%.
- Greedy outputs diverge only at near ties ("stormy" vs "tempestuous") and stay coherent.

`EXL3_MOE_SEG=0` restores the patch 0008 kernel and the `T <= 8` limit.

Findings:
- gfx1201's `v_wmma_f32_16x16x16_f16` costs ~16 VALU cycles and does not overlap other VALU work (8 WMMA + 320 FMA
  take the sum of both). Regrouping the decoded tile into the B operand adds 8 selects and 4 `ds_bpermute`, so
  `fdot2` (4 VALU per row per tile) is cheaper below ~5 rows.
- The kernel is now bound by the trellis decode, not memory. Without weight loads, gate+up at `T=8` goes from 48.4 to
  46.8 µs; without the mcg decode (~41 VALU per 16x16 tile) it goes to 28.1 µs. Layouts from 4 to 8 warps and
  180-230 VGPRs were all within 10%.
- Our DFlash2 drafter (RadixArk's, the one TensorFold uses too) has block size 8, so DFlash2 alone verifies at most
  8 rows per request. TensorFold fills rows 9-16 with prompt copies: when the last 8 tokens match earlier context,
  the tokens that followed are appended, and a copy takes the whole window only if its first token equals the
  drafter's first draft. vLLM main runs one draft method per engine, so this would need a hybrid proposer in the
  plugin. Each draft slot also reserves 60 MiB of fp32 GDN state per request (30 layers x 32 heads x 128 x 128),
  ~0.5 GiB more at `N=15` than at `N=7`; vLLM's ReplaySSM, which drops those slots, does not cover GDN speculative
  decoding. At 16 GB this per-request state also limits concurrent speculative requests to small `N`.

## Prefill MoE (2026-12-12)

Prefill runs eagerly in 1,024-token chunks, and routed MoE took most of it. A torch profile of one warm 6,997-token
prefill (offline) showed 3.45 s of GPU time in 3.95 s (1,772 tok/s), 2.47 s of it routed MoE: per expert group
(up to 16 experts, ~16 groups per layer) `reconstruct_batch` wrote fp16 weights, `torch.bmm` multiplied them,
`had_r_128_batch` rotated rows, and `index_add_` (fp32 atomics, 692 ms, 20% of GPU time) combined the outputs.

Two changes, both exact and deterministic:

1. **Combine** (plugin, `EXL3_MOE_EXACT_COMBINE`, default on). Each group's weighted down output is added into an
   int64 accumulator in 2^-32 fixed point with integer atomics: ~20x faster than fp32 atomics on gfx1201 (2.28 ms
   -> ~0.1 ms for 8,192 x 2,048 updates), the exact sum of the fp32 products, so independent of order. The group
   buffers were also tightened (lazy output, per-projection gather, in-place rotations). Per layer (layers 20/21,
   random routing): 9.0 -> 6.4 ms at 1,024 tokens, transient peak 59.7 -> 52.4 MiB.
2. **Fused kernels** (patch 0014, `exl3_moe_prefill`, `EXL3_MOE_PREFILL`, default on with the extension). A whole
   layer's routed experts in two launches: `exl3_moe_route` (one block) counts, scans and scatters the assignments
   by expert on the device and lists 64-row work items (no host sync, `EXL3_MOE_DEVICE_ROUTE`); the gate/up kernel
   rotates the token rows into LDS, decodes each trellis tile in registers once for all 64 rows and multiplies with
   gfx12 WMMA, then applies the output rotations, silu and down's input rotation; the down kernel does the same and
   adds the weighted rows into the fixed-point accumulator. No fp16 weights are written. The accumulator and the
   activations (24 MiB at 1,024 tokens) live in `ops._wbuf`, the 32 MiB recon buffer reserved at load and idle
   during MoE, so a layer allocates only its output; chunks over 1,365 tokens run as sub-chunks that fit.

Per layer (layer 20, K 2/2/3, 1,024 tokens): 6.5 ms (exact combine) -> 1.40 ms; gate/up kernel 0.96 ms, down
0.49 ms, routing 12 us. Transient peak 20.2 -> 4.0 MiB (the output). At 2,048 tokens: 7.8 -> 2.8 ms, 40.4 ->
8.0 MiB. Against the fp32 reference (`test_moe_ops.py`) the fused output is as accurate as the per-token decode
path (8.18e-4 / 8.19e-4 relative at 200 tokens, 8.10e-4 / 8.09e-4 at 1,024) and more accurate than the grouped path
it replaces (8.8e-4): the down epilogue keeps the Hadamard, scale and routing weight in fp32 like the decode
kernels' routed down output, where a first version rounded to fp16 twice. It is bitwise repeatable. Held-out
perplexity (`offline_qwen4.py --ppl`, 39,882 tokens of committed repo docs and code, 2,048-token prompts): 4.1135 with
patch 0013, 4.1122 with 0014 (mean NLL -0.0003, bootstrap 95% CI -0.0018..+0.0011, 10 of 21 chunks better); per-token
differences are symmetric (53 of the 95 tokens that moved by more than 1 nat moved in 0014's favour), the signature
of expert-routing near-ties flipping, not a bias. Greedy answers can flip the same way: at 137k the default
profile once named the wrong largest code in the needle follow-up while recalling all five codes.

Kernel notes:
- The first build used 256 VGPRs and spilled to scratch: the chunk loop picked its trellis word buffer with
  `cur = (kc & 1) ? wb : wa`, and LLVM kept both buffers plus per-element selects. ROCr sizes a scratch allocation
  for every wave the device can hold and keeps it, which showed as +8 MiB fdinfo. Static buffers (the next chunk's
  words copied into the current buffer after each chunk) took gate/up to 131 VGPRs and down to 103, no scratch,
  and halved both kernels' time. Unrolling two chunks per trip did the same with twice the code (the code object
  is loaded into VRAM whole; the 18 new kernels are 360 KB).
- Gate/up row addresses are uniform per warp: buffer loads with the row offset in an SGPR instead of 64-bit
  per-lane pointers (16 VGPRs).
- The gate/up input rotation was 27% of that kernel, repeated by every column block. Two column tiles per warp
  (256 columns per block, 188 VGPRs, 8 waves/SIMD) halve the repeats: gate/up 1.30 -> 0.96 ms.
- Both kernels now decode ~550 G weights/s, near the VALU limit for decode + WMMA.

End to end (6,997-token prompt, offline, `--kv-bytes 400000000`, two interleaved rounds each):

| | prefill | fdinfo peak | peak allocated |
|---|---:|---:|---:|
| before (index_add_ combine) | 1,782 / 1,791 tok/s | 13,601 MiB | 12,860 MiB |
| exact combine | 2,199 / 2,203 tok/s | 13,504 MiB | 12,860 MiB |
| fused kernels (0014) | 4,325 / 4,327 tok/s (exact combine 2,122 / 2,130 in the same rounds) | 13,512 MiB | 12,860 MiB |

Server, `vision-mtp3-256k-host`, 137k needle (5/5 in every run): 90.2 s / 14,303 MiB fdinfo before, 76.4 s / 14,219
MiB with the exact combine, **45.8 s (2,990 tok/s) / 14,219 MiB** with the fused kernels (79.6 s / 14,219 MiB for
the exact combine in the same session).

The offline fdinfo is 9 MiB above the exact combine although peak allocated is the same: the peak is inside a GDN
layer (161.6 MiB of transients: in_proj output 24 MiB, conv1d output 16 MiB, chunked delta-rule buffers), and its
8 MiB requests got two new 20 MiB allocator segments, where before they were served from blocks the grouped MoE
path had left cached at warm-up. The server's peak is unchanged.

Small chunks: the fused path beats the per-token small-M path from ~32 rows (layer 20: equal at 32, 1.5x at 64,
3.8x at 192), so with it the batched path starts above 32 tokens (`EXL3_MOE_FUSED_M`) instead of 192
(`EXL3_MOE_LARGE_M`, still used for the expert-group path). Prompts of 33-192 tokens therefore round differently
than with patch 0013, and greedy decodes after them can take other paths: on the offline 6-prompt bench (chat
prompts of ~40-70 tokens) MTP-3 accepted 1,933 of 3,066 tokens instead of 1,936 and DFlash2 `N=5` 1,936 instead of
1,980 (overall tok/s within run-to-run noise). With `EXL3_MOE_FUSED_M=192` the accepted counts match patch 0013
exactly, which shows the decode kernels are unchanged.

Chunk size: with the fused kernels a 2,048-token chunk runs MoE as two 1,024-token sub-chunks (the accumulator and
activations would not fit the shared buffer), so larger chunks no longer save MoE time. The 2,048 / 4,096 rows
measured on 2026-12-12 with the gather combine (+28% / +46% prefill, +326 MiB at 137k) predate this; the profiles
keep 1,024.

## GDN spec replay (2026-12-12)

For speculative decoding vLLM keeps a full fp32 recurrent state per GDN layer (2 MiB) for every draft position, so
the next step can start from whichever draft the rejection sampler accepted. Each of those slots is a whole KV block
(2.125 MiB). In `vision-mtp3-256k-host` they were 93 of the 284 device blocks a 256k request needs (indexer 61,
HiSparse hot 30 + resident 6, GDN 30 x 6, PLE 6, raw keys 1); with DFlash2 `N=5`, 155 blocks. vLLM's own fix
(ReplaySSM) does not support GDN with speculative decoding and does not work with KV connectors such as HiSparse.

`gdn_spec_replay.py` (`EXL3_GDN_SPEC_REPLAY`, default on for one sequence with drafts) keeps one slot per layer:

- Slot 0 holds the state after the window's first token, as before. For each draft token the fused decode kernel
  writes what its recurrent step used (normalised k, conv output v, decay, beta: 1 KiB per value head) to a
  per-layer ring of `drafts x 32 x 260` fp32 (3 MiB in all for MTP-3, 5 MiB for `N=5`) instead of a full state.
- The state after draft j is slot 0 advanced by ring rows 0..j-1. The next window's kernel replays the accepted
  drafts (`num_accepted - 1` rows, at most 4 x 2 MiB of state reads) before its own tokens.
- With prefix caching vLLM copies a draft state twice: the pre-copy into a new block before a step and the boundary
  snapshot after it. Those run with their recurrent-state copies off (the flags ReplaySSM uses) and a materialize
  kernel writes slot 0 advanced by the same rows instead. Conv windows are vLLM's, unchanged.
- `get_mamba_num_speculative_blocks` returns 0, so the KV planner allocates no draft slots.

Exactness: the replay is the kernel's own per-token step on the same fp32 inputs. In the unit tests the window
outputs, conv windows, slot 0, the materialized columns and the snapshots are bitwise equal to the stored-state path
for 1-4 accepted tokens (`multiple_of(ptr, 16)` on the int64 table addresses was needed: without it Triton picked
another layout and reduction order, 1-ulp differences in ~5% of elements). Greedy token ids are identical to the
stored-state path on the offline 6-prompt bench (400 tokens each) for MTP-3 and DFlash2 `N=5`, and on a 3,000-token
prefix-cached decode that crossed a block boundary (pre-copy and snapshot with replayed rows), including two
resumes from the cache. Longer decodes are not reproducible even with replay off (two replay-off runs of 5,000
tokens part at token 3,153), so they cannot be compared token for token. 137k needle 5/5 with both follow-ups on
`vision-mtp3-256k-host` and `vision-dflash2-256k-host`.

| | stored states | replay |
|---|---:|---:|
| device blocks per 256k request, MTP-3 / DFlash2 `N=5` | 284 / 340 | 191 / 185 |
| `--kv-cache-memory-bytes`, MTP-3 / DFlash2 (need + 16 spare blocks) | 660,602,880 / 786,432,000 | 463,470,592 / 450,101,248 |
| offline decode, MTP-3 (6 x 400, stock checkpoint) | 203.9 tok/s | 224.4 tok/s |
| offline decode, DFlash2 `N=5` (6 x 400) | 183.2 tok/s | 198.2 tok/s |
| server fdinfo peak, `vision-mtp3-256k-host` (137k needle, stock checkpoint; replay at 195 pages) | 14,219-14,261 MiB | 14,041 MiB |

Decode is faster because a step no longer writes `drafts x 2 MiB` of state per layer.

Spare blocks keep follow-ups cached. A follow-up resumes from the GDN state at the last prompt position aligned to
the cache-hit granularity (6,528 tokens here: the fp8 indexer's block). Unless that position is also the last
2,176-token block boundary the request crossed, vLLM stores that state in a detached block that is free (cached,
refcount 0) while the request is still running, and later allocations in the same request evict it when the pool
has few free blocks. At 1.02x (3 spare blocks) a 120k prompt on `vision-mtp2-128k-host` lost it, and both
follow-ups re-read the whole prompt (37-39 s instead of 1.3-1.6 s); 13 spare blocks were enough. A 250k prompt at
1.02x on the 256k profile kept its cache only because its checkpoint fell on the last boundary. The speculative host
profiles get 16 spare blocks (34 MiB): `vision-mtp3-256k-host` with a 257,571-token prompt (detached checkpoint)
answers follow-ups in 0.9-1.0 s. Profiles with more than one
sequence (`2x64k-host`) and the plain profiles keep vLLM's behaviour. Turn it off with `EXL3_GDN_SPEC_REPLAY=0` (the
replay profiles' KV budgets are then too small for 256k).

## Open issues

- **Octave quality.** Measured as KL against fp16 KV ([Octave KV cache](#octave-kv-cache)): about 1.6x fp8's, 97.0%
  vs 97.6% top-1 agreement. A task benchmark (GSM8K and similar) is still to do. Long prompts are not
  bit-reproducible even with fp16 KV, which was not traced. Octave decode is ~8% slower than fp8 (73 vs 78-80 tok/s, a fixed
  per-step cost not yet profiled).
- **Vision.** On the GPU the tower costs 0.84 GiB, so `vision-32k` is the largest GPU-tower profile. With the tower on
  the CPU (`vision-64k`, `vision-128k`), a new 1 MP image takes ~15 s to encode. Checked on one drawn test image
  (red square, blue circle, green triangle), described correctly every time.
- **Concurrency and prefix caching.** Prefix caching runs in the host profiles without MTP
  ([above](#256k-kv-in-host-ram-hisparse)); with the cache on the GPU, and with MTP on host K/V, it is untested or
  unmeasured. Two sequences work on host K/V at 32k each, but no profile is sized for more than one. The Octave
  tables and the exact ring grow with `--max-num-seqs` (`octave.py`, `hisparse_qsa.py`).
- **torch.compile path.** vLLM main's default (torch.compile with piecewise graphs) still needs about 1 GiB more and
  was not investigated; the profiles use `VLLM_USE_BREAKABLE_CUDAGRAPH=1`.
- **Unexplained VRAM growth outside torch after `empty_cache`.** After `torch.cuda.empty_cache()` has released
  segments, every later prefill step leaves about 4 MiB more VRAM outside torch, and it is never returned. The
  cached-memory trim is off by default (`EXL3_TRIM_CACHED_MB=0`) for this reason; the cause is not known.
- **Compressed storage** (finding 5): avoid it rather than fix it.

## Standalone exllamav3 path

The single-user server on the ROCm fork's own runtime (`tools/serve.py`, from the Qwen3.8 release) also loaded this
checkpoint through an architecture alias (`tools/qwen4_moe_compat.py`). Both were removed on 2026-12-22; they are in
this repository's history up to commit `0fd75af`. Measured with the fork's generator directly (3,510-token prompt,
greedy): decode 25-28 tok/s, warm prefill about 1.7k tok/s, peak allocated 13,411 MiB with an 8k cache; MTP decoded at
18.5 tok/s with 45 of 160 draft tokens accepted. The vLLM route is about 3x faster at decode.
