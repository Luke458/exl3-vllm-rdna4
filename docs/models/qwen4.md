# Qwen4-35B-A3B

Serve **Qwen4-35B-A3B** on one **AMD Radeon RX 9070 XT (gfx1201, 16 GB)** that also drives a desktop: an
OpenAI-compatible vLLM server with reasoning, tool calls, 1 MP images and **256k-token context**. With native
gfx1201 HIP WMMA fusions, kernel patches `0001`–`0017`, fused DFlash2 Triton KV kernels, Octave `sparse_wmma`
early-exit, and a `W4A16-g64` INT4 DFlash2 drafter, served 256k decode averages **295–304 tok/s** on `serve_bench.py`
(**252–265 tok/s** across a 16-prompt diverse panel, **12.26–12.37 ms/step**) on Unbound v2.0 (`2.99 bpw`, DFlash2 `N=6`);
baked-in MTP-3 runs at **12.00–12.05 ms/step** (**229 tok/s** `serve_bench.py` / **215–219 tok/s** 16-prompt panel)
with no extra drafter, and prefill reads a 137k-token prompt at **~3,000 tok/s**.

Launcher: `serve-qwen4.sh`. Per-kernel notes and history: [docs/QWEN4.md](../QWEN4.md).

## Benchmarks

RX 9070 XT 16 GB: kernel patches `0001`–`0017` + native gfx1201 HIP fusions (`EXL3_HC_FUSED_DU=1`,
`EXL3_MOE_ROUTER_FUSE=1`, `EXL3_DFLASH_INT4=1`) + upstream vLLM backports (`EXL3_DFLASH_KV_FUSE=1`,
`EXL3_OCTAVE_EARLY_EXIT=1`, `EXL3_DFLASH_SWA_PAGE_FIT=1`, `EXL3_GDN_PRUNE_SPILL=1`, `EXL3_UPSTREAM_FIXES=1`),
vLLM `7f302bd`, Unbound v2.0 (`2.99 bpw` Option A, `7 bpw` shared, `8 bpw` QSA indexer, `19.37 GiB` INT8 PLE
sidecar) and v1.1 (`2.92 bpw`), Octave KV cache (`octave_k3v4`). All profiles below serve the full 262,144-token
context with attention K/V in pinned host RAM and prefix caching.

**Current numbers** (2026-12-23, v2.0 checkpoint, kernel patches up to `0017`, warm PLE cache: `vllm_plugin/tools/serve_bench.py`
4 fixed greedy prompts × 256 tokens median of 3, plus a 16-prompt diverse greedy panel × 200 tokens). The tables further down
are older and used other prompts, so compare within a table only.

| Profile | Drafter | `serve_bench.py` | 16-prompt panel (mean / agg) | Step (`serve_bench` / panel) | Server VRAM |
|---|---|---:|---:|---:|---:|
| **`vision-dflash2-n6-256k-host`** | DFlash2 `N=6` INT4 | **294.5 tok/s** *(math 428 / SQL 251)* | **264.6 / 251.8 tok/s** *(+3.8% vs `0016`)* | **12.37 / 12.26 ms** *(-0.46 ms)* | 14,449 MiB |
| `vision-mtp3-256k-host` | baked-in MTP-3 | **229.2 tok/s** *(math 299 / SQL 205)* | **219.3 / 214.9 tok/s** *(+5.2% vs `0016`)* | **12.00 / 12.05 ms** *(-0.50 ms)* | 14,519 MiB |

**Served 256k decode** (measured 2026-12-22 through the HTTP server: 4 greedy 256-token prompts — code, math,
prose, SQL; `fdinfo` peak is over the 4-prompt run, budget/headroom include full 137k–256k + vision margin under
15,900 MiB):

| Profile | Checkpoint / Drafter | Avg tok/s | Code / Math / Prose / SQL | Step | 4-prompt `fdinfo` | Budget (headroom) |
|---|---|---:|---|---:|---:|---:|
| **`vision-dflash2-n6-256k-host`** *(v2.0 + incoai)* | v2.0 `2.99 bpw`, DFlash2 `N=6` INT4 | **282.2** | **248** / **387** / 179 / 316 | 13.91 ms | 14,451 MiB | 14,879 (**1,021**) |
| `vision-dflash2-n6-256k-host` *(v2.0 + RadixArk)* | v2.0 `2.99 bpw`, DFlash2 `N=6` INT4 | 246.9 | 223 / 333 / 159 / 273 | 15.77 ms | 14,451 MiB | 14,879 (**1,021**) |
| **`vision-mtp3-256k-host`** *(v2.0 baked-in MTP)* | v2.0 `2.99 bpw`, MTP-3 | **248.0** | 228 / 297 / **193** / 274 | 12.56 ms | 14,517 MiB | 14,919 (**981**) |
| `vision-dflash2-n6-256k-host` *(v1.1 + RadixArk)* | v1.1 `2.92 bpw`, DFlash2 `N=6` INT4 | 273.3 | 237 / 372 / 165 / **320** | **13.51 ms** | 14,170 MiB | 14,605 (**1,295**) |
| `vision-mtp3-256k-host` *(v1.1)* | v1.1 `2.92 bpw`, MTP-3 | 250.8 | **253** / 288 / 192 / 271 | **12.22 ms** | 14,244 MiB | 14,645 (**1,255**) |
| `vision-dflash2-256k-host` *(v1.1 pre-backports)* | v1.1 `2.92 bpw`, DFlash2 `N=5` INT4 | 247.2 *(259.0 INT8)* | 201 / 339 / 152 / 297 | 13.59 ms | **14,154 MiB** | 14,590 (**1,310**) |
| `vision-dflash2-n7-256k-host` *(v1.1 pre-backports)* | v1.1 `2.92 bpw`, DFlash2 `N=7` INT4 | 251.1 | 200 / 372 / 155 / 278 | 14.95 ms | 14,184 MiB | 14,625 (**1,275**) |

Before the native HIP HC + MoE router + `W4A16-g64` kernels and the 5 upstream backports, the same 4-prompt suite
ran at **230.4 tok/s** (`13.05 ms/step`, `14,230 MiB`) on `vision-mtp3-256k-host` and **241.6 tok/s**
(`14.63 ms/step`, `14,252 MiB`) on `vision-dflash2-256k-host` (`+8.9%` / `-0.83 ms/step` on MTP-3; `+13.1%` /
`-1.12 ms/step` and `-82 MiB` VRAM on `vision-dflash2-n6-256k-host` vs INT8 `N=5`; `+4.7%` / `-0.72 ms/step` with
`+0.0 MiB` VRAM from the 5 upstream backports alone on `N=6`). Passing `EXL3_DFLASH_INT4=0` runs DFlash2 in INT8.

**Long-context prefill & needle recall** (measured 2026-12-12, 137k-token needle prompt + prefix-cached follow-up
+ 640×480 image + sampled requests, 5/5 hidden codes recalled in every profile):

| Profile | Decoding | Images | 137k prompt | Follow-up | Long-run `fdinfo` peak | Desktop headroom |
|---|---|:---:|---:|---:|---:|---:|
| `vision-mtp3-256k-host` | MTP-3 | yes | 44.9 s | 1.3 s | 14,577 MiB | 1,255 MiB |
| `vision-dflash2-256k-host` *(INT8 baseline)* | DFlash2 `N=5` | yes | 42.9 s | 2.7 s | 14,618 MiB *(~14,518 INT4)* | 1,310 MiB *(INT4)* |
| `vision-256k-host` | plain (120.4 tok/s) | yes | 43.1 s | 2.0 s | 14,246 MiB | 1,580 MiB |
| `256k-host` | plain (124.8 tok/s) | no | 42.9 s | 2.0 s | 14,207 MiB | 1,620 MiB |

A 257k-token prompt on `vision-mtp3-256k-host` is answered in 92.7 s (5/5 codes, follow-ups 1.0 s).

**Prefill:** ~3,000–3,200 tok/s on the 137k-token prompt above (136,955 tokens in 43–45 s, answer included),
2,780 tok/s at 257k, and 4,430 tok/s on a 7k-token prompt offline, twice the speed before kernel patch `0014`.
Prompts are read in 1,024-token chunks, with overlapped multi-chunk PLE prefetch (`EXL3_PLE_LOOKAHEAD=1`).

**Offline decode**, without the HTTP server (8k context, 6 greedy prompts × 512 tokens, better of two rounds):
plain 136.9 tok/s, MTP-3 208.0 tok/s (271 on code, 278 on math), DFlash2 `N=5` 182.1 tok/s (253 on code, 312 on
math). The stock checkpoint accepts more drafts (MTP-3: 2.69 tokens per step vs 2.50 on Unbound) and was 219 tok/s
MTP-3 / 196 tok/s DFlash2 offline before GDN spec replay.

Per-kernel measurements and history are in [docs/QWEN4.md](../QWEN4.md) and
[docs/BANDWIDTH_OPTIMIZATION_PLAN.md](../BANDWIDTH_OPTIMIZATION_PLAN.md).

## Quickstart

Clone and build first ([main README](../../README.md#quickstart)); this page covers the model. You need 54 GB of disk
for the checkpoint and enough RAM for 2 GiB of pinned host KV plus a page-cached 38 GiB n-gram table (tested with 62 GB).

```bash
# 1. Download the checkpoint (54 GB; on btrfs, chattr +m the folder first)
uvx --from huggingface_hub hf download Luke6allo/Qwen4-35B-A3B-Unbound-EXL3-16GB \
  --local-dir ~/models/qwen4-35b-a3b-unbound-exl3-16gb

# 2. Serve (auto-selects vision-dflash2-n6-256k-host if DFLASH_DIR is present, else vision-mtp3-256k-host)
./serve-qwen4.sh
```

When the log prints `Application startup complete`, the API is at `http://127.0.0.1:8000/v1` with model
`qwen4-35b-a3b` (loopback only):

```bash
curl http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Write a haiku about GPUs."}],
       "max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}'
```

Leave out `chat_template_kwargs` to let the model think (returned in the message's `reasoning` field). OpenAI
`tools` come back as `tool_calls`, and `vision-*` profiles accept `image_url` parts up to 1 MP. Export
`VLLM_API_KEY` to require a bearer token. Logs go to `~/.cache/vllm-main-exl3/serve.log`.

The checkpoint is [`Luke6allo/Qwen4-35B-A3B-Unbound-EXL3-16GB`](https://huggingface.co/Luke6allo/Qwen4-35B-A3B-Unbound-EXL3-16GB):
the abliterated [Qwen4-35B-A3B-Unbound](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound) v2.0, quantized to
`2.99 bpw` Option A (`31×(3,3,3) + 9×(2,2,3)` experts, `7 bpw` shared experts, `8 bpw` QSA indexer, `6 bpw`
mixers/`lm_head`, dense vision/HCs, and baked-in `2026-12-07` MTP head). Optionally generate the `19.37 GiB` INT8
PLE sidecar (`python3 vllm_plugin/tools/quantize_ple_int8.py ~/models/qwen4-35b-a3b-unbound-exl3-16gb --verify`,
~53 s on GPU, `mean_cos=0.999979`) so `EXL3_PLE_INT8=auto` keeps the entire n-gram table warm in host RAM.

Optional downloads:
- **Stock checkpoint** ([Mia-AiLab](https://huggingface.co/Mia-AiLab), 2.67 bpw, ~470 MiB less VRAM): download it,
  splice in the updated MTP head, then serve with `MODEL_DIR=~/models/qwen4-35b-a3b-exl3-16gb ./serve-qwen4.sh`
  (or set `MODEL_DIR` in `.env.local`):

  ```bash
  uvx --from huggingface_hub hf download Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB \
    --revision 550992c508ec102309bb4e80b0c2bc3053c1a780 --local-dir ~/models/qwen4-35b-a3b-exl3-16gb-mia
  uvx --from huggingface_hub hf download turboderp/Qwen4-35B-A3B-exl3 mtp3.safetensors \
    --revision 09730264559e1fefd927d2b69dc8470a619619c7 --local-dir ~/models/qwen4-mtp-head
  python3 vllm_plugin/tools/splice_mtp_head.py ~/models/qwen4-35b-a3b-exl3-16gb-mia \
    ~/models/qwen4-mtp-head/mtp3.safetensors ~/models/qwen4-35b-a3b-exl3-16gb
  ```
- **DFlash2 drafter** for the `*dflash2*` profiles. The launcher looks in `~/models/qwen4-35b-a3b-dflash2`. On the v2.0
  checkpoint the [incoai](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) and
  [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafters are equally fast (about 300 tok/s):

  ```bash
  uvx --from huggingface_hub hf download incoai/Qwen4-35B-A3B-DFlash2 --local-dir ~/models/qwen4-35b-a3b-dflash2
  ```

  To keep several, set `DFLASH_DIR` to the one to use.

## Profiles

Run `./serve-qwen4.sh <profile>`; extra flags go to `vllm serve`. The 256k profiles above are the recommended
ones. `./serve-qwen4.sh --list` prints the rest with their VRAM budgets: GPU-only profiles with shorter contexts
(16k–160k, no host RAM), MTP-1/2/4 and DFlash2 `N=7` variants, two concurrent requests (`2x64k-host`) and an
8-bit KV cache (`fp8-48k`); [`vllm_plugin/README.md`](../../vllm_plugin/README.md) describes them.

## How it works

- **EXL3 kernels for RDNA4** ([`vllm_plugin/patches/exl3-fork/`](../../vllm_plugin/patches/exl3-fork), patches
  `0001`–`0017` on a pinned ROCm port of ExLlamaV3): trellis decode tuned to RDNA4's issue rate across 1–8 bpw (incl.
  `alignbyte` 3/6-bit, zero-shift 8-bit, and `decode_3inst_8` 7-bit shared experts), adaptive/paired WMMA multi-row
  GEMV for speculative verify windows, and DPP-swapped fused MoE kernels (`cnt >= 3` WMMA) for single tokens, verify
  windows of up to 16 tokens, and whole prefill chunks (WMMA, exact fixed-point combine).
- **Native gfx1201 HIP & Triton fusions** ([`vllm_plugin/exl3rocm/`](../../vllm_plugin/exl3rocm)): co-resident 64-WG HIP
  WMMA hyper-connection combine/norm + down + up (`EXL3_HC_FUSED_DU=1`), wave-parallel HIP WMMA MoE router +
  softmax/top-8/dedup (`EXL3_MOE_ROUTER_FUSE=1`), W4A16 group-64 asymmetric INT4 DFlash2 drafter
  (`EXL3_DFLASH_INT4=1`, `-100 MiB` VRAM vs INT8), 1-launch 5-layer DFlash2 context KV + per-layer query QK-norm/RoPE/KV-write
  (`EXL3_DFLASH_KV_FUSE=1`), Octave `sparse_wmma` empty-split early exit (`EXL3_OCTAVE_EARLY_EXIT=1`, 1.93× at short
  context), GDN prefill register-spill config prune (`EXL3_GDN_PRUNE_SPILL=1`), 4 upstream vLLM correctness backports
  (`EXL3_UPSTREAM_FIXES=1`), overlapped multi-chunk PLE prefill prefetch + optional `int8row` PLE sidecar
  (`EXL3_PLE_LOOKAHEAD=1`, `EXL3_PLE_INT8=auto`), single-launch GDN decode, deferred MoE combine, and an RDNA4
  top-k/top-p sampler.
- **256k context on 16 GB:** vLLM's Octave KV cache (3–4 bits per value) and HiSparse with attention K/V in host
  RAM, ported to AMD. An L2-scratch residency kernel replaces HiSparse's LDS tables, whose 64 KiB limit on RDNA4
  otherwise rules out MTP-3 and DFlash2 with host KV.
- **VRAM:** a vision tower streamed from host RAM, shared scratch buffers, INT8 hyper-connections, a slimmed
  kernel extension, and GDN spec replay: during speculative decoding each linear-attention layer keeps one
  recurrent state and replays the accepted drafts instead of storing a 2 MiB state per draft (93 fewer KV blocks
  per 256k request with MTP-3, 155 with DFlash2, and 8–10% faster decode).
- **Sampling:** temperature 0.90 inside `<think>` and 0.6 for answers by default (`EXL3_THINK_TEMPERATURE`,
  `EXL3_ANSWER_TEMPERATURE`).

Every optimization has an environment switch to turn it off; see [`vllm_plugin/README.md`](../../vllm_plugin/README.md).

## Limits

- **KV quality:** against FP16 KV, `octave_k3v4` scores 0.016 mean KL (97.0% top-1 agreement) and `fp8` 0.010
  (97.6%). `fp8-48k` uses the 8-bit cache.
- **INT8 hyper-connections** add 0.0015 nats of perplexity and free ~340 MiB; `EXL3_HC_UP_INT8=0
  EXL3_HC_DOWN_INT8=0` reverts them.
- **One request at a time**, except `2x64k-host`.
- **btrfs:** keep the checkpoint folder uncompressed (`chattr +m` before downloading). The n-gram table is read
  at random, and compressed extents make those reads slow.
