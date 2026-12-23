# Muse Glimmer 1.5 30B

A dense 30B model with image input, served from a 3.0 bpw EXL3 quant on a 16 GB RX 9070 XT. The largest profile runs
**256k context, images and a DFlash2 drafter together**. Launcher: `serve-muse.sh`.

## Quickstart

Clone and build first ([main README](../../README.md#quickstart)). If you built before kernel patch `0017`, rebuild: the
drafter profiles and fused MLP/attention paths are tuned for it.

```bash
# 1. Download the checkpoint (14 GB)
uvx --from huggingface_hub hf download Luke6allo/Muse-Glimmer-1.5-30B-Unbound-EXL3-3bpw \
  --local-dir ~/models/muse-glimmer-1.5-30b-unbound-exl3-3bpw

# 2. Download the drafter for the dflash profiles (5.2 GB; quantized to 1.6 GB of VRAM on load)
uvx --from huggingface_hub hf download meta-models/Muse-Glimmer-1.5-30B-assistant \
  --local-dir ~/models/muse-glimmer-1.5-30b-dflash2

# 3. Serve (vision-dflash-256k; without the drafter: vision-256k)
./serve-muse.sh
```

The model name in the API is `muse-glimmer-30b`. Reasoning, tool calls and `image_url` parts work through
`/v1/chat/completions`.

## Profiles

| Profile | Context | KV cache | Drafter | Images | Server VRAM peak |
|---|---:|---|:---:|:---:|---:|
| `128k` | 128k | fp16 | - | - | |
| `256k` | 256k | fp8 | - | - | |
| `dflash-128k` | 128k | fp8 | yes | - | 13,721 MiB |
| `dflash-256k` | 256k | int4 + RAM offload | yes | - | 14,074 MiB |
| `vision-256k` | 256k | int4 + RAM offload | - | yes | |
| **`vision-dflash-256k`** (default) | 256k | int4 + RAM offload | yes | yes | 14,199 MiB (12k prefill) / 13,898 MiB (decode) |
| `vision-dflash-128k` | 128k | int4 + RAM offload | yes | yes | ~320 MiB below the 256k one |

Peaks are the server process's own memory in test runs (2026-12-22); blank means not measured this way. With
`vision-dflash-256k`, keep the desktop under about 1.3 GiB of VRAM. Images: up to 4 per prompt, about 1 MP each.
Extra arguments go to `vllm serve`; `SPEC_N` sets the draft length and `KV_OFFLOAD_GIB` the RAM offload (8; 0 = off).

## Speed

Measured 2026-12-23 on an RX 9070 XT through the server (`vllm_plugin/tools/serve_bench.py`: four greedy prompts, 256 tokens,
median of 3), with kernel patches up to `0017` plus fused MRW activations (`EXL3_MRW_FUSE=1`) and fused SWA KV cache writes
(`EXL3_MUSE_KV_FUSE=1`):

| Profile | Average | Code | Math | Prose | SQL | Step | Tokens/step |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`vision-dflash-256k`** | **122.3 tok/s** | 115.8 | 191.4 | 83.7 | 98.4 | **29.05 ms** | 3.33 |
| `vision-256k` (no drafter) | **43.1 tok/s** | 43.2 | 43.1 | 43.1 | 43.1 | | 1 |

Over a 16-prompt diverse greedy panel (200 tokens each), `vision-dflash-256k` runs at **28.96 ms/step** (**121.7 tok/s** mean,
**114.1 tok/s** aggregate, 3.44 tokens/step), **-2.04 ms/step (-6.6%) / +7.0% aggregate tok/s** faster than patch `0016`
(30.93–31.07 ms/step, 106.4–106.9 tok/s aggregate, 3.45 tokens/step) at the same VRAM (13,898 MiB). Draft lengths from 6 to
15 are within about 2% of each other, so `SPEC_N=7` stays the default.

**What limits it:** during decode the GPU is always busy and draws 329 W of its 330 W limit, which holds the clock at 2.8 GHz
instead of 3.3. Three quarters of a step is the 3-bit weight decoding. More speed needs fewer instructions per weight, a
better drafter or a higher power limit, not more memory bandwidth.

Prefill runs at about 1,600 tok/s with the drafter loaded (19k-token prompt). A 191k-token prompt was answered in 162 s with
the hidden code recalled. A completely full 256k prompt has not been tested.

## How it fits

- **KV cache:** int4 on the 13 global layers and fp16 on the 39 sliding-window layers. Mean loss over 32k tokens is 1.633
  with fp16, 1.636 with fp8 and 1.636-1.637 with int4.
- **RAM offload:** a conversation pushed out of the GPU cache comes back from RAM instead of being read again (12k tokens:
  0.33 s instead of 7.3 s). The active conversation always stays in VRAM.
- **Embedding table** (2.5 GiB) and **vision weights** (1.3 GiB) live in host RAM; vision blocks are streamed per image.
- **Drafter:** INT4 weights and fp8 KV, with no measurable loss of accepted drafts from the fp8 KV. It scores the full
  vocabulary: limiting it to 640 of about 1,580 blocks cost 4% of the speed.
- **Prefill** rebuilds weights in a 63 MiB buffer (253 MiB before) and computes the MLP in column slices.

## Limits

- One request at a time.
- No video input.
- fp16 only on this path: the last vision block is computed at 1/64 scale because its MLP exceeds the fp16 range.

## Sources

[EXL3 quant](https://huggingface.co/Luke6allo/Muse-Glimmer-1.5-30B-Unbound-EXL3-3bpw) of
[nokeepai/Muse-Glimmer-1.5-30B-Unbound](https://huggingface.co/nokeepai/Muse-Glimmer-1.5-30B-Unbound), based on
meta-models/Muse-Glimmer-1.5-30B; drafter
[meta-models/Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant). Weights are
under their own licenses.
