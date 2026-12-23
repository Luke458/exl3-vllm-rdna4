# EXL3 models on 16 GB RDNA4 cards (vLLM)

Run capable quantized models, with long context and images, on a single **16 GB AMD RDNA4 card** such as the
**Radeon RX 9070 XT** (gfx1201), while the same card drives your desktop.

**The focus is VRAM efficiency.** The models here are EXL3 quants (about 3 bits per weight) chosen to fit in 16 GB, and
the work goes into making the rest fit beside the weights: 256k-token context, a vision tower and a speculative-decoding
drafter. You get an OpenAI-compatible vLLM server with reasoning, tool calls and image input.

## Supported models

| Model | Quant | Decode | Context | Images | VRAM peak* | Start |
|---|---|---:|---:|:---:|---:|---|
| [**Qwen4-35B-A3B**](docs/models/qwen4.md) (MoE) | [2.99 bpw](https://huggingface.co/Luke6allo/Qwen4-35B-A3B-Unbound-EXL3-16GB) | 229–295 tok/s *(12.0–12.4 ms/step)* | 256k | yes | 14,449 MiB | `./serve-qwen4.sh` |
| [**Muse Glimmer 1.5 30B**](docs/models/muse-glimmer.md) (dense) | [3.0 bpw](https://huggingface.co/Luke6allo/Muse-Glimmer-1.5-30B-Unbound-EXL3-3bpw) | 122 tok/s *(29.0 ms/step)* | 256k | yes | 14,199 MiB | `./serve-muse.sh` |

*The server's own memory in short test runs with images and a DFlash2 drafter; long prompts can add to it, and the
desktop needs the rest of the card. Decode speed is the average of four fixed prompts (code, math, prose, SQL) through the
server, the same for both models: `python3 vllm_plugin/tools/serve_bench.py` against a running server. Each model page has
the full measurements, profiles and limits.

## How the VRAM is saved

- **Weights:** EXL3 trellis quantization, with decode, multi-row verify and prefill kernels written for RDNA4.
- **KV cache:** 3–4 bit (Octave) or int4 formats. Qwen4 keeps its attention KV in host RAM; Muse can move idle
  conversations there and bring them back.
- **Drafters:** quantized to INT4 on load, so speculative decoding fits next to the model.
- **Vision:** tower weights stay in host RAM and are streamed to the GPU only while an image is encoded.
- **Working memory:** shared scratch buffers, prefill in slices and a slimmed kernel extension.

The repository holds a vLLM plugin ([`vllm_plugin/`](vllm_plugin/README.md)) with custom gfx1201 kernels on a ROCm port
of ExLlamaV3, a script that builds vLLM main for gfx1201, and one launcher per model. It ships no weights or binaries.

## Quickstart

You need Linux with the `amdgpu` driver (access to `/dev/kfd` and `/dev/dri`), a ROCm SDK at `/opt/rocm` with
`hipcc`, `rocm-cmake` and the `amdsmi` Python bindings, Git, Python 3, [uv](https://docs.astral.sh/uv/) and ~25 GB
of disk for the build. Both models also use host RAM (tested with 62 GB).

```bash
git clone https://github.com/Luke458/exl3-vllm-rdna4.git
cd exl3-vllm-rdna4

# Build vLLM main for gfx1201, the plugin and the kernel extension (~25 min; re-run after pulling)
vllm_plugin/tools/build_vllm_main.sh
```

Then download a model and start it, as described on its page: [Qwen4](docs/models/qwen4.md#quickstart) or
[Muse Glimmer](docs/models/muse-glimmer.md#quickstart). The API is at `http://127.0.0.1:8000/v1` (loopback only). Export
`VLLM_API_KEY` to require a bearer token.

## Limits

- **Hardware:** built for and tested on one RX 9070 XT 16 GB. The 32 GB Radeon AI PRO R9700 has the same gfx1201 chip but
  is untested; other GPUs are not supported.
- **Desktop apps share the card.** A heavy browser or game can push it past 16 GB; check the headroom on the model page.
- **One request at a time** in the main profiles.
- **Allocator:** never enable `expandable_segments` in `PYTORCH_CUDA_ALLOC_CONF` / `PYTORCH_HIP_ALLOC_CONF`; it
  corrupts weights on this ROCm build, and the launcher refuses it.
- Remote access needs TLS and access control in front.

## Documentation

- Model pages: [Qwen4-35B-A3B](docs/models/qwen4.md), [Muse Glimmer 1.5 30B](docs/models/muse-glimmer.md).
- [Plugin reference](vllm_plugin/README.md): modules, kernel patches and environment switches.
- [Qwen4 technical notes](docs/QWEN4.md) and [decode optimization log](docs/BANDWIDTH_OPTIMIZATION_PLAN.md).
- Qwen3.8-27B, the first model served with this plugin, is archived in
  [qwen38-27b-exl3-rdna4](https://github.com/Luke458/qwen38-27b-exl3-rdna4).

## Upstream and licensing

MIT-licensed (see [LICENSE](LICENSE)). Kernels build on [CarouselAether/rocm_exl3](https://github.com/CarouselAether/rocm_exl3) (a ROCm port of [ExLlamaV3](https://github.com/turboderp-org/exllamav3)). Plugin structure is adapted from [0xSero/exl3xpu](https://github.com/0xSero/exl3xpu); exact-row Octave and 4-bit KV attention kernels are adapted from [vLLM](https://github.com/vllm-project/vllm) (Apache-2.0). Model weights are not included; each model page links its sources. They are downloaded separately under their own licenses. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
