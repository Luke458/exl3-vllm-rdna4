# Third-party notices

This repository contains patches to [CarouselAether/rocm_exl3](https://github.com/CarouselAether/rocm_exl3), pinned to commit `311ff5497237a37bea18cf24aa18bc0c573d1d03`. The fork is not included in this source repository; `tools/prepare_backend.py` clones it into the ignored `vendor/rocm_exl3` directory and applies the selected patch profile.

The fork is distributed under the MIT License, copyright (c) 2025 Turboderp. Its license text is retained at `vendor/rocm_exl3/LICENSE` after preparation. Its bundled `exllamav3/vendor/fla` code has a separate MIT License, copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li, retained at `vendor/rocm_exl3/exllamav3/vendor/fla/LICENSE`.

The upstream MIT notice is also included in `patches/UPSTREAM-LICENSE` because
the patch files contain upstream source context.

`vllm_plugin/patches/exl3-fork/` holds further patches to the same fork (MIT, as above), including
`0004-block-reduce-broadcast-lane0.patch`, a one-line fix to the fork's `reduction.cuh`.
`vllm_plugin/exl3rocm/qwen4.py` reimplements the fork's EXL3 reconstruction math (Hadamard transforms and
the `mcg` codebook) in torch; it does not copy fork source files.

## Models

The model weights are not included; obtain their licenses and attribution alongside the weights. This
project's MIT license does not replace model or dependency terms.

- Qwen4-35B-A3B: base model [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) by the Qwen
  team; the tested EXL3 quant is [Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB)
  (revision `7bcdef51fda6862f8fbf13c7f3f2928d0b5c5ad5`), listed under Apache-2.0.
- Muse Glimmer 1.5 30B: base model by meta-models; the tested EXL3 quant is
  [Luke6allo/Muse-Glimmer-1.5-30B-Unbound-EXL3-3bpw](https://huggingface.co/Luke6allo/Muse-Glimmer-1.5-30B-Unbound-EXL3-3bpw)
  (see `LICENSE` and `NOTICE` there); the drafter is
  [meta-models/Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant), Apache-2.0.

## 0xSero/exl3xpu (MIT)

`vllm_plugin/exl3rocm/plugin.py` adapts the vLLM quantization-plugin structure of
[0xSero/exl3xpu](https://github.com/0xSero/exl3xpu) (commit 6872a30): checkpoint-driven
EXL3 module discovery, fused-module shard handling with per-shard input scales, and the
plugin entry point. License text:

```
MIT License

Copyright (c) 2026 0xSero

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## vLLM (Apache-2.0)

`vllm_plugin/exl3rocm/muse_glimmer.py`, `muse_glimmer_reasoning.py` and `muse_glimmer_tools.py` are modified copies of vLLM's
Muse Glimmer model and parsers (copyright contributors to the vLLM project); the changes are noted in the files.

`vllm_plugin/exl3rocm/kv_int4.py` uses the cache format of vLLM 0.28.0's
`vllm/v1/attention/ops/int4_per_token_head.py` and adapts its attention kernel (`_attn_packed`, copyright
contributors to the vLLM project, licensed under the Apache License 2.0,
https://www.apache.org/licenses/LICENSE-2.0): the nibble layout, zero-point-in-scale encoding, randomized Hadamard sign vector and
the split-KV / online-softmax structure come from it. The plugin otherwise only imports vLLM at runtime and
does not redistribute it.

The vLLM main route builds [vLLM](https://github.com/vllm-project/vllm) from source at commit
`7f302bd2a97bb2d2ad904207a5729c855963070f`, cloned into the ignored `vendor/vllm-main` directory by
`vllm_plugin/tools/build_vllm_main.sh`; vLLM's source is not included in this repository. Qwen4 support in
vLLM was added by [vLLM PR #71659](https://github.com/vllm-project/vllm/pull/71659) ("Add Qwen4 MoE"). The
build script's amdsmi packaging step copies vLLM's `tools/vllm-rocm/amdsmi/pyproject.toml` from that checkout
into a temporary directory, next to the host ROCm installation's own amdsmi Python bindings (copyright AMD; their
license files are packaged with them); nothing from either is stored in this repository.
`vllm_plugin/native/requirements-lock.txt`, `constraints.txt` and `build-reqs.txt` list package versions,
partly derived from vLLM's `pyproject.toml` and `requirements/rocm.txt` (Apache-2.0). The plugin's Qwen4
modules (`exl3rocm/qwen4_ngram.py`, `exl3rocm/moe_ops.py`, `exl3rocm/qwen4.py`) only import vLLM at runtime.
