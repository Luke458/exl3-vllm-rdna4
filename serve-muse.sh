#!/usr/bin/env bash
# Serve Muse-Glimmer-1.5-30B (EXL3 3 bpw) with vLLM main and the exl3rocm plugin on a 16 GB gfx1201 card.
#
#   profile              context  KV cache                        drafter  images
#   128k                 128k     fp16                            -        -
#   256k                 256k     fp8                             -        -
#   dflash-128k          128k     fp8                             N=7      -
#   dflash-256k          256k     int4 + host RAM offload         N=7      -
#   vision-256k          256k     int4 + host RAM offload         -        up to 4, ~1 MP each
#   vision-dflash-256k   256k     int4 + host RAM offload         N=7      up to 4, ~1 MP each
#   vision-dflash-128k   128k     int4 + host RAM offload         N=7      up to 4, ~1 MP each (~320 MiB less VRAM)
#
# Speed: 43 tok/s plain; with the drafter 122 tok/s on serve_bench (29.0 ms/step, 114-122 tok/s on 16-prompt panel, needs kernel patch 0017), 84 on prose; prefill 1.6k tok/s.
# VRAM of the server itself: vision-dflash-256k peaks at 14,199 MiB (12k prefill; 13,898 MiB decode), so keep the desktop under ~1.4 GiB.
# NLL over 32k tokens: fp16 1.633, fp8 1.636, int4 1.637. Offload brings a conversation that left the GPU cache back
# from RAM instead of prefilling it again (12k tokens: 0.3 s instead of 7.4 s); the active conversation stays in VRAM.
#
#   ./serve-muse.sh                                 vision-dflash-256k, or vision-256k when the drafter is not downloaded
#   ./serve-muse.sh 128k --generation-config vllm   extra arguments are passed to `vllm serve`
#
# Endpoint: http://127.0.0.1:8000/v1, model "muse-glimmer-30b". Ctrl-C stops the server.
# Overrides: SPEC_N (7 drafted tokens), KV_OFFLOAD_GIB (8; 0 = off), MODEL_DIR, DFLASH_DIR (meta-models/Muse-Glimmer-1.5-30B-assistant), EXL3_EXT_DIR, VENV (see vllm_plugin/run_exl3_native.sh).
set -euo pipefail
HERE=$(dirname "$(realpath "$0")")
[ -f "$HERE/.env.muse.local" ] && source "$HERE/.env.muse.local"
MODEL_DIR=${MODEL_DIR:-$HOME/models/muse-glimmer-1.5-30b-unbound-exl3-3bpw}

DFLASH_DIR=${DFLASH_DIR:-$HOME/models/muse-glimmer-1.5-30b-dflash2}

# default: everything on, with the drafter when it is downloaded
DEFAULT_PROFILE=vision-256k; [ ! -f "$DFLASH_DIR/config.json" ] || DEFAULT_PROFILE=vision-dflash-256k
PROFILE=${1:-$DEFAULT_PROFILE}; [ $# -gt 0 ] && shift
# KV: 13 KiB/token fp16 (13 full-attention layers) plus a fixed part for the 39 sliding-window layers
SPEC=(); MNBT=2048; export EXL3_TEXT_ONLY=1
# drafter: score the full vocabulary (640 of 1,580 blocks lost 4% speed through fewer accepted drafts), all linears in int4
export EXL3_DRAFT_VOCAB_BLOCKS=${EXL3_DRAFT_VOCAB_BLOCKS:-0} EXL3_DFLASH_INT4_KEEP_FC=${EXL3_DFLASH_INT4_KEEP_FC:-0}
case "$PROFILE" in
  dflash-128k) LEN=131072; KV_BYTES=$((1152 * 1048576)); KV_DTYPE=fp8; MNBT=1024
    [ -d "$DFLASH_DIR" ] || { echo "drafter not found: $DFLASH_DIR" >&2; exit 1; }
    # a verify step is nearly flat in rows (fork patch 0015): N=6 to 15 are within ~2%
    SPEC=(--speculative-config "{\"method\":\"dflash\",\"model\":\"$DFLASH_DIR\",\"num_speculative_tokens\":${SPEC_N:-7},\"kv_cache_dtype\":\"fp8\"}") ;;
  dflash-256k|vision-dflash-128k|vision-dflash-256k|vision-256k)
    # Meta's KV scheme: 4-bit on the 13 global layers, fp16 on the sliding-window layers (int4 NLL = fp8 NLL here).
    # Idle conversations' KV is copied to host RAM (KV_OFFLOAD_GIB, 0 = off).
    KV_DTYPE=int4_per_token_head; MNBT=1024; LEN=262144; KV_BYTES=$((1280 * 1048576))
    SPEC=(--block-size 256 --kv-cache-dtype-skip-layers sliding_window)
    [ "${KV_OFFLOAD_GIB:-8}" = 0 ] || SPEC+=(--kv-offloading-size "${KV_OFFLOAD_GIB:-8}")
    if [[ $PROFILE == vision-* ]]; then
      # 1.3 GiB of vision weights stay in RAM and are streamed per image; images are capped at 1280 tokens (~1 MP)
      export EXL3_TEXT_ONLY=0 EXL3_VISION_STREAM=${EXL3_VISION_STREAM:-1}
      SPEC+=(--limit-mm-per-prompt '{"image":4,"video":{"count":0,"allow_embeds":false}}'
        --mm-processor-kwargs '{"images_kwargs":{"max_image_tokens":1280}}')
    else
      SPEC+=(--language-model-only)   # with KV offload, vLLM otherwise expects image embeddings and fails at startup
    fi
    if [[ $PROFILE == *dflash* ]]; then
      KV_BYTES=$((1168 * 1048576))   # smallest pool that holds 262,144 tokens with the drafter's window in fp8
      [ -d "$DFLASH_DIR" ] || { echo "drafter not found: $DFLASH_DIR" >&2; exit 1; }
      SPEC+=(--speculative-config "{\"method\":\"dflash\",\"model\":\"$DFLASH_DIR\",\"num_speculative_tokens\":${SPEC_N:-7},\"kv_cache_dtype\":\"fp8\"}")
    fi
    # for a busy desktop: half the context, ~320 MiB less
    [ "$PROFILE" != vision-dflash-128k ] || { LEN=131072; KV_BYTES=$((848 * 1048576)); } ;;
  128k) LEN=131072; KV_BYTES=$((2048 * 1048576)); KV_DTYPE=auto ;;
  256k) LEN=262144; KV_BYTES=$((2048 * 1048576)); KV_DTYPE=fp8 ;;
  *) echo "unknown profile: $PROFILE (128k, 256k, dflash-128k, dflash-256k, vision-256k, vision-dflash-128k, vision-dflash-256k)" >&2; exit 2 ;;
esac

export EXL3_HOST_EMBEDDING=${EXL3_HOST_EMBEDDING:-1}   # 2.5 GiB embedding table in pinned host memory
export VLLM_USE_BREAKABLE_CUDAGRAPH=${VLLM_USE_BREAKABLE_CUDAGRAPH:-1}
# cap retained ROCr scratch (~110 MiB saved on this card)
export HSA_SCRATCH_SINGLE_LIMIT=${HSA_SCRATCH_SINGLE_LIMIT:-33554432}
# 2048-token prefill chunks: +9% prefill over 1024; 4096 and 8192 are no faster and cost 0.6-1.6 GiB
exec "$HERE/vllm_plugin/run_exl3_native.sh" "$MODEL_DIR" muse-glimmer-30b \
  --max-model-len "$LEN" --kv-cache-memory-bytes "$KV_BYTES" --kv-cache-dtype "$KV_DTYPE" \
  --max-num-seqs 1 --max-num-batched-tokens "$MNBT" --enable-prefix-caching \
  --reasoning-parser muse_glimmer --tool-call-parser muse_glimmer --enable-auto-tool-choice "${SPEC[@]}" "$@"
