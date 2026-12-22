#!/usr/bin/env bash
# Serve Qwen4-35B-A3B (EXL3, Mia-AiLab 16 GB quant rev 550992c5 + Qwen's 2026-12-07 MTP head, see README step 2)
# with vLLM main and the exl3rocm plugin on a 16 GB gfx1201 card.
#
#   ./serve-qwen4.sh                  = vision-dflash2-n6-256k-host when DFLASH_DIR is present (256k, images,
#                                       W4A16-g64 INT4 DFlash2 N=6: 257 tok/s avg / 353 math / 302 SQL, -74 MiB
#                                       lower VRAM than MTP-3), else vision-mtp3-256k-host (246 tok/s, 12.47 ms/step)
#   ./serve-qwen4.sh vision-dflash2-n6-256k-host  256k + images + DFlash2 N=6 W4A16-g64 INT4 (best speed + VRAM)
#   ./serve-qwen4.sh vision-dflash2-256k-host     256k + images + DFlash2 N=5 W4A16-g64 INT4 (lowest spec VRAM)
#   ./serve-qwen4.sh vision-dflash2-n7-256k-host  256k + images + DFlash2 N=7 W4A16-g64 INT4 (372 tok/s math)
#   ./serve-qwen4.sh vision-mtp3-256k-host        256k + images + MTP-3 (no extra drafter, lowest step latency)
#   ./serve-qwen4.sh vision-mtp2-256k-host        256k + images + MTP-2 (+85 MiB extra desktop headroom)
#   ./serve-qwen4.sh vision-dflash2-128k-host     128k + images + DFlash2 N=5 W4A16-g64 INT4 (extra headroom)
#   ./serve-qwen4.sh vision-mtp2-128k-host        the same at 128k context (~114 MiB lower fdinfo peak)
#   ./serve-qwen4.sh 256k-host        256k context, text, no MTP, K/V in host RAM (~106 tok/s served, more headroom)
#   ./serve-qwen4.sh mtp3-64k         64k context, MTP-3 (~209 tok/s overall, 255 code / 269 math)    [fastest all-round]
#   ./serve-qwen4.sh mtp2-64k         64k context, MTP-2 (~208 tok/s overall, lowest step latency 11.2 ms)
#   ./serve-qwen4.sh mtp2-128k-host   128k context, text, MTP-2, K/V in host RAM, prefix caching
#   ./serve-qwen4.sh dflash2-16k      16k context, DFlash2 N=5 INT8 drafter (~199 tok/s overall, 276 code / 298 math)
#   ./serve-qwen4.sh dflash2-n7-16k   16k context, DFlash2 N=7 INT8 drafter (~174 tok/s overall, 260 code / 288 math)
#   ./serve-qwen4.sh mtp4-32k         32k context, MTP-4 (~200 tok/s overall, 3.0 tok/step)
#   ./serve-qwen4.sh mtp1-64k         64k context, MTP-1 (single draft token)
#   ./serve-qwen4.sh mtp1-128k-host   128k context, MTP-1, K/V in host RAM, prefix caching
#   ./serve-qwen4.sh 64k              64k context, text, Octave 3-4 bit KV all on GPU (~129 tok/s, most desktop headroom)
#   ./serve-qwen4.sh 128k             128k context, text, Octave KV on the GPU
#   ./serve-qwen4.sh 160k             160k context, text, Octave KV on the GPU
#   ./serve-qwen4.sh 2x64k-host       two requests at once, 64k each, K/V in host RAM, prefix caching
#   ./serve-qwen4.sh vision-256k-host 256k, vision tower on GPU (weights streamed from host RAM), host KV, prefix caching
#   ./serve-qwen4.sh vision-32k       32k context with the vision tower on the GPU (fast image encoding)
#   ./serve-qwen4.sh vision-64k       64k context, vision tower on the CPU (~15 s per new 1 MP image, +2 GiB RAM)
#   ./serve-qwen4.sh vision-128k      128k context, vision tower on the CPU
#   ./serve-qwen4.sh fp8-48k          48k context, text, fp8 KV cache (the 8-bit alternative to Octave)
#   ./serve-qwen4.sh --list           list all profiles with their measured VRAM
#   ./serve-qwen4.sh mtp3-64k --generation-config vllm   extra arguments are passed to `vllm serve`
#
# Endpoint: http://127.0.0.1:8000/v1, model "qwen4-35b-a3b". Ctrl-C stops the server.
# Overrides: MODEL_DIR (default ~/models/qwen4-35b-a3b-unbound-exl3-16gb), DFLASH_DIR (default ~/models/qwen4-35b-a3b-dflash2),
# EXL3_EXT_DIR (default ~/models/exl3ext-main), VENV (default <repo>/.venv-vllm), EXL3_LOG_FILE (default
# ~/.cache/vllm-main-exl3/serve.log; set to "" or 0 to disable), EXL3_THINK_TEMPERATURE (default 0.90; 0 to disable),
# EXL3_ANSWER_TEMPERATURE (default 0.6; "auto" for checkpoint default). Put persistent local overrides in a
# gitignored .env.local beside this script. Keep models on uncompressed storage.
set -euo pipefail
HERE=$(dirname "$(realpath "$0")")
[ -f "$HERE/.env.local" ] && source "$HERE/.env.local"

# ------------------------------------------------------------------------------------------------------------
# Profiles. One line each:
#   name | --max-model-len | --kv-cache-memory-bytes | server peak MiB | --kv-cache-dtype | EXL3_HC_EXL3 | mode
#
# All profiles default to EXL3_HC_EXL3=0: hyper-connection hc_up (per-row INT8) and hc_down (group-128 W8A16
# single-kernel Triton WMMA) free ~340 MiB combined over fp16 (~160-180 MiB smaller than EXL3_HC_EXL3=down)
# while running faster and avoiding vLLM's M>=5 swmmac_gemm cliff (+0.0015 nats PPL over 24k tokens).
#
# mode: text              = --language-model-only, EXL3_TEXT_ONLY=1, CUDA graphs for batch size 1
#       mtp1 / mtp2 / mtp3 / mtp4 = text + MTP with 1..4 draft tokens (graphs captured for [1, 1+N])
#       dflash5 / dflash7 = text + DFlash2 drafter (W4A16-g64 INT4 + draft-vocab top-k + zero-clone taps)
#       vision            = vision tower loaded on GPU (EXL3_TEXT_ONLY=0, images capped at 1 MP)
#       visioncpu         = vision tower on CPU in fp32 (EXL3_VISION_CPU=1)
#       hostN             = text + QSA main K/V in N GiB pinned host RAM (vLLM HiSparse) + prefix caching
#       mtp1hostN / mtp2hostN / mtp3hostN = MTP-1..3 + HiSparse hostN + prefix caching (exl3rocm's L2-scratch
#                           residency resolver lifts RDNA4's 64 KiB LDS cap so MTP-3 and DFlash2 N=5..7 work at 256k)
#       duohostN          = hostN with two sequences at once (--max-num-seqs 2), graphs for [1, 2]
#       visionstreamhostN = hostN with vision tower streamed from pinned host RAM (EXL3_VISION_STREAM=1)
#       visionmtp2hostN / visionmtp3hostN = visionstreamhostN + MTP-2 / MTP-3 (graphs for [1, 3] / [1, 4])
#       visiondflash{5,6,7}hostN = visionstreamhostN + DFlash2 N=5/6/7 W4A16-g64 INT4 (graphs for [1, 6/7/8])
#
# "server peak" is the launcher's VRAM budget for the profile on the Unbound checkpoint (2.92 bpw): the server's
# measured peak (fdinfo) plus ~60 MiB the driver holds outside it. Host profiles measured 2026-12-12 (patches
# 0001-0014, GDN spec replay) over the standard requests, a 640x480 image, sampled requests and a long needle:
#   vision-mtp3-256k-host    fdinfo 14,577  137k needle 5/5 (44.9 s), follow-ups 1.2-1.3 s; 257k: 92.7 s, follow-ups 1.0 s
#   vision-dflash2-256k-host fdinfo 14,618  137k needle 5/5 (42.9 s), follow-ups 2.6-2.7 s
#   vision-dflash2-128k-host fdinfo 14,495  120k needle 5/5 (37.5 s), follow-ups 1.2-1.5 s
#   vision-256k-host         fdinfo 14,246  137k needle 5/5 (43.1 s), follow-ups 2.0 s
#   256k-host                fdinfo 14,207  137k needle 5/5 (42.9 s), follow-ups 2.0 s
#   vision-mtp2-256k-host    fdinfo 14,520  137k needle 5/5 (44.9 s), follow-ups 1.3 s (measured 13 pages = 28 MiB under
#                            the listed budget; the peak includes it)
#   vision-mtp2-128k-host    fdinfo 14,345  120k needle 5/5 (39.4 s); likewise +28 MiB. At 1.02x (3 spare blocks) the
#   mtp2-128k-host           fdinfo 14,281  follow-ups lost the prefix cache; 13 spare kept it (1.3-1.6 s). Speculative
#                                           host budgets are the per-request need + 16 spare blocks (docs/QWEN4.md).
# The GPU-only profiles (no -host) were sized on the stock checkpoint before 2026-12-12 and are listed at that peak
# + 473 MiB for Unbound's heavier weights. mtp1-128k-host gave up the 31 GDN draft blocks (66 MiB) replay frees
# (1.21x at 128k) and peaked at 14,226 MiB fdinfo over the standard requests; its budget allows ~130 MiB for a long prompt. The stock checkpoint (MODEL_DIR) peaks ~470 MiB below every listed value.
# The speculative host profiles' KV budgets assume GDN spec replay (EXL3_GDN_SPEC_REPLAY, on by default), which
# keeps one recurrent-state block per GDN layer instead of 1 + drafts; with it off they cannot hold the full context.
# The headroom check allows the desktop 15,900 MiB minus the peak (card total 16,304 MiB).
PROFILES=(
  "vision-dflash2-n6-256k-host | 262144 |  463470592 | 14605 | octave_k3v4 | 0 | visiondflash6host2"
  "vision-dflash2-256k-host    | 262144 |  450101248 | 14590 | octave_k3v4 | 0 | visiondflash5host2"
  "vision-dflash2-n7-256k-host | 262144 |  476839936 | 14625 | octave_k3v4 | 0 | visiondflash7host2"
  "vision-mtp3-256k-host       | 262144 |  463470592 | 14645 | octave_k3v4 | 0 | visionmtp3host2"
  "vision-mtp2-256k-host       | 262144 |  436731904 | 14610 | octave_k3v4 | 0 | visionmtp2host2"
  "vision-dflash2-128k-host    | 131072 |  405536768 | 14460 | octave_k3v4 | 0 | visiondflash5host2"
  "vision-mtp2-128k-host       | 131072 |  369885184 | 14440 | octave_k3v4 | 0 | visionmtp2host2"
  "256k-host        | 262144 |  566231040 | 14280 | octave_k3v4 | 0 | host2"
  "mtp3-64k         |  65536 |  629145600 | 15334 | octave_k3v4 | 0 | mtp3"
  "mtp2-64k         |  65536 |  629145600 | 15333 | octave_k3v4 | 0 | mtp2"
  "mtp2-128k-host   | 131072 |  369885184 | 14375 | octave_k3v4 | 0 | mtp2host2"
  "dflash2-16k      |  16384 |  680000000 | 15018 | octave_k3v4 | 0 | dflash5"
  "dflash2-n7-16k   |  16384 |  870000000 | 15230 | octave_k3v4 | 0 | dflash7"
  "mtp4-32k         |  32768 |  680000000 | 15421 | octave_k3v4 | 0 | mtp4"
  "mtp1-64k         |  65536 |  629145600 | 15178 | octave_k3v4 | 0 | mtp1"
  "mtp1-128k-host   | 131072 |  392167424 | 14420 | octave_k3v4 | 0 | mtp1host2"
  "64k              |  65536 |  503316480 | 14743 | octave_k3v4 | 0 | text"
  "128k             | 131072 |  943718400 | 15233 | octave_k3v4 | 0 | text"
  "160k             | 163840 | 1205862400 | 15243 | octave_k3v4 | 0 | text"
  "2x64k-host       |  65536 |  524288000 | 15273 | octave_k3v4 | 0 | duohost2"
  "vision-256k-host | 262144 |  566231040 | 14320 | octave_k3v4 | 0 | visionstreamhost2"
  "vision-32k       |  32768 |  314572800 | 15123 | octave_k3v4 | 0 | vision"
  "vision-64k       |  65536 |  503316480 | 14853 | octave_k3v4 | 0 | visioncpu"
  "vision-128k      | 131072 |  943718400 | 15303 | octave_k3v4 | 0 | visioncpu"
  "fp8-48k          |  49152 |  704643072 | 14858 | fp8         | 0 | text"
)
# Default to vision-dflash2-n6-256k-host when the DFlash2 drafter is present (W4A16-g64 INT4: -74 MiB lower
# VRAM than MTP-3 and 257 tok/s avg across 256k + vision), falling back cleanly to vision-mtp3-256k-host.
DFLASH_DIR=${DFLASH_DIR:-$HOME/models/qwen4-35b-a3b-dflash2}
if [ -z "${DEFAULT_PROFILE:-}" ]; then
  if [ -f "$DFLASH_DIR/config.json" ]; then
    DEFAULT_PROFILE=vision-dflash2-n6-256k-host
  else
    DEFAULT_PROFILE=vision-mtp3-256k-host
  fi
fi
VRAM_LIMIT_MIB=15900
CAPTURE_1='{"cudagraph_capture_sizes":[1]}'
CAPTURE_12='{"cudagraph_capture_sizes":[1,2]}'
CAPTURE_13='{"cudagraph_capture_sizes":[1,3]}'
CAPTURE_14='{"cudagraph_capture_sizes":[1,4]}'
CAPTURE_15='{"cudagraph_capture_sizes":[1,5]}'
CAPTURE_16='{"cudagraph_capture_sizes":[1,6]}'
CAPTURE_17='{"cudagraph_capture_sizes":[1,7]}'
CAPTURE_18='{"cudagraph_capture_sizes":[1,8]}'
MTP_1='{"method":"mtp","num_speculative_tokens":1}'
MTP_2='{"method":"mtp","num_speculative_tokens":2}'
MTP_3='{"method":"mtp","num_speculative_tokens":3}'
MTP_4='{"method":"mtp","num_speculative_tokens":4}'
# HiSparse residency resolver: stock vLLM puts the union hash table + compacted LRU in LDS, which on 64 KiB
# RDNA4 caps Qwen4 at 3 query rows (MTP-2, ring <= 6,153) and blocks MTP-3 / DFlash2. exl3rocm's L2-scratch
# resolver (hisparse_resolver.py, EXL3_HISPARSE_L2_RESOLVER=1) moves those arrays to < 0.5 MiB L2-hot global
# scratch (LDS drops to 2.3-4.9 KiB), unlocking MTP-3 (10,880 rows) and DFlash2 N=5..7 (13,056..17,408 rows).
# indexer_kv_dtype="fp8" packs 2x compressed indexer pages per unified HMA block (4,352 tokens/block vs 2,176),
# freeing ~64 MiB at 128k / ~128 MiB at 256k at +0.0005 long-context KL and 5/5 258k needle recall.
HISPARSE_FP8='{"indexer_kv_dtype":"fp8"}'
# Aligned to the 2,176-token HMA block size (0 wasted padding rows): 3x / 5x / 6x / 7x / 8x blocks.
HISPARSE_MTP2='{"hisparse_config":{"device_buffer_size":6528},"indexer_kv_dtype":"fp8"}'
HISPARSE_MTP3='{"hisparse_config":{"device_buffer_size":10880},"indexer_kv_dtype":"fp8"}'
HISPARSE_DFLASH5='{"hisparse_config":{"device_buffer_size":13056},"indexer_kv_dtype":"fp8"}'
HISPARSE_DFLASH6='{"hisparse_config":{"device_buffer_size":15232},"indexer_kv_dtype":"fp8"}'
HISPARSE_DFLASH7='{"hisparse_config":{"device_buffer_size":17408},"indexer_kv_dtype":"fp8"}'
# Common to every profile (measured working set, experiments/0030-vllm-main):
#   one sequence; 1,024-token prefill chunks; no prefix caching except in the host modes (PREFIX_ARGS).
#   --tokenizer-mode hf: vLLM's default qwen4 tokenizer mode rejects chat requests ("requires native chat
#   encoding"); in hf mode the plugin loads the checkpoint's tokenizer.json, since the checkpoint ships no
#   tokenization_qwen4.py.
COMMON_ARGS=(
  --max-num-seqs 1 --max-num-batched-tokens 1024
  --tokenizer-mode hf
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4
)
# breakable CUDA graphs: vLLM main's default torch.compile + piecewise graphs need ~1 GiB more and do not fit
export VLLM_USE_BREAKABLE_CUDAGRAPH=${VLLM_USE_BREAKABLE_CUDAGRAPH:-1}
# the kernel library would turn on expandable segments, which corrupted weights on this ROCm build
export EXL3_EXPANDABLE_SEGMENTS=0
# ROCr reserves ~140 MiB of scratch per queue; a 32 MiB cap saves ~110 MiB at no measured speed cost
# (0 saves ~150 MiB but cut decode to 59-69 tok/s)
export HSA_SCRATCH_SINGLE_LIMIT=${HSA_SCRATCH_SINGLE_LIMIT:-33554432}
# torch gives hipBLASLt a 76 MiB workspace per stream that runs a GEMM; 4 MiB measured no prefill cost
export HIPBLASLT_WORKSPACE_SIZE=${HIPBLASLT_WORKSPACE_SIZE:-4096}
# QSA prefill scoring logits buffer (vLLM chunks rows to fit it): 32 MiB instead of 128, prefill speed unchanged
export EXL3_QSA_LOGITS_MIB=${EXL3_QSA_LOGITS_MIB:-32}
# Native gfx1201 HIP decode kernels & W4A16-g64 DFlash2 drafter (all default on; set =0 to opt out)
export EXL3_HC_UP_HIP=${EXL3_HC_UP_HIP:-1}
export EXL3_HC_FUSED_DU=${EXL3_HC_FUSED_DU:-1}
export EXL3_MOE_ROUTER_FUSE=${EXL3_MOE_ROUTER_FUSE:-1}
export EXL3_DFLASH_INT4=${EXL3_DFLASH_INT4:-1}
export EXL3_DFLASH_INT4_KEEP_FC=${EXL3_DFLASH_INT4_KEEP_FC:-1}
export EXL3_PLE_LOOKAHEAD=${EXL3_PLE_LOOKAHEAD:-1}
export EXL3_PLE_INT8=${EXL3_PLE_INT8:-auto}
SERVED_NAME=qwen4-35b-a3b
# ------------------------------------------------------------------------------------------------------------

trim() { local s=$1; s=${s#"${s%%[![:space:]]*}"}; echo "${s%"${s##*[![:space:]]}"}"; }
list_profiles() {
  printf '%-28s %8s %12s %12s %9s %10s  %-19s %s\n' profile context "KV dtype" "KV pool MiB" "peak MiB" \
    "desktop" mode EXL3_HC_EXL3
  local line name ctx kv peak dtype hc mode
  for line in "${PROFILES[@]}"; do
    IFS='|' read -r name ctx kv peak dtype hc mode <<< "$line"
    peak=$(trim "$peak")
    printf '%-28s %8s %12s %12s %9s %10s  %-19s %s\n' "$(trim "$name")" "$(trim "$ctx")" "$(trim "$dtype")" \
      "$(( $(trim "$kv") / 1048576 ))" "$peak" "<=$(( VRAM_LIMIT_MIB - peak ))" "$(trim "$mode")" "$(trim "$hc")"
  done
  echo "desktop: VRAM other apps may use (MiB) while the server is at its peak, keeping the card under ${VRAM_LIMIT_MIB} MiB"
}

PROFILE=${1:-$DEFAULT_PROFILE}
[ $# -gt 0 ] && shift
case "$PROFILE" in
  -h|--help) sed -n '2,37p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
  --list) list_profiles; exit 0 ;;
esac
CTX='' KV_BYTES='' PEAK='' KV_DTYPE='' HC='' MODE=''
for line in "${PROFILES[@]}"; do
  IFS='|' read -r name ctx kv peak dtype hc mode <<< "$line"
  if [ "$(trim "$name")" = "$PROFILE" ]; then
    CTX=$(trim "$ctx"); KV_BYTES=$(trim "$kv"); PEAK=$(trim "$peak"); KV_DTYPE=$(trim "$dtype")
    HC=$(trim "$hc"); MODE=$(trim "$mode")
  fi
done
if [ -z "$CTX" ]; then
  echo "unknown profile '$PROFILE'; profiles:" >&2; list_profiles >&2; exit 2
fi
PREFIX_ARGS=(--no-enable-prefix-caching)
case "$MODE" in
  text)   export EXL3_TEXT_ONLY=1; MODE_ARGS=(--language-model-only --compilation-config "$CAPTURE_1") ;;
  mtp1)   export EXL3_TEXT_ONLY=1; MODE_ARGS=(--language-model-only --speculative-config "$MTP_1" --compilation-config "$CAPTURE_12") ;;
  mtp2)   export EXL3_TEXT_ONLY=1; MODE_ARGS=(--language-model-only --speculative-config "$MTP_2" --compilation-config "$CAPTURE_13") ;;
  mtp3)   export EXL3_TEXT_ONLY=1; MODE_ARGS=(--language-model-only --speculative-config "$MTP_3" --compilation-config "$CAPTURE_14") ;;
  mtp4)   export EXL3_TEXT_ONLY=1; MODE_ARGS=(--language-model-only --speculative-config "$MTP_4" --compilation-config "$CAPTURE_15") ;;
  dflash5|dflash7)
    export EXL3_TEXT_ONLY=1
    SPEC_N=${MODE#dflash}
    CAP_CFG=$([ "$SPEC_N" = "5" ] && echo "$CAPTURE_16" || echo "$CAPTURE_18")
    DFLASH_CFG="{\"method\":\"dflash\",\"model\":\"$DFLASH_DIR\",\"num_speculative_tokens\":$SPEC_N,\"kv_cache_dtype\":\"auto\"}"
    MODE_ARGS=(--language-model-only --speculative-config "$DFLASH_CFG" --compilation-config "$CAP_CFG") ;;
  vision) export EXL3_TEXT_ONLY=0; MODE_ARGS=(--compilation-config "$CAPTURE_1") ;;
  visioncpu) export EXL3_TEXT_ONLY=0 EXL3_VISION_CPU=1; MODE_ARGS=(--compilation-config "$CAPTURE_1") ;;
  host[0-9]*|mtp1host[0-9]*|mtp2host[0-9]*|mtp3host[0-9]*|duohost[0-9]*|visioncpuhost[0-9]*|visionstreamhost[0-9]*|visionmtp2host[0-9]*|visionmtp3host[0-9]*|visiondflash[567]host[0-9]*)  # QSA main K/V in a pinned host pool of N GiB (HiSparse)
    HOST_GIB=${MODE##*host}
    case "$MODE" in
      mtp1*) export EXL3_TEXT_ONLY=1
        SPEC_ARGS=(--language-model-only --speculative-config "$MTP_1" --compilation-config "$CAPTURE_12"
          --attention-config "$HISPARSE_FP8")
        PREFIX_ARGS=(--enable-prefix-caching) ;;
      mtp2*) export EXL3_TEXT_ONLY=1
        SPEC_ARGS=(--language-model-only --speculative-config "$MTP_2" --compilation-config "$CAPTURE_13"
          --attention-config "$HISPARSE_MTP2")
        PREFIX_ARGS=(--enable-prefix-caching) ;;
      mtp3*) export EXL3_TEXT_ONLY=1
        SPEC_ARGS=(--language-model-only --speculative-config "$MTP_3" --compilation-config "$CAPTURE_14"
          --attention-config "$HISPARSE_MTP3")
        PREFIX_ARGS=(--enable-prefix-caching) ;;
      visionmtp2*) export EXL3_TEXT_ONLY=0 EXL3_VISION_STREAM=1
        SPEC_ARGS=(--speculative-config "$MTP_2" --compilation-config "$CAPTURE_13" --attention-config "$HISPARSE_MTP2")
        PREFIX_ARGS=(--enable-prefix-caching) ;;
      visionmtp3*) export EXL3_TEXT_ONLY=0 EXL3_VISION_STREAM=1
        SPEC_ARGS=(--speculative-config "$MTP_3" --compilation-config "$CAPTURE_14" --attention-config "$HISPARSE_MTP3")
        PREFIX_ARGS=(--enable-prefix-caching) ;;
      visiondflash5*) export EXL3_TEXT_ONLY=0 EXL3_VISION_STREAM=1
        DFLASH_CFG="{\"method\":\"dflash\",\"model\":\"$DFLASH_DIR\",\"num_speculative_tokens\":5,\"kv_cache_dtype\":\"auto\"}"
        SPEC_ARGS=(--speculative-config "$DFLASH_CFG" --compilation-config "$CAPTURE_16" --attention-config "$HISPARSE_DFLASH5")
        PREFIX_ARGS=(--enable-prefix-caching) ;;
      visiondflash6*) export EXL3_TEXT_ONLY=0 EXL3_VISION_STREAM=1
        DFLASH_CFG="{\"method\":\"dflash\",\"model\":\"$DFLASH_DIR\",\"num_speculative_tokens\":6,\"kv_cache_dtype\":\"auto\"}"
        SPEC_ARGS=(--speculative-config "$DFLASH_CFG" --compilation-config "$CAPTURE_17" --attention-config "$HISPARSE_DFLASH6")
        PREFIX_ARGS=(--enable-prefix-caching) ;;
      visiondflash7*) export EXL3_TEXT_ONLY=0 EXL3_VISION_STREAM=1
        DFLASH_CFG="{\"method\":\"dflash\",\"model\":\"$DFLASH_DIR\",\"num_speculative_tokens\":7,\"kv_cache_dtype\":\"auto\"}"
        SPEC_ARGS=(--speculative-config "$DFLASH_CFG" --compilation-config "$CAPTURE_18" --attention-config "$HISPARSE_DFLASH7")
        PREFIX_ARGS=(--enable-prefix-caching) ;;
      duo*) export EXL3_TEXT_ONLY=1
        SPEC_ARGS=(--language-model-only --max-num-seqs 2 --compilation-config "$CAPTURE_12"
          --attention-config "$HISPARSE_FP8")
        PREFIX_ARGS=(--enable-prefix-caching) ;;
      visioncpu*) export EXL3_TEXT_ONLY=0 EXL3_VISION_CPU=1
        SPEC_ARGS=(--compilation-config "$CAPTURE_1" --attention-config "$HISPARSE_FP8")
        PREFIX_ARGS=(--enable-prefix-caching) ;;
      visionstream*) export EXL3_TEXT_ONLY=0 EXL3_VISION_STREAM=1
        SPEC_ARGS=(--compilation-config "$CAPTURE_1" --attention-config "$HISPARSE_FP8")
        PREFIX_ARGS=(--enable-prefix-caching) ;;
      *) export EXL3_TEXT_ONLY=1
        SPEC_ARGS=(--language-model-only --compilation-config "$CAPTURE_1" --attention-config "$HISPARSE_FP8")
        PREFIX_ARGS=(--enable-prefix-caching) ;;
    esac
    MODE_ARGS=("${SPEC_ARGS[@]}"
      --kv-transfer-config "{\"kv_connector\":\"HiSparseConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"host_pool_gib\":$HOST_GIB}}")
    MEM_AVAIL_GIB=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo 2>/dev/null || echo 0)
    if [ "${MEM_AVAIL_GIB:-0}" -gt 0 ] && [ "$MEM_AVAIL_GIB" -lt $(( HOST_GIB + 8 )) ]; then
      echo "warning: $PROFILE pins ${HOST_GIB} GiB of host RAM plus ~6 GiB for the server; ${MEM_AVAIL_GIB} GiB available" >&2
    fi ;;
  *) echo "profile $PROFILE has an unknown mode '$MODE'" >&2; exit 2 ;;
esac
if [ -n "${EXL3_HC_EXL3:-}" ] && [ "$EXL3_HC_EXL3" != "$HC" ]; then
  echo "note: EXL3_HC_EXL3=$EXL3_HC_EXL3 from the environment replaces the profile's $HC; the peak below no longer applies"
fi
export EXL3_HC_EXL3=${EXL3_HC_EXL3:-$HC}

MODEL_DIR=${MODEL_DIR:-$HOME/models/qwen4-35b-a3b-unbound-exl3-16gb}
export EXL3_EXT_DIR=${EXL3_EXT_DIR:-$HOME/models/exl3ext-main}
VENV=${VENV:-$HERE/.venv-vllm}
export VENV

[ -f "$MODEL_DIR/config.json" ] || { echo "model not found: $MODEL_DIR (set MODEL_DIR; download command in README.md)" >&2; exit 1; }
if ! grep -q '"Qwen4MoeForConditionalGeneration"' "$MODEL_DIR/config.json"; then
  echo "warning: $MODEL_DIR is not a Qwen4MoeForConditionalGeneration checkpoint; these profiles are sized for" \
    "Luke6allo/Qwen4-35B-A3B-Unbound-EXL3-16GB" >&2
fi
if [[ $MODE == *mtp* ]] && [ ! -f "$MODEL_DIR/MTP_HEAD.txt" ]; then
  echo "note: $MODEL_DIR carries the checkpoint's original MTP head; Qwen's updated head (README step 2) accepts more drafts" >&2
fi
if [[ $MODE == *dflash* ]] && [ ! -f "$DFLASH_DIR/config.json" ]; then
  echo "DFlash2 drafter not found: $DFLASH_DIR (set DFLASH_DIR; download with: uvx --from huggingface_hub hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/qwen4-35b-a3b-dflash2)" >&2
  exit 1
fi
[ -x "$VENV/bin/vllm" ] || { echo "vLLM not found in $VENV; build it with vllm_plugin/tools/build_vllm_main.sh (or set VENV)" >&2; exit 1; }
ls "$EXL3_EXT_DIR"/exllamav3_ext*.so >/dev/null 2>&1 || {
  echo "kernel extension not found in $EXL3_EXT_DIR; build it with vllm_plugin/tools/build_vllm_main.sh" \
    "(or vllm_plugin/tools/build_ext_native.sh $EXL3_EXT_DIR), or set EXL3_EXT_DIR" >&2; exit 1; }
case "${PYTORCH_CUDA_ALLOC_CONF:-}${PYTORCH_HIP_ALLOC_CONF:-}" in
  *expandable_segments:True*|*expandable_segments:true*)
    echo "refusing to start: expandable_segments in PYTORCH_*_ALLOC_CONF corrupted weights on this ROCm build" >&2; exit 1 ;;
esac
if (exec 3<>/dev/tcp/127.0.0.1/8000) 2>/dev/null; then
  echo "something is already listening on 127.0.0.1:8000 (another server?); stop it first" >&2; exit 1
fi

LOG_FILE=${EXL3_LOG_FILE-${VLLM_LOG_FILE-${VLLM_CACHE_ROOT:-$HOME/.cache/vllm-main-exl3}/serve.log}}
unset VLLM_LOG_FILE
if [ -n "$LOG_FILE" ] && [ "$LOG_FILE" != "0" ] && [ "$LOG_FILE" != "off" ]; then
  mkdir -p "$(dirname "$LOG_FILE")"
  [ -s "$LOG_FILE" ] && mv -f "$LOG_FILE" "${LOG_FILE}.prev"
  echo "log: $LOG_FILE (previous run saved to ${LOG_FILE}.prev; set EXL3_LOG_FILE=0 to disable)"
  exec > >(tee -i "$LOG_FILE") 2>&1
fi

vram_mib() {  # prints "<used> <total>" in MiB, or nothing if rocm-smi is unavailable
  command -v rocm-smi >/dev/null || return 0
  rocm-smi --showmeminfo vram 2>/dev/null | awk '/Used Memory/ {u=$NF} /Total Memory/ {t=$NF} END {if (t) print int(u/1048576), int(t/1048576)}'
}
# Profile peaks are measured on the Unbound checkpoint (13,603 MiB of non-HC, non-PLE, non-vision weights). Denser
# EXL3 quants raise the GPU peak by the weight delta; the stock Mia-AiLab checkpoint (13,130 MiB) peaks ~470 MiB lower.
checkpoint_extra_vram_mib() {
  "$VENV/bin/python" - "$1" 2>/dev/null <<'PY' || echo 0
import glob, json, os, struct, sys
d = sys.argv[1]
sz = 0
for sf in glob.glob(os.path.join(d, "*.safetensors")):
    with open(sf, "rb") as f:
        hdr = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        if ("per_layer" in k or "ngram" in k or "ple_int8" in k or "visual." in k
                or "hc_up" in k or "hc_down" in k or "hyper" in k):
            continue
        sz += v["data_offsets"][1] - v["data_offsets"][0]
delta = int(round(sz / 1048576.0 - 13603.0))
print(delta if delta > 32 else 0)
PY
}
EXTRA_VRAM_MIB=$(checkpoint_extra_vram_mib "$MODEL_DIR")
EFF_PEAK=$(( PEAK + EXTRA_VRAM_MIB ))
read -r USED TOTAL < <(vram_mib) || true
if [ -n "${USED:-}" ] && [ -n "${TOTAL:-}" ]; then
  ALLOWED=$(( VRAM_LIMIT_MIB - EFF_PEAK ))
  EXTRA_NOTE=""
  if [ "$EXTRA_VRAM_MIB" -gt 0 ]; then
    EXTRA_NOTE=" (baseline ${PEAK} + ${EXTRA_VRAM_MIB} MiB denser weights)"
  fi
  echo "VRAM: ${USED} MiB in use by other apps now; the $PROFILE profile peaks at ~${EFF_PEAK} MiB${EXTRA_NOTE}, which leaves" \
    "${ALLOWED} MiB for them under ${VRAM_LIMIT_MIB} MiB (card total ${TOTAL} MiB)"
  if [ "$USED" -gt "$ALLOWED" ]; then
    echo "warning: too little VRAM headroom for $PROFILE; close GPU-heavy apps or use a profile with a lower peak" \
      "(./serve-qwen4.sh --list)" >&2
  fi
else
  echo "VRAM: rocm-smi not available, skipping the headroom check (the $PROFILE profile peaks at ~${EFF_PEAK} MiB)"
fi
if [ -n "${VLLM_API_KEY:-}" ]; then
  echo "note: VLLM_API_KEY is set in this shell, so the server requires it (Authorization: Bearer ...)"
fi

# Phase-aware sampling defaults: Qwen4's generation_config.json ships temperature=1.0 (which causes long-context
# reasoning stalls), so override default answer temperature to 0.6 and use EXL3_THINK_TEMPERATURE=0.90 inside
# <think> (phase_temperature.py). Respect explicit --generation-config / --override-generation-config CLI args.
USER_SET_GEN_CFG=0
for arg in "$@"; do
  case "$arg" in
    --generation-config|--generation-config=*|--override-generation-config|--override-generation-config=*)
      USER_SET_GEN_CFG=1 ;;
  esac
done
GEN_ARGS=()
if [ "$USER_SET_GEN_CFG" = "0" ]; then
  ANSWER_TEMP=${EXL3_ANSWER_TEMPERATURE-0.6}
  if [ -n "$ANSWER_TEMP" ] && [ "$ANSWER_TEMP" != "auto" ]; then
    GEN_ARGS=(--override-generation-config "{\"temperature\":$ANSWER_TEMP}")
  fi
  export EXL3_THINK_TEMPERATURE=${EXL3_THINK_TEMPERATURE:-0.90}
  echo "sampling: default answer temp ${ANSWER_TEMP:-auto}, <think> temp ${EXL3_THINK_TEMPERATURE:-0} (EXL3_THINK_TEMPERATURE=0 to disable)"
fi

echo "starting $PROFILE profile ($CTX tokens, $MODE, $KV_DTYPE KV); ~30 s with the checkpoint in the page cache, longer from a cold disk"
echo "endpoint: http://127.0.0.1:8000/v1  model: $SERVED_NAME  (ready when vLLM logs 'Application startup complete')"
exec "$HERE/vllm_plugin/run_exl3_native.sh" "$MODEL_DIR" "$SERVED_NAME" \
  "${COMMON_ARGS[@]}" "${PREFIX_ARGS[@]}" "${MODE_ARGS[@]}" "${GEN_ARGS[@]}" \
  --kv-cache-dtype "$KV_DTYPE" --max-model-len "$CTX" --kv-cache-memory-bytes "$KV_BYTES" "$@"
