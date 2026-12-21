// Native gfx1201 HIP WMMA fused MoE router GEMV + wave-parallel fp32 softmax + top-8 + dedup.
//
// Replaces BOTH:
//   1. `runner.gate(x)` ([T, 2048] fp16 @ [256, 2048]^T fp16 -> eliminates M>=5 swmmacGemmSplitK cliff)
//   2. Triton `moe_route` (T=1) or `moe_route_dedup` (2 <= T <= 16)
// in ONE single launch (-40 graph nodes/step).
//
// Design (E = 256, H = 2048, TOPK = 8, 1 <= T <= 16):
//   - Phase 1: 64 WGs x 256 threads (8 waves/WG) = 16 N-tiles x 4 K-splits (512 K/WG, 4 WMMAs/wave).
//     Writes partial [T, 16] fp32 to L2-hot `part[4][16][256]`.
//   - Phase 2 (64th arriving WG only; self-resetting atomic counter):
//     Wave-parallel! Each wave `t = wave` (0..7) processes its own token completely independently
//     (32 lanes x 8 experts/lane = 256 experts) with ZERO block barriers during softmax & top-8!
//     For MODE 1 (T >= 2), one single lds_bar() hands off `s_pick[T][8]` to all 256 threads for
//     a 1-pass prefix-scan deduplication into (u_exp, u_cnt, u_slot).

#include <ATen/core/Tensor.h>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <torch/library.h>

#include <cmath>
#include <cstdint>

namespace {

using fp16x8 = _Float16 __attribute__((ext_vector_type(8)));
using floatx8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ void lds_bar() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float dpp_xor_f32(float v, int off) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const int x = __builtin_bit_cast(int, v);
    int y;
    switch (off) {
        case 16: y = __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false); break;
        case 8:  y = __builtin_amdgcn_update_dpp(x, x, 0x168, 0xf, 0xf, false); break;
        case 4:  y = __builtin_amdgcn_update_dpp(x, x, 0x164, 0xf, 0xf, false); break;
        case 2:  y = __builtin_amdgcn_update_dpp(x, x, 0x162, 0xf, 0xf, false); break;
        default: y = __builtin_amdgcn_update_dpp(x, x, 0x161, 0xf, 0xf, false); break;
    }
    return __builtin_bit_cast(float, y);
#else
    return __shfl_xor(v, off, 32);
#endif
}

__device__ __forceinline__ int dpp_xor_i32(int v, int off) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    switch (off) {
        case 16: return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
        case 8:  return __builtin_amdgcn_update_dpp(v, v, 0x168, 0xf, 0xf, false);
        case 4:  return __builtin_amdgcn_update_dpp(v, v, 0x164, 0xf, 0xf, false);
        case 2:  return __builtin_amdgcn_update_dpp(v, v, 0x162, 0xf, 0xf, false);
        default: return __builtin_amdgcn_update_dpp(v, v, 0x161, 0xf, 0xf, false);
    }
#else
    return __shfl_xor(v, off, 32);
#endif
}

__device__ __forceinline__ float wave_max_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, dpp_xor_f32(v, o));
    }
    return v;
}

__device__ __forceinline__ float wave_sum_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += dpp_xor_f32(v, o);
    }
    return v;
}

__device__ __forceinline__ int wave_min_i32(int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const int other = dpp_xor_i32(v, o);
        v = (other < v) ? other : v;
    }
    return v;
}

__device__ __forceinline__ fp16x8 nt_load_f16x8(const void* p) {
    const unsigned long long* q = reinterpret_cast<const unsigned long long*>(p);
    const unsigned long long a = __builtin_nontemporal_load(q);
    const unsigned long long b = __builtin_nontemporal_load(q + 1);
    const uint4 u = make_uint4(static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32),
                               static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
    return __builtin_bit_cast(fp16x8, u);
}

__device__ __forceinline__ floatx8 wmma_f16(fp16x8 a, fp16x8 b, floatx8 c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    return c;
#endif
}

// MODE 0: T == 1 (writes w_out [1, 8] and idx_out [16] with DOUBLE=true: [ids, ids+256])
// MODE 1: 2 <= T <= 16 (writes w_out [T, 8], u_exp [S], u_cnt [S], u_slot [S, T])
template <int MODE, int M_CAP>
__global__ __launch_bounds__(256) void moe_fused_router_route_kernel(
    const __half* __restrict__ x_ptr,
    const __half* __restrict__ w_ptr,
    float* __restrict__ part,               // [4, 16, 256] fp32 L2 scratch
    uint32_t* __restrict__ ctr,             // [1] uint32 self-resetting arrival counter
    float* __restrict__ w_out,              // [T, 8] fp32
    int64_t* __restrict__ idx_out,          // [16] int64 (MODE 0)
    int64_t* __restrict__ u_exp_out,        // [S] int64 (MODE 1)
    int32_t* __restrict__ u_cnt_out,        // [S] int32 (MODE 1)
    int32_t* __restrict__ u_slot_out,       // [S, T] int32 (MODE 1)
    int64_t stride_x,
    int T_actual) {
    constexpr int E = 256;
    constexpr int H = 2048;
    constexpr int TOPK = 8;

    __shared__ __attribute__((aligned(16))) float s_red[8][16][16];  // 8 KiB
    __shared__ int s_pick[16][TOPK];                                  // 512 B (wave-parallel top-8 -> dedup)
    __shared__ int s_i[8];
    __shared__ int s_last;

    const int wg = blockIdx.x;    // 0..63 = ks * 16 + tile
    const int tid = threadIdx.x;  // 0..255
    const int wave = tid >> 5;    // 0..7
    const int lane = tid & 31;    // 0..31
    const int row = lane & 15;    // 0..15
    const int hi = lane >> 4;     // 0..1

    // ---- Phase 1: 64-WG FP16 WMMA GEMV (16 N-tiles x 4 K-splits, 8 waves x 64 K/wave)
    {
        const int ks = wg >> 4;       // 0..3
        const int tile = wg & 15;     // 0..15
        const int k0 = ks * 512 + wave * 64;
        const int n_row = tile * 16 + row;
        const int r_cl = (row < T_actual) ? row : (T_actual - 1);

        const __half* ap = x_ptr + static_cast<int64_t>(r_cl) * stride_x + k0 + hi * 8;
        const __half* wp = w_ptr + static_cast<int64_t>(n_row) * H + k0 + hi * 8;

        fp16x8 av[4], wv[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            wv[u] = nt_load_f16x8(wp + u * 16);
            av[u] = *reinterpret_cast<const fp16x8*>(ap + u * 16);
        }
        __builtin_amdgcn_sched_barrier(0);

        floatx8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            acc = wmma_f16(av[u], wv[u], acc);
        }

#pragma unroll
        for (int e = 0; e < 8; ++e) {
            s_red[wave][hi * 8 + e][row] = acc[e];
        }
        lds_bar();

        if (wave == 0 && (M_CAP == 16 || hi == 0)) {
            const int col = tile * 16 + row;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t = hi * 8 + e;
                if (t < T_actual) {
                    const float sum =
                        ((s_red[0][t][row] + s_red[1][t][row]) + (s_red[2][t][row] + s_red[3][t][row]))
                      + ((s_red[4][t][row] + s_red[5][t][row]) + (s_red[6][t][row] + s_red[7][t][row]));
                    part[(ks * 16 + t) * E + col] = sum;
                }
            }
        }
    }

    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (tid == 0) {
        const uint32_t arrived = __hip_atomic_fetch_add(ctr, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (arrived == 63u) {
            __hip_atomic_store(ctr, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            s_last = 1;
        } else {
            s_last = 0;
        }
    }
    lds_bar();
    if (!s_last) return;

    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

    // ---- Phase 2: Wave-parallel softmax + top-8 (1 wave per token, ZERO block barriers!)
    // Each wave processes token t = wave (+ 8 if T > 8); each lane owns 8 experts e = lane + k*32.
    for (int t = wave; t < T_actual; t += 8) {
        float lg[8];
        float lm = -INFINITY;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int ek = lane + k * 32;
            const float raw = (part[(0 * 16 + t) * E + ek] + part[(1 * 16 + t) * E + ek])
                            + (part[(2 * 16 + t) * E + ek] + part[(3 * 16 + t) * E + ek]);
            lg[k] = __half2float(__float2half(raw));
            lm = (k == 0) ? lg[k] : fmaxf(lm, lg[k]);
        }
        const float mx = wave_max_f32(lm);

        float p[8];
        float ls = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            p[k] = expf(lg[k] - mx);
            ls += p[k];
        }
        const float inv_denom = 1.0f / wave_sum_f32(ls);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float v = p[k] * inv_denom;
            p[k] = (v == v) ? v : 0.0f;  // exact NaN guard
        }

        float sel[TOPK];
        int sel_id[TOPK];
#pragma unroll
        for (int j = 0; j < TOPK; ++j) {
            float lv = p[0];
#pragma unroll
            for (int k = 1; k < 8; ++k) lv = fmaxf(lv, p[k]);
            const float v = wave_max_f32(lv);

            int lc = E;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int ek = lane + k * 32;
                if (p[k] == v && ek < lc) lc = ek;
            }
            int idx = wave_min_i32(lc);
            if (idx >= E) idx = E - 1;
            sel[j] = v;
            sel_id[j] = idx;

#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (lane + k * 32 == idx) p[k] = -1.0f;
            }
        }

        if (lane == 0) {
            float ssum = 0.0f;
#pragma unroll
            for (int j = 0; j < TOPK; ++j) ssum += sel[j];
            const float inv = 1.0f / ssum;
#pragma unroll
            for (int j = 0; j < TOPK; ++j) {
                w_out[t * TOPK + j] = sel[j] * inv;
                if constexpr (MODE == 0) {
                    idx_out[j] = static_cast<int64_t>(sel_id[j]);
                    idx_out[TOPK + j] = static_cast<int64_t>(sel_id[j] + E);
                } else {
                    s_pick[t][j] = sel_id[j];
                }
            }
        }
    }

    if constexpr (MODE == 1) {
        lds_bar();
        // Each thread e = tid in 0..255 reconstructs its own slot_packed from broadcast s_pick[0..T-1][0..7]
        const int e = tid;
        uint64_t slot_packed = 0ULL;
        for (int t = 0; t < T_actual; ++t) {
#pragma unroll
            for (int j = 0; j < TOPK; ++j) {
                if (s_pick[t][j] == e) {
                    slot_packed |= (static_cast<uint64_t>(8 + j) << (4 * t));
                }
            }
        }

        const int active = (slot_packed != 0ULL) ? 1 : 0;
        int wscan = active;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int prev = __shfl_up(wscan, off, 32);
            if (lane >= off) wscan += prev;
        }
        if (lane == 31) s_i[wave] = wscan;
        lds_bar();
        int w_off = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wave) w_off += s_i[w];
        }
        const int U = ((s_i[0] + s_i[1]) + (s_i[2] + s_i[3]))
                    + ((s_i[4] + s_i[5]) + (s_i[6] + s_i[7]));
        const int u_idx = w_off + wscan - 1;

        if (active) {
            u_exp_out[u_idx] = static_cast<int64_t>(e);
            int cnt = 0;
            for (int t = 0; t < T_actual; ++t) {
                const int nib = static_cast<int>((slot_packed >> (4 * t)) & 15ULL);
                if (nib >= 8) {
                    u_slot_out[u_idx * T_actual + cnt] = t * TOPK + (nib & 7);
                    ++cnt;
                }
            }
            u_cnt_out[u_idx] = cnt;
        }

        const int S = T_actual * TOPK;
        if (tid >= U && tid < S) {
            u_cnt_out[tid] = 0;
            u_exp_out[tid] = -1;
        }
    }
}

void launch_fused_router_route(
    const at::Tensor& x,
    const at::Tensor& w_gate,
    at::Tensor& part,
    at::Tensor& ctr,
    at::Tensor& w_out,
    at::Tensor& idx_out) {
    TORCH_CHECK(x.size(0) == 1 && x.size(1) == 2048 && x.stride(1) == 1, "fused_router_route: expected x [1, 2048]");
    TORCH_CHECK(w_gate.size(0) == 256 && w_gate.size(1) == 2048 && w_gate.is_contiguous(),
                "fused_router_route: expected w_gate [256, 2048] contiguous");
    const c10::cuda::CUDAGuard guard(x.device());
    const hipStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    hipLaunchKernelGGL(
        (moe_fused_router_route_kernel<0, 8>), dim3(64), dim3(256), 0, stream,
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(w_gate.data_ptr<at::Half>()),
        part.data_ptr<float>(),
        reinterpret_cast<uint32_t*>(ctr.data_ptr<int32_t>()),
        w_out.data_ptr<float>(),
        idx_out.data_ptr<int64_t>(),
        nullptr, nullptr, nullptr,
        x.stride(0), 1);
}

void launch_fused_router_route_dedup(
    const at::Tensor& x,
    const at::Tensor& w_gate,
    at::Tensor& part,
    at::Tensor& ctr,
    at::Tensor& w_out,
    at::Tensor& u_exp,
    at::Tensor& u_cnt,
    at::Tensor& u_slot) {
    const int T = static_cast<int>(x.size(0));
    TORCH_CHECK(T >= 2 && T <= 16 && x.size(1) == 2048 && x.stride(1) == 1,
                "fused_router_route_dedup: expected x [2..16, 2048]");
    TORCH_CHECK(w_gate.size(0) == 256 && w_gate.size(1) == 2048 && w_gate.is_contiguous(),
                "fused_router_route_dedup: expected w_gate [256, 2048] contiguous");
    const c10::cuda::CUDAGuard guard(x.device());
    const hipStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const auto* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
    const auto* wp = reinterpret_cast<const __half*>(w_gate.data_ptr<at::Half>());
    auto* pp = part.data_ptr<float>();
    auto* cp = reinterpret_cast<uint32_t*>(ctr.data_ptr<int32_t>());
    auto* wop = w_out.data_ptr<float>();
    auto* uep = u_exp.data_ptr<int64_t>();
    auto* ucp = u_cnt.data_ptr<int32_t>();
    auto* usp = u_slot.data_ptr<int32_t>();
    if (T <= 8) {
        hipLaunchKernelGGL((moe_fused_router_route_kernel<1, 8>), dim3(64), dim3(256), 0, stream,
                           xp, wp, pp, cp, wop, nullptr, uep, ucp, usp, x.stride(0), T);
    } else {
        hipLaunchKernelGGL((moe_fused_router_route_kernel<1, 16>), dim3(64), dim3(256), 0, stream,
                           xp, wp, pp, cp, wop, nullptr, uep, ucp, usp, x.stride(0), T);
    }
}

}  // namespace

TORCH_LIBRARY(exl3_moe_router, m) {
    m.def("fused_route(Tensor x, Tensor w_gate, Tensor(a!) part, Tensor(b!) ctr, "
          "Tensor(c!) w_out, Tensor(d!) idx_out) -> ()");
    m.def("fused_route_dedup(Tensor x, Tensor w_gate, Tensor(a!) part, Tensor(b!) ctr, "
          "Tensor(c!) w_out, Tensor(d!) u_exp, Tensor(e!) u_cnt, Tensor(f!) u_slot) -> ()");
}

TORCH_LIBRARY_IMPL(exl3_moe_router, CUDA, m) {
    m.impl("fused_route", launch_fused_router_route);
    m.impl("fused_route_dedup", launch_fused_router_route_dedup);
}
