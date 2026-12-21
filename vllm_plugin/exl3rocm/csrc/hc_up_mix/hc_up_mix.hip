// Native gfx1201 HIP WMMA kernels for Qwen4 hyper-connection decode mixing:
//
//   1. `exl3_hc::up_mix_int8`:
//      silu(d[:256] / 4) -> per-row INT8 up GEMM [256 -> 8192] -> sigmoid(g) * x -> 4-stream mean.
//
//   2. `exl3_hc::fused_du_int8` (64-WG co-resident single-launch HC block, 1 <= M <= 16):
//      - MODE 0 (`from_xn`):  W8A16 g128 hc_down(+inject) -> grid_bar -> silu + per-row INT8 hc_up_mix
//      - MODE 1 (`mix`):      grouped Gemma RMSNorm -> grid_bar -> hc_down(+inject) -> grid_bar -> silu + hc_up_mix
//      - MODE 2 (`combine`):  hc_combine_norm (writes res_out + L2 xnorm) -> grid_bar -> hc_down(+inject) -> grid_bar -> silu + hc_up_mix
//
// All matrix products use gfx1201 RDNA4 `v_wmma_f32_16x16x16_f16` (O(1) compute across M=1..16) with
// bit-exact IEEE-754 fp16 magic-bias int8 unpack (`XOR 0x80 + v_perm_b32(0x64) + v_pk_add_f16(-1152.0h)`),
// non-temporal 128-bit weight loads, and workgroup-local LDS barriers.

#include <ATen/core/Tensor.h>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <torch/library.h>

#include <cstdint>

namespace {

using fp16x2 = _Float16 __attribute__((ext_vector_type(2)));
using fp16x8 = _Float16 __attribute__((ext_vector_type(8)));
using floatx8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float fast_sigmoid(float x) {
    return __builtin_amdgcn_rcpf(1.0f + __expf(-x));
}

__device__ __forceinline__ float exact_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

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

__device__ __forceinline__ void grid_bar(uint32_t* bar, uint32_t nwg) {
    // Device-scope (L1<->L2) barrier for 64 co-resident WGs on 64 CUs; self-resets to 0.
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (threadIdx.x == 0) {
        if (__hip_atomic_fetch_add(bar, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == nwg - 1u) {
            __hip_atomic_store(bar, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            while (__hip_atomic_load(bar, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != 0u) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}

__device__ __forceinline__ uint4 nt_load_u4(const void* p) {
    const unsigned long long* q = reinterpret_cast<const unsigned long long*>(p);
    const unsigned long long a = __builtin_nontemporal_load(q);
    const unsigned long long b = __builtin_nontemporal_load(q + 1);
    return make_uint4(static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32),
                      static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
}

// Convert 8 signed int8 bytes packed in (u0, u1) into 8 bit-exact fp16 values using IEEE-754 fp16
// magic bias: 0x6400 | (b ^ 0x80) == fp16(1024 + (b + 128)), then subtract 1152.0h.
__device__ __forceinline__ fp16x8 unpack_i8x8_to_f16x8(uint32_t u0, uint32_t u1) {
    constexpr uint32_t BIAS_MASK = 0x80808080u;
    constexpr uint32_t EXP_HI = 0x64646464u;
    const fp16x2 NEG_BIAS = {static_cast<_Float16>(-1152.0f), static_cast<_Float16>(-1152.0f)};

    const uint32_t b0 = u0 ^ BIAS_MASK;
    const uint32_t b1 = u1 ^ BIAS_MASK;

    const fp16x2 p0 = __builtin_bit_cast(fp16x2, __builtin_amdgcn_perm(EXP_HI, b0, 0x04010400u)) + NEG_BIAS;
    const fp16x2 p1 = __builtin_bit_cast(fp16x2, __builtin_amdgcn_perm(EXP_HI, b0, 0x04030402u)) + NEG_BIAS;
    const fp16x2 p2 = __builtin_bit_cast(fp16x2, __builtin_amdgcn_perm(EXP_HI, b1, 0x04010400u)) + NEG_BIAS;
    const fp16x2 p3 = __builtin_bit_cast(fp16x2, __builtin_amdgcn_perm(EXP_HI, b1, 0x04030402u)) + NEG_BIAS;

    return fp16x8{p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], p3[0], p3[1]};
}

__device__ __forceinline__ floatx8 wmma_f16(fp16x8 a, fp16x8 b, floatx8 c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    return c;
#endif
}

union HalfVec8 {
    uint4 u4;
    __half h[8];
    fp16x8 v;
};

// ============================================================================
// Kernel 1: Standalone `up_mix_int8` (128 WGs x 4 waves = 16 cols/WG)
// ============================================================================
template <int M_CAP>
__global__ __launch_bounds__(128) void hc_up_mix_int8_wmma_kernel(
    const __half* __restrict__ d_ptr,
    const __half* __restrict__ x_ptr,
    const int8_t* __restrict__ wq_ptr,
    const __half* __restrict__ sc_ptr,
    __half* __restrict__ y_ptr,
    int64_t stride_d,
    int64_t stride_x,
    int64_t stride_y,
    int hc_dim,
    int m_actual) {
    static_assert(M_CAP == 8 || M_CAP == 16, "M_CAP must be 8 or 16");
    __shared__ __attribute__((aligned(16))) _Float16 s_lr[16][264];      // 8.25 KiB
    __shared__ __attribute__((aligned(16))) float s_up[4][M_CAP][16];    // 2 or 4 KiB

    const int tid = threadIdx.x;
    const int wg = blockIdx.x;

    for (int r = 0; r < m_actual; ++r) {
        const __half* dp = d_ptr + static_cast<int64_t>(r) * stride_d;
        const float v0 = __half2float(dp[tid]) * 0.25f;
        const float v1 = __half2float(dp[tid + 128]) * 0.25f;
        s_lr[r][tid] = static_cast<_Float16>(v0 * fast_sigmoid(v0));
        s_lr[r][tid + 128] = static_cast<_Float16>(v1 * fast_sigmoid(v1));
    }
    lds_bar();

    const int s = tid >> 5;
    const int lane = tid & 31;
    const int row = lane & 15;
    const int hi = lane >> 4;
    const int c0 = wg * 16;
    const int64_t wn = static_cast<int64_t>(s) * hc_dim + c0 + row;

    const int8_t* wp = wq_ptr + wn * 256 + hi * 16;
    uint4 cw[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        cw[p] = nt_load_u4(wp + p * 32);
    }

    const float sc = __half2float(sc_ptr[wn]);

    float xnv[8];
    if (M_CAP == 16 || hi == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = hi * 8 + e;
            const int rc = (r < m_actual) ? r : (m_actual - 1);
            xnv[e] = __half2float(x_ptr[static_cast<int64_t>(rc) * stride_x + wn]);
        }
    }
    __builtin_amdgcn_sched_barrier(0);

    const int r_cl = (row < m_actual) ? row : (m_actual - 1);
    const _Float16* lr_row = &s_lr[r_cl][hi * 16];

    floatx8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const fp16x8 a0 = *reinterpret_cast<const fp16x8*>(lr_row + p * 32);
        const fp16x8 b0 = unpack_i8x8_to_f16x8(cw[p].x, cw[p].y);
        acc = wmma_f16(a0, b0, acc);

        const fp16x8 a1 = *reinterpret_cast<const fp16x8*>(lr_row + p * 32 + 8);
        const fp16x8 b1 = unpack_i8x8_to_f16x8(cw[p].z, cw[p].w);
        acc = wmma_f16(a1, b1, acc);
    }

    if (M_CAP == 16 || hi == 0) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = hi * 8 + e;
            if (r < m_actual) {
                const float g = __half2float(__float2half(acc[e] * sc));
                s_up[s][r][row] = fast_sigmoid(g) * xnv[e];
            }
        }
    }
    lds_bar();

    const int total_out = m_actual * 16;
    for (int idx = tid; idx < total_out; idx += 128) {
        const int r = idx >> 4;
        const int cc = idx & 15;
        const float sum = (s_up[0][r][cc] + s_up[1][r][cc]) + (s_up[2][r][cc] + s_up[3][r][cc]);
        y_ptr[static_cast<int64_t>(r) * stride_y + c0 + cc] = __float2half(sum * 0.25f);
    }
}

// ============================================================================
// Kernel 2: Co-resident 64-WG fused HC Combine/Norm + W8A16 g128 Down + INT8 Up-Mix
//   Geometry: HC = 4, HC_DIM = 2048, W = 8192, R = 256, NI = 4, PSTR = 272, 1 <= M <= 16.
//   Grid: 64 WGs x 256 threads (8 waves/WG = 1 WG/CU on 64-CU gfx1201).
//   MODE: 0 = from pre-normed xn_buf, 1 = mix (norm res_in -> xnorm), 2 = combine_and_mix.
//   HAS_INJ: 1 = compute 4 block_inject rows (256..259) -> inj_out, 0 = lowrank only (256 rows).
// ============================================================================
template <int MODE, int HAS_INJ, int W_SHARED, int M_CAP>
__global__ __launch_bounds__(256) void hc_fused_du_int8_kernel(
    const __half* __restrict__ res_in,
    const __half* __restrict__ blk_in,
    const __half* __restrict__ prev_inj,
    const __half* __restrict__ nw,
    const int8_t* __restrict__ wq_dn,
    const __half* __restrict__ sc_dn_t,   // [64, n_down] fp16 group-major
    const int8_t* __restrict__ wq_up,     // [8192, 256] int8
    const __half* __restrict__ sc_up,     // [8192] fp16
    __half* __restrict__ res_out,         // [M, 8192] fp16 (used when MODE == 2)
    __half* __restrict__ xn_buf,          // [>=M, 8192] fp16 (input for MODE 0, L2 scratch for MODE 1/2)
    float* __restrict__ part,             // [4, 16, 272] fp32 L2 scratch
    uint32_t* __restrict__ bar,           // [2] uint32 self-resetting grid barriers
    __half* __restrict__ y_out,           // [M, 2048] fp16
    __half* __restrict__ inj_out,         // [M, 4] fp16 (used when HAS_INJ == 1)
    int64_t stride_res_in,
    int64_t stride_blk,
    int64_t stride_pinj,
    int64_t stride_res_out,
    int64_t stride_xn,
    int64_t stride_y,
    int64_t stride_inj_out,
    int n_down,
    int m_actual,
    float eps) {
    static_assert(M_CAP == 8 || M_CAP == 16, "M_CAP must be 8 or 16");
    constexpr int HC_DIM = 2048;
    constexpr int HC_W = 8192;
    constexpr int HC_R = 256;
    constexpr int PSTR = 272;

    __shared__ __attribute__((aligned(16))) union {
        float red[8][16][16];         // 8 KiB (Phase 2 wave reduction)
        _Float16 s_lr[16][264];       // 8.25 KiB (Phase 3 silu(d/4), +8 pad -> 0 bank conflicts)
    } sm;
    __shared__ float s_wsum[8];
    __shared__ __attribute__((aligned(16))) float s_up[4][M_CAP][32];  // 4 or 8 KiB

    const int wg = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = lane & 15;
    const int hi = lane >> 4;

    // ---- Phase 1: Combine (MODE 2) + Grouped Gemma RMSNorm (MODE 1 & 2) -> xn_buf
    // 64 WGs = 4 streams x 16 rows; 256 threads x 8 halves = 2048 elements/WG.
    if constexpr (MODE != 0) {
        const int s = wg >> 4;
        const int r = wg & 15;
        if (r < m_actual) {
            const int col8 = tid * 8;
            const int64_t w_off = (W_SHARED ? 0 : static_cast<int64_t>(s) * HC_DIM) + col8;
            HalfVec8 xa, wn;
            wn.u4 = *reinterpret_cast<const uint4*>(nw + w_off);
            float ss = 0.0f;

            if constexpr (MODE == 1) {
                xa.u4 = *reinterpret_cast<const uint4*>(
                    res_in + static_cast<int64_t>(r) * stride_res_in + s * HC_DIM + col8);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float v = __half2float(xa.h[j]);
                    ss = fmaf(v, v, ss);
                }
            } else {
                const float gain = 2.0f * exact_sigmoid(
                    __half2float(prev_inj[static_cast<int64_t>(r) * stride_pinj + s]) * 0.25f);
                HalfVec8 xb;
                xa.u4 = *reinterpret_cast<const uint4*>(
                    res_in + static_cast<int64_t>(r) * stride_res_in + s * HC_DIM + col8);
                xb.u4 = *reinterpret_cast<const uint4*>(
                    blk_in + static_cast<int64_t>(r) * stride_blk + col8);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const __half h_out = __float2half(fmaf(__half2float(xb.h[j]), gain, __half2float(xa.h[j])));
                    xa.h[j] = h_out;
                    const float v = __half2float(h_out);
                    ss = fmaf(v, v, ss);
                }
                *reinterpret_cast<uint4*>(
                    res_out + static_cast<int64_t>(r) * stride_res_out + s * HC_DIM + col8) = xa.u4;
            }

#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                ss += dpp_xor_f32(ss, o);
            }
            if (lane == 0) s_wsum[wave] = ss;
            lds_bar();
            const float tot = ((s_wsum[0] + s_wsum[1]) + (s_wsum[2] + s_wsum[3]))
                            + ((s_wsum[4] + s_wsum[5]) + (s_wsum[6] + s_wsum[7]));
            const float rrms = rsqrtf(tot * (1.0f / static_cast<float>(HC_DIM)) + eps);
            HalfVec8 xn;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float y = __half2float(xa.h[j]) * rrms;
                xn.h[j] = __float2half(fmaf(y, __half2float(wn.h[j]), y));
            }
            *reinterpret_cast<uint4*>(
                xn_buf + static_cast<int64_t>(r) * stride_xn + s * HC_DIM + col8) = xn.u4;
        }
        grid_bar(bar + 0, 64u);
    }

    // ---- Phase 2: Down W8A16 g128 GEMM (64 WGs = 4 streams x 16 N-tiles, 8 waves x 256 K)
    // Each wave processes two 128-element scale groups (p=0..3 with sc0, p=4..7 with sc1).
    {
        const int s = wg >> 4;
        const int tile = wg & 15;
        const int k0 = wave * 256;
        const int r_cl = (row < m_actual) ? row : (m_actual - 1);
        const int n_row = tile * 16 + row;
        const int g0 = (s * HC_DIM + k0) >> 7;  // group index in [0..63]

        const __half* ap = xn_buf + static_cast<int64_t>(r_cl) * stride_xn + s * HC_DIM + k0 + hi * 16;
        const int8_t* wp = wq_dn + static_cast<int64_t>(n_row) * HC_W + s * HC_DIM + k0 + hi * 16;
        const float sc0 = __half2float(sc_dn_t[static_cast<int64_t>(g0) * n_down + n_row]);
        const float sc1 = __half2float(sc_dn_t[static_cast<int64_t>(g0 + 1) * n_down + n_row]);

        uint4 cw[8];
        fp16x8 av0[8], av1[8];
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            cw[p] = nt_load_u4(wp + p * 32);
            av0[p] = *reinterpret_cast<const fp16x8*>(ap + p * 32);
            av1[p] = *reinterpret_cast<const fp16x8*>(ap + p * 32 + 8);
        }
        __builtin_amdgcn_sched_barrier(0);

        floatx8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            acc0 = wmma_f16(av0[p], unpack_i8x8_to_f16x8(cw[p].x, cw[p].y), acc0);
            acc0 = wmma_f16(av1[p], unpack_i8x8_to_f16x8(cw[p].z, cw[p].w), acc0);
        }
        floatx8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int p = 4; p < 8; ++p) {
            acc1 = wmma_f16(av0[p], unpack_i8x8_to_f16x8(cw[p].x, cw[p].y), acc1);
            acc1 = wmma_f16(av1[p], unpack_i8x8_to_f16x8(cw[p].z, cw[p].w), acc1);
        }

#pragma unroll
        for (int e = 0; e < 8; ++e) {
            sm.red[wave][hi * 8 + e][row] = fmaf(acc1[e], sc1, acc0[e] * sc0);
        }
        lds_bar();

        if (wave == 0) {
            const int col = tile * 16 + row;
            if (M_CAP == 16 || hi == 0) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = hi * 8 + e;
                    if (r < m_actual) {
                        part[(static_cast<int64_t>(s) * 16 + r) * PSTR + col] =
                            ((sm.red[0][r][row] + sm.red[1][r][row]) + (sm.red[2][r][row] + sm.red[3][r][row]))
                          + ((sm.red[4][r][row] + sm.red[5][r][row]) + (sm.red[6][r][row] + sm.red[7][r][row]));
                    }
                }
            }
        }

        if constexpr (HAS_INJ) {
            if (tile == 0) {
                lds_bar();
                const int inj_row = HC_R + (row < 4 ? row : 3);
                const int8_t* iwp = wq_dn + static_cast<int64_t>(inj_row) * HC_W + s * HC_DIM + k0 + hi * 16;
                const float isc0 = __half2float(sc_dn_t[static_cast<int64_t>(g0) * n_down + inj_row]);
                const float isc1 = __half2float(sc_dn_t[static_cast<int64_t>(g0 + 1) * n_down + inj_row]);
                uint4 icw[8];
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    icw[p] = nt_load_u4(iwp + p * 32);
                }
                __builtin_amdgcn_sched_barrier(0);
                floatx8 iacc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    iacc0 = wmma_f16(av0[p], unpack_i8x8_to_f16x8(icw[p].x, icw[p].y), iacc0);
                    iacc0 = wmma_f16(av1[p], unpack_i8x8_to_f16x8(icw[p].z, icw[p].w), iacc0);
                }
                floatx8 iacc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int p = 4; p < 8; ++p) {
                    iacc1 = wmma_f16(av0[p], unpack_i8x8_to_f16x8(icw[p].x, icw[p].y), iacc1);
                    iacc1 = wmma_f16(av1[p], unpack_i8x8_to_f16x8(icw[p].z, icw[p].w), iacc1);
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    sm.red[wave][hi * 8 + e][row] = fmaf(iacc1[e], isc1, iacc0[e] * isc0);
                }
                lds_bar();
                if (wave == 0 && row < 4 && (M_CAP == 16 || hi == 0)) {
                    const int col = HC_R + row;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int r = hi * 8 + e;
                        if (r < m_actual) {
                            part[(static_cast<int64_t>(s) * 16 + r) * PSTR + col] =
                                ((sm.red[0][r][row] + sm.red[1][r][row]) + (sm.red[2][r][row] + sm.red[3][r][row]))
                              + ((sm.red[4][r][row] + sm.red[5][r][row]) + (sm.red[6][r][row] + sm.red[7][r][row]));
                        }
                    }
                }
            }
        }
    }

    grid_bar(bar + 1, 64u);

    // ---- Phase 3a: Reduce 4 stream partials -> s_lr[r][0..255] = fp16(silu(fp16(d)/4))
    for (int r = 0; r < m_actual; ++r) {
        const float v = (part[(0 * 16 + r) * PSTR + tid] + part[(1 * 16 + r) * PSTR + tid])
                      + (part[(2 * 16 + r) * PSTR + tid] + part[(3 * 16 + r) * PSTR + tid]);
        const float d16 = __half2float(__float2half(v)) * 0.25f;
        sm.s_lr[r][tid] = static_cast<_Float16>(d16 * fast_sigmoid(d16));
    }
    if constexpr (HAS_INJ) {
        if (wg == 0 && tid < m_actual * 4) {
            const int r = tid >> 2;
            const int c = tid & 3;
            const float v = (part[(0 * 16 + r) * PSTR + HC_R + c] + part[(1 * 16 + r) * PSTR + HC_R + c])
                          + (part[(2 * 16 + r) * PSTR + HC_R + c] + part[(3 * 16 + r) * PSTR + HC_R + c]);
            inj_out[static_cast<int64_t>(r) * stride_inj_out + c] = __float2half(v);
        }
    }
    lds_bar();

    // ---- Phase 3b: Up per-row INT8 WMMA (64 WGs x 32 cols = 2048; 8 waves = 4 streams x 2 col-tiles)
    {
        const int s = wave & 3;
        const int ct = wave >> 2;
        const int c0 = wg * 32 + ct * 16;
        const int64_t wn = static_cast<int64_t>(s) * HC_DIM + c0 + row;
        const int out_c = ct * 16 + row;

        const int8_t* wp = wq_up + wn * HC_R + hi * 16;
        uint4 cw[8];
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            cw[p] = nt_load_u4(wp + p * 32);
        }
        const float sc = __half2float(sc_up[wn]);

        float xnv[8];
        if (M_CAP == 16 || hi == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = hi * 8 + e;
                const int rc = (r < m_actual) ? r : (m_actual - 1);
                xnv[e] = __half2float(xn_buf[static_cast<int64_t>(rc) * stride_xn + wn]);
            }
        }
        __builtin_amdgcn_sched_barrier(0);

        const int r_cl = (row < m_actual) ? row : (m_actual - 1);
        const _Float16* lr_row = &sm.s_lr[r_cl][hi * 16];

        floatx8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const fp16x8 a0 = *reinterpret_cast<const fp16x8*>(lr_row + p * 32);
            acc = wmma_f16(a0, unpack_i8x8_to_f16x8(cw[p].x, cw[p].y), acc);
            const fp16x8 a1 = *reinterpret_cast<const fp16x8*>(lr_row + p * 32 + 8);
            acc = wmma_f16(a1, unpack_i8x8_to_f16x8(cw[p].z, cw[p].w), acc);
        }

        if (M_CAP == 16 || hi == 0) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = hi * 8 + e;
                if (r < m_actual) {
                    const float g = __half2float(__float2half(acc[e] * sc));
                    s_up[s][r][out_c] = fast_sigmoid(g) * xnv[e];
                }
            }
        }
    }
    lds_bar();

    const int total_out = m_actual * 32;
    for (int idx = tid; idx < total_out; idx += 256) {
        const int r = idx >> 5;
        const int cc = idx & 31;
        const float sum = (s_up[0][r][cc] + s_up[1][r][cc]) + (s_up[2][r][cc] + s_up[3][r][cc]);
        y_out[static_cast<int64_t>(r) * stride_y + wg * 32 + cc] = __float2half(sum * 0.25f);
    }
}

void launch_hc_up_mix_int8(
    const at::Tensor& d,
    const at::Tensor& x,
    const at::Tensor& wq,
    const at::Tensor& sc,
    at::Tensor& y,
    int64_t hc_count) {
    TORCH_CHECK(d.is_cuda() && x.is_cuda() && wq.is_cuda() && sc.is_cuda() && y.is_cuda(),
                "hc_up_mix_int8: all tensors must be on GPU");
    TORCH_CHECK(d.dtype() == at::kHalf && x.dtype() == at::kHalf && sc.dtype() == at::kHalf && y.dtype() == at::kHalf,
                "hc_up_mix_int8: d, x, sc, y must be float16");
    TORCH_CHECK(wq.dtype() == at::kChar && wq.is_contiguous(), "hc_up_mix_int8: wq must be contiguous int8");
    TORCH_CHECK(wq.dim() == 2 && wq.size(1) == 256, "hc_up_mix_int8: expected R=256, got ", wq.sizes());
    TORCH_CHECK(hc_count == 4, "hc_up_mix_int8: expected hc_count=4, got ", hc_count);
    TORCH_CHECK(d.stride(1) == 1 && x.stride(1) == 1 && y.stride(1) == 1 && sc.is_contiguous(),
                "hc_up_mix_int8: innermost strides must be 1");

    const int M = static_cast<int>(x.size(0));
    const int hc_dim = static_cast<int>(y.size(1));
    TORCH_CHECK(wq.size(0) == hc_count * hc_dim && x.size(1) == hc_count * hc_dim && sc.size(0) == hc_count * hc_dim,
                "hc_up_mix_int8: shape mismatch");
    TORCH_CHECK(hc_dim % 16 == 0, "hc_up_mix_int8: hc_dim must be a multiple of 16, got ", hc_dim);
    TORCH_CHECK(M >= 1 && M <= 16, "hc_up_mix_int8: M must be in 1..16, got ", M);

    const c10::cuda::CUDAGuard guard(x.device());
    const hipStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const auto* dp = reinterpret_cast<const __half*>(d.data_ptr<at::Half>());
    const auto* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
    const auto* wp = wq.data_ptr<int8_t>();
    const auto* sp = reinterpret_cast<const __half*>(sc.data_ptr<at::Half>());
    auto* yp = reinterpret_cast<__half*>(y.data_ptr<at::Half>());

    const dim3 grid(hc_dim / 16);
    const dim3 block(128);
    if (M <= 8) {
        hipLaunchKernelGGL((hc_up_mix_int8_wmma_kernel<8>), grid, block, 0, stream,
                           dp, xp, wp, sp, yp, d.stride(0), x.stride(0), y.stride(0), hc_dim, M);
    } else {
        hipLaunchKernelGGL((hc_up_mix_int8_wmma_kernel<16>), grid, block, 0, stream,
                           dp, xp, wp, sp, yp, d.stride(0), x.stride(0), y.stride(0), hc_dim, M);
    }
}

void launch_hc_fused_du_int8(
    int64_t mode,
    const at::Tensor& res_in,
    const at::Tensor& blk_in,
    const at::Tensor& prev_inj,
    const at::Tensor& nw,
    const at::Tensor& wq_dn,
    const at::Tensor& sc_dn_t,
    const at::Tensor& wq_up,
    const at::Tensor& sc_up,
    at::Tensor& res_out,
    at::Tensor& xn_buf,
    at::Tensor& part,
    at::Tensor& bar,
    at::Tensor& y_out,
    at::Tensor& inj_out,
    bool has_inj,
    double eps) {
    TORCH_CHECK(mode >= 0 && mode <= 2, "hc_fused_du_int8: mode must be 0, 1, or 2");
    const int M = static_cast<int>(y_out.size(0));
    TORCH_CHECK(M >= 1 && M <= 16, "hc_fused_du_int8: M must be in 1..16, got ", M);
    TORCH_CHECK(y_out.size(1) == 2048 && wq_dn.size(1) == 8192 && wq_up.size(0) == 8192 && wq_up.size(1) == 256,
                "hc_fused_du_int8: fixed Qwen4 geometry (4x2048, R=256) required");
    const int n_down = static_cast<int>(wq_dn.size(0));
    TORCH_CHECK(n_down >= (has_inj ? 260 : 256), "hc_fused_du_int8: wq_dn rows too small");
    TORCH_CHECK(sc_dn_t.size(0) == 64 && sc_dn_t.size(1) == n_down && sc_dn_t.is_contiguous(),
                "hc_fused_du_int8: sc_dn_t must be contiguous [64, n_down]");
    TORCH_CHECK(wq_dn.is_contiguous() && wq_up.is_contiguous() && sc_up.is_contiguous() && nw.is_contiguous(),
                "hc_fused_du_int8: weights must be contiguous");
    TORCH_CHECK(part.numel() >= 4 * 16 * 272 && bar.numel() >= 2 && xn_buf.size(0) >= M && xn_buf.size(1) == 8192,
                "hc_fused_du_int8: scratch buffers too small");
    const bool w_shared = (nw.numel() == 2048);
    TORCH_CHECK(mode == 0 || w_shared || nw.numel() == 8192, "hc_fused_du_int8: nw numel must be 2048 or 8192");

    const c10::cuda::CUDAGuard guard(y_out.device());
    const hipStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const auto* rp_in = reinterpret_cast<const __half*>(res_in.data_ptr<at::Half>());
    const auto* bp_in = reinterpret_cast<const __half*>(blk_in.data_ptr<at::Half>());
    const auto* ip_in = reinterpret_cast<const __half*>(prev_inj.data_ptr<at::Half>());
    const auto* nwp = reinterpret_cast<const __half*>(nw.data_ptr<at::Half>());
    const auto* wdn = wq_dn.data_ptr<int8_t>();
    const auto* sdn = reinterpret_cast<const __half*>(sc_dn_t.data_ptr<at::Half>());
    const auto* wup = wq_up.data_ptr<int8_t>();
    const auto* sup = reinterpret_cast<const __half*>(sc_up.data_ptr<at::Half>());
    auto* rp_out = reinterpret_cast<__half*>(res_out.data_ptr<at::Half>());
    auto* xnp = reinterpret_cast<__half*>(xn_buf.data_ptr<at::Half>());
    auto* partp = part.data_ptr<float>();
    auto* barp = reinterpret_cast<uint32_t*>(bar.data_ptr<int32_t>());
    auto* yp = reinterpret_cast<__half*>(y_out.data_ptr<at::Half>());
    auto* iop = reinterpret_cast<__half*>(inj_out.data_ptr<at::Half>());

    const int64_t s_ri = res_in.dim() >= 2 ? res_in.stride(0) : 8192;
    const int64_t s_bi = blk_in.dim() >= 2 ? blk_in.stride(0) : 2048;
    const int64_t s_pi = prev_inj.dim() >= 2 ? prev_inj.stride(0) : 4;
    const int64_t s_ro = res_out.dim() >= 2 ? res_out.stride(0) : 8192;
    const int64_t s_xn = xn_buf.stride(0);
    const int64_t s_yo = y_out.stride(0);
    const int64_t s_io = inj_out.dim() >= 2 ? inj_out.stride(0) : 4;
    const float eps_f = static_cast<float>(eps);

    const dim3 grid(64);
    const dim3 block(256);

#define LAUNCH_FUSED(MD, INJ, WS, MC)                                                                      \
    hipLaunchKernelGGL((hc_fused_du_int8_kernel<MD, INJ, WS, MC>), grid, block, 0, stream,                 \
                       rp_in, bp_in, ip_in, nwp, wdn, sdn, wup, sup, rp_out, xnp, partp, barp, yp, iop,    \
                       s_ri, s_bi, s_pi, s_ro, s_xn, s_yo, s_io, n_down, M, eps_f)

#define DISPATCH_MC(MD, INJ, WS) \
    if (M <= 8) { LAUNCH_FUSED(MD, INJ, WS, 8); } else { LAUNCH_FUSED(MD, INJ, WS, 16); }

#define DISPATCH_INJ_WS(MD)                             \
    if (has_inj) {                                      \
        if (w_shared) { DISPATCH_MC(MD, 1, 1); }        \
        else          { DISPATCH_MC(MD, 1, 0); }        \
    } else {                                            \
        if (w_shared) { DISPATCH_MC(MD, 0, 1); }        \
        else          { DISPATCH_MC(MD, 0, 0); }        \
    }

    if (mode == 0) {
        if (has_inj) { DISPATCH_MC(0, 1, 0); }
        else         { DISPATCH_MC(0, 0, 0); }
    } else if (mode == 1) {
        DISPATCH_INJ_WS(1);
    } else {
        DISPATCH_INJ_WS(2);
    }

#undef DISPATCH_INJ_WS
#undef DISPATCH_MC
#undef LAUNCH_FUSED
}

int64_t fused_du_max_blocks(int64_t device_idx) {
    int dev = static_cast<int>(device_idx);
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
        return 0;
    }
    int prev_dev = 0;
    (void)hipGetDevice(&prev_dev);
    if (prev_dev != dev) {
        (void)hipSetDevice(dev);
    }
    int max_blocks = 0;
    hipError_t err = hipOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_blocks, hc_fused_du_int8_kernel<2, 1, 0, 16>, 256, 0);
    if (prev_dev != dev) {
        (void)hipSetDevice(prev_dev);
    }
    if (err != hipSuccess || max_blocks <= 0) {
        return 0;
    }
    return static_cast<int64_t>(max_blocks) * static_cast<int64_t>(prop.multiProcessorCount);
}

}  // namespace

TORCH_LIBRARY(exl3_hc, m) {
    m.def("up_mix_int8(Tensor d, Tensor x, Tensor wq, Tensor sc, Tensor(a!) y, int hc_count) -> ()");
    m.def("fused_du_int8(int mode, Tensor res_in, Tensor blk_in, Tensor prev_inj, Tensor nw, "
          "Tensor wq_dn, Tensor sc_dn_t, Tensor wq_up, Tensor sc_up, Tensor(a!) res_out, "
          "Tensor(b!) xn_buf, Tensor(c!) part, Tensor(d!) bar, Tensor(e!) y_out, Tensor(f!) inj_out, "
          "bool has_inj, float eps) -> ()");
    m.def("fused_du_max_blocks(int device_idx) -> int");
}

TORCH_LIBRARY_IMPL(exl3_hc, CUDA, m) {
    m.impl("up_mix_int8", launch_hc_up_mix_int8);
    m.impl("fused_du_int8", launch_hc_fused_du_int8);
}

TORCH_LIBRARY_IMPL(exl3_hc, CatchAll, m) {
    m.impl("fused_du_max_blocks", fused_du_max_blocks);
}
