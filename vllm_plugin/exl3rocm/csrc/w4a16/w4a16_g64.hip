// Native gfx1201 HIP WMMA W4A16 group-64 asymmetric INT4 linear kernel (`exl3_w4a16::g64_linear`).
//
// Weight layout for [N, K] (N % 16 == 0, K % 64 == 0):
//   - wq: uint8 [N, K / 2] contiguous; each 32-bit word holds 8 uint4 nibbles in [0..15]:
//         lo4 = word & 0x0f0f0f0f -> [q0, q1, q2, q3]
//         hi4 = (word >> 4) & 0x0f0f0f0f -> [q4, q5, q6, q7]
//   - sz: fp16 [N, K / 64, 2] contiguous; per-group (scale, min) pair so w = q * scale + min.
//
// Design (gfx1201 RDNA4, 1 <= M <= 16):
//   - 4 waves/WG (128 threads/WG), 16 output rows/WG (N-tile = 16).
//   - Each wave processes 64-element groups (1 x 128-bit non-temporal load + 1 x 32-bit (sc, mn) load
//     = 4 x 16x16x16 FP16 WMMAs across ALL M in 1..16 simultaneously), software-pipelined (2-stage).
//   - Bit-exact IEEE-754 fp16 nibble unpack: v_perm_b32(0x64) + v_pk_add_f16(-1024.0h) + v_pk_fma_f16.
//   - Zero Split-K atomics when N >= 1024; self-resetting L2 Split-K when N < 1024 (fills all 64 CUs).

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

__device__ __forceinline__ void lds_bar() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ uint4 nt_load_u4(const void* p) {
    const unsigned long long* q = reinterpret_cast<const unsigned long long*>(p);
    const unsigned long long a = __builtin_nontemporal_load(q);
    const unsigned long long b = __builtin_nontemporal_load(q + 1);
    return make_uint4(static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32),
                      static_cast<uint32_t>(b), static_cast<uint32_t>(b >> 32));
}

// Unpack 8 uint4 nibbles from `u` into 8 fp16 weights: w = q * sc + mn.
__device__ __forceinline__ fp16x8 unpack_u4x8_f16x8(uint32_t u, fp16x2 sc2, fp16x2 mn2) {
    constexpr uint32_t NIB_MASK = 0x0f0f0f0fu;
    constexpr uint32_t EXP_HI = 0x64646464u;
    const fp16x2 NEG1024 = {static_cast<_Float16>(-1024.0f), static_cast<_Float16>(-1024.0f)};

    const uint32_t lo4 = u & NIB_MASK;
    const uint32_t hi4 = (u >> 4) & NIB_MASK;

    const fp16x2 q0 = __builtin_bit_cast(fp16x2, __builtin_amdgcn_perm(EXP_HI, lo4, 0x04010400u)) + NEG1024;
    const fp16x2 q1 = __builtin_bit_cast(fp16x2, __builtin_amdgcn_perm(EXP_HI, lo4, 0x04030402u)) + NEG1024;
    const fp16x2 q2 = __builtin_bit_cast(fp16x2, __builtin_amdgcn_perm(EXP_HI, hi4, 0x04010400u)) + NEG1024;
    const fp16x2 q3 = __builtin_bit_cast(fp16x2, __builtin_amdgcn_perm(EXP_HI, hi4, 0x04030402u)) + NEG1024;

    const fp16x2 w0 = q0 * sc2 + mn2;
    const fp16x2 w1 = q1 * sc2 + mn2;
    const fp16x2 w2 = q2 * sc2 + mn2;
    const fp16x2 w3 = q3 * sc2 + mn2;

    return fp16x8{w0[0], w0[1], w1[0], w1[1], w2[0], w2[1], w3[0], w3[1]};
}

__device__ __forceinline__ floatx8 wmma_f16(fp16x8 a, fp16x8 b, floatx8 c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    return c;
#endif
}

template <int SPLIT_K, int HAS_BIAS, int M_CAP>
__global__ __launch_bounds__(128) void w4a16_g64_wmma_kernel(
    const __half* __restrict__ x_ptr,       // [M, K] fp16
    const uint8_t* __restrict__ wq_ptr,     // [N, K / 2] uint8
    const uint32_t* __restrict__ sz_ptr,    // [N, K / 64] fp16x2 {sc, mn}
    const __half* __restrict__ bias_ptr,    // [N] fp16 (unused if !HAS_BIAS)
    float* __restrict__ ws_ptr,             // [SPLIT_K, 16, N] fp32 (unused if SPLIT_K == 1)
    uint32_t* __restrict__ ctr_ptr,         // [N / 16] uint32 (unused if SPLIT_K == 1)
    __half* __restrict__ y_ptr,             // [M, N] fp16
    int64_t stride_x,
    int64_t stride_y,
    int N,
    int K,
    int m_actual) {
    static_assert(M_CAP == 8 || M_CAP == 16, "M_CAP must be 8 or 16");
    constexpr int WAVES = 4;

    __shared__ __attribute__((aligned(16))) float s_red[WAVES][16][16];  // 4 KiB
    __shared__ int s_last;

    const int tile_n = blockIdx.x;
    const int ks = (SPLIT_K > 1) ? blockIdx.y : 0;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = lane & 15;
    const int hi = lane >> 4;

    const int n_row = tile_n * 16 + row;
    const int num_groups = K >> 6;  // K / 64
    const int g_per_split = (num_groups + SPLIT_K - 1) / SPLIT_K;
    const int split_g0 = ks * g_per_split;
    const int split_g1 = ((ks + 1) * g_per_split < num_groups) ? ((ks + 1) * g_per_split) : num_groups;
    // Assign each wave a CONTIGUOUS slice of groups so 4 consecutive groups (4 x 32 B = 128 B)
    // hit the exact same 128-byte L1 cache line with 100% cache-line utilization!
    const int g_per_wave = (split_g1 - split_g0 + WAVES - 1) / WAVES;
    const int g_start = split_g0 + wave * g_per_wave;
    const int g_end = (g_start + g_per_wave < split_g1) ? (g_start + g_per_wave) : split_g1;

    const int r_cl = (row < m_actual) ? row : (m_actual - 1);
    const __half* x_base = x_ptr + static_cast<int64_t>(r_cl) * stride_x + hi * 32;
    const uint8_t* w_base = wq_ptr + static_cast<int64_t>(n_row) * (K >> 1) + hi * 16;
    const uint32_t* sz_base = sz_ptr + static_cast<int64_t>(n_row) * num_groups;

    floatx8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (g_start < g_end) {
        // 2-stage software-pipelined contiguous group loop (L1-cached 128-bit loads)
        uint4 cw_cur = *reinterpret_cast<const uint4*>(w_base + static_cast<int64_t>(g_start) * 32);
        uint32_t sz_cur = sz_base[g_start];

        for (int g = g_start; g < g_end; ++g) {
            const int g_nxt = g + 1;
            uint4 cw_nxt;
            uint32_t sz_nxt;
            if (g_nxt < g_end) {
                cw_nxt = *reinterpret_cast<const uint4*>(w_base + static_cast<int64_t>(g_nxt) * 32);
                sz_nxt = sz_base[g_nxt];
            }

            const __half* ap = x_base + static_cast<int64_t>(g) * 64;
            const fp16x8 a0 = *reinterpret_cast<const fp16x8*>(ap + 0);
            const fp16x8 a1 = *reinterpret_cast<const fp16x8*>(ap + 8);
            const fp16x8 a2 = *reinterpret_cast<const fp16x8*>(ap + 16);
            const fp16x8 a3 = *reinterpret_cast<const fp16x8*>(ap + 24);

            const fp16x2 sz_pair = __builtin_bit_cast(fp16x2, sz_cur);
            const fp16x2 sc2 = {sz_pair[0], sz_pair[0]};
            const fp16x2 mn2 = {sz_pair[1], sz_pair[1]};

            acc = wmma_f16(a0, unpack_u4x8_f16x8(cw_cur.x, sc2, mn2), acc);
            acc = wmma_f16(a1, unpack_u4x8_f16x8(cw_cur.y, sc2, mn2), acc);
            acc = wmma_f16(a2, unpack_u4x8_f16x8(cw_cur.z, sc2, mn2), acc);
            acc = wmma_f16(a3, unpack_u4x8_f16x8(cw_cur.w, sc2, mn2), acc);

            cw_cur = cw_nxt;
            sz_cur = sz_nxt;
        }
    }

#pragma unroll
    for (int e = 0; e < 8; ++e) {
        s_red[wave][hi * 8 + e][row] = acc[e];
    }
    lds_bar();

    if constexpr (SPLIT_K == 1) {
        if (wave == 0 && (M_CAP == 16 || hi == 0)) {
            const float bv = HAS_BIAS ? __half2float(bias_ptr[n_row]) : 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = hi * 8 + e;
                if (r < m_actual) {
                    const float tot = (s_red[0][r][row] + s_red[1][r][row])
                                    + (s_red[2][r][row] + s_red[3][r][row]) + bv;
                    y_ptr[static_cast<int64_t>(r) * stride_y + n_row] = __float2half(tot);
                }
            }
        }
    } else {
        if (wave == 0 && (M_CAP == 16 || hi == 0)) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = hi * 8 + e;
                if (r < m_actual) {
                    const float tot = (s_red[0][r][row] + s_red[1][r][row])
                                    + (s_red[2][r][row] + s_red[3][r][row]);
                    ws_ptr[(static_cast<int64_t>(ks) * 16 + r) * N + n_row] = tot;
                }
            }
        }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        __syncthreads();
        if (tid == 0) {
            const uint32_t arrived = __hip_atomic_fetch_add(ctr_ptr + tile_n, 1u, __ATOMIC_ACQ_REL,
                                                            __HIP_MEMORY_SCOPE_AGENT);
            if (arrived == static_cast<uint32_t>(SPLIT_K - 1)) {
                __hip_atomic_store(ctr_ptr + tile_n, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                s_last = 1;
            } else {
                s_last = 0;
            }
        }
        lds_bar();
        if (s_last && wave == 0 && (M_CAP == 16 || hi == 0)) {
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
            const float bv = HAS_BIAS ? __half2float(bias_ptr[n_row]) : 0.0f;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = hi * 8 + e;
                if (r < m_actual) {
                    float tot = bv;
#pragma unroll
                    for (int sk = 0; sk < SPLIT_K; ++sk) {
                        tot += ws_ptr[(static_cast<int64_t>(sk) * 16 + r) * N + n_row];
                    }
                    y_ptr[static_cast<int64_t>(r) * stride_y + n_row] = __float2half(tot);
                }
            }
        }
    }
}

void launch_w4a16_g64_linear(
    const at::Tensor& x,
    const at::Tensor& wq,
    const at::Tensor& sz,
    const c10::optional<at::Tensor>& bias,
    at::Tensor& ws,
    at::Tensor& ctr,
    at::Tensor& y) {
    const int M = static_cast<int>(x.size(0));
    const int K = static_cast<int>(x.size(1));
    const int N = static_cast<int>(wq.size(0));
    TORCH_CHECK(M >= 1 && M <= 16, "w4a16_g64_linear: M must be in 1..16, got ", M);
    TORCH_CHECK(N % 16 == 0 && K % 64 == 0, "w4a16_g64_linear: expected N%16==0, K%64==0");
    TORCH_CHECK(wq.size(1) == K / 2 && wq.dtype() == at::kByte && wq.is_contiguous(),
                "w4a16_g64_linear: wq must be contiguous uint8 [N, K/2]");
    TORCH_CHECK(sz.size(0) == N && sz.size(1) == K / 64 && sz.size(2) == 2 && sz.dtype() == at::kHalf && sz.is_contiguous(),
                "w4a16_g64_linear: sz must be contiguous fp16 [N, K/64, 2]");
    TORCH_CHECK(x.dtype() == at::kHalf && x.stride(1) == 1 && y.dtype() == at::kHalf && y.stride(1) == 1,
                "w4a16_g64_linear: x and y must be fp16 with unit inner stride");

    const bool has_bias = bias.has_value() && bias->defined();
    const __half* bp = has_bias ? reinterpret_cast<const __half*>(bias->contiguous().data_ptr<at::Half>()) : nullptr;

    // Choose Split-K to fill 64 CUs on narrow N matrices while avoiding atomics on N >= 1024
    int sk = 1;
    if (N <= 256 && K >= 1024) {
        sk = 4;
    } else if (N <= 512 && K >= 512) {
        sk = 2;
    }

    const c10::cuda::CUDAGuard guard(x.device());
    const hipStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const auto* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
    const auto* wp = wq.data_ptr<uint8_t>();
    const auto* szp = reinterpret_cast<const uint32_t*>(sz.data_ptr<at::Half>());
    auto* wsp = ws.data_ptr<float>();
    auto* ctrp = reinterpret_cast<uint32_t*>(ctr.data_ptr<int32_t>());
    auto* yp = reinterpret_cast<__half*>(y.data_ptr<at::Half>());
    const int64_t sx = x.stride(0);
    const int64_t sy = y.stride(0);

    const dim3 grid(N / 16, sk);
    const dim3 block(128);

#define LAUNCH_W4(SK, HB, MC)                                                                    \
    hipLaunchKernelGGL((w4a16_g64_wmma_kernel<SK, HB, MC>), grid, block, 0, stream,              \
                       xp, wp, szp, bp, wsp, ctrp, yp, sx, sy, N, K, M)

#define DISPATCH_HB_MC(SK)                                                                       \
    if (has_bias) {                                                                              \
        if (M <= 8) { LAUNCH_W4(SK, 1, 8); } else { LAUNCH_W4(SK, 1, 16); }                      \
    } else {                                                                                     \
        if (M <= 8) { LAUNCH_W4(SK, 0, 8); } else { LAUNCH_W4(SK, 0, 16); }                      \
    }

    if (sk == 1) {
        DISPATCH_HB_MC(1);
    } else if (sk == 2) {
        DISPATCH_HB_MC(2);
    } else {
        DISPATCH_HB_MC(4);
    }

#undef DISPATCH_HB_MC
#undef LAUNCH_W4
}

__global__ __launch_bounds__(256) void w4a16_g64_dequant_kernel(
    const uint32_t* __restrict__ wq_u32,   // [N, K / 8] uint32
    const uint32_t* __restrict__ sz_u32,   // [N, K / 64] fp16x2 {sc, mn}
    fp16x8* __restrict__ out_v8,           // [N, K / 8] fp16x8
    int w_per_row,
    int g_per_row) {
    const int r = blockIdx.x;
    const uint32_t* w_row = wq_u32 + static_cast<int64_t>(r) * w_per_row;
    const uint32_t* sz_row = sz_u32 + static_cast<int64_t>(r) * g_per_row;
    fp16x8* o_row = out_v8 + static_cast<int64_t>(r) * w_per_row;
    for (int c = threadIdx.x; c < w_per_row; c += 256) {
        const uint32_t u = w_row[c];
        const fp16x2 sz_pair = __builtin_bit_cast(fp16x2, sz_row[c >> 3]);
        const fp16x2 sc2 = {sz_pair[0], sz_pair[0]};
        const fp16x2 mn2 = {sz_pair[1], sz_pair[1]};
        o_row[c] = unpack_u4x8_f16x8(u, sc2, mn2);
    }
}

void launch_w4a16_g64_dequant(
    const at::Tensor& wq,
    const at::Tensor& sz,
    at::Tensor& out) {
    const int N = static_cast<int>(wq.size(0));
    const int K = static_cast<int>(wq.size(1)) * 2;
    TORCH_CHECK(N > 0 && K % 64 == 0, "w4a16_g64_dequant: K must be a multiple of 64");
    TORCH_CHECK(wq.dtype() == at::kByte && wq.is_contiguous()
                && sz.dtype() == at::kHalf && sz.is_contiguous()
                && out.dtype() == at::kHalf && out.is_contiguous()
                && out.size(0) == N && out.size(1) == K,
                "w4a16_g64_dequant: invalid tensor shapes/contiguity");
    const c10::cuda::CUDAGuard guard(wq.device());
    const hipStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    hipLaunchKernelGGL(
        w4a16_g64_dequant_kernel, dim3(N), dim3(256), 0, stream,
        reinterpret_cast<const uint32_t*>(wq.data_ptr<uint8_t>()),
        reinterpret_cast<const uint32_t*>(sz.data_ptr<at::Half>()),
        reinterpret_cast<fp16x8*>(out.data_ptr<at::Half>()),
        K >> 3, K >> 6);
}

}  // namespace

TORCH_LIBRARY(exl3_w4a16, m) {
    m.def("g64_linear(Tensor x, Tensor wq, Tensor sz, Tensor? bias, "
          "Tensor(a!) ws, Tensor(b!) ctr, Tensor(c!) y) -> ()");
    m.def("g64_dequant(Tensor wq, Tensor sz, Tensor(a!) out) -> ()");
}

TORCH_LIBRARY_IMPL(exl3_w4a16, CUDA, m) {
    m.impl("g64_linear", launch_w4a16_g64_linear);
    m.impl("g64_dequant", launch_w4a16_g64_dequant);
}
