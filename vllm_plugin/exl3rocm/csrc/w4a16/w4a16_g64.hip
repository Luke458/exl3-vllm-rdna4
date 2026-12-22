// Native gfx1201 HIP WMMA W4A16 group-64 asymmetric INT4 linear kernel (`exl3_w4a16::g64_linear`).
//
// Weight layout for [N, K] (N % 16 == 0, K % 64 == 0), tiled so that one wave reads each group of 16 rows x 64 columns
// as one contiguous run (row-major weights made every wave touch 16 cache lines per group and thrash the 32 KiB L0):
//   - wq: uint8 [N / 16][K / 64][2 halves of 32 columns][16 rows][16 bytes], stored in an [N, K / 2] tensor; each 32-bit
//         word holds 8 uint4 nibbles: lo4 = word & 0x0f0f0f0f -> [q0..q3], hi4 = (word >> 4) & 0x0f0f0f0f -> [q4..q7]
//   - sz: fp16 [N / 16][K / 64][16 rows][2], stored in an [N, K / 64, 2] tensor; (scale, min) so w = q * scale + min.
//
// Design (gfx1201 RDNA4, 1 <= M <= 16): one work-group per 16 output columns, W waves splitting K, four 16x16x16 fp16
// WMMAs per group for all M rows at once, buffer loads with the next two groups in flight while two are computed.
// Runs at ~95% of the card's 632 GB/s read bandwidth on wide matrices. fp16 nibble unpack: v_perm (0x64 high byte),
// - 1024, * scale + min.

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

using u32x4 = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ __amdgpu_buffer_rsrc_t make_rsrc(const void* p) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(p), 0, 0x7fffffff, 0x31004000);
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

template <int W>
__global__ __launch_bounds__(W * 32) __attribute__((amdgpu_flat_work_group_size(W * 32, W * 32)))
void w4a16_g64_wmma_kernel(
    const __half* x,       // [M, K], row stride ldx
    const uint8_t* wq,
    const uint32_t* sz,
    const __half* bias,    // [N] or null
    __half* y,             // [M, N], row stride ldy
    int ldx, int ldy, int K, int M) {
    __shared__ float s_red[W * 16 * 16];
    const int lane = threadIdx.x & 31;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int row = lane & 15, hi = lane >> 4;
    const int groups = K / 64, tile = blockIdx.x;
    int g = groups * wave / W;
    const int g_end = groups * (wave + 1) / W;

    const __amdgpu_buffer_rsrc_t rw = make_rsrc(wq + static_cast<size_t>(tile) * groups * 512);
    const __amdgpu_buffer_rsrc_t rs = make_rsrc(sz + static_cast<size_t>(tile) * groups * 16);
    const __amdgpu_buffer_rsrc_t rx = make_rsrc(x);
    const uint32_t x_off = static_cast<uint32_t>(row < M ? row : 0) * ldx * 2 + hi * 64;

    floatx8 acc = static_cast<floatx8>(0.0f);
    struct Groups { u32x4 w[2]; uint32_t s[2]; u32x4 a[8]; };
    auto load = [&](const int g0, Groups& d, const int n) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (u >= n) break;
            d.w[u] = __builtin_bit_cast(u32x4, __builtin_amdgcn_raw_buffer_load_b128(rw, lane * 16 + u * 512, g0 * 512, 0));
            d.s[u] = __builtin_amdgcn_raw_buffer_load_b32(rs, row * 4 + u * 64, g0 * 64, 0);
#pragma unroll
            for (int i = 0; i < 4; ++i)
                d.a[u * 4 + i] = __builtin_bit_cast(
                    u32x4, __builtin_amdgcn_raw_buffer_load_b128(rx, x_off + i * 16 + u * 128, g0 * 128, 0));
        }
        __builtin_amdgcn_sched_barrier(0);
    };
    auto run = [&](const Groups& d, const int n) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (u >= n) break;
            const fp16x2 p = __builtin_bit_cast(fp16x2, d.s[u]);
            const fp16x2 sc2 = {p[0], p[0]}, mn2 = {p[1], p[1]};
#pragma unroll
            for (int i = 0; i < 4; ++i)
                acc = wmma_f16(__builtin_bit_cast(fp16x8, d.a[u * 4 + i]), unpack_u4x8_f16x8(d.w[u][i], sc2, mn2), acc);
        }
    };
    Groups p, q;
    const int pairs = (g_end - g) / 2;
    if (pairs > 0) load(g, p, 2);
    int i = 0;
    for (; i + 2 <= pairs; i += 2, g += 4) {
        load(g + 2, q, 2);
        run(p, 2);
        if (i + 2 < pairs) load(g + 4, p, 2);
        run(q, 2);
    }
    if (i < pairs) {
        run(p, 2);
        g += 2;
    }
    if (g < g_end) {
        load(g, p, 1);
        run(p, 1);
    }

#pragma unroll
    for (int e = 0; e < 8; ++e) s_red[(wave * 16 + hi * 8 + e) * 16 + row] = acc[e];
    __syncthreads();
    for (int e = threadIdx.x; e < M * 16; e += W * 32) {
        const int n = tile * 16 + (e & 15);
        float tot = bias ? __half2float(bias[n]) : 0.0f;
#pragma unroll
        for (int w = 0; w < W; ++w) tot += s_red[w * 256 + e];
        y[static_cast<size_t>(e >> 4) * ldy + n] = __float2half(tot);
    }
}

void launch_w4a16_g64_linear(
    const at::Tensor& x,
    const at::Tensor& wq,
    const at::Tensor& sz,
    const c10::optional<at::Tensor>& bias,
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

    const c10::cuda::CUDAGuard guard(x.device());
    const hipStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const auto* xp = reinterpret_cast<const __half*>(x.data_ptr<at::Half>());
    const auto* wp = wq.data_ptr<uint8_t>();
    const auto* szp = reinterpret_cast<const uint32_t*>(sz.data_ptr<at::Half>());
    auto* yp = reinterpret_cast<__half*>(y.data_ptr<at::Half>());
    const int ldx = static_cast<int>(x.stride(0)), ldy = static_cast<int>(y.stride(0)), tiles = N / 16;

    // narrow outputs give few work-groups: more waves each keep the 64 CUs busy
#define LAUNCH_W4(W)                                                                             \
    hipLaunchKernelGGL((w4a16_g64_wmma_kernel<W>), dim3(tiles), dim3(W * 32), 0, stream,         \
                       xp, wp, szp, bp, yp, ldx, ldy, K, M)
    if (tiles >= 192) {
        LAUNCH_W4(4);
    } else if (tiles >= 96) {
        LAUNCH_W4(8);
    } else {
        LAUNCH_W4(16);
    }
#undef LAUNCH_W4
}

__global__ __launch_bounds__(256) void w4a16_g64_dequant_kernel(
    const uint32_t* __restrict__ wq_u32,   // tiled, see the layout above
    const uint32_t* __restrict__ sz_u32,
    fp16x8* __restrict__ out_v8,           // [N, K / 8] fp16x8
    int w_per_row,
    int g_per_row) {
    const int r = blockIdx.x;
    const uint32_t* w_tile = wq_u32 + static_cast<int64_t>(r >> 4) * 16 * w_per_row;
    const uint32_t* sz_tile = sz_u32 + static_cast<int64_t>(r >> 4) * 16 * g_per_row;
    fp16x8* o_row = out_v8 + static_cast<int64_t>(r) * w_per_row;
    for (int c = threadIdx.x; c < w_per_row; c += 256) {   // c: 8-column word; 8 words per group, 4 per half
        const uint32_t u = w_tile[((c >> 3) * 32 + ((c >> 2) & 1) * 16 + (r & 15)) * 4 + (c & 3)];
        const fp16x2 sz_pair = __builtin_bit_cast(fp16x2, sz_tile[(c >> 3) * 16 + (r & 15)]);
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
    TORCH_CHECK(N > 0 && N % 16 == 0 && K % 64 == 0, "w4a16_g64_dequant: expected N%16==0, K%64==0");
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
    m.def("g64_linear(Tensor x, Tensor wq, Tensor sz, Tensor? bias, Tensor(a!) y) -> ()");
    m.def("g64_dequant(Tensor wq, Tensor sz, Tensor(a!) out) -> ()");
}

TORCH_LIBRARY_IMPL(exl3_w4a16, CUDA, m) {
    m.impl("g64_linear", launch_w4a16_g64_linear);
    m.impl("g64_dequant", launch_w4a16_g64_dequant);
}
