// SPDX-License-Identifier: MIT
// goss2_kernels.hip — Clean-sheet gfx1030 (RX 6800 Wave32) kernels for goss2
// Mandatory audit gate: SCR=0, VSpill=0, SSpill=0.

#include "goss2_kernels.hpp"
#include "goss2_macro_plan.hpp"
#include "kernels_common.cuh"
#include "kernels_linear.hpp"
#include "kernels_paged_kv.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace goss2 {

namespace {

__device__ __forceinline__ float warp_reduce_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

// Grid: dim3(n_mid, n_kv_heads), Block: 192 (6 warps = 6 query heads per KV head)
__global__ __launch_bounds__(192, 4)
void goss2_score_chunk_meankey_max_kernel(
        const float * __restrict__  d_q_rope, // [n, n_heads, 256]
        const __half * __restrict__ d_kmean,  // [n_kv_heads, max_pages, 256]
        float * __restrict__        d_scores, // [n_kv_heads, n_mid]
        const int                   n,
        const int                   n_heads,
        const int                   n_kv_heads,
        const int                   max_pages,
        const int                   p_start,
        const int                   n_mid) {
    constexpr int D = 256;
    const int mid_i    = blockIdx.x;
    const int hkv      = blockIdx.y;
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;   // 0..5
    const int lane     = tid & 31;   // 0..31
    const int kv_group = n_heads / n_kv_heads;
    const int pid      = p_start + mid_i;

    // Load 8 FP16 elements of K_mean[hkv, pid] ONCE into registers (stays live across all n queries).
    const __half * km_ptr = d_kmean + ((size_t)hkv * max_pages + pid) * D + lane * 8;
    const __half2 km2_0   = *reinterpret_cast<const __half2 *>(km_ptr + 0);
    const __half2 km2_1   = *reinterpret_cast<const __half2 *>(km_ptr + 2);
    const __half2 km2_2   = *reinterpret_cast<const __half2 *>(km_ptr + 4);
    const __half2 km2_3   = *reinterpret_cast<const __half2 *>(km_ptr + 6);
    const float2 k0       = __half22float2(km2_0);
    const float2 k1       = __half22float2(km2_1);
    const float2 k2       = __half22float2(km2_2);
    const float2 k3       = __half22float2(km2_3);

    float best_warp = -1e38f;
    if (warp < kv_group) {
        const int hq        = hkv * kv_group + warp;
        const size_t q_step = static_cast<size_t>(n_heads) * D;
        const float * q_cur = d_q_rope + static_cast<size_t>(hq) * D + lane * 8;

        for (int tq = 0; tq < n; ++tq) {
            const float4 q0 = *reinterpret_cast<const float4 *>(q_cur + 0);
            const float4 q1 = *reinterpret_cast<const float4 *>(q_cur + 4);
            float dot = q0.x * k0.x + q0.y * k0.y + q0.z * k1.x + q0.w * k1.y
                      + q1.x * k2.x + q1.y * k2.y + q1.z * k3.x + q1.w * k3.y;
            dot = warp_reduce_sum32(dot);
            best_warp = fmaxf(best_warp, dot);
            q_cur += q_step;
        }
    }

    __shared__ float s_w[6];
    if (lane == 0 && warp < 6) s_w[warp] = best_warp;
    __syncthreads();

    if (tid == 0) {
        float best = -1e38f;
        const int nw = (kv_group < 6) ? kv_group : 6;
        for (int w = 0; w < nw; ++w) best = fmaxf(best, s_w[w]);
        d_scores[static_cast<size_t>(hkv) * n_mid + mid_i] = best * 0.0625f;
    }
}

__device__ __forceinline__ uint64_t dev_mix_u64_pos(uint64_t val, uint64_t idx) {
    uint64_t x = val ^ (idx * 0x9E3779B97F4A7C15ull + 0xBF58476D1CE4E5B9ull);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return x;
}

__device__ __forceinline__ uint64_t warp_reduce_sum_u64(uint64_t v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t lo = static_cast<uint32_t>(v);
        uint32_t hi = static_cast<uint32_t>(v >> 32);
        lo = __shfl_xor(lo, off, 32);
        hi = __shfl_xor(hi, off, 32);
        v += (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    }
    return v;
}

// Grid: up to 240 blocks (4 WG/CU on 60 CU RX 6800), Block: 256 (8 warps).
// Reads strided or full 64-bit words from d_sdma_ring_[slot] to prove 100% L2/MALL
// coherency and byte integrity after async PCIe SDMA H2D writes into recycled slots.
__global__ __launch_bounds__(256, 4)
void goss2_aux_checksum_kernel(
        const uint64_t * __restrict__ d_buf,
        const uint64_t                n_samples,
        const uint64_t                stride_u64,
        unsigned long long * __restrict__ d_out) {
    const uint64_t tid    = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;

    uint64_t acc = 0ull;
    for (uint64_t s = tid; s < n_samples; s += stride) {
        const uint64_t idx = s * stride_u64;
        acc += dev_mix_u64_pos(d_buf[idx], idx);
    }

    acc = warp_reduce_sum_u64(acc);

    __shared__ uint64_t s_warp[8];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_warp[warp] = acc;
    __syncthreads();

    if (threadIdx.x == 0) {
        uint64_t bsum = 0ull;
#pragma unroll
        for (int w = 0; w < 8; ++w) bsum += s_warp[w];
        atomicAdd(d_out, static_cast<unsigned long long>(bsum));
    }
}

__device__ __forceinline__ int goss2_sdot8(int a, int b, int c) {
    return __builtin_amdgcn_sdot8(a, b, c, false);
}

__device__ __forceinline__ int goss2_sdot4(int a, int b, int c) {
    return __builtin_amdgcn_sdot4(a, b, c, false);
}

__device__ __forceinline__ void goss2_lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

// =============================================================================
// Stage 2c: 1-Pass W4_G256 BN=32 Tile Bridge: BM=32, BN=32, BK=128 (BK8=16), WG=64
//   - 4x4 thread microtile (32 sdot8 / 3 int4 LDS reads = 10.7 sdot8/LDS load)
//   - 6.75 KiB LDS/WG (bank-conflict-free stride-36 padding)
//   - >= 160 WGs across 60 RX 6800 CUs on every major DaisyRose-27B projection
//   - Bit-exact accumulation order vs gemm_w4_g256_32x16 & gemm_w4_g256_1p_8x4
//   - Mandatory audit gate: SCR=0, VSpill=0, SSpill=0
// =============================================================================
template <bool CHECK_BOUNDS>
__global__ __launch_bounds__(64, 4)
void goss2_gemm_w4_g256_32x32(
        const int32_t * __restrict__ W4,
        const int32_t * __restrict__ A_hi,
        const int32_t * __restrict__ A_lo,
        const __half * __restrict__  D_wg,
        const float * __restrict__   D_a,
        float * __restrict__         C,
        const int M, const int N, const int K) {
    constexpr int BM = 32, BN = 32, BK8 = 16;
    __shared__ int32_t lds_w[BK8][36];
    __shared__ int32_t lds_ah[BK8][36];
    __shared__ int32_t lds_al[BK8][36];

    const int bm   = blockIdx.x * BM;
    const int bn   = blockIdx.y * BN;
    const int tid  = threadIdx.x;
    const int ty   = tid >> 3; // 0..7 -> 4 rows/thread
    const int tx   = tid & 7;  // 0..7 -> 4 cols/thread
    const int K8   = K >> 3;
    const int ngrp = K >> 8;

    const int wr = tid >> 2;      // 0..15
    const int wk = (tid & 3) * 4; // 0, 4, 8, 12
    const int4 * gW0  = reinterpret_cast<const int4 *>(W4   + static_cast<size_t>(bm + wr)      * K8 + wk);
    const int4 * gW1  = reinterpret_cast<const int4 *>(W4   + static_cast<size_t>(bm + 16 + wr) * K8 + wk);
    const int4 * gAh0 = reinterpret_cast<const int4 *>(A_hi + static_cast<size_t>(bn + wr)      * K8 + wk);
    const int4 * gAh1 = reinterpret_cast<const int4 *>(A_hi + static_cast<size_t>(bn + 16 + wr) * K8 + wk);
    const int4 * gAl0 = reinterpret_cast<const int4 *>(A_lo + static_cast<size_t>(bn + wr)      * K8 + wk);
    const int4 * gAl1 = reinterpret_cast<const int4 *>(A_lo + static_cast<size_t>(bn + 16 + wr) * K8 + wk);

    const bool w0_ok = !CHECK_BOUNDS || (bm + wr < M);
    const bool w1_ok = !CHECK_BOUNDS || (bm + 16 + wr < M);
    const bool a0_ok = !CHECK_BOUNDS || (bn + wr < N);
    const bool a1_ok = !CHECK_BOUNDS || (bn + 16 + wr < N);

    float acc_f[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc_f[r][c] = 0.0f;

#pragma unroll 1
    for (int grp = 0; grp < ngrp; ++grp) {
        int tmp_hi[4][4], tmp_lo[4][4];
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c) { tmp_hi[r][c] = 0; tmp_lo[r][c] = 0; }

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int off = (grp * 2 + sub) * 4;
            const int4 wp0  = w0_ok ? gW0[off]  : make_int4(0, 0, 0, 0);
            const int4 wp1  = w1_ok ? gW1[off]  : make_int4(0, 0, 0, 0);
            const int4 ahp0 = a0_ok ? gAh0[off] : make_int4(0, 0, 0, 0);
            const int4 ahp1 = a1_ok ? gAh1[off] : make_int4(0, 0, 0, 0);
            const int4 alp0 = a0_ok ? gAl0[off] : make_int4(0, 0, 0, 0);
            const int4 alp1 = a1_ok ? gAl1[off] : make_int4(0, 0, 0, 0);

            lds_w[wk + 0][wr]       = wp0.x;  lds_w[wk + 1][wr]       = wp0.y;
            lds_w[wk + 2][wr]       = wp0.z;  lds_w[wk + 3][wr]       = wp0.w;
            lds_w[wk + 0][16 + wr]  = wp1.x;  lds_w[wk + 1][16 + wr]  = wp1.y;
            lds_w[wk + 2][16 + wr]  = wp1.z;  lds_w[wk + 3][16 + wr]  = wp1.w;
            lds_ah[wk + 0][wr]      = ahp0.x; lds_ah[wk + 1][wr]      = ahp0.y;
            lds_ah[wk + 2][wr]      = ahp0.z; lds_ah[wk + 3][wr]      = ahp0.w;
            lds_ah[wk + 0][16 + wr] = ahp1.x; lds_ah[wk + 1][16 + wr] = ahp1.y;
            lds_ah[wk + 2][16 + wr] = ahp1.z; lds_ah[wk + 3][16 + wr] = ahp1.w;
            lds_al[wk + 0][wr]      = alp0.x; lds_al[wk + 1][wr]      = alp0.y;
            lds_al[wk + 2][wr]      = alp0.z; lds_al[wk + 3][wr]      = alp0.w;
            lds_al[wk + 0][16 + wr] = alp1.x; lds_al[wk + 1][16 + wr] = alp1.y;
            lds_al[wk + 2][16 + wr] = alp1.z; lds_al[wk + 3][16 + wr] = alp1.w;
            goss2_lds_barrier();

#pragma unroll 2
            for (int k = 0; k < BK8; ++k) {
                const int4 w0 = *reinterpret_cast<const int4 *>(&lds_w[k][ty * 4]);
                const int4 ah = *reinterpret_cast<const int4 *>(&lds_ah[k][tx * 4]);
                const int4 al = *reinterpret_cast<const int4 *>(&lds_al[k][tx * 4]);
                const int wv[4] = {w0.x, w0.y, w0.z, w0.w};
                const int hv[4] = {ah.x, ah.y, ah.z, ah.w};
                const int lv[4] = {al.x, al.y, al.z, al.w};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        tmp_hi[r][c] = goss2_sdot8(wv[r], hv[c], tmp_hi[r][c]);
                        tmp_lo[r][c] = goss2_sdot8(wv[r], lv[c], tmp_lo[r][c]);
                    }
                }
            }
            goss2_lds_barrier();
        }

        float dw[4];
        if constexpr (!CHECK_BOUNDS) {
            const __half2 * dwp = reinterpret_cast<const __half2 *>(D_wg + static_cast<size_t>(grp) * M + bm + ty * 4);
            const float2 f0 = __half22float2(dwp[0]), f1 = __half22float2(dwp[1]);
            dw[0] = f0.x; dw[1] = f0.y; dw[2] = f1.x; dw[3] = f1.y;
        } else {
            const __half * dbase = D_wg + static_cast<size_t>(grp) * M;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row = bm + ty * 4 + r;
                dw[r] = (row < M) ? __half2float(dbase[row]) : 0.0f;
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc_f[r][c] = fmaf(static_cast<float>((tmp_hi[r][c] << 4) + tmp_lo[r][c]), dw[r], acc_f[r][c]);
            }
        }
    }

    float da[4];
    if constexpr (!CHECK_BOUNDS) {
        const float4 da0 = *reinterpret_cast<const float4 *>(D_a + bn + tx * 4);
        da[0] = da0.x; da[1] = da0.y; da[2] = da0.z; da[3] = da0.w;
    } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int col = bn + tx * 4 + c;
            da[c] = (col < N) ? D_a[col] : 0.0f;
        }
    }

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int col = bn + tx * 4 + c;
        if (!CHECK_BOUNDS || col < N) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row = bm + ty * 4 + r;
                if (!CHECK_BOUNDS || row < M) {
                    C[static_cast<size_t>(col) * M + row] = acc_f[r][c] * da[c];
                }
            }
        }
    }
}

// =============================================================================
// Stage 3a: Lossless (A_hi, A_lo) -> packed int8 A8 unpacker (0 rounding error)
// Each thread converts 1 int32 pair (8 signed 4-bit nibbles) -> 2 int32s (8 int8s).
// =============================================================================
__global__ __launch_bounds__(256, 4)
void goss2_unpack_a8split_to_i8_kernel(
        const int32_t * __restrict__ A_hi,
        const int32_t * __restrict__ A_lo,
        int32_t * __restrict__       A8,
        const size_t                 total_i32_k8) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_i32_k8) return;

    const int32_t ph = A_hi[idx];
    const int32_t pl = A_lo[idx];
    uint32_t out0 = 0u, out1 = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int ah0 = (ph << (28 - 4 * j)) >> 28;
        const int al0 = (pl << (28 - 4 * j)) >> 28;
        const int a0  = (ah0 << 4) + al0;
        out0 |= (static_cast<uint32_t>(a0) & 0xFFu) << (8 * j);

        const int j1  = j + 4;
        const int ah1 = (ph << (28 - 4 * j1)) >> 28;
        const int al1 = (pl << (28 - 4 * j1)) >> 28;
        const int a1  = (ah1 << 4) + al1;
        out1 |= (static_cast<uint32_t>(a1) & 0xFFu) << (8 * j);
    }
    *reinterpret_cast<int2 *>(A8 + idx * 2u) = make_int2(static_cast<int32_t>(out0), static_cast<int32_t>(out1));
}

// =============================================================================
// Stage 3a: General W8_ROW sdot4 GEMM: BM=32, BN=32, BK=64 (BK4=16), WG=64
//   - Single int32 accumulator acc[4][4] across entire K -> bit-exact (0.000e+00)
//     with mmvq_w8_row_{n1,smalln} (exact int32 associativity, single D_w*D_a epilogue)
//   - 4.5 KiB LDS/WG, low VGPR footprint, mandatory SCR=0, VSpill=0, SSpill=0
// =============================================================================
__global__ __launch_bounds__(64, 4)
void goss2_gemm_w8_row_sdot4_kernel(
        const int32_t * __restrict__ W8,
        const float * __restrict__   D_w,
        const int32_t * __restrict__ A8,
        const float * __restrict__   D_a,
        float * __restrict__         C,
        const int M, const int N, const int K) {
    constexpr int BM = 32, BN = 32, BK4 = 16;
    __shared__ int32_t lds_w[BK4][36];
    __shared__ int32_t lds_a[BK4][36];

    const int bm  = blockIdx.x * BM;
    const int bn  = blockIdx.y * BN;
    const int tid = threadIdx.x;
    const int ty  = tid >> 3; // 0..7 -> 4 rows
    const int tx  = tid & 7;  // 0..7 -> 4 cols
    const int K4  = K >> 2;

    const int wr = tid >> 2;      // 0..15
    const int wk = (tid & 3) * 4; // 0, 4, 8, 12
    const int4 * gW0 = reinterpret_cast<const int4 *>(W8 + static_cast<size_t>(bm + wr)      * K4 + wk);
    const int4 * gW1 = reinterpret_cast<const int4 *>(W8 + static_cast<size_t>(bm + 16 + wr) * K4 + wk);
    const int4 * gA0 = reinterpret_cast<const int4 *>(A8 + static_cast<size_t>(bn + wr)      * K4 + wk);
    const int4 * gA1 = reinterpret_cast<const int4 *>(A8 + static_cast<size_t>(bn + 16 + wr) * K4 + wk);

    const bool w0_ok = (bm + wr < M);
    const bool w1_ok = (bm + 16 + wr < M);
    const bool a0_ok = (bn + wr < N);
    const bool a1_ok = (bn + 16 + wr < N);

    int acc[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = 0;

    const int n_tiles = K4 >> 4; // K / 64
#pragma unroll 1
    for (int t = 0; t < n_tiles; ++t) {
        const int off = t * 4; // 16 int32 = 4 int4
        const int4 wp0 = w0_ok ? gW0[off] : make_int4(0, 0, 0, 0);
        const int4 wp1 = w1_ok ? gW1[off] : make_int4(0, 0, 0, 0);
        const int4 ap0 = a0_ok ? gA0[off] : make_int4(0, 0, 0, 0);
        const int4 ap1 = a1_ok ? gA1[off] : make_int4(0, 0, 0, 0);

        lds_w[wk + 0][wr]      = wp0.x; lds_w[wk + 1][wr]      = wp0.y;
        lds_w[wk + 2][wr]      = wp0.z; lds_w[wk + 3][wr]      = wp0.w;
        lds_w[wk + 0][16 + wr] = wp1.x; lds_w[wk + 1][16 + wr] = wp1.y;
        lds_w[wk + 2][16 + wr] = wp1.z; lds_w[wk + 3][16 + wr] = wp1.w;
        lds_a[wk + 0][wr]      = ap0.x; lds_a[wk + 1][wr]      = ap0.y;
        lds_a[wk + 2][wr]      = ap0.z; lds_a[wk + 3][wr]      = ap0.w;
        lds_a[wk + 0][16 + wr] = ap1.x; lds_a[wk + 1][16 + wr] = ap1.y;
        lds_a[wk + 2][16 + wr] = ap1.z; lds_a[wk + 3][16 + wr] = ap1.w;
        goss2_lds_barrier();

#pragma unroll 4
        for (int k = 0; k < BK4; ++k) {
            const int4 w0 = *reinterpret_cast<const int4 *>(&lds_w[k][ty * 4]);
            const int4 a0 = *reinterpret_cast<const int4 *>(&lds_a[k][tx * 4]);
            const int wv[4] = {w0.x, w0.y, w0.z, w0.w};
            const int av[4] = {a0.x, a0.y, a0.z, a0.w};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    acc[r][c] = goss2_sdot4(wv[r], av[c], acc[r][c]);
                }
            }
        }
        goss2_lds_barrier();
    }

    float dw[4], da[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = bm + ty * 4 + r;
        dw[r] = (row < M) ? D_w[row] : 0.0f;
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int col = bn + tx * 4 + c;
        da[c] = (col < N) ? D_a[col] : 0.0f;
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int col = bn + tx * 4 + c;
        if (col < N) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row = bm + ty * 4 + r;
                if (row < M) {
                    C[static_cast<size_t>(col) * M + row] = static_cast<float>(acc[r][c]) * (dw[r] * da[c]);
                }
            }
        }
    }
}

// =============================================================================
// Stage 3b: Native int8 [-127, 127] Fused H_1024 Activation Quantizers (5 kernels)
// =============================================================================
template <int NBLK>
__device__ __forceinline__ float goss2_fwht1024_reg_step(
        float4 (&r)[NBLK],
        float (&s_blk)[8][128],
        int b, int tid, int warp, int lane) {
    float v0 = r[b].x, v1 = r[b].y, v2 = r[b].z, v3 = r[b].w;
    goss::fwht128_wave(v0, v1, v2, v3, lane);

    s_blk[warp][lane * 4 + 0] = v0;
    s_blk[warp][lane * 4 + 1] = v1;
    s_blk[warp][lane * 4 + 2] = v2;
    s_blk[warp][lane * 4 + 3] = v3;
    goss2_lds_barrier();

    const int c_idx = tid >> 1;
    const int h     = tid & 1;
    const int wb    = h * 4;
    float u0 = s_blk[wb + 0][c_idx];
    float u1 = s_blk[wb + 1][c_idx];
    float u2 = s_blk[wb + 2][c_idx];
    float u3 = s_blk[wb + 3][c_idx];
    goss::fwht4_reg(u0, u1, u2, u3);

    const float q0 = __shfl_xor(u0, 1, 32);
    const float q1 = __shfl_xor(u1, 1, 32);
    const float q2 = __shfl_xor(u2, 1, 32);
    const float q3 = __shfl_xor(u3, 1, 32);
    u0 = (h ? (q0 - u0) : (u0 + q0)) * 0.03125f;
    u1 = (h ? (q1 - u1) : (u1 + q1)) * 0.03125f;
    u2 = (h ? (q2 - u2) : (u2 + q2)) * 0.03125f;
    u3 = (h ? (q3 - u3) : (u3 + q3)) * 0.03125f;
    goss2_lds_barrier();

    s_blk[wb + 0][c_idx] = u0;
    s_blk[wb + 1][c_idx] = u1;
    s_blk[wb + 2][c_idx] = u2;
    s_blk[wb + 3][c_idx] = u3;
    goss2_lds_barrier();

    v0 = s_blk[warp][lane * 4 + 0];
    v1 = s_blk[warp][lane * 4 + 1];
    v2 = s_blk[warp][lane * 4 + 2];
    v3 = s_blk[warp][lane * 4 + 3];
    goss2_lds_barrier();

    r[b] = make_float4(v0, v1, v2, v3);
    return fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
}

template <int NBLK>
__device__ __forceinline__ void goss2_emit_i8_from_regs(
        const float4 (&r)[NBLK],
        float (&s_max)[8],
        float local_amax,
        int32_t * __restrict__ a8_row,
        float * __restrict__ D_a,
        int col, int tid, int warp, int lane) {
    float amax = goss::warp_reduce_max<32>(local_amax);
    if (lane == 0) s_max[warp] = amax;
    goss2_lds_barrier();
    float row_amax = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) row_amax = fmaxf(row_amax, s_max[w]);

    const float scale = row_amax * (1.0f / 127.0f);
    const float inv   = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (tid == 0) D_a[col] = scale;

#pragma unroll
    for (int b = 0; b < NBLK; ++b) {
        a8_row[b * 256 + tid] = goss::pack4_i8(r[b].x, r[b].y, r[b].z, r[b].w, inv);
    }
}

template <int NBLK>
__global__ __launch_bounds__(256)
void goss2_rmsnorm_h1024_i8_kernel(
        const float * __restrict__ X,
        const float * __restrict__ Gamma,
        int32_t * __restrict__     A8,
        float * __restrict__       D_a,
        const int                  N,
        const uint32_t             h_seed) {
    constexpr int K = NBLK * 1024;
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_blk[8][128];
    __shared__ float s_red[8];

    const float4 * x4 = reinterpret_cast<const float4 *>(X + static_cast<size_t>(col) * K);
    const float4 * g4 = reinterpret_cast<const float4 *>(Gamma);

    float4 r[NBLK];
    float sum2 = 0.0f;
#pragma unroll
    for (int b = 0; b < NBLK; ++b) {
        const int idx4 = b * 256 + tid;
        const float4 xv = x4[idx4];
        const float4 gv = g4[idx4];
        sum2 += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        const uint32_t k0 = static_cast<uint32_t>(idx4 * 4);
        r[b] = make_float4(
            xv.x * gv.x * goss::goss_sign_dev(k0 + 0u, h_seed),
            xv.y * gv.y * goss::goss_sign_dev(k0 + 1u, h_seed),
            xv.z * gv.z * goss::goss_sign_dev(k0 + 2u, h_seed),
            xv.w * gv.w * goss::goss_sign_dev(k0 + 3u, h_seed));
    }

    sum2 = goss::warp_reduce_sum<32>(sum2);
    if (lane == 0) s_red[warp] = sum2;
    goss2_lds_barrier();
    float tot2 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot2 += s_red[w];
    const float inv_rms = rsqrtf(tot2 * (1.0f / static_cast<float>(K)) + 1e-6f);
    goss2_lds_barrier();

    float amax = 0.0f;
#pragma unroll
    for (int b = 0; b < NBLK; ++b) {
        r[b].x *= inv_rms;
        r[b].y *= inv_rms;
        r[b].z *= inv_rms;
        r[b].w *= inv_rms;
        amax = fmaxf(amax, goss2_fwht1024_reg_step<NBLK>(r, s_blk, b, tid, warp, lane));
    }

    int32_t * a8_row = A8 + static_cast<size_t>(col) * (K >> 2);
    goss2_emit_i8_from_regs<NBLK>(r, s_red, amax, a8_row, D_a, col, tid, warp, lane);
}

template <int NBLK>
__global__ __launch_bounds__(256)
void goss2_add_rmsnorm_h1024_i8_kernel(
        float * __restrict__       X,
        const float * __restrict__ Res,
        const float * __restrict__ Gamma,
        int32_t * __restrict__     A8,
        float * __restrict__       D_a,
        const int                  N,
        const uint32_t             h_seed) {
    constexpr int K = NBLK * 1024;
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_blk[8][128];
    __shared__ float s_red[8];

    float4 * x4       = reinterpret_cast<float4 *>(X + static_cast<size_t>(col) * K);
    const float4 * p4 = reinterpret_cast<const float4 *>(Res + static_cast<size_t>(col) * K);
    const float4 * g4 = reinterpret_cast<const float4 *>(Gamma);

    float4 r[NBLK];
    float sum2 = 0.0f;
#pragma unroll
    for (int b = 0; b < NBLK; ++b) {
        const int idx4 = b * 256 + tid;
        float4 xv = x4[idx4];
        const float4 pv = p4[idx4];
        xv.x += pv.x;
        xv.y += pv.y;
        xv.z += pv.z;
        xv.w += pv.w;
        x4[idx4] = xv;

        const float4 gv = g4[idx4];
        sum2 += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        const uint32_t k0 = static_cast<uint32_t>(idx4 * 4);
        r[b] = make_float4(
            xv.x * gv.x * goss::goss_sign_dev(k0 + 0u, h_seed),
            xv.y * gv.y * goss::goss_sign_dev(k0 + 1u, h_seed),
            xv.z * gv.z * goss::goss_sign_dev(k0 + 2u, h_seed),
            xv.w * gv.w * goss::goss_sign_dev(k0 + 3u, h_seed));
    }

    sum2 = goss::warp_reduce_sum<32>(sum2);
    if (lane == 0) s_red[warp] = sum2;
    goss2_lds_barrier();
    float tot2 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot2 += s_red[w];
    const float inv_rms = rsqrtf(tot2 * (1.0f / static_cast<float>(K)) + 1e-6f);
    goss2_lds_barrier();

    float amax = 0.0f;
#pragma unroll
    for (int b = 0; b < NBLK; ++b) {
        r[b].x *= inv_rms;
        r[b].y *= inv_rms;
        r[b].z *= inv_rms;
        r[b].w *= inv_rms;
        amax = fmaxf(amax, goss2_fwht1024_reg_step<NBLK>(r, s_blk, b, tid, warp, lane));
    }

    int32_t * a8_row = A8 + static_cast<size_t>(col) * (K >> 2);
    goss2_emit_i8_from_regs<NBLK>(r, s_red, amax, a8_row, D_a, col, tid, warp, lane);
}

template <int NBLK>
__global__ __launch_bounds__(256)
void goss2_postgate_gdn_h1024_i8_kernel(
        const float * __restrict__ gdn_out,
        const float * __restrict__ qkvz,
        const float * __restrict__ ssm_norm,
        int32_t * __restrict__     A8,
        float * __restrict__       D_a,
        const int                  N,
        const int                  qkvz_stride,
        const int                  z_offset,
        const uint32_t             h_seed) {
    constexpr int K = NBLK * 1024;
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_blk[8][128];
    __shared__ float s_red[8];

    const float4 * y4 = reinterpret_cast<const float4 *>(gdn_out + static_cast<size_t>(col) * K);
    const float4 * z4 = reinterpret_cast<const float4 *>(qkvz + static_cast<size_t>(col) * qkvz_stride + z_offset);
    const float4 * w4 = reinterpret_cast<const float4 *>(ssm_norm);
    const float4 wv = w4[lane];

    float4 r[NBLK];
    float amax = 0.0f;
#pragma unroll
    for (int b = 0; b < NBLK; ++b) {
        const int idx4 = b * 256 + tid;
        const float4 yv = y4[idx4];
        const float4 zv = z4[idx4];
        const float sum2 = goss::warp_reduce_sum<32>(yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w);
        const float inv_rms = rsqrtf(sum2 * (1.0f / 128.0f) + 1e-6f);
        const uint32_t k0 = static_cast<uint32_t>(idx4 * 4);
        r[b] = make_float4(
            yv.x * inv_rms * wv.x * goss::silu_f32(zv.x) * goss::goss_sign_dev(k0 + 0u, h_seed),
            yv.y * inv_rms * wv.y * goss::silu_f32(zv.y) * goss::goss_sign_dev(k0 + 1u, h_seed),
            yv.z * inv_rms * wv.z * goss::silu_f32(zv.z) * goss::goss_sign_dev(k0 + 2u, h_seed),
            yv.w * inv_rms * wv.w * goss::silu_f32(zv.w) * goss::goss_sign_dev(k0 + 3u, h_seed));
        amax = fmaxf(amax, goss2_fwht1024_reg_step<NBLK>(r, s_blk, b, tid, warp, lane));
    }

    int32_t * a8_row = A8 + static_cast<size_t>(col) * (K >> 2);
    goss2_emit_i8_from_regs<NBLK>(r, s_red, amax, a8_row, D_a, col, tid, warp, lane);
}

template <int NBLK>
__global__ __launch_bounds__(256)
void goss2_postgate_gqa_h1024_i8_kernel(
        const float * __restrict__ attn_out,
        const float * __restrict__ qg,
        int32_t * __restrict__     A8,
        float * __restrict__       D_a,
        const int                  N,
        const int                  qg_stride,
        const int                  head_dim,
        const uint32_t             h_seed) {
    constexpr int K = NBLK * 1024;
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_blk[8][128];
    __shared__ float s_red[8];

    const float4 * a4 = reinterpret_cast<const float4 *>(attn_out + static_cast<size_t>(col) * K);
    const float * qg_row = qg + static_cast<size_t>(col) * qg_stride;

    float4 r[NBLK];
    float amax = 0.0f;
#pragma unroll
    for (int b = 0; b < NBLK; ++b) {
        const int idx4 = b * 256 + tid;
        const int k0   = idx4 * 4;
        const int h    = k0 / head_dim;
        const int d    = k0 - h * head_dim;
        const float4 av = a4[idx4];
        const float4 gv = *reinterpret_cast<const float4 *>(qg_row + static_cast<size_t>(h) * (2 * head_dim) + head_dim + d);
        r[b] = make_float4(
            av.x * goss::sigmoid_f32(gv.x) * goss::goss_sign_dev(static_cast<uint32_t>(k0 + 0), h_seed),
            av.y * goss::sigmoid_f32(gv.y) * goss::goss_sign_dev(static_cast<uint32_t>(k0 + 1), h_seed),
            av.z * goss::sigmoid_f32(gv.z) * goss::goss_sign_dev(static_cast<uint32_t>(k0 + 2), h_seed),
            av.w * goss::sigmoid_f32(gv.w) * goss::goss_sign_dev(static_cast<uint32_t>(k0 + 3), h_seed));
        amax = fmaxf(amax, goss2_fwht1024_reg_step<NBLK>(r, s_blk, b, tid, warp, lane));
    }

    int32_t * a8_row = A8 + static_cast<size_t>(col) * (K >> 2);
    goss2_emit_i8_from_regs<NBLK>(r, s_red, amax, a8_row, D_a, col, tid, warp, lane);
}

__global__ __launch_bounds__(256)
void goss2_swiglu_h1024_i8_kernel(
        const float * __restrict__ Gate,
        const float * __restrict__ Up,
        int32_t * __restrict__     A8,
        float * __restrict__       D_a,
        __half * __restrict__      Tmp_rot,
        const int                  N,
        const int                  K,
        const uint32_t             h_seed) {
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int n1024 = K >> 10;

    __shared__ float s_blk[8][128];
    __shared__ float s_max[8];

    const float4 * g_row = reinterpret_cast<const float4 *>(Gate + static_cast<size_t>(col) * K);
    const float4 * u_row = reinterpret_cast<const float4 *>(Up   + static_cast<size_t>(col) * K);
    __half2 * t_row2     = reinterpret_cast<__half2 *>(Tmp_rot + static_cast<size_t>(col) * K);

    float amax = 0.0f;
    for (int b = 0; b < n1024; ++b) {
        const int idx4 = b * 256 + tid;
        const float4 gv = g_row[idx4];
        const float4 uv = u_row[idx4];
        const uint32_t k0 = static_cast<uint32_t>(idx4 * 4);

        float v0 = goss::silu_f32(gv.x) * uv.x * goss::goss_sign_dev(k0 + 0u, h_seed);
        float v1 = goss::silu_f32(gv.y) * uv.y * goss::goss_sign_dev(k0 + 1u, h_seed);
        float v2 = goss::silu_f32(gv.z) * uv.z * goss::goss_sign_dev(k0 + 2u, h_seed);
        float v3 = goss::silu_f32(gv.w) * uv.w * goss::goss_sign_dev(k0 + 3u, h_seed);

        goss::fwht128_wave(v0, v1, v2, v3, lane);

        s_blk[warp][lane * 4 + 0] = v0;
        s_blk[warp][lane * 4 + 1] = v1;
        s_blk[warp][lane * 4 + 2] = v2;
        s_blk[warp][lane * 4 + 3] = v3;
        goss2_lds_barrier();

        const int c_idx = tid >> 1;
        const int h     = tid & 1;
        const int wb    = h * 4;
        float u0 = s_blk[wb + 0][c_idx];
        float u1 = s_blk[wb + 1][c_idx];
        float u2 = s_blk[wb + 2][c_idx];
        float u3 = s_blk[wb + 3][c_idx];
        goss::fwht4_reg(u0, u1, u2, u3);

        const float q0 = __shfl_xor(u0, 1, 32);
        const float q1 = __shfl_xor(u1, 1, 32);
        const float q2 = __shfl_xor(u2, 1, 32);
        const float q3 = __shfl_xor(u3, 1, 32);
        u0 = (h ? (q0 - u0) : (u0 + q0)) * 0.03125f;
        u1 = (h ? (q1 - u1) : (u1 + q1)) * 0.03125f;
        u2 = (h ? (q2 - u2) : (u2 + q2)) * 0.03125f;
        u3 = (h ? (q3 - u3) : (u3 + q3)) * 0.03125f;
        goss2_lds_barrier();

        s_blk[wb + 0][c_idx] = u0;
        s_blk[wb + 1][c_idx] = u1;
        s_blk[wb + 2][c_idx] = u2;
        s_blk[wb + 3][c_idx] = u3;
        goss2_lds_barrier();

        v0 = s_blk[warp][lane * 4 + 0];
        v1 = s_blk[warp][lane * 4 + 1];
        v2 = s_blk[warp][lane * 4 + 2];
        v3 = s_blk[warp][lane * 4 + 3];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        t_row2[idx4 * 2 + 0] = __floats2half2_rn(v0, v1);
        t_row2[idx4 * 2 + 1] = __floats2half2_rn(v2, v3);
        goss2_lds_barrier();
    }

    amax = goss::warp_reduce_max<32>(amax);
    if (lane == 0) s_max[warp] = amax;
    goss2_lds_barrier();
    float row_amax = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) row_amax = fmaxf(row_amax, s_max[w]);

    const float scale = row_amax * (1.0f / 127.0f);
    const float inv   = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (tid == 0) D_a[col] = scale;

    const int K4 = K >> 2;
    const uint2 * t_row4 = reinterpret_cast<const uint2 *>(Tmp_rot + static_cast<size_t>(col) * K);
    int32_t * a8_row = A8 + static_cast<size_t>(col) * K4;
    for (int k4 = tid; k4 < K4; k4 += 256) {
        const uint2 raw = t_row4[k4];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.y));
        a8_row[k4] = goss::pack4_i8(f0.x, f0.y, f1.x, f1.y, inv);
    }
}

// =============================================================================
// Stage 3b: nl4_i8_g256 Linear Kernels (6 kernels, v_perm_b32 + sdot4, SCR=0)
//   Codebook: +/- {6, 18, 31, 44, 58, 75, 96, 127} / 127.0
//   D_wg stores exact FP16(amax * alpha) (no subnormal underflow); epilogue folds 1/127.
// =============================================================================
__device__ __forceinline__ int32_t goss2_decode4_nl4_i8(uint32_t x) {
    constexpr uint32_t LUT_POS_LO = 0x2C1F1206u; // {6, 18, 31, 44}
    constexpr uint32_t LUT_POS_HI = 0x7F604B3Au; // {58, 75, 96, 127}
    const uint32_t sel = x & 0x07070707u;
    const uint32_t mag = __builtin_amdgcn_perm(LUT_POS_HI, LUT_POS_LO, sel);
    const uint32_t s1  = (x >> 3) & 0x01010101u;
    const uint32_t msk = s1 * 255u;
    return static_cast<int32_t>((mag ^ msk) + s1);
}

__global__ __launch_bounds__(256, 4)
void goss2_mmvq_nl4_i8_n1_kernel(
        const uint32_t * __restrict__ W4,
        const __half * __restrict__   D_wg,
        const int32_t * __restrict__  A8,
        const float * __restrict__    D_a,
        float * __restrict__          C,
        const int M, const int K) {
    constexpr float kInv127 = 1.0f / 127.0f;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0   = blockIdx.x * 16 + warp * 2;
    const int r1   = r0 + 1;
    const int K8   = K >> 3;

    float sum0 = 0.0f, sum1 = 0.0f;
    for (int kc = 0; kc < K8; kc += 128) {
        const int a_off = (kc << 1) + lane * 8;
        const int4 a0 = *reinterpret_cast<const int4 *>(A8 + a_off + 0);
        const int4 a1 = *reinterpret_cast<const int4 *>(A8 + a_off + 4);
        const int grp = (kc >> 5) + (lane >> 3);

        if (r0 < M) {
            const float dw0 = __half2float(D_wg[static_cast<size_t>(grp) * M + r0]);
            const uint4 w0  = *reinterpret_cast<const uint4 *>(W4 + static_cast<size_t>(r0) * K8 + kc + lane * 4);
            int acc = goss2_sdot4(goss2_decode4_nl4_i8(w0.x),      a0.x, 0);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w0.x >> 4), a0.y, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w0.y),      a0.z, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w0.y >> 4), a0.w, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w0.z),      a1.x, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w0.z >> 4), a1.y, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w0.w),      a1.z, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w0.w >> 4), a1.w, acc);
            sum0 = fmaf(static_cast<float>(acc), dw0, sum0);
        }
        if (r1 < M) {
            const float dw1 = __half2float(D_wg[static_cast<size_t>(grp) * M + r1]);
            const uint4 w1  = *reinterpret_cast<const uint4 *>(W4 + static_cast<size_t>(r1) * K8 + kc + lane * 4);
            int acc = goss2_sdot4(goss2_decode4_nl4_i8(w1.x),      a0.x, 0);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w1.x >> 4), a0.y, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w1.y),      a0.z, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w1.y >> 4), a0.w, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w1.z),      a1.x, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w1.z >> 4), a1.y, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w1.w),      a1.z, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w1.w >> 4), a1.w, acc);
            sum1 = fmaf(static_cast<float>(acc), dw1, sum1);
        }
    }
    sum0 = warp_reduce_sum32(sum0);
    sum1 = warp_reduce_sum32(sum1);
    if (lane == 0) {
        const float da = D_a[0] * kInv127;
        if (r0 < M) C[r0] = sum0 * da;
        if (r1 < M) C[r1] = sum1 * da;
    }
}

template <int TILE_N>
__global__ __launch_bounds__(256, 4)
void goss2_mmvq_nl4_i8_smalln_kernel(
        const uint32_t * __restrict__ W4,
        const __half * __restrict__   D_wg,
        const int32_t * __restrict__  A8,
        const float * __restrict__    D_a,
        float * __restrict__          C,
        const int M, const int N, const int K) {
    constexpr float kInv127 = 1.0f / 127.0f;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0   = blockIdx.x * 16 + warp * 2;
    const int r1   = r0 + 1;
    const int K8   = K >> 3;
    const int K4   = K >> 2;

    __shared__ int32_t lds_a[TILE_N][8][32];

    float sum0[TILE_N], sum1[TILE_N];
#pragma unroll
    for (int t = 0; t < TILE_N; ++t) { sum0[t] = 0.0f; sum1[t] = 0.0f; }

    for (int kc = 0; kc < K8; kc += 128) {
        if (warp < TILE_N) {
            int4 a0 = make_int4(0, 0, 0, 0), a1 = make_int4(0, 0, 0, 0);
            if (warp < N) {
                const int a_off = (kc << 1) + lane * 8;
                a0 = *reinterpret_cast<const int4 *>(A8 + static_cast<size_t>(warp) * K4 + a_off + 0);
                a1 = *reinterpret_cast<const int4 *>(A8 + static_cast<size_t>(warp) * K4 + a_off + 4);
            }
            lds_a[warp][0][lane] = a0.x; lds_a[warp][1][lane] = a0.y;
            lds_a[warp][2][lane] = a0.z; lds_a[warp][3][lane] = a0.w;
            lds_a[warp][4][lane] = a1.x; lds_a[warp][5][lane] = a1.y;
            lds_a[warp][6][lane] = a1.z; lds_a[warp][7][lane] = a1.w;
        }
        goss2_lds_barrier();

        const int grp = (kc >> 5) + (lane >> 3);
        if (r0 < M) {
            const float dw0 = __half2float(D_wg[static_cast<size_t>(grp) * M + r0]);
            const uint4 w0  = *reinterpret_cast<const uint4 *>(W4 + static_cast<size_t>(r0) * K8 + kc + lane * 4);
            const int32_t wd0 = goss2_decode4_nl4_i8(w0.x),      wd1 = goss2_decode4_nl4_i8(w0.x >> 4);
            const int32_t wd2 = goss2_decode4_nl4_i8(w0.y),      wd3 = goss2_decode4_nl4_i8(w0.y >> 4);
            const int32_t wd4 = goss2_decode4_nl4_i8(w0.z),      wd5 = goss2_decode4_nl4_i8(w0.z >> 4);
            const int32_t wd6 = goss2_decode4_nl4_i8(w0.w),      wd7 = goss2_decode4_nl4_i8(w0.w >> 4);
#pragma unroll
            for (int t = 0; t < TILE_N; ++t) {
                int acc = goss2_sdot4(wd0, lds_a[t][0][lane], 0);
                acc     = goss2_sdot4(wd1, lds_a[t][1][lane], acc);
                acc     = goss2_sdot4(wd2, lds_a[t][2][lane], acc);
                acc     = goss2_sdot4(wd3, lds_a[t][3][lane], acc);
                acc     = goss2_sdot4(wd4, lds_a[t][4][lane], acc);
                acc     = goss2_sdot4(wd5, lds_a[t][5][lane], acc);
                acc     = goss2_sdot4(wd6, lds_a[t][6][lane], acc);
                acc     = goss2_sdot4(wd7, lds_a[t][7][lane], acc);
                sum0[t] = fmaf(static_cast<float>(acc), dw0, sum0[t]);
            }
        }
        if (r1 < M) {
            const float dw1 = __half2float(D_wg[static_cast<size_t>(grp) * M + r1]);
            const uint4 w1  = *reinterpret_cast<const uint4 *>(W4 + static_cast<size_t>(r1) * K8 + kc + lane * 4);
            const int32_t wd0 = goss2_decode4_nl4_i8(w1.x),      wd1 = goss2_decode4_nl4_i8(w1.x >> 4);
            const int32_t wd2 = goss2_decode4_nl4_i8(w1.y),      wd3 = goss2_decode4_nl4_i8(w1.y >> 4);
            const int32_t wd4 = goss2_decode4_nl4_i8(w1.z),      wd5 = goss2_decode4_nl4_i8(w1.z >> 4);
            const int32_t wd6 = goss2_decode4_nl4_i8(w1.w),      wd7 = goss2_decode4_nl4_i8(w1.w >> 4);
#pragma unroll
            for (int t = 0; t < TILE_N; ++t) {
                int acc = goss2_sdot4(wd0, lds_a[t][0][lane], 0);
                acc     = goss2_sdot4(wd1, lds_a[t][1][lane], acc);
                acc     = goss2_sdot4(wd2, lds_a[t][2][lane], acc);
                acc     = goss2_sdot4(wd3, lds_a[t][3][lane], acc);
                acc     = goss2_sdot4(wd4, lds_a[t][4][lane], acc);
                acc     = goss2_sdot4(wd5, lds_a[t][5][lane], acc);
                acc     = goss2_sdot4(wd6, lds_a[t][6][lane], acc);
                acc     = goss2_sdot4(wd7, lds_a[t][7][lane], acc);
                sum1[t] = fmaf(static_cast<float>(acc), dw1, sum1[t]);
            }
        }
        goss2_lds_barrier();
    }
#pragma unroll
    for (int t = 0; t < TILE_N; ++t) {
        sum0[t] = warp_reduce_sum32(sum0[t]);
        sum1[t] = warp_reduce_sum32(sum1[t]);
        if (lane == 0 && t < N) {
            const float da = D_a[t] * kInv127;
            if (r0 < M) C[static_cast<size_t>(t) * M + r0] = sum0[t] * da;
            if (r1 < M) C[static_cast<size_t>(t) * M + r1] = sum1[t] * da;
        }
    }
}

template <bool CHECK_BOUNDS>
__global__ __launch_bounds__(64, 4)
void goss2_gemm_nl4_i8_32x32_kernel(
        const uint32_t * __restrict__ W4,
        const int32_t * __restrict__  A8,
        const __half * __restrict__   D_wg,
        const float * __restrict__    D_a,
        float * __restrict__          C,
        const int M, const int N, const int K) {
    constexpr int BM = 32, BN = 32, BK4 = 32;
    constexpr float kInv127 = 1.0f / 127.0f;
    __shared__ int32_t lds_w[BK4][36];
    __shared__ int32_t lds_a[BK4][36];

    const int bm   = blockIdx.x * BM;
    const int bn   = blockIdx.y * BN;
    const int tid  = threadIdx.x;
    const int ty   = tid >> 3;
    const int tx   = tid & 7;
    const int K8   = K >> 3;
    const int K4   = K >> 2;
    const int ngrp = K >> 8;

    const int wr  = tid >> 2;      // 0..15
    const int wk8 = (tid & 3) * 4; // 0, 4, 8, 12
    const int wk4 = (tid & 3) * 8; // 0, 8, 16, 24

    const uint4 * gW0 = reinterpret_cast<const uint4 *>(W4 + static_cast<size_t>(bm + wr)      * K8 + wk8);
    const uint4 * gW1 = reinterpret_cast<const uint4 *>(W4 + static_cast<size_t>(bm + 16 + wr) * K8 + wk8);
    const int4  * gA0 = reinterpret_cast<const int4  *>(A8 + static_cast<size_t>(bn + wr)      * K4 + wk4);
    const int4  * gA1 = reinterpret_cast<const int4  *>(A8 + static_cast<size_t>(bn + 16 + wr) * K4 + wk4);

    const bool w0_ok = !CHECK_BOUNDS || (bm + wr < M);
    const bool w1_ok = !CHECK_BOUNDS || (bm + 16 + wr < M);
    const bool a0_ok = !CHECK_BOUNDS || (bn + wr < N);
    const bool a1_ok = !CHECK_BOUNDS || (bn + 16 + wr < N);

    float acc_f[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc_f[r][c] = 0.0f;

#pragma unroll 1
    for (int grp = 0; grp < ngrp; ++grp) {
        int tmp[4][4];
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c) tmp[r][c] = 0;

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int off_w = (grp * 2 + sub) * 4;
            const int off_a = (grp * 2 + sub) * 8;
            const uint4 wp0 = w0_ok ? gW0[off_w] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 wp1 = w1_ok ? gW1[off_w] : make_uint4(0u, 0u, 0u, 0u);
            const int4  ap0 = a0_ok ? gA0[off_a + 0] : make_int4(0, 0, 0, 0);
            const int4  ap1 = a0_ok ? gA0[off_a + 1] : make_int4(0, 0, 0, 0);
            const int4  ap2 = a1_ok ? gA1[off_a + 0] : make_int4(0, 0, 0, 0);
            const int4  ap3 = a1_ok ? gA1[off_a + 1] : make_int4(0, 0, 0, 0);

            lds_w[wk4 + 0][wr]      = w0_ok ? goss2_decode4_nl4_i8(wp0.x)      : 0;
            lds_w[wk4 + 1][wr]      = w0_ok ? goss2_decode4_nl4_i8(wp0.x >> 4) : 0;
            lds_w[wk4 + 2][wr]      = w0_ok ? goss2_decode4_nl4_i8(wp0.y)      : 0;
            lds_w[wk4 + 3][wr]      = w0_ok ? goss2_decode4_nl4_i8(wp0.y >> 4) : 0;
            lds_w[wk4 + 4][wr]      = w0_ok ? goss2_decode4_nl4_i8(wp0.z)      : 0;
            lds_w[wk4 + 5][wr]      = w0_ok ? goss2_decode4_nl4_i8(wp0.z >> 4) : 0;
            lds_w[wk4 + 6][wr]      = w0_ok ? goss2_decode4_nl4_i8(wp0.w)      : 0;
            lds_w[wk4 + 7][wr]      = w0_ok ? goss2_decode4_nl4_i8(wp0.w >> 4) : 0;

            lds_w[wk4 + 0][16 + wr] = w1_ok ? goss2_decode4_nl4_i8(wp1.x)      : 0;
            lds_w[wk4 + 1][16 + wr] = w1_ok ? goss2_decode4_nl4_i8(wp1.x >> 4) : 0;
            lds_w[wk4 + 2][16 + wr] = w1_ok ? goss2_decode4_nl4_i8(wp1.y)      : 0;
            lds_w[wk4 + 3][16 + wr] = w1_ok ? goss2_decode4_nl4_i8(wp1.y >> 4) : 0;
            lds_w[wk4 + 4][16 + wr] = w1_ok ? goss2_decode4_nl4_i8(wp1.z)      : 0;
            lds_w[wk4 + 5][16 + wr] = w1_ok ? goss2_decode4_nl4_i8(wp1.z >> 4) : 0;
            lds_w[wk4 + 6][16 + wr] = w1_ok ? goss2_decode4_nl4_i8(wp1.w)      : 0;
            lds_w[wk4 + 7][16 + wr] = w1_ok ? goss2_decode4_nl4_i8(wp1.w >> 4) : 0;

            lds_a[wk4 + 0][wr]      = ap0.x; lds_a[wk4 + 1][wr]      = ap0.y;
            lds_a[wk4 + 2][wr]      = ap0.z; lds_a[wk4 + 3][wr]      = ap0.w;
            lds_a[wk4 + 4][wr]      = ap1.x; lds_a[wk4 + 5][wr]      = ap1.y;
            lds_a[wk4 + 6][wr]      = ap1.z; lds_a[wk4 + 7][wr]      = ap1.w;

            lds_a[wk4 + 0][16 + wr] = ap2.x; lds_a[wk4 + 1][16 + wr] = ap2.y;
            lds_a[wk4 + 2][16 + wr] = ap2.z; lds_a[wk4 + 3][16 + wr] = ap2.w;
            lds_a[wk4 + 4][16 + wr] = ap3.x; lds_a[wk4 + 5][16 + wr] = ap3.y;
            lds_a[wk4 + 6][16 + wr] = ap3.z; lds_a[wk4 + 7][16 + wr] = ap3.w;
            goss2_lds_barrier();

#pragma unroll 4
            for (int k = 0; k < BK4; ++k) {
                const int4 w0 = *reinterpret_cast<const int4 *>(&lds_w[k][ty * 4]);
                const int4 a0 = *reinterpret_cast<const int4 *>(&lds_a[k][tx * 4]);
                const int wv[4] = {w0.x, w0.y, w0.z, w0.w};
                const int av[4] = {a0.x, a0.y, a0.z, a0.w};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        tmp[r][c] = goss2_sdot4(wv[r], av[c], tmp[r][c]);
                    }
                }
            }
            goss2_lds_barrier();
        }

        float dw[4];
        if constexpr (!CHECK_BOUNDS) {
            const __half2 * dwp = reinterpret_cast<const __half2 *>(D_wg + static_cast<size_t>(grp) * M + bm + ty * 4);
            const float2 f0 = __half22float2(dwp[0]), f1 = __half22float2(dwp[1]);
            dw[0] = f0.x; dw[1] = f0.y; dw[2] = f1.x; dw[3] = f1.y;
        } else {
            const __half * dbase = D_wg + static_cast<size_t>(grp) * M;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row = bm + ty * 4 + r;
                dw[r] = (row < M) ? __half2float(dbase[row]) : 0.0f;
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc_f[r][c] = fmaf(static_cast<float>(tmp[r][c]), dw[r], acc_f[r][c]);
            }
        }
    }

    float da[4];
    if constexpr (!CHECK_BOUNDS) {
        const float4 da0 = *reinterpret_cast<const float4 *>(D_a + bn + tx * 4);
        da[0] = da0.x * kInv127; da[1] = da0.y * kInv127;
        da[2] = da0.z * kInv127; da[3] = da0.w * kInv127;
    } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int col = bn + tx * 4 + c;
            da[c] = (col < N) ? (D_a[col] * kInv127) : 0.0f;
        }
    }

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int col = bn + tx * 4 + c;
        if (!CHECK_BOUNDS || col < N) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row = bm + ty * 4 + r;
                if (!CHECK_BOUNDS || row < M) {
                    C[static_cast<size_t>(col) * M + row] = acc_f[r][c] * da[c];
                }
            }
        }
    }
}

// Body is shared by two launch configurations; KUNROLL is the only difference, so both compute
// the same integer accumulation order (bit-exact) and differ only in register pressure/occupancy.
template <int KUNROLL>
__device__ __forceinline__ void goss2_gemm_nl4_i8_128x64_body(
        const uint32_t * __restrict__ W4,
        const int32_t * __restrict__  A8,
        const __half * __restrict__   D_wg,
        const float * __restrict__    D_a,
        float * __restrict__          C,
        const int M, const int N, const int K) {
    constexpr int BM = 128, BN = 64, BK4 = 32, SW = 132, SA = 68, TPG = 2;
    constexpr float kInv127 = 1.0f / 127.0f;
    (void)N;
    __shared__ int32_t lds_w[BK4][SW];
    __shared__ int32_t lds_a[BK4][SA];

    int bm_idx, bn_idx;
    goss::swizzle_tile(bm_idx, bn_idx, gridDim.x, gridDim.y);
    const int bm = bm_idx * BM, bn = bn_idx * BN;
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    const int K8 = K >> 3, K4 = K >> 2, ngrp = K >> 8;

    const int ld_r  = tid >> 2;
    const int ld_k8 = (tid & 3) * 4;
    const int ld_k4 = (tid & 3) * 8;
    const uint4 * gW0 = reinterpret_cast<const uint4 *>(W4 + static_cast<size_t>(bm + ld_r)      * K8 + ld_k8);
    const uint4 * gW1 = reinterpret_cast<const uint4 *>(W4 + static_cast<size_t>(bm + 64 + ld_r) * K8 + ld_k8);
    const int4  * gA  = reinterpret_cast<const int4  *>(A8 + static_cast<size_t>(bn + ld_r)      * K4 + ld_k4);

    float acc_f[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc_f[r][c] = 0.0f;

#pragma unroll 1
    for (int grp = 0; grp < ngrp; ++grp) {
        int tmp[8][4];
#pragma unroll
        for (int r = 0; r < 8; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c) tmp[r][c] = 0;

#pragma unroll
        for (int sub = 0; sub < TPG; ++sub) {
            const int off_w = (grp * TPG + sub) * 4;
            const int off_a = (grp * TPG + sub) * 8;
            const uint4 wp0 = gW0[off_w];
            const uint4 wp1 = gW1[off_w];
            const int4  ap0 = gA[off_a + 0];
            const int4  ap1 = gA[off_a + 1];

            lds_w[ld_k4 + 0][ld_r]      = goss2_decode4_nl4_i8(wp0.x);
            lds_w[ld_k4 + 1][ld_r]      = goss2_decode4_nl4_i8(wp0.x >> 4);
            lds_w[ld_k4 + 2][ld_r]      = goss2_decode4_nl4_i8(wp0.y);
            lds_w[ld_k4 + 3][ld_r]      = goss2_decode4_nl4_i8(wp0.y >> 4);
            lds_w[ld_k4 + 4][ld_r]      = goss2_decode4_nl4_i8(wp0.z);
            lds_w[ld_k4 + 5][ld_r]      = goss2_decode4_nl4_i8(wp0.z >> 4);
            lds_w[ld_k4 + 6][ld_r]      = goss2_decode4_nl4_i8(wp0.w);
            lds_w[ld_k4 + 7][ld_r]      = goss2_decode4_nl4_i8(wp0.w >> 4);

            lds_w[ld_k4 + 0][64 + ld_r] = goss2_decode4_nl4_i8(wp1.x);
            lds_w[ld_k4 + 1][64 + ld_r] = goss2_decode4_nl4_i8(wp1.x >> 4);
            lds_w[ld_k4 + 2][64 + ld_r] = goss2_decode4_nl4_i8(wp1.y);
            lds_w[ld_k4 + 3][64 + ld_r] = goss2_decode4_nl4_i8(wp1.y >> 4);
            lds_w[ld_k4 + 4][64 + ld_r] = goss2_decode4_nl4_i8(wp1.z);
            lds_w[ld_k4 + 5][64 + ld_r] = goss2_decode4_nl4_i8(wp1.z >> 4);
            lds_w[ld_k4 + 6][64 + ld_r] = goss2_decode4_nl4_i8(wp1.w);
            lds_w[ld_k4 + 7][64 + ld_r] = goss2_decode4_nl4_i8(wp1.w >> 4);

            lds_a[ld_k4 + 0][ld_r] = ap0.x; lds_a[ld_k4 + 1][ld_r] = ap0.y;
            lds_a[ld_k4 + 2][ld_r] = ap0.z; lds_a[ld_k4 + 3][ld_r] = ap0.w;
            lds_a[ld_k4 + 4][ld_r] = ap1.x; lds_a[ld_k4 + 5][ld_r] = ap1.y;
            lds_a[ld_k4 + 6][ld_r] = ap1.z; lds_a[ld_k4 + 7][ld_r] = ap1.w;
            goss2_lds_barrier();

#pragma unroll 1
            for (int k0 = 0; k0 < BK4; k0 += KUNROLL) {
#pragma unroll
              for (int ki = 0; ki < KUNROLL; ++ki) {
                const int k = k0 + ki;
                const int4 w0 = *reinterpret_cast<const int4 *>(&lds_w[k][ty * 4]);
                const int4 w1 = *reinterpret_cast<const int4 *>(&lds_w[k][64 + ty * 4]);
                const int4 av = *reinterpret_cast<const int4 *>(&lds_a[k][tx * 4]);
                const int wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                const int aa[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
                for (int r = 0; r < 8; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        tmp[r][c] = goss2_sdot4(wv[r], aa[c], tmp[r][c]);
              }
            }
            goss2_lds_barrier();
        }
        const __half2 * dw_p0 = reinterpret_cast<const __half2 *>(D_wg + static_cast<size_t>(grp) * M + bm + ty * 4);
        const __half2 * dw_p1 = reinterpret_cast<const __half2 *>(D_wg + static_cast<size_t>(grp) * M + bm + 64 + ty * 4);
        const float2 f0 = __half22float2(dw_p0[0]), f1 = __half22float2(dw_p0[1]);
        const float2 f2 = __half22float2(dw_p1[0]), f3 = __half22float2(dw_p1[1]);
        const float dw[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
#pragma unroll
        for (int r = 0; r < 8; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c)
                acc_f[r][c] = fmaf(static_cast<float>(tmp[r][c]), dw[r], acc_f[r][c]);
    }
    const float4 da0 = *reinterpret_cast<const float4 *>(D_a + bn + tx * 4);
    const float da[4] = {da0.x * kInv127, da0.y * kInv127, da0.z * kInv127, da0.w * kInv127};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int col = bn + tx * 4 + c;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            C[static_cast<size_t>(col) * M + bm + ty * 4 + r]      = acc_f[r][c]     * da[c];
            C[static_cast<size_t>(col) * M + bm + 64 + ty * 4 + r] = acc_f[r + 4][c] * da[c];
        }
    }
}

__global__ __attribute__((amdgpu_waves_per_eu(6, 6))) __launch_bounds__(256)
void goss2_gemm_nl4_i8_128x64_kernel(
        const uint32_t * __restrict__ W4,
        const int32_t * __restrict__  A8,
        const __half * __restrict__   D_wg,
        const float * __restrict__    D_a,
        float * __restrict__          C,
        const int M, const int N, const int K) {
    goss2_gemm_nl4_i8_128x64_body<4>(W4, A8, D_wg, D_a, C, M, N, K);
}

// Opt-in variant (BW-4 / lane 2): K-loop unrolled 2 instead of 4 to cut VGPRs from 143 to <=128 and
// let a second 256-thread block co-reside. Same math, same accumulation order as the kernel above.
__global__ __launch_bounds__(256, 2)
void goss2_gemm_nl4_i8_128x64_u2_kernel(
        const uint32_t * __restrict__ W4,
        const int32_t * __restrict__  A8,
        const __half * __restrict__   D_wg,
        const float * __restrict__    D_a,
        float * __restrict__          C,
        const int M, const int N, const int K) {
    goss2_gemm_nl4_i8_128x64_body<2>(W4, A8, D_wg, D_a, C, M, N, K);
}

// Opt-in variant (PENDING de1ab826): 128x64 tile with XOR-swizzled LDS (SW=128, SA=64)
// eliminating the 4-way LDS write bank conflicts (8*132 == 0 mod 32) while keeping int4 read alignment.
__global__ __attribute__((amdgpu_waves_per_eu(6, 6))) __launch_bounds__(256)
void goss2_gemm_nl4_i8_128x64_swiz_kernel(
        const uint32_t * __restrict__ W4,
        const int32_t * __restrict__  A8,
        const __half * __restrict__   D_wg,
        const float * __restrict__    D_a,
        float * __restrict__          C,
        const int M, const int N, const int K) {
    constexpr int BM = 128, BN = 64, BK4 = 32, SW = 128, SA = 64, TPG = 2;
    constexpr float kInv127 = 1.0f / 127.0f;
    (void)N;
    __shared__ int32_t lds_w[BK4][SW];
    __shared__ int32_t lds_a[BK4][SA];

    int bm_idx, bn_idx;
    goss::swizzle_tile(bm_idx, bn_idx, gridDim.x, gridDim.y);
    const int bm = bm_idx * BM, bn = bn_idx * BN;
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;
    const int K8 = K >> 3, K4 = K >> 2, ngrp = K >> 8;

    const int ld_r  = tid >> 2;
    const int ld_k8 = (tid & 3) * 4;
    const int ld_k4 = (tid & 3) * 8;
    const int sw_r0 = ld_r ^ ld_k4;
    const int sw_r1 = 64 + sw_r0;
    const uint4 * gW0 = reinterpret_cast<const uint4 *>(W4 + static_cast<size_t>(bm + ld_r)      * K8 + ld_k8);
    const uint4 * gW1 = reinterpret_cast<const uint4 *>(W4 + static_cast<size_t>(bm + 64 + ld_r) * K8 + ld_k8);
    const int4  * gA  = reinterpret_cast<const int4  *>(A8 + static_cast<size_t>(bn + ld_r)      * K4 + ld_k4);

    float acc_f[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc_f[r][c] = 0.0f;

#pragma unroll 1
    for (int grp = 0; grp < ngrp; ++grp) {
        int tmp[8][4];
#pragma unroll
        for (int r = 0; r < 8; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c) tmp[r][c] = 0;

#pragma unroll
        for (int sub = 0; sub < TPG; ++sub) {
            const int off_w = (grp * TPG + sub) * 4;
            const int off_a = (grp * TPG + sub) * 8;
            const uint4 wp0 = gW0[off_w];
            const uint4 wp1 = gW1[off_w];
            const int4  ap0 = gA[off_a + 0];
            const int4  ap1 = gA[off_a + 1];

            lds_w[ld_k4 + 0][sw_r0] = goss2_decode4_nl4_i8(wp0.x);
            lds_w[ld_k4 + 1][sw_r0] = goss2_decode4_nl4_i8(wp0.x >> 4);
            lds_w[ld_k4 + 2][sw_r0] = goss2_decode4_nl4_i8(wp0.y);
            lds_w[ld_k4 + 3][sw_r0] = goss2_decode4_nl4_i8(wp0.y >> 4);
            lds_w[ld_k4 + 4][sw_r0] = goss2_decode4_nl4_i8(wp0.z);
            lds_w[ld_k4 + 5][sw_r0] = goss2_decode4_nl4_i8(wp0.z >> 4);
            lds_w[ld_k4 + 6][sw_r0] = goss2_decode4_nl4_i8(wp0.w);
            lds_w[ld_k4 + 7][sw_r0] = goss2_decode4_nl4_i8(wp0.w >> 4);

            lds_w[ld_k4 + 0][sw_r1] = goss2_decode4_nl4_i8(wp1.x);
            lds_w[ld_k4 + 1][sw_r1] = goss2_decode4_nl4_i8(wp1.x >> 4);
            lds_w[ld_k4 + 2][sw_r1] = goss2_decode4_nl4_i8(wp1.y);
            lds_w[ld_k4 + 3][sw_r1] = goss2_decode4_nl4_i8(wp1.y >> 4);
            lds_w[ld_k4 + 4][sw_r1] = goss2_decode4_nl4_i8(wp1.z);
            lds_w[ld_k4 + 5][sw_r1] = goss2_decode4_nl4_i8(wp1.z >> 4);
            lds_w[ld_k4 + 6][sw_r1] = goss2_decode4_nl4_i8(wp1.w);
            lds_w[ld_k4 + 7][sw_r1] = goss2_decode4_nl4_i8(wp1.w >> 4);

            lds_a[ld_k4 + 0][sw_r0] = ap0.x; lds_a[ld_k4 + 1][sw_r0] = ap0.y;
            lds_a[ld_k4 + 2][sw_r0] = ap0.z; lds_a[ld_k4 + 3][sw_r0] = ap0.w;
            lds_a[ld_k4 + 4][sw_r0] = ap1.x; lds_a[ld_k4 + 5][sw_r0] = ap1.y;
            lds_a[ld_k4 + 6][sw_r0] = ap1.z; lds_a[ld_k4 + 7][sw_r0] = ap1.w;
            goss2_lds_barrier();

#pragma unroll 1
            for (int k0 = 0; k0 < BK4; k0 += 4) {
#pragma unroll
              for (int ki = 0; ki < 4; ++ki) {
                const int k  = k0 + ki;
                const int sw = k & 24;
                const int4 w0 = *reinterpret_cast<const int4 *>(&lds_w[k][(ty * 4) ^ sw]);
                const int4 w1 = *reinterpret_cast<const int4 *>(&lds_w[k][(64 + ty * 4) ^ sw]);
                const int4 av = *reinterpret_cast<const int4 *>(&lds_a[k][(tx * 4) ^ sw]);
                const int wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                const int aa[4] = {av.x, av.y, av.z, av.w};
#pragma unroll
                for (int r = 0; r < 8; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        tmp[r][c] = goss2_sdot4(wv[r], aa[c], tmp[r][c]);
              }
            }
            goss2_lds_barrier();
        }
        const __half2 * dw_p0 = reinterpret_cast<const __half2 *>(D_wg + static_cast<size_t>(grp) * M + bm + ty * 4);
        const __half2 * dw_p1 = reinterpret_cast<const __half2 *>(D_wg + static_cast<size_t>(grp) * M + bm + 64 + ty * 4);
        const float2 f0 = __half22float2(dw_p0[0]), f1 = __half22float2(dw_p0[1]);
        const float2 f2 = __half22float2(dw_p1[0]), f3 = __half22float2(dw_p1[1]);
        const float dw[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
#pragma unroll
        for (int r = 0; r < 8; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c)
                acc_f[r][c] = fmaf(static_cast<float>(tmp[r][c]), dw[r], acc_f[r][c]);
    }
    const float4 da0 = *reinterpret_cast<const float4 *>(D_a + bn + tx * 4);
    const float da[4] = {da0.x * kInv127, da0.y * kInv127, da0.z * kInv127, da0.w * kInv127};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int col = bn + tx * 4 + c;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            C[static_cast<size_t>(col) * M + bm + ty * 4 + r]      = acc_f[r][c]     * da[c];
            C[static_cast<size_t>(col) * M + bm + 64 + ty * 4 + r] = acc_f[r + 4][c] * da[c];
        }
    }
}

// Opt-in variant (PENDING de1ab826): 128x32 tile with XOR-swizzled LDS and 4x4 accumulators
// (16 floats + 16 ints) targeting <=128 VGPRs and 2 blocks/CU (8 waves/CU) occupancy.
__global__ __launch_bounds__(256, 2)
void goss2_gemm_nl4_i8_128x32_swiz_kernel(
        const uint32_t * __restrict__ W4,
        const int32_t * __restrict__  A8,
        const __half * __restrict__   D_wg,
        const float * __restrict__    D_a,
        float * __restrict__          C,
        const int M, const int N, const int K) {
    constexpr int BM = 128, BN = 32, BK4 = 32, TPG = 2;
    constexpr float kInv127 = 1.0f / 127.0f;
    (void)N;
    __shared__ int32_t lds_w[BK4][128];
    __shared__ int32_t lds_a[BK4][32];

    int bm_idx, bn_idx;
    goss::swizzle_tile(bm_idx, bn_idx, gridDim.x, gridDim.y);
    const int bm = bm_idx * BM, bn = bn_idx * BN;
    const int tid = threadIdx.x, ty = tid >> 3, tx = tid & 7;
    const int K8 = K >> 3, K4 = K >> 2, ngrp = K >> 8;

    const int ld_r  = tid >> 2;
    const int ld_k8 = (tid & 3) * 4;
    const int ld_k4 = (tid & 3) * 8;
    const int sw_r0 = ld_r ^ ld_k4;
    const int sw_r1 = 64 + sw_r0;
    const uint4 * gW0 = reinterpret_cast<const uint4 *>(W4 + static_cast<size_t>(bm + ld_r)      * K8 + ld_k8);
    const uint4 * gW1 = reinterpret_cast<const uint4 *>(W4 + static_cast<size_t>(bm + 64 + ld_r) * K8 + ld_k8);

    const int a_r   = tid >> 3;
    const int a_k4  = (tid & 7) * 4;
    const int sw_a  = a_r ^ a_k4;
    const int4 * gA = reinterpret_cast<const int4 *>(A8 + static_cast<size_t>(bn + a_r) * K4 + a_k4);

    float acc_f[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc_f[r][c] = 0.0f;

#pragma unroll 1
    for (int grp = 0; grp < ngrp; ++grp) {
        int tmp[4][4];
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c) tmp[r][c] = 0;

#pragma unroll
        for (int sub = 0; sub < TPG; ++sub) {
            const int off_w = (grp * TPG + sub) * 4;
            const int off_a = (grp * TPG + sub) * 8;
            const uint4 wp0 = gW0[off_w];
            const uint4 wp1 = gW1[off_w];
            const int4  ap  = gA[off_a];

            lds_w[ld_k4 + 0][sw_r0] = goss2_decode4_nl4_i8(wp0.x);
            lds_w[ld_k4 + 1][sw_r0] = goss2_decode4_nl4_i8(wp0.x >> 4);
            lds_w[ld_k4 + 2][sw_r0] = goss2_decode4_nl4_i8(wp0.y);
            lds_w[ld_k4 + 3][sw_r0] = goss2_decode4_nl4_i8(wp0.y >> 4);
            lds_w[ld_k4 + 4][sw_r0] = goss2_decode4_nl4_i8(wp0.z);
            lds_w[ld_k4 + 5][sw_r0] = goss2_decode4_nl4_i8(wp0.z >> 4);
            lds_w[ld_k4 + 6][sw_r0] = goss2_decode4_nl4_i8(wp0.w);
            lds_w[ld_k4 + 7][sw_r0] = goss2_decode4_nl4_i8(wp0.w >> 4);

            lds_w[ld_k4 + 0][sw_r1] = goss2_decode4_nl4_i8(wp1.x);
            lds_w[ld_k4 + 1][sw_r1] = goss2_decode4_nl4_i8(wp1.x >> 4);
            lds_w[ld_k4 + 2][sw_r1] = goss2_decode4_nl4_i8(wp1.y);
            lds_w[ld_k4 + 3][sw_r1] = goss2_decode4_nl4_i8(wp1.y >> 4);
            lds_w[ld_k4 + 4][sw_r1] = goss2_decode4_nl4_i8(wp1.z);
            lds_w[ld_k4 + 5][sw_r1] = goss2_decode4_nl4_i8(wp1.z >> 4);
            lds_w[ld_k4 + 6][sw_r1] = goss2_decode4_nl4_i8(wp1.w);
            lds_w[ld_k4 + 7][sw_r1] = goss2_decode4_nl4_i8(wp1.w >> 4);

            lds_a[a_k4 + 0][sw_a] = ap.x;
            lds_a[a_k4 + 1][sw_a] = ap.y;
            lds_a[a_k4 + 2][sw_a] = ap.z;
            lds_a[a_k4 + 3][sw_a] = ap.w;
            goss2_lds_barrier();

#pragma unroll 1
            for (int k0 = 0; k0 < BK4; k0 += 4) {
#pragma unroll
              for (int ki = 0; ki < 4; ++ki) {
                const int k       = k0 + ki;
                const int sw_w    = k & 24;
                const int sw_a_rd = k & 28;
                const int4 wv4 = *reinterpret_cast<const int4 *>(&lds_w[k][(ty * 4) ^ sw_w]);
                const int4 av4 = *reinterpret_cast<const int4 *>(&lds_a[k][(tx * 4) ^ sw_a_rd]);
                const int wv[4] = {wv4.x, wv4.y, wv4.z, wv4.w};
                const int aa[4] = {av4.x, av4.y, av4.z, av4.w};
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        tmp[r][c] = goss2_sdot4(wv[r], aa[c], tmp[r][c]);
              }
            }
            goss2_lds_barrier();
        }
        const __half2 * dw_p = reinterpret_cast<const __half2 *>(D_wg + static_cast<size_t>(grp) * M + bm + ty * 4);
        const float2 f0 = __half22float2(dw_p[0]), f1 = __half22float2(dw_p[1]);
        const float dw[4] = {f0.x, f0.y, f1.x, f1.y};
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c)
                acc_f[r][c] = fmaf(static_cast<float>(tmp[r][c]), dw[r], acc_f[r][c]);
    }
    const float4 da0 = *reinterpret_cast<const float4 *>(D_a + bn + tx * 4);
    const float da[4] = {da0.x * kInv127, da0.y * kInv127, da0.z * kInv127, da0.w * kInv127};
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int col = bn + tx * 4 + c;
#pragma unroll
        for (int r = 0; r < 4; ++r)
            C[static_cast<size_t>(col) * M + bm + ty * 4 + r] = acc_f[r][c] * da[c];
    }
}

// =============================================================================
// Stage 3c: Variable-Depth Loop Mixer & SDMA-Streamed FP16 LoRA (3 kernels)
// =============================================================================
__global__ __launch_bounds__(256, 4)
void goss2_loop_mix_residual_kernel(
        const float * __restrict__ d_hidden_in,
        const float * __restrict__ d_block_out,
        const float * __restrict__ d_loop_entry,
        float * __restrict__       d_out,
        const float                alpha,
        const float                beta,
        const size_t               total_elems) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_elems) return;
    const float recur = d_hidden_in[idx] + d_block_out[idx];
    if (beta != 0.0f && d_loop_entry != nullptr) {
        d_out[idx] = fmaf(alpha, recur, beta * d_loop_entry[idx]);
    } else {
        d_out[idx] = alpha * recur;
    }
}

// Z[N, R] = X[N, D] @ A[R, D]^T  (A is [R, D] FP16, D % 4 == 0)
// Grid: dim3(R, N), Block: 256
__global__ __launch_bounds__(256, 4)
void goss2_lora_down_fp16_kernel(
        const float * __restrict__  X,
        const __half * __restrict__ A,
        float * __restrict__        Z,
        const int                   R,
        const int                   D) {
    const int r    = blockIdx.x;
    const int n    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float4 * x4 = reinterpret_cast<const float4 *>(X + static_cast<size_t>(n) * D);
    const uint2  * a4 = reinterpret_cast<const uint2  *>(A + static_cast<size_t>(r) * D);
    const int D4 = D >> 2;

    float acc = 0.0f;
    for (int k4 = tid; k4 < D4; k4 += 256) {
        const float4 xv = x4[k4];
        const uint2  aw = a4[k4];
        const float2 a0 = __half22float2(*reinterpret_cast<const __half2 *>(&aw.x));
        const float2 a1 = __half22float2(*reinterpret_cast<const __half2 *>(&aw.y));
        acc = fmaf(xv.x, a0.x, acc);
        acc = fmaf(xv.y, a0.y, acc);
        acc = fmaf(xv.z, a1.x, acc);
        acc = fmaf(xv.w, a1.y, acc);
    }

    acc = warp_reduce_sum32(acc);
    __shared__ float s_w[8];
    if (lane == 0) s_w[warp] = acc;
    goss2_lds_barrier();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        Z[static_cast<size_t>(n) * R + r] = tot;
    }
}

// Y[N, D] += scale * (Z[N, R] @ B[R, D])  (B stored [R, D] FP16 for 100% coalesced reads, R <= 256)
// Grid: dim3((D + 255) / 256, N), Block: 256
__global__ __launch_bounds__(256, 4)
void goss2_lora_up_add_fp16_kernel(
        const float * __restrict__  Z,
        const __half * __restrict__ B,
        float * __restrict__        Y,
        const float                 scale,
        const int                   D,
        const int                   R) {
    const int d   = blockIdx.x * 256 + threadIdx.x;
    const int n   = blockIdx.y;
    const int tid = threadIdx.x;

    __shared__ float s_z[256];
    if (tid < R) {
        s_z[tid] = Z[static_cast<size_t>(n) * R + tid];
    }
    goss2_lds_barrier();

    if (d >= D) return;
    const __half * b_col = B + d;
    float acc = 0.0f;
    for (int r = 0; r < R; ++r) {
        acc = fmaf(s_z[r], __half2float(b_col[static_cast<size_t>(r) * D]), acc);
    }
    Y[static_cast<size_t>(n) * D + d] = fmaf(acc, scale, Y[static_cast<size_t>(n) * D + d]);
}

// =============================================================================
// Stage 3d: MALL-Native <96 MiB Drafter Kernels (7 kernels, all SCR=0)
// =============================================================================
__global__ __launch_bounds__(256, 4)
void goss2_rmsnorm_i8_kernel(
        float * __restrict__       X,
        const float * __restrict__ Res,
        const float * __restrict__ Gamma,
        int32_t * __restrict__     A8,
        float * __restrict__       D_a,
        const int                  N,
        const int                  K) {
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K4   = K >> 2;

    float4 * x4 = reinterpret_cast<float4 *>(X + static_cast<size_t>(col) * K);
    const float4 * r4 = (Res != nullptr) ? reinterpret_cast<const float4 *>(Res + static_cast<size_t>(col) * K) : nullptr;
    const float4 * g4 = (Gamma != nullptr) ? reinterpret_cast<const float4 *>(Gamma) : nullptr;

    __shared__ float s_red[8];

    float inv_rms = 1.0f;
    if (r4 != nullptr || g4 != nullptr) {
        float sum2 = 0.0f;
        for (int k4 = tid; k4 < K4; k4 += 256) {
            float4 xv = x4[k4];
            if (r4 != nullptr) {
                const float4 rv = r4[k4];
                xv.x += rv.x; xv.y += rv.y; xv.z += rv.z; xv.w += rv.w;
                x4[k4] = xv;
            }
            if (g4 != nullptr) {
                sum2 += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
            }
        }
        if (g4 != nullptr) {
            sum2 = goss::warp_reduce_sum<32>(sum2);
            if (lane == 0) s_red[warp] = sum2;
            goss2_lds_barrier();
            float tot2 = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot2 += s_red[w];
            inv_rms = rsqrtf(tot2 * (1.0f / static_cast<float>(K)) + 1e-6f);
            goss2_lds_barrier();
        }
    }

    float amax = 0.0f;
    for (int k4 = tid; k4 < K4; k4 += 256) {
        float4 xv = x4[k4];
        if (g4 != nullptr) {
            const float4 gv = g4[k4];
            xv.x = xv.x * inv_rms * gv.x;
            xv.y = xv.y * inv_rms * gv.y;
            xv.z = xv.z * inv_rms * gv.z;
            xv.w = xv.w * inv_rms * gv.w;
        }
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(xv.x), fabsf(xv.y)), fmaxf(fabsf(xv.z), fabsf(xv.w))));
    }
    amax = goss::warp_reduce_max<32>(amax);
    if (lane == 0) s_red[warp] = amax;
    goss2_lds_barrier();
    float row_amax = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) row_amax = fmaxf(row_amax, s_red[w]);

    const float scale = row_amax * (1.0f / 127.0f);
    const float inv   = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (tid == 0) D_a[col] = scale;

    int32_t * a8_row = A8 + static_cast<size_t>(col) * K4;
    for (int k4 = tid; k4 < K4; k4 += 256) {
        float4 xv = x4[k4];
        if (g4 != nullptr) {
            const float4 gv = g4[k4];
            xv.x = xv.x * inv_rms * gv.x;
            xv.y = xv.y * inv_rms * gv.y;
            xv.z = xv.z * inv_rms * gv.z;
            xv.w = xv.w * inv_rms * gv.w;
        }
        a8_row[k4] = goss::pack4_i8(xv.x, xv.y, xv.z, xv.w, inv);
    }
}

__global__ __launch_bounds__(256, 4)
void goss2_draft_fuse3_norm_i8_kernel(
        const float * __restrict__ h0,
        const float * __restrict__ h1,
        const float * __restrict__ h2,
        const float * __restrict__ w0,
        const float * __restrict__ w1,
        const float * __restrict__ w2,
        int32_t * __restrict__     A8,
        float * __restrict__       D_a,
        const int                  N,
        const int                  d_target) {
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D4   = d_target >> 2;

    const float4 * hs[3] = {
        reinterpret_cast<const float4 *>(h0 + static_cast<size_t>(col) * d_target),
        reinterpret_cast<const float4 *>(h1 + static_cast<size_t>(col) * d_target),
        reinterpret_cast<const float4 *>(h2 + static_cast<size_t>(col) * d_target),
    };
    const float4 * ws[3] = {
        reinterpret_cast<const float4 *>(w0),
        reinterpret_cast<const float4 *>(w1),
        reinterpret_cast<const float4 *>(w2),
    };

    __shared__ float s_red[8];
    float inv_rms[3];
    float amax = 0.0f;

    for (int t = 0; t < 3; ++t) {
        float s2 = 0.0f;
        for (int k4 = tid; k4 < D4; k4 += 256) {
            const float4 xv = hs[t][k4];
            s2 += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        }
        s2 = goss::warp_reduce_sum<32>(s2);
        if (lane == 0) s_red[warp] = s2;
        goss2_lds_barrier();
        float tot2 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot2 += s_red[w];
        inv_rms[t] = rsqrtf(tot2 * (1.0f / static_cast<float>(d_target)) + 1e-6f);
        goss2_lds_barrier();

        for (int k4 = tid; k4 < D4; k4 += 256) {
            const float4 xv = hs[t][k4];
            const float4 wv = ws[t][k4];
            const float ir  = inv_rms[t];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(xv.x * ir * wv.x), fabsf(xv.y * ir * wv.y)),
                                     fmaxf(fabsf(xv.z * ir * wv.z), fabsf(xv.w * ir * wv.w))));
        }
    }

    amax = goss::warp_reduce_max<32>(amax);
    if (lane == 0) s_red[warp] = amax;
    goss2_lds_barrier();
    float row_amax = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) row_amax = fmaxf(row_amax, s_red[w]);

    const float scale = row_amax * (1.0f / 127.0f);
    const float inv   = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (tid == 0) D_a[col] = scale;

    int32_t * a8_row = A8 + static_cast<size_t>(col) * (3 * D4);
    for (int t = 0; t < 3; ++t) {
        const float ir = inv_rms[t];
        for (int k4 = tid; k4 < D4; k4 += 256) {
            const float4 xv = hs[t][k4];
            const float4 wv = ws[t][k4];
            a8_row[t * D4 + k4] = goss::pack4_i8(
                xv.x * ir * wv.x, xv.y * ir * wv.y, xv.z * ir * wv.z, xv.w * ir * wv.w, inv);
        }
    }
}

// Grid: dim3(N), Block: 256 (for D=2048: 1 thread handles 8 elements = 1 uint32 W4 word!)
__global__ __launch_bounds__(256, 4)
void goss2_draft_embed_concat_i8_kernel(
        const float * __restrict__    g_in,
        const uint32_t * __restrict__ d_sids,
        const uint32_t * __restrict__ W4_embed,
        const __half * __restrict__   D_wg_embed,
        const float * __restrict__    oov_embed,
        int32_t * __restrict__        A8,
        float * __restrict__          D_a,
        const int                     N,
        const int                     D,
        const int                     vocab_k) {
    constexpr float kInv127 = 1.0f / 127.0f;
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D8   = D >> 3;
    const int D4   = D >> 2;
    const uint32_t sid = d_sids[col];

    const float4 * g4 = reinterpret_cast<const float4 *>(g_in + static_cast<size_t>(col) * D);

    // For D=2048, D8=256 so each thread covers exactly 1 chunk of 8 elements (general loop handles any D%2048==0).
    float amax = 0.0f;
    for (int k8 = tid; k8 < D8; k8 += 256) {
        const float4 ga = g4[k8 * 2 + 0];
        const float4 gb = g4[k8 * 2 + 1];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(ga.x), fabsf(ga.y)), fmaxf(fabsf(ga.z), fabsf(ga.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(gb.x), fabsf(gb.y)), fmaxf(fabsf(gb.z), fabsf(gb.w))));

        if (sid < static_cast<uint32_t>(vocab_k)) {
            const uint32_t w = W4_embed[static_cast<size_t>(sid) * D8 + k8];
            const int32_t lo = goss2_decode4_nl4_i8(w);
            const int32_t hi = goss2_decode4_nl4_i8(w >> 4);
            const int grp    = k8 >> 5;
            const float s    = __half2float(D_wg_embed[static_cast<size_t>(grp) * vocab_k + sid]) * kInv127;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int8_t b0 = static_cast<int8_t>((lo >> (8 * j)) & 0xFF);
                const int8_t b1 = static_cast<int8_t>((hi >> (8 * j)) & 0xFF);
                amax = fmaxf(amax, fmaxf(fabsf(float(b0) * s), fabsf(float(b1) * s)));
            }
        } else {
            const float4 ea = *reinterpret_cast<const float4 *>(oov_embed + k8 * 8 + 0);
            const float4 eb = *reinterpret_cast<const float4 *>(oov_embed + k8 * 8 + 4);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(ea.x), fabsf(ea.y)), fmaxf(fabsf(ea.z), fabsf(ea.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(eb.x), fabsf(eb.y)), fmaxf(fabsf(eb.z), fabsf(eb.w))));
        }
    }

    __shared__ float s_max[8];
    amax = goss::warp_reduce_max<32>(amax);
    if (lane == 0) s_max[warp] = amax;
    goss2_lds_barrier();
    float row_amax = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) row_amax = fmaxf(row_amax, s_max[w]);

    const float scale = row_amax * kInv127;
    const float inv   = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (tid == 0) D_a[col] = scale;

    int32_t * a8_row = A8 + static_cast<size_t>(col) * (2 * D4);
    for (int k8 = tid; k8 < D8; k8 += 256) {
        const float4 ga = g4[k8 * 2 + 0];
        const float4 gb = g4[k8 * 2 + 1];
        a8_row[k8 * 2 + 0] = goss::pack4_i8(ga.x, ga.y, ga.z, ga.w, inv);
        a8_row[k8 * 2 + 1] = goss::pack4_i8(gb.x, gb.y, gb.z, gb.w, inv);

        if (sid < static_cast<uint32_t>(vocab_k)) {
            const uint32_t w = W4_embed[static_cast<size_t>(sid) * D8 + k8];
            const int32_t lo = goss2_decode4_nl4_i8(w);
            const int32_t hi = goss2_decode4_nl4_i8(w >> 4);
            const int grp    = k8 >> 5;
            const float s    = __half2float(D_wg_embed[static_cast<size_t>(grp) * vocab_k + sid]) * kInv127;
            const float e0 = float(static_cast<int8_t>(lo & 0xFF)) * s;
            const float e1 = float(static_cast<int8_t>((lo >> 8) & 0xFF)) * s;
            const float e2 = float(static_cast<int8_t>((lo >> 16) & 0xFF)) * s;
            const float e3 = float(static_cast<int8_t>((lo >> 24) & 0xFF)) * s;
            const float e4 = float(static_cast<int8_t>(hi & 0xFF)) * s;
            const float e5 = float(static_cast<int8_t>((hi >> 8) & 0xFF)) * s;
            const float e6 = float(static_cast<int8_t>((hi >> 16) & 0xFF)) * s;
            const float e7 = float(static_cast<int8_t>((hi >> 24) & 0xFF)) * s;
            a8_row[D4 + k8 * 2 + 0] = goss::pack4_i8(e0, e1, e2, e3, inv);
            a8_row[D4 + k8 * 2 + 1] = goss::pack4_i8(e4, e5, e6, e7, inv);
        } else {
            const float4 ea = *reinterpret_cast<const float4 *>(oov_embed + k8 * 8 + 0);
            const float4 eb = *reinterpret_cast<const float4 *>(oov_embed + k8 * 8 + 4);
            a8_row[D4 + k8 * 2 + 0] = goss::pack4_i8(ea.x, ea.y, ea.z, ea.w, inv);
            a8_row[D4 + k8 * 2 + 1] = goss::pack4_i8(eb.x, eb.y, eb.z, eb.w, inv);
        }
    }
}

// Grid: dim3(N, n_kv_heads), Block: 64 (hd = 128, NeoX half-split RoPE theta=1e6)
__global__ __launch_bounds__(64, 4)
void goss2_draft_kv_rope_store_kernel(
        const float * __restrict__ d_k,
        const float * __restrict__ d_v,
        __half * __restrict__      d_k_cache,
        __half * __restrict__      d_v_cache,
        const int                  n_kv_heads,
        const int                  head_dim,
        const int                  pos_start,
        const int                  max_ctx) {
    const int t    = blockIdx.x;
    const int hkv  = blockIdx.y;
    const int i    = threadIdx.x; // 0..63
    const int half = head_dim >> 1;
    if (i >= half) return;

    const int pos  = pos_start + t;
    const int slot = pos % max_ctx;
    const float freq = powf(1000000.0f, -static_cast<float>(2 * i) / static_cast<float>(head_dim));
    const float ang  = static_cast<float>(pos) * freq;
    float s, c;
    __sincosf(ang, &s, &c);

    const size_t in_base  = (static_cast<size_t>(t) * n_kv_heads + hkv) * head_dim;
    const size_t out_base = (static_cast<size_t>(slot) * n_kv_heads + hkv) * head_dim;

    const float k0 = d_k[in_base + i];
    const float k1 = d_k[in_base + i + half];
    d_k_cache[out_base + i]        = __float2half(k0 * c - k1 * s);
    d_k_cache[out_base + i + half] = __float2half(k1 * c + k0 * s);

    d_v_cache[out_base + i]        = __float2half(d_v[in_base + i]);
    d_v_cache[out_base + i + half] = __float2half(d_v[in_base + i + half]);
}

// Grid: dim3(n_heads, N), Block: 128 (hd = 128, NeoX RoPE + exact causal FP32 GQA)
__global__ __launch_bounds__(128, 4)
void goss2_draft_gqa_rope_attn_kernel(
        const float * __restrict__  d_q,
        const __half * __restrict__ d_k_cache,
        const __half * __restrict__ d_v_cache,
        float * __restrict__        d_out,
        const int                   n_heads,
        const int                   n_kv_heads,
        const int                   head_dim,
        const int                   pos_start,
        const int                   max_ctx) {
    const int hq   = blockIdx.x;
    const int t    = blockIdx.y;
    const int d    = threadIdx.x; // 0..127
    const int warp = d >> 5;
    const int lane = d & 31;
    const int half = head_dim >> 1;
    const int hkv  = hq / (n_heads / n_kv_heads);
    const int pos  = pos_start + t;

    __shared__ float s_q[128];
    __shared__ float s_red[4];

    const size_t q_base = (static_cast<size_t>(t) * n_heads + hq) * head_dim;
    s_q[d] = d_q[q_base + d];
    goss2_lds_barrier();

    if (d < half) {
        const float freq = powf(1000000.0f, -static_cast<float>(2 * d) / static_cast<float>(head_dim));
        const float ang  = static_cast<float>(pos) * freq;
        float s, c;
        __sincosf(ang, &s, &c);
        const float q0 = s_q[d];
        const float q1 = s_q[d + half];
        s_q[d]        = q0 * c - q1 * s;
        s_q[d + half] = q1 * c + q0 * s;
    }
    goss2_lds_barrier();

    const float qd    = s_q[d];
    const float scale = rsqrtf(static_cast<float>(head_dim));
    const int p_lo    = (pos >= max_ctx) ? (pos - max_ctx + 1) : 0;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc   = 0.0f;

    for (int kp = p_lo; kp <= pos; ++kp) {
        const int slot = kp % max_ctx;
        const size_t kv_off = (static_cast<size_t>(slot) * n_kv_heads + hkv) * head_dim + d;
        const float kd = __half2float(d_k_cache[kv_off]);
        float dot = goss::warp_reduce_sum<32>(qd * kd);
        if (lane == 0) s_red[warp] = dot;
        goss2_lds_barrier();
        const float score = (s_red[0] + s_red[1] + s_red[2] + s_red[3]) * scale;
        goss2_lds_barrier();

        const float m_new = fmaxf(m_max, score);
        const float alpha = __expf(m_max - m_new);
        const float p_w   = __expf(score - m_new);
        const float vd    = __half2float(d_v_cache[kv_off]);
        acc   = fmaf(acc, alpha, p_w * vd);
        l_sum = fmaf(l_sum, alpha, p_w);
        m_max = m_new;
    }

    d_out[q_base + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

__global__ __launch_bounds__(256, 4)
void goss2_draft_swiglu_i8_kernel(
        const float * __restrict__ Gate,
        const float * __restrict__ Up,
        int32_t * __restrict__     A8,
        float * __restrict__       D_a,
        const int                  N,
        const int                  K) {
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K4   = K >> 2;

    const float4 * g4 = reinterpret_cast<const float4 *>(Gate + static_cast<size_t>(col) * K);
    const float4 * u4 = reinterpret_cast<const float4 *>(Up   + static_cast<size_t>(col) * K);

    float amax = 0.0f;
    for (int k4 = tid; k4 < K4; k4 += 256) {
        const float4 gv = g4[k4];
        const float4 uv = u4[k4];
        const float s0 = goss::silu_f32(gv.x) * uv.x;
        const float s1 = goss::silu_f32(gv.y) * uv.y;
        const float s2 = goss::silu_f32(gv.z) * uv.z;
        const float s3 = goss::silu_f32(gv.w) * uv.w;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(s0), fabsf(s1)), fmaxf(fabsf(s2), fabsf(s3))));
    }

    __shared__ float s_max[8];
    amax = goss::warp_reduce_max<32>(amax);
    if (lane == 0) s_max[warp] = amax;
    goss2_lds_barrier();
    float row_amax = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) row_amax = fmaxf(row_amax, s_max[w]);

    const float scale = row_amax * (1.0f / 127.0f);
    const float inv   = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (tid == 0) D_a[col] = scale;

    int32_t * a8_row = A8 + static_cast<size_t>(col) * K4;
    for (int k4 = tid; k4 < K4; k4 += 256) {
        const float4 gv = g4[k4];
        const float4 uv = u4[k4];
        a8_row[k4] = goss::pack4_i8(
            goss::silu_f32(gv.x) * uv.x, goss::silu_f32(gv.y) * uv.y,
            goss::silu_f32(gv.z) * uv.z, goss::silu_f32(gv.w) * uv.w, inv);
    }
}

__global__ __launch_bounds__(256, 4)
void goss2_argmax_f32_kernel(
        const float * __restrict__ d_logits,
        uint32_t * __restrict__    d_out_idx,
        const int                  V) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float best_v = -1e38f;
    uint32_t best_i = 0u;
    for (int i = tid; i < V; i += 256) {
        const float v = d_logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = static_cast<uint32_t>(i);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const uint32_t oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float    s_val[8];
    __shared__ uint32_t s_idx[8];
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    goss2_lds_barrier();

    if (tid == 0) {
        float fv = s_val[0];
        uint32_t fi = s_idx[0];
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
                fv = s_val[w];
                fi = s_idx[w];
            }
        }
        *d_out_idx = fi;
    }
}

// =============================================================================
// BW-1: 6-Warp (192-thread) LDS-Resident GQA-Grouped FlashDecoding (Q8Q8)
//       Grid: dim3(split_k, n_kv_heads, n), Block: 192
// =============================================================================
__global__ __launch_bounds__(192, 2)
void goss2_gqa_attn_paged_q8q8_flash6_kernel(
        const float * __restrict__                d_q_rope,
        const goss::GossKvPageQ8Q8 * __restrict__ pool_pages,
        const int2 * __restrict__                 active_pages,
        float * __restrict__                      splitk_buf,
        const int                                 n_heads,
        const int                                 n_kv_heads,
        const int                                 pool_pages_per_head,
        const int                                 pos_start,
        const int                                 n_sel_pages,
        const int                                 max_sel_pages,
        const int                                 split_k) {
    constexpr float kKqScale = 0.0625f;
    constexpr int   kStride  = 258;
    const int sp   = blockIdx.x;
    const int hkv  = blockIdx.y;
    const int tq   = blockIdx.z;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pq   = pos_start + tq;
    const int hq   = hkv * 6 + warp;
    const int grp32 = lane >> 2;

    const float * q_ptr = d_q_rope + (static_cast<size_t>(tq) * n_heads + hq) * 256 + lane * 8;
    const float4 q4_0   = *reinterpret_cast<const float4 *>(q_ptr + 0);
    const float4 q4_1   = *reinterpret_cast<const float4 *>(q_ptr + 4);
    const float q_r[8]  = {
        q4_0.x * kKqScale, q4_0.y * kKqScale, q4_0.z * kKqScale, q4_0.w * kKqScale,
        q4_1.x * kKqScale, q4_1.y * kKqScale, q4_1.z * kKqScale, q4_1.w * kKqScale
    };

    float m_i = -1e38f;
    float l_i = 0.0f;
    float o_r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    __shared__ int2  s_k[16][32];
    __shared__ int2  s_v[16][32];
    __shared__ float s_ks[16][8];
    __shared__ float s_vs[16][8];

    const goss::GossKvPageQ8Q8 * pool_head_base = pool_pages + static_cast<size_t>(hkv) * pool_pages_per_head;
    const int2 * plist = active_pages + (static_cast<size_t>(tq) * n_kv_heads + hkv) * max_sel_pages;

    for (int p = sp; p < n_sel_pages; p += split_k) {
        const int2 entry = plist[p];
        if (entry.x < 0) continue;
        const int base_tk = entry.y * 64;
        if (base_tk > pq) continue;
        const goss::GossKvPageQ8Q8 * pg = pool_head_base + entry.x;

        for (int t0 = 0; t0 < 64; t0 += 16) {
            if (base_tk + t0 > pq) break;
            const int2 * k2_src = reinterpret_cast<const int2 *>(pg->k_q + t0 * 256);
            const int2 * v2_src = reinterpret_cast<const int2 *>(pg->v_q8 + t0 * 256);
            for (int idx = tid; idx < 512; idx += 192) {
                s_k[idx >> 5][idx & 31] = k2_src[idx];
                s_v[idx >> 5][idx & 31] = v2_src[idx];
            }
            if (tid < 128) {
                s_ks[tid >> 3][tid & 7] = __half2float(pg->k_d[t0 * 8 + tid]);
                s_vs[tid >> 3][tid & 7] = __half2float(pg->v_d[t0 * 8 + tid]);
            }
            goss2_lds_barrier();

            const int rem   = pq - (base_tk + t0) + 1;
            const int t_cnt = (rem < 16) ? rem : 16;
            for (int ti = 0; ti < t_cnt; ++ti) {
                const int2 kp      = s_k[ti][lane];
                const float ks     = s_ks[ti][grp32];
                const uint32_t kp0 = static_cast<uint32_t>(kp.x);
                const uint32_t kp1 = static_cast<uint32_t>(kp.y);
                float dot = 0.0f;
                dot += q_r[0] * static_cast<float>(static_cast<int8_t>(kp0 & 0xFFu));
                dot += q_r[1] * static_cast<float>(static_cast<int8_t>((kp0 >> 8) & 0xFFu));
                dot += q_r[2] * static_cast<float>(static_cast<int8_t>((kp0 >> 16) & 0xFFu));
                dot += q_r[3] * static_cast<float>(static_cast<int8_t>((kp0 >> 24) & 0xFFu));
                dot += q_r[4] * static_cast<float>(static_cast<int8_t>(kp1 & 0xFFu));
                dot += q_r[5] * static_cast<float>(static_cast<int8_t>((kp1 >> 8) & 0xFFu));
                dot += q_r[6] * static_cast<float>(static_cast<int8_t>((kp1 >> 16) & 0xFFu));
                dot += q_r[7] * static_cast<float>(static_cast<int8_t>((kp1 >> 24) & 0xFFu));
                const float score = warp_reduce_sum32(dot * ks);

                const int2 vp      = s_v[ti][lane];
                const float vs     = s_vs[ti][grp32];
                const uint32_t vp0 = static_cast<uint32_t>(vp.x);
                const uint32_t vp1 = static_cast<uint32_t>(vp.y);
                const float vv[8] = {
                    static_cast<float>(static_cast<int8_t>(vp0 & 0xFFu)) * vs,
                    static_cast<float>(static_cast<int8_t>((vp0 >> 8) & 0xFFu)) * vs,
                    static_cast<float>(static_cast<int8_t>((vp0 >> 16) & 0xFFu)) * vs,
                    static_cast<float>(static_cast<int8_t>((vp0 >> 24) & 0xFFu)) * vs,
                    static_cast<float>(static_cast<int8_t>(vp1 & 0xFFu)) * vs,
                    static_cast<float>(static_cast<int8_t>((vp1 >> 8) & 0xFFu)) * vs,
                    static_cast<float>(static_cast<int8_t>((vp1 >> 16) & 0xFFu)) * vs,
                    static_cast<float>(static_cast<int8_t>((vp1 >> 24) & 0xFFu)) * vs,
                };

                const float m_new = fmaxf(m_i, score);
                const float alpha = __expf(m_i - m_new);
                const float prob  = __expf(score - m_new);
                l_i = l_i * alpha + prob;
                m_i = m_new;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    o_r[j] = fmaf(prob, vv[j], o_r[j] * alpha);
                }
            }
            goss2_lds_barrier();
        }
    }

    float * dst = splitk_buf + ((static_cast<size_t>(tq) * n_heads + hq) * split_k + sp) * kStride;
    if (lane == 0) {
        dst[0] = m_i;
        dst[1] = l_i;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        dst[2 + lane * 8 + j] = o_r[j];
    }
}

__global__ __launch_bounds__(256)
void goss2_gqa_attn_paged_reduce_dyn_kernel(
        const float * __restrict__ splitk_buf,
        float * __restrict__       d_attn_out,
        const int                  n_heads,
        const int                  split_k) {
    constexpr int kStride = 258;
    const int hq  = blockIdx.x;
    const int tq  = blockIdx.y;
    const int tid = threadIdx.x;

    const float * base = splitk_buf + (static_cast<size_t>(tq) * n_heads + hq) * split_k * kStride;
    float m_max = -1e38f;
    for (int sp = 0; sp < split_k; ++sp) {
        const float l_sp = base[static_cast<size_t>(sp) * kStride + 1];
        if (l_sp > 0.0f) {
            m_max = fmaxf(m_max, base[static_cast<size_t>(sp) * kStride + 0]);
        }
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int sp = 0; sp < split_k; ++sp) {
        const float * sp_ptr = base + static_cast<size_t>(sp) * kStride;
        const float l_sp     = sp_ptr[1];
        if (l_sp > 0.0f) {
            const float sw = __expf(sp_ptr[0] - m_max);
            l_tot += l_sp * sw;
            o_tot = fmaf(sp_ptr[2 + tid], sw, o_tot);
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    d_attn_out[(static_cast<size_t>(tq) * n_heads + hq) * 256 + tid] = o_tot * inv_l;
}

// =============================================================================
// BW-5: GPU Coalesced Page Scatter (staging GossKvPageQ8Q8 -> pool slots)
//       Grid: dim3(cnt), Block: 256
// =============================================================================
__global__ __launch_bounds__(256)
void goss2_scatter_kv_pages_kernel(
        const goss::GossKvPageQ8Q8 * __restrict__ src_stage,
        const int2 * __restrict__                 dst_list,
        goss::GossKvPageQ8Q8 * __restrict__       pool_layer,
        const int                                 pool_pages_per_head) {
    static_assert((sizeof(goss::GossKvPageQ8Q8) % sizeof(uint4)) == 0);
    constexpr int kVecs = static_cast<int>(sizeof(goss::GossKvPageQ8Q8) / sizeof(uint4));
    const int page_idx  = blockIdx.x;
    const int2 dst_loc  = dst_list[page_idx];
    const uint4 * src   = reinterpret_cast<const uint4 *>(src_stage + page_idx);
    uint4 * dst         = reinterpret_cast<uint4 *>(
        pool_layer + static_cast<size_t>(dst_loc.x) * pool_pages_per_head + dst_loc.y);
    for (int i = threadIdx.x; i < kVecs; i += 256) {
        dst[i] = src[i];
    }
}

// =============================================================================
// Wave 2B: Native DaisyRose-27B MTP Sidecar Kernels (4 kernels, all SCR=0)
// =============================================================================
// 1. Dual RMSNorm(d_emb, w_emb) + RMSNorm(d_h, w_h) -> [e_norm, h_norm] int8
//    + optional FP32 diagonal skip output d_diag_skip = h_norm * fc_h_diag.
//    Grid: dim3(N), Block: 256.
__global__ __launch_bounds__(256, 4)
void goss2_mtp_concat_norm_i8_kernel(
        const float * __restrict__ d_emb,
        const float * __restrict__ d_h,
        const float * __restrict__ w_emb,
        const float * __restrict__ w_h,
        const float * __restrict__ fc_h_diag,
        int32_t * __restrict__     A8,
        float * __restrict__       D_a,
        float * __restrict__       d_diag_skip,
        const int                  N,
        const int                  D) {
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D4   = D >> 2;

    const float4 * e4 = reinterpret_cast<const float4 *>(d_emb + static_cast<size_t>(col) * D);
    const float4 * h4 = reinterpret_cast<const float4 *>(d_h   + static_cast<size_t>(col) * D);
    const float4 * we4 = reinterpret_cast<const float4 *>(w_emb);
    const float4 * wh4 = reinterpret_cast<const float4 *>(w_h);
    const float4 * dg4 = (fc_h_diag != nullptr) ? reinterpret_cast<const float4 *>(fc_h_diag) : nullptr;

    __shared__ float s_red[8];

    float se2 = 0.0f;
    float sh2 = 0.0f;
    for (int k4 = tid; k4 < D4; k4 += 256) {
        const float4 ev = e4[k4];
        const float4 hv = h4[k4];
        se2 += ev.x * ev.x + ev.y * ev.y + ev.z * ev.z + ev.w * ev.w;
        sh2 += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
    }
    se2 = goss::warp_reduce_sum<32>(se2);
    sh2 = goss::warp_reduce_sum<32>(sh2);
    if (lane == 0) s_red[warp] = se2;
    goss2_lds_barrier();
    float tot_e = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_e += s_red[w];
    const float inv_rms_e = rsqrtf(tot_e * (1.0f / static_cast<float>(D)) + 1e-6f);
    goss2_lds_barrier();
    if (lane == 0) s_red[warp] = sh2;
    goss2_lds_barrier();
    float tot_h = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot_h += s_red[w];
    const float inv_rms_h = rsqrtf(tot_h * (1.0f / static_cast<float>(D)) + 1e-6f);
    goss2_lds_barrier();

    float amax = 0.0f;
    for (int k4 = tid; k4 < D4; k4 += 256) {
        const float4 ev  = e4[k4];
        const float4 wev = we4[k4];
        const float4 hv  = h4[k4];
        const float4 whv = wh4[k4];
        const float ex = ev.x * inv_rms_e * wev.x, ey = ev.y * inv_rms_e * wev.y;
        const float ez = ev.z * inv_rms_e * wev.z, ew = ev.w * inv_rms_e * wev.w;
        const float hx = hv.x * inv_rms_h * whv.x, hy = hv.y * inv_rms_h * whv.y;
        const float hz = hv.z * inv_rms_h * whv.z, hw = hv.w * inv_rms_h * whv.w;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(ex), fabsf(ey)), fmaxf(fabsf(ez), fabsf(ew))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(hx), fabsf(hy)), fmaxf(fabsf(hz), fabsf(hw))));
    }
    amax = goss::warp_reduce_max<32>(amax);
    if (lane == 0) s_red[warp] = amax;
    goss2_lds_barrier();
    float row_amax = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) row_amax = fmaxf(row_amax, s_red[w]);

    const float scale = row_amax * (1.0f / 127.0f);
    const float inv   = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (tid == 0) D_a[col] = scale;

    int32_t * a8_row = A8 + static_cast<size_t>(col) * (2 * D4);
    float4 * skip4 = (d_diag_skip != nullptr && dg4 != nullptr)
                   ? reinterpret_cast<float4 *>(d_diag_skip + static_cast<size_t>(col) * D)
                   : nullptr;
    for (int k4 = tid; k4 < D4; k4 += 256) {
        const float4 ev  = e4[k4];
        const float4 wev = we4[k4];
        const float4 hv  = h4[k4];
        const float4 whv = wh4[k4];
        const float hx = hv.x * inv_rms_h * whv.x;
        const float hy = hv.y * inv_rms_h * whv.y;
        const float hz = hv.z * inv_rms_h * whv.z;
        const float hw = hv.w * inv_rms_h * whv.w;
        a8_row[k4]      = goss::pack4_i8(ev.x * inv_rms_e * wev.x, ev.y * inv_rms_e * wev.y,
                                         ev.z * inv_rms_e * wev.z, ev.w * inv_rms_e * wev.w, inv);
        a8_row[D4 + k4] = goss::pack4_i8(hx, hy, hz, hw, inv);
        if (skip4 != nullptr) {
            const float4 dv = dg4[k4];
            skip4[k4] = make_float4(hx * dv.x, hy * dv.y, hz * dv.z, hw * dv.w);
        }
    }
}

// 2. Per-head K RMSNorm + partial NeoX RoPE (n_rot=64, theta=1e7) + FP16 ring store.
//    Grid: dim3(N, n_kv_heads), Block: 256 (head_dim == 256).
__global__ __launch_bounds__(256, 4)
void goss2_mtp_kv_norm_rope_ring_store_kernel(
        const float * __restrict__ d_k,
        const float * __restrict__ d_v,
        const float * __restrict__ k_norm_w,
        __half * __restrict__      d_k_cache,
        __half * __restrict__      d_v_cache,
        const int                  n_kv_heads,
        const int                  head_dim,
        const int                  pos_start,
        const int                  ring_len) {
    const int t    = blockIdx.x;
    const int hkv  = blockIdx.y;
    const int d    = threadIdx.x; // 0..255
    const int warp = d >> 5;
    const int lane = d & 31;

    const size_t in_off = (static_cast<size_t>(t) * n_kv_heads + hkv) * head_dim + d;
    const float  kd     = d_k[in_off];
    const float  vd     = d_v[in_off];

    float sum2 = goss::warp_reduce_sum<32>(kd * kd);
    __shared__ float s_red[8];
    __shared__ float s_k[256];
    if (lane == 0) s_red[warp] = sum2;
    goss2_lds_barrier();
    float tot2 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot2 += s_red[w];
    const float inv_rms = rsqrtf(tot2 * (1.0f / static_cast<float>(head_dim)) + 1e-6f);
    s_k[d] = kd * inv_rms * k_norm_w[d];
    goss2_lds_barrier();

    const int pos  = pos_start + t;
    const int slot = pos % ring_len;
    const size_t out_base = (static_cast<size_t>(slot) * n_kv_heads + hkv) * head_dim;

    if (d < 32) {
        const float theta = static_cast<float>(pos) * powf(10000000.0f, -2.0f * static_cast<float>(d) / 64.0f);
        float s, c;
        sincosf(theta, &s, &c);
        const float k0 = s_k[d];
        const float k1 = s_k[d + 32];
        d_k_cache[out_base + d]      = __float2half(k0 * c - k1 * s);
        d_k_cache[out_base + d + 32] = __float2half(k0 * s + k1 * c);
    } else if (d >= 64) {
        d_k_cache[out_base + d] = __float2half(s_k[d]);
    }
    d_v_cache[out_base + d] = __float2half(vd);
}

// 3. Causal FP16-KV ring GQA attention on pre-normed+RoPEd Q_rope [N, n_heads, 256].
//    Grid: dim3(n_heads, N), Block: 256.
__global__ __launch_bounds__(256, 4)
void goss2_mtp_gqa_ring_attn_kernel(
        const float * __restrict__  d_q_rope,
        const __half * __restrict__ d_k_cache,
        const __half * __restrict__ d_v_cache,
        float * __restrict__        d_out,
        const int                   n_heads,
        const int                   n_kv_heads,
        const int                   head_dim,
        const int                   pos_start,
        const int                   kv_min_pos,
        const int                   ring_len) {
    const int hq   = blockIdx.x;
    const int t    = blockIdx.y;
    const int d    = threadIdx.x; // 0..255
    const int warp = d >> 5;
    const int lane = d & 31;
    const int hkv  = hq / (n_heads / n_kv_heads);
    const int pos  = pos_start + t;

    const size_t q_base = (static_cast<size_t>(t) * n_heads + hq) * head_dim;
    const float  qd     = d_q_rope[q_base + d];
    constexpr float kScale = 0.0625f;

    const int ring_lo = pos - ring_len + 1;
    const int p_lo    = (ring_lo > kv_min_pos) ? ring_lo : kv_min_pos;

    __shared__ float s_red[8];
    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc   = 0.0f;

    for (int kp = p_lo; kp <= pos; ++kp) {
        const int slot = kp % ring_len;
        const size_t kv_off = (static_cast<size_t>(slot) * n_kv_heads + hkv) * head_dim + d;
        const float kd = __half2float(d_k_cache[kv_off]);
        float dot = goss::warp_reduce_sum<32>(qd * kd);
        if (lane == 0) s_red[warp] = dot;
        goss2_lds_barrier();
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        const float score = tot * kScale;
        goss2_lds_barrier();

        const float m_new = fmaxf(m_max, score);
        const float alpha = __expf(m_max - m_new);
        const float p_w   = __expf(score - m_new);
        const float vd    = __half2float(d_v_cache[kv_off]);
        acc   = fmaf(acc, alpha, p_w * vd);
        l_sum = fmaf(l_sum, alpha, p_w);
        m_max = m_new;
    }

    d_out[q_base + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

// 4. Unrotated per-head sigmoid output gate (attn_out * sigmoid(gate)) -> int8.
//    d_qg is interleaved per head [Q(256), Gate(256)], so stride = 2 * q_dim.
//    Grid: dim3(N), Block: 256.
__global__ __launch_bounds__(256, 4)
void goss2_mtp_postgate_i8_kernel(
        const float * __restrict__ d_attn_out,
        const float * __restrict__ d_qg,
        int32_t * __restrict__     A8,
        float * __restrict__       D_a,
        const int                  N,
        const int                  q_dim) {
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int Q4   = q_dim >> 2;

    const float4 * a4  = reinterpret_cast<const float4 *>(d_attn_out + static_cast<size_t>(col) * q_dim);
    const float4 * qg4 = reinterpret_cast<const float4 *>(d_qg + static_cast<size_t>(col) * (2 * q_dim));

    float amax = 0.0f;
    for (int k4 = tid; k4 < Q4; k4 += 256) {
        const int h    = k4 >> 6;
        const int off4 = k4 & 63;
        const float4 av = a4[k4];
        const float4 gv = qg4[h * 128 + 64 + off4];
        const float y0 = av.x / (1.0f + __expf(-gv.x));
        const float y1 = av.y / (1.0f + __expf(-gv.y));
        const float y2 = av.z / (1.0f + __expf(-gv.z));
        const float y3 = av.w / (1.0f + __expf(-gv.w));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
    }

    __shared__ float s_max[8];
    amax = goss::warp_reduce_max<32>(amax);
    if (lane == 0) s_max[warp] = amax;
    goss2_lds_barrier();
    float row_amax = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) row_amax = fmaxf(row_amax, s_max[w]);

    const float scale = row_amax * (1.0f / 127.0f);
    const float inv   = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (tid == 0) D_a[col] = scale;

    int32_t * a8_row = A8 + static_cast<size_t>(col) * Q4;
    for (int k4 = tid; k4 < Q4; k4 += 256) {
        const int h    = k4 >> 6;
        const int off4 = k4 & 63;
        const float4 av = a4[k4];
        const float4 gv = qg4[h * 128 + 64 + off4];
        a8_row[k4] = goss::pack4_i8(
            av.x / (1.0f + __expf(-gv.x)),
            av.y / (1.0f + __expf(-gv.y)),
            av.z / (1.0f + __expf(-gv.z)),
            av.w / (1.0f + __expf(-gv.w)), inv);
    }
}

// =============================================================================
// Milestone M0: W4A4_G256 Prefill + In-Place NL4->INT4 + Fast N=1 + GPU Top-K
// =============================================================================
static __device__ __forceinline__ int32_t goss2_pack8_a4(const float vf[8], float inv) {
    uint32_t p = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int q = max(-8, min(7, __float2int_rn(vf[j] * inv)));
        p |= (static_cast<uint32_t>(q & 0xF)) << (4 * j);
    }
    return static_cast<int32_t>(p);
}

static __device__ __forceinline__ int32_t goss2_nl4_to_i4_i32(int32_t raw) {
    const uint32_t x    = static_cast<uint32_t>(raw);
    const uint32_t mag  = x & 0x77777777u;
    const uint32_t s    = (x >> 3) & 0x11111111u;
    const uint32_t nz   = (mag | (mag >> 1) | (mag >> 2)) & 0x11111111u;
    const uint32_t snz  = s & nz;
    const uint32_t msk  = snz * 0xFu;
    const uint32_t tc   = (mag ^ msk) + snz;
    const uint32_t is_f = x & (x >> 1) & (x >> 2) & (x >> 3) & 0x11111111u;
    return static_cast<int32_t>(tc - is_f);
}

template <bool CHECK_BOUNDS, bool REMAP_NL4>
__device__ __forceinline__ void goss2_gemm_w4a4_g256_1p_8x4_db_body(
        const int32_t * __restrict__ W4,
        const int32_t * __restrict__ A4,
        const __half * __restrict__  D_wg,
        const __half * __restrict__  D_ag,
        float * __restrict__         C,
        const int M, const int N, const int K) {
    constexpr int BM = 128, BN = 64, BK8 = 16;
    constexpr int SW = 128, SA = 64;
    __shared__ int32_t lds_w[2][BK8][SW];
    __shared__ int32_t lds_a[2][BK8][SA];

    int bm_idx, bn_idx;
    goss::swizzle_tile(bm_idx, bn_idx, gridDim.x, gridDim.y);
    const int bm = bm_idx * BM;
    const int bn = bn_idx * BN;

    const int tid  = threadIdx.x;
    const int ty   = tid >> 4;
    const int tx   = tid & 15;
    const int K8   = K >> 3;
    const int ngrp = K >> 8;

    const int ld_r  = tid >> 2;
    const int ld_k  = (tid & 3) * 4;
    const int sw_w  = ld_k << 1;
    const int sw_r0 = ld_r ^ sw_w;
    const int sw_r1 = 64 + sw_r0;
    const int4 * gW0 = reinterpret_cast<const int4 *>(W4 + static_cast<size_t>(bm + ld_r)      * K8 + ld_k);
    const int4 * gW1 = reinterpret_cast<const int4 *>(W4 + static_cast<size_t>(bm + 64 + ld_r) * K8 + ld_k);
    const int4 * gA  = reinterpret_cast<const int4 *>(A4 + static_cast<size_t>(bn + ld_r)      * K8 + ld_k);

    const bool w0_ok = !CHECK_BOUNDS || (bm + ld_r < M);
    const bool w1_ok = !CHECK_BOUNDS || (bm + 64 + ld_r < M);
    const bool a_ok  = !CHECK_BOUNDS || (bn + ld_r < N);

    auto map_w = [](int32_t v) -> int32_t {
        if constexpr (REMAP_NL4) return goss2_nl4_to_i4_i32(v);
        else return v;
    };

    float acc_f[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc_f[r][c] = 0.0f;

    // Prologue: load tile (grp=0, sub=0) into lds[0] with XOR-swizzled LDS layout (PR2 cu_u4sp)
    {
        const int4 wp0 = w0_ok ? gW0[0] : make_int4(0, 0, 0, 0);
        const int4 wp1 = w1_ok ? gW1[0] : make_int4(0, 0, 0, 0);
        const int4 ap  = a_ok  ? gA[0]  : make_int4(0, 0, 0, 0);
        lds_w[0][ld_k + 0][sw_r0] = map_w(wp0.x); lds_w[0][ld_k + 1][sw_r0] = map_w(wp0.y);
        lds_w[0][ld_k + 2][sw_r0] = map_w(wp0.z); lds_w[0][ld_k + 3][sw_r0] = map_w(wp0.w);
        lds_w[0][ld_k + 0][sw_r1] = map_w(wp1.x); lds_w[0][ld_k + 1][sw_r1] = map_w(wp1.y);
        lds_w[0][ld_k + 2][sw_r1] = map_w(wp1.z); lds_w[0][ld_k + 3][sw_r1] = map_w(wp1.w);
        lds_a[0][ld_k + 0][sw_r0] = ap.x;         lds_a[0][ld_k + 1][sw_r0] = ap.y;
        lds_a[0][ld_k + 2][sw_r0] = ap.z;         lds_a[0][ld_k + 3][sw_r0] = ap.w;
    }
    goss2_lds_barrier();

#pragma unroll 1
    for (int grp = 0; grp < ngrp; ++grp) {
        int tmp[8][4];

        const int off1 = (grp * 2 + 1) * 4;
        const int4 nwp0 = w0_ok ? gW0[off1] : make_int4(0, 0, 0, 0);
        const int4 nwp1 = w1_ok ? gW1[off1] : make_int4(0, 0, 0, 0);
        const int4 nap  = a_ok  ? gA[off1]  : make_int4(0, 0, 0, 0);

        {
            const int w_off = ty * 4;
            const int a_off = tx * 4;
            {
                const int4 w0 = *reinterpret_cast<const int4 *>(&lds_w[0][0][w_off]);
                const int4 w1 = *reinterpret_cast<const int4 *>(&lds_w[0][0][64 + w_off]);
                const int4 a0 = *reinterpret_cast<const int4 *>(&lds_a[0][0][a_off]);
                const int wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                const int av[4] = {a0.x, a0.y, a0.z, a0.w};
#pragma unroll
                for (int r = 0; r < 8; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c) tmp[r][c] = goss2_sdot8(wv[r], av[c], 0);
            }
#pragma unroll
            for (int k = 1; k < 4; ++k) {
                const int4 w0 = *reinterpret_cast<const int4 *>(&lds_w[0][k][w_off]);
                const int4 w1 = *reinterpret_cast<const int4 *>(&lds_w[0][k][64 + w_off]);
                const int4 a0 = *reinterpret_cast<const int4 *>(&lds_a[0][k][a_off]);
                const int wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                const int av[4] = {a0.x, a0.y, a0.z, a0.w};
#pragma unroll
                for (int r = 0; r < 8; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c) tmp[r][c] = goss2_sdot8(wv[r], av[c], tmp[r][c]);
            }
        }
#pragma unroll 1
        for (int k0 = 4; k0 < BK8; k0 += 4) {
            const int sw    = k0 << 1;
            const int w_off = (ty * 4) ^ sw;
            const int a_off = (tx * 4) ^ sw;
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const int k = k0 + ki;
                const int4 w0 = *reinterpret_cast<const int4 *>(&lds_w[0][k][w_off]);
                const int4 w1 = *reinterpret_cast<const int4 *>(&lds_w[0][k][64 + w_off]);
                const int4 a0 = *reinterpret_cast<const int4 *>(&lds_a[0][k][a_off]);
                const int wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                const int av[4] = {a0.x, a0.y, a0.z, a0.w};
#pragma unroll
                for (int r = 0; r < 8; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c) tmp[r][c] = goss2_sdot8(wv[r], av[c], tmp[r][c]);
            }
        }

        lds_w[1][ld_k + 0][sw_r0] = map_w(nwp0.x); lds_w[1][ld_k + 1][sw_r0] = map_w(nwp0.y);
        lds_w[1][ld_k + 2][sw_r0] = map_w(nwp0.z); lds_w[1][ld_k + 3][sw_r0] = map_w(nwp0.w);
        lds_w[1][ld_k + 0][sw_r1] = map_w(nwp1.x); lds_w[1][ld_k + 1][sw_r1] = map_w(nwp1.y);
        lds_w[1][ld_k + 2][sw_r1] = map_w(nwp1.z); lds_w[1][ld_k + 3][sw_r1] = map_w(nwp1.w);
        lds_a[1][ld_k + 0][sw_r0] = nap.x;         lds_a[1][ld_k + 1][sw_r0] = nap.y;
        lds_a[1][ld_k + 2][sw_r0] = nap.z;         lds_a[1][ld_k + 3][sw_r0] = nap.w;
        goss2_lds_barrier();

        const bool has_next = (grp + 1 < ngrp);
        const int off_next = (grp + 1) * 8;
        const int4 gwp0 = (has_next && w0_ok) ? gW0[off_next] : make_int4(0, 0, 0, 0);
        const int4 gwp1 = (has_next && w1_ok) ? gW1[off_next] : make_int4(0, 0, 0, 0);
        const int4 gap  = (has_next && a_ok)  ? gA[off_next]  : make_int4(0, 0, 0, 0);

        __half2 dwh0{}, dwh1{}, dwh2{}, dwh3{}, dah0{}, dah1{};
        if constexpr (!CHECK_BOUNDS) {
            const __half2 * dw_p0 = reinterpret_cast<const __half2 *>(D_wg + static_cast<size_t>(grp) * M + bm + ty * 4);
            const __half2 * dw_p1 = reinterpret_cast<const __half2 *>(D_wg + static_cast<size_t>(grp) * M + bm + 64 + ty * 4);
            const __half2 * da_p0 = reinterpret_cast<const __half2 *>(D_ag + static_cast<size_t>(grp) * N + bn + tx * 4);
            dwh0 = dw_p0[0]; dwh1 = dw_p0[1];
            dwh2 = dw_p1[0]; dwh3 = dw_p1[1];
            dah0 = da_p0[0]; dah1 = da_p0[1];
        }
#pragma unroll 1
        for (int k0 = 0; k0 < BK8; k0 += 4) {
            const int sw    = k0 << 1;
            const int w_off = (ty * 4) ^ sw;
            const int a_off = (tx * 4) ^ sw;
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const int k = k0 + ki;
                const int4 w0 = *reinterpret_cast<const int4 *>(&lds_w[1][k][w_off]);
                const int4 w1 = *reinterpret_cast<const int4 *>(&lds_w[1][k][64 + w_off]);
                const int4 a0 = *reinterpret_cast<const int4 *>(&lds_a[1][k][a_off]);
                const int wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                const int av[4] = {a0.x, a0.y, a0.z, a0.w};
#pragma unroll
                for (int r = 0; r < 8; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c) tmp[r][c] = goss2_sdot8(wv[r], av[c], tmp[r][c]);
            }
        }

        if (has_next) {
            lds_w[0][ld_k + 0][sw_r0] = map_w(gwp0.x); lds_w[0][ld_k + 1][sw_r0] = map_w(gwp0.y);
            lds_w[0][ld_k + 2][sw_r0] = map_w(gwp0.z); lds_w[0][ld_k + 3][sw_r0] = map_w(gwp0.w);
            lds_w[0][ld_k + 0][sw_r1] = map_w(gwp1.x); lds_w[0][ld_k + 1][sw_r1] = map_w(gwp1.y);
            lds_w[0][ld_k + 2][sw_r1] = map_w(gwp1.z); lds_w[0][ld_k + 3][sw_r1] = map_w(gwp1.w);
            lds_a[0][ld_k + 0][sw_r0] = gap.x;         lds_a[0][ld_k + 1][sw_r0] = gap.y;
            lds_a[0][ld_k + 2][sw_r0] = gap.z;         lds_a[0][ld_k + 3][sw_r0] = gap.w;
        }

        float dw[8], da[4];
        if constexpr (!CHECK_BOUNDS) {
            const float2 f0 = __half22float2(dwh0), f1 = __half22float2(dwh1);
            const float2 f2 = __half22float2(dwh2), f3 = __half22float2(dwh3);
            const float2 a0 = __half22float2(dah0), a1 = __half22float2(dah1);
            dw[0] = f0.x; dw[1] = f0.y; dw[2] = f1.x; dw[3] = f1.y;
            dw[4] = f2.x; dw[5] = f2.y; dw[6] = f3.x; dw[7] = f3.y;
            da[0] = a0.x; da[1] = a0.y; da[2] = a1.x; da[3] = a1.y;
        } else {
            const __half * dw_base = D_wg + static_cast<size_t>(grp) * M;
            const __half * da_base = D_ag + static_cast<size_t>(grp) * N;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int r0 = bm + ty * 4 + r;
                const int r1 = bm + 64 + ty * 4 + r;
                dw[r]     = (r0 < M) ? __half2float(dw_base[r0]) : 0.0f;
                dw[r + 4] = (r1 < M) ? __half2float(dw_base[r1]) : 0.0f;
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = bn + tx * 4 + c;
                da[c] = (col < N) ? __half2float(da_base[col]) : 0.0f;
            }
        }
#pragma unroll
        for (int r = 0; r < 8; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c)
                acc_f[r][c] = fmaf(static_cast<float>(tmp[r][c]), dw[r] * da[c], acc_f[r][c]);

        if (has_next) {
            goss2_lds_barrier();
        }
    }

    constexpr float post_scale = REMAP_NL4 ? kNl4ToI4Scale : 1.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int col = bn + tx * 4 + c;
        if (!CHECK_BOUNDS || col < N) {
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int r0 = bm + ty * 4 + r;
                const int r1 = bm + 64 + ty * 4 + r;
                if (!CHECK_BOUNDS || r0 < M) C[static_cast<size_t>(col) * M + r0] = acc_f[r][c]     * post_scale;
                if (!CHECK_BOUNDS || r1 < M) C[static_cast<size_t>(col) * M + r1] = acc_f[r + 4][c] * post_scale;
            }
        }
    }
}

template <bool CHECK_BOUNDS>
__global__ __attribute__((amdgpu_waves_per_eu(8, 8))) __launch_bounds__(256)
void goss2_gemm_w4a4_g256_1p_8x4_db_kernel(
        const int32_t * __restrict__ W4,
        const int32_t * __restrict__ A4,
        const __half * __restrict__  D_wg,
        const __half * __restrict__  D_ag,
        float * __restrict__         C,
        const int M, const int N, const int K) {
    goss2_gemm_w4a4_g256_1p_8x4_db_body<CHECK_BOUNDS, false>(W4, A4, D_wg, D_ag, C, M, N, K);
}

template <bool CHECK_BOUNDS>
__global__ __launch_bounds__(256, 2)
void goss2_gemm_nl4a4_g256_1p_8x4_db_kernel(
        const int32_t * __restrict__ W4,
        const int32_t * __restrict__ A4,
        const __half * __restrict__  D_wg,
        const __half * __restrict__  D_ag,
        float * __restrict__         C,
        const int M, const int N, const int K) {
    goss2_gemm_w4a4_g256_1p_8x4_db_body<CHECK_BOUNDS, true>(W4, A4, D_wg, D_ag, C, M, N, K);
}

template <bool CHECK_BOUNDS>
__global__ __launch_bounds__(64, 4)
void goss2_gemm_w4a4_g256_32x16_kernel(
        const int32_t * __restrict__ W4,
        const int32_t * __restrict__ A4,
        const __half * __restrict__  D_wg,
        const __half * __restrict__  D_ag,
        float * __restrict__         C,
        const int M, const int N, const int K) {
    constexpr int BM = 32, BN = 16, BK8 = 16;
    __shared__ int32_t lds_w[BK8][36];
    __shared__ int32_t lds_a[BK8][20];

    const int bm   = blockIdx.x * BM;
    const int bn   = blockIdx.y * BN;
    const int tid  = threadIdx.x;
    const int ty   = tid >> 3;
    const int tx   = tid & 7;
    const int K8   = K >> 3;
    const int ngrp = K >> 8;

    const int wr = tid >> 2;
    const int wk = (tid & 3) * 4;
    const int4 * gW0 = reinterpret_cast<const int4 *>(W4 + static_cast<size_t>(bm + wr)      * K8 + wk);
    const int4 * gW1 = reinterpret_cast<const int4 *>(W4 + static_cast<size_t>(bm + 16 + wr) * K8 + wk);
    const int4 * gA  = reinterpret_cast<const int4 *>(A4 + static_cast<size_t>(bn + wr)      * K8 + wk);

    const bool w0_ok = !CHECK_BOUNDS || (bm + wr < M);
    const bool w1_ok = !CHECK_BOUNDS || (bm + 16 + wr < M);
    const bool a_ok  = !CHECK_BOUNDS || (bn + wr < N);

    float acc_f[4][2];
#pragma unroll
    for (int r = 0; r < 4; ++r) { acc_f[r][0] = 0.0f; acc_f[r][1] = 0.0f; }

#pragma unroll 1
    for (int grp = 0; grp < ngrp; ++grp) {
        int tmp[4][2];
#pragma unroll
        for (int r = 0; r < 4; ++r) { tmp[r][0] = 0; tmp[r][1] = 0; }

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int off = (grp * 2 + sub) * 4;
            const int4 wp0 = w0_ok ? gW0[off] : make_int4(0, 0, 0, 0);
            const int4 wp1 = w1_ok ? gW1[off] : make_int4(0, 0, 0, 0);
            const int4 ap  = a_ok  ? gA[off]  : make_int4(0, 0, 0, 0);
            lds_w[wk + 0][wr]      = wp0.x; lds_w[wk + 1][wr]      = wp0.y;
            lds_w[wk + 2][wr]      = wp0.z; lds_w[wk + 3][wr]      = wp0.w;
            lds_w[wk + 0][16 + wr] = wp1.x; lds_w[wk + 1][16 + wr] = wp1.y;
            lds_w[wk + 2][16 + wr] = wp1.z; lds_w[wk + 3][16 + wr] = wp1.w;
            lds_a[wk + 0][wr]      = ap.x;  lds_a[wk + 1][wr]      = ap.y;
            lds_a[wk + 2][wr]      = ap.z;  lds_a[wk + 3][wr]      = ap.w;
            goss2_lds_barrier();

#pragma unroll 4
            for (int k = 0; k < BK8; ++k) {
                const int4 w0 = *reinterpret_cast<const int4 *>(&lds_w[k][ty * 4]);
                const int2 a0 = *reinterpret_cast<const int2 *>(&lds_a[k][tx * 2]);
                const int wv[4] = {w0.x, w0.y, w0.z, w0.w};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    tmp[r][0] = goss2_sdot8(wv[r], a0.x, tmp[r][0]);
                    tmp[r][1] = goss2_sdot8(wv[r], a0.y, tmp[r][1]);
                }
            }
            goss2_lds_barrier();
        }

        float dw[4], da0, da1;
        if constexpr (!CHECK_BOUNDS) {
            const __half2 * dwp = reinterpret_cast<const __half2 *>(D_wg + static_cast<size_t>(grp) * M + bm + ty * 4);
            const float2 f0 = __half22float2(dwp[0]), f1 = __half22float2(dwp[1]);
            dw[0] = f0.x; dw[1] = f0.y; dw[2] = f1.x; dw[3] = f1.y;
            const float2 fa = __half22float2(*reinterpret_cast<const __half2 *>(D_ag + static_cast<size_t>(grp) * N + bn + tx * 2));
            da0 = fa.x; da1 = fa.y;
        } else {
            const __half * dw_base = D_wg + static_cast<size_t>(grp) * M;
            const __half * da_base = D_ag + static_cast<size_t>(grp) * N;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row = bm + ty * 4 + r;
                dw[r] = (row < M) ? __half2float(dw_base[row]) : 0.0f;
            }
            const int col0 = bn + tx * 2 + 0;
            const int col1 = bn + tx * 2 + 1;
            da0 = (col0 < N) ? __half2float(da_base[col0]) : 0.0f;
            da1 = (col1 < N) ? __half2float(da_base[col1]) : 0.0f;
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            acc_f[r][0] = fmaf(static_cast<float>(tmp[r][0]), dw[r] * da0, acc_f[r][0]);
            acc_f[r][1] = fmaf(static_cast<float>(tmp[r][1]), dw[r] * da1, acc_f[r][1]);
        }
    }

    const int col0 = bn + tx * 2 + 0;
    const int col1 = bn + tx * 2 + 1;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = bm + ty * 4 + r;
        if (!CHECK_BOUNDS || row < M) {
            if (!CHECK_BOUNDS || col0 < N) C[static_cast<size_t>(col0) * M + row] = acc_f[r][0];
            if (!CHECK_BOUNDS || col1 < N) C[static_cast<size_t>(col1) * M + row] = acc_f[r][1];
        }
    }
}

static __device__ __forceinline__ void goss2_fwht1024_and_emit_a4_g256_block(
        float v0, float v1, float v2, float v3,
        float (&s_blk)[8][128],
        float (&s_max)[8],
        int32_t * __restrict__ a4_row,
        __half * __restrict__ D_ag,
        int b, int col, int N,
        int tid, int warp, int lane) {
    goss::fwht128_wave(v0, v1, v2, v3, lane);

    s_blk[warp][lane * 4 + 0] = v0;
    s_blk[warp][lane * 4 + 1] = v1;
    s_blk[warp][lane * 4 + 2] = v2;
    s_blk[warp][lane * 4 + 3] = v3;
    goss2_lds_barrier();

    const int c_idx = tid >> 1;
    const int h     = tid & 1;
    const int wb    = h * 4;
    float u0 = s_blk[wb + 0][c_idx];
    float u1 = s_blk[wb + 1][c_idx];
    float u2 = s_blk[wb + 2][c_idx];
    float u3 = s_blk[wb + 3][c_idx];
    goss::fwht4_reg(u0, u1, u2, u3);

    const float q0 = __shfl_xor(u0, 1, 32);
    const float q1 = __shfl_xor(u1, 1, 32);
    const float q2 = __shfl_xor(u2, 1, 32);
    const float q3 = __shfl_xor(u3, 1, 32);
    u0 = (h ? (q0 - u0) : (u0 + q0)) * 0.03125f;
    u1 = (h ? (q1 - u1) : (u1 + q1)) * 0.03125f;
    u2 = (h ? (q2 - u2) : (u2 + q2)) * 0.03125f;
    u3 = (h ? (q3 - u3) : (u3 + q3)) * 0.03125f;
    goss2_lds_barrier();

    s_blk[wb + 0][c_idx] = u0;
    s_blk[wb + 1][c_idx] = u1;
    s_blk[wb + 2][c_idx] = u2;
    s_blk[wb + 3][c_idx] = u3;
    goss2_lds_barrier();

    v0 = s_blk[warp][lane * 4 + 0];
    v1 = s_blk[warp][lane * 4 + 1];
    v2 = s_blk[warp][lane * 4 + 2];
    v3 = s_blk[warp][lane * 4 + 3];

    const float local_amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    const float w_amax = goss::warp_reduce_max<32>(local_amax);
    if (lane == 0) s_max[warp] = w_amax;
    goss2_lds_barrier();

    const int g_local = warp >> 1;
    const float g_amax = fmaxf(s_max[g_local * 2], s_max[g_local * 2 + 1]);
    const __half sc_h  = __float2half(g_amax * (1.0f / 7.5f));
    const float  sc_f  = __half2float(sc_h);
    const float  inv   = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;

    if ((tid & 63) == 0) {
        const int grp = b * 4 + g_local;
        D_ag[static_cast<size_t>(grp) * N + col] = sc_h;
    }

    const float n0 = __shfl_xor(v0, 1, 32);
    const float n1 = __shfl_xor(v1, 1, 32);
    const float n2 = __shfl_xor(v2, 1, 32);
    const float n3 = __shfl_xor(v3, 1, 32);
    if ((tid & 1) == 0) {
        const float vf[8] = {v0, v1, v2, v3, n0, n1, n2, n3};
        a4_row[b * 128 + (tid >> 1)] = goss2_pack8_a4(vf, inv);
    }
    goss2_lds_barrier();
}

template <int NBLK>
__global__ __launch_bounds__(256)
void goss2_quant_rmsnorm_h1024_a4_g256_kernel(
        const float * __restrict__ X,
        const float * __restrict__ Gamma,
        int32_t * __restrict__     A4,
        __half * __restrict__      D_ag,
        const int                  N,
        const uint32_t             h_seed) {
    constexpr int K = NBLK * 1024;
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_blk[8][128];
    __shared__ float s_red[8];

    const float4 * x4 = reinterpret_cast<const float4 *>(X + static_cast<size_t>(col) * K);
    const float4 * g4 = reinterpret_cast<const float4 *>(Gamma);

    float4 r[NBLK];
    float sum2 = 0.0f;
#pragma unroll
    for (int b = 0; b < NBLK; ++b) {
        const int idx4 = b * 256 + tid;
        const float4 xv = x4[idx4];
        const float4 gv = g4[idx4];
        sum2 += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        const uint32_t k0 = static_cast<uint32_t>(idx4 * 4);
        r[b] = make_float4(
            xv.x * gv.x * goss::goss_sign_dev(k0 + 0u, h_seed),
            xv.y * gv.y * goss::goss_sign_dev(k0 + 1u, h_seed),
            xv.z * gv.z * goss::goss_sign_dev(k0 + 2u, h_seed),
            xv.w * gv.w * goss::goss_sign_dev(k0 + 3u, h_seed));
    }

    sum2 = goss::warp_reduce_sum<32>(sum2);
    if (lane == 0) s_red[warp] = sum2;
    goss2_lds_barrier();
    float tot2 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot2 += s_red[w];
    const float inv_rms = rsqrtf(tot2 * (1.0f / static_cast<float>(K)) + 1e-6f);
    goss2_lds_barrier();

    int32_t * a4_row = A4 + static_cast<size_t>(col) * (K >> 3);
#pragma unroll
    for (int b = 0; b < NBLK; ++b) {
        goss2_fwht1024_and_emit_a4_g256_block(
            r[b].x * inv_rms, r[b].y * inv_rms, r[b].z * inv_rms, r[b].w * inv_rms,
            s_blk, s_red, a4_row, D_ag, b, col, N, tid, warp, lane);
    }
}

template <int NBLK>
__global__ __launch_bounds__(256)
void goss2_quant_add_rmsnorm_h1024_a4_g256_kernel(
        float * __restrict__       X,
        const float * __restrict__ Res,
        const float * __restrict__ Gamma,
        int32_t * __restrict__     A4,
        __half * __restrict__      D_ag,
        const int                  N,
        const uint32_t             h_seed) {
    constexpr int K = NBLK * 1024;
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_blk[8][128];
    __shared__ float s_red[8];

    float4 * x4       = reinterpret_cast<float4 *>(X + static_cast<size_t>(col) * K);
    const float4 * p4 = reinterpret_cast<const float4 *>(Res + static_cast<size_t>(col) * K);
    const float4 * g4 = reinterpret_cast<const float4 *>(Gamma);

    float4 r[NBLK];
    float sum2 = 0.0f;
#pragma unroll
    for (int b = 0; b < NBLK; ++b) {
        const int idx4 = b * 256 + tid;
        float4 xv = x4[idx4];
        const float4 pv = p4[idx4];
        xv.x += pv.x; xv.y += pv.y; xv.z += pv.z; xv.w += pv.w;
        x4[idx4] = xv;

        const float4 gv = g4[idx4];
        sum2 += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        const uint32_t k0 = static_cast<uint32_t>(idx4 * 4);
        r[b] = make_float4(
            xv.x * gv.x * goss::goss_sign_dev(k0 + 0u, h_seed),
            xv.y * gv.y * goss::goss_sign_dev(k0 + 1u, h_seed),
            xv.z * gv.z * goss::goss_sign_dev(k0 + 2u, h_seed),
            xv.w * gv.w * goss::goss_sign_dev(k0 + 3u, h_seed));
    }

    sum2 = goss::warp_reduce_sum<32>(sum2);
    if (lane == 0) s_red[warp] = sum2;
    goss2_lds_barrier();
    float tot2 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot2 += s_red[w];
    const float inv_rms = rsqrtf(tot2 * (1.0f / static_cast<float>(K)) + 1e-6f);
    goss2_lds_barrier();

    int32_t * a4_row = A4 + static_cast<size_t>(col) * (K >> 3);
#pragma unroll
    for (int b = 0; b < NBLK; ++b) {
        goss2_fwht1024_and_emit_a4_g256_block(
            r[b].x * inv_rms, r[b].y * inv_rms, r[b].z * inv_rms, r[b].w * inv_rms,
            s_blk, s_red, a4_row, D_ag, b, col, N, tid, warp, lane);
    }
}

template <int NBLK>
__global__ __launch_bounds__(256)
void goss2_quant_postgate_gdn_h1024_a4_g256_kernel(
        const float * __restrict__ gdn_out,
        const float * __restrict__ qkvz,
        const float * __restrict__ ssm_norm,
        int32_t * __restrict__     A4,
        __half * __restrict__      D_ag,
        const int                  N,
        const int                  qkvz_stride,
        const int                  z_offset,
        const uint32_t             h_seed) {
    constexpr int K = NBLK * 1024;
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_blk[8][128];
    __shared__ float s_red[8];

    const float4 * y4 = reinterpret_cast<const float4 *>(gdn_out + static_cast<size_t>(col) * K);
    const float4 * z4 = reinterpret_cast<const float4 *>(qkvz + static_cast<size_t>(col) * qkvz_stride + z_offset);
    const float4 * w4 = reinterpret_cast<const float4 *>(ssm_norm);
    const float4 wv   = w4[lane];

    int32_t * a4_row = A4 + static_cast<size_t>(col) * (K >> 3);
#pragma unroll
    for (int b = 0; b < NBLK; ++b) {
        const int idx4 = b * 256 + tid;
        const float4 yv = y4[idx4];
        const float4 zv = z4[idx4];

        const float sum2 = goss::warp_reduce_sum<32>(yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w);
        const float inv_rms = rsqrtf(sum2 * (1.0f / 128.0f) + 1e-6f);

        const uint32_t k0 = static_cast<uint32_t>(idx4 * 4);
        const float v0 = yv.x * inv_rms * wv.x * goss::silu_f32(zv.x) * goss::goss_sign_dev(k0 + 0u, h_seed);
        const float v1 = yv.y * inv_rms * wv.y * goss::silu_f32(zv.y) * goss::goss_sign_dev(k0 + 1u, h_seed);
        const float v2 = yv.z * inv_rms * wv.z * goss::silu_f32(zv.z) * goss::goss_sign_dev(k0 + 2u, h_seed);
        const float v3 = yv.w * inv_rms * wv.w * goss::silu_f32(zv.w) * goss::goss_sign_dev(k0 + 3u, h_seed);

        goss2_fwht1024_and_emit_a4_g256_block(
            v0, v1, v2, v3, s_blk, s_red, a4_row, D_ag, b, col, N, tid, warp, lane);
    }
}

template <int NBLK>
__global__ __launch_bounds__(256)
void goss2_quant_postgate_gqa_h1024_a4_g256_kernel(
        const float * __restrict__ attn_out,
        const float * __restrict__ qg,
        int32_t * __restrict__     A4,
        __half * __restrict__      D_ag,
        const int                  N,
        const int                  qg_stride,
        const int                  head_dim,
        const uint32_t             h_seed) {
    constexpr int K = NBLK * 1024;
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_blk[8][128];
    __shared__ float s_red[8];

    const float4 * av4   = reinterpret_cast<const float4 *>(attn_out + static_cast<size_t>(col) * K);
    const float * qg_row = qg + static_cast<size_t>(col) * qg_stride;

    int32_t * a4_row = A4 + static_cast<size_t>(col) * (K >> 3);
#pragma unroll
    for (int b = 0; b < NBLK; ++b) {
        const int idx4 = b * 256 + tid;
        const int k0   = idx4 * 4;
        const int h    = k0 / head_dim;
        const int d    = k0 - h * head_dim;
        const float4 av = av4[idx4];
        const float4 gv = *reinterpret_cast<const float4 *>(qg_row + static_cast<size_t>(h) * (2 * head_dim) + head_dim + d);

        const float v0 = av.x * goss::sigmoid_f32(gv.x) * goss::goss_sign_dev(static_cast<uint32_t>(k0 + 0), h_seed);
        const float v1 = av.y * goss::sigmoid_f32(gv.y) * goss::goss_sign_dev(static_cast<uint32_t>(k0 + 1), h_seed);
        const float v2 = av.z * goss::sigmoid_f32(gv.z) * goss::goss_sign_dev(static_cast<uint32_t>(k0 + 2), h_seed);
        const float v3 = av.w * goss::sigmoid_f32(gv.w) * goss::goss_sign_dev(static_cast<uint32_t>(k0 + 3), h_seed);

        goss2_fwht1024_and_emit_a4_g256_block(
            v0, v1, v2, v3, s_blk, s_red, a4_row, D_ag, b, col, N, tid, warp, lane);
    }
}

__global__ __launch_bounds__(256)
void goss2_quant_swiglu_h1024_a4_g256_kernel(
        const float * __restrict__ Gate,
        const float * __restrict__ Up,
        int32_t * __restrict__     A4,
        __half * __restrict__      D_ag,
        const int                  N,
        const int                  K,
        const uint32_t             h_seed) {
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int n1024 = K >> 10;

    __shared__ float s_blk[8][128];
    __shared__ float s_max[8];

    const float4 * g_row = reinterpret_cast<const float4 *>(Gate + static_cast<size_t>(col) * K);
    const float4 * u_row = reinterpret_cast<const float4 *>(Up   + static_cast<size_t>(col) * K);
    int32_t * a4_row     = A4 + static_cast<size_t>(col) * (K >> 3);

    for (int b = 0; b < n1024; ++b) {
        const int idx4 = b * 256 + tid;
        const float4 gv = g_row[idx4];
        const float4 uv = u_row[idx4];
        const uint32_t k0 = static_cast<uint32_t>(idx4 * 4);

        const float v0 = goss::silu_f32(gv.x) * uv.x * goss::goss_sign_dev(k0 + 0u, h_seed);
        const float v1 = goss::silu_f32(gv.y) * uv.y * goss::goss_sign_dev(k0 + 1u, h_seed);
        const float v2 = goss::silu_f32(gv.z) * uv.z * goss::goss_sign_dev(k0 + 2u, h_seed);
        const float v3 = goss::silu_f32(gv.w) * uv.w * goss::goss_sign_dev(k0 + 3u, h_seed);

        goss2_fwht1024_and_emit_a4_g256_block(
            v0, v1, v2, v3, s_blk, s_max, a4_row, D_ag, b, col, N, tid, warp, lane);
    }
}

// Fast N=1 W4_G256 split-K=2 for K % 1024 == 0 (e.g. K=17408 ffn_down, K=5120)
__global__ __launch_bounds__(256, 4)
void goss2_mmvq_w4_g256_n1_splitk2_kernel(
        const int32_t * __restrict__ W4,
        const __half * __restrict__  D_wg,
        const int32_t * __restrict__ A_hi,
        const int32_t * __restrict__ A_lo,
        const float * __restrict__   D_a,
        float * __restrict__         C,
        const int M, const int K) {
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int r_local = warp >> 1; // 0..3
    const int kw      = warp & 1;  // 0 or 1
    const int row     = blockIdx.x * 4 + r_local;
    const int K8      = K >> 3;

    float sum = 0.0f;
    if (row < M) {
        for (int kc = kw * 128; kc < K8; kc += 256) {
            const int4 ah  = *reinterpret_cast<const int4 *>(A_hi + kc + lane * 4);
            const int4 al  = *reinterpret_cast<const int4 *>(A_lo + kc + lane * 4);
            const int  grp = (kc >> 5) + (lane >> 3);
            const float dw = __half2float(D_wg[static_cast<size_t>(grp) * M + row]);
            const int4 w   = *reinterpret_cast<const int4 *>(W4 + static_cast<size_t>(row) * K8 + kc + lane * 4);

            int h = goss2_sdot8(w.x, ah.x, 0);
            h = goss2_sdot8(w.y, ah.y, h);
            h = goss2_sdot8(w.z, ah.z, h);
            h = goss2_sdot8(w.w, ah.w, h);
            int l = goss2_sdot8(w.x, al.x, 0);
            l = goss2_sdot8(w.y, al.y, l);
            l = goss2_sdot8(w.z, al.z, l);
            l = goss2_sdot8(w.w, al.w, l);
            sum = fmaf(static_cast<float>((h << 4) + l), dw, sum);
        }
    }

    sum = warp_reduce_sum32(sum);
    __shared__ float smem[4][2];
    if (lane == 0) smem[r_local][kw] = sum;
    goss2_lds_barrier();

    if (kw == 0 && lane == 0 && row < M) {
        C[row] = (smem[r_local][0] + smem[r_local][1]) * D_a[0];
    }
}

// Fast N=1 NL4_I8_G256 fused dual (ffn_gate + ffn_up sharing A8)
__global__ __launch_bounds__(256, 4)
void goss2_mmvq_nl4_i8_n1_dual_kernel(
        const uint32_t * __restrict__ W4_0,
        const __half * __restrict__   D_wg_0,
        float * __restrict__          C_0,
        const uint32_t * __restrict__ W4_1,
        const __half * __restrict__   D_wg_1,
        float * __restrict__          C_1,
        const int32_t * __restrict__  A8,
        const float * __restrict__    D_a,
        const int M, const int K) {
    constexpr float kInv127 = 1.0f / 127.0f;
    const bool is_second = (blockIdx.y != 0);
    const uint32_t * __restrict__ W4   = is_second ? W4_1   : W4_0;
    const __half * __restrict__   D_wg = is_second ? D_wg_1 : D_wg_0;
    float * __restrict__          C    = is_second ? C_1    : C_0;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0   = blockIdx.x * 16 + warp * 2;
    const int r1   = r0 + 1;
    const int K8   = K >> 3;

    float sum0 = 0.0f, sum1 = 0.0f;
    for (int kc = 0; kc < K8; kc += 128) {
        const int a_off = (kc << 1) + lane * 8;
        const int4 a0 = *reinterpret_cast<const int4 *>(A8 + a_off + 0);
        const int4 a1 = *reinterpret_cast<const int4 *>(A8 + a_off + 4);
        const int grp = (kc >> 5) + (lane >> 3);

        if (r0 < M) {
            const float dw0 = __half2float(D_wg[static_cast<size_t>(grp) * M + r0]);
            const uint4 w0  = *reinterpret_cast<const uint4 *>(W4 + static_cast<size_t>(r0) * K8 + kc + lane * 4);
            int acc = goss2_sdot4(goss2_decode4_nl4_i8(w0.x),      a0.x, 0);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w0.x >> 4), a0.y, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w0.y),      a0.z, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w0.y >> 4), a0.w, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w0.z),      a1.x, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w0.z >> 4), a1.y, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w0.w),      a1.z, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w0.w >> 4), a1.w, acc);
            sum0 = fmaf(static_cast<float>(acc), dw0, sum0);
        }
        if (r1 < M) {
            const float dw1 = __half2float(D_wg[static_cast<size_t>(grp) * M + r1]);
            const uint4 w1  = *reinterpret_cast<const uint4 *>(W4 + static_cast<size_t>(r1) * K8 + kc + lane * 4);
            int acc = goss2_sdot4(goss2_decode4_nl4_i8(w1.x),      a0.x, 0);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w1.x >> 4), a0.y, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w1.y),      a0.z, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w1.y >> 4), a0.w, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w1.z),      a1.x, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w1.z >> 4), a1.y, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w1.w),      a1.z, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w1.w >> 4), a1.w, acc);
            sum1 = fmaf(static_cast<float>(acc), dw1, sum1);
        }
    }
    sum0 = warp_reduce_sum32(sum0);
    sum1 = warp_reduce_sum32(sum1);
    if (lane == 0) {
        const float da = D_a[0] * kInv127;
        if (r0 < M) C[r0] = sum0 * da;
        if (r1 < M) C[r1] = sum1 * da;
    }
}

// Fast N=1 NL4_I8_G256 fused QKV (attn_q + attn_k + attn_v sharing A8)
__global__ __launch_bounds__(256, 4)
void goss2_mmvq_nl4_i8_n1_qkv_kernel(
        const uint32_t * __restrict__ W_q,
        const __half * __restrict__   D_q,
        float * __restrict__          C_q,
        const int                     M_q,
        const uint32_t * __restrict__ W_k,
        const __half * __restrict__   D_k,
        float * __restrict__          C_k,
        const int                     M_k,
        const uint32_t * __restrict__ W_v,
        const __half * __restrict__   D_v,
        float * __restrict__          C_v,
        const int                     M_v,
        const int32_t * __restrict__  A8,
        const float * __restrict__    D_a,
        const int                     K) {
    constexpr float kInv127 = 1.0f / 127.0f;
    const int bq = (M_q + 15) >> 4;
    const int bk = (M_k + 15) >> 4;
    const int bx = blockIdx.x;

    const uint32_t * __restrict__ W4  = W_v;
    const __half * __restrict__  D_wg = D_v;
    float * __restrict__         C    = C_v;
    int M_cur     = M_v;
    int blk_local = bx - bq - bk;

    if (bx < bq) {
        W4 = W_q; D_wg = D_q; C = C_q; M_cur = M_q; blk_local = bx;
    } else if (bx < bq + bk) {
        W4 = W_k; D_wg = D_k; C = C_k; M_cur = M_k; blk_local = bx - bq;
    }

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0   = blk_local * 16 + warp * 2;
    const int r1   = r0 + 1;
    const int K8   = K >> 3;

    float sum0 = 0.0f, sum1 = 0.0f;
    for (int kc = 0; kc < K8; kc += 128) {
        const int a_off = (kc << 1) + lane * 8;
        const int4 a0 = *reinterpret_cast<const int4 *>(A8 + a_off + 0);
        const int4 a1 = *reinterpret_cast<const int4 *>(A8 + a_off + 4);
        const int grp = (kc >> 5) + (lane >> 3);

        if (r0 < M_cur) {
            const float dw0 = __half2float(D_wg[static_cast<size_t>(grp) * M_cur + r0]);
            const uint4 w0  = *reinterpret_cast<const uint4 *>(W4 + static_cast<size_t>(r0) * K8 + kc + lane * 4);
            int acc = goss2_sdot4(goss2_decode4_nl4_i8(w0.x),      a0.x, 0);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w0.x >> 4), a0.y, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w0.y),      a0.z, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w0.y >> 4), a0.w, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w0.z),      a1.x, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w0.z >> 4), a1.y, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w0.w),      a1.z, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w0.w >> 4), a1.w, acc);
            sum0 = fmaf(static_cast<float>(acc), dw0, sum0);
        }
        if (r1 < M_cur) {
            const float dw1 = __half2float(D_wg[static_cast<size_t>(grp) * M_cur + r1]);
            const uint4 w1  = *reinterpret_cast<const uint4 *>(W4 + static_cast<size_t>(r1) * K8 + kc + lane * 4);
            int acc = goss2_sdot4(goss2_decode4_nl4_i8(w1.x),      a0.x, 0);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w1.x >> 4), a0.y, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w1.y),      a0.z, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w1.y >> 4), a0.w, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w1.z),      a1.x, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w1.z >> 4), a1.y, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w1.w),      a1.z, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w1.w >> 4), a1.w, acc);
            sum1 = fmaf(static_cast<float>(acc), dw1, sum1);
        }
    }
    sum0 = warp_reduce_sum32(sum0);
    sum1 = warp_reduce_sum32(sum1);
    if (lane == 0) {
        const float da = D_a[0] * kInv127;
        if (r0 < M_cur) C[r0] = sum0 * da;
        if (r1 < M_cur) C[r1] = sum1 * da;
    }
}

// Fast N=1 NL4_I8_G256 split-K=2 per row (4 rows/WG -> doubles WG count & avoids channel camping)
__global__ __launch_bounds__(256, 4)
void goss2_mmvq_nl4_i8_n1_splitk2_kernel(
        const uint32_t * __restrict__ W4,
        const __half * __restrict__   D_wg,
        const int32_t * __restrict__  A8,
        const float * __restrict__    D_a,
        float * __restrict__          C,
        const int M, const int K) {
    constexpr float kInv127 = 1.0f / 127.0f;
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int r_local = warp >> 1; // 0..3
    const int kw      = warp & 1;  // 0 or 1
    const int row     = blockIdx.x * 4 + r_local;
    const int K8      = K >> 3;

    float sum = 0.0f;
    if (row < M) {
        for (int kc = kw * 128; kc < K8; kc += 256) {
            const int a_off = (kc << 1) + lane * 8;
            const int4 a0   = *reinterpret_cast<const int4 *>(A8 + a_off + 0);
            const int4 a1   = *reinterpret_cast<const int4 *>(A8 + a_off + 4);
            const int grp   = (kc >> 5) + (lane >> 3);
            const float dw  = __half2float(D_wg[static_cast<size_t>(grp) * M + row]);
            const uint4 w   = *reinterpret_cast<const uint4 *>(W4 + static_cast<size_t>(row) * K8 + kc + lane * 4);

            int acc = goss2_sdot4(goss2_decode4_nl4_i8(w.x),      a0.x, 0);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w.x >> 4), a0.y, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w.y),      a0.z, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w.y >> 4), a0.w, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w.z),      a1.x, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w.z >> 4), a1.y, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w.w),      a1.z, acc);
            acc     = goss2_sdot4(goss2_decode4_nl4_i8(w.w >> 4), a1.w, acc);
            sum = fmaf(static_cast<float>(acc), dw, sum);
        }
    }

    sum = warp_reduce_sum32(sum);
    __shared__ float smem[4][2];
    if (lane == 0) smem[r_local][kw] = sum;
    goss2_lds_barrier();

    if (kw == 0 && lane == 0 && row < M) {
        C[row] = (smem[r_local][0] + smem[r_local][1]) * (D_a[0] * kInv127);
    }
}

// Fast N=1 NL4_I8_G256 small-M (e.g. M=96 ssm_beta_alpha): 1 row/WG, 8 warps split K
__global__ __launch_bounds__(256, 4)
void goss2_mmvq_nl4_i8_n1_smallm_kernel(
        const uint32_t * __restrict__ W4,
        const __half * __restrict__   D_wg,
        const int32_t * __restrict__  A8,
        const float * __restrict__    D_a,
        float * __restrict__          C,
        const int M, const int K) {
    constexpr float kInv127 = 1.0f / 127.0f;
    const int row  = blockIdx.x;
    if (row >= M) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K8   = K >> 3;

    float sum = 0.0f;
    for (int kc = warp * 128; kc < K8; kc += 8 * 128) {
        const int a_off = (kc << 1) + lane * 8;
        const int4 a0   = *reinterpret_cast<const int4 *>(A8 + a_off + 0);
        const int4 a1   = *reinterpret_cast<const int4 *>(A8 + a_off + 4);
        const int grp   = (kc >> 5) + (lane >> 3);
        const float dw  = __half2float(D_wg[static_cast<size_t>(grp) * M + row]);
        const uint4 w   = *reinterpret_cast<const uint4 *>(W4 + static_cast<size_t>(row) * K8 + kc + lane * 4);

        int acc = goss2_sdot4(goss2_decode4_nl4_i8(w.x),      a0.x, 0);
        acc     = goss2_sdot4(goss2_decode4_nl4_i8(w.x >> 4), a0.y, acc);
        acc     = goss2_sdot4(goss2_decode4_nl4_i8(w.y),      a0.z, acc);
        acc     = goss2_sdot4(goss2_decode4_nl4_i8(w.y >> 4), a0.w, acc);
        acc     = goss2_sdot4(goss2_decode4_nl4_i8(w.z),      a1.x, acc);
        acc     = goss2_sdot4(goss2_decode4_nl4_i8(w.z >> 4), a1.y, acc);
        acc     = goss2_sdot4(goss2_decode4_nl4_i8(w.w),      a1.z, acc);
        acc     = goss2_sdot4(goss2_decode4_nl4_i8(w.w >> 4), a1.w, acc);
        sum = fmaf(static_cast<float>(acc), dw, sum);
    }

    sum = warp_reduce_sum32(sum);
    __shared__ float smem[8];
    if (lane == 0) smem[warp] = sum;
    goss2_lds_barrier();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem[w];
        C[row] = tot * (D_a[0] * kInv127);
    }
}

static __device__ __forceinline__ uint32_t goss2_f32_to_ordered_u32(float v) {
    v = v + 0.0f; // normalize -0.0f -> +0.0f
    if (isnan(v)) v = -1e38f;
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Exact deterministic GPU Top-K + page-list builder (4-pass 8-bit radix selection + Wave32 ballot emit).
// Grid: dim3(n_kv_heads, n), Block: 256.
__global__ __launch_bounds__(256, 4)
void goss2_topk_meankey_build_plist_kernel(
        const float * __restrict__   d_scores,      // [n, n_kv_heads, n_mid_max]
        const int32_t * __restrict__ d_lp_to_vslot, // [n_kv_heads, max_pages]
        int2 * __restrict__          d_page_list,   // [n, n_kv_heads, max_sel]
        const int                    n_kv_heads,
        const int                    max_pages,
        const int                    n_mid_max,
        const int                    active_pages,
        const int                    pos_start,
        const int                    committed,
        const int                    max_sel) {
    const int hkv  = blockIdx.x;
    const int tq   = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int pq     = pos_start + tq;
    const int np     = (pq >> 6) + 1;
    const int loc_lo = max(4, (np > 16) ? (np - 16) : 0);
    const int pe     = min(loc_lo, committed);
    const int nmid   = (pe > 4) ? (pe - 4) : 0;

    const int32_t * lp2v = d_lp_to_vslot + static_cast<size_t>(hkv) * max_pages;
    int2 * dst           = d_page_list + (static_cast<size_t>(tq) * n_kv_heads + hkv) * max_sel;

    if (np <= active_pages || nmid <= 0) {
        for (int i = tid; i < max_sel; i += 256) {
            dst[i] = (i < np) ? make_int2(lp2v[i], i) : make_int2(-1, 0);
        }
        return;
    }

    const int tail_cnt = np - pe;
    const int k_mid    = (active_pages > 4 + tail_cnt) ? min(nmid, active_pages - 4 - tail_cnt) : 0;

    if (tid < 4) {
        dst[tid] = make_int2(lp2v[tid], tid);
    }
    for (int i = tid; i < tail_cnt; i += 256) {
        const int lp = pe + i;
        dst[4 + k_mid + i] = make_int2(lp2v[lp], lp);
    }
    for (int i = 4 + k_mid + tail_cnt + tid; i < max_sel; i += 256) {
        dst[i] = make_int2(-1, 0);
    }
    if (k_mid <= 0) return;

    const float * sc = d_scores + (static_cast<size_t>(tq) * n_kv_heads + hkv) * n_mid_max;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_thresh;
    __shared__ uint32_t s_rem_k;

    uint32_t prefix     = 0u;
    uint32_t match_mask = 0u;
    uint32_t rem_k      = static_cast<uint32_t>(k_mid);

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        s_hist[tid] = 0u;
        goss2_lds_barrier();

        for (int i = tid; i < nmid; i += 256) {
            const uint32_t key = goss2_f32_to_ordered_u32(sc[i]);
            if ((key & match_mask) == prefix) {
                atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        goss2_lds_barrier();

        const uint32_t bin = 255u - static_cast<uint32_t>(tid);
        const uint32_t c   = s_hist[bin];
        uint32_t w_inc = c;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up(w_inc, off, 32);
            if (lane >= off) w_inc += up;
        }
        if (lane == 31) s_warp[warp] = w_inc;
        goss2_lds_barrier();

        uint32_t w_base = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) w_base += s_warp[w];
        }
        const uint32_t inc = w_base + w_inc;
        const uint32_t exc = inc - c;
        if (exc < rem_k && rem_k <= inc) {
            s_thresh = prefix | (bin << shift);
            s_rem_k  = rem_k - exc;
        }
        goss2_lds_barrier();

        prefix      = s_thresh;
        rem_k       = s_rem_k;
        match_mask |= (0xFFu << shift);
    }

    const uint32_t thresh    = prefix;
    const uint32_t lane_mask = (1u << lane) - 1u;
    uint32_t eq_seen         = 0u;
    uint32_t out_seen        = 0u;
    const int n_chunks       = (nmid + 255) >> 8;

    for (int ch = 0; ch < n_chunks; ++ch) {
        const int idx = (ch << 8) + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (idx < nmid) {
            const uint32_t key = goss2_f32_to_ordered_u32(sc[idx]);
            is_gt = (key > thresh);
            is_eq = (key == thresh);
        }

        const uint32_t eq_ballot = static_cast<uint32_t>(__ballot(is_eq));
        if (lane == 0) s_warp[warp] = __popc(eq_ballot);
        goss2_lds_barrier();

        uint32_t eq_w_off = 0u;
        uint32_t eq_tot   = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) eq_w_off += s_warp[w];
            eq_tot += s_warp[w];
        }
        const uint32_t eq_rank = eq_seen + eq_w_off + __popc(eq_ballot & lane_mask);
        eq_seen += eq_tot;
        goss2_lds_barrier();

        const bool pick = is_gt || (is_eq && eq_rank < rem_k);
        const uint32_t pk_ballot = static_cast<uint32_t>(__ballot(pick));
        if (lane == 0) s_warp[warp] = __popc(pk_ballot);
        goss2_lds_barrier();

        uint32_t pk_w_off = 0u;
        uint32_t pk_tot   = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) pk_w_off += s_warp[w];
            pk_tot += s_warp[w];
        }
        if (pick) {
            const uint32_t out_pos = out_seen + pk_w_off + __popc(pk_ballot & lane_mask);
            const int lp = 4 + idx;
            dst[4 + out_pos] = make_int2(lp2v[lp], lp);
        }
        out_seen += pk_tot;
        goss2_lds_barrier();
    }
}

// =============================================================================
// Milestone M1: DMTP / DFlash2 W4_G256 Drafter Kernels (11 kernels, all SCR=0)
// =============================================================================
__global__ __launch_bounds__(256, 4)
void goss2_quant_f32_to_a8_split_kernel(
        const float * __restrict__ X,
        const float * __restrict__ Gamma,
        int32_t * __restrict__     A_hi,
        int32_t * __restrict__     A_lo,
        float * __restrict__       D_a,
        const int                  N,
        const int                  K,
        const float                eps) {
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K8   = K >> 3;
    const float * xrow = X + static_cast<size_t>(col) * K;

    __shared__ float s_red[8];
    float inv_rms = 1.0f;
    if (Gamma != nullptr) {
        float sum2 = 0.0f;
        for (int k8 = tid; k8 < K8; k8 += 256) {
            const float4 v0 = *reinterpret_cast<const float4 *>(xrow + k8 * 8 + 0);
            const float4 v1 = *reinterpret_cast<const float4 *>(xrow + k8 * 8 + 4);
            sum2 += v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
                  + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
        }
        sum2 = warp_reduce_sum32(sum2);
        if (lane == 0) s_red[warp] = sum2;
        goss2_lds_barrier();
        float tot2 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot2 += s_red[w];
        inv_rms = rsqrtf(tot2 / static_cast<float>(K) + eps);
        goss2_lds_barrier();
    }

    float amax = 0.0f;
    for (int k8 = tid; k8 < K8; k8 += 256) {
        const float4 v0 = *reinterpret_cast<const float4 *>(xrow + k8 * 8 + 0);
        const float4 v1 = *reinterpret_cast<const float4 *>(xrow + k8 * 8 + 4);
        if (Gamma != nullptr) {
            const float4 g0 = *reinterpret_cast<const float4 *>(Gamma + k8 * 8 + 0);
            const float4 g1 = *reinterpret_cast<const float4 *>(Gamma + k8 * 8 + 4);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0.x * inv_rms * g0.x), fabsf(v0.y * inv_rms * g0.y)),
                                     fmaxf(fabsf(v0.z * inv_rms * g0.z), fabsf(v0.w * inv_rms * g0.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x * inv_rms * g1.x), fabsf(v1.y * inv_rms * g1.y)),
                                     fmaxf(fabsf(v1.z * inv_rms * g1.z), fabsf(v1.w * inv_rms * g1.w))));
        } else {
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        }
    }
    amax = goss::warp_reduce_max<32>(amax);
    if (lane == 0) s_red[warp] = amax;
    goss2_lds_barrier();
    float row_amax = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) row_amax = fmaxf(row_amax, s_red[w]);

    const float scale = row_amax * (1.0f / 119.0f);
    const float inv   = (row_amax > 0.0f) ? (119.0f / row_amax) : 0.0f;
    if (tid == 0) D_a[col] = scale;

    int32_t * ah_row = A_hi + static_cast<size_t>(col) * K8;
    int32_t * al_row = A_lo + static_cast<size_t>(col) * K8;
    for (int k8 = tid; k8 < K8; k8 += 256) {
        const float4 v0 = *reinterpret_cast<const float4 *>(xrow + k8 * 8 + 0);
        const float4 v1 = *reinterpret_cast<const float4 *>(xrow + k8 * 8 + 4);
        float vf[8];
        if (Gamma != nullptr) {
            const float4 g0 = *reinterpret_cast<const float4 *>(Gamma + k8 * 8 + 0);
            const float4 g1 = *reinterpret_cast<const float4 *>(Gamma + k8 * 8 + 4);
            vf[0] = v0.x * inv_rms * g0.x; vf[1] = v0.y * inv_rms * g0.y;
            vf[2] = v0.z * inv_rms * g0.z; vf[3] = v0.w * inv_rms * g0.w;
            vf[4] = v1.x * inv_rms * g1.x; vf[5] = v1.y * inv_rms * g1.y;
            vf[6] = v1.z * inv_rms * g1.z; vf[7] = v1.w * inv_rms * g1.w;
        } else {
            vf[0] = v0.x; vf[1] = v0.y; vf[2] = v0.z; vf[3] = v0.w;
            vf[4] = v1.x; vf[5] = v1.y; vf[6] = v1.z; vf[7] = v1.w;
        }
        int32_t ph = 0, pl = 0;
        goss::pack8_a8_split(vf, inv, ph, pl);
        ah_row[k8] = ph;
        al_row[k8] = pl;
    }
}

__global__ __launch_bounds__(256, 4)
void goss2_dflash_rmsnorm_f32_kernel(
        const float * __restrict__ X,
        const float * __restrict__ Gamma,
        float *       __restrict__ Out,
        const int                  D,
        const float                eps) {
    const int col  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float * xrow = X + static_cast<size_t>(col) * D;
    float *       orow = Out + static_cast<size_t>(col) * D;

    float sum2 = 0.0f;
    for (int d = tid * 4; d < D; d += 256 * 4) {
        const float4 xv = *reinterpret_cast<const float4 *>(xrow + d);
        sum2 += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
    }
    sum2 = warp_reduce_sum32(sum2);
    __shared__ float s_red[8];
    if (lane == 0) s_red[warp] = sum2;
    goss2_lds_barrier();

    float tot2 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot2 += s_red[w];
    const float inv_rms = rsqrtf(tot2 / static_cast<float>(D) + eps);
    goss2_lds_barrier(); // safe when Out == X

    for (int d = tid * 4; d < D; d += 256 * 4) {
        const float4 xv = *reinterpret_cast<const float4 *>(xrow + d);
        if (Gamma != nullptr) {
            const float4 gv = *reinterpret_cast<const float4 *>(Gamma + d);
            *reinterpret_cast<float4 *>(orow + d) = make_float4(
                xv.x * inv_rms * gv.x,
                xv.y * inv_rms * gv.y,
                xv.z * inv_rms * gv.z,
                xv.w * inv_rms * gv.w);
        } else {
            *reinterpret_cast<float4 *>(orow + d) = make_float4(
                xv.x * inv_rms,
                xv.y * inv_rms,
                xv.z * inv_rms,
                xv.w * inv_rms);
        }
    }
}

template <bool ADD_RES>
__global__ __launch_bounds__(256, 4)
void goss2_dflash2_conv_f32_kernel(
        const float * __restrict__ Hidden,
        const float * __restrict__ Dynamic,
        const float * __restrict__ Base,
        const float * __restrict__ Residual,
        float *       __restrict__ Dst,
        const int                  D,
        const int                  kernel_size,
        const int                  n_groups,
        const int                  group_size,
        const int                  block_size,
        const int                  side) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    if (d >= D) return;
    const int t       = blockIdx.y;
    const int p       = t % block_size;
    const int g       = d / group_size;
    const int n_taps  = (kernel_size < block_size) ? kernel_size : block_size;
    const int max_tap = (p + 1 < n_taps) ? (p + 1) : n_taps;

    const float * dyn_t  = Dynamic + (static_cast<size_t>(t) * 2 + side) * static_cast<size_t>(kernel_size * n_groups) + g;
    const float * base_s = Base + static_cast<size_t>(side) * kernel_size * D + d;

    float acc = 0.0f;
    for (int tap = 0; tap < max_tap; ++tap) {
        const float dyn_c = dyn_t[static_cast<size_t>(tap) * n_groups];
        const float bas_c = base_s[static_cast<size_t>(tap) * D];
        const float val   = Hidden[static_cast<size_t>(t - tap) * D + d];
        const float term  = (dyn_c + bas_c) * val;
        acc = (tap == 0) ? term : (acc + term);
    }
    const size_t idx = static_cast<size_t>(t) * D + d;
    if constexpr (ADD_RES) {
        Dst[idx] = Residual[idx] + acc;
    } else {
        Dst[idx] = acc;
    }
}

__global__ __launch_bounds__(256, 4)
void goss2_dflash_swiglu_f32_kernel(
        const float * __restrict__ Gate,
        const float * __restrict__ Up,
        float *       __restrict__ Out,
        const int                  total_elems) {
    const int idx4 = blockIdx.x * 256 + threadIdx.x;
    const int n4   = total_elems >> 2;
    if (idx4 < n4) {
        const float4 g = reinterpret_cast<const float4 *>(Gate)[idx4];
        const float4 u = reinterpret_cast<const float4 *>(Up)[idx4];
        reinterpret_cast<float4 *>(Out)[idx4] = make_float4(
            goss::silu_f32(g.x) * u.x,
            goss::silu_f32(g.y) * u.y,
            goss::silu_f32(g.z) * u.z,
            goss::silu_f32(g.w) * u.w);
    }
}

__global__ __launch_bounds__(128, 4)
void goss2_dflash_qk_norm_mrope_f32_kernel(
        float *       __restrict__ Q,
        float *       __restrict__ K,
        const float * __restrict__ q_norm_w,
        const float * __restrict__ k_norm_w,
        const int                  n_heads,
        const int                  n_kv_heads,
        const int                  head_dim,
        const int                  pos_start,
        const float                rope_theta,
        const float                eps) {
    const int t     = blockIdx.x;
    const int h_all = blockIdx.y;
    const int d     = threadIdx.x;
    if (d >= head_dim) return;
    const int warp  = d >> 5;
    const int lane  = d & 31;

    const bool is_q = (h_all < n_heads);
    float * vec = is_q
        ? (Q + (static_cast<size_t>(t) * n_heads + h_all) * head_dim)
        : (K + (static_cast<size_t>(t) * n_kv_heads + (h_all - n_heads)) * head_dim);
    const float * nw = is_q ? q_norm_w : k_norm_w;

    const float x = vec[d];
    const float g = nw[d];

    float sum2 = warp_reduce_sum32(x * x);
    __shared__ float s_red[4];
    __shared__ float sh[128];
    if (lane == 0) s_red[warp] = sum2;
    goss2_lds_barrier();

    float tot2 = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    const float inv_rms = rsqrtf(tot2 / static_cast<float>(head_dim) + eps);
    sh[d] = x * inv_rms * g;
    goss2_lds_barrier();

    const int half_d = head_dim >> 1;
    if (d < half_d) {
        const float pos   = static_cast<float>(pos_start + t);
        const float theta = pos * powf(rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
        float s, c;
        sincosf(theta, &s, &c);
        const float x0 = sh[d];
        const float x1 = sh[d + half_d];
        vec[d]          = x0 * c - x1 * s;
        vec[d + half_d] = x0 * s + x1 * c;
    }
}

__global__ __launch_bounds__(128, 4)
void goss2_dflash_kv_norm_mrope_store_f16_kernel(
        const float * __restrict__ K_proj,
        const float * __restrict__ V_proj,
        const float * __restrict__ k_norm_w,
        __half *      __restrict__ k_ring_f16,
        __half *      __restrict__ v_ring_f16,
        const int                  n_kv_heads,
        const int                  head_dim,
        const int                  kv_ring_slots,
        const int                  pos_start,
        const float                rope_theta,
        const float                eps) {
    const int t    = blockIdx.x;
    const int hkv  = blockIdx.y;
    const int d    = threadIdx.x;
    if (d >= head_dim) return;
    const int warp = d >> 5;
    const int lane = d & 31;

    const size_t in_idx = (static_cast<size_t>(t) * n_kv_heads + hkv) * head_dim + d;
    const float x = K_proj[in_idx];
    const float g = k_norm_w[d];

    float sum2 = warp_reduce_sum32(x * x);
    __shared__ float s_red[4];
    __shared__ float sk[128];
    if (lane == 0) s_red[warp] = sum2;
    goss2_lds_barrier();

    float tot2 = s_red[0] + s_red[1] + s_red[2] + s_red[3];
    const float inv_rms = rsqrtf(tot2 / static_cast<float>(head_dim) + eps);
    sk[d] = x * inv_rms * g;
    goss2_lds_barrier();

    const int pos_cur = pos_start + t;
    const int half_d  = head_dim >> 1;
    if (d < half_d) {
        const float theta = static_cast<float>(pos_cur)
                          * powf(rope_theta, -2.0f * static_cast<float>(d) / static_cast<float>(head_dim));
        float s, c;
        sincosf(theta, &s, &c);
        const float x0 = sk[d];
        const float x1 = sk[d + half_d];
        sk[d]          = x0 * c - x1 * s;
        sk[d + half_d] = x0 * s + x1 * c;
    }
    goss2_lds_barrier();

    const int slot = pos_cur % kv_ring_slots;
    const size_t out_idx = (static_cast<size_t>(hkv) * kv_ring_slots + slot) * head_dim + d;
    k_ring_f16[out_idx] = __float2half(sk[d]);
    v_ring_f16[out_idx] = __float2half(V_proj[in_idx]);
}

__global__ __launch_bounds__(256, 2)
void goss2_dflash_swa_attn_f16_kernel(
        const float *  __restrict__ Q,
        const float *  __restrict__ K_blk,
        const float *  __restrict__ V_blk,
        const __half * __restrict__ k_ring_f16,
        const __half * __restrict__ v_ring_f16,
        float *        __restrict__ Out,
        const int                   N_q,
        const int                   n_heads,
        const int                   n_kv_heads,
        const int                   kv_ring_slots,
        const int                   kv_start_pos,
        const int                   kv_len,
        const int                   pos_start,
        const int                   swa_window) {
    constexpr int   D        = 128;
    constexpr float kKqScale = 0.08838834764831845f; // 1 / sqrt(128)
    const int tq   = blockIdx.x;
    const int hq   = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int hkv = hq / (n_heads / n_kv_heads);
    const int p1  = pos_start + tq;
    int pk_begin  = p1 - swa_window + 1;
    if (pk_begin < kv_start_pos) pk_begin = kv_start_pos;
    if (pk_begin < 0) pk_begin = 0;

    const float4 q4 = *reinterpret_cast<const float4 *>(Q + (static_cast<size_t>(tq) * n_heads + hq) * D + lane * 4);
    const float q_r[4] = {q4.x * kKqScale, q4.y * kKqScale, q4.z * kKqScale, q4.w * kKqScale};

    float m_i = -1e38f;
    float l_i = 0.0f;
    float o_r[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const size_t kv_head_base = static_cast<size_t>(hkv) * kv_ring_slots;
    int pk   = pk_begin + warp;
    int slot = (pk < kv_len) ? (pk % kv_ring_slots) : 0;

    for (; pk < kv_len; pk += 8) {
        const size_t base = (kv_head_base + slot) * D + lane * 4;
        const __half2 * kh = reinterpret_cast<const __half2 *>(k_ring_f16 + base);
        const __half2 * vh = reinterpret_cast<const __half2 *>(v_ring_f16 + base);
        const float2 kf0 = __half22float2(kh[0]);
        const float2 kf1 = __half22float2(kh[1]);
        const float2 vf0 = __half22float2(vh[0]);
        const float2 vf1 = __half22float2(vh[1]);

        float dot = q_r[0] * kf0.x + q_r[1] * kf0.y + q_r[2] * kf1.x + q_r[3] * kf1.y;
        dot = warp_reduce_sum32(dot);

        const float m_new = fmaxf(m_i, dot);
        const float alpha = __expf(m_i - m_new);
        const float p     = __expf(dot - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        o_r[0] = fmaf(p, vf0.x, o_r[0] * alpha);
        o_r[1] = fmaf(p, vf0.y, o_r[1] * alpha);
        o_r[2] = fmaf(p, vf1.x, o_r[2] * alpha);
        o_r[3] = fmaf(p, vf1.y, o_r[3] * alpha);

        slot += 8;
        if (slot >= kv_ring_slots) slot -= kv_ring_slots;
    }

    if (warp < N_q) {
        const size_t blk_off = (static_cast<size_t>(warp) * n_kv_heads + hkv) * D + lane * 4;
        const float4 kv = *reinterpret_cast<const float4 *>(K_blk + blk_off);
        const float4 vv = *reinterpret_cast<const float4 *>(V_blk + blk_off);

        float dot = q_r[0] * kv.x + q_r[1] * kv.y + q_r[2] * kv.z + q_r[3] * kv.w;
        dot = warp_reduce_sum32(dot);

        const float m_new = fmaxf(m_i, dot);
        const float alpha = (m_i > -1e30f) ? __expf(m_i - m_new) : 0.0f;
        const float p     = __expf(dot - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        o_r[0] = fmaf(p, vv.x, o_r[0] * alpha);
        o_r[1] = fmaf(p, vv.y, o_r[1] * alpha);
        o_r[2] = fmaf(p, vv.z, o_r[2] * alpha);
        o_r[3] = fmaf(p, vv.w, o_r[3] * alpha);
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][128];
    if (lane == 0) {
        s_m[warp] = m_i;
        s_l[warp] = l_i;
    }
    s_o[warp][lane * 4 + 0] = o_r[0];
    s_o[warp][lane * 4 + 1] = o_r[1];
    s_o[warp][lane * 4 + 2] = o_r[2];
    s_o[warp][lane * 4 + 3] = o_r[3];
    goss2_lds_barrier();

    if (tid < 128) {
        float m_max = -1e38f;
#pragma unroll
        for (int w = 0; w < 8; ++w) m_max = fmaxf(m_max, s_m[w]);

        float l_tot = 0.0f;
        float o_tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float sw = (s_l[w] > 0.0f) ? __expf(s_m[w] - m_max) : 0.0f;
            l_tot += s_l[w] * sw;
            o_tot += s_o[w][tid] * sw;
        }
        Out[(static_cast<size_t>(tq) * n_heads + hq) * D + tid] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    }
}

__global__ __launch_bounds__(256, 2)
void goss2_dflash_topk16_stage1_kernel(
        const float * __restrict__ Logits,
        float *       __restrict__ Tmp_val,
        int32_t *     __restrict__ Tmp_id,
        const int                  vocab_size) {
    constexpr int SPLIT_V   = 64;
    constexpr int TOP_K     = 16;
    constexpr int kShardCap = 4224;

    const int s    = blockIdx.x;
    const int pos  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int beg = static_cast<int>((static_cast<int64_t>(s) * vocab_size) / SPLIT_V);
    const int end = static_cast<int>((static_cast<int64_t>(s + 1) * vocab_size) / SPLIT_V);
    const int n   = end - beg;
    const float * row = Logits + static_cast<size_t>(pos) * vocab_size;

    __shared__ float   s_log[kShardCap];
    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];

    for (int i = tid; i < n; i += 256) {
        s_log[i] = row[beg + i];
    }
    goss2_lds_barrier();

    const size_t out_base = (static_cast<size_t>(pos) * SPLIT_V + s) * TOP_K;
    for (int k = 0; k < TOP_K; ++k) {
        float   best_v = -1e38f;
        int32_t best_i = -1;
        for (int i = tid; i < n; i += 256) {
            const float   v   = s_log[i];
            const int32_t idx = beg + i;
            if (v > best_v || (v == best_v && (best_i < 0 || idx < best_i))) {
                best_v = v;
                best_i = idx;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor(best_v, off, 32);
            const int32_t oi = __shfl_xor(best_i, off, 32);
            if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_val[warp] = best_v;
            s_idx[warp] = best_i;
        }
        goss2_lds_barrier();
        if (tid == 0) {
            float   fv = s_val[0];
            int32_t fi = s_idx[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_idx[w] >= 0 && (fi < 0 || s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi))) {
                    fv = s_val[w];
                    fi = s_idx[w];
                }
            }
            if (fi >= beg && fi < end) {
                s_log[fi - beg] = __int_as_float(0xff800000);
            }
            Tmp_val[out_base + k] = fv;
            Tmp_id[out_base + k]  = fi;
        }
        goss2_lds_barrier();
    }
}

__global__ __launch_bounds__(256, 4)
void goss2_dflash_topk16_stage2_kernel(
        const float *   __restrict__ Tmp_val,
        const int32_t * __restrict__ Tmp_id,
        int32_t *       __restrict__ Cand,
        float *         __restrict__ Unary) {
    constexpr int N_IN  = 64 * 16;
    constexpr int TOP_K = 16;

    const int pos  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float   s_tv[N_IN];
    __shared__ int32_t s_ti[N_IN];
    __shared__ int32_t s_picked[TOP_K];
    __shared__ float   s_val[8];
    __shared__ int32_t s_j[8];
    __shared__ int32_t s_id[8];

    const size_t in_base = static_cast<size_t>(pos) * N_IN;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int j = m * 256 + tid;
        s_tv[j] = Tmp_val[in_base + j];
        s_ti[j] = Tmp_id[in_base + j];
    }
    goss2_lds_barrier();

    const size_t out_base = static_cast<size_t>(pos) * TOP_K;
    for (int k = 0; k < TOP_K; ++k) {
        float   best_v  = -1e38f;
        int32_t best_j  = -1;
        int32_t best_id = -1;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int j = m * 256 + tid;
            bool already = false;
            for (int p = 0; p < k; ++p) {
                if (j == s_picked[p]) already = true;
            }
            const int32_t id = s_ti[j];
            if (!already && id >= 0) {
                const float v = s_tv[j];
                if (best_j < 0 || v > best_v || (v == best_v && id < best_id)) {
                    best_v  = v;
                    best_j  = j;
                    best_id = id;
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov  = __shfl_xor(best_v,  off, 32);
            const int32_t oj  = __shfl_xor(best_j,  off, 32);
            const int32_t oid = __shfl_xor(best_id, off, 32);
            if (oj >= 0 && (best_j < 0 || ov > best_v || (ov == best_v && oid < best_id))) {
                best_v  = ov;
                best_j  = oj;
                best_id = oid;
            }
        }
        if (lane == 0) {
            s_val[warp] = best_v;
            s_j[warp]   = best_j;
            s_id[warp]  = best_id;
        }
        goss2_lds_barrier();
        if (tid == 0) {
            float   fv  = s_val[0];
            int32_t fj  = s_j[0];
            int32_t fid = s_id[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_j[w] >= 0 && (fj < 0 || s_val[w] > fv || (s_val[w] == fv && s_id[w] < fid))) {
                    fv  = s_val[w];
                    fj  = s_j[w];
                    fid = s_id[w];
                }
            }
            s_picked[k]         = fj;
            Cand[out_base + k]  = fid;
            Unary[out_base + k] = fv;
        }
        goss2_lds_barrier();
    }
}

__global__ __launch_bounds__(256, 4)
void goss2_dflash_selector_score_w4_g256_kernel(
        const int32_t * __restrict__ Prev_q,
        const __half *  __restrict__ Prev_d,
        const int32_t * __restrict__ Next_q,
        const __half *  __restrict__ Next_d,
        const float *   __restrict__ Gate,
        const int32_t * __restrict__ Cand,
        const float *   __restrict__ Unary,
        float *         __restrict__ Scores,
        const int                    rank,
        const int                    top_k,
        const int32_t                anchor_tok) {
    const int p   = blockIdx.x;
    const int pos = blockIdx.y;
    if (pos == 0 && p > 0) return;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int rank8 = rank >> 3;

    const int32_t pred_tok = (pos == 0) ? anchor_tok : Cand[static_cast<size_t>(pos - 1) * top_k + p];

    __shared__ float s_cond[256];
    if (warp == 0) {
        const float   dp = __half2float(Prev_d[pred_tok]);
        const int32_t wp = Prev_q[static_cast<size_t>(pred_tok) * rank8 + lane];
        const float4  g0 = *reinterpret_cast<const float4 *>(Gate + static_cast<size_t>(pos) * rank + lane * 8 + 0);
        const float4  g1 = *reinterpret_cast<const float4 *>(Gate + static_cast<size_t>(pos) * rank + lane * 8 + 4);
        const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float pf = static_cast<float>((static_cast<int32_t>(wp << (28 - 4 * j))) >> 28) * dp;
            s_cond[lane * 8 + j] = pf * gv[j];
        }
    }
    goss2_lds_barrier();

    for (int sub = 0; sub < 2; ++sub) {
        const int k = warp * 2 + sub;
        if (k < top_k) {
            const int32_t succ_tok = Cand[static_cast<size_t>(pos) * top_k + k];
            const float   dn       = __half2float(Next_d[succ_tok]);
            const int32_t wn       = Next_q[static_cast<size_t>(succ_tok) * rank8 + lane];
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float nf = static_cast<float>((static_cast<int32_t>(wn << (28 - 4 * j))) >> 28);
                dot = fmaf(nf, s_cond[lane * 8 + j], dot);
            }
            dot *= dn;
            dot = warp_reduce_sum32(dot);
            if (lane == 0) {
                Scores[(static_cast<size_t>(pos) * top_k + p) * top_k + k] = dot + Unary[static_cast<size_t>(pos) * top_k + k];
            }
        }
    }
}

// =============================================================================
// Milestone M2: Mallard MLA (q4_1 g32) + FP8 Indexer + Absorbed Attention
// =============================================================================
__device__ __forceinline__ float goss2_warp_reduce_min32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fminf(v, __shfl_xor(v, off, 32));
    }
    return v;
}

__device__ __forceinline__ uint8_t goss2_fp8_e4m3fn_encode(float v) {
    uint32_t u = __float_as_uint(v);
    const uint32_t sign_bit = (u >> 24) & 0x80u;
    uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) return 0x00u; // NaN guard
    if (abs_u >= 0x43E00000u) return static_cast<uint8_t>(sign_bit | 0x7Eu); // >= 448.0 -> 448.0
    if (abs_u <= 0x3A800000u) return 0x00u; // <= 2^-10 ties-to-even -> 0.0
    if (abs_u < 0x3C800000u) {
        // Subnormals in (2^-10, 2^-6): steps of 2^-9
        const float a = __uint_as_float(abs_u);
        const uint32_t m = static_cast<uint32_t>(rintf(a * 512.0f));
        if (m == 0u) return 0x00u;
        if (m >= 8u) return static_cast<uint8_t>(sign_bit | 0x08u); // exp=1, mant=0
        return static_cast<uint8_t>(sign_bit | m);
    }
    uint32_t exp8 = ((abs_u >> 23) & 0xFFu) - 120u;
    uint32_t mant32 = abs_u & 0x7FFFFFu;
    uint32_t mant8 = mant32 >> 20;
    const uint32_t rem = mant32 & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (mant8 & 1u) != 0u)) {
        ++mant8;
        if (mant8 == 8u) {
            mant8 = 0u;
            ++exp8;
        }
    }
    if (exp8 >= 15u) {
        exp8 = 15u;
        if (mant8 > 6u) mant8 = 6u;
    }
    return static_cast<uint8_t>(sign_bit | (exp8 << 3) | mant8);
}

__device__ __forceinline__ float goss2_fp8_e4m3fn_decode_code(uint32_t code) {
    const uint32_t sign = (code >> 7) & 1u;
    const uint32_t exp  = (code >> 3) & 0xFu;
    const uint32_t mant = code & 0x7u;
    if (exp == 15u && mant == 7u) return 0.0f;
    float val = (exp == 0u)
        ? ldexpf(static_cast<float>(mant), -9)
        : ldexpf(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
    return (sign != 0u && val != 0.0f) ? -val : val;
}

__device__ __forceinline__ void goss2_q4_pack_wave32(
        float x, __half2 * dst_dm, uint8_t * dst_qs, int lane) {
    const float mn = goss2_warp_reduce_min32(x);
    const float mx = goss::warp_reduce_max<32>(x);
    float d = (mx - mn) / 15.0f;
    if (d == 0.0f) d = 1.0f;
    const int q = min(15, max(0, static_cast<int>(rintf((x - mn) / d))));
    const int q_hi = __shfl_down(q, 16, 32);
    if (lane < 16) {
        dst_qs[lane] = static_cast<uint8_t>(q | (q_hi << 4));
    }
    if (lane == 0) {
        *dst_dm = __halves2half2(__float2half_rn(d), __float2half_rn(mn));
    }
}

// 1. RMS inverse scale s_g = rsqrt(mean_256(k_pre^2) + eps)
// Grid: dim3(T, n_kv_heads), Block: 256
__global__ __launch_bounds__(256, 4)
void goss2_mallard_rms_scale_s_kernel(
        const float * __restrict__ d_k_pre,
        float * __restrict__       d_s_scale,
        const int                  n_kv_heads,
        const int                  head_dim,
        const int                  pos_start,
        const float                eps) {
    const int t    = blockIdx.x;
    const int g    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float x = (tid < head_dim)
        ? d_k_pre[(static_cast<size_t>(t) * n_kv_heads + g) * head_dim + tid]
        : 0.0f;
    float sum2 = warp_reduce_sum32(x * x);
    __shared__ float s_red[8];
    if (lane == 0) s_red[warp] = sum2;
    goss2_lds_barrier();

    if (tid == 0) {
        float tot2 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot2 += s_red[w];
        d_s_scale[static_cast<size_t>(pos_start + t) * n_kv_heads + g] =
            rsqrtf(tot2 / static_cast<float>(head_dim) + eps);
    }
}

// 2. Pack MLA latent c [T, r] into SoA q4_1 g32
// Grid: dim3(r / 32, T), Block: 32
__global__ __launch_bounds__(32, 8)
void goss2_mallard_q4_pack_latent_kernel(
        const float * __restrict__ d_c,
        __half2 * __restrict__     d_latent_dm,
        uint8_t * __restrict__     d_latent_qs,
        const int                  rank,
        const int                  pos_start) {
    const int blk  = blockIdx.x;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;
    const int n_blk = rank >> 5;

    const float x = d_c[static_cast<size_t>(t) * rank + blk * 32 + lane];
    const size_t pos = static_cast<size_t>(pos_start + t);
    goss2_q4_pack_wave32(
        x,
        d_latent_dm + pos * n_blk + blk,
        d_latent_qs + pos * (rank >> 1) + blk * 16,
        lane);
}

// 3. Apply s_g * k_norm_eff[:64] + partial NeoX RoPE (rot=64) + pack q4_1 g32
// Grid: dim3(n_kv_heads, T), Block: 64
__global__ __launch_bounds__(64, 4)
void goss2_mallard_krope_scale_rope_q4_pack_kernel(
        const float * __restrict__ d_kr_raw,
        const float * __restrict__ d_s_scale,
        const float * __restrict__ d_k_norm_eff,
        __half2 * __restrict__     d_krope_dm,
        uint8_t * __restrict__     d_krope_qs,
        const int                  n_kv_heads,
        const int                  pos_start,
        const float                rope_theta) {
    const int g    = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const size_t pos = static_cast<size_t>(pos_start + t);
    const float sg = d_s_scale[pos * n_kv_heads + g];
    const float kn = d_k_norm_eff[tid];
    const float kr = d_kr_raw[(static_cast<size_t>(t) * n_kv_heads + g) * 64 + tid] * sg * kn;

    __shared__ float sh_kr[64];
    sh_kr[tid] = kr;
    goss2_lds_barrier();

    if (tid < 32) {
        const float theta = static_cast<float>(pos) * powf(rope_theta, -2.0f * static_cast<float>(tid) / 64.0f);
        float s, c;
        sincosf(theta, &s, &c);
        const float x0 = sh_kr[tid];
        const float x1 = sh_kr[tid + 32];
        sh_kr[tid]      = x0 * c - x1 * s;
        sh_kr[tid + 32] = x0 * s + x1 * c;
    }
    goss2_lds_barrier();

    const float val = sh_kr[tid];
    goss2_q4_pack_wave32(
        val,
        d_krope_dm + (pos * n_kv_heads + g) * 2 + warp,
        d_krope_qs + (pos * n_kv_heads + g) * 32 + warp * 16,
        lane);
}

// 4. Indexer k_I partial NeoX RoPE (first 64 of 128) + OCP FP8 E4M3FN pack
// Grid: dim3(T), Block: 128
__global__ __launch_bounds__(128, 4)
void goss2_mallard_idx_k_rope_fp8_pack_kernel(
        const float * __restrict__ d_ki_raw,
        uint8_t * __restrict__     d_idx_k_fp8,
        __half * __restrict__      d_idx_k_scale,
        const int                  pos_start,
        const float                rope_theta) {
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_k[128];
    sh_k[tid] = d_ki_raw[static_cast<size_t>(t) * 128 + tid];
    goss2_lds_barrier();

    const size_t pos = static_cast<size_t>(pos_start + t);
    if (tid < 32) {
        const float theta = static_cast<float>(pos) * powf(rope_theta, -2.0f * static_cast<float>(tid) / 64.0f);
        float s, c;
        sincosf(theta, &s, &c);
        const float x0 = sh_k[tid];
        const float x1 = sh_k[tid + 32];
        sh_k[tid]      = x0 * c - x1 * s;
        sh_k[tid + 32] = x0 * s + x1 * c;
    }
    goss2_lds_barrier();

    const float val = sh_k[tid];
    float amax = goss::warp_reduce_max<32>(fabsf(val));
    __shared__ float s_red[4];
    if (lane == 0) s_red[warp] = amax;
    goss2_lds_barrier();

    amax = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
    __half sigma_h = __float2half_rn(amax / 448.0f);
    float sigma = __half2float(sigma_h);
    if (sigma == 0.0f) {
        sigma   = 1.0f;
        sigma_h = __float2half_rn(1.0f);
    }
    d_idx_k_fp8[pos * 128 + tid] = goss2_fp8_e4m3fn_encode(val / sigma);
    if (tid == 0) {
        d_idx_k_scale[pos] = sigma_h;
    }
}

// 4b. Symmetric INT8 Indexer k_I partial NeoX RoPE (first 64 of 128) + quantize (sdot4)
// Grid: dim3(T), Block: 128
__global__ __launch_bounds__(128, 4)
void goss2_mallard_idx_k_rope_i8_pack_kernel(
        const float * __restrict__ d_ki_raw,
        int8_t * __restrict__      d_idx_k_i8,
        __half * __restrict__      d_idx_k_scale,
        const int                  pos_start,
        const float                rope_theta) {
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sh_k[128];
    sh_k[tid] = d_ki_raw[static_cast<size_t>(t) * 128 + tid];
    goss2_lds_barrier();

    const size_t pos = static_cast<size_t>(pos_start + t);
    if (tid < 32) {
        const float theta = static_cast<float>(pos) * powf(rope_theta, -2.0f * static_cast<float>(tid) / 64.0f);
        float s, c;
        sincosf(theta, &s, &c);
        const float x0 = sh_k[tid];
        const float x1 = sh_k[tid + 32];
        sh_k[tid]      = x0 * c - x1 * s;
        sh_k[tid + 32] = x0 * s + x1 * c;
    }
    goss2_lds_barrier();

    const float val = sh_k[tid];
    float amax = goss::warp_reduce_max<32>(fabsf(val));
    __shared__ float s_red[4];
    if (lane == 0) s_red[warp] = amax;
    goss2_lds_barrier();

    amax = fmaxf(fmaxf(s_red[0], s_red[1]), fmaxf(s_red[2], s_red[3]));
    __half sigma_h = __float2half_rn(amax / 127.0f);
    float sigma = __half2float(sigma_h);
    if (sigma == 0.0f) {
        sigma   = 1.0f;
        sigma_h = __float2half_rn(1.0f);
    }
    const int qi = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, val / sigma)));
    d_idx_k_i8[pos * 128 + tid] = static_cast<int8_t>(qi);
    if (tid == 0) {
        d_idx_k_scale[pos] = sigma_h;
    }
}

// 5. Indexer q_I partial NeoX RoPE (first 64 of 128, in-place)
// Grid: dim3(n_idx_heads, T), Block: 32
__global__ __launch_bounds__(32, 8)
void goss2_mallard_idx_q_rope_kernel(
        float * __restrict__ d_qi,
        const int            n_idx_heads,
        const int            pos_start,
        const float          rope_theta) {
    const int j    = blockIdx.x;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;

    float * qp = d_qi + (static_cast<size_t>(t) * n_idx_heads + j) * 128;
    const float theta = static_cast<float>(pos_start + t)
                      * powf(rope_theta, -2.0f * static_cast<float>(lane) / 64.0f);
    float s, c;
    sincosf(theta, &s, &c);
    const float x0 = qp[lane];
    const float x1 = qp[lane + 32];
    qp[lane]      = x0 * c - x1 * s;
    qp[lane + 32] = x0 * s + x1 * c;
}

// 6. FP8 E4M3FN Indexer Score: I(t, s) = head_weight * sum_{j=0..3} ReLU(q_I[t, j] . k_I_hat[s])
// Grid: dim3((S + 7) / 8, (tq + 15) / 16), Block: 256 (8 waves, 1 wave per key s)
template <int BLK_POOL>
__global__ __launch_bounds__(256, 1)
void goss2_mallard_indexer_score_kernel(
        const float *   __restrict__ d_qi,
        const uint8_t * __restrict__ d_idx_k_fp8,
        const __half *  __restrict__ d_idx_k_scale,
        float *         __restrict__ d_scores,
        const int                    tq,
        const int                    S,
        const int                    pos_q0,
        const float                  head_weight) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int s    = blockIdx.x * 8 + warp;
    const int t_base = blockIdx.y * 16;
    const int sub_t  = min(16, tq - t_base);

    __shared__ float sh_q[16][4][128];
    __shared__ float sh_lut[256];

    float * sh_q_flat = &sh_q[0][0][0];
    const int total_q = sub_t * 512;
    const float * qi_src = d_qi + static_cast<size_t>(t_base) * 512;
    for (int i = tid; i < total_q; i += 256) {
        sh_q_flat[i] = qi_src[i];
    }
    sh_lut[tid] = goss2_fp8_e4m3fn_decode_code(static_cast<uint32_t>(tid));
    goss2_lds_barrier();

    if (s >= S) return;

    const uint32_t packed4 = *reinterpret_cast<const uint32_t *>(
        d_idx_k_fp8 + static_cast<size_t>(s) * 128 + lane * 4);
    const float sigma = __half2float(d_idx_k_scale[s]);
    const float k0 = sh_lut[packed4 & 0xFFu] * sigma;
    const float k1 = sh_lut[(packed4 >> 8) & 0xFFu] * sigma;
    const float k2 = sh_lut[(packed4 >> 16) & 0xFFu] * sigma;
    const float k3 = sh_lut[(packed4 >> 24) & 0xFFu] * sigma;

    if constexpr (BLK_POOL == 1) {
        for (int tt = 0; tt < sub_t; ++tt) {
            const int t = t_base + tt;
            if (s > pos_q0 + t) {
                if (lane == 0) d_scores[static_cast<size_t>(t) * S + s] = -1e38f;
                continue;
            }
            float isum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 qv = reinterpret_cast<const float4 *>(sh_q[tt][j])[lane];
                float dot = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3)));
                dot = warp_reduce_sum32(dot);
                isum += fmaxf(0.0f, dot);
            }
            if (lane == 0) {
                d_scores[static_cast<size_t>(t) * S + s] = isum * head_weight;
            }
        }
    } else {
        const int n_blks = (sub_t + 7) >> 3;
        for (int bl = 0; bl < n_blks; ++bl) {
            const int b_glob   = (t_base >> 3) + bl;
            const int pos_blk0 = pos_q0 + b_glob * 8;
            if (s >= pos_blk0) {
                if (lane == 0) d_scores[static_cast<size_t>(b_glob) * S + s] = -1e38f;
                continue;
            }
            const int tt0 = bl * 8;
            const int tt1 = min(sub_t, tt0 + 8);
            float blk_max = -1e38f;
            for (int tt = tt0; tt < tt1; ++tt) {
                float isum = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float4 qv = reinterpret_cast<const float4 *>(sh_q[tt][j])[lane];
                    float dot = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3)));
                    dot = warp_reduce_sum32(dot);
                    isum += fmaxf(0.0f, dot);
                }
                if (isum > blk_max) blk_max = isum;
            }
            if (lane == 0) {
                d_scores[static_cast<size_t>(b_glob) * S + s] = blk_max * head_weight;
            }
        }
    }
}

// 6b. Symmetric INT8 sdot4 Indexer Score (4 lanes/key -> 64 keys/WG, sub_t=32, Block: 256)
// Grid: dim3((S + 63) / 64, (tq + 31) / 32), Block: 256
template <int BLK_POOL>
__global__ __launch_bounds__(256, 1)
void goss2_mallard_indexer_score_i8_kernel(
        const float *  __restrict__ d_qi,
        const int8_t * __restrict__ d_idx_k_i8,
        const __half * __restrict__ d_idx_k_scale,
        float *        __restrict__ d_scores,
        const int                   tq,
        const int                   S,
        const int                   pos_q0,
        const float                 head_weight) {
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int key_loc  = tid >> 2;
    const int sub_lane = tid & 3;
    const int s        = blockIdx.x * 64 + key_loc;
    const int t_base   = blockIdx.y * 32;
    const int sub_t    = min(32, tq - t_base);

    __shared__ uint32_t sh_q_i8[32][4][32];
    __shared__ float    sh_q_sc[32][4];

    const int q_total = sub_t * 4;
    for (int qidx = warp; qidx < q_total; qidx += 8) {
        const int tt = qidx >> 2;
        const int j  = qidx & 3;
        const float4 qv = reinterpret_cast<const float4 *>(
            d_qi + (static_cast<size_t>(t_base + tt) * 4 + j) * 128)[lane];
        float amax = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
        amax = goss::warp_reduce_max<32>(amax);
        const float qsc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const uint32_t b0 = static_cast<uint32_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, qv.x * inv)))) & 0xFFu;
        const uint32_t b1 = static_cast<uint32_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, qv.y * inv)))) & 0xFFu;
        const uint32_t b2 = static_cast<uint32_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, qv.z * inv)))) & 0xFFu;
        const uint32_t b3 = static_cast<uint32_t>(__float2int_rn(fminf(127.0f, fmaxf(-127.0f, qv.w * inv)))) & 0xFFu;
        sh_q_i8[tt][j][lane] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        if (lane == 0) sh_q_sc[tt][j] = qsc;
    }
    goss2_lds_barrier();

    if (s >= S) return;

    const int4 * k_ptr = reinterpret_cast<const int4 *>(
        d_idx_k_i8 + static_cast<size_t>(s) * 128 + sub_lane * 32);
    const int4 k0 = k_ptr[0];
    const int4 k1 = k_ptr[1];
    const float sigma = __half2float(d_idx_k_scale[s]);

    if constexpr (BLK_POOL == 1) {
        for (int tt = 0; tt < sub_t; ++tt) {
            const int t = t_base + tt;
            if (s > pos_q0 + t) {
                if (sub_lane == 0) d_scores[static_cast<size_t>(t) * S + s] = -1e38f;
                continue;
            }
            float isum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int4 q0 = *reinterpret_cast<const int4 *>(&sh_q_i8[tt][j][sub_lane * 8 + 0]);
                const int4 q1 = *reinterpret_cast<const int4 *>(&sh_q_i8[tt][j][sub_lane * 8 + 4]);
                int d = goss2_sdot4(q0.x, k0.x, 0);
                d = goss2_sdot4(q0.y, k0.y, d);
                d = goss2_sdot4(q0.z, k0.z, d);
                d = goss2_sdot4(q0.w, k0.w, d);
                d = goss2_sdot4(q1.x, k1.x, d);
                d = goss2_sdot4(q1.y, k1.y, d);
                d = goss2_sdot4(q1.z, k1.z, d);
                d = goss2_sdot4(q1.w, k1.w, d);
                d += __shfl_xor(d, 2, 32);
                d += __shfl_xor(d, 1, 32);
                isum += fmaxf(0.0f, static_cast<float>(d) * sh_q_sc[tt][j]);
            }
            if (sub_lane == 0) {
                d_scores[static_cast<size_t>(t) * S + s] = isum * sigma * head_weight;
            }
        }
    } else {
        const int n_blks = (sub_t + 7) >> 3;
        for (int bl = 0; bl < n_blks; ++bl) {
            const int b_glob   = (t_base >> 3) + bl;
            const int pos_blk0 = pos_q0 + b_glob * 8;
            if (s >= pos_blk0) {
                if (sub_lane == 0) d_scores[static_cast<size_t>(b_glob) * S + s] = -1e38f;
                continue;
            }
            const int tt0 = bl * 8;
            const int tt1 = min(sub_t, tt0 + 8);
            float blk_max = -1e38f;
            for (int tt = tt0; tt < tt1; ++tt) {
                float isum = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int4 q0 = *reinterpret_cast<const int4 *>(&sh_q_i8[tt][j][sub_lane * 8 + 0]);
                    const int4 q1 = *reinterpret_cast<const int4 *>(&sh_q_i8[tt][j][sub_lane * 8 + 4]);
                    int d = goss2_sdot4(q0.x, k0.x, 0);
                    d = goss2_sdot4(q0.y, k0.y, d);
                    d = goss2_sdot4(q0.z, k0.z, d);
                    d = goss2_sdot4(q0.w, k0.w, d);
                    d = goss2_sdot4(q1.x, k1.x, d);
                    d = goss2_sdot4(q1.y, k1.y, d);
                    d = goss2_sdot4(q1.z, k1.z, d);
                    d = goss2_sdot4(q1.w, k1.w, d);
                    d += __shfl_xor(d, 2, 32);
                    d += __shfl_xor(d, 1, 32);
                    isum += fmaxf(0.0f, static_cast<float>(d) * sh_q_sc[tt][j]);
                }
                if (isum > blk_max) blk_max = isum;
            }
            if (sub_lane == 0) {
                d_scores[static_cast<size_t>(b_glob) * S + s] = blk_max * sigma * head_weight;
            }
        }
    }
}

// (Mallard Top-K selection kernels live in kernels/src/wgp/kernels_topk_wgp.hip)

// 8. Matrix-absorb q_nope: q_abs[t, h, j] = sum_d (q_rope[t,h,64+d] * k_norm_eff[64+d]) * k_b[g, j, d]
// Grid: dim3(n_heads, tq), Block: 256
__global__ __launch_bounds__(256, 4)
void goss2_mallard_absorb_q_kernel(
        const float *  __restrict__ d_q_rope,
        const float *  __restrict__ d_k_norm_eff,
        const __half * __restrict__ d_k_b_f16, // [n_kv_heads, rank, 192]
        float *        __restrict__ d_q_abs,
        const int                   n_heads,
        const int                   rep,
        const int                   rank) {
    const int h   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;
    const int g   = h / rep;

    __shared__ float sh_q[192];
    if (tid < 192) {
        sh_q[tid] = d_q_rope[(static_cast<size_t>(t) * n_heads + h) * 256 + 64 + tid]
                  * d_k_norm_eff[64 + tid];
    }
    goss2_lds_barrier();

    const __half * kb_g = d_k_b_f16 + static_cast<size_t>(g) * rank * 192;
    float * out_row     = d_q_abs + (static_cast<size_t>(t) * n_heads + h) * rank;
    for (int j = tid; j < rank; j += 256) {
        const __half2 * kb2 = reinterpret_cast<const __half2 *>(kb_g + static_cast<size_t>(j) * 192);
        float acc = 0.0f;
#pragma unroll 4
        for (int p = 0; p < 96; ++p) {
            const float2 kv = __half22float2(kb2[p]);
            acc = fmaf(kv.x, sh_q[2 * p + 0], acc);
            acc = fmaf(kv.y, sh_q[2 * p + 1], acc);
        }
        out_row[j] = acc;
    }
}

// 9. Matrix-absorbed FlashAttention (templated N_BLK for SCR=0 register arrays)
// Grid: dim3(SPLIT_K, n_kv_heads, tq), Block: 192 (6 warps = 6 Q heads per KV group)
template <int N_BLK, int SPLIT_K, bool USE_SEL>
__global__ __launch_bounds__(192, 2)
void goss2_mallard_attn_kernel(
        const float *   __restrict__ d_q_abs,
        const float *   __restrict__ d_q_rope,
        const __half2 * __restrict__ d_latent_dm,
        const uint8_t * __restrict__ d_latent_qs,
        const __half2 * __restrict__ d_krope_dm,
        const uint8_t * __restrict__ d_krope_qs,
        const float *   __restrict__ d_s_scale,
        const int32_t * __restrict__ d_sel_idx,
        const int32_t * __restrict__ d_sel_cnt,
        float *         __restrict__ d_splitk,
        float *         __restrict__ d_o_abs,
        const int                    n_heads,
        const int                    n_kv_heads,
        const int                    S,
        const int                    pos_q0,
        const int                    max_sel) {
    constexpr int R = N_BLK * 32;
    const int sp   = blockIdx.x;
    const int g    = blockIdx.y;
    const int t    = blockIdx.z;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rep  = n_heads / n_kv_heads;
    if (warp >= rep) return;
    const int h    = g * rep + warp;

    float q_abs_reg[N_BLK];
    float acc_reg[N_BLK];
    const float * qa_ptr = d_q_abs + (static_cast<size_t>(t) * n_heads + h) * R;
#pragma unroll
    for (int b = 0; b < N_BLK; ++b) {
        q_abs_reg[b] = qa_ptr[b * 32 + lane];
        acc_reg[b]   = 0.0f;
    }
    const float q_rope0 = d_q_rope[(static_cast<size_t>(t) * n_heads + h) * 256 + lane];
    const float q_rope1 = d_q_rope[(static_cast<size_t>(t) * n_heads + h) * 256 + 32 + lane];

    float m_i = -1e38f;
    float l_i = 0.0f;

    const int n_keys = USE_SEL ? d_sel_cnt[t] : min(S, pos_q0 + t + 1);
    const int chunk  = (n_keys + SPLIT_K - 1) / SPLIT_K;
    const int i0     = sp * chunk;
    const int i1     = min(n_keys, i0 + chunk);

    const bool hi_nib = (lane >= 16);

    for (int idx = i0; idx < i1; ++idx) {
        const int    s    = USE_SEL ? d_sel_idx[static_cast<size_t>(t) * max_sel + idx] : idx;
        const size_t spos = static_cast<size_t>(s);
        const float  sg   = d_s_scale[spos * n_kv_heads + g];

        const __half2 * kr_dm_row = d_krope_dm + (spos * n_kv_heads + g) * 2;
        const uint8_t * kr_qs_row = d_krope_qs + (spos * n_kv_heads + g) * 32 + (lane & 15);

        const __half2 kr_dm0 = kr_dm_row[0];
        const __half2 kr_dm1 = kr_dm_row[1];
        const uint8_t kr_b0  = kr_qs_row[0];
        const uint8_t kr_b1  = kr_qs_row[16];
        const float   kr0    = fmaf(static_cast<float>(hi_nib ? (kr_b0 >> 4) : (kr_b0 & 0x0Fu)),
                                    __low2float(kr_dm0), __high2float(kr_dm0));
        const float   kr1    = fmaf(static_cast<float>(hi_nib ? (kr_b1 >> 4) : (kr_b1 & 0x0Fu)),
                                    __low2float(kr_dm1), __high2float(kr_dm1));
        float dot_r = fmaf(q_rope0, kr0, q_rope1 * kr1);

        float cv_reg[N_BLK];
        const __half2 * dm_row = d_latent_dm + spos * N_BLK;
        const uint8_t * qs_row = d_latent_qs + spos * (N_BLK * 16) + (lane & 15);
        float dot_c = 0.0f;
#pragma unroll
        for (int b = 0; b < N_BLK; ++b) {
            const __half2  dm  = dm_row[b];
            const uint8_t  qb  = qs_row[b * 16];
            const uint32_t nib = hi_nib ? (qb >> 4) : (qb & 0x0Fu);
            const float    cv  = fmaf(static_cast<float>(nib), __low2float(dm), __high2float(dm));
            cv_reg[b]          = cv;
            dot_c              = fmaf(q_abs_reg[b], cv, dot_c);
        }
        dot_c = warp_reduce_sum32(dot_c);
        dot_r = warp_reduce_sum32(dot_r);

        const float score = (sg * dot_c + dot_r) * 0.0625f;
        if (score > m_i) {
            const float alpha = (m_i > -1e30f) ? exp2f((m_i - score) * 1.4426950408889634f) : 0.0f;
            l_i *= alpha;
            m_i  = score;
#pragma unroll
            for (int b = 0; b < N_BLK; ++b) {
                acc_reg[b] *= alpha;
            }
        }
        const float p = exp2f((score - m_i) * 1.4426950408889634f);
        l_i += p;

#pragma unroll
        for (int b = 0; b < N_BLK; ++b) {
            acc_reg[b] = fmaf(p, cv_reg[b], acc_reg[b]);
        }
    }

    if constexpr (SPLIT_K == 1) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        float * out_ptr = d_o_abs + (static_cast<size_t>(t) * n_heads + h) * R;
#pragma unroll
        for (int b = 0; b < N_BLK; ++b) {
            out_ptr[b * 32 + lane] = acc_reg[b] * inv_l;
        }
    } else {
        const size_t stride = static_cast<size_t>(2 + R);
        float * sp_out = d_splitk + ((static_cast<size_t>(t) * n_heads + h) * SPLIT_K + sp) * stride;
        if (lane == 0) {
            sp_out[0] = m_i;
            sp_out[1] = l_i;
        }
#pragma unroll
        for (int b = 0; b < N_BLK; ++b) {
            sp_out[2 + b * 32 + lane] = acc_reg[b];
        }
    }
}

// 10. Split-K=32 reduction for Mallard absorbed attention
// Grid: dim3(n_heads, tq), Block: 32
__global__ __launch_bounds__(32, 8)
void goss2_mallard_attn_reduce_kernel(
        const float * __restrict__ d_splitk,
        float * __restrict__       d_o_abs,
        const int                  n_heads,
        const int                  rank) {
    const int h    = blockIdx.x;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;

    const int n_blk     = rank >> 5;
    const size_t stride = static_cast<size_t>(2 + rank);
    const float * base  = d_splitk + (static_cast<size_t>(t) * n_heads + h) * 32u * stride;

    const float m_sp  = base[lane * stride + 0];
    const float l_sp  = base[lane * stride + 1];
    const float m_max = goss::warp_reduce_max<32>(m_sp);
    const float w_sp  = (l_sp > 0.0f && m_sp > -1e30f) ? (l_sp * expf(m_sp - m_max)) : 0.0f;
    const float l_sum = warp_reduce_sum32(w_sp);
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;

    __shared__ float sh_scale[32];
    sh_scale[lane] = (l_sp > 0.0f && m_sp > -1e30f) ? (expf(m_sp - m_max) * inv_l) : 0.0f;
    goss2_lds_barrier();

    float * out_ptr = d_o_abs + (static_cast<size_t>(t) * n_heads + h) * rank;
    for (int b = 0; b < n_blk; ++b) {
        float acc = 0.0f;
#pragma unroll
        for (int sp = 0; sp < 32; ++sp) {
            acc = fmaf(sh_scale[sp], base[sp * stride + 2 + b * 32 + lane], acc);
        }
        out_ptr[b * 32 + lane] = acc;
    }
}

// 11. Un-absorb o_abs -> o_h: o[t, h, d] = sum_j v_b[g, d, j] * o_abs[t, h, j]
// Grid: dim3(n_heads, tq), Block: 256
__global__ __launch_bounds__(256, 4)
void goss2_mallard_unabsorb_o_kernel(
        const float *  __restrict__ d_o_abs,
        const __half * __restrict__ d_v_b_f16, // [n_kv_heads, 256, rank]
        float *        __restrict__ d_gqa_out,
        const int                   n_heads,
        const int                   rep,
        const int                   rank) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    const int g = h / rep;

    __shared__ float sh_o[1024];
    const float * o_row = d_o_abs + (static_cast<size_t>(t) * n_heads + h) * rank;
    for (int j = d; j < rank; j += 256) {
        sh_o[j] = o_row[j];
    }
    goss2_lds_barrier();

    const __half2 * vb2 = reinterpret_cast<const __half2 *>(
        d_v_b_f16 + (static_cast<size_t>(g) * 256 + d) * rank);
    const int r2 = rank >> 1;
    float acc = 0.0f;
    for (int p = 0; p < r2; ++p) {
        const float2 vv = __half22float2(vb2[p]);
        acc = fmaf(vv.x, sh_o[2 * p + 0], acc);
        acc = fmaf(vv.y, sh_o[2 * p + 1], acc);
    }
    d_gqa_out[(static_cast<size_t>(t) * n_heads + h) * 256 + d] = acc;
}

// 12. Tiled GEMM absorb_q: q_abs[t, h, j] = sum_d (q_rope[t,h,64+d] * k_norm_eff[64+d]) * k_b[g, j, d]
// Grid: dim3((rank + 63) / 64, (tq * rep + 31) / 32, n_kv_heads), Block: 256 (16x16 threads, 2x4 microtile)
__global__ __launch_bounds__(256, 2)
void goss2_mallard_absorb_q_gemm_kernel(
        const float *  __restrict__ d_q_rope,
        const float *  __restrict__ d_k_norm_eff,
        const __half * __restrict__ d_k_b_f16,
        float *        __restrict__ d_q_abs,
        const int                   tq,
        const int                   n_heads,
        const int                   rep,
        const int                   rank) {
    const int n_base = static_cast<int>(blockIdx.x) * 64;
    const int m_base = static_cast<int>(blockIdx.y) * 32;
    const int g      = static_cast<int>(blockIdx.z);
    const int tid    = threadIdx.x;
    const int M      = tq * rep;

    __shared__ float sh_A[32][33];
    __shared__ float sh_B[32][65];

    const int ty = tid >> 4;
    const int tx = tid & 15;

    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const __half * kb_g = d_k_b_f16 + static_cast<size_t>(g) * rank * 192;

    for (int k0 = 0; k0 < 192; k0 += 32) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx   = tid + it * 256;
            const int m_loc = idx >> 5;
            const int k_loc = idx & 31;
            const int m     = m_base + m_loc;
            const int k     = k0 + k_loc;
            float v = 0.0f;
            if (m < M && k < 192) {
                const int t = m / rep;
                const int h = g * rep + (m % rep);
                v = d_q_rope[(static_cast<size_t>(t) * n_heads + h) * 256 + 64 + k]
                  * d_k_norm_eff[64 + k];
            }
            sh_A[m_loc][k_loc] = v;
        }
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx   = tid + it * 256;
            const int n_loc = idx >> 5;
            const int k_loc = idx & 31;
            const int n     = n_base + n_loc;
            const int k     = k0 + k_loc;
            float v = 0.0f;
            if (n < rank && k < 192) {
                v = __half2float(kb_g[static_cast<size_t>(n) * 192 + k]);
            }
            sh_B[k_loc][n_loc] = v;
        }
        goss2_lds_barrier();

#pragma unroll 8
        for (int kk = 0; kk < 32; ++kk) {
            const float  a0 = sh_A[ty * 2 + 0][kk];
            const float  a1 = sh_A[ty * 2 + 1][kk];
            const float4 bv = *reinterpret_cast<const float4 *>(&sh_B[kk][tx * 4]);
            acc0.x = fmaf(a0, bv.x, acc0.x);
            acc0.y = fmaf(a0, bv.y, acc0.y);
            acc0.z = fmaf(a0, bv.z, acc0.z);
            acc0.w = fmaf(a0, bv.w, acc0.w);
            acc1.x = fmaf(a1, bv.x, acc1.x);
            acc1.y = fmaf(a1, bv.y, acc1.y);
            acc1.z = fmaf(a1, bv.z, acc1.z);
            acc1.w = fmaf(a1, bv.w, acc1.w);
        }
        goss2_lds_barrier();
    }

    const int n0 = n_base + tx * 4;
    auto write_row = [&](int m, const float4 & val) {
        if (m >= M) return;
        const int t = m / rep;
        const int h = g * rep + (m % rep);
        float * dst = d_q_abs + (static_cast<size_t>(t) * n_heads + h) * rank + n0;
        if (n0 + 3 < rank) {
            *reinterpret_cast<float4 *>(dst) = val;
        } else {
            if (n0 + 0 < rank) dst[0] = val.x;
            if (n0 + 1 < rank) dst[1] = val.y;
            if (n0 + 2 < rank) dst[2] = val.z;
        }
    };
    write_row(m_base + ty * 2 + 0, acc0);
    write_row(m_base + ty * 2 + 1, acc1);
}

// 13. Tiled GEMM unabsorb_o: gqa_out[t, h, d] = sum_j o_abs[t, h, j] * v_b[g, d, j]
// Grid: dim3(4, (tq * rep + 31) / 32, n_kv_heads), Block: 256
__global__ __launch_bounds__(256, 2)
void goss2_mallard_unabsorb_o_gemm_kernel(
        const float *  __restrict__ d_o_abs,
        const __half * __restrict__ d_v_b_f16,
        float *        __restrict__ d_gqa_out,
        const int                   tq,
        const int                   n_heads,
        const int                   rep,
        const int                   rank) {
    const int n_base = static_cast<int>(blockIdx.x) * 64;
    const int m_base = static_cast<int>(blockIdx.y) * 32;
    const int g      = static_cast<int>(blockIdx.z);
    const int tid    = threadIdx.x;
    const int M      = tq * rep;

    __shared__ float sh_A[32][33];
    __shared__ float sh_B[32][65];

    const int ty = tid >> 4;
    const int tx = tid & 15;

    float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const __half * vb_g = d_v_b_f16 + static_cast<size_t>(g) * 256 * rank;

    for (int k0 = 0; k0 < rank; k0 += 32) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx   = tid + it * 256;
            const int m_loc = idx >> 5;
            const int k_loc = idx & 31;
            const int m     = m_base + m_loc;
            const int k     = k0 + k_loc;
            float v = 0.0f;
            if (m < M && k < rank) {
                const int t = m / rep;
                const int h = g * rep + (m % rep);
                v = d_o_abs[(static_cast<size_t>(t) * n_heads + h) * rank + k];
            }
            sh_A[m_loc][k_loc] = v;
        }
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx   = tid + it * 256;
            const int n_loc = idx >> 5;
            const int k_loc = idx & 31;
            const int n     = n_base + n_loc;
            const int k     = k0 + k_loc;
            float v = 0.0f;
            if (n < 256 && k < rank) {
                v = __half2float(vb_g[static_cast<size_t>(n) * rank + k]);
            }
            sh_B[k_loc][n_loc] = v;
        }
        goss2_lds_barrier();

#pragma unroll 8
        for (int kk = 0; kk < 32; ++kk) {
            const float  a0 = sh_A[ty * 2 + 0][kk];
            const float  a1 = sh_A[ty * 2 + 1][kk];
            const float4 bv = *reinterpret_cast<const float4 *>(&sh_B[kk][tx * 4]);
            acc0.x = fmaf(a0, bv.x, acc0.x);
            acc0.y = fmaf(a0, bv.y, acc0.y);
            acc0.z = fmaf(a0, bv.z, acc0.z);
            acc0.w = fmaf(a0, bv.w, acc0.w);
            acc1.x = fmaf(a1, bv.x, acc1.x);
            acc1.y = fmaf(a1, bv.y, acc1.y);
            acc1.z = fmaf(a1, bv.z, acc1.z);
            acc1.w = fmaf(a1, bv.w, acc1.w);
        }
        goss2_lds_barrier();
    }

    const int n0 = n_base + tx * 4;
    auto write_row = [&](int m, const float4 & val) {
        if (m >= M) return;
        const int t = m / rep;
        const int h = g * rep + (m % rep);
        float * dst = d_gqa_out + (static_cast<size_t>(t) * n_heads + h) * 256 + n0;
        if (n0 + 3 < 256) {
            *reinterpret_cast<float4 *>(dst) = val;
        } else {
            if (n0 + 0 < 256) dst[0] = val.x;
            if (n0 + 1 < 256) dst[1] = val.y;
            if (n0 + 2 < 256) dst[2] = val.z;
        }
    };
    write_row(m_base + ty * 2 + 0, acc0);
    write_row(m_base + ty * 2 + 1, acc1);
}

// 14. 3-Kernel Tiled GEMM Block-8 Absorbed Prefill Attention (48x KV reuse, low-VGPR, exact FP32)
// Rows per block = 48 (8 tokens x 6 heads per KV group g).
template <bool USE_SEL>
__global__ __launch_bounds__(256, 1)
void goss2_mallard_attn_blk8_qk_kernel(
        const float *   __restrict__ d_q_abs,
        const float *   __restrict__ d_q_rope,
        const __half2 * __restrict__ d_latent_dm,
        const uint8_t * __restrict__ d_latent_qs,
        const __half2 * __restrict__ d_krope_dm,
        const uint8_t * __restrict__ d_krope_qs,
        const float *   __restrict__ d_s_scale,
        const int32_t * __restrict__ d_sel_idx,
        const int32_t * __restrict__ d_sel_cnt,
        float *         __restrict__ d_attn_scores,
        const int                    tq,
        const int                    n_heads,
        const int                    n_kv_heads,
        const int                    rank,
        const int                    S,
        const int                    pos_q0,
        const int                    max_sel,
        const int                    k_stride) {
    const int k0         = static_cast<int>(blockIdx.x) * 32;
    const int b_blk      = static_cast<int>(blockIdx.y);
    const int g          = static_cast<int>(blockIdx.z);
    const int tid        = threadIdx.x;
    const int rep        = n_heads / n_kv_heads;
    const int t_blk0     = b_blk * 8;
    const int m_blk_toks = min(8, tq - t_blk0);
    const int pos_blk0   = pos_q0 + t_blk0;
    const int n_past     = USE_SEL ? d_sel_cnt[b_blk] : min(S, pos_blk0);
    const int n_loc      = max(0, min(S, pos_blk0 + m_blk_toks) - pos_blk0);
    const int n_tot      = n_past + n_loc;
    if (k0 >= n_tot) return;

    __shared__ int   sh_s[32];
    __shared__ float sh_sg[32];
    __shared__ float sh_Q[48][65];
    __shared__ float sh_C[64][33];

    if (tid < 32) {
        const int k = k0 + tid;
        int s = -1;
        if (k < n_tot) {
            if constexpr (USE_SEL) {
                s = (k < n_past) ? d_sel_idx[static_cast<size_t>(b_blk) * max_sel + k]
                                 : (pos_blk0 + (k - n_past));
            } else {
                s = k;
            }
        }
        sh_s[tid]  = s;
        sh_sg[tid] = (s >= 0) ? d_s_scale[static_cast<size_t>(s) * n_kv_heads + g] : 0.0f;
    }
    goss2_lds_barrier();

    const int ty    = tid >> 4;
    const int tx    = tid & 15;
    const int k_loc = tid >> 3;
    const int lane8 = tid & 7;
    const int bl    = lane8 >> 2;
    const int uoff  = (lane8 & 3) * 4;
    const int n_blk = rank >> 5;

    float dot_r[3][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
    float dot_c[3][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};

    // Pass A: RoPE 64 dims
    for (int idx = tid; idx < 48 * 64; idx += 256) {
        const int m     = idx >> 6;
        const int d     = idx & 63;
        const int t_loc = m / rep;
        const int r_loc = m % rep;
        float v = 0.0f;
        if (t_loc < m_blk_toks) {
            v = d_q_rope[(static_cast<size_t>(t_blk0 + t_loc) * n_heads + (g * rep + r_loc)) * 256 + d];
        }
        sh_Q[m][d] = v;
    }
    {
        const int s = sh_s[k_loc];
        if (s >= 0) {
            const __half2  dm = d_krope_dm[(static_cast<size_t>(s) * n_kv_heads + g) * 2 + bl];
            const float    dv = __low2float(dm);
            const float    mv = __high2float(dm);
            const uint32_t w  = *reinterpret_cast<const uint32_t *>(
                d_krope_qs + (static_cast<size_t>(s) * n_kv_heads + g) * 32 + bl * 16 + uoff);
            const int d0 = bl * 32 + uoff;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t byte_v = (w >> (8 * c)) & 0xFFu;
                sh_C[d0 + c][k_loc]      = fmaf(static_cast<float>(byte_v & 0x0Fu), dv, mv);
                sh_C[d0 + c + 16][k_loc] = fmaf(static_cast<float>(byte_v >> 4),    dv, mv);
            }
        } else {
            const int d0 = bl * 32 + uoff;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                sh_C[d0 + c][k_loc]      = 0.0f;
                sh_C[d0 + c + 16][k_loc] = 0.0f;
            }
        }
    }
    goss2_lds_barrier();

#pragma unroll 8
    for (int kk = 0; kk < 64; ++kk) {
        const float2 cv = *reinterpret_cast<const float2 *>(&sh_C[kk][tx * 2]);
#pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float qv = sh_Q[ty * 3 + r][kk];
            dot_r[r][0] = fmaf(qv, cv.x, dot_r[r][0]);
            dot_r[r][1] = fmaf(qv, cv.y, dot_r[r][1]);
        }
    }
    goss2_lds_barrier();

    // Pass B: Latent rank dims in chunks of 64
    for (int r0 = 0; r0 < rank; r0 += 64) {
        for (int idx = tid; idx < 48 * 64; idx += 256) {
            const int m     = idx >> 6;
            const int d     = idx & 63;
            const int t_loc = m / rep;
            const int r_loc = m % rep;
            float v = 0.0f;
            if (t_loc < m_blk_toks) {
                v = d_q_abs[(static_cast<size_t>(t_blk0 + t_loc) * n_heads + (g * rep + r_loc)) * rank + r0 + d];
            }
            sh_Q[m][d] = v;
        }
        const int s = sh_s[k_loc];
        if (s >= 0) {
            const int bl_g = (r0 >> 5) + bl;
            const __half2  dm = d_latent_dm[static_cast<size_t>(s) * n_blk + bl_g];
            const float    dv = __low2float(dm);
            const float    mv = __high2float(dm);
            const uint32_t w  = *reinterpret_cast<const uint32_t *>(
                d_latent_qs + static_cast<size_t>(s) * (rank >> 1) + bl_g * 16 + uoff);
            const int d0 = bl * 32 + uoff;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t byte_v = (w >> (8 * c)) & 0xFFu;
                sh_C[d0 + c][k_loc]      = fmaf(static_cast<float>(byte_v & 0x0Fu), dv, mv);
                sh_C[d0 + c + 16][k_loc] = fmaf(static_cast<float>(byte_v >> 4),    dv, mv);
            }
        } else {
            const int d0 = bl * 32 + uoff;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                sh_C[d0 + c][k_loc]      = 0.0f;
                sh_C[d0 + c + 16][k_loc] = 0.0f;
            }
        }
        goss2_lds_barrier();

#pragma unroll 8
        for (int kk = 0; kk < 64; ++kk) {
            const float2 cv = *reinterpret_cast<const float2 *>(&sh_C[kk][tx * 2]);
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const float qv = sh_Q[ty * 3 + r][kk];
                dot_c[r][0] = fmaf(qv, cv.x, dot_c[r][0]);
                dot_c[r][1] = fmaf(qv, cv.y, dot_c[r][1]);
            }
        }
        goss2_lds_barrier();
    }

    float * sc_base = d_attn_scores + static_cast<size_t>(b_blk * n_kv_heads + g) * 48 * k_stride;
    const float sg0 = sh_sg[tx * 2 + 0];
    const float sg1 = sh_sg[tx * 2 + 1];
    const int s0    = sh_s[tx * 2 + 0];
    const int s1    = sh_s[tx * 2 + 1];
    const int k_out = k0 + tx * 2;
#pragma unroll
    for (int r = 0; r < 3; ++r) {
        const int m     = ty * 3 + r;
        const int t_loc = m / rep;
        if (t_loc < m_blk_toks) {
            if (k_out + 0 < n_tot) {
                const bool ok0 = (s0 >= 0) && (s0 <= pos_blk0 + t_loc);
                sc_base[static_cast<size_t>(m) * k_stride + (k_out + 0)] =
                    ok0 ? ((sg0 * dot_c[r][0] + dot_r[r][0]) * 0.0625f) : -1e38f;
            }
            if (k_out + 1 < n_tot) {
                const bool ok1 = (s1 >= 0) && (s1 <= pos_blk0 + t_loc);
                sc_base[static_cast<size_t>(m) * k_stride + (k_out + 1)] =
                    ok1 ? ((sg1 * dot_c[r][1] + dot_r[r][1]) * 0.0625f) : -1e38f;
            }
        }
    }
}

__global__ __launch_bounds__(256, 2)
void goss2_mallard_attn_blk8_softmax_kernel(
        float *         __restrict__ d_attn_scores,
        const int32_t * __restrict__ d_sel_cnt,
        const int                    tq,
        const int                    n_heads,
        const int                    n_kv_heads,
        const int                    S,
        const int                    pos_q0,
        const int                    k_stride,
        const bool                   use_sel) {
    const int m          = blockIdx.x;
    const int b_blk      = blockIdx.y;
    const int g          = blockIdx.z;
    const int tid        = threadIdx.x;
    const int warp       = tid >> 5;
    const int lane       = tid & 31;
    const int rep        = n_heads / n_kv_heads;
    const int t_blk0     = b_blk * 8;
    const int m_blk_toks = min(8, tq - t_blk0);
    const int t_loc      = m / rep;
    if (t_loc >= m_blk_toks) return;

    const int pos_blk0 = pos_q0 + t_blk0;
    const int n_past   = use_sel ? d_sel_cnt[b_blk] : min(S, pos_blk0);
    const int n_loc    = max(0, min(S, pos_blk0 + m_blk_toks) - pos_blk0);
    const int n_tot    = n_past + n_loc;
    if (n_tot <= 0) return;

    float * row = d_attn_scores + (static_cast<size_t>(b_blk * n_kv_heads + g) * 48 + m) * k_stride;
    __shared__ float s_red[8];

    float lmax = -1e38f;
    for (int k = tid; k < n_tot; k += 256) {
        lmax = fmaxf(lmax, row[k]);
    }
    lmax = goss::warp_reduce_max<32>(lmax);
    if (lane == 0) s_red[warp] = lmax;
    goss2_lds_barrier();

    if (warp == 0) {
        float bm = (lane < 8) ? s_red[lane] : -1e38f;
        bm = goss::warp_reduce_max<8>(bm);
        if (lane == 0) s_red[0] = bm;
    }
    goss2_lds_barrier();
    const float mx = s_red[0];

    float lsum = 0.0f;
    for (int k = tid; k < n_tot; k += 256) {
        const float v = row[k];
        const float p = (v > -1e30f) ? exp2f((v - mx) * 1.4426950408889634f) : 0.0f;
        row[k] = p;
        lsum += p;
    }
    lsum = warp_reduce_sum32(lsum);
    if (lane == 0) s_red[warp] = lsum;
    goss2_lds_barrier();

    if (warp == 0) {
        float bs = (lane < 8) ? s_red[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) bs += __shfl_xor(bs, off, 32);
        if (lane == 0) s_red[0] = (bs > 0.0f) ? (1.0f / bs) : 0.0f;
    }
    goss2_lds_barrier();
    const float inv_l = s_red[0];

    for (int k = tid; k < n_tot; k += 256) {
        row[k] *= inv_l;
    }
}

template <bool USE_SEL>
__global__ __launch_bounds__(256, 1)
void goss2_mallard_attn_blk8_pv_kernel(
        const float *   __restrict__ d_attn_scores,
        const __half2 * __restrict__ d_latent_dm,
        const uint8_t * __restrict__ d_latent_qs,
        const int32_t * __restrict__ d_sel_idx,
        const int32_t * __restrict__ d_sel_cnt,
        float *         __restrict__ d_o_abs,
        const int                    tq,
        const int                    n_heads,
        const int                    n_kv_heads,
        const int                    rank,
        const int                    S,
        const int                    pos_q0,
        const int                    max_sel,
        const int                    k_stride) {
    const int r0         = static_cast<int>(blockIdx.x) * 64;
    const int b_blk      = static_cast<int>(blockIdx.y);
    const int g          = static_cast<int>(blockIdx.z);
    const int tid        = threadIdx.x;
    const int rep        = n_heads / n_kv_heads;
    const int t_blk0     = b_blk * 8;
    const int m_blk_toks = min(8, tq - t_blk0);
    const int pos_blk0   = pos_q0 + t_blk0;
    const int n_past     = USE_SEL ? d_sel_cnt[b_blk] : min(S, pos_blk0);
    const int n_loc      = max(0, min(S, pos_blk0 + m_blk_toks) - pos_blk0);
    const int n_tot      = n_past + n_loc;

    __shared__ int   sh_s[32];
    __shared__ float sh_P[48][33];
    __shared__ float sh_C[32][65];

    const int ty    = tid >> 4;
    const int tx    = tid & 15;
    const int k_loc = tid >> 3;
    const int lane8 = tid & 7;
    const int bl    = lane8 >> 2;
    const int uoff  = (lane8 & 3) * 4;
    const int n_blk = rank >> 5;
    const float * p_base = d_attn_scores + static_cast<size_t>(b_blk * n_kv_heads + g) * 48 * k_stride;

    float4 acc[3] = {
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
        make_float4(0.0f, 0.0f, 0.0f, 0.0f),
    };

    for (int k0 = 0; k0 < n_tot; k0 += 32) {
        if (tid < 32) {
            const int k = k0 + tid;
            int s = -1;
            if (k < n_tot) {
                if constexpr (USE_SEL) {
                    s = (k < n_past) ? d_sel_idx[static_cast<size_t>(b_blk) * max_sel + k]
                                     : (pos_blk0 + (k - n_past));
                } else {
                    s = k;
                }
            }
            sh_s[tid] = s;
        }
        goss2_lds_barrier();

        for (int idx = tid; idx < 48 * 32; idx += 256) {
            const int m   = idx >> 5;
            const int kl  = idx & 31;
            const int k   = k0 + kl;
            sh_P[m][kl] = (k < n_tot) ? p_base[static_cast<size_t>(m) * k_stride + k] : 0.0f;
        }

        const int s = sh_s[k_loc];
        if (s >= 0) {
            const int bl_g = (r0 >> 5) + bl;
            const __half2  dm = d_latent_dm[static_cast<size_t>(s) * n_blk + bl_g];
            const float    dv = __low2float(dm);
            const float    mv = __high2float(dm);
            const uint32_t w  = *reinterpret_cast<const uint32_t *>(
                d_latent_qs + static_cast<size_t>(s) * (rank >> 1) + bl_g * 16 + uoff);
            const int d0 = bl * 32 + uoff;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t byte_v = (w >> (8 * c)) & 0xFFu;
                sh_C[k_loc][d0 + c]      = fmaf(static_cast<float>(byte_v & 0x0Fu), dv, mv);
                sh_C[k_loc][d0 + c + 16] = fmaf(static_cast<float>(byte_v >> 4),    dv, mv);
            }
        } else {
            const int d0 = bl * 32 + uoff;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                sh_C[k_loc][d0 + c]      = 0.0f;
                sh_C[k_loc][d0 + c + 16] = 0.0f;
            }
        }
        goss2_lds_barrier();

#pragma unroll 8
        for (int kk = 0; kk < 32; ++kk) {
            const float4 cv = *reinterpret_cast<const float4 *>(&sh_C[kk][tx * 4]);
#pragma unroll
            for (int r = 0; r < 3; ++r) {
                const float pv = sh_P[ty * 3 + r][kk];
                acc[r].x = fmaf(pv, cv.x, acc[r].x);
                acc[r].y = fmaf(pv, cv.y, acc[r].y);
                acc[r].z = fmaf(pv, cv.z, acc[r].z);
                acc[r].w = fmaf(pv, cv.w, acc[r].w);
            }
        }
        goss2_lds_barrier();
    }

#pragma unroll
    for (int r = 0; r < 3; ++r) {
        const int m     = ty * 3 + r;
        const int t_loc = m / rep;
        if (t_loc < m_blk_toks) {
            const int r_loc = m % rep;
            float * dst = d_o_abs + (static_cast<size_t>(t_blk0 + t_loc) * n_heads + (g * rep + r_loc)) * rank + r0 + tx * 4;
            *reinterpret_cast<float4 *>(dst) = acc[r];
        }
    }
}

} // namespace

void goss2_launch_score_chunk_meankey_max(
        const float * d_q_rope, const __half * d_kmean, float * d_scores,
        int n, int n_heads, int n_kv_heads, int max_pages, int p_start, int n_mid,
        hipStream_t stream) {
    if (n <= 0 || n_mid <= 0) return;
    hipLaunchKernelGGL(
        goss2_score_chunk_meankey_max_kernel,
        dim3(n_mid, n_kv_heads), dim3(192), 0, stream,
        d_q_rope, d_kmean, d_scores,
        n, n_heads, n_kv_heads, max_pages, p_start, n_mid);
}

void goss2_launch_aux_checksum(
        const uint64_t * d_buf, uint64_t n_u64, uint64_t stride_u64,
        uint64_t * d_out, hipStream_t stream) {
    if (n_u64 == 0ull || d_buf == nullptr || d_out == nullptr) return;
    const uint64_t step      = (stride_u64 == 0ull) ? 1ull : stride_u64;
    const uint64_t n_samples = (n_u64 + step - 1ull) / step;
    const uint64_t needed_b  = (n_samples + 255ull) / 256ull;
    const unsigned int grid  = static_cast<unsigned int>(needed_b < 240ull ? needed_b : 240ull);
    hipLaunchKernelGGL(
        goss2_aux_checksum_kernel,
        dim3(grid), dim3(256), 0, stream,
        d_buf, n_samples, step, reinterpret_cast<unsigned long long *>(d_out));
}

void goss2_launch_linear_w4_g256_bn32(
        const int32_t * W4, const __half * D_wg,
        const int32_t * A_hi, const int32_t * A_lo, const float * D_a,
        float * C, int M, int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    const dim3 grid((M + 31) / 32, (N + 31) / 32);
    if ((M % 32) == 0 && (N % 32) == 0) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(goss2_gemm_w4_g256_32x32<false>),
            grid, dim3(64), 0, stream,
            W4, A_hi, A_lo, D_wg, D_a, C, M, N, K);
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(goss2_gemm_w4_g256_32x32<true>),
            grid, dim3(64), 0, stream,
            W4, A_hi, A_lo, D_wg, D_a, C, M, N, K);
    }
}

void goss2_launch_linear_w4_g256(
        const int32_t * W4, const __half * D_wg,
        const int32_t * A_hi, const int32_t * A_lo, const float * D_a,
        float * C, int M, int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    if (N >= 17 && N <= 32) {
        goss2_launch_linear_w4_g256_bn32(W4, D_wg, A_hi, A_lo, D_a, C, M, N, K, stream);
        return;
    }
    goss::goss_launch_linear_w4_g256(W4, D_wg, A_hi, A_lo, D_a, C, M, N, K, stream);
}

void goss2_launch_linear_w4_g256_exact_gemm(
        const int32_t * W4, const __half * D_wg,
        const int32_t * A_hi, const int32_t * A_lo, const float * D_a,
        float * C, int M, int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    if (N <= 32) {
        goss2_launch_linear_w4_g256_bn32(W4, D_wg, A_hi, A_lo, D_a, C, M, N, K, stream);
        return;
    }
    goss::goss_launch_linear_w4_g256(W4, D_wg, A_hi, A_lo, D_a, C, M, N, K, stream);
}

void goss2_launch_unpack_a8split_to_i8(
        const int32_t * A_hi, const int32_t * A_lo, int32_t * A8,
        int N, int K, hipStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const size_t total = static_cast<size_t>(N) * static_cast<size_t>(K >> 3);
    const unsigned int grid = static_cast<unsigned int>((total + 255u) / 256u);
    hipLaunchKernelGGL(
        goss2_unpack_a8split_to_i8_kernel,
        dim3(grid), dim3(256), 0, stream,
        A_hi, A_lo, A8, total);
}

void goss2_launch_linear_w8_row_gemm(
        const int32_t * W8, const float * D_w,
        const int32_t * A8, const float * D_a,
        float * C, int M, int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    const dim3 grid((M + 31) / 32, (N + 31) / 32);
    hipLaunchKernelGGL(
        goss2_gemm_w8_row_sdot4_kernel,
        grid, dim3(64), 0, stream,
        W8, D_w, A8, D_a, C, M, N, K);
}

void goss2_launch_linear_w8_row(
        const int32_t * W8, const float * D_w,
        const int32_t * A8, const float * D_a,
        float * C, int M, int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    if (N <= 8) {
        goss::goss_launch_lm_head_n(
            goss::GossTier::W8_ROW, W8, D_w, A8, nullptr, D_a, C, M, N, K, stream);
        return;
    }
    goss2_launch_linear_w8_row_gemm(W8, D_w, A8, D_a, C, M, N, K, stream);
}

void goss2_launch_rmsnorm_h1024_i8(
        const float * X, const float * Gamma, int32_t * A8, float * D_a,
        int N, int K, uint32_t h_seed, hipStream_t stream) {
    if (N <= 0 || K != 5120) return;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(goss2_rmsnorm_h1024_i8_kernel<5>),
        dim3(N), dim3(256), 0, stream,
        X, Gamma, A8, D_a, N, h_seed);
}

void goss2_launch_add_rmsnorm_h1024_i8(
        float * X, const float * Res, const float * Gamma, int32_t * A8, float * D_a,
        int N, int K, uint32_t h_seed, hipStream_t stream) {
    if (N <= 0 || K != 5120) return;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(goss2_add_rmsnorm_h1024_i8_kernel<5>),
        dim3(N), dim3(256), 0, stream,
        X, Res, Gamma, A8, D_a, N, h_seed);
}

void goss2_launch_postgate_gdn_h1024_i8(
        const float * gdn_out, const float * qkvz, const float * ssm_norm,
        int32_t * A8, float * D_a, int N, int qkvz_stride, int z_offset,
        uint32_t h_seed, hipStream_t stream) {
    if (N <= 0) return;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(goss2_postgate_gdn_h1024_i8_kernel<6>),
        dim3(N), dim3(256), 0, stream,
        gdn_out, qkvz, ssm_norm, A8, D_a, N, qkvz_stride, z_offset, h_seed);
}

void goss2_launch_postgate_gqa_h1024_i8(
        const float * attn_out, const float * qg,
        int32_t * A8, float * D_a, int N, int qg_stride, int head_dim,
        uint32_t h_seed, hipStream_t stream) {
    if (N <= 0) return;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(goss2_postgate_gqa_h1024_i8_kernel<6>),
        dim3(N), dim3(256), 0, stream,
        attn_out, qg, A8, D_a, N, qg_stride, head_dim, h_seed);
}

void goss2_launch_swiglu_h1024_i8(
        const float * Gate, const float * Up, int32_t * A8, float * D_a,
        __half * Tmp_rot, int N, int K, uint32_t h_seed, hipStream_t stream) {
    if (N <= 0 || K <= 0) return;
    hipLaunchKernelGGL(
        goss2_swiglu_h1024_i8_kernel,
        dim3(N), dim3(256), 0, stream,
        Gate, Up, A8, D_a, Tmp_rot, N, K, h_seed);
}

void goss2_launch_linear_nl4_i8_g256_n1(
        const uint32_t * W4, const __half * D_wg,
        const int32_t * A8, const float * D_a,
        float * C, int M, int K, hipStream_t stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(
        goss2_mmvq_nl4_i8_n1_kernel,
        dim3((M + 15) / 16), dim3(256), 0, stream,
        W4, D_wg, A8, D_a, C, M, K);
}

void goss2_launch_linear_nl4_i8_g256_smalln(
        const uint32_t * W4, const __half * D_wg,
        const int32_t * A8, const float * D_a,
        float * C, int M, int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    const dim3 grid((M + 15) / 16);
    if (N <= 4) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(goss2_mmvq_nl4_i8_smalln_kernel<4>),
            grid, dim3(256), 0, stream,
            W4, D_wg, A8, D_a, C, M, N, K);
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(goss2_mmvq_nl4_i8_smalln_kernel<8>),
            grid, dim3(256), 0, stream,
            W4, D_wg, A8, D_a, C, M, N, K);
    }
}

void goss2_launch_linear_nl4_i8_g256_bn32(
        const uint32_t * W4, const __half * D_wg,
        const int32_t * A8, const float * D_a,
        float * C, int M, int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    const dim3 grid((M + 31) / 32, (N + 31) / 32);
    if ((M % 32) == 0 && (N % 32) == 0) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(goss2_gemm_nl4_i8_32x32_kernel<false>),
            grid, dim3(64), 0, stream,
            W4, A8, D_wg, D_a, C, M, N, K);
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(goss2_gemm_nl4_i8_32x32_kernel<true>),
            grid, dim3(64), 0, stream,
            W4, A8, D_wg, D_a, C, M, N, K);
    }
}

void goss2_launch_linear_nl4_i8_g256_128x64(
        const uint32_t * W4, const __half * D_wg,
        const int32_t * A8, const float * D_a,
        float * C, int M, int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    hipLaunchKernelGGL(
        goss2_gemm_nl4_i8_128x64_kernel,
        dim3(M / 128, N / 64), dim3(256), 0, stream,
        W4, A8, D_wg, D_a, C, M, N, K);
}

void goss2_launch_linear_nl4_i8_g256_128x64_u2(
        const uint32_t * W4, const __half * D_wg,
        const int32_t * A8, const float * D_a,
        float * C, int M, int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    hipLaunchKernelGGL(
        goss2_gemm_nl4_i8_128x64_u2_kernel,
        dim3(M / 128, N / 64), dim3(256), 0, stream,
        W4, A8, D_wg, D_a, C, M, N, K);
}

void goss2_launch_linear_nl4_i8_g256_128x64_swiz(
        const uint32_t * W4, const __half * D_wg,
        const int32_t * A8, const float * D_a,
        float * C, int M, int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    hipLaunchKernelGGL(
        goss2_gemm_nl4_i8_128x64_swiz_kernel,
        dim3(M / 128, N / 64), dim3(256), 0, stream,
        W4, A8, D_wg, D_a, C, M, N, K);
}

void goss2_launch_linear_nl4_i8_g256_128x32_swiz(
        const uint32_t * W4, const __half * D_wg,
        const int32_t * A8, const float * D_a,
        float * C, int M, int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    hipLaunchKernelGGL(
        goss2_gemm_nl4_i8_128x32_swiz_kernel,
        dim3(M / 128, N / 32), dim3(256), 0, stream,
        W4, A8, D_wg, D_a, C, M, N, K);
}

void goss2_launch_linear_nl4_i8_g256(
        const uint32_t * W4, const __half * D_wg,
        const int32_t * A8, const float * D_a,
        float * C, int M, int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    if (N == 1) {
        goss2_launch_linear_nl4_i8_g256_n1(W4, D_wg, A8, D_a, C, M, K, stream);
        return;
    }
    if (N <= 8) {
        goss2_launch_linear_nl4_i8_g256_smalln(W4, D_wg, A8, D_a, C, M, N, K, stream);
        return;
    }
    if (N >= 64 && (M % 128) == 0 && (N % 64) == 0) {
        goss2_launch_linear_nl4_i8_g256_128x64_swiz(W4, D_wg, A8, D_a, C, M, N, K, stream);
        return;
    }
    goss2_launch_linear_nl4_i8_g256_bn32(W4, D_wg, A8, D_a, C, M, N, K, stream);
}

void goss2_launch_linear_nl4_i8_g256_exact_gemm(
        const uint32_t * W4, const __half * D_wg,
        const int32_t * A8, const float * D_a,
        float * C, int M, int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    if (N >= 64 && (M % 128) == 0 && (N % 64) == 0) {
        goss2_launch_linear_nl4_i8_g256_128x64_swiz(W4, D_wg, A8, D_a, C, M, N, K, stream);
        return;
    }
    goss2_launch_linear_nl4_i8_g256_bn32(W4, D_wg, A8, D_a, C, M, N, K, stream);
}

void goss2_launch_loop_mix_residual(
        float * d_hidden, const float * d_block_out, const float * d_loop_entry,
        float alpha, float beta, size_t total_elems, hipStream_t stream) {
    if (total_elems == 0u) return;
    const unsigned int grid = static_cast<unsigned int>((total_elems + 255u) / 256u);
    hipLaunchKernelGGL(
        goss2_loop_mix_residual_kernel,
        dim3(grid), dim3(256), 0, stream,
        d_hidden, d_block_out, d_loop_entry, d_hidden, alpha, beta, total_elems);
}

void goss2_launch_vec_add_out(
        const float * d_a, const float * d_b, float * d_out,
        size_t total_elems, hipStream_t stream) {
    if (total_elems == 0u) return;
    const unsigned int grid = static_cast<unsigned int>((total_elems + 255u) / 256u);
    hipLaunchKernelGGL(
        goss2_loop_mix_residual_kernel,
        dim3(grid), dim3(256), 0, stream,
        d_a, d_b, nullptr, d_out, 1.0f, 0.0f, total_elems);
}

void goss2_launch_lora_down_fp16(
        const float * X, const __half * A, float * Z,
        int N, int R, int D, hipStream_t stream) {
    if (N <= 0 || R <= 0 || D <= 0) return;
    hipLaunchKernelGGL(
        goss2_lora_down_fp16_kernel,
        dim3(R, N), dim3(256), 0, stream,
        X, A, Z, R, D);
}

void goss2_launch_lora_up_add_fp16(
        const float * Z, const __half * B, float * Y,
        float scale, int N, int D, int R, hipStream_t stream) {
    if (N <= 0 || R <= 0 || D <= 0) return;
    hipLaunchKernelGGL(
        goss2_lora_up_add_fp16_kernel,
        dim3((D + 255) / 256, N), dim3(256), 0, stream,
        Z, B, Y, scale, D, R);
}

void goss2_launch_rmsnorm_i8(
        float * X, const float * Res, const float * Gamma,
        int32_t * A8, float * D_a, int N, int K, hipStream_t stream) {
    if (N <= 0 || K <= 0) return;
    hipLaunchKernelGGL(
        goss2_rmsnorm_i8_kernel,
        dim3(N), dim3(256), 0, stream,
        X, Res, Gamma, A8, D_a, N, K);
}

void goss2_launch_draft_fuse3_norm_i8(
        const float * h0, const float * h1, const float * h2,
        const float * w0, const float * w1, const float * w2,
        int32_t * A8, float * D_a, int N, int d_target, hipStream_t stream) {
    if (N <= 0 || d_target <= 0) return;
    hipLaunchKernelGGL(
        goss2_draft_fuse3_norm_i8_kernel,
        dim3(N), dim3(256), 0, stream,
        h0, h1, h2, w0, w1, w2, A8, D_a, N, d_target);
}

void goss2_launch_draft_embed_concat_i8(
        const float * g_in, const uint32_t * d_sids,
        const uint32_t * W4_embed, const __half * D_wg_embed, const float * oov_embed,
        int32_t * A8, float * D_a, int N, int D, int vocab_k, hipStream_t stream) {
    if (N <= 0 || D <= 0) return;
    hipLaunchKernelGGL(
        goss2_draft_embed_concat_i8_kernel,
        dim3(N), dim3(256), 0, stream,
        g_in, d_sids, W4_embed, D_wg_embed, oov_embed, A8, D_a, N, D, vocab_k);
}

void goss2_launch_draft_kv_rope_store(
        const float * d_k, const float * d_v, __half * d_k_cache, __half * d_v_cache,
        int N, int n_kv_heads, int head_dim, int pos_start, int max_ctx, hipStream_t stream) {
    if (N <= 0) return;
    hipLaunchKernelGGL(
        goss2_draft_kv_rope_store_kernel,
        dim3(N, n_kv_heads), dim3(64), 0, stream,
        d_k, d_v, d_k_cache, d_v_cache, n_kv_heads, head_dim, pos_start, max_ctx);
}

void goss2_launch_draft_gqa_rope_attn(
        const float * d_q, const __half * d_k_cache, const __half * d_v_cache, float * d_out,
        int N, int n_heads, int n_kv_heads, int head_dim, int pos_start, int max_ctx, hipStream_t stream) {
    if (N <= 0) return;
    hipLaunchKernelGGL(
        goss2_draft_gqa_rope_attn_kernel,
        dim3(n_heads, N), dim3(128), 0, stream,
        d_q, d_k_cache, d_v_cache, d_out, n_heads, n_kv_heads, head_dim, pos_start, max_ctx);
}

void goss2_launch_draft_swiglu_i8(
        const float * Gate, const float * Up, int32_t * A8, float * D_a,
        int N, int K, hipStream_t stream) {
    if (N <= 0 || K <= 0) return;
    hipLaunchKernelGGL(
        goss2_draft_swiglu_i8_kernel,
        dim3(N), dim3(256), 0, stream,
        Gate, Up, A8, D_a, N, K);
}

void goss2_launch_argmax_f32(
        const float * d_logits, uint32_t * d_out_idx, int V, hipStream_t stream) {
    if (V <= 0) return;
    hipLaunchKernelGGL(
        goss2_argmax_f32_kernel,
        dim3(1), dim3(256), 0, stream,
        d_logits, d_out_idx, V);
}

void goss2_launch_gqa_attn_paged_q8q8_flash6(
        const float * d_q_rope, const goss::GossKvPageQ8Q8 * d_pool_pages,
        const int2 * d_active_pages, float * d_attn_out, float * d_splitk_buf,
        int n, int n_heads, int n_kv_heads, int pool_pages_per_head,
        int pos_start, int n_sel_pages, int max_sel_pages, hipStream_t stream) {
    if (n <= 0 || n_sel_pages <= 0) return;
    if (n_heads != n_kv_heads * 6) {
        goss::goss_launch_gqa_attn_paged_q8q8_splitk(
            d_q_rope, d_pool_pages, d_active_pages, d_attn_out, d_splitk_buf,
            n, n_heads, n_kv_heads, pool_pages_per_head,
            pos_start, n_sel_pages, max_sel_pages, stream);
        return;
    }
    // Fixed split_k=32 (independent of n and n_sel_pages) guarantees 0.0 ULP bit-exact
    // online-softmax reduction between N=1 decode and N=2..8 speculative verify at all
    // context lengths and page boundaries (d_splitk_buf_ sized for max_vn * n_heads * 32).
    constexpr int split_k = 32;
    hipLaunchKernelGGL(
        goss2_gqa_attn_paged_q8q8_flash6_kernel,
        dim3(split_k, n_kv_heads, n), dim3(192), 0, stream,
        d_q_rope, d_pool_pages, d_active_pages, d_splitk_buf,
        n_heads, n_kv_heads, pool_pages_per_head,
        pos_start, n_sel_pages, max_sel_pages, split_k);
    hipLaunchKernelGGL(
        goss2_gqa_attn_paged_reduce_dyn_kernel,
        dim3(n_heads, n), dim3(256), 0, stream,
        d_splitk_buf, d_attn_out, n_heads, split_k);
}

void goss2_launch_scatter_kv_pages(
        const goss::GossKvPageQ8Q8 * d_src_stage, const int2 * d_dst_list,
        goss::GossKvPageQ8Q8 * d_pool_layer, int pool_pages_per_head,
        int cnt, hipStream_t stream) {
    if (cnt <= 0) return;
    hipLaunchKernelGGL(
        goss2_scatter_kv_pages_kernel,
        dim3(cnt), dim3(256), 0, stream,
        d_src_stage, d_dst_list, d_pool_layer, pool_pages_per_head);
}

void goss2_launch_mtp_concat_norm_i8(
        const float * d_emb, const float * d_h,
        const float * w_emb, const float * w_h, const float * fc_h_diag,
        int32_t * A8, float * D_a, float * d_diag_skip,
        int N, int D, hipStream_t stream) {
    if (N <= 0 || D <= 0) return;
    hipLaunchKernelGGL(
        goss2_mtp_concat_norm_i8_kernel,
        dim3(N), dim3(256), 0, stream,
        d_emb, d_h, w_emb, w_h, fc_h_diag, A8, D_a, d_diag_skip, N, D);
}

void goss2_launch_mtp_kv_norm_rope_ring_store(
        const float * d_k, const float * d_v, const float * k_norm_w,
        __half * d_k_cache, __half * d_v_cache,
        int N, int n_kv_heads, int head_dim, int pos_start, int ring_len,
        hipStream_t stream) {
    if (N <= 0 || ring_len <= 0) return;
    hipLaunchKernelGGL(
        goss2_mtp_kv_norm_rope_ring_store_kernel,
        dim3(N, n_kv_heads), dim3(256), 0, stream,
        d_k, d_v, k_norm_w, d_k_cache, d_v_cache, n_kv_heads, head_dim, pos_start, ring_len);
}

void goss2_launch_mtp_gqa_ring_attn(
        const float * d_q_rope, const __half * d_k_cache, const __half * d_v_cache,
        float * d_out, int N, int n_heads, int n_kv_heads, int head_dim,
        int pos_start, int kv_min_pos, int ring_len, hipStream_t stream) {
    if (N <= 0 || ring_len <= 0) return;
    hipLaunchKernelGGL(
        goss2_mtp_gqa_ring_attn_kernel,
        dim3(n_heads, N), dim3(256), 0, stream,
        d_q_rope, d_k_cache, d_v_cache, d_out, n_heads, n_kv_heads, head_dim, pos_start, kv_min_pos, ring_len);
}

void goss2_launch_mtp_postgate_i8(
        const float * d_attn_out, const float * d_qg,
        int32_t * A8, float * D_a, int N, int q_dim, hipStream_t stream) {
    if (N <= 0 || q_dim <= 0) return;
    hipLaunchKernelGGL(
        goss2_mtp_postgate_i8_kernel,
        dim3(N), dim3(256), 0, stream,
        d_attn_out, d_qg, A8, D_a, N, q_dim);
}

void goss2_launch_linear_w4a4_g256(
        const int32_t * W4, const __half * D_wg,
        const int32_t * A4, const __half * D_ag,
        float * C, int M, int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    if (K < 256 || (K % 256) != 0) {
        std::fprintf(stderr, "[goss2_w4a4] Unsupported K=%d (must be positive multiple of 256)\n", K);
        std::exit(1);
    }
    if (M <= 128 || N <= 16) {
        const dim3 grid((M + 31) / 32, (N + 15) / 16);
        if ((M % 32) == 0 && (N % 16) == 0) {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(goss2_gemm_w4a4_g256_32x16_kernel<false>),
                grid, dim3(64), 0, stream, W4, A4, D_wg, D_ag, C, M, N, K);
        } else {
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(goss2_gemm_w4a4_g256_32x16_kernel<true>),
                grid, dim3(64), 0, stream, W4, A4, D_wg, D_ag, C, M, N, K);
        }
        return;
    }
    const dim3 grid((M + 127) / 128, (N + 63) / 64);
    if ((M % 128) == 0 && (N % 64) == 0) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(goss2_gemm_w4a4_g256_1p_8x4_db_kernel<false>),
            grid, dim3(256), 0, stream, W4, A4, D_wg, D_ag, C, M, N, K);
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(goss2_gemm_w4a4_g256_1p_8x4_db_kernel<true>),
            grid, dim3(256), 0, stream, W4, A4, D_wg, D_ag, C, M, N, K);
    }
}

void goss2_launch_linear_nl4a4_g256(
        const uint32_t * W4, const __half * D_wg,
        const int32_t * A4, const __half * D_ag,
        float * C, int M, int N, int K, hipStream_t stream) {
    if (M <= 0 || N <= 0) return;
    if (K < 256 || (K % 256) != 0) {
        std::fprintf(stderr, "[goss2_nl4a4] Unsupported K=%d (must be positive multiple of 256)\n", K);
        std::exit(1);
    }
    const int32_t * W4_i = reinterpret_cast<const int32_t *>(W4);
    const dim3 grid((M + 127) / 128, (N + 63) / 64);
    if ((M % 128) == 0 && (N % 64) == 0) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(goss2_gemm_nl4a4_g256_1p_8x4_db_kernel<false>),
            grid, dim3(256), 0, stream, W4_i, A4, D_wg, D_ag, C, M, N, K);
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(goss2_gemm_nl4a4_g256_1p_8x4_db_kernel<true>),
            grid, dim3(256), 0, stream, W4_i, A4, D_wg, D_ag, C, M, N, K);
    }
}

void goss2_launch_rmsnorm_h1024_a4_g256(
        const float * X, const float * Gamma, int32_t * A4, __half * D_ag,
        int N, int K, uint32_t h_seed, hipStream_t stream) {
    if (N <= 0 || K != 5120) return;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(goss2_quant_rmsnorm_h1024_a4_g256_kernel<5>),
        dim3(N), dim3(256), 0, stream, X, Gamma, A4, D_ag, N, h_seed);
}

void goss2_launch_add_rmsnorm_h1024_a4_g256(
        float * X, const float * Res, const float * Gamma, int32_t * A4, __half * D_ag,
        int N, int K, uint32_t h_seed, hipStream_t stream) {
    if (N <= 0 || K != 5120) return;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(goss2_quant_add_rmsnorm_h1024_a4_g256_kernel<5>),
        dim3(N), dim3(256), 0, stream, X, Res, Gamma, A4, D_ag, N, h_seed);
}

void goss2_launch_postgate_gdn_h1024_a4_g256(
        const float * gdn_out, const float * qkvz, const float * ssm_norm,
        int32_t * A4, __half * D_ag,
        int N, int qkvz_stride, int z_offset, uint32_t h_seed, hipStream_t stream) {
    if (N <= 0) return;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(goss2_quant_postgate_gdn_h1024_a4_g256_kernel<6>),
        dim3(N), dim3(256), 0, stream,
        gdn_out, qkvz, ssm_norm, A4, D_ag, N, qkvz_stride, z_offset, h_seed);
}

void goss2_launch_postgate_gqa_h1024_a4_g256(
        const float * attn_out, const float * qg,
        int32_t * A4, __half * D_ag,
        int N, int qg_stride, int head_dim, uint32_t h_seed, hipStream_t stream) {
    if (N <= 0) return;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(goss2_quant_postgate_gqa_h1024_a4_g256_kernel<6>),
        dim3(N), dim3(256), 0, stream,
        attn_out, qg, A4, D_ag, N, qg_stride, head_dim, h_seed);
}

void goss2_launch_swiglu_h1024_a4_g256(
        const float * Gate, const float * Up,
        int32_t * A4, __half * D_ag,
        int N, int K, uint32_t h_seed, hipStream_t stream) {
    if (N <= 0 || K <= 0) return;
    hipLaunchKernelGGL(
        goss2_quant_swiglu_h1024_a4_g256_kernel,
        dim3(N), dim3(256), 0, stream, Gate, Up, A4, D_ag, N, K, h_seed);
}

void goss2_launch_linear_w4_g256_n1_splitk2(
        const int32_t * W4, const __half * D_wg,
        const int32_t * A_hi, const int32_t * A_lo, const float * D_a,
        float * C, int M, int K, hipStream_t stream) {
    if (M <= 0 || K <= 0) return;
    hipLaunchKernelGGL(
        goss2_mmvq_w4_g256_n1_splitk2_kernel,
        dim3((M + 3) / 4), dim3(256), 0, stream,
        W4, D_wg, A_hi, A_lo, D_a, C, M, K);
}

void goss2_launch_linear_nl4_i8_g256_dual_n1(
        const uint32_t * W4_0, const __half * D_wg_0, float * C_0,
        const uint32_t * W4_1, const __half * D_wg_1, float * C_1,
        const int32_t * A8, const float * D_a, int M, int K, hipStream_t stream) {
    if (M <= 0 || K <= 0) return;
    hipLaunchKernelGGL(
        goss2_mmvq_nl4_i8_n1_dual_kernel,
        dim3((M + 15) / 16, 2), dim3(256), 0, stream,
        W4_0, D_wg_0, C_0, W4_1, D_wg_1, C_1, A8, D_a, M, K);
}

void goss2_launch_linear_nl4_i8_g256_qkv_n1(
        const uint32_t * W_q, const __half * D_q, float * C_q, int M_q,
        const uint32_t * W_k, const __half * D_k, float * C_k, int M_k,
        const uint32_t * W_v, const __half * D_v, float * C_v, int M_v,
        const int32_t * A8, const float * D_a, int K, hipStream_t stream) {
    const int bq      = (M_q + 15) / 16;
    const int bk      = (M_k + 15) / 16;
    const int bv      = (M_v + 15) / 16;
    const int total_b = bq + bk + bv;
    if (total_b <= 0 || K <= 0) return;
    hipLaunchKernelGGL(
        goss2_mmvq_nl4_i8_n1_qkv_kernel,
        dim3(total_b), dim3(256), 0, stream,
        W_q, D_q, C_q, M_q, W_k, D_k, C_k, M_k, W_v, D_v, C_v, M_v, A8, D_a, K);
}

void goss2_launch_linear_nl4_i8_g256_n1_splitk2(
        const uint32_t * W4, const __half * D_wg,
        const int32_t * A8, const float * D_a,
        float * C, int M, int K, hipStream_t stream) {
    if (M <= 0 || K <= 0) return;
    hipLaunchKernelGGL(
        goss2_mmvq_nl4_i8_n1_splitk2_kernel,
        dim3((M + 3) / 4), dim3(256), 0, stream,
        W4, D_wg, A8, D_a, C, M, K);
}

void goss2_launch_linear_nl4_i8_g256_n1_smallm(
        const uint32_t * W4, const __half * D_wg,
        const int32_t * A8, const float * D_a,
        float * C, int M, int K, hipStream_t stream) {
    if (M <= 0 || K <= 0) return;
    hipLaunchKernelGGL(
        goss2_mmvq_nl4_i8_n1_smallm_kernel,
        dim3(M), dim3(256), 0, stream,
        W4, D_wg, A8, D_a, C, M, K);
}

void goss2_launch_topk_meankey_build_plist(
        const float * d_scores, const int32_t * d_lp_to_vslot, int2 * d_page_list,
        int n, int n_kv_heads, int max_pages, int n_mid_max, int active_pages,
        int pos_start, int committed, int max_sel, hipStream_t stream) {
    if (n <= 0 || n_kv_heads <= 0 || max_sel <= 0) return;
    hipLaunchKernelGGL(
        goss2_topk_meankey_build_plist_kernel,
        dim3(n_kv_heads, n), dim3(256), 0, stream,
        d_scores, d_lp_to_vslot, d_page_list,
        n_kv_heads, max_pages, n_mid_max, active_pages, pos_start, committed, max_sel);
}

void goss2_launch_quant_f32_to_a8_split(
        const float * X, const float * Gamma, int32_t * A_hi, int32_t * A_lo, float * D_a,
        int N, int K, float eps, hipStream_t stream) {
    if (N <= 0 || K <= 0) return;
    if ((K % 256) != 0) {
        std::fprintf(stderr, "[goss2_quant_f32_to_a8_split] K=%d must be divisible by 256\n", K);
        std::exit(1);
    }
    hipLaunchKernelGGL(
        goss2_quant_f32_to_a8_split_kernel,
        dim3(N), dim3(256), 0, stream,
        X, Gamma, A_hi, A_lo, D_a, N, K, eps);
}

void goss2_launch_dflash_rmsnorm(
        const float * X, const float * Gamma, float * Out,
        int N, int D, float eps, hipStream_t stream) {
    if (N <= 0 || D <= 0) return;
    hipLaunchKernelGGL(
        goss2_dflash_rmsnorm_f32_kernel,
        dim3(N), dim3(256), 0, stream,
        X, Gamma, Out, D, eps);
}

void goss2_launch_dflash2_conv(
        const float * Hidden, const float * Dynamic, const float * Base, float * Dst,
        int N, int D, int kernel_size, int group_size, int block_size, int side, hipStream_t stream) {
    if (N <= 0 || D <= 0) return;
    const int n_groups = D / group_size;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(goss2_dflash2_conv_f32_kernel<false>),
        dim3((D + 255) / 256, N), dim3(256), 0, stream,
        Hidden, Dynamic, Base, nullptr, Dst, D, kernel_size, n_groups, group_size, block_size, side);
}

void goss2_launch_dflash2_conv_add(
        const float * Hidden, const float * Dynamic, const float * Base, const float * Residual, float * Dst,
        int N, int D, int kernel_size, int group_size, int block_size, int side, hipStream_t stream) {
    if (N <= 0 || D <= 0) return;
    const int n_groups = D / group_size;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(goss2_dflash2_conv_f32_kernel<true>),
        dim3((D + 255) / 256, N), dim3(256), 0, stream,
        Hidden, Dynamic, Base, Residual, Dst, D, kernel_size, n_groups, group_size, block_size, side);
}

void goss2_launch_dflash_swiglu(
        const float * Gate, const float * Up, float * Out,
        int N, int D_ff, hipStream_t stream) {
    const int total = N * D_ff;
    if (total <= 0) return;
    const int n4 = total >> 2;
    hipLaunchKernelGGL(
        goss2_dflash_swiglu_f32_kernel,
        dim3((n4 + 255) / 256), dim3(256), 0, stream,
        Gate, Up, Out, total);
}

void goss2_launch_dflash_qk_norm_mrope(
        float * Q, float * K, const float * q_norm_w, const float * k_norm_w,
        int N, int n_heads, int n_kv_heads, int head_dim, int pos_start,
        float rope_theta, float eps, hipStream_t stream) {
    if (N <= 0) return;
    hipLaunchKernelGGL(
        goss2_dflash_qk_norm_mrope_f32_kernel,
        dim3(N, n_heads + n_kv_heads), dim3(128), 0, stream,
        Q, K, q_norm_w, k_norm_w, n_heads, n_kv_heads, head_dim, pos_start, rope_theta, eps);
}

void goss2_launch_dflash_kv_norm_mrope_store_f16(
        const float * K_proj, const float * V_proj, const float * k_norm_w,
        __half * k_ring_f16, __half * v_ring_f16,
        int N, int n_kv_heads, int head_dim, int kv_ring_slots, int pos_start,
        float rope_theta, float eps, hipStream_t stream) {
    if (N <= 0) return;
    hipLaunchKernelGGL(
        goss2_dflash_kv_norm_mrope_store_f16_kernel,
        dim3(N, n_kv_heads), dim3(128), 0, stream,
        K_proj, V_proj, k_norm_w, k_ring_f16, v_ring_f16,
        n_kv_heads, head_dim, kv_ring_slots, pos_start, rope_theta, eps);
}

void goss2_launch_dflash_swa_attn(
        const float * Q, const float * K_blk, const float * V_blk,
        const __half * k_ring_f16, const __half * v_ring_f16, float * Out,
        int N_q, int n_heads, int n_kv_heads, int head_dim,
        int kv_ring_slots, int kv_start_pos, int kv_len, int pos_start,
        int swa_window, hipStream_t stream) {
    if (N_q <= 0 || head_dim != 128) return;
    hipLaunchKernelGGL(
        goss2_dflash_swa_attn_f16_kernel,
        dim3(N_q, n_heads), dim3(256), 0, stream,
        Q, K_blk, V_blk, k_ring_f16, v_ring_f16, Out,
        N_q, n_heads, n_kv_heads, kv_ring_slots, kv_start_pos, kv_len, pos_start, swa_window);
}

void goss2_launch_dflash_topk16(
        const float * Logits, int32_t * Cand, float * Unary,
        float * Tmp_val, int32_t * Tmp_id, int N_pos, int vocab_size, hipStream_t stream) {
    if (N_pos <= 0 || vocab_size <= 0) return;
    hipLaunchKernelGGL(
        goss2_dflash_topk16_stage1_kernel,
        dim3(64, N_pos), dim3(256), 0, stream,
        Logits, Tmp_val, Tmp_id, vocab_size);
    hipLaunchKernelGGL(
        goss2_dflash_topk16_stage2_kernel,
        dim3(N_pos), dim3(256), 0, stream,
        Tmp_val, Tmp_id, Cand, Unary);
}

void goss2_launch_dflash_selector_score_w4_g256(
        const int32_t * Prev_q, const __half * Prev_d,
        const int32_t * Next_q, const __half * Next_d,
        const float * Gate, const int32_t * Cand, const float * Unary, float * Scores,
        int N_pos, int rank, int top_k, int32_t anchor_tok, hipStream_t stream) {
    if (N_pos <= 0 || rank != 256 || top_k <= 0) return;
    hipLaunchKernelGGL(
        goss2_dflash_selector_score_w4_g256_kernel,
        dim3(top_k, N_pos), dim3(256), 0, stream,
        Prev_q, Prev_d, Next_q, Next_d, Gate, Cand, Unary, Scores, rank, top_k, anchor_tok);
}

void goss2_launch_mallard_rms_scale_s(
        const float * d_k_pre, float * d_s_scale,
        int n, int n_kv_heads, int head_dim, int pos_start, float eps, hipStream_t stream) {
    if (n <= 0 || head_dim <= 0 || head_dim > 256) return;
    hipLaunchKernelGGL(
        goss2_mallard_rms_scale_s_kernel,
        dim3(n, n_kv_heads), dim3(256), 0, stream,
        d_k_pre, d_s_scale, n_kv_heads, head_dim, pos_start, eps);
}

void goss2_launch_mallard_q4_pack_latent(
        const float * d_c, __half2 * d_latent_dm, uint8_t * d_latent_qs,
        int n, int rank, int pos_start, hipStream_t stream) {
    if (n <= 0 || rank <= 0) return;
    if ((rank % 32) != 0) {
        std::fprintf(stderr, "[goss2_launch_mallard_q4_pack_latent] rank=%d not multiple of 32\n", rank);
        std::exit(1);
    }
    hipLaunchKernelGGL(
        goss2_mallard_q4_pack_latent_kernel,
        dim3(rank >> 5, n), dim3(32), 0, stream,
        d_c, d_latent_dm, d_latent_qs, rank, pos_start);
}

void goss2_launch_mallard_krope_scale_rope_q4_pack(
        const float * d_kr_raw, const float * d_s_scale, const float * d_k_norm_eff,
        __half2 * d_krope_dm, uint8_t * d_krope_qs,
        int n, int n_kv_heads, int pos_start, float rope_theta, hipStream_t stream) {
    if (n <= 0 || n_kv_heads <= 0) return;
    hipLaunchKernelGGL(
        goss2_mallard_krope_scale_rope_q4_pack_kernel,
        dim3(n_kv_heads, n), dim3(64), 0, stream,
        d_kr_raw, d_s_scale, d_k_norm_eff, d_krope_dm, d_krope_qs, n_kv_heads, pos_start, rope_theta);
}

void goss2_launch_mallard_idx_k_rope_fp8_pack(
        const float * d_ki_raw, uint8_t * d_idx_k_fp8, __half * d_idx_k_scale,
        int n, int pos_start, float rope_theta, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(
        goss2_mallard_idx_k_rope_fp8_pack_kernel,
        dim3(n), dim3(128), 0, stream,
        d_ki_raw, d_idx_k_fp8, d_idx_k_scale, pos_start, rope_theta);
}

void goss2_launch_mallard_idx_k_rope_i8_pack(
        const float * d_ki_raw, int8_t * d_idx_k_i8, __half * d_idx_k_scale,
        int n, int pos_start, float rope_theta, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(
        goss2_mallard_idx_k_rope_i8_pack_kernel,
        dim3(n), dim3(128), 0, stream,
        d_ki_raw, d_idx_k_i8, d_idx_k_scale, pos_start, rope_theta);
}

void goss2_launch_mallard_idx_q_rope(
        float * d_qi, int n, int n_idx_heads, int pos_start, float rope_theta, hipStream_t stream) {
    if (n <= 0 || n_idx_heads <= 0) return;
    hipLaunchKernelGGL(
        goss2_mallard_idx_q_rope_kernel,
        dim3(n_idx_heads, n), dim3(32), 0, stream,
        d_qi, n_idx_heads, pos_start, rope_theta);
}

void goss2_launch_mallard_indexer_score(
        const float * d_qi, const uint8_t * d_idx_k_fp8, const __half * d_idx_k_scale,
        float * d_scores, int tq, int S, int pos_q0, float head_weight, hipStream_t stream,
        int blk_pool) {
    if (tq <= 0 || S <= 0) return;
    if (blk_pool >= 8) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(goss2_mallard_indexer_score_kernel<8>),
            dim3((S + 7) / 8, (tq + 15) / 16), dim3(256), 0, stream,
            d_qi, d_idx_k_fp8, d_idx_k_scale, d_scores, tq, S, pos_q0, head_weight);
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(goss2_mallard_indexer_score_kernel<1>),
            dim3((S + 7) / 8, (tq + 15) / 16), dim3(256), 0, stream,
            d_qi, d_idx_k_fp8, d_idx_k_scale, d_scores, tq, S, pos_q0, head_weight);
    }
}

void goss2_launch_mallard_indexer_score_i8(
        const float * d_qi, const int8_t * d_idx_k_i8, const __half * d_idx_k_scale,
        float * d_scores, int tq, int S, int pos_q0, float head_weight, int blk_pool, hipStream_t stream) {
    if (tq <= 0 || S <= 0) return;
    if (blk_pool >= 8) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(goss2_mallard_indexer_score_i8_kernel<8>),
            dim3((S + 63) / 64, (tq + 31) / 32), dim3(256), 0, stream,
            d_qi, d_idx_k_i8, d_idx_k_scale, d_scores, tq, S, pos_q0, head_weight);
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(goss2_mallard_indexer_score_i8_kernel<1>),
            dim3((S + 63) / 64, (tq + 31) / 32), dim3(256), 0, stream,
            d_qi, d_idx_k_i8, d_idx_k_scale, d_scores, tq, S, pos_q0, head_weight);
    }
}

// (goss2_launch_mallard_topk_select lives in kernels/src/wgp/kernels_topk_wgp.hip)

void goss2_launch_mallard_absorb_q(
        const float * d_q_rope, const float * d_k_norm_eff, const __half * d_k_b_f16,
        float * d_q_abs, int tq, int n_heads, int n_kv_heads, int rank, hipStream_t stream,
        bool force_matvec) {
    if (tq <= 0 || rank <= 0) return;
    const int rep = n_heads / n_kv_heads;
    if (!force_matvec && tq >= 4 && (rank % 64) == 0) {
        const int M = tq * rep;
        hipLaunchKernelGGL(
            goss2_mallard_absorb_q_gemm_kernel,
            dim3(rank / 64, (M + 31) / 32, n_kv_heads), dim3(256), 0, stream,
            d_q_rope, d_k_norm_eff, d_k_b_f16, d_q_abs, tq, n_heads, rep, rank);
        return;
    }
    hipLaunchKernelGGL(
        goss2_mallard_absorb_q_kernel,
        dim3(n_heads, tq), dim3(256), 0, stream,
        d_q_rope, d_k_norm_eff, d_k_b_f16, d_q_abs, n_heads, rep, rank);
}

void goss2_launch_mallard_attn_absorbed(
        const float * d_q_abs, const float * d_q_rope,
        const __half2 * d_latent_dm, const uint8_t * d_latent_qs,
        const __half2 * d_krope_dm, const uint8_t * d_krope_qs,
        const float * d_s_scale, const int32_t * d_sel_idx, const int32_t * d_sel_cnt,
        float * d_splitk, float * d_o_abs,
        int tq, int n_heads, int n_kv_heads, int rank, int S, int pos_q0, int max_sel,
        bool use_sel, bool use_splitk, hipStream_t stream) {
    if (tq <= 0 || S <= 0) return;

    auto dispatch = [&](auto n_blk_tag, auto splitk_tag, auto sel_tag) {
        constexpr int  NB = decltype(n_blk_tag)::value;
        constexpr int  SK = decltype(splitk_tag)::value;
        constexpr bool SL = decltype(sel_tag)::value;
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(goss2_mallard_attn_kernel<NB, SK, SL>),
            dim3(SK, n_kv_heads, tq), dim3(192), 0, stream,
            d_q_abs, d_q_rope, d_latent_dm, d_latent_qs, d_krope_dm, d_krope_qs,
            d_s_scale, d_sel_idx, d_sel_cnt, d_splitk, d_o_abs,
            n_heads, n_kv_heads, S, pos_q0, max_sel);
    };

    auto dispatch_sk_sel = [&](auto n_blk_tag) {
        if (use_splitk) {
            if (use_sel) dispatch(n_blk_tag, std::integral_constant<int, 32>{}, std::true_type{});
            else         dispatch(n_blk_tag, std::integral_constant<int, 32>{}, std::false_type{});
        } else {
            if (use_sel) dispatch(n_blk_tag, std::integral_constant<int, 1>{}, std::true_type{});
            else         dispatch(n_blk_tag, std::integral_constant<int, 1>{}, std::false_type{});
        }
    };

    switch (rank) {
        case 512:  dispatch_sk_sel(std::integral_constant<int, 16>{}); break;
        case 640:  dispatch_sk_sel(std::integral_constant<int, 20>{}); break;
        case 768:  dispatch_sk_sel(std::integral_constant<int, 24>{}); break;
        case 1024: dispatch_sk_sel(std::integral_constant<int, 32>{}); break;
        default:
            std::fprintf(stderr, "[goss2_launch_mallard_attn_absorbed] unsupported rank=%d\n", rank);
            std::exit(1);
    }

    if (use_splitk) {
        hipLaunchKernelGGL(
            goss2_mallard_attn_reduce_kernel,
            dim3(n_heads, tq), dim3(32), 0, stream,
            d_splitk, d_o_abs, n_heads, rank);
    }
}

void goss2_launch_mallard_attn_absorbed_tiled(
        const float * d_q_abs, const float * d_q_rope,
        const __half2 * d_latent_dm, const uint8_t * d_latent_qs,
        const __half2 * d_krope_dm, const uint8_t * d_krope_qs,
        const float * d_s_scale, const int32_t * d_sel_idx, const int32_t * d_sel_cnt,
        float * d_attn_scores, float * d_o_abs,
        int tq, int n_heads, int n_kv_heads, int rank, int S, int pos_q0, int max_sel,
        int block_topk, hipStream_t stream) {
    if (tq <= 0 || S <= 0 || (rank % 64) != 0) return;
    const bool use_sel = (block_topk > 1);
    const int n_blocks = (tq + 7) / 8;
    const int k_max    = use_sel ? (max_sel + 8) : std::min(S, pos_q0 + tq);
    const int k_stride = k_max;
    if (k_max <= 0) return;

    if (use_sel) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(goss2_mallard_attn_blk8_qk_kernel<true>),
            dim3((k_max + 31) / 32, n_blocks, n_kv_heads), dim3(256), 0, stream,
            d_q_abs, d_q_rope, d_latent_dm, d_latent_qs, d_krope_dm, d_krope_qs,
            d_s_scale, d_sel_idx, d_sel_cnt, d_attn_scores,
            tq, n_heads, n_kv_heads, rank, S, pos_q0, max_sel, k_stride);
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(goss2_mallard_attn_blk8_qk_kernel<false>),
            dim3((k_max + 31) / 32, n_blocks, n_kv_heads), dim3(256), 0, stream,
            d_q_abs, d_q_rope, d_latent_dm, d_latent_qs, d_krope_dm, d_krope_qs,
            d_s_scale, d_sel_idx, d_sel_cnt, d_attn_scores,
            tq, n_heads, n_kv_heads, rank, S, pos_q0, max_sel, k_stride);
    }

    hipLaunchKernelGGL(
        goss2_mallard_attn_blk8_softmax_kernel,
        dim3(48, n_blocks, n_kv_heads), dim3(256), 0, stream,
        d_attn_scores, d_sel_cnt, tq, n_heads, n_kv_heads, S, pos_q0, k_stride, use_sel);

    if (use_sel) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(goss2_mallard_attn_blk8_pv_kernel<true>),
            dim3(rank / 64, n_blocks, n_kv_heads), dim3(256), 0, stream,
            d_attn_scores, d_latent_dm, d_latent_qs, d_sel_idx, d_sel_cnt, d_o_abs,
            tq, n_heads, n_kv_heads, rank, S, pos_q0, max_sel, k_stride);
    } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(goss2_mallard_attn_blk8_pv_kernel<false>),
            dim3(rank / 64, n_blocks, n_kv_heads), dim3(256), 0, stream,
            d_attn_scores, d_latent_dm, d_latent_qs, d_sel_idx, d_sel_cnt, d_o_abs,
            tq, n_heads, n_kv_heads, rank, S, pos_q0, max_sel, k_stride);
    }
}

void goss2_launch_mallard_unabsorb_o(
        const float * d_o_abs, const __half * d_v_b_f16, float * d_gqa_out,
        int tq, int n_heads, int n_kv_heads, int rank, hipStream_t stream,
        bool force_matvec) {
    if (tq <= 0 || rank <= 0) return;
    const int rep = n_heads / n_kv_heads;
    if (!force_matvec && tq >= 4 && (rank % 32) == 0) {
        const int M = tq * rep;
        hipLaunchKernelGGL(
            goss2_mallard_unabsorb_o_gemm_kernel,
            dim3(4, (M + 31) / 32, n_kv_heads), dim3(256), 0, stream,
            d_o_abs, d_v_b_f16, d_gqa_out, tq, n_heads, rep, rank);
        return;
    }
    hipLaunchKernelGGL(
        goss2_mallard_unabsorb_o_kernel,
        dim3(n_heads, tq), dim3(256), 0, stream,
        d_o_abs, d_v_b_f16, d_gqa_out, n_heads, rep, rank);
}

} // namespace goss2
