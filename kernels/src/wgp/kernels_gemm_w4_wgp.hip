#include "kernels_linear.hpp"
#include "kernels_common.cuh"

namespace goss {

// =============================================================================
// 1-Pass W4_G256 Prefill GEMM: BM=128, BN=64, BK=128 (BK8=16), WG=256
// Proven 49.8 NET TOPS on gfx1030 in Sprint 2 E5, SCR=0.
// CHECK_BOUNDS=false: fast path for M % 128 == 0 && N % 64 == 0
// CHECK_BOUNDS=true:  handles arbitrary partial M/N tail tiles cleanly
// =============================================================================
template <bool CHECK_BOUNDS>
__global__ __attribute__((amdgpu_waves_per_eu(6, 6))) __launch_bounds__(256)
void gemm_w4_g256_1p_8x4(
        const int32_t * __restrict__ W4,
        const int32_t * __restrict__ A_hi,
        const int32_t * __restrict__ A_lo,
        const __half * __restrict__ D_wg,
        const float * __restrict__ D_a,
        float * __restrict__ C,
        const int M, const int N, const int K) {
    constexpr int BM = 128, BN = 64, BK8 = 16;
    constexpr int SW = 132, SA = 68;
    constexpr int TPG = 2; // 256 / 128
    __shared__ int32_t lds_w[BK8][SW];
    __shared__ int32_t lds_ah[BK8][SA];
    __shared__ int32_t lds_al[BK8][SA];

    int bm_idx, bn_idx;
    swizzle_tile(bm_idx, bn_idx, gridDim.x, gridDim.y);
    const int bm = bm_idx * BM;
    const int bn = bn_idx * BN;

    const int tid = threadIdx.x;
    const int ty  = tid >> 4;
    const int tx  = tid & 15;
    const int K8  = K >> 3;
    const int ngrp = K >> 8;

    const int ld_r = tid >> 2;
    const int ld_k = (tid & 3) * 4;
    const int4 * gW0 = reinterpret_cast<const int4 *>(W4   + (size_t)(bm + ld_r)      * K8 + ld_k);
    const int4 * gW1 = reinterpret_cast<const int4 *>(W4   + (size_t)(bm + 64 + ld_r) * K8 + ld_k);
    const int4 * gAh = reinterpret_cast<const int4 *>(A_hi + (size_t)(bn + ld_r)      * K8 + ld_k);
    const int4 * gAl = reinterpret_cast<const int4 *>(A_lo + (size_t)(bn + ld_r)      * K8 + ld_k);

    const bool w0_ok = !CHECK_BOUNDS || (bm + ld_r < M);
    const bool w1_ok = !CHECK_BOUNDS || (bm + 64 + ld_r < M);
    const bool a_ok  = !CHECK_BOUNDS || (bn + ld_r < N);

    float acc_f[8][4];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc_f[r][c] = 0.0f;

#pragma unroll 1
    for (int grp = 0; grp < ngrp; ++grp) {
        int tmp_hi[8][4], tmp_lo[8][4];
#pragma unroll
        for (int r = 0; r < 8; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c) { tmp_hi[r][c] = 0; tmp_lo[r][c] = 0; }

#pragma unroll
        for (int sub = 0; sub < TPG; ++sub) {
            const int off = (grp * TPG + sub) * 4;
            const int4 wp0 = w0_ok ? gW0[off] : make_int4(0, 0, 0, 0);
            const int4 wp1 = w1_ok ? gW1[off] : make_int4(0, 0, 0, 0);
            const int4 ahp = a_ok  ? gAh[off] : make_int4(0, 0, 0, 0);
            const int4 alp = a_ok  ? gAl[off] : make_int4(0, 0, 0, 0);
            lds_w[ld_k + 0][ld_r]      = wp0.x; lds_w[ld_k + 1][ld_r]      = wp0.y;
            lds_w[ld_k + 2][ld_r]      = wp0.z; lds_w[ld_k + 3][ld_r]      = wp0.w;
            lds_w[ld_k + 0][64 + ld_r] = wp1.x; lds_w[ld_k + 1][64 + ld_r] = wp1.y;
            lds_w[ld_k + 2][64 + ld_r] = wp1.z; lds_w[ld_k + 3][64 + ld_r] = wp1.w;
            lds_ah[ld_k + 0][ld_r]     = ahp.x; lds_ah[ld_k + 1][ld_r]     = ahp.y;
            lds_ah[ld_k + 2][ld_r]     = ahp.z; lds_ah[ld_k + 3][ld_r]     = ahp.w;
            lds_al[ld_k + 0][ld_r]     = alp.x; lds_al[ld_k + 1][ld_r]     = alp.y;
            lds_al[ld_k + 2][ld_r]     = alp.z; lds_al[ld_k + 3][ld_r]     = alp.w;
            lds_barrier();

#pragma unroll 2
            for (int k = 0; k < BK8; ++k) {
                const int4 w0 = *reinterpret_cast<const int4 *>(&lds_w[k][ty * 4]);
                const int4 w1 = *reinterpret_cast<const int4 *>(&lds_w[k][64 + ty * 4]);
                const int4 ah = *reinterpret_cast<const int4 *>(&lds_ah[k][tx * 4]);
                const int4 al = *reinterpret_cast<const int4 *>(&lds_al[k][tx * 4]);
                const int wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                const int hv[4] = {ah.x, ah.y, ah.z, ah.w};
                const int lv[4] = {al.x, al.y, al.z, al.w};
#pragma unroll
                for (int r = 0; r < 8; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        tmp_hi[r][c] = sdot8(wv[r], hv[c], tmp_hi[r][c]);
                        tmp_lo[r][c] = sdot8(wv[r], lv[c], tmp_lo[r][c]);
                    }
            }
            lds_barrier();
        }

        float dw[8];
        if constexpr (!CHECK_BOUNDS) {
            const __half2 * dw_p0 = reinterpret_cast<const __half2 *>(D_wg + (size_t)grp * M + bm + ty * 4);
            const __half2 * dw_p1 = reinterpret_cast<const __half2 *>(D_wg + (size_t)grp * M + bm + 64 + ty * 4);
            const float2 f0 = __half22float2(dw_p0[0]), f1 = __half22float2(dw_p0[1]);
            const float2 f2 = __half22float2(dw_p1[0]), f3 = __half22float2(dw_p1[1]);
            dw[0] = f0.x; dw[1] = f0.y; dw[2] = f1.x; dw[3] = f1.y;
            dw[4] = f2.x; dw[5] = f2.y; dw[6] = f3.x; dw[7] = f3.y;
        } else {
            const __half * dbase = D_wg + (size_t)grp * M;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int r0 = bm + ty * 4 + r;
                const int r1 = bm + 64 + ty * 4 + r;
                dw[r]     = (r0 < M) ? __half2float(dbase[r0]) : 0.0f;
                dw[r + 4] = (r1 < M) ? __half2float(dbase[r1]) : 0.0f;
            }
        }
#pragma unroll
        for (int r = 0; r < 8; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c)
                acc_f[r][c] = fmaf((float)((tmp_hi[r][c] << 4) + tmp_lo[r][c]), dw[r], acc_f[r][c]);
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
                const int r0 = bm + ty * 4 + r;
                const int r1 = bm + 64 + ty * 4 + r;
                if (!CHECK_BOUNDS || r0 < M) C[(size_t)col * M + r0] = acc_f[r][c]     * da[c];
                if (!CHECK_BOUNDS || r1 < M) C[(size_t)col * M + r1] = acc_f[r + 4][c] * da[c];
            }
        }
    }
}

// =============================================================================
// Small-M / Small-N 1-Pass W4_G256: BM=32, BN=16, BK=128 (BK8=16), WG=64
// =============================================================================
template <bool CHECK_BOUNDS>
__global__ __launch_bounds__(64, 4)
void gemm_w4_g256_32x16(
        const int32_t * __restrict__ W4,
        const int32_t * __restrict__ A_hi,
        const int32_t * __restrict__ A_lo,
        const __half * __restrict__ D_wg,
        const float * __restrict__ D_a,
        float * __restrict__ C,
        const int M, const int N, const int K) {
    constexpr int BM = 32, BN = 16, BK8 = 16;
    __shared__ int32_t lds_w[BK8][36];
    __shared__ int32_t lds_ah[BK8][20];
    __shared__ int32_t lds_al[BK8][20];

    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    const int tid = threadIdx.x;
    const int ty  = tid >> 3;
    const int tx  = tid & 7;
    const int K8  = K >> 3;
    const int ngrp = K >> 8;

    const int wr = tid >> 2;
    const int wk = (tid & 3) * 4;
    const int4 * gW0 = reinterpret_cast<const int4 *>(W4   + (size_t)(bm + wr)      * K8 + wk);
    const int4 * gW1 = reinterpret_cast<const int4 *>(W4   + (size_t)(bm + 16 + wr) * K8 + wk);
    const int4 * gAh = reinterpret_cast<const int4 *>(A_hi + (size_t)(bn + wr)      * K8 + wk);
    const int4 * gAl = reinterpret_cast<const int4 *>(A_lo + (size_t)(bn + wr)      * K8 + wk);

    const bool w0_ok = !CHECK_BOUNDS || (bm + wr < M);
    const bool w1_ok = !CHECK_BOUNDS || (bm + 16 + wr < M);
    const bool a_ok  = !CHECK_BOUNDS || (bn + wr < N);

    float acc_f[4][2];
#pragma unroll
    for (int r = 0; r < 4; ++r) { acc_f[r][0] = 0.0f; acc_f[r][1] = 0.0f; }

#pragma unroll 1
    for (int grp = 0; grp < ngrp; ++grp) {
        int tmp_hi[4][2], tmp_lo[4][2];
#pragma unroll
        for (int r = 0; r < 4; ++r) { tmp_hi[r][0] = 0; tmp_hi[r][1] = 0; tmp_lo[r][0] = 0; tmp_lo[r][1] = 0; }

#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int off = (grp * 2 + sub) * 4;
            const int4 wp0 = w0_ok ? gW0[off] : make_int4(0, 0, 0, 0);
            const int4 wp1 = w1_ok ? gW1[off] : make_int4(0, 0, 0, 0);
            const int4 ahp = a_ok  ? gAh[off] : make_int4(0, 0, 0, 0);
            const int4 alp = a_ok  ? gAl[off] : make_int4(0, 0, 0, 0);
            lds_w[wk + 0][wr]      = wp0.x; lds_w[wk + 1][wr]      = wp0.y;
            lds_w[wk + 2][wr]      = wp0.z; lds_w[wk + 3][wr]      = wp0.w;
            lds_w[wk + 0][16 + wr] = wp1.x; lds_w[wk + 1][16 + wr] = wp1.y;
            lds_w[wk + 2][16 + wr] = wp1.z; lds_w[wk + 3][16 + wr] = wp1.w;
            lds_ah[wk + 0][wr]     = ahp.x; lds_ah[wk + 1][wr]     = ahp.y;
            lds_ah[wk + 2][wr]     = ahp.z; lds_ah[wk + 3][wr]     = ahp.w;
            lds_al[wk + 0][wr]     = alp.x; lds_al[wk + 1][wr]     = alp.y;
            lds_al[wk + 2][wr]     = alp.z; lds_al[wk + 3][wr]     = alp.w;
            lds_barrier();

#pragma unroll 4
            for (int k = 0; k < BK8; ++k) {
                const int4 w0 = *reinterpret_cast<const int4 *>(&lds_w[k][ty * 4]);
                const int2 ah = *reinterpret_cast<const int2 *>(&lds_ah[k][tx * 2]);
                const int2 al = *reinterpret_cast<const int2 *>(&lds_al[k][tx * 2]);
                const int wv[4] = {w0.x, w0.y, w0.z, w0.w};
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    tmp_hi[r][0] = sdot8(wv[r], ah.x, tmp_hi[r][0]);
                    tmp_hi[r][1] = sdot8(wv[r], ah.y, tmp_hi[r][1]);
                    tmp_lo[r][0] = sdot8(wv[r], al.x, tmp_lo[r][0]);
                    tmp_lo[r][1] = sdot8(wv[r], al.y, tmp_lo[r][1]);
                }
            }
            lds_barrier();
        }
        float dw[4];
        if constexpr (!CHECK_BOUNDS) {
            const __half2 * dwp = reinterpret_cast<const __half2 *>(D_wg + (size_t)grp * M + bm + ty * 4);
            const float2 f0 = __half22float2(dwp[0]), f1 = __half22float2(dwp[1]);
            dw[0] = f0.x; dw[1] = f0.y; dw[2] = f1.x; dw[3] = f1.y;
        } else {
            const __half * dbase = D_wg + (size_t)grp * M;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int row = bm + ty * 4 + r;
                dw[r] = (row < M) ? __half2float(dbase[row]) : 0.0f;
            }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            acc_f[r][0] = fmaf((float)((tmp_hi[r][0] << 4) + tmp_lo[r][0]), dw[r], acc_f[r][0]);
            acc_f[r][1] = fmaf((float)((tmp_hi[r][1] << 4) + tmp_lo[r][1]), dw[r], acc_f[r][1]);
        }
    }

    const int col0 = bn + tx * 2 + 0;
    const int col1 = bn + tx * 2 + 1;
    const float da0 = (!CHECK_BOUNDS || col0 < N) ? D_a[col0] : 0.0f;
    const float da1 = (!CHECK_BOUNDS || col1 < N) ? D_a[col1] : 0.0f;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int row = bm + ty * 4 + r;
        if (!CHECK_BOUNDS || row < M) {
            if (!CHECK_BOUNDS || col0 < N) C[(size_t)col0 * M + row] = acc_f[r][0] * da0;
            if (!CHECK_BOUNDS || col1 < N) C[(size_t)col1 * M + row] = acc_f[r][1] * da1;
        }
    }
}


void goss_launch_gemm_w4_g256_wgp(
        const int32_t * W4,
        const __half *  D_wg,
        const int32_t * A_hi,
        const int32_t * A_lo,
        const float *   D_a,
        float *         C,
        int             M,
        int             N,
        int             K,
        hipStream_t     stream) {
    if (M <= 128 || N <= 16) {
        const dim3 grid((M + 31) / 32, (N + 15) / 16);
        if ((M % 32) == 0 && (N % 16) == 0) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_w4_g256_32x16<false>), grid, dim3(64), 0, stream,
                               W4, A_hi, A_lo, D_wg, D_a, C, M, N, K);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_w4_g256_32x16<true>), grid, dim3(64), 0, stream,
                               W4, A_hi, A_lo, D_wg, D_a, C, M, N, K);
        }
        return;
    }

    const dim3 grid((M + 127) / 128, (N + 63) / 64);
    if ((M % 128) == 0 && (N % 64) == 0) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_w4_g256_1p_8x4<false>), grid, dim3(256), 0, stream,
                           W4, A_hi, A_lo, D_wg, D_a, C, M, N, K);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(gemm_w4_g256_1p_8x4<true>), grid, dim3(256), 0, stream,
                           W4, A_hi, A_lo, D_wg, D_a, C, M, N, K);
    }
}

} // namespace goss
