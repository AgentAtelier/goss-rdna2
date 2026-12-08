#include "kernels_linear.hpp"
#include "kernels_common.cuh"

namespace goss {

// =============================================================================
// Decode n=1 MMVQ for W4_G256 (group-major D_wg [K/256, M])
// 8 warps * 2 rows/warp = 16 rows/WG; each warp streams 1024 weights/iter.
// =============================================================================
__global__ __launch_bounds__(256, 4)
void mmvq_w4_g256_n1(
        const int32_t * __restrict__ W4,
        const __half * __restrict__ D_wg,
        const int32_t * __restrict__ A_hi,
        const int32_t * __restrict__ A_lo,
        const float * __restrict__ D_a,
        float * __restrict__ C,
        const int M, const int K) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0   = blockIdx.x * 16 + warp * 2;
    const int r1   = r0 + 1;
    const int K8   = K >> 3;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (int kc = 0; kc < K8; kc += 128) {
        const int4 ah = *reinterpret_cast<const int4 *>(A_hi + kc + lane * 4);
        const int4 al = *reinterpret_cast<const int4 *>(A_lo + kc + lane * 4);
        const int grp = (kc >> 5) + (lane >> 3);

        if (r0 < M) {
            const float dw0 = __half2float(D_wg[(size_t)grp * M + r0]);
            const int4 w0 = *reinterpret_cast<const int4 *>(W4 + (size_t)r0 * K8 + kc + lane * 4);
            int h0 = sdot8(w0.x, ah.x, 0);
            h0 = sdot8(w0.y, ah.y, h0);
            h0 = sdot8(w0.z, ah.z, h0);
            h0 = sdot8(w0.w, ah.w, h0);
            int l0 = sdot8(w0.x, al.x, 0);
            l0 = sdot8(w0.y, al.y, l0);
            l0 = sdot8(w0.z, al.z, l0);
            l0 = sdot8(w0.w, al.w, l0);
            sum0 = fmaf((float)((h0 << 4) + l0), dw0, sum0);
        }
        if (r1 < M) {
            const float dw1 = __half2float(D_wg[(size_t)grp * M + r1]);
            const int4 w1 = *reinterpret_cast<const int4 *>(W4 + (size_t)r1 * K8 + kc + lane * 4);
            int h1 = sdot8(w1.x, ah.x, 0);
            h1 = sdot8(w1.y, ah.y, h1);
            h1 = sdot8(w1.z, ah.z, h1);
            h1 = sdot8(w1.w, ah.w, h1);
            int l1 = sdot8(w1.x, al.x, 0);
            l1 = sdot8(w1.y, al.y, l1);
            l1 = sdot8(w1.z, al.z, l1);
            l1 = sdot8(w1.w, al.w, l1);
            sum1 = fmaf((float)((h1 << 4) + l1), dw1, sum1);
        }
    }

    sum0 = warp_reduce_sum<32>(sum0);
    sum1 = warp_reduce_sum<32>(sum1);
    if (lane == 0) {
        const float da = D_a[0];
        if (r0 < M) C[r0] = sum0 * da;
        if (r1 < M) C[r1] = sum1 * da;
    }
}

// =============================================================================
// Fused Dual Decode n=1 MMVQ for W4_G256 (ffn_gate + ffn_up sharing A8_split)
// blockIdx.y in {0, 1} selects (W4_0, D_wg_0, C_0) vs (W4_1, D_wg_1, C_1).
// =============================================================================
__global__ __launch_bounds__(256, 4)
void mmvq_w4_g256_n1_dual(
        const int32_t * __restrict__ W4_0,
        const __half * __restrict__ D_wg_0,
        float * __restrict__ C_0,
        const int32_t * __restrict__ W4_1,
        const __half * __restrict__ D_wg_1,
        float * __restrict__ C_1,
        const int32_t * __restrict__ A_hi,
        const int32_t * __restrict__ A_lo,
        const float * __restrict__ D_a,
        const int M, const int K) {
    const bool is_second = (blockIdx.y != 0);
    const int32_t * __restrict__ W4   = is_second ? W4_1   : W4_0;
    const __half * __restrict__ D_wg  = is_second ? D_wg_1 : D_wg_0;
    float * __restrict__ C            = is_second ? C_1    : C_0;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0   = blockIdx.x * 16 + warp * 2;
    const int r1   = r0 + 1;
    const int K8   = K >> 3;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (int kc = 0; kc < K8; kc += 128) {
        const int4 ah = *reinterpret_cast<const int4 *>(A_hi + kc + lane * 4);
        const int4 al = *reinterpret_cast<const int4 *>(A_lo + kc + lane * 4);
        const int grp = (kc >> 5) + (lane >> 3);

        if (r0 < M) {
            const float dw0 = __half2float(D_wg[(size_t)grp * M + r0]);
            const int4 w0 = *reinterpret_cast<const int4 *>(W4 + (size_t)r0 * K8 + kc + lane * 4);
            int h0 = sdot8(w0.x, ah.x, 0);
            h0 = sdot8(w0.y, ah.y, h0);
            h0 = sdot8(w0.z, ah.z, h0);
            h0 = sdot8(w0.w, ah.w, h0);
            int l0 = sdot8(w0.x, al.x, 0);
            l0 = sdot8(w0.y, al.y, l0);
            l0 = sdot8(w0.z, al.z, l0);
            l0 = sdot8(w0.w, al.w, l0);
            sum0 = fmaf((float)((h0 << 4) + l0), dw0, sum0);
        }
        if (r1 < M) {
            const float dw1 = __half2float(D_wg[(size_t)grp * M + r1]);
            const int4 w1 = *reinterpret_cast<const int4 *>(W4 + (size_t)r1 * K8 + kc + lane * 4);
            int h1 = sdot8(w1.x, ah.x, 0);
            h1 = sdot8(w1.y, ah.y, h1);
            h1 = sdot8(w1.z, ah.z, h1);
            h1 = sdot8(w1.w, ah.w, h1);
            int l1 = sdot8(w1.x, al.x, 0);
            l1 = sdot8(w1.y, al.y, l1);
            l1 = sdot8(w1.z, al.z, l1);
            l1 = sdot8(w1.w, al.w, l1);
            sum1 = fmaf((float)((h1 << 4) + l1), dw1, sum1);
        }
    }

    sum0 = warp_reduce_sum<32>(sum0);
    sum1 = warp_reduce_sum<32>(sum1);
    if (lane == 0) {
        const float da = D_a[0];
        if (r0 < M) C[r0] = sum0 * da;
        if (r1 < M) C[r1] = sum1 * da;
    }
}

// =============================================================================
// Fused QKV Decode n=1 MMVQ for W4_G256 (attn_q + attn_k + attn_v)
// Dispatches across (bq + bk + bv) 16-row workgroups sharing A8_split input.
// =============================================================================
__global__ __launch_bounds__(256, 4)
void mmvq_w4_g256_n1_qkv(
        const int32_t * __restrict__ W_q,
        const __half * __restrict__ D_q,
        float * __restrict__ C_q,
        const int M_q,
        const int32_t * __restrict__ W_k,
        const __half * __restrict__ D_k,
        float * __restrict__ C_k,
        const int M_k,
        const int32_t * __restrict__ W_v,
        const __half * __restrict__ D_v,
        float * __restrict__ C_v,
        const int M_v,
        const int32_t * __restrict__ A_hi,
        const int32_t * __restrict__ A_lo,
        const float * __restrict__ D_a,
        const int K) {
    const int bq = (M_q + 15) >> 4;
    const int bk = (M_k + 15) >> 4;
    const int bx = blockIdx.x;

    const int32_t * __restrict__ W4 = W_v;
    const __half * __restrict__ D_wg = D_v;
    float * __restrict__ C = C_v;
    int M_cur = M_v;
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

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (int kc = 0; kc < K8; kc += 128) {
        const int4 ah = *reinterpret_cast<const int4 *>(A_hi + kc + lane * 4);
        const int4 al = *reinterpret_cast<const int4 *>(A_lo + kc + lane * 4);
        const int grp = (kc >> 5) + (lane >> 3);

        if (r0 < M_cur) {
            const float dw0 = __half2float(D_wg[(size_t)grp * M_cur + r0]);
            const int4 w0 = *reinterpret_cast<const int4 *>(W4 + (size_t)r0 * K8 + kc + lane * 4);
            int h0 = sdot8(w0.x, ah.x, 0);
            h0 = sdot8(w0.y, ah.y, h0);
            h0 = sdot8(w0.z, ah.z, h0);
            h0 = sdot8(w0.w, ah.w, h0);
            int l0 = sdot8(w0.x, al.x, 0);
            l0 = sdot8(w0.y, al.y, l0);
            l0 = sdot8(w0.z, al.z, l0);
            l0 = sdot8(w0.w, al.w, l0);
            sum0 = fmaf((float)((h0 << 4) + l0), dw0, sum0);
        }
        if (r1 < M_cur) {
            const float dw1 = __half2float(D_wg[(size_t)grp * M_cur + r1]);
            const int4 w1 = *reinterpret_cast<const int4 *>(W4 + (size_t)r1 * K8 + kc + lane * 4);
            int h1 = sdot8(w1.x, ah.x, 0);
            h1 = sdot8(w1.y, ah.y, h1);
            h1 = sdot8(w1.z, ah.z, h1);
            h1 = sdot8(w1.w, ah.w, h1);
            int l1 = sdot8(w1.x, al.x, 0);
            l1 = sdot8(w1.y, al.y, l1);
            l1 = sdot8(w1.z, al.z, l1);
            l1 = sdot8(w1.w, al.w, l1);
            sum1 = fmaf((float)((h1 << 4) + l1), dw1, sum1);
        }
    }

    sum0 = warp_reduce_sum<32>(sum0);
    sum1 = warp_reduce_sum<32>(sum1);
    if (lane == 0) {
        const float da = D_a[0];
        if (r0 < M_cur) C[r0] = sum0 * da;
        if (r1 < M_cur) C[r1] = sum1 * da;
    }
}

// Decode n=1 MMVQ (split-K=2 per row, 4 rows/WG -> 8 warps/WG, 32 B LDS):
// Eliminates GDDR6/Infinity-Cache channel camping on K=6144 (bit-9=0 stride)
// and doubles WG count on M=1024..5120 without hurting SCR=0.
__global__ __launch_bounds__(256, 4)
void mmvq_w4_g256_n1_splitk2(
        const int32_t * __restrict__ W4,
        const __half * __restrict__ D_wg,
        const int32_t * __restrict__ A_hi,
        const int32_t * __restrict__ A_lo,
        const float * __restrict__ D_a,
        float * __restrict__ C,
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
            const float dw = __half2float(D_wg[(size_t)grp * M + row]);
            const int4 w   = *reinterpret_cast<const int4 *>(W4 + (size_t)row * K8 + kc + lane * 4);

            int h = sdot8(w.x, ah.x, 0);
            h = sdot8(w.y, ah.y, h);
            h = sdot8(w.z, ah.z, h);
            h = sdot8(w.w, ah.w, h);
            int l = sdot8(w.x, al.x, 0);
            l = sdot8(w.y, al.y, l);
            l = sdot8(w.z, al.z, l);
            l = sdot8(w.w, al.w, l);
            sum = fmaf((float)((h << 4) + l), dw, sum);
        }
    }

    sum = warp_reduce_sum<32>(sum);
    __shared__ float smem[4][2];
    if (lane == 0) smem[r_local][kw] = sum;
    lds_barrier();

    if (kw == 0 && lane == 0 && row < M) {
        C[row] = (smem[r_local][0] + smem[r_local][1]) * D_a[0];
    }
}

// Decode n=1 MMVQ for small-M (e.g. ssm_beta_alpha M=96): 1 row per WG, 8 warps split K
__global__ __launch_bounds__(256, 4)
void mmvq_w4_g256_n1_smallm(
        const int32_t * __restrict__ W4,
        const __half * __restrict__ D_wg,
        const int32_t * __restrict__ A_hi,
        const int32_t * __restrict__ A_lo,
        const float * __restrict__ D_a,
        float * __restrict__ C,
        const int M, const int K) {
    const int row  = blockIdx.x;
    if (row >= M) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K8   = K >> 3;

    float sum = 0.0f;
    for (int kc = warp * 128; kc < K8; kc += 8 * 128) {
        const int4 ah = *reinterpret_cast<const int4 *>(A_hi + kc + lane * 4);
        const int4 al = *reinterpret_cast<const int4 *>(A_lo + kc + lane * 4);
        const int grp = (kc >> 5) + (lane >> 3);
        const float dw = __half2float(D_wg[(size_t)grp * M + row]);
        const int4 w = *reinterpret_cast<const int4 *>(W4 + (size_t)row * K8 + kc + lane * 4);

        int h = sdot8(w.x, ah.x, 0);
        h = sdot8(w.y, ah.y, h);
        h = sdot8(w.z, ah.z, h);
        h = sdot8(w.w, ah.w, h);
        int l = sdot8(w.x, al.x, 0);
        l = sdot8(w.y, al.y, l);
        l = sdot8(w.z, al.z, l);
        l = sdot8(w.w, al.w, l);
        sum = fmaf((float)((h << 4) + l), dw, sum);
    }

    sum = warp_reduce_sum<32>(sum);
    __shared__ float smem[8];
    if (lane == 0) smem[warp] = sum;
    lds_barrier();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem[w];
        C[row] = tot * D_a[0];
    }
}

// Decode n=1 MMVQ for W8_ROW (output.weight [vocab_size, 5120])
__global__ __launch_bounds__(256, 4)
void mmvq_w8_row_n1(
        const int32_t * __restrict__ W8,
        const float * __restrict__ D_w,
        const int32_t * __restrict__ A8,
        const float * __restrict__ D_a,
        float * __restrict__ C,
        const int M, const int K) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0   = blockIdx.x * 16 + warp * 2;
    const int r1   = r0 + 1;
    const int K4   = K >> 2;

    int acc0 = 0;
    int acc1 = 0;

    for (int kc = 0; kc < K4; kc += 128) {
        const int4 a = *reinterpret_cast<const int4 *>(A8 + kc + lane * 4);
        if (r0 < M) {
            const int4 w0 = *reinterpret_cast<const int4 *>(W8 + (size_t)r0 * K4 + kc + lane * 4);
            acc0 = sdot4(w0.x, a.x, acc0);
            acc0 = sdot4(w0.y, a.y, acc0);
            acc0 = sdot4(w0.z, a.z, acc0);
            acc0 = sdot4(w0.w, a.w, acc0);
        }
        if (r1 < M) {
            const int4 w1 = *reinterpret_cast<const int4 *>(W8 + (size_t)r1 * K4 + kc + lane * 4);
            acc1 = sdot4(w1.x, a.x, acc1);
            acc1 = sdot4(w1.y, a.y, acc1);
            acc1 = sdot4(w1.z, a.z, acc1);
            acc1 = sdot4(w1.w, a.w, acc1);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc0 += __shfl_xor(acc0, off, 32);
        acc1 += __shfl_xor(acc1, off, 32);
    }

    if (lane == 0) {
        const float da = D_a[0];
        if (r0 < M) C[r0] = (float)acc0 * (D_w[r0] * da);
        if (r1 < M) C[r1] = (float)acc1 * (D_w[r1] * da);
    }
}

// Track 6: W8_ROW split-K=2 with 4-way K-pair phase stagger for K%2048==0
// (e.g. K=6144 attn_o / gdn_out), defeating GDDR6/MALL channel-camping.
template <bool STAGGER>
__global__ __launch_bounds__(256, 4)
void mmvq_w8_row_n1_splitk2(
        const int32_t * __restrict__ W8,
        const float * __restrict__ D_w,
        const int32_t * __restrict__ A8,
        const float * __restrict__ D_a,
        float * __restrict__ C,
        const int M, const int K) {
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int r_local = warp >> 1;
    const int kw      = warp & 1;
    const int row     = blockIdx.x * 4 + r_local;
    const int K4      = K >> 2;
    const int n_pairs = (K4 + 255) >> 8;
    const int phase   = STAGGER ? (blockIdx.x & 3) : 0;

    int acc = 0;
    if (row < M) {
        for (int p = 0; p < n_pairs; ++p) {
            int p_rot = p + phase;
            if (p_rot >= n_pairs) p_rot -= n_pairs;
            const int kc = p_rot * 256 + kw * 128;
            if (kc < K4) {
                const int4 a = *reinterpret_cast<const int4 *>(A8 + kc + lane * 4);
                const int4 w = *reinterpret_cast<const int4 *>(W8 + (size_t)row * K4 + kc + lane * 4);
                acc = sdot4(w.x, a.x, acc);
                acc = sdot4(w.y, a.y, acc);
                acc = sdot4(w.z, a.z, acc);
                acc = sdot4(w.w, a.w, acc);
            }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);

    __shared__ int smem[4][2];
    if (lane == 0) smem[r_local][kw] = acc;
    lds_barrier();

    if (kw == 0 && lane == 0 && row < M) {
        const int tot = smem[r_local][0] + smem[r_local][1];
        C[row] = (float)tot * (D_w[row] * D_a[0]);
    }
}

// =============================================================================
// Small-Batch (N = 2..8) Multi-Vector MMVQ for W4_G256 & W8_ROW
// Loads each weight word ONCE, stages A across TILE_N tokens in bank-free LDS
// (4 KiB for TILE_N=4, 8 KiB for TILE_N=8), and accumulates all N tokens in VGPRs.
// =============================================================================
template <int TILE_N>
__global__ __launch_bounds__(256, 4)
void mmvq_w4_g256_smalln(
        const int32_t * __restrict__ W4,
        const __half * __restrict__ D_wg,
        const int32_t * __restrict__ A_hi,
        const int32_t * __restrict__ A_lo,
        const float * __restrict__ D_a,
        float * __restrict__ C,
        const int M, const int N, const int K) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0   = blockIdx.x * 16 + warp * 2;
    const int r1   = r0 + 1;
    const int K8   = K >> 3;

    __shared__ int32_t lds_ah[TILE_N][4][32];
    __shared__ int32_t lds_al[TILE_N][4][32];

    float sum0[TILE_N];
    float sum1[TILE_N];
#pragma unroll
    for (int t = 0; t < TILE_N; ++t) {
        sum0[t] = 0.0f;
        sum1[t] = 0.0f;
    }

    for (int kc = 0; kc < K8; kc += 128) {

        if (warp < TILE_N) {
            int4 ah = make_int4(0, 0, 0, 0);
            int4 al = make_int4(0, 0, 0, 0);
            if (warp < N) {
                ah = *reinterpret_cast<const int4 *>(A_hi + (size_t)warp * K8 + kc + lane * 4);
                al = *reinterpret_cast<const int4 *>(A_lo + (size_t)warp * K8 + kc + lane * 4);
            }
            lds_ah[warp][0][lane] = ah.x; lds_ah[warp][1][lane] = ah.y;
            lds_ah[warp][2][lane] = ah.z; lds_ah[warp][3][lane] = ah.w;
            lds_al[warp][0][lane] = al.x; lds_al[warp][1][lane] = al.y;
            lds_al[warp][2][lane] = al.z; lds_al[warp][3][lane] = al.w;
        }
        lds_barrier();

        const int grp = (kc >> 5) + (lane >> 3);
        if (r0 < M) {
            const float dw0 = __half2float(D_wg[(size_t)grp * M + r0]);
            const int4 w0   = *reinterpret_cast<const int4 *>(W4 + (size_t)r0 * K8 + kc + lane * 4);
#pragma unroll
            for (int t = 0; t < TILE_N; ++t) {
                const int32_t ah0 = lds_ah[t][0][lane], ah1 = lds_ah[t][1][lane];
                const int32_t ah2 = lds_ah[t][2][lane], ah3 = lds_ah[t][3][lane];
                const int32_t al0 = lds_al[t][0][lane], al1 = lds_al[t][1][lane];
                const int32_t al2 = lds_al[t][2][lane], al3 = lds_al[t][3][lane];
                int h0 = sdot8(w0.x, ah0, 0);
                h0 = sdot8(w0.y, ah1, h0);
                h0 = sdot8(w0.z, ah2, h0);
                h0 = sdot8(w0.w, ah3, h0);
                int l0 = sdot8(w0.x, al0, 0);
                l0 = sdot8(w0.y, al1, l0);
                l0 = sdot8(w0.z, al2, l0);
                l0 = sdot8(w0.w, al3, l0);
                sum0[t] = fmaf((float)((h0 << 4) + l0), dw0, sum0[t]);
            }
        }
        if (r1 < M) {
            const float dw1 = __half2float(D_wg[(size_t)grp * M + r1]);
            const int4 w1   = *reinterpret_cast<const int4 *>(W4 + (size_t)r1 * K8 + kc + lane * 4);
#pragma unroll
            for (int t = 0; t < TILE_N; ++t) {
                const int32_t ah0 = lds_ah[t][0][lane], ah1 = lds_ah[t][1][lane];
                const int32_t ah2 = lds_ah[t][2][lane], ah3 = lds_ah[t][3][lane];
                const int32_t al0 = lds_al[t][0][lane], al1 = lds_al[t][1][lane];
                const int32_t al2 = lds_al[t][2][lane], al3 = lds_al[t][3][lane];
                int h1 = sdot8(w1.x, ah0, 0);
                h1 = sdot8(w1.y, ah1, h1);
                h1 = sdot8(w1.z, ah2, h1);
                h1 = sdot8(w1.w, ah3, h1);
                int l1 = sdot8(w1.x, al0, 0);
                l1 = sdot8(w1.y, al1, l1);
                l1 = sdot8(w1.z, al2, l1);
                l1 = sdot8(w1.w, al3, l1);
                sum1[t] = fmaf((float)((h1 << 4) + l1), dw1, sum1[t]);
            }
        }
        lds_barrier();
    }

#pragma unroll
    for (int t = 0; t < TILE_N; ++t) {
        sum0[t] = warp_reduce_sum<32>(sum0[t]);
        sum1[t] = warp_reduce_sum<32>(sum1[t]);
        if (lane == 0 && t < N) {
            const float da = D_a[t];
            if (r0 < M) C[(size_t)t * M + r0] = sum0[t] * da;
            if (r1 < M) C[(size_t)t * M + r1] = sum1[t] * da;
        }
    }
}

template <int TILE_N>
__global__ __launch_bounds__(256, 4)
void mmvq_w4_g256_smalln_smallm(
        const int32_t * __restrict__ W4,
        const __half * __restrict__ D_wg,
        const int32_t * __restrict__ A_hi,
        const int32_t * __restrict__ A_lo,
        const float * __restrict__ D_a,
        float * __restrict__ C,
        const int M, const int N, const int K) {
    const int row  = blockIdx.x;
    if (row >= M) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K8   = K >> 3;

    float sum[TILE_N];
#pragma unroll
    for (int t = 0; t < TILE_N; ++t) sum[t] = 0.0f;

    for (int kc = warp * 128; kc < K8; kc += 8 * 128) {
        const int grp  = (kc >> 5) + (lane >> 3);
        const float dw = __half2float(D_wg[(size_t)grp * M + row]);
        const int4 w   = *reinterpret_cast<const int4 *>(W4 + (size_t)row * K8 + kc + lane * 4);
#pragma unroll
        for (int t = 0; t < TILE_N; ++t) {
            if (t < N) {
                const int4 ah = *reinterpret_cast<const int4 *>(A_hi + (size_t)t * K8 + kc + lane * 4);
                const int4 al = *reinterpret_cast<const int4 *>(A_lo + (size_t)t * K8 + kc + lane * 4);
                int h = sdot8(w.x, ah.x, 0);
                h = sdot8(w.y, ah.y, h);
                h = sdot8(w.z, ah.z, h);
                h = sdot8(w.w, ah.w, h);
                int l = sdot8(w.x, al.x, 0);
                l = sdot8(w.y, al.y, l);
                l = sdot8(w.z, al.z, l);
                l = sdot8(w.w, al.w, l);
                sum[t] = fmaf((float)((h << 4) + l), dw, sum[t]);
            }
        }
    }

    __shared__ float smem[8][TILE_N];
#pragma unroll
    for (int t = 0; t < TILE_N; ++t) {
        sum[t] = warp_reduce_sum<32>(sum[t]);
        if (lane == 0) smem[warp][t] = sum[t];
    }
    lds_barrier();

    if (tid < N) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += smem[w][tid];
        C[(size_t)tid * M + row] = tot * D_a[tid];
    }
}

template <int TILE_N>
__global__ __launch_bounds__(256, 4)
void mmvq_w4_g256_smalln_dual(
        const int32_t * __restrict__ W4_0,
        const __half * __restrict__ D_wg_0,
        float * __restrict__ C_0,
        const int32_t * __restrict__ W4_1,
        const __half * __restrict__ D_wg_1,
        float * __restrict__ C_1,
        const int32_t * __restrict__ A_hi,
        const int32_t * __restrict__ A_lo,
        const float * __restrict__ D_a,
        const int M, const int N, const int K) {
    const bool is_second = (blockIdx.y != 0);
    const int32_t * __restrict__ W4   = is_second ? W4_1   : W4_0;
    const __half * __restrict__ D_wg  = is_second ? D_wg_1 : D_wg_0;
    float * __restrict__ C            = is_second ? C_1    : C_0;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0   = blockIdx.x * 16 + warp * 2;
    const int r1   = r0 + 1;
    const int K8   = K >> 3;

    __shared__ int32_t lds_ah[TILE_N][4][32];
    __shared__ int32_t lds_al[TILE_N][4][32];

    float sum0[TILE_N];
    float sum1[TILE_N];
#pragma unroll
    for (int t = 0; t < TILE_N; ++t) {
        sum0[t] = 0.0f;
        sum1[t] = 0.0f;
    }

    for (int kc = 0; kc < K8; kc += 128) {

        if (warp < TILE_N) {
            int4 ah = make_int4(0, 0, 0, 0);
            int4 al = make_int4(0, 0, 0, 0);
            if (warp < N) {
                ah = *reinterpret_cast<const int4 *>(A_hi + (size_t)warp * K8 + kc + lane * 4);
                al = *reinterpret_cast<const int4 *>(A_lo + (size_t)warp * K8 + kc + lane * 4);
            }
            lds_ah[warp][0][lane] = ah.x; lds_ah[warp][1][lane] = ah.y;
            lds_ah[warp][2][lane] = ah.z; lds_ah[warp][3][lane] = ah.w;
            lds_al[warp][0][lane] = al.x; lds_al[warp][1][lane] = al.y;
            lds_al[warp][2][lane] = al.z; lds_al[warp][3][lane] = al.w;
        }
        lds_barrier();

        const int grp = (kc >> 5) + (lane >> 3);
        if (r0 < M) {
            const float dw0 = __half2float(D_wg[(size_t)grp * M + r0]);
            const int4 w0   = *reinterpret_cast<const int4 *>(W4 + (size_t)r0 * K8 + kc + lane * 4);
#pragma unroll
            for (int t = 0; t < TILE_N; ++t) {
                const int32_t ah0 = lds_ah[t][0][lane], ah1 = lds_ah[t][1][lane];
                const int32_t ah2 = lds_ah[t][2][lane], ah3 = lds_ah[t][3][lane];
                const int32_t al0 = lds_al[t][0][lane], al1 = lds_al[t][1][lane];
                const int32_t al2 = lds_al[t][2][lane], al3 = lds_al[t][3][lane];
                int h0 = sdot8(w0.x, ah0, 0);
                h0 = sdot8(w0.y, ah1, h0);
                h0 = sdot8(w0.z, ah2, h0);
                h0 = sdot8(w0.w, ah3, h0);
                int l0 = sdot8(w0.x, al0, 0);
                l0 = sdot8(w0.y, al1, l0);
                l0 = sdot8(w0.z, al2, l0);
                l0 = sdot8(w0.w, al3, l0);
                sum0[t] = fmaf((float)((h0 << 4) + l0), dw0, sum0[t]);
            }
        }
        if (r1 < M) {
            const float dw1 = __half2float(D_wg[(size_t)grp * M + r1]);
            const int4 w1   = *reinterpret_cast<const int4 *>(W4 + (size_t)r1 * K8 + kc + lane * 4);
#pragma unroll
            for (int t = 0; t < TILE_N; ++t) {
                const int32_t ah0 = lds_ah[t][0][lane], ah1 = lds_ah[t][1][lane];
                const int32_t ah2 = lds_ah[t][2][lane], ah3 = lds_ah[t][3][lane];
                const int32_t al0 = lds_al[t][0][lane], al1 = lds_al[t][1][lane];
                const int32_t al2 = lds_al[t][2][lane], al3 = lds_al[t][3][lane];
                int h1 = sdot8(w1.x, ah0, 0);
                h1 = sdot8(w1.y, ah1, h1);
                h1 = sdot8(w1.z, ah2, h1);
                h1 = sdot8(w1.w, ah3, h1);
                int l1 = sdot8(w1.x, al0, 0);
                l1 = sdot8(w1.y, al1, l1);
                l1 = sdot8(w1.z, al2, l1);
                l1 = sdot8(w1.w, al3, l1);
                sum1[t] = fmaf((float)((h1 << 4) + l1), dw1, sum1[t]);
            }
        }
        lds_barrier();
    }

#pragma unroll
    for (int t = 0; t < TILE_N; ++t) {
        sum0[t] = warp_reduce_sum<32>(sum0[t]);
        sum1[t] = warp_reduce_sum<32>(sum1[t]);
        if (lane == 0 && t < N) {
            const float da = D_a[t];
            if (r0 < M) C[(size_t)t * M + r0] = sum0[t] * da;
            if (r1 < M) C[(size_t)t * M + r1] = sum1[t] * da;
        }
    }
}

template <int TILE_N>
__global__ __launch_bounds__(256, 4)
void mmvq_w4_g256_smalln_qkv(
        const int32_t * __restrict__ W_q,
        const __half * __restrict__ D_q,
        float * __restrict__ C_q,
        const int M_q,
        const int32_t * __restrict__ W_k,
        const __half * __restrict__ D_k,
        float * __restrict__ C_k,
        const int M_k,
        const int32_t * __restrict__ W_v,
        const __half * __restrict__ D_v,
        float * __restrict__ C_v,
        const int M_v,
        const int32_t * __restrict__ A_hi,
        const int32_t * __restrict__ A_lo,
        const float * __restrict__ D_a,
        const int N, const int K) {
    const int bq = (M_q + 15) >> 4;
    const int bk = (M_k + 15) >> 4;
    const int bx = blockIdx.x;

    const int32_t * __restrict__ W4   = W_v;
    const __half * __restrict__ D_wg  = D_v;
    float * __restrict__ C            = C_v;
    int M_cur = M_v;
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

    __shared__ int32_t lds_ah[TILE_N][4][32];
    __shared__ int32_t lds_al[TILE_N][4][32];

    float sum0[TILE_N];
    float sum1[TILE_N];
#pragma unroll
    for (int t = 0; t < TILE_N; ++t) {
        sum0[t] = 0.0f;
        sum1[t] = 0.0f;
    }

    for (int kc = 0; kc < K8; kc += 128) {

        if (warp < TILE_N) {
            int4 ah = make_int4(0, 0, 0, 0);
            int4 al = make_int4(0, 0, 0, 0);
            if (warp < N) {
                ah = *reinterpret_cast<const int4 *>(A_hi + (size_t)warp * K8 + kc + lane * 4);
                al = *reinterpret_cast<const int4 *>(A_lo + (size_t)warp * K8 + kc + lane * 4);
            }
            lds_ah[warp][0][lane] = ah.x; lds_ah[warp][1][lane] = ah.y;
            lds_ah[warp][2][lane] = ah.z; lds_ah[warp][3][lane] = ah.w;
            lds_al[warp][0][lane] = al.x; lds_al[warp][1][lane] = al.y;
            lds_al[warp][2][lane] = al.z; lds_al[warp][3][lane] = al.w;
        }
        lds_barrier();

        const int grp = (kc >> 5) + (lane >> 3);
        if (r0 < M_cur) {
            const float dw0 = __half2float(D_wg[(size_t)grp * M_cur + r0]);
            const int4 w0   = *reinterpret_cast<const int4 *>(W4 + (size_t)r0 * K8 + kc + lane * 4);
#pragma unroll
            for (int t = 0; t < TILE_N; ++t) {
                const int32_t ah0 = lds_ah[t][0][lane], ah1 = lds_ah[t][1][lane];
                const int32_t ah2 = lds_ah[t][2][lane], ah3 = lds_ah[t][3][lane];
                const int32_t al0 = lds_al[t][0][lane], al1 = lds_al[t][1][lane];
                const int32_t al2 = lds_al[t][2][lane], al3 = lds_al[t][3][lane];
                int h0 = sdot8(w0.x, ah0, 0);
                h0 = sdot8(w0.y, ah1, h0);
                h0 = sdot8(w0.z, ah2, h0);
                h0 = sdot8(w0.w, ah3, h0);
                int l0 = sdot8(w0.x, al0, 0);
                l0 = sdot8(w0.y, al1, l0);
                l0 = sdot8(w0.z, al2, l0);
                l0 = sdot8(w0.w, al3, l0);
                sum0[t] = fmaf((float)((h0 << 4) + l0), dw0, sum0[t]);
            }
        }
        if (r1 < M_cur) {
            const float dw1 = __half2float(D_wg[(size_t)grp * M_cur + r1]);
            const int4 w1   = *reinterpret_cast<const int4 *>(W4 + (size_t)r1 * K8 + kc + lane * 4);
#pragma unroll
            for (int t = 0; t < TILE_N; ++t) {
                const int32_t ah0 = lds_ah[t][0][lane], ah1 = lds_ah[t][1][lane];
                const int32_t ah2 = lds_ah[t][2][lane], ah3 = lds_ah[t][3][lane];
                const int32_t al0 = lds_al[t][0][lane], al1 = lds_al[t][1][lane];
                const int32_t al2 = lds_al[t][2][lane], al3 = lds_al[t][3][lane];
                int h1 = sdot8(w1.x, ah0, 0);
                h1 = sdot8(w1.y, ah1, h1);
                h1 = sdot8(w1.z, ah2, h1);
                h1 = sdot8(w1.w, ah3, h1);
                int l1 = sdot8(w1.x, al0, 0);
                l1 = sdot8(w1.y, al1, l1);
                l1 = sdot8(w1.z, al2, l1);
                l1 = sdot8(w1.w, al3, l1);
                sum1[t] = fmaf((float)((h1 << 4) + l1), dw1, sum1[t]);
            }
        }
        lds_barrier();
    }

#pragma unroll
    for (int t = 0; t < TILE_N; ++t) {
        sum0[t] = warp_reduce_sum<32>(sum0[t]);
        sum1[t] = warp_reduce_sum<32>(sum1[t]);
        if (lane == 0 && t < N) {
            const float da = D_a[t];
            if (r0 < M_cur) C[(size_t)t * M_cur + r0] = sum0[t] * da;
            if (r1 < M_cur) C[(size_t)t * M_cur + r1] = sum1[t] * da;
        }
    }
}

template <int TILE_N>
__global__ __launch_bounds__(256, 4)
void mmvq_w8_row_smalln(
        const int32_t * __restrict__ W8,
        const float * __restrict__ D_w,
        const int32_t * __restrict__ A8,
        const float * __restrict__ D_a,
        float * __restrict__ C,
        const int M, const int N, const int K) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0   = blockIdx.x * 16 + warp * 2;
    const int r1   = r0 + 1;
    const int K4   = K >> 2;

    __shared__ int32_t lds_a[TILE_N][4][32];

    int acc0[TILE_N];
    int acc1[TILE_N];
#pragma unroll
    for (int t = 0; t < TILE_N; ++t) {
        acc0[t] = 0;
        acc1[t] = 0;
    }

    for (int kc = 0; kc < K4; kc += 128) {

        if (warp < TILE_N) {
            int4 a = make_int4(0, 0, 0, 0);
            if (warp < N) {
                a = *reinterpret_cast<const int4 *>(A8 + (size_t)warp * K4 + kc + lane * 4);
            }
            lds_a[warp][0][lane] = a.x; lds_a[warp][1][lane] = a.y;
            lds_a[warp][2][lane] = a.z; lds_a[warp][3][lane] = a.w;
        }
        lds_barrier();

        if (r0 < M) {
            const int4 w0 = *reinterpret_cast<const int4 *>(W8 + (size_t)r0 * K4 + kc + lane * 4);
#pragma unroll
            for (int t = 0; t < TILE_N; ++t) {
                acc0[t] = sdot4(w0.x, lds_a[t][0][lane], acc0[t]);
                acc0[t] = sdot4(w0.y, lds_a[t][1][lane], acc0[t]);
                acc0[t] = sdot4(w0.z, lds_a[t][2][lane], acc0[t]);
                acc0[t] = sdot4(w0.w, lds_a[t][3][lane], acc0[t]);
            }
        }
        if (r1 < M) {
            const int4 w1 = *reinterpret_cast<const int4 *>(W8 + (size_t)r1 * K4 + kc + lane * 4);
#pragma unroll
            for (int t = 0; t < TILE_N; ++t) {
                acc1[t] = sdot4(w1.x, lds_a[t][0][lane], acc1[t]);
                acc1[t] = sdot4(w1.y, lds_a[t][1][lane], acc1[t]);
                acc1[t] = sdot4(w1.z, lds_a[t][2][lane], acc1[t]);
                acc1[t] = sdot4(w1.w, lds_a[t][3][lane], acc1[t]);
            }
        }
        lds_barrier();
    }

    const float dw0 = (r0 < M) ? D_w[r0] : 0.0f;
    const float dw1 = (r1 < M) ? D_w[r1] : 0.0f;

#pragma unroll
    for (int t = 0; t < TILE_N; ++t) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc0[t] += __shfl_xor(acc0[t], off, 32);
            acc1[t] += __shfl_xor(acc1[t], off, 32);
        }
        if (lane == 0 && t < N) {
            const float da = D_a[t];
            if (r0 < M) C[(size_t)t * M + r0] = (float)acc0[t] * (dw0 * da);
            if (r1 < M) C[(size_t)t * M + r1] = (float)acc1[t] * (dw1 * da);
        }
    }
}

template <int TILE_N, bool STAGGER>
__global__ __launch_bounds__(256, 4)
void mmvq_w8_row_smalln_splitk2(
        const int32_t * __restrict__ W8,
        const float * __restrict__ D_w,
        const int32_t * __restrict__ A8,
        const float * __restrict__ D_a,
        float * __restrict__ C,
        const int M, const int N, const int K) {
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int r_local = warp >> 1;
    const int kw      = warp & 1;
    const int row     = blockIdx.x * 4 + r_local;
    const int K4      = K >> 2;
    const int n_pairs = (K4 + 255) >> 8;
    const int phase   = STAGGER ? (blockIdx.x & 3) : 0;

    __shared__ int32_t lds_a[2][TILE_N][4][32];
    int acc[TILE_N];
#pragma unroll
    for (int t = 0; t < TILE_N; ++t) acc[t] = 0;

    for (int p = 0; p < n_pairs; ++p) {
        int p_rot = p + phase;
        if (p_rot >= n_pairs) p_rot -= n_pairs;
        const int kc_pair = p_rot * 256;

        if (warp < TILE_N) {
            int4 a0 = make_int4(0, 0, 0, 0);
            int4 a1 = make_int4(0, 0, 0, 0);
            if (warp < N) {
                if (kc_pair < K4)
                    a0 = *reinterpret_cast<const int4 *>(A8 + (size_t)warp * K4 + kc_pair + lane * 4);
                if (kc_pair + 128 < K4)
                    a1 = *reinterpret_cast<const int4 *>(A8 + (size_t)warp * K4 + kc_pair + 128 + lane * 4);
            }
            lds_a[0][warp][0][lane] = a0.x; lds_a[0][warp][1][lane] = a0.y;
            lds_a[0][warp][2][lane] = a0.z; lds_a[0][warp][3][lane] = a0.w;
            lds_a[1][warp][0][lane] = a1.x; lds_a[1][warp][1][lane] = a1.y;
            lds_a[1][warp][2][lane] = a1.z; lds_a[1][warp][3][lane] = a1.w;
        }
        lds_barrier();

        const int kc = kc_pair + kw * 128;
        if (row < M && kc < K4) {
            const int4 w = *reinterpret_cast<const int4 *>(W8 + (size_t)row * K4 + kc + lane * 4);
#pragma unroll
            for (int t = 0; t < TILE_N; ++t) {
                acc[t] = sdot4(w.x, lds_a[kw][t][0][lane], acc[t]);
                acc[t] = sdot4(w.y, lds_a[kw][t][1][lane], acc[t]);
                acc[t] = sdot4(w.z, lds_a[kw][t][2][lane], acc[t]);
                acc[t] = sdot4(w.w, lds_a[kw][t][3][lane], acc[t]);
            }
        }
        lds_barrier();
    }

    __shared__ int smem[4][2][TILE_N];
#pragma unroll
    for (int t = 0; t < TILE_N; ++t) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[t] += __shfl_xor(acc[t], off, 32);
        if (lane == 0) smem[r_local][kw][t] = acc[t];
    }
    lds_barrier();

    if (kw == 0 && lane == 0 && row < M) {
        const float dw = D_w[row];
#pragma unroll
        for (int t = 0; t < TILE_N; ++t) {
            if (t < N) {
                const int tot = smem[r_local][0][t] + smem[r_local][1][t];
                C[(size_t)t * M + row] = (float)tot * (dw * D_a[t]);
            }
        }
    }
}

template <int TILE_N>
__global__ __launch_bounds__(256, 4)
void mmvq_w4_g256_smalln_splitk2(
        const int32_t * __restrict__ W4,
        const __half * __restrict__ D_wg,
        const int32_t * __restrict__ A_hi,
        const int32_t * __restrict__ A_lo,
        const float * __restrict__ D_a,
        float * __restrict__ C,
        const int M, const int N, const int K) {
    const int tid     = threadIdx.x;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int r_local = warp >> 1; // 0..3
    const int kw      = warp & 1;  // 0 or 1
    const int row     = blockIdx.x * 4 + r_local;
    const int K8      = K >> 3;

    __shared__ int32_t lds_ah[2][TILE_N][4][32];
    __shared__ int32_t lds_al[2][TILE_N][4][32];

    float sum[TILE_N];
#pragma unroll
    for (int t = 0; t < TILE_N; ++t) sum[t] = 0.0f;

    for (int kc_pair = 0; kc_pair < K8; kc_pair += 256) {
        if (warp < TILE_N) {
            int4 ah0 = make_int4(0, 0, 0, 0), al0 = make_int4(0, 0, 0, 0);
            int4 ah1 = make_int4(0, 0, 0, 0), al1 = make_int4(0, 0, 0, 0);
            if (warp < N) {
                ah0 = *reinterpret_cast<const int4 *>(A_hi + (size_t)warp * K8 + kc_pair + lane * 4);
                al0 = *reinterpret_cast<const int4 *>(A_lo + (size_t)warp * K8 + kc_pair + lane * 4);
                if (kc_pair + 128 < K8) {
                    ah1 = *reinterpret_cast<const int4 *>(A_hi + (size_t)warp * K8 + kc_pair + 128 + lane * 4);
                    al1 = *reinterpret_cast<const int4 *>(A_lo + (size_t)warp * K8 + kc_pair + 128 + lane * 4);
                }
            }
            lds_ah[0][warp][0][lane] = ah0.x; lds_ah[0][warp][1][lane] = ah0.y;
            lds_ah[0][warp][2][lane] = ah0.z; lds_ah[0][warp][3][lane] = ah0.w;
            lds_al[0][warp][0][lane] = al0.x; lds_al[0][warp][1][lane] = al0.y;
            lds_al[0][warp][2][lane] = al0.z; lds_al[0][warp][3][lane] = al0.w;
            lds_ah[1][warp][0][lane] = ah1.x; lds_ah[1][warp][1][lane] = ah1.y;
            lds_ah[1][warp][2][lane] = ah1.z; lds_ah[1][warp][3][lane] = ah1.w;
            lds_al[1][warp][0][lane] = al1.x; lds_al[1][warp][1][lane] = al1.y;
            lds_al[1][warp][2][lane] = al1.z; lds_al[1][warp][3][lane] = al1.w;
        }
        lds_barrier();

        const int kc = kc_pair + kw * 128;
        if (row < M && kc < K8) {
            const int grp  = (kc >> 5) + (lane >> 3);
            const float dw = __half2float(D_wg[(size_t)grp * M + row]);
            const int4 w   = *reinterpret_cast<const int4 *>(W4 + (size_t)row * K8 + kc + lane * 4);
#pragma unroll
            for (int t = 0; t < TILE_N; ++t) {
                const int32_t ah0 = lds_ah[kw][t][0][lane], ah1 = lds_ah[kw][t][1][lane];
                const int32_t ah2 = lds_ah[kw][t][2][lane], ah3 = lds_ah[kw][t][3][lane];
                const int32_t al0 = lds_al[kw][t][0][lane], al1 = lds_al[kw][t][1][lane];
                const int32_t al2 = lds_al[kw][t][2][lane], al3 = lds_al[kw][t][3][lane];
                int h = sdot8(w.x, ah0, 0);
                h = sdot8(w.y, ah1, h);
                h = sdot8(w.z, ah2, h);
                h = sdot8(w.w, ah3, h);
                int l = sdot8(w.x, al0, 0);
                l = sdot8(w.y, al1, l);
                l = sdot8(w.z, al2, l);
                l = sdot8(w.w, al3, l);
                sum[t] = fmaf((float)((h << 4) + l), dw, sum[t]);
            }
        }
        lds_barrier();
    }

    __shared__ float smem[4][2][TILE_N];
#pragma unroll
    for (int t = 0; t < TILE_N; ++t) {
        sum[t] = warp_reduce_sum<32>(sum[t]);
        if (lane == 0) smem[r_local][kw][t] = sum[t];
    }
    lds_barrier();

    if (kw == 0 && lane == 0 && row < M) {
#pragma unroll
        for (int t = 0; t < TILE_N; ++t) {
            if (t < N) {
                C[(size_t)t * M + row] = (smem[r_local][0][t] + smem[r_local][1][t]) * D_a[t];
            }
        }
    }
}

void goss_launch_linear_w4_g256(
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
    if (N <= 0 || M <= 0) return;
    if (N == 1) {
        if (M <= 256) {
            hipLaunchKernelGGL(mmvq_w4_g256_n1_smallm, dim3(M), dim3(256), 0, stream,
                               W4, D_wg, A_hi, A_lo, D_a, C, M, K);
        } else if (((K % 2048) == 0) || (M <= 2048 && (K % 1024) == 0)) {
            hipLaunchKernelGGL(mmvq_w4_g256_n1_splitk2, dim3((M + 3) / 4), dim3(256), 0, stream,
                               W4, D_wg, A_hi, A_lo, D_a, C, M, K);
        } else {
            hipLaunchKernelGGL(mmvq_w4_g256_n1, dim3((M + 15) / 16), dim3(256), 0, stream,
                               W4, D_wg, A_hi, A_lo, D_a, C, M, K);
        }
        return;
    }

    if (N <= 8) {
        if (M <= 256) {
            if (N <= 4) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(mmvq_w4_g256_smalln_smallm<4>), dim3(M), dim3(256), 0, stream,
                                   W4, D_wg, A_hi, A_lo, D_a, C, M, N, K);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(mmvq_w4_g256_smalln_smallm<8>), dim3(M), dim3(256), 0, stream,
                                   W4, D_wg, A_hi, A_lo, D_a, C, M, N, K);
            }
        } else if (((K % 2048) == 0) || (M <= 2048 && (K % 1024) == 0)) {
            if (N <= 4) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(mmvq_w4_g256_smalln_splitk2<4>), dim3((M + 3) / 4), dim3(256), 0, stream,
                                   W4, D_wg, A_hi, A_lo, D_a, C, M, N, K);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(mmvq_w4_g256_smalln_splitk2<8>), dim3((M + 3) / 4), dim3(256), 0, stream,
                                   W4, D_wg, A_hi, A_lo, D_a, C, M, N, K);
            }
        } else {
            if (N <= 4) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(mmvq_w4_g256_smalln<4>), dim3((M + 15) / 16), dim3(256), 0, stream,
                                   W4, D_wg, A_hi, A_lo, D_a, C, M, N, K);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(mmvq_w4_g256_smalln<8>), dim3((M + 15) / 16), dim3(256), 0, stream,
                                   W4, D_wg, A_hi, A_lo, D_a, C, M, N, K);
            }
        }
        return;
    }

    goss_launch_gemm_w4_g256_wgp(W4, D_wg, A_hi, A_lo, D_a, C, M, N, K, stream);
}

void goss_launch_lm_head_n(
        GossTier        tier,
        const void *    W,
        const void *    D_w,
        const int32_t * A0,
        const int32_t * A1,
        const float *   D_a,
        float *         C,
        int             M,
        int             N,
        int             K,
        hipStream_t     stream) {
    if (M <= 0 || N <= 0) return;
    if (N == 1) {
        if (tier == GossTier::W8_ROW) {
            if ((K % 2048) == 0 && K >= 2048) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(mmvq_w8_row_n1_splitk2<true>), dim3((M + 3) / 4), dim3(256), 0, stream,
                                   static_cast<const int32_t *>(W),
                                   static_cast<const float *>(D_w),
                                   A0, D_a, C, M, K);
            } else {
                hipLaunchKernelGGL(mmvq_w8_row_n1, dim3((M + 15) / 16), dim3(256), 0, stream,
                                   static_cast<const int32_t *>(W),
                                   static_cast<const float *>(D_w),
                                   A0, D_a, C, M, K);
            }
        } else {
            hipLaunchKernelGGL(mmvq_w4_g256_n1, dim3((M + 15) / 16), dim3(256), 0, stream,
                               static_cast<const int32_t *>(W),
                               static_cast<const __half *>(D_w),
                               A0, A1, D_a, C, M, K);
        }
        return;
    }

    if (tier == GossTier::W8_ROW) {
        if ((K % 2048) == 0 && K >= 2048) {
            if (N <= 4) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(mmvq_w8_row_smalln_splitk2<4, true>), dim3((M + 3) / 4), dim3(256), 0, stream,
                                   static_cast<const int32_t *>(W),
                                   static_cast<const float *>(D_w),
                                   A0, D_a, C, M, N, K);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(mmvq_w8_row_smalln_splitk2<8, true>), dim3((M + 3) / 4), dim3(256), 0, stream,
                                   static_cast<const int32_t *>(W),
                                   static_cast<const float *>(D_w),
                                   A0, D_a, C, M, N, K);
            }
        } else if (N <= 4) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(mmvq_w8_row_smalln<4>), dim3((M + 15) / 16), dim3(256), 0, stream,
                               static_cast<const int32_t *>(W),
                               static_cast<const float *>(D_w),
                               A0, D_a, C, M, N, K);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(mmvq_w8_row_smalln<8>), dim3((M + 15) / 16), dim3(256), 0, stream,
                               static_cast<const int32_t *>(W),
                               static_cast<const float *>(D_w),
                               A0, D_a, C, M, N, K);
        }
    } else {
        if (N <= 4) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(mmvq_w4_g256_smalln<4>), dim3((M + 15) / 16), dim3(256), 0, stream,
                               static_cast<const int32_t *>(W),
                               static_cast<const __half *>(D_w),
                               A0, A1, D_a, C, M, N, K);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(mmvq_w4_g256_smalln<8>), dim3((M + 15) / 16), dim3(256), 0, stream,
                               static_cast<const int32_t *>(W),
                               static_cast<const __half *>(D_w),
                               A0, A1, D_a, C, M, N, K);
        }
    }
}

void goss_launch_lm_head(
        GossTier        tier,
        const void *    W,
        const void *    D_w,
        const int32_t * A0,
        const int32_t * A1,
        const float *   D_a,
        float *         C,
        int             M,
        int             K,
        hipStream_t     stream) {
    goss_launch_lm_head_n(tier, W, D_w, A0, A1, D_a, C, M, 1, K, stream);
}

void goss_launch_linear_w4_g256_dual_n1(
        const int32_t * W4_0,
        const __half *  D_wg_0,
        float *         C_0,
        const int32_t * W4_1,
        const __half *  D_wg_1,
        float *         C_1,
        const int32_t * A_hi,
        const int32_t * A_lo,
        const float *   D_a,
        int             M,
        int             K,
        hipStream_t     stream) {
    if (M <= 0) return;
    hipLaunchKernelGGL(mmvq_w4_g256_n1_dual, dim3((M + 15) / 16, 2), dim3(256), 0, stream,
                       W4_0, D_wg_0, C_0, W4_1, D_wg_1, C_1, A_hi, A_lo, D_a, M, K);
}

void goss_launch_linear_w4_g256_qkv_n1(
        const int32_t * W_q,
        const __half *  D_q,
        float *         C_q,
        int             M_q,
        const int32_t * W_k,
        const __half *  D_k,
        float *         C_k,
        int             M_k,
        const int32_t * W_v,
        const __half *  D_v,
        float *         C_v,
        int             M_v,
        const int32_t * A_hi,
        const int32_t * A_lo,
        const float *   D_a,
        int             K,
        hipStream_t     stream) {
    const int bq = (M_q + 15) / 16;
    const int bk = (M_k + 15) / 16;
    const int bv = (M_v + 15) / 16;
    const int total_b = bq + bk + bv;
    if (total_b <= 0) return;
    hipLaunchKernelGGL(mmvq_w4_g256_n1_qkv, dim3(total_b), dim3(256), 0, stream,
                       W_q, D_q, C_q, M_q, W_k, D_k, C_k, M_k, W_v, D_v, C_v, M_v,
                       A_hi, A_lo, D_a, K);
}

void goss_launch_linear_w4_g256_dual_smalln(
        const int32_t * W4_0,
        const __half *  D_wg_0,
        float *         C_0,
        const int32_t * W4_1,
        const __half *  D_wg_1,
        float *         C_1,
        const int32_t * A_hi,
        const int32_t * A_lo,
        const float *   D_a,
        int             M,
        int             N,
        int             K,
        hipStream_t     stream) {
    if (M <= 0 || N <= 0) return;
    if (N == 1) {
        goss_launch_linear_w4_g256_dual_n1(W4_0, D_wg_0, C_0, W4_1, D_wg_1, C_1, A_hi, A_lo, D_a, M, K, stream);
        return;
    }
    if (N <= 4) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(mmvq_w4_g256_smalln_dual<4>), dim3((M + 15) / 16, 2), dim3(256), 0, stream,
                           W4_0, D_wg_0, C_0, W4_1, D_wg_1, C_1, A_hi, A_lo, D_a, M, N, K);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(mmvq_w4_g256_smalln_dual<8>), dim3((M + 15) / 16, 2), dim3(256), 0, stream,
                           W4_0, D_wg_0, C_0, W4_1, D_wg_1, C_1, A_hi, A_lo, D_a, M, N, K);
    }
}

void goss_launch_linear_w4_g256_qkv_smalln(
        const int32_t * W_q,
        const __half *  D_q,
        float *         C_q,
        int             M_q,
        const int32_t * W_k,
        const __half *  D_k,
        float *         C_k,
        int             M_k,
        const int32_t * W_v,
        const __half *  D_v,
        float *         C_v,
        int             M_v,
        const int32_t * A_hi,
        const int32_t * A_lo,
        const float *   D_a,
        int             N,
        int             K,
        hipStream_t     stream) {
    if (N <= 0) return;
    if (N == 1) {
        goss_launch_linear_w4_g256_qkv_n1(W_q, D_q, C_q, M_q, W_k, D_k, C_k, M_k, W_v, D_v, C_v, M_v,
                                          A_hi, A_lo, D_a, K, stream);
        return;
    }
    const int bq = (M_q + 15) / 16;
    const int bk = (M_k + 15) / 16;
    const int bv = (M_v + 15) / 16;
    const int total_b = bq + bk + bv;
    if (total_b <= 0) return;
    if (N <= 4) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(mmvq_w4_g256_smalln_qkv<4>), dim3(total_b), dim3(256), 0, stream,
                           W_q, D_q, C_q, M_q, W_k, D_k, C_k, M_k, W_v, D_v, C_v, M_v,
                           A_hi, A_lo, D_a, N, K);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(mmvq_w4_g256_smalln_qkv<8>), dim3(total_b), dim3(256), 0, stream,
                           W_q, D_q, C_q, M_q, W_k, D_k, C_k, M_k, W_v, D_v, C_v, M_v,
                           A_hi, A_lo, D_a, N, K);
    }
}

} // namespace goss
