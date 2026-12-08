// SPDX-License-Identifier: MIT
// kernels_paged_kv.hip — Path B1 GDN-shadowed Mean-Key sparse paged Q8Q8 KV kernels (gfx1030)
// All 6 kernels target SCR=0, VSpill=0, SSpill=0 under mooss/build_and_audit.py.

#include "kernels_paged_kv.hpp"
#include "kernels_common.cuh"

namespace goss {
namespace {

// =============================================================================
// 1. Paged Q8Q8 KV RMSNorm + Partial NeoX RoPE (n_rot=64, theta=1e7) + Store
//    Grid: dim3(n, n_kv_heads), Block: 256
// =============================================================================
__global__ __launch_bounds__(256)
void gqa_kv_norm_rope_store_paged_q8q8_kernel(
        const float * __restrict__    d_k_proj,
        const float * __restrict__    d_v_proj,
        const float * __restrict__    k_norm_w,
        GossKvPageQ8Q8 * __restrict__ pool_pages,
        const int32_t * __restrict__  write_slots,
        const int                     n_kv_heads,
        const int                     head_dim,
        const int                     pool_pages_per_head,
        const int                     pos_start,
        const int                     p_write_lo,
        const int                     write_slots_stride) {
    const int t    = blockIdx.x;
    const int hkv  = blockIdx.y;
    const int d    = threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;

    const float x = d_k_proj[((size_t)t * n_kv_heads + hkv) * head_dim + d];
    const float g = k_norm_w[d];

    float sum2 = warp_reduce_sum<32>(x * x);
    __shared__ float s_red[8];
    __shared__ float s_k[256];
    if (lane == 0) s_red[warp] = sum2;
    lds_barrier();

    float tot2 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot2 += s_red[w];
    const float inv_rms = rsqrtf(tot2 * (1.0f / (float)head_dim) + 1e-6f);
    s_k[d] = x * inv_rms * g;
    lds_barrier();

    const int pos_i = pos_start + t;
    if (d < 32) {
        const float pos   = (float)pos_i;
        const float theta = pos * powf(10000000.0f, -2.0f * (float)d / 64.0f);
        float s, c;
        sincosf(theta, &s, &c);
        const float x0 = s_k[d];
        const float x1 = s_k[d + 32];
        s_k[d]      = x0 * c - x1 * s;
        s_k[d + 32] = x0 * s + x1 * c;
    }
    lds_barrier();

    const float k_val = s_k[d];
    const float v_val = d_v_proj[((size_t)t * n_kv_heads + hkv) * head_dim + d];

    const int rel_p = (pos_i >> 6) - p_write_lo;
    const int off   = pos_i & 63;
    const int vslot = write_slots[(size_t)hkv * write_slots_stride + rel_p];
    GossKvPageQ8Q8 * pg = pool_pages + ((size_t)hkv * pool_pages_per_head + vslot);

    const float amax_k = warp_reduce_max<32>(fabsf(k_val));
    const float sk_sc  = amax_k * (1.0f / 127.0f);
    const float ik_inv = (amax_k > 0.0f) ? (127.0f / amax_k) : 0.0f;
    const int   qk     = max(-127, min(127, __float2int_rn(k_val * ik_inv)));
    pg->k_q[off * 256 + d] = (int8_t)qk;
    if (lane == 0) pg->k_d[off * 8 + warp] = __float2half(sk_sc);

    const float amax_v = warp_reduce_max<32>(fabsf(v_val));
    const float sv_sc  = amax_v * (1.0f / 127.0f);
    const float iv_inv = (amax_v > 0.0f) ? (127.0f / amax_v) : 0.0f;
    const int   qv     = max(-127, min(127, __float2int_rn(v_val * iv_inv)));
    pg->v_q8[off * 256 + d] = (int8_t)qv;
    if (lane == 0) pg->v_d[off * 8 + warp] = __float2half(sv_sc);
}

// =============================================================================
// 2. Build FP16 Mean-Key Summary for Completed 64-Token Paged Q8Q8 Pages
//    Grid: dim3(n_build_pages, n_kv_heads), Block: 256
// =============================================================================
__global__ __launch_bounds__(256)
void build_page_mean_paged_q8q8_kernel(
        const GossKvPageQ8Q8 * __restrict__ pool_pages,
        const int2 * __restrict__           build_list,
        __half * __restrict__               d_kmean,
        const int                           pool_pages_per_head,
        const int                           max_pages,
        const int                           build_stride) {
    const int idx = blockIdx.x;
    const int hkv = blockIdx.y;
    const int d   = threadIdx.x;
    const int g32 = d >> 5;

    const int2 item = build_list[(size_t)hkv * build_stride + idx];
    const int vslot = item.x;
    const int pid   = item.y;

    const GossKvPageQ8Q8 * pg = pool_pages + ((size_t)hkv * pool_pages_per_head + vslot);
    float vsum = 0.0f;
    for (int off = 0; off < kGossKvPageTokens; ++off) {
        const float ks = __half2float(pg->k_d[off * 8 + g32]);
        vsum += (float)pg->k_q[off * 256 + d] * ks;
    }
    d_kmean[((size_t)hkv * max_pages + pid) * 256 + d] = __float2half(vsum * (1.0f / 64.0f));
}

// =============================================================================
// 3. Per-Query Causal Mean-Key Page Scoring for n in [1..8] (Decode + Verify)
//    Grid: dim3(n_mid, n_kv_heads, n), Block: 192 (6 warps = 6 Q heads per KV head)
//    Each query tq = blockIdx.z scores ONLY Q[tq] -> 0.0 ULP cross-draft leakage.
// =============================================================================
__global__ __launch_bounds__(192)
void score_pages_meankey_kernel(
        const float * __restrict__  d_q_rope, // [n, n_heads, 256]
        const __half * __restrict__ d_kmean,  // [n_kv, max_pages, 256]
        float * __restrict__        d_scores, // [n, n_kv, n_mid]
        const int                   n_heads,
        const int                   n_kv_heads,
        const int                   max_pages,
        const int                   p_start,
        const int                   n_mid) {
    const int mid_i    = blockIdx.x;
    const int hkv      = blockIdx.y;
    const int tq       = blockIdx.z;
    const int p        = p_start + mid_i;
    const int warp     = threadIdx.x >> 5; // 0..5
    const int lane     = threadIdx.x & 31;
    const int kv_group = n_heads / n_kv_heads; // 6 for DaisyRose-27B

    const __half * pmean = d_kmean + ((size_t)hkv * max_pages + p) * 256 + lane * 8;
    float km[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        km[j] = __half2float(pmean[j]);
    }

    float best_warp = -1e38f;
    if (warp < kv_group) {
        const int hq = hkv * kv_group + warp;
        const float * qp = d_q_rope + ((size_t)tq * n_heads + hq) * 256 + lane * 8;
        const float4 q0 = *reinterpret_cast<const float4 *>(qp + 0);
        const float4 q1 = *reinterpret_cast<const float4 *>(qp + 4);
        const float dot = q0.x * km[0] + q0.y * km[1] + q0.z * km[2] + q0.w * km[3]
                        + q1.x * km[4] + q1.y * km[5] + q1.z * km[6] + q1.w * km[7];
        best_warp = warp_reduce_sum<32>(dot);
    }

    __shared__ float s_w[6];
    if (lane == 0 && warp < 6) s_w[warp] = best_warp;
    lds_barrier();

    if (threadIdx.x == 0) {
        float best = -1e38f;
        const int nw = min(6, kv_group);
        for (int w = 0; w < nw; ++w) best = fmaxf(best, s_w[w]);
        d_scores[((size_t)tq * n_kv_heads + hkv) * n_mid + mid_i] = best * 0.0625f;
    }
}

// =============================================================================
// 4. Paged Q8Q8 Split-K Decode & Verify Attention (n in [1..8], SPLIT_K = 4)
//    Grid: dim3(4, n_heads, n), Block: 256
// =============================================================================
__global__ __launch_bounds__(256, 2)
void gqa_attn_paged_q8q8_splitk_kernel(
        const float * __restrict__          d_q_rope,
        const GossKvPageQ8Q8 * __restrict__ pool_pages,
        const int2 * __restrict__           active_pages, // [n_kv, max_sel_pages]: (vslot, pid)
        float * __restrict__                splitk_buf,   // [n, n_heads, 4, 258]
        const int                           n_heads,
        const int                           n_kv_heads,
        const int                           pool_pages_per_head,
        const int                           pos_start,
        const int                           n_sel_pages,
        const int                           max_sel_pages) {
    constexpr int D       = 256;
    constexpr int SPLIT_K = 4;
    constexpr int STRIDE  = 258;
    constexpr float kKqScale = 0.0625f;

    const int sp   = blockIdx.x;
    const int hq   = blockIdx.y;
    const int tq   = blockIdx.z;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pq   = pos_start + tq;

    const int kv_group = n_heads / n_kv_heads;
    const int hkv      = hq / kv_group;

    const float * q_ptr = d_q_rope + ((size_t)tq * n_heads + hq) * D + lane * 8;
    const float4 q4_0   = *reinterpret_cast<const float4 *>(q_ptr + 0);
    const float4 q4_1   = *reinterpret_cast<const float4 *>(q_ptr + 4);
    const float q_r[8]  = {
        q4_0.x * kKqScale, q4_0.y * kKqScale, q4_0.z * kKqScale, q4_0.w * kKqScale,
        q4_1.x * kKqScale, q4_1.y * kKqScale, q4_1.z * kKqScale, q4_1.w * kKqScale
    };

    float m_i = -1e38f;
    float l_i = 0.0f;
    float o_r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const GossKvPageQ8Q8 * pool_head_base = pool_pages + (size_t)hkv * pool_pages_per_head;
    const int2 * plist = active_pages + ((size_t)tq * n_kv_heads + hkv) * max_sel_pages;
    const int grp32    = lane >> 2;
    const int total_u  = n_sel_pages * kGossKvPageTokens;

    for (int u = sp * 8 + warp; u < total_u; u += SPLIT_K * 8) {
        const int2 entry = plist[u >> 6];
        if (entry.x < 0) continue;
        const int off    = u & 63;
        const int tk     = entry.y * kGossKvPageTokens + off;
        if (tk > pq) continue;

        const GossKvPageQ8Q8 * pg = pool_head_base + entry.x;
        const float ks = __half2float(pg->k_d[off * 8 + grp32]);
        const int2 kp  = *reinterpret_cast<const int2 *>(pg->k_q + off * D + lane * 8);
        const uint32_t kp0 = (uint32_t)kp.x;
        const uint32_t kp1 = (uint32_t)kp.y;
        float dot = 0.0f;
        dot += q_r[0] * (float)(int8_t)(kp0 & 0xFFu);
        dot += q_r[1] * (float)(int8_t)((kp0 >> 8) & 0xFFu);
        dot += q_r[2] * (float)(int8_t)((kp0 >> 16) & 0xFFu);
        dot += q_r[3] * (float)(int8_t)((kp0 >> 24) & 0xFFu);
        dot += q_r[4] * (float)(int8_t)(kp1 & 0xFFu);
        dot += q_r[5] * (float)(int8_t)((kp1 >> 8) & 0xFFu);
        dot += q_r[6] * (float)(int8_t)((kp1 >> 16) & 0xFFu);
        dot += q_r[7] * (float)(int8_t)((kp1 >> 24) & 0xFFu);
        dot *= ks;

        const float score = warp_reduce_sum<32>(dot);

        const float vs = __half2float(pg->v_d[off * 8 + grp32]);
        const int2 vp  = *reinterpret_cast<const int2 *>(pg->v_q8 + off * D + lane * 8);
        const uint32_t vp0 = (uint32_t)vp.x;
        const uint32_t vp1 = (uint32_t)vp.y;
        float vv[8];
        vv[0] = (float)(int8_t)(vp0 & 0xFFu) * vs;
        vv[1] = (float)(int8_t)((vp0 >> 8) & 0xFFu) * vs;
        vv[2] = (float)(int8_t)((vp0 >> 16) & 0xFFu) * vs;
        vv[3] = (float)(int8_t)((vp0 >> 24) & 0xFFu) * vs;
        vv[4] = (float)(int8_t)(vp1 & 0xFFu) * vs;
        vv[5] = (float)(int8_t)((vp1 >> 8) & 0xFFu) * vs;
        vv[6] = (float)(int8_t)((vp1 >> 16) & 0xFFu) * vs;
        vv[7] = (float)(int8_t)((vp1 >> 24) & 0xFFu) * vs;

        const float m_new = fmaxf(m_i, score);
        const float alpha = __expf(m_i - m_new);
        const float p     = __expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            o_r[j] = fmaf(p, vv[j], o_r[j] * alpha);
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];
    if (lane == 0) {
        s_m[warp] = m_i;
        s_l[warp] = l_i;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s_o[warp][lane * 8 + j] = o_r[j];
    }
    lds_barrier();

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

    float * dst = splitk_buf + (((size_t)tq * n_heads + hq) * SPLIT_K + sp) * STRIDE;
    if (tid == 0) {
        dst[0] = m_max;
        dst[1] = l_tot;
    }
    dst[2 + tid] = o_tot;
}

// =============================================================================
// 5. Split-K Reduce for Paged Q8Q8 Decode & Verify
//    Grid: dim3(n_heads, n), Block: 256
// =============================================================================
__global__ __launch_bounds__(256)
void gqa_attn_paged_reduce_kernel(
        const float * __restrict__ splitk_buf,
        float * __restrict__       d_attn_out,
        const int                  n_heads) {
    constexpr int SPLIT_K = 4;
    constexpr int STRIDE  = 258;
    const int hq  = blockIdx.x;
    const int tq  = blockIdx.y;
    const int tid = threadIdx.x;

    const float * base = splitk_buf + ((size_t)tq * n_heads + hq) * SPLIT_K * STRIDE;
    float m_max = -1e38f;
#pragma unroll
    for (int sp = 0; sp < SPLIT_K; ++sp) {
        m_max = fmaxf(m_max, base[sp * STRIDE + 0]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
#pragma unroll
    for (int sp = 0; sp < SPLIT_K; ++sp) {
        const float l_s = base[sp * STRIDE + 1];
        const float sw  = (l_s > 0.0f) ? __expf(base[sp * STRIDE + 0] - m_max) : 0.0f;
        l_tot += l_s * sw;
        o_tot += base[sp * STRIDE + 2 + tid] * sw;
    }
    d_attn_out[((size_t)tq * n_heads + hq) * 256 + tid] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
}

// =============================================================================
// 6. Slab-Resumable Flash-GQA Prefill over Paged Q8Q8 KV
//    USE_F16_PV_PSCALE=false (PV1): FP32 P@V + 0-way V swizzle (lossless W4A8/guard)
//    USE_F16_PV_PSCALE=true  (PV3): per-tile pow2 P-rescaled FP16 fdot2 P@V (W4A4)
//    Grid: dim3((n + 31) / 32, n_heads), Block: 256
// =============================================================================
template <bool USE_F16_PV_PSCALE>
__global__ __launch_bounds__(256, 2)
void gqa_flash_prefill_paged_q8q8_kernel(
        const float * __restrict__          d_q_rope,
        const GossKvPageQ8Q8 * __restrict__ pages,
        const int2 * __restrict__           page_list, // nullptr => linear slab
        float * __restrict__                d_attn_out,
        float * __restrict__                d_flash_acc, // [n, n_heads, 258]
        const int                           n,
        const int                           n_heads,
        const int                           n_kv_heads,
        const int                           pages_stride_per_head,
        const int                           n_slab_pages,
        const int                           list_stride,
        const int                           linear_pid_start,
        const int                           pos_start,
        const int                           init_acc,
        const int                           finalize) {
    constexpr int D = 256, BQ = 32, BK = 64;
    constexpr float kKqScale = 0.0625f;

    const int t_base = blockIdx.x * BQ;
    const int hq     = blockIdx.y;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int hkv    = hq / (n_heads / n_kv_heads);

    __shared__ f16x2_t lds_q[32][128]; // 16 KiB
    __shared__ union {
        f16x2_t k[64][64];             // 16 KiB
        struct {
            float p[32][64];           //  8 KiB
            float v[8][256];           //  8 KiB
        } pv32;
        struct {
            f16x2_t p[32][32];         //  4 KiB
            f16x2_t v[8][256];         //  8 KiB
        } pv16;
    } lds_kv;

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int q_row = warp * 4 + r;
        const int tq    = t_base + q_row;
        if (tq < n) {
            const float * qp = d_q_rope + ((size_t)tq * n_heads + hq) * D + lane * 8;
            const float4 q0  = *reinterpret_cast<const float4 *>(qp + 0);
            const float4 q1  = *reinterpret_cast<const float4 *>(qp + 4);
            lds_q[q_row][lane * 4 + 0] = pack_f16x2(q0.x, q0.y);
            lds_q[q_row][lane * 4 + 1] = pack_f16x2(q0.z, q0.w);
            lds_q[q_row][lane * 4 + 2] = pack_f16x2(q1.x, q1.y);
            lds_q[q_row][lane * 4 + 3] = pack_f16x2(q1.z, q1.w);
        } else {
            const f16x2_t z = pack_f16x2(0.0f, 0.0f);
            lds_q[q_row][lane * 4 + 0] = z; lds_q[q_row][lane * 4 + 1] = z;
            lds_q[q_row][lane * 4 + 2] = z; lds_q[q_row][lane * 4 + 3] = z;
        }
    }
    lds_barrier();

    float m_i[4] = {-1e38f, -1e38f, -1e38f, -1e38f};
    float l_i[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o[4][8];
    if (init_acc) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
            for (int j = 0; j < 8; ++j) o[r][j] = 0.0f;
    } else {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int tq = t_base + warp * 4 + r;
            if (tq < n) {
                const float * acc = d_flash_acc + ((size_t)tq * n_heads + hq) * 258;
                m_i[r] = acc[0];
                l_i[r] = acc[1];
#pragma unroll
                for (int j = 0; j < 8; ++j) o[r][j] = acc[2 + j * 32 + lane];
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) o[r][j] = 0.0f;
            }
        }
    }

    const int t_last = min(t_base + BQ, n) - 1;
    const int kv_max = pos_start + t_last;
    const GossKvPageQ8Q8 * head_pages = pages + (size_t)hkv * pages_stride_per_head;
    const int2 * plist = (page_list != nullptr) ? (page_list + (size_t)hkv * list_stride) : nullptr;

    const int tok      = tid >> 2;
    const int g        = tid & 3;
    const int col_swiz = (tok & 32) | ((tok & 31) ^ (g << 3));

#pragma unroll 1
    for (int tile_i = 0; tile_i < n_slab_pages; ++tile_i) {
        const int slot        = (plist != nullptr) ? plist[tile_i].x : tile_i;
        const int logical_pid = (plist != nullptr) ? plist[tile_i].y : (linear_pid_start + tile_i);
        const int k0          = logical_pid * BK;
        if (k0 > kv_max) continue;

        const GossKvPageQ8Q8 * pg = head_pages + slot;
        float s[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        const int k_pos = k0 + tok;

        for (int d_half = 0; d_half < 2; ++d_half) {
            if (k_pos <= kv_max) {
                const float ks = __half2float(pg->k_d[tok * 8 + d_half * 4 + g]);
                const int4 * kq_ptr = reinterpret_cast<const int4 *>(pg->k_q + tok * D + d_half * 128 + g * 32);
                const int4 kq0 = kq_ptr[0], kq1 = kq_ptr[1];
                const uint32_t words[8] = {
                    (uint32_t)kq0.x, (uint32_t)kq0.y, (uint32_t)kq0.z, (uint32_t)kq0.w,
                    (uint32_t)kq1.x, (uint32_t)kq1.y, (uint32_t)kq1.z, (uint32_t)kq1.w
                };
#pragma unroll
                for (int wi = 0; wi < 8; ++wi) {
                    const uint32_t w = words[wi];
                    lds_kv.k[g * 16 + wi * 2 + 0][col_swiz] = pack_f16x2(
                        (float)(int8_t)(w & 0xFFu) * ks, (float)(int8_t)((w >> 8) & 0xFFu) * ks);
                    lds_kv.k[g * 16 + wi * 2 + 1][col_swiz] = pack_f16x2(
                        (float)(int8_t)((w >> 16) & 0xFFu) * ks, (float)(int8_t)((w >> 24) & 0xFFu) * ks);
                }
            } else {
                const f16x2_t z = pack_f16x2(0.0f, 0.0f);
#pragma unroll
                for (int p = 0; p < 16; ++p) lds_kv.k[g * 16 + p][col_swiz] = z;
            }
            lds_barrier();
#pragma unroll 4
            for (int dp = 0; dp < 64; ++dp) {
                const int g_rd = dp >> 4;
                const int c0   = lane ^ (g_rd << 3);
                const int c1   = 32 + c0;
                const f16x2_t kv0 = lds_kv.k[dp][c0];
                const f16x2_t kv1 = lds_kv.k[dp][c1];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const f16x2_t qv = lds_q[warp * 4 + r][d_half * 64 + dp];
                    s[r][0] = fdot2(qv, kv0, s[r][0]);
                    s[r][1] = fdot2(qv, kv1, s[r][1]);
                }
            }
            lds_barrier();
        }

        const bool need_mask = (k0 + BK - 1 > pos_start + t_base);
        if constexpr (!USE_F16_PV_PSCALE) {
            // PV1: Lossless FP32 P@V with 0-way V swizzle
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int tq    = t_base + warp * 4 + r;
                const int q_pos = pos_start + tq;
                if (need_mask) {
                    s[r][0] = (tq < n && (k0 + lane) <= q_pos) ? (s[r][0] * kKqScale) : -1e38f;
                    s[r][1] = (tq < n && (k0 + 32 + lane) <= q_pos) ? (s[r][1] * kKqScale) : -1e38f;
                } else {
                    s[r][0] *= kKqScale;
                    s[r][1] *= kKqScale;
                }
                const float m_tile   = warp_reduce_max<32>(fmaxf(s[r][0], s[r][1]));
                const bool has_valid = (m_tile > -1e30f);
                const float m_new    = has_valid ? fmaxf(m_i[r], m_tile) : m_i[r];
                const float alpha    = (has_valid && m_i[r] > -1e30f) ? __expf(m_i[r] - m_new) : 1.0f;
                const float p0       = (s[r][0] > -1e30f) ? __expf(s[r][0] - m_new) : 0.0f;
                const float p1       = (s[r][1] > -1e30f) ? __expf(s[r][1] - m_new) : 0.0f;
                const float l_add    = warp_reduce_sum<32>(p0 + p1);
                l_i[r] = l_i[r] * alpha + l_add;
                m_i[r] = m_new;
#pragma unroll
                for (int j = 0; j < 8; ++j) o[r][j] *= alpha;

                lds_kv.pv32.p[warp * 4 + r][lane]      = p0;
                lds_kv.pv32.p[warp * 4 + r][32 + lane] = p1;
            }

            const int grp32 = lane >> 2;
#pragma unroll 1
            for (int sub = 0; sub < 8; ++sub) {
                const int off_v = sub * 8 + warp;
                const int tv    = k0 + off_v;
                int2 vp         = make_int2(0, 0);
                float vs        = 0.0f;
                if (tv <= kv_max) {
                    vp = *reinterpret_cast<const int2 *>(pg->v_q8 + off_v * D + lane * 8);
                    vs = __half2float(pg->v_d[off_v * 8 + grp32]);
                }
                const uint32_t a0 = (uint32_t)vp.x, a1 = (uint32_t)vp.y;
                const int q0[8] = {
                    (int8_t)(a0 & 0xFFu), (int8_t)((a0 >> 8) & 0xFFu), (int8_t)((a0 >> 16) & 0xFFu), (int8_t)((a0 >> 24) & 0xFFu),
                    (int8_t)(a1 & 0xFFu), (int8_t)((a1 >> 8) & 0xFFu), (int8_t)((a1 >> 16) & 0xFFu), (int8_t)((a1 >> 24) & 0xFFu)
                };
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    lds_kv.pv32.v[warp][(lane * 8) | (j ^ grp32)] = (float)q0[j] * vs;
                }
                lds_barrier();

#pragma unroll 2
                for (int ki = 0; ki < 8; ++ki) {
                    const float p0 = lds_kv.pv32.p[warp * 4 + 0][sub * 8 + ki];
                    const float p1 = lds_kv.pv32.p[warp * 4 + 1][sub * 8 + ki];
                    const float p2 = lds_kv.pv32.p[warp * 4 + 2][sub * 8 + ki];
                    const float p3 = lds_kv.pv32.p[warp * 4 + 3][sub * 8 + ki];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float vv = lds_kv.pv32.v[ki][j * 32 + (lane ^ j)];
                        o[0][j] = fmaf(p0, vv, o[0][j]);
                        o[1][j] = fmaf(p1, vv, o[1][j]);
                        o[2][j] = fmaf(p2, vv, o[2][j]);
                        o[3][j] = fmaf(p3, vv, o[3][j]);
                    }
                }
                lds_barrier();
            }
        } else {
            // PV3: Per-tile power-of-2 P-rescaling into normal FP16 + v_dot2c_f32_f16 P@V
            float post_scale[4] = {1.0f, 1.0f, 1.0f, 1.0f};
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int tq    = t_base + warp * 4 + r;
                const int q_pos = pos_start + tq;
                if (need_mask) {
                    s[r][0] = (tq < n && (k0 + lane) <= q_pos) ? (s[r][0] * kKqScale) : -1e38f;
                    s[r][1] = (tq < n && (k0 + 32 + lane) <= q_pos) ? (s[r][1] * kKqScale) : -1e38f;
                } else {
                    s[r][0] *= kKqScale;
                    s[r][1] *= kKqScale;
                }
                const float m_tile   = warp_reduce_max<32>(fmaxf(s[r][0], s[r][1]));
                const bool has_valid = (m_tile > -1e30f);
                float p_store0 = 0.0f, p_store1 = 0.0f;

                if (has_valid) {
                    const float m_new = fmaxf(m_i[r], m_tile);
                    const float delta = m_new - m_tile;
                    if (delta == 0.0f) {
                        const float alpha = (m_i[r] > -1e30f) ? __expf(m_i[r] - m_new) : 1.0f;
                        const float p0    = (s[r][0] > -1e30f) ? __expf(s[r][0] - m_tile) : 0.0f;
                        const float p1    = (s[r][1] > -1e30f) ? __expf(s[r][1] - m_tile) : 0.0f;
                        l_i[r] = l_i[r] * alpha + warp_reduce_sum<32>(p0 + p1);
                        m_i[r] = m_new;
#pragma unroll
                        for (int j = 0; j < 8; ++j) o[r][j] *= alpha;
                        p_store0 = p0;
                        p_store1 = p1;
                    } else if (delta < 24.0f) {
                        const float beta = __expf(-delta);
                        const float pl0  = (s[r][0] > -1e30f) ? __expf(s[r][0] - m_tile) : 0.0f;
                        const float pl1  = (s[r][1] > -1e30f) ? __expf(s[r][1] - m_tile) : 0.0f;
                        l_i[r] += beta * warp_reduce_sum<32>(pl0 + pl1);
                        if (beta >= 0.5f) {
                            p_store0 = pl0 * beta;
                            p_store1 = pl1 * beta;
                        } else {
                            const int exp_b       = (int)((__float_as_uint(beta) >> 23) & 0xFFu) - 127;
                            const float pow2_post = __uint_as_float((uint32_t)(127 + exp_b + 1) << 23);
                            const float pow2_pre  = __uint_as_float((uint32_t)(127 - exp_b - 1) << 23);
                            const float p_fac     = beta * pow2_pre;
#pragma unroll
                            for (int j = 0; j < 8; ++j) o[r][j] *= pow2_pre;
                            post_scale[r] = pow2_post;
                            p_store0 = pl0 * p_fac;
                            p_store1 = pl1 * p_fac;
                        }
                    }
                }

                const float p0_nbr = __shfl_xor(p_store0, 1, 32);
                const float p1_nbr = __shfl_xor(p_store1, 1, 32);
                if ((lane & 1) == 0) {
                    lds_kv.pv16.p[warp * 4 + r][lane >> 1]        = pack_f16x2(p_store0, p0_nbr);
                    lds_kv.pv16.p[warp * 4 + r][16 + (lane >> 1)] = pack_f16x2(p_store1, p1_nbr);
                }
            }

            const int kp    = warp;
            const int grp32 = lane >> 2;
#pragma unroll 1
            for (int sub = 0; sub < 4; ++sub) {
                const int off0 = sub * 16 + 2 * kp;
                const int off1 = off0 + 1;
                const int t0   = k0 + off0;
                const int t1   = k0 + off1;
                int2 vp0 = make_int2(0, 0), vp1 = make_int2(0, 0);
                float vs0 = 0.0f, vs1 = 0.0f;
                if (t0 <= kv_max) {
                    vp0 = *reinterpret_cast<const int2 *>(pg->v_q8 + off0 * D + lane * 8);
                    vs0 = __half2float(pg->v_d[off0 * 8 + grp32]);
                }
                if (t1 <= kv_max) {
                    vp1 = *reinterpret_cast<const int2 *>(pg->v_q8 + off1 * D + lane * 8);
                    vs1 = __half2float(pg->v_d[off1 * 8 + grp32]);
                }
                const uint32_t a0 = (uint32_t)vp0.x, a1 = (uint32_t)vp0.y;
                const uint32_t b0 = (uint32_t)vp1.x, b1 = (uint32_t)vp1.y;
                const int q0[8] = {
                    (int8_t)(a0 & 0xFFu), (int8_t)((a0 >> 8) & 0xFFu), (int8_t)((a0 >> 16) & 0xFFu), (int8_t)((a0 >> 24) & 0xFFu),
                    (int8_t)(a1 & 0xFFu), (int8_t)((a1 >> 8) & 0xFFu), (int8_t)((a1 >> 16) & 0xFFu), (int8_t)((a1 >> 24) & 0xFFu)
                };
                const int q1[8] = {
                    (int8_t)(b0 & 0xFFu), (int8_t)((b0 >> 8) & 0xFFu), (int8_t)((b0 >> 16) & 0xFFu), (int8_t)((b0 >> 24) & 0xFFu),
                    (int8_t)(b1 & 0xFFu), (int8_t)((b1 >> 8) & 0xFFu), (int8_t)((b1 >> 16) & 0xFFu), (int8_t)((b1 >> 24) & 0xFFu)
                };
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    lds_kv.pv16.v[kp][(lane * 8) | (j ^ grp32)] = pack_f16x2((float)q0[j] * vs0, (float)q1[j] * vs1);
                }
                lds_barrier();

#pragma unroll 2
                for (int kpi = 0; kpi < 8; ++kpi) {
                    f16x2_t pv[4];
#pragma unroll
                    for (int r = 0; r < 4; ++r) pv[r] = lds_kv.pv16.p[warp * 4 + r][sub * 8 + kpi];
                    f16x2_t vv[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) vv[j] = lds_kv.pv16.v[kpi][j * 32 + (lane ^ j)];
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) o[r][j] = fdot2(pv[r], vv[j], o[r][j]);
                    }
                }
                lds_barrier();
            }

#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (post_scale[r] != 1.0f) {
                    const float ps = post_scale[r];
#pragma unroll
                    for (int j = 0; j < 8; ++j) o[r][j] *= ps;
                }
            }
        }
    }

    if (finalize) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int tq = t_base + warp * 4 + r;
            if (tq < n) {
                const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
                float * out_ptr   = d_attn_out + ((size_t)tq * n_heads + hq) * D;
#pragma unroll
                for (int j = 0; j < 8; ++j) out_ptr[j * 32 + lane] = o[r][j] * inv_l;
            }
        }
    } else {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int tq = t_base + warp * 4 + r;
            if (tq < n) {
                float * acc = d_flash_acc + ((size_t)tq * n_heads + hq) * 258;
                if (lane == 0) {
                    acc[0] = m_i[r];
                    acc[1] = l_i[r];
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[2 + j * 32 + lane] = o[r][j];
            }
        }
    }
}

// =============================================================================
// 7. GPU Mean-Key Prefill Sparse Top-K Page-List Builder (PR1)
//    Grid: dim3(n_kv_heads), Block: dim3(256) (8 Wave32 warps)
// =============================================================================
static __device__ __forceinline__ uint32_t prefill_f32_to_ordered_u32(float v) {
    v = v + 0.0f;
    if (isnan(v)) v = -1e38f;
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ __launch_bounds__(256, 4)
void prefill_topk_meankey_build_plist_kernel(
        const float * __restrict__   d_scores,      // [n_kv_heads, n_mid]
        const int32_t * __restrict__ d_lp_to_vslot, // [n_kv_heads, max_pages]
        int2 * __restrict__          d_page_list,   // [n_kv_heads, max_sel]
        const int                    n_kv_heads,
        const int                    max_pages,
        const int                    n_pg,
        const int                    loc_lo,
        const int                    n_mid,
        const int                    k_mid,
        const int                    max_sel,
        const int                    pad_lp) {
    const int hkv = blockIdx.x;
    if (hkv >= n_kv_heads) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    constexpr int kSinkPages = 4;
    const int32_t * lp2v = d_lp_to_vslot + static_cast<size_t>(hkv) * max_pages;
    int2 * dst           = d_page_list + static_cast<size_t>(hkv) * max_sel;

    const int tail_cnt = n_pg - loc_lo;
    const int eff_k    = (k_mid > 0 && n_mid > 0) ? min(k_mid, n_mid) : 0;
    const int sel_cnt  = kSinkPages + eff_k + tail_cnt;

    if (tid < kSinkPages) {
        dst[tid] = make_int2(lp2v[tid], tid);
    }
    for (int i = tid; i < tail_cnt; i += 256) {
        const int lp = loc_lo + i;
        dst[kSinkPages + eff_k + i] = make_int2(lp2v[lp], lp);
    }
    for (int i = sel_cnt + tid; i < max_sel; i += 256) {
        dst[i] = make_int2(0, pad_lp);
    }
    if (eff_k <= 0) return;

    const float * sc = d_scores + static_cast<size_t>(hkv) * n_mid;

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_thresh;
    __shared__ uint32_t s_rem_k;

    uint32_t prefix     = 0u;
    uint32_t match_mask = 0u;
    uint32_t rem_k      = static_cast<uint32_t>(eff_k);

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        s_hist[tid] = 0u;
        lds_barrier();

        for (int i = tid; i < n_mid; i += 256) {
            const uint32_t key = prefill_f32_to_ordered_u32(sc[i]);
            if ((key & match_mask) == prefix) {
                atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        lds_barrier();

        const uint32_t bin = 255u - static_cast<uint32_t>(tid);
        const uint32_t c   = s_hist[bin];
        uint32_t w_inc     = c;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up(w_inc, off, 32);
            if (lane >= off) w_inc += up;
        }
        if (lane == 31) s_warp[warp] = w_inc;
        lds_barrier();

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
        lds_barrier();

        prefix      = s_thresh;
        rem_k       = s_rem_k;
        match_mask |= (0xFFu << shift);
    }

    const uint32_t thresh    = prefix;
    const uint32_t lane_mask = (1u << lane) - 1u;
    uint32_t eq_seen         = 0u;
    uint32_t out_seen        = 0u;
    const int n_chunks       = (n_mid + 255) >> 8;

    for (int ch = 0; ch < n_chunks; ++ch) {
        const int idx = (ch << 8) + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (idx < n_mid) {
            const uint32_t key = prefill_f32_to_ordered_u32(sc[idx]);
            is_gt = (key > thresh);
            is_eq = (key == thresh);
        }

        const uint32_t eq_ballot = static_cast<uint32_t>(__ballot(is_eq));
        if (lane == 0) s_warp[warp] = __popc(eq_ballot);
        lds_barrier();

        uint32_t eq_w_off = 0u;
        uint32_t eq_tot   = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) eq_w_off += s_warp[w];
            eq_tot += s_warp[w];
        }
        const uint32_t eq_rank = eq_seen + eq_w_off + __popc(eq_ballot & lane_mask);
        eq_seen += eq_tot;
        lds_barrier();

        const bool pick          = is_gt || (is_eq && eq_rank < rem_k);
        const uint32_t pk_ballot = static_cast<uint32_t>(__ballot(pick));
        if (lane == 0) s_warp[warp] = __popc(pk_ballot);
        lds_barrier();

        uint32_t pk_w_off = 0u;
        uint32_t pk_tot   = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) pk_w_off += s_warp[w];
            pk_tot += s_warp[w];
        }
        if (pick) {
            const uint32_t out_pos = out_seen + pk_w_off + __popc(pk_ballot & lane_mask);
            const int lp = kSinkPages + idx;
            dst[kSinkPages + out_pos] = make_int2(lp2v[lp], lp);
        }
        out_seen += pk_tot;
        lds_barrier();
    }
}

} // namespace

// =============================================================================
// Host Launchers
// =============================================================================
void goss_launch_gqa_kv_norm_rope_store_paged_q8q8(
        const float * d_k_proj, const float * d_v_proj, const float * k_norm_w,
        GossKvPageQ8Q8 * d_pool_pages, const int32_t * d_write_slots,
        int n, int n_kv_heads, int head_dim, int pool_pages_per_head,
        int pos_start, int p_write_lo, int write_slots_stride, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(gqa_kv_norm_rope_store_paged_q8q8_kernel,
                       dim3(n, n_kv_heads), dim3(256), 0, stream,
                       d_k_proj, d_v_proj, k_norm_w,
                       d_pool_pages, d_write_slots,
                       n_kv_heads, head_dim, pool_pages_per_head,
                       pos_start, p_write_lo, write_slots_stride);
}

void goss_launch_build_page_mean_paged_q8q8(
        const GossKvPageQ8Q8 * d_pool_pages, const int2 * d_build_list, __half * d_kmean,
        int n_build_pages, int n_kv_heads, int pool_pages_per_head, int max_pages,
        int build_stride, hipStream_t stream) {
    if (n_build_pages <= 0) return;
    hipLaunchKernelGGL(build_page_mean_paged_q8q8_kernel,
                       dim3(n_build_pages, n_kv_heads), dim3(256), 0, stream,
                       d_pool_pages, d_build_list, d_kmean,
                       pool_pages_per_head, max_pages, build_stride);
}

void goss_launch_score_pages_meankey(
        const float * d_q_rope, const __half * d_kmean, float * d_scores,
        int n, int n_heads, int n_kv_heads, int max_pages, int p_start, int n_mid,
        hipStream_t stream) {
    if (n <= 0 || n_mid <= 0) return;
    hipLaunchKernelGGL(score_pages_meankey_kernel,
                       dim3(n_mid, n_kv_heads, n), dim3(192), 0, stream,
                       d_q_rope, d_kmean, d_scores,
                       n_heads, n_kv_heads, max_pages, p_start, n_mid);
}

void goss_launch_gqa_attn_paged_q8q8_splitk(
        const float * d_q_rope, const GossKvPageQ8Q8 * d_pool_pages,
        const int2 * d_active_pages, float * d_attn_out, float * d_splitk_buf,
        int n, int n_heads, int n_kv_heads, int pool_pages_per_head,
        int pos_start, int n_sel_pages, int max_sel_pages, hipStream_t stream) {
    if (n <= 0 || n_sel_pages <= 0) return;
    hipLaunchKernelGGL(gqa_attn_paged_q8q8_splitk_kernel,
                       dim3(4, n_heads, n), dim3(256), 0, stream,
                       d_q_rope, d_pool_pages, d_active_pages, d_splitk_buf,
                       n_heads, n_kv_heads, pool_pages_per_head,
                       pos_start, n_sel_pages, max_sel_pages);
    hipLaunchKernelGGL(gqa_attn_paged_reduce_kernel,
                       dim3(n_heads, n), dim3(256), 0, stream,
                       d_splitk_buf, d_attn_out, n_heads);
}

void goss_launch_gqa_flash_prefill_paged_q8q8(
        const float * d_q_rope, const GossKvPageQ8Q8 * d_pages,
        const int2 * d_page_list, float * d_attn_out, float * d_flash_acc,
        int n, int n_heads, int n_kv_heads, int pages_stride_per_head,
        int n_slab_pages, int list_stride, int linear_pid_start, int pos_start,
        bool init_acc, bool finalize, hipStream_t stream, bool use_f16_pv_pscale) {
    if (n <= 0 || n_slab_pages <= 0) return;
    const dim3 grid((n + 31) / 32, n_heads);
    if (use_f16_pv_pscale) {
        hipLaunchKernelGGL((gqa_flash_prefill_paged_q8q8_kernel<true>),
                           grid, dim3(256), 0, stream,
                           d_q_rope, d_pages, d_page_list, d_attn_out, d_flash_acc,
                           n, n_heads, n_kv_heads, pages_stride_per_head,
                           n_slab_pages, list_stride, linear_pid_start, pos_start,
                           init_acc ? 1 : 0, finalize ? 1 : 0);
    } else {
        hipLaunchKernelGGL((gqa_flash_prefill_paged_q8q8_kernel<false>),
                           grid, dim3(256), 0, stream,
                           d_q_rope, d_pages, d_page_list, d_attn_out, d_flash_acc,
                           n, n_heads, n_kv_heads, pages_stride_per_head,
                           n_slab_pages, list_stride, linear_pid_start, pos_start,
                           init_acc ? 1 : 0, finalize ? 1 : 0);
    }
}

void goss_launch_prefill_topk_meankey_build_plist(
        const float * d_scores, const int32_t * d_lp_to_vslot, int2 * d_page_list,
        int n_kv_heads, int max_pages, int n_pg, int loc_lo, int n_mid, int k_mid,
        int max_sel, int pad_lp, hipStream_t stream) {
    if (n_kv_heads <= 0 || max_sel <= 0) return;
    hipLaunchKernelGGL(
        prefill_topk_meankey_build_plist_kernel,
        dim3(n_kv_heads), dim3(256), 0, stream,
        d_scores, d_lp_to_vslot, d_page_list,
        n_kv_heads, max_pages, n_pg, loc_lo, n_mid, k_mid, max_sel, pad_lp);
}

} // namespace goss
