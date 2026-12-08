// SPDX-License-Identifier: MIT
// kernels_topk_wgp.hip — WGP-compiled Mallard Top-K selection kernels (gfx1030)
// Kept in WGP mode: -mcumode regresses topk_select +9.3..+23.5% (PR5).

#include "goss2_kernels.hpp"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace goss2 {

namespace {

__device__ __forceinline__ void goss2_lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

static __device__ __forceinline__ uint32_t goss2_f32_to_ordered_u32(float v) {
    v = v + 0.0f; // normalize -0.0f -> +0.0f
    if (isnan(v)) v = -1e38f;
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// 7. Deterministic lowest-index tie-break Top-K selection
// Grid: dim3(tq), Block: 256
__global__ __launch_bounds__(256, 4)
void goss2_mallard_topk_select_kernel(
        const float * __restrict__ d_scores,
        int32_t * __restrict__     d_sel_idx,
        int32_t * __restrict__     d_sel_cnt,
        const int                  S,
        const int                  pos_q0,
        const int                  k_topk,
        const int                  max_sel,
        const int                  block_stride) {
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_vis = (block_stride > 1) ? min(S, pos_q0 + t * block_stride) : min(S, pos_q0 + t + 1);
    int32_t * dst = d_sel_idx + static_cast<size_t>(t) * max_sel;

    if (n_vis <= k_topk) {
        for (int i = tid; i < n_vis; i += 256) {
            dst[i] = i;
        }
        if (tid == 0) d_sel_cnt[t] = n_vis;
        return;
    }

    const float * sc = d_scores + static_cast<size_t>(t) * S;

    __shared__ uint32_t s_hist[8][256];
    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_thresh;
    __shared__ uint32_t s_rem_k;

    uint32_t prefix     = 0u;
    uint32_t match_mask = 0u;
    uint32_t rem_k      = static_cast<uint32_t>(k_topk);

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
#pragma unroll
        for (int w = 0; w < 8; ++w) s_hist[w][tid] = 0u;
        goss2_lds_barrier();

        for (int base = 0; base < n_vis; base += 256) {
            const int      i     = base + tid;
            const bool     valid = (i < n_vis);
            uint32_t       bin   = 0u;
            bool           match = false;
            if (valid) {
                const uint32_t key = goss2_f32_to_ordered_u32(sc[i]);
                match = ((key & match_mask) == prefix);
                bin   = (key >> shift) & 0xFFu;
            }
            const uint32_t b0 = __shfl(bin, 0);
            if (__all(valid && match && (bin == b0))) {
                if (lane == 0) s_hist[warp][b0] += 32u;
            } else if (valid && match) {
                atomicAdd(&s_hist[warp][bin], 1u);
            }
        }
        goss2_lds_barrier();

        const uint32_t bin = 255u - static_cast<uint32_t>(tid);
        uint32_t       c   = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) c += s_hist[w][bin];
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
    const int n_chunks       = (n_vis + 255) >> 8;

    for (int ch = 0; ch < n_chunks; ++ch) {
        const int idx = (ch << 8) + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (idx < n_vis) {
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
            dst[out_pos] = idx;
        }
        out_seen += pk_tot;
        goss2_lds_barrier();
    }
    if (tid == 0) d_sel_cnt[t] = k_topk;
}

// 7b. Multi-CU 32-partition split Top-K selection for small tq (tq <= 8, S > 8192)
// Meta layout per query t (128 x uint32_t):
//   [0]=prefix, [1]=rem_k, [2..33]=part_gt[32], [34..65]=eq_off[32], [66..97]=out_off[32]
__global__ __launch_bounds__(256, 2)
void goss2_mallard_topk_hist_part_kernel(
        const float * __restrict__    d_scores,
        const uint32_t * __restrict__ d_topk_meta,
        uint32_t * __restrict__       d_topk_hist,
        const int                     S,
        const int                     pos_q0,
        const int                     k_topk,
        const int                     pass,
        const int                     block_stride) {
    const int p    = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_vis = (block_stride > 1) ? min(S, pos_q0 + t * block_stride) : min(S, pos_q0 + t + 1);
    if (n_vis <= k_topk) return;

    const int seg     = ((n_vis + 32 * 256 - 1) / (32 * 256)) * 256;
    const int p_start = p * seg;
    const int p_end   = min(n_vis, p_start + seg);

    __shared__ uint32_t s_hist[8][256];
#pragma unroll
    for (int w = 0; w < 8; ++w) s_hist[w][tid] = 0u;
    goss2_lds_barrier();

    if (p_start < p_end) {
        const float *    sc         = d_scores + static_cast<size_t>(t) * S;
        const uint32_t * meta       = d_topk_meta + static_cast<size_t>(t) * 128u;
        const uint32_t   prefix     = (pass == 0) ? 0u : meta[0];
        const uint32_t   match_mask = (pass == 0) ? 0u : (~0u << (32 - 8 * pass));
        const int        shift      = 24 - 8 * pass;

        for (int base = p_start; base < p_end; base += 256) {
            const int  i     = base + tid;
            const bool valid = (i < p_end);
            uint32_t   bin   = 0u;
            bool       match = false;
            if (valid) {
                const uint32_t key = goss2_f32_to_ordered_u32(sc[i]);
                match = ((key & match_mask) == prefix);
                bin   = (key >> shift) & 0xFFu;
            }
            const uint32_t b0 = __shfl(bin, 0);
            if (__all(valid && match && (bin == b0))) {
                if (lane == 0) s_hist[warp][b0] += 32u;
            } else if (valid && match) {
                atomicAdd(&s_hist[warp][bin], 1u);
            }
        }
        goss2_lds_barrier();
    }

    uint32_t c = 0u;
#pragma unroll
    for (int w = 0; w < 8; ++w) c += s_hist[w][tid];
    d_topk_hist[(static_cast<size_t>(t) * 32u + static_cast<size_t>(p)) * 256u + tid] = c;
}

__global__ __launch_bounds__(256, 4)
void goss2_mallard_topk_hist_reduce_kernel(
        const uint32_t * __restrict__ d_topk_hist,
        uint32_t * __restrict__       d_topk_meta,
        int32_t * __restrict__        d_sel_cnt,
        const int                     S,
        const int                     pos_q0,
        const int                     k_topk,
        const int                     pass,
        const int                     block_stride) {
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_vis = (block_stride > 1) ? min(S, pos_q0 + t * block_stride) : min(S, pos_q0 + t + 1);
    if (n_vis <= k_topk) {
        if (pass == 3 && tid == 0) d_sel_cnt[t] = n_vis;
        return;
    }

    uint32_t * meta   = d_topk_meta + static_cast<size_t>(t) * 128u;
    const uint32_t prefix = (pass == 0) ? 0u : meta[0];
    const uint32_t rem_k  = (pass == 0) ? static_cast<uint32_t>(k_topk) : meta[1];
    const int shift       = 24 - 8 * pass;

    const uint32_t bin = 255u - static_cast<uint32_t>(tid);
    const uint32_t * hist_t = d_topk_hist + static_cast<size_t>(t) * 32u * 256u;
    uint32_t c = 0u;
#pragma unroll
    for (int p = 0; p < 32; ++p) {
        c += hist_t[static_cast<size_t>(p) * 256u + bin];
    }

    uint32_t w_inc = c;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t up = __shfl_up(w_inc, off, 32);
        if (lane >= off) w_inc += up;
    }

    __shared__ uint32_t s_warp[8];
    __shared__ uint32_t s_pgt[8][32];
    __shared__ uint32_t s_win_bin;
    __shared__ uint32_t s_new_prefix;
    __shared__ uint32_t s_new_rem_k;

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
        s_win_bin    = bin;
        s_new_prefix = prefix | (bin << shift);
        s_new_rem_k  = rem_k - exc;
    }
    goss2_lds_barrier();

    const uint32_t win_bin = s_win_bin;
    uint32_t gt_acc = 0u;
    for (uint32_t b = win_bin + 1u + static_cast<uint32_t>(warp); b < 256u; b += 8u) {
        gt_acc += hist_t[static_cast<size_t>(lane) * 256u + b];
    }
    s_pgt[warp][lane] = gt_acc;
    goss2_lds_barrier();

    if (warp == 0) {
        uint32_t sum_gt = 0u;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum_gt += s_pgt[w][lane];
        const uint32_t new_pgt = ((pass == 0) ? 0u : meta[2 + lane]) + sum_gt;
        meta[2 + lane] = new_pgt;

        if (pass == 3) {
            const uint32_t new_rk = s_new_rem_k;
            const uint32_t peq    = hist_t[static_cast<size_t>(lane) * 256u + win_bin];
            uint32_t eq_inc = peq;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t up = __shfl_up(eq_inc, off, 32);
                if (lane >= off) eq_inc += up;
            }
            const uint32_t eq_off  = eq_inc - peq;
            const uint32_t eq_take = (eq_off >= new_rk) ? 0u : min(peq, new_rk - eq_off);
            const uint32_t ppick   = new_pgt + eq_take;
            uint32_t out_inc = ppick;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t up = __shfl_up(out_inc, off, 32);
                if (lane >= off) out_inc += up;
            }
            const uint32_t out_off = out_inc - ppick;
            meta[34 + lane] = eq_off;
            meta[66 + lane] = out_off;
            if (lane == 0) d_sel_cnt[t] = k_topk;
        }
    }
    if (tid == 0) {
        meta[0] = s_new_prefix;
        meta[1] = s_new_rem_k;
    }
}

__global__ __launch_bounds__(256, 4)
void goss2_mallard_topk_emit_part_kernel(
        const float * __restrict__    d_scores,
        const uint32_t * __restrict__ d_topk_meta,
        int32_t * __restrict__        d_sel_idx,
        const int                     S,
        const int                     pos_q0,
        const int                     k_topk,
        const int                     max_sel,
        const int                     block_stride) {
    const int p    = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_vis   = (block_stride > 1) ? min(S, pos_q0 + t * block_stride) : min(S, pos_q0 + t + 1);
    const int seg     = ((n_vis + 32 * 256 - 1) / (32 * 256)) * 256;
    const int p_start = p * seg;
    const int p_end   = min(n_vis, p_start + seg);
    if (p_start >= p_end) return;

    int32_t * dst = d_sel_idx + static_cast<size_t>(t) * max_sel;
    if (n_vis <= k_topk) {
        for (int i = p_start + tid; i < p_end; i += 256) {
            dst[i] = i;
        }
        return;
    }

    const float *    sc   = d_scores + static_cast<size_t>(t) * S;
    const uint32_t * meta = d_topk_meta + static_cast<size_t>(t) * 128u;
    const uint32_t thresh = meta[0];
    const uint32_t rem_k  = meta[1];
    const uint32_t lane_mask = (1u << lane) - 1u;
    uint32_t eq_seen  = meta[34 + p];
    uint32_t out_seen = meta[66 + p];

    __shared__ uint32_t s_warp[8];
    const int n_chunks = ((p_end - p_start) + 255) >> 8;

    for (int ch = 0; ch < n_chunks; ++ch) {
        const int idx = p_start + (ch << 8) + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (idx < p_end) {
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
            dst[out_pos] = idx;
        }
        out_seen += pk_tot;
        goss2_lds_barrier();
    }
}

} // namespace

void goss2_launch_mallard_topk_select(
        const float * d_scores, int32_t * d_sel_idx, int32_t * d_sel_cnt,
        int tq, int S, int pos_q0, int k_topk, int max_sel, hipStream_t stream,
        uint32_t * d_topk_hist, uint32_t * d_topk_meta, int block_stride) {
    if (tq <= 0 || S <= 0) return;
    if (tq <= 8 && S > 8192 && d_topk_hist != nullptr && d_topk_meta != nullptr) {
        for (int pass = 0; pass < 4; ++pass) {
            hipLaunchKernelGGL(
                goss2_mallard_topk_hist_part_kernel,
                dim3(32, tq), dim3(256), 0, stream,
                d_scores, d_topk_meta, d_topk_hist, S, pos_q0, k_topk, pass, block_stride);
            hipLaunchKernelGGL(
                goss2_mallard_topk_hist_reduce_kernel,
                dim3(tq), dim3(256), 0, stream,
                d_topk_hist, d_topk_meta, d_sel_cnt, S, pos_q0, k_topk, pass, block_stride);
        }
        hipLaunchKernelGGL(
            goss2_mallard_topk_emit_part_kernel,
            dim3(32, tq), dim3(256), 0, stream,
            d_scores, d_topk_meta, d_sel_idx, S, pos_q0, k_topk, max_sel, block_stride);
        return;
    }
    hipLaunchKernelGGL(
        goss2_mallard_topk_select_kernel,
        dim3(tq), dim3(256), 0, stream,
        d_scores, d_sel_idx, d_sel_cnt, S, pos_q0, k_topk, max_sel, block_stride);
}

} // namespace goss2
