// SPDX-License-Identifier: MIT
#pragma once

#include "goss_common.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace goss {

inline constexpr int kGossKvPageTokens  = 64;
inline constexpr int kGossKvPageHeadDim = 256;

// Single contiguous 34 KiB page for one (gqa_layer, kv_head) covering 64 tokens
// in full Q8Q8 precision (K_q8 + K_d + V_q8 + V_d). Enables single-transaction
// 34 KiB PCIe SDMA copies between pinned host bounce buffers and VRAM pool slots.
struct alignas(256) GossKvPageQ8Q8 {
    int8_t k_q[kGossKvPageTokens * kGossKvPageHeadDim];  // 16,384 B (offset 0)
    __half k_d[kGossKvPageTokens * 8];                   //  1,024 B (offset 16,384)
    int8_t v_q8[kGossKvPageTokens * kGossKvPageHeadDim]; // 16,384 B (offset 17,408)
    __half v_d[kGossKvPageTokens * 8];                   //  1,024 B (offset 33,792)
};

static_assert(sizeof(GossKvPageQ8Q8) == 34816, "GossKvPageQ8Q8 must be exactly 34 KiB");

// Store K (RMSNorm + partial NeoX RoPE + Q8) and V (Q8) directly into paged VRAM pool.
// write_slots: [n_kv_heads, write_slots_stride] mapping ((pos_start + t) >> 6) - p_write_lo -> vslot.
void goss_launch_gqa_kv_norm_rope_store_paged_q8q8(
    const float *    d_k_proj,
    const float *    d_v_proj,
    const float *    k_norm_w,
    GossKvPageQ8Q8 * d_pool_pages,
    const int32_t *  d_write_slots,
    int              n,
    int              n_kv_heads,
    int              head_dim,
    int              pool_pages_per_head,
    int              pos_start,
    int              p_write_lo,
    int              write_slots_stride,
    hipStream_t      stream);

// Compute FP16 Mean-Key page summaries for newly completed 64-token pages.
// d_build_list: [n_kv_heads, build_stride] of int2(vslot, logical_pid).
// d_kmean:      [n_kv_heads, max_pages, 256] FP16.
void goss_launch_build_page_mean_paged_q8q8(
    const GossKvPageQ8Q8 * d_pool_pages,
    const int2 *           d_build_list,
    __half *               d_kmean,
    int                    n_build_pages,
    int                    n_kv_heads,
    int                    pool_pages_per_head,
    int                    max_pages,
    int                    build_stride,
    hipStream_t            stream);

// Score middle pages [p_start .. p_start + n_mid - 1] independently per query
// token tq in [0..n-1] using FP16 Mean-Key (strictly causal: changing draft
// query tq' has 0.0 ULP effect on query tq's scores or page selection).
// d_scores: [n, n_kv_heads, n_mid] FP32.
void goss_launch_score_pages_meankey(
    const float *  d_q_rope,
    const __half * d_kmean,
    float *        d_scores,
    int            n,
    int            n_heads,
    int            n_kv_heads,
    int            max_pages,
    int            p_start,
    int            n_mid,
    hipStream_t    stream);

// Sparse paged Q8Q8 split-K decode / speculative verify attention (n in [1..8]).
// d_active_pages: [n, n_kv_heads, max_sel_pages] of int2(vslot, logical_pid);
// vslot < 0 denotes padding for queries with fewer active pages than max_sel_pages.
void goss_launch_gqa_attn_paged_q8q8_splitk(
    const float *          d_q_rope,
    const GossKvPageQ8Q8 * d_pool_pages,
    const int2 *           d_active_pages,
    float *                d_attn_out,
    float *                d_splitk_buf,
    int                    n,
    int                    n_heads,
    int                    n_kv_heads,
    int                    pool_pages_per_head,
    int                    pos_start,
    int                    n_sel_pages,
    int                    max_sel_pages,
    hipStream_t            stream);

// Slab-resumable Flash-GQA prefill over paged Q8Q8 KV (BQ=32, BK=64).
// use_f16_pv_pscale=false: PV1 lossless FP32 P@V with 0-way V swizzle (W4A8 / parity).
// use_f16_pv_pscale=true : PV3 per-tile pow2 P-rescaled FP16 v_dot2c_f32_f16 P@V (W4A4).
// When d_page_list != nullptr: reads pages via d_page_list[hkv * list_stride + tile_i] = int2(slot, logical_pid).
// When d_page_list == nullptr: linear slab mode where slot = tile_i, logical_pid = linear_pid_start + tile_i.
void goss_launch_gqa_flash_prefill_paged_q8q8(
    const float *          d_q_rope,
    const GossKvPageQ8Q8 * d_pages,
    const int2 *           d_page_list,
    float *                d_attn_out,
    float *                d_flash_acc,
    int                    n,
    int                    n_heads,
    int                    n_kv_heads,
    int                    pages_stride_per_head,
    int                    n_slab_pages,
    int                    list_stride,
    int                    linear_pid_start,
    int                    pos_start,
    bool                   init_acc,
    bool                   finalize,
    hipStream_t            stream,
    bool                   use_f16_pv_pscale = false);

// GPU Mean-Key Prefill Sparse Top-K page-list builder (PR1: eliminates CPU D2H + nth_element sync).
void goss_launch_prefill_topk_meankey_build_plist(
    const float *          d_scores,
    const int32_t *        d_lp_to_vslot,
    int2 *                 d_page_list,
    int                    n_kv_heads,
    int                    max_pages,
    int                    n_pg,
    int                    loc_lo,
    int                    n_mid,
    int                    k_mid,
    int                    max_sel,
    int                    pad_lp,
    hipStream_t            stream);

} // namespace goss
