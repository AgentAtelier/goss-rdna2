// SPDX-License-Identifier: MIT
#pragma once

// =============================================================================
// goss2_mallard_kv.hpp — Mallard MLA (q4_1 g32) + FP8 Indexer (Top-4,096) +
//                        Absorbed Attention Engine for RX 6800 (gfx1030)
// =============================================================================

#include "goss2_kernels.hpp"
#include "goss2_mallard_format.hpp"
#include "goss2_state_tree.hpp"
#include "goss_common.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace goss2 {

struct MallardLayerWeights {
    uint32_t             rank        = 0u;
    bool                 has_k_scale = false;
    goss::GossTensorView kv_a;    // [r, d_model]
    const __half *       d_k_b = nullptr; // [n_kv_heads, r, nope_dim] FP16
    const __half *       d_v_b = nullptr; // [n_kv_heads, head_dim, r] FP16
    goss::GossTensorView k_rope;  // [n_kv_heads * rope_dim, d_model]
    goss::GossTensorView idx_q;   // [idx_n_heads * idx_head_dim, d_model]
    goss::GossTensorView idx_k;   // [idx_head_dim, d_model]
    goss::GossTensorView k_scale; // [n_kv_heads * head_dim, d_model] (optional)
};

class Goss2MallardWeights {
public:
    Goss2MallardWeights() = default;
    ~Goss2MallardWeights() { release(); }

    Goss2MallardWeights(const Goss2MallardWeights &) = delete;
    Goss2MallardWeights & operator=(const Goss2MallardWeights &) = delete;

    void load(const std::string & path, bool verify_sha256 = true);
    void release() noexcept;

    bool                         loaded() const noexcept { return d_weight_arena_ != nullptr; }
    const G2mlHeader &           header() const noexcept { return header_; }
    const MallardLayerWeights &  layer(uint32_t gqa_idx) const noexcept { return layers_[gqa_idx]; }
    size_t                       weight_arena_bytes() const noexcept { return weight_arena_bytes_; }
    uint64_t                     kv_bytes_per_token() const noexcept {
        return mallard_kv_bytes_per_token(header_.mla_kv_ranks, header_.n_gqa_layers,
                                          header_.n_kv_heads, header_.rope_dim, header_.index_head_dim);
    }
    uint64_t max_layer_record_bytes() const noexcept {
        uint64_t mx = 0ull;
        for (uint32_t i = 0u; i < header_.n_gqa_layers; ++i) {
            const uint64_t b = mallard_mla_record_bytes(header_.mla_kv_ranks[i], header_.n_kv_heads, header_.rope_dim);
            if (b > mx) mx = b;
        }
        return mx;
    }

private:
    G2mlHeader                                           header_{};
    std::vector<G2mlDirEntry>                            entries_;
    std::array<MallardLayerWeights, kMallardMaxGqaLayers> layers_{};
    void *                                               d_weight_arena_     = nullptr;
    size_t                                               weight_arena_bytes_ = 0u;
};

struct MallardKvStats {
    uint64_t prefill_calls        = 0;
    uint64_t prefill_sparse_calls = 0;
    uint64_t decode_dense_calls   = 0;
    uint64_t decode_sparse_calls  = 0;
    size_t   device_arena_bytes   = 0;
    size_t   kv_pool_bytes        = 0;
    size_t   workspace_bytes      = 0;
};

struct MallardLayerCache {
    __half2 * d_latent_dm   = nullptr; // [ctx_len, rank / 32]
    uint8_t * d_latent_qs   = nullptr; // [ctx_len, rank / 2]
    __half2 * d_krope_dm    = nullptr; // [ctx_len, n_kv_heads * 2]
    uint8_t * d_krope_qs    = nullptr; // [ctx_len, n_kv_heads * 32]
    float *   d_s_scale     = nullptr; // [ctx_len, n_kv_heads]
    uint8_t * d_idx_k_fp8   = nullptr; // [ctx_len, index_head_dim]
    __half *  d_idx_k_scale = nullptr; // [ctx_len]
};

class Goss2MallardKv {
public:
    Goss2MallardKv() = default;
    ~Goss2MallardKv() { release(); }

    Goss2MallardKv(const Goss2MallardKv &) = delete;
    Goss2MallardKv & operator=(const Goss2MallardKv &) = delete;

    static size_t compute_workspace_bytes(const G2mlHeader & h, uint32_t ctx_len,
                                          uint32_t max_ub, uint32_t max_verify_n) noexcept;

    void init(const Goss2MallardWeights & weights,
              uint32_t ctx_len, uint32_t max_ub, uint32_t max_verify_n);
    void release() noexcept;

    NodeId   create_root();
    NodeId   fork(NodeId src);
    uint32_t seq_len(NodeId id) const noexcept;
    void     prepare_append(NodeId id, uint32_t n_tokens);
    void     rollback(NodeId id, uint32_t new_seq_len);
    void     release_node(NodeId id);

    void set_dsa_enabled(bool enable) noexcept { dsa_enabled_ = enable; }
    bool dsa_enabled() const noexcept { return dsa_enabled_; }
    void set_idx_int8(bool enable) noexcept { idx_int8_ = enable; }
    bool idx_int8() const noexcept { return idx_int8_; }
    void set_block_topk(uint32_t blk) noexcept { block_topk_ = (blk >= 8u) ? 8u : 1u; }
    uint32_t block_topk() const noexcept { return block_topk_; }
    bool all_linears_w8() const noexcept;

    void store_and_attend(uint32_t gqa_idx, NodeId id,
                          const float * d_q_rope, const float * d_k_norm_eff,
                          const goss::GossTensorView * fallback_k_scale,
                          const int32_t * d_ahi, const int32_t * d_alo,
                          const int32_t * d_a8_trunk, int32_t * d_a8_tmp, const float * d_da,
                          float * d_attn_out,
                          uint32_t n, uint32_t pos_start,
                          bool is_nl4_trunk, bool force_exact_gemm_w4,
                          hipStream_t stream,
                          bool a8_pre_unpacked = false);

    const MallardLayerCache & layer_cache(uint32_t gqa_idx) const noexcept { return caches_[gqa_idx]; }
    const MallardKvStats &    stats() const noexcept { return stats_; }
    void reset_stats() noexcept {
        const size_t arena_b = stats_.device_arena_bytes;
        const size_t pool_b  = stats_.kv_pool_bytes;
        const size_t ws_b    = stats_.workspace_bytes;
        stats_ = {};
        stats_.device_arena_bytes = arena_b;
        stats_.kv_pool_bytes      = pool_b;
        stats_.workspace_bytes    = ws_b;
    }

private:
    const Goss2MallardWeights * weights_ = nullptr;
    bool     initialized_  = false;
    bool     dsa_enabled_  = true;
    bool     idx_int8_     = false;
    uint32_t block_topk_   = 1u;
    uint32_t ctx_len_      = 0u;
    uint32_t max_ub_       = 0u;
    uint32_t max_verify_n_ = 8u;
    uint32_t q_sub_max_    = 16u;
    uint32_t max_rank_     = 1024u;

    NodeId                                next_node_id_ = 1u;
    NodeId                                owner_node_   = kInvalidNode;
    std::unordered_map<NodeId, uint32_t>  node_seq_len_;
    std::unordered_map<NodeId, uint8_t>   node_frozen_;

    void *                                           d_arena_ = nullptr;
    std::array<MallardLayerCache, kMallardMaxGqaLayers> caches_{};

    // Shared workspace pointers inside d_arena_
    float *   d_k_pre_   = nullptr; // [max_ub, 1024]
    float *   d_c_       = nullptr; // [max_ub, max_rank]
    float *   d_kr_raw_  = nullptr; // [max_ub, 256]
    float *   d_ki_raw_  = nullptr; // [max_ub, 128]
    float *   d_qi_      = nullptr; // [max_ub, 4 * 128]
    float *   d_q_abs_   = nullptr; // [q_sub_max, 24 * max_rank]
    float *   d_o_abs_   = nullptr; // [q_sub_max, 24 * max_rank]
    float *   d_scores_  = nullptr; // [q_sub_max, ctx_len]
    int32_t *  d_sel_idx_   = nullptr; // [q_sub_max, index_topk]
    int32_t *  d_sel_cnt_   = nullptr; // [q_sub_max]
    uint32_t * d_topk_hist_ = nullptr; // [max_verify_n, 32, 256]
    uint32_t * d_topk_meta_ = nullptr; // [max_verify_n, 128]
    float *    d_splitk_    = nullptr; // [max_verify_n, 24, 32, 2 + max_rank]

    MallardKvStats stats_{};
};

} // namespace goss2
