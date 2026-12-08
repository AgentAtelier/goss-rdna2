// SPDX-License-Identifier: MIT
#pragma once

// =============================================================================
// goss2_kv_substrate.hpp — Unified Paged-Semantic KV Substrate on RX 6800
//
// Clean-sheet GPU implementation of Pillar 2:
//   - Single CowStateTree owns all logical branches and PhysicalPageIds
//   - Per-(gqa_layer, kv_head) VRAM hot pools keyed by PhysicalPageId
//     (forked branches share the exact same VRAM slots with 0 duplication)
//   - Lazy Host-RAM physical page store + FP16 Mean-Key host mirror (CoW-safe)
//   - Unified Prefill with Resident-Page Reuse (attends resident VRAM pages in
//     place at 0 H2D; streams only cold pages via double-buffered 4K slabs)
//   - Dual-plane SDMA prefetch behind [3xGDN -> 1xGQA] gated by SdmaShadowRing
// =============================================================================

#include "goss2_hw.hpp"
#include "goss2_sdma_ring.hpp"
#include "goss2_state_tree.hpp"
#include "kernels_paged_kv.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <vector>

namespace goss2 {

enum class PrefillFlushMode : uint8_t {
    StockSync = 0, // Blocking per-page D2H + hipStreamSynchronize(compute_stream)
    AsyncSdma = 1, // Coalesced D2H on stream_sdma_ with per-layer pinned bounce + hipEvent fences
    LazyEvict = 2  // Defer D2H while pages stay resident; flush victims strictly before overwrite (Tier A default)
};

enum class PrefillPvMode : uint8_t {
    Auto      = 0, // PV3 (f16pv_pscale) on W4A4 prefill chunks; PV1 (fp32pv_opt) on W4A8/guard
    Fp32Opt   = 1, // Always PV1 (lossless FP32 P@V + 0-way V swizzle)
    F16Pscale = 2  // Always PV3 (per-tile pow2 P-rescaled FP16 v_dot2c_f32_f16 P@V)
};

struct KvSubstrateStats {
    uint64_t prefill_calls              = 0;
    uint64_t prefill_inpool_calls       = 0;
    uint64_t prefill_slab_calls         = 0;
    uint64_t prefill_sparse_calls       = 0;
    uint64_t prefill_sparse_skipped_pgs = 0; // head-pages skipped by Mean-Key sparse prefill
    uint64_t prefill_resident_pages     = 0; // head-pages read directly from VRAM (0 H2D!)
    uint64_t prefill_cold_pages         = 0; // head-pages streamed via SDMA slab
    uint64_t prefill_h2d_bytes          = 0;
    uint64_t decode_dense_calls         = 0;
    uint64_t decode_sparse_calls        = 0;
    uint64_t decode_demand_miss_pages   = 0;
    uint64_t decode_demand_h2d_bytes    = 0;
    uint64_t frontier_prefetched_pages  = 0;
    uint64_t recycled_slot_syncs        = 0;
    uint64_t cow_tail_page_copies       = 0;
    uint64_t kmean_branch_refreshes     = 0;
    uint64_t host_cold_bytes_alloc      = 0;
    uint64_t flush_d2h_bytes            = 0;
    uint64_t flush_d2h_calls            = 0;
    uint64_t flush_evict_d2h_pages      = 0;
    uint64_t prefill_gpu_topk_calls     = 0;
    uint64_t prefill_cpu_topk_calls     = 0;
    size_t   device_arena_bytes         = 0;
};

class Goss2KvSubstrate {
public:
    Goss2KvSubstrate() = default;
    ~Goss2KvSubstrate() { release(); }

    Goss2KvSubstrate(const Goss2KvSubstrate &) = delete;
    Goss2KvSubstrate & operator=(const Goss2KvSubstrate &) = delete;

    void init(const ModelGeometry & geom,
              uint32_t ctx_len, uint32_t pool_tokens, uint32_t active_tokens,
              uint32_t max_ub, uint32_t max_verify_n,
              uint64_t sdma_ring_bytes,
              bool enable_resident_reuse = true,
              bool all_pages_parity = false,
              uint32_t sparse_prefill_tokens = 0,
              uint32_t n_kv_spaces = 0);

    void set_sparse_prefill_tokens(uint32_t tokens) noexcept {
        sparse_prefill_pages_ = (tokens > 0u)
            ? std::min(pool_pages_, std::max(kSinkPages + kPrefillLocalPages,
                                             (tokens + page_tokens_ - 1u) / page_tokens_))
            : 0u;
    }
    uint32_t sparse_prefill_pages() const noexcept { return sparse_prefill_pages_; }
    void set_active_tokens(uint32_t tokens) noexcept {
        if (!initialized_) return;
        active_pages_ = std::min(pool_pages_, std::max(kSinkPages + kLocalPages,
                                                       (tokens + page_tokens_ - 1u) / page_tokens_));
        std::fill(has_frontier_.begin(), has_frontier_.end(), 0);
        std::fill(lp_vslot_dirty_.begin(), lp_vslot_dirty_.end(), 1);
    }
    uint32_t active_tokens() const noexcept { return active_pages_ * page_tokens_; }
    void     set_all_pages_parity(bool enable) noexcept { all_pages_parity_ = enable; }
    bool     all_pages_parity() const noexcept { return all_pages_parity_; }
    void     set_flash6(bool enable) noexcept { flash6_ = enable; }
    bool     flash6() const noexcept { return flash6_; }
    void     set_shared_topk(bool enable) noexcept { shared_topk_ = enable; }
    bool     shared_topk() const noexcept { return shared_topk_; }
    void     set_anchored_topk(bool enable) noexcept { anchored_topk_ = enable; }
    bool     anchored_topk() const noexcept { return anchored_topk_; }
    void     set_gpu_scatter(bool enable) noexcept { gpu_scatter_ = enable; }
    bool     gpu_scatter() const noexcept { return gpu_scatter_; }
    void     set_gpu_topk(bool enable) noexcept { gpu_topk_ = enable; }
    bool     gpu_topk() const noexcept { return gpu_topk_; }
    void     set_async_sdma_kv(bool enable) noexcept { async_sdma_kv_ = enable; }
    bool     async_sdma_kv() const noexcept { return async_sdma_kv_; }
    void     set_prefetch_max_per_head(uint32_t k) noexcept { prefetch_max_per_head_ = k; }
    uint32_t prefetch_max_per_head() const noexcept { return prefetch_max_per_head_; }
    void     set_miss_chunk_pages(uint32_t p) noexcept { miss_chunk_pages_ = (p > 0u) ? p : 1u; }
    uint32_t miss_chunk_pages() const noexcept { return miss_chunk_pages_; }
    void     set_prefill_flush_mode(PrefillFlushMode m) noexcept { prefill_flush_mode_ = m; }
    PrefillFlushMode prefill_flush_mode() const noexcept { return prefill_flush_mode_; }
    void     set_gpu_prefill_topk(bool enable) noexcept { gpu_prefill_topk_ = enable; }
    bool     gpu_prefill_topk() const noexcept { return gpu_prefill_topk_; }

    void release() noexcept;

    // CoW StateTree lifecycle (all 16 GQA layers share one physical page topology).
    NodeId   create_root() { return tree_.create_root(); }
    NodeId   fork(NodeId src);
    uint32_t seq_len(NodeId id) const noexcept { return tree_.seq_len(id); }
    uint32_t live_physical_pages() const noexcept { return tree_.live_physical_pages(); }

    // Prepare a node for appending `n` new tokens: performs CoW tail-page copy
    // across all 16 GQA layers if appending into a shared partial page.
    void prepare_append(NodeId id, uint32_t n_tokens, hipStream_t stream);

    // Sync GPU Mean-Key index (`d_kmean`) for `id` when switching branches or
    // after rollback (only uploads logical pages whose PhysPageId changed).
    void sync_branch_meankeys(NodeId id, hipStream_t stream);
    void sync_branch_meankeys_layer(uint32_t gqa_idx, NodeId id, hipStream_t stream);

    // Rollback a branch to `new_seq_len` (reclaims unreferenced physical pages + VRAM slots).
    uint32_t rollback(NodeId id, uint32_t new_seq_len, GdnSnapId snap);

    // Destroy a branch and reclaim unreferenced physical pages + VRAM slots.
    uint32_t release_node(NodeId id);

    // Dual-plane SDMA frontier prefetch behind [3xGDN -> 1xGQA].
    void prefetch_for_block(uint32_t gqa_idx, NodeId id, uint32_t n, uint32_t pos_start);

    // Store newly computed K/V into paged VRAM pool, flush completed pages to
    // host cold store + Mean-Key mirror, and execute unified prefill or decode attention.
    // Returns true if compute_stream was synchronized on host during this call (meaning
    // all prior work on compute_stream, including pre-GQA aux consumers, has retired).
    bool store_and_attend(uint32_t gqa_idx, NodeId id,
                          const float * d_q_rope, const float * d_k_proj, const float * d_v_proj,
                          const float * k_norm_w, float * d_attn_out, float * d_splitk_buf,
                          uint32_t n, uint32_t pos_start,
                          const MacroBlockStep & step,
                          hipStream_t compute_stream,
                          bool use_f16_pv_pscale = false);

    const KvSubstrateStats & stats() const noexcept { return stats_; }
    void reset_stats() noexcept {
        const size_t dev_b = stats_.device_arena_bytes;
        const uint64_t cold_b = stats_.host_cold_bytes_alloc;
        stats_ = {};
        stats_.device_arena_bytes    = dev_b;
        stats_.host_cold_bytes_alloc = cold_b;
    }

    // Reset VRAM hot-pool residency & frontier state for exact-matched A/B replay.
    // Requires seq_len(id) to be a multiple of page_tokens (all pages flushed to cold store).
    void reset_vram_pools_for_replay(NodeId id);

    const CowStateTree & tree() const noexcept { return tree_; }
    const SdmaShadowRing & sdma_ring() const noexcept { return sdma_ring_; }

private:
    static constexpr uint32_t kSinkPages          = 4;
    static constexpr uint32_t kLocalPages         = 16;
    static constexpr uint32_t kPrefillLocalPages  = 32;   // 2,048 tok exact local window in sparse prefill
    static constexpr uint32_t kSlabPages          = 64;   // 4,096 tok/slab (8.5 MiB)
    static constexpr uint32_t kColdChunkPages     = 64;   // 2.125 MiB lazy host chunks
    static constexpr uint32_t kFrontierK          = 32;
    static constexpr uint32_t kMaxPrefetchPerHead = 16;
    static constexpr uint32_t kMaxVerifyN         = 8;

    goss::GossKvPageQ8Q8 * pool_layer_ptr(uint32_t gqa_idx) const noexcept {
        return d_pool_ + static_cast<size_t>(gqa_idx) * n_kv_ * pool_pages_;
    }
    goss::GossKvPageQ8Q8 * pool_slot_ptr(uint32_t gqa_idx, uint32_t hkv, int32_t vslot) const noexcept {
        return pool_layer_ptr(gqa_idx) + static_cast<size_t>(hkv) * pool_pages_ + static_cast<size_t>(vslot);
    }
    __half * kmean_layer_ptr(uint32_t gqa_idx) const noexcept {
        return d_kmean_ + static_cast<size_t>(gqa_idx) * n_kv_ * max_pages_ * head_dim_;
    }
    int32_t * lp_vslot_layer_ptr(uint32_t gqa_idx) const noexcept {
        return d_lp_to_vslot_ + static_cast<size_t>(gqa_idx) * n_kv_ * max_pages_;
    }
    int32_t * host_lp_vslot_layer_ptr(uint32_t gqa_idx) const noexcept {
        return h_lp_to_vslot_ + static_cast<size_t>(gqa_idx) * n_kv_ * max_pages_;
    }

    goss::GossKvPageQ8Q8 * ensure_cold_page(uint32_t gqa_idx, uint32_t hkv, PhysPageId phys);
    const goss::GossKvPageQ8Q8 * get_cold_page(uint32_t gqa_idx, uint32_t hkv, PhysPageId phys) const noexcept;
    __half * ensure_host_kmean(uint32_t gqa_idx, uint32_t hkv, PhysPageId phys);
    const __half * get_host_kmean(uint32_t gqa_idx, uint32_t hkv, PhysPageId phys) const noexcept;

    struct MissPage { uint32_t hkv; PhysPageId phys; int32_t vslot; uint32_t lp; };
    struct PendingD2h {
        bool                    active = false;
        uint32_t                cnt    = 0;
        std::vector<PhysPageId> phys; // [n_kv * cnt]
        std::vector<uint32_t>   lps;  // [cnt]
    };
    struct VictimFlush {
        uint32_t   hkv;
        PhysPageId phys;
        int32_t    vslot;
        uint32_t   lp;
    };

    int2 * d_mean_plist_layer_ptr(uint32_t gqa_idx) const noexcept {
        return d_mean_plist_ + static_cast<size_t>(gqa_idx) * n_kv_ * w_cap_;
    }
    int2 * h_mean_plist_layer_ptr(uint32_t gqa_idx) const noexcept {
        return h_mean_plist_ + static_cast<size_t>(gqa_idx) * n_kv_ * w_cap_;
    }
    goss::GossKvPageQ8Q8 * h_d2h_layer_ptr(uint32_t gqa_idx) const noexcept {
        return h_sdma_d2h_layer_ + static_cast<size_t>(gqa_idx) * layer_d2h_pages_;
    }
    __half * h_kmean_layer_ptr(uint32_t gqa_idx) const noexcept {
        return h_kmean_bounce_layer_ + static_cast<size_t>(gqa_idx) * layer_kmean_elems_;
    }

    void drain_pending_d2h(uint32_t gqa_idx);
    void drain_all_pending_d2h();
    void flush_victims(uint32_t gqa_idx, const std::vector<VictimFlush> & victims, hipStream_t stream);
    void flush_all_unflushed_for_node(NodeId id, hipStream_t stream);

    void evict_physical_everywhere(PhysPageId phys) noexcept;
    void load_single_page_from_cold(uint32_t gqa_idx, uint32_t hkv, PhysPageId phys,
                                    int32_t vslot, hipStream_t stream);
    void load_miss_pages(uint32_t gqa_idx, const std::vector<MissPage> & misses,
                         uint32_t recycled_writes, const MacroBlockStep * step,
                         uint32_t verify_n, bool count_decode_stats,
                         bool & synced_compute, hipStream_t stream);
    void flush_completed_pages(uint32_t gqa_idx, NodeId id,
                               uint32_t p_lo, uint32_t p_hi, hipStream_t stream);

    void attend_prefill(uint32_t gqa_idx, NodeId id,
                        const float * d_q_rope, float * d_attn_out,
                        uint32_t n, uint32_t pos_start,
                        uint32_t p_write_lo, uint32_t p_write_hi,
                        hipStream_t stream,
                        bool use_f16_pv_pscale);

    void attend_prefill_sparse(uint32_t gqa_idx, NodeId id,
                               const float * d_q_rope, float * d_attn_out,
                               uint32_t n, uint32_t pos_start,
                               uint32_t p_write_lo, uint32_t p_write_hi,
                               hipStream_t stream,
                               bool use_f16_pv_pscale);

    bool attend_decode_or_verify(uint32_t gqa_idx, NodeId id,
                                 const float * d_q_rope, float * d_attn_out, float * d_splitk_buf,
                                 uint32_t n, uint32_t pos_start,
                                 const MacroBlockStep & step,
                                 hipStream_t stream);

    bool     initialized_          = false;
    bool     enable_resident_reuse_ = true;
    bool     all_pages_parity_     = false;
    bool     flash6_               = true;  // BW-1: default 6-warp LDS FlashDecoding (--no-flash6 opt-out)
    bool     shared_topk_          = false; // BW-5: opt-in shared Top-K (non-causal, rejected on KLD)
    bool     anchored_topk_        = false; // BW-5: opt-in causal anchored Top-K (tq=0 selects, tq>0 causal reuse)
    bool     gpu_scatter_          = true;  // BW-5 lossless: default coalesced H2D + GPU page scatter (--no-gpu-scatter opt-out)
    bool     gpu_topk_             = false; // M0: zero-sync GPU radix Top-K + page-list builder (--gpu-topk)
    bool     async_sdma_kv_        = true;  // D2: double-buffered async SDMA miss load + coalesced event-fenced prefetch
    uint32_t prefetch_max_per_head_ = 0u;   // D2: default 0 (opt-in via set_prefetch_max_per_head)
    uint32_t miss_chunk_pages_     = 64u;
    PrefillFlushMode prefill_flush_mode_ = PrefillFlushMode::LazyEvict;
    bool     gpu_prefill_topk_     = true;
    size_t   wslots_stride_        = 0;
    size_t   w_cap_                = 0;
    size_t   layer_d2h_pages_      = 0;
    size_t   layer_kmean_elems_    = 0;

    uint32_t n_gqa_       = 0;
    uint32_t n_heads_     = 0;
    uint32_t n_kv_        = 0;
    uint32_t head_dim_    = 0;
    uint32_t page_tokens_ = 64;
    uint32_t max_pages_            = 0;
    uint32_t pool_pages_           = 0;
    uint32_t active_pages_         = 0;
    uint32_t sparse_prefill_pages_ = 0;
    uint32_t max_ub_               = 0;
    uint32_t max_verify_n_ = 8;

    CowStateTree              tree_{64};
    SdmaShadowRing            sdma_ring_{};
    std::vector<VramPagePool> pools_; // [n_gqa * n_kv] keyed by PhysPageId
    uint64_t                  lru_stamp_ = 0;

    // Lazy Host-RAM cold store indexed by [gqa * n_kv + hkv][phys / kColdChunkPages]
    std::vector<std::vector<std::unique_ptr<goss::GossKvPageQ8Q8[]>>> cold_chunks_;
    std::vector<std::vector<uint8_t>>                                 cold_valid_;
    // Lazy Host-RAM FP16 Mean-Key mirror indexed by [gqa * n_kv + hkv][phys / kColdChunkPages]
    std::vector<std::vector<std::unique_ptr<__half[]>>>               kmean_chunks_;
    // Tracks which PhysPageId currently occupies d_kmean[gqa][p] for branch-switch sync.
    std::vector<PhysPageId>                                           gpu_kmean_phys_; // [n_gqa * max_pages]

    // Frontier tracking for GDN-shadowed SDMA prefetch (keyed by PhysPageId!)
    std::vector<std::vector<PhysPageId>> prev_topk_;
    std::vector<std::vector<PhysPageId>> frontier_phys_;
    std::vector<uint8_t>                 has_frontier_;
    std::vector<uint8_t>                 prefetch_pending_;
    std::vector<uint32_t>                prefetch_recycled_cnt_;
    std::vector<uint32_t>                prefetch_count_;
    std::vector<uint8_t>                 prefetch_coalesced_;

    // Single contiguous GPU KV arena
    void *                  d_arena_        = nullptr;
    goss::GossKvPageQ8Q8 *  d_pool_         = nullptr;
    __half *                d_kmean_        = nullptr;
    goss::GossKvPageQ8Q8 *  d_slab_buf_[2]  = {nullptr, nullptr};
    int2 *                  d_slab_plist_[2] = {nullptr, nullptr};
    float *                 d_flash_acc_    = nullptr;
    float *                 d_scores_       = nullptr;
    int2 *                  d_page_list_    = nullptr;
    int32_t *               d_write_slots_  = nullptr;
    int32_t *               d_lp_to_vslot_  = nullptr;
    int2 *                  d_mean_plist_   = nullptr;

    // Pinned host bounce buffers (~19 MiB total -> zero runtime GTT creep)
    goss::GossKvPageQ8Q8 *  h_sdma_h2d_[2]   = {nullptr, nullptr};
    goss::GossKvPageQ8Q8 *  h_sdma_d2h_      = nullptr;
    goss::GossKvPageQ8Q8 *  h_sdma_d2h_layer_ = nullptr;
    int2 *                  h_slab_plist_[2] = {nullptr, nullptr};
    float *                 h_scores_        = nullptr;
    int2 *                  h_page_list_     = nullptr;
    int32_t *               h_write_slots_   = nullptr;
    __half *                h_kmean_bounce_  = nullptr;
    __half *                h_kmean_bounce_layer_ = nullptr;
    int32_t *               h_lp_to_vslot_   = nullptr;
    int2 *                  h_mean_plist_    = nullptr;

    // GPU Top-K logical-to-vslot table residency cache per GQA layer
    std::vector<uint8_t>    lp_vslot_dirty_;
    std::vector<NodeId>     lp_vslot_node_;
    std::vector<uint32_t>   lp_vslot_synced_pages_;

    // Dedicated async SDMA stream & sync events
    hipStream_t             stream_sdma_       = nullptr;
    hipEvent_t              ev_h2d_free_[2]    = {nullptr, nullptr};
    hipEvent_t              ev_slab_ready_[2]  = {nullptr, nullptr};
    hipEvent_t              ev_slab_consumed_[2] = {nullptr, nullptr};
    hipEvent_t              ev_plist_h2d_done_ = nullptr;
    std::vector<hipEvent_t> ev_wslots_h2d_done_;
    std::vector<hipEvent_t> ev_lp_h2d_done_;
    std::vector<hipEvent_t> ev_gqa_done_;
    std::vector<hipEvent_t> ev_mean_plist_done_;
    std::vector<hipEvent_t> ev_kv_written_;
    std::vector<hipEvent_t> ev_d2h_done_;
    std::vector<PendingD2h> pending_d2h_;
    std::vector<std::vector<uint32_t>> slot_to_lp_;

    std::vector<int32_t>    scratch_idx_;
    KvSubstrateStats        stats_{};
};

} // namespace goss2
