// SPDX-License-Identifier: MIT
#include "goss2_kv_substrate.hpp"
#include "goss2_kernels.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace goss2 {

void Goss2KvSubstrate::init(const ModelGeometry & geom,
                            uint32_t ctx_len, uint32_t pool_tokens, uint32_t active_tokens,
                            uint32_t max_ub, uint32_t max_verify_n,
                            uint64_t sdma_ring_bytes,
                            bool enable_resident_reuse,
                            bool all_pages_parity,
                            uint32_t sparse_prefill_tokens,
                            uint32_t n_kv_spaces) {
    release();

    n_gqa_                 = (n_kv_spaces > 0u) ? n_kv_spaces : geom.n_gqa_layers();
    n_heads_               = geom.n_heads;
    n_kv_                  = geom.n_kv_heads;
    head_dim_              = geom.head_dim;
    page_tokens_           = geom.page_tokens;
    max_ub_                = std::max(1u, max_ub);
    max_verify_n_          = std::min(kMaxVerifyN, std::max(1u, max_verify_n));
    enable_resident_reuse_ = enable_resident_reuse;
    all_pages_parity_      = all_pages_parity;

    max_pages_    = (ctx_len + page_tokens_ - 1u) / page_tokens_;
    pool_pages_   = std::min(max_pages_, std::max(1u, (pool_tokens + page_tokens_ - 1u) / page_tokens_));
    active_pages_ = std::min(pool_pages_, std::max(kSinkPages + kLocalPages,
                                                   (active_tokens + page_tokens_ - 1u) / page_tokens_));
    set_sparse_prefill_tokens(sparse_prefill_tokens);

    tree_ = CowStateTree(page_tokens_);
    sdma_ring_.init(sdma_ring_bytes, sizeof(goss::GossKvPageQ8Q8));

    const size_t n_heads_total = static_cast<size_t>(n_gqa_) * n_kv_;
    pools_.resize(n_heads_total);
    for (auto & p : pools_) p.init(pool_pages_);
    cold_chunks_.clear();
    cold_chunks_.resize(n_heads_total);
    cold_valid_.clear();
    cold_valid_.resize(n_heads_total);
    kmean_chunks_.clear();
    kmean_chunks_.resize(n_heads_total);
    gpu_kmean_phys_.assign(static_cast<size_t>(n_gqa_) * max_pages_, kInvalidPhysPage);

    prev_topk_.assign(n_heads_total, {});
    frontier_phys_.assign(n_heads_total, {});
    has_frontier_.assign(n_gqa_, 0);
    prefetch_pending_.assign(n_gqa_, 0);
    prefetch_recycled_cnt_.assign(n_gqa_, 0);
    prefetch_count_.assign(n_gqa_, 0);
    prefetch_coalesced_.assign(n_gqa_, 0);
    lp_vslot_dirty_.assign(n_gqa_, 1);
    lp_vslot_node_.assign(n_gqa_, kInvalidNode);
    lp_vslot_synced_pages_.assign(n_gqa_, 0);
    scratch_idx_.resize(max_pages_);
    lru_stamp_ = 0;

    // Compute single contiguous GPU KV arena layout (all 256-byte aligned).
    const size_t w_cap        = static_cast<size_t>(max_ub_) / page_tokens_ + 3u;
    w_cap_                    = w_cap;
    wslots_stride_            = static_cast<size_t>(n_kv_) * w_cap;
    const size_t d2h_cap_pgs  = std::max<size_t>(w_cap, 16u);
    layer_d2h_pages_          = static_cast<size_t>(n_kv_) * d2h_cap_pgs;
    layer_kmean_elems_        = static_cast<size_t>(n_kv_) * d2h_cap_pgs * head_dim_;
    const size_t pool_bytes   = align256(n_heads_total * pool_pages_ * sizeof(goss::GossKvPageQ8Q8));
    const size_t kmean_bytes  = align256(n_heads_total * max_pages_ * head_dim_ * sizeof(__half));
    const size_t slab_bytes   = align256(2ull * n_kv_ * kSlabPages * sizeof(goss::GossKvPageQ8Q8));
    const size_t splist_bytes = align256(2ull * n_kv_ * kSlabPages * sizeof(int2));
    const size_t acc_bytes    = align256(static_cast<size_t>(max_ub_) * n_heads_ * 258u * sizeof(float));
    const size_t scores_bytes = align256(static_cast<size_t>(max_verify_n_) * n_kv_ * max_pages_ * sizeof(float));
    const size_t plist_bytes  = align256(static_cast<size_t>(max_verify_n_) * n_kv_ * max_pages_ * sizeof(int2));
    const size_t wslots_bytes = align256(wslots_stride_ * sizeof(int32_t));
    const size_t lpvslot_bytes = align256(n_heads_total * max_pages_ * sizeof(int32_t));
    const size_t mplist_bytes = align256(static_cast<size_t>(n_gqa_) * n_kv_ * w_cap * sizeof(int2));
    const size_t total_bytes  = pool_bytes + kmean_bytes + slab_bytes + splist_bytes
                              + acc_bytes + scores_bytes + plist_bytes + wslots_bytes
                              + lpvslot_bytes + mplist_bytes;

    HIP_CHECK(hipMalloc(&d_arena_, total_bytes));
    HIP_CHECK(hipMemset(d_arena_, 0, total_bytes));

    uint8_t * ptr = static_cast<uint8_t *>(d_arena_);
    d_pool_         = reinterpret_cast<goss::GossKvPageQ8Q8 *>(ptr); ptr += pool_bytes;
    d_kmean_        = reinterpret_cast<__half *>(ptr);               ptr += kmean_bytes;
    d_slab_buf_[0]  = reinterpret_cast<goss::GossKvPageQ8Q8 *>(ptr);
    d_slab_buf_[1]  = d_slab_buf_[0] + static_cast<size_t>(n_kv_) * kSlabPages; ptr += slab_bytes;
    d_slab_plist_[0] = reinterpret_cast<int2 *>(ptr);
    d_slab_plist_[1] = d_slab_plist_[0] + static_cast<size_t>(n_kv_) * kSlabPages; ptr += splist_bytes;
    d_flash_acc_    = reinterpret_cast<float *>(ptr);                ptr += acc_bytes;
    d_scores_       = reinterpret_cast<float *>(ptr);                ptr += scores_bytes;
    d_page_list_    = reinterpret_cast<int2 *>(ptr);                 ptr += plist_bytes;
    d_write_slots_  = reinterpret_cast<int32_t *>(ptr);              ptr += wslots_bytes;
    d_lp_to_vslot_  = reinterpret_cast<int32_t *>(ptr);              ptr += lpvslot_bytes;
    d_mean_plist_   = reinterpret_cast<int2 *>(ptr);                 ptr += mplist_bytes;

    const size_t slab_h_bytes = static_cast<size_t>(n_kv_) * kSlabPages * sizeof(goss::GossKvPageQ8Q8);
    const size_t d2h_bytes    = layer_d2h_pages_ * sizeof(goss::GossKvPageQ8Q8);
    for (int b = 0; b < 2; ++b) {
        HIP_CHECK(hipHostMalloc(&h_sdma_h2d_[b], slab_h_bytes));
        HIP_CHECK(hipHostMalloc(&h_slab_plist_[b], static_cast<size_t>(n_kv_) * kSlabPages * sizeof(int2)));
    }
    HIP_CHECK(hipHostMalloc(&h_sdma_d2h_, d2h_bytes));
    HIP_CHECK(hipHostMalloc(&h_sdma_d2h_layer_, static_cast<size_t>(n_gqa_) * d2h_bytes));
    HIP_CHECK(hipHostMalloc(&h_scores_, scores_bytes));
    HIP_CHECK(hipHostMalloc(&h_page_list_, plist_bytes));
    HIP_CHECK(hipHostMalloc(&h_write_slots_, static_cast<size_t>(n_gqa_) * wslots_stride_ * sizeof(int32_t)));
    HIP_CHECK(hipHostMalloc(&h_kmean_bounce_, layer_kmean_elems_ * sizeof(__half)));
    HIP_CHECK(hipHostMalloc(&h_kmean_bounce_layer_, static_cast<size_t>(n_gqa_) * layer_kmean_elems_ * sizeof(__half)));
    HIP_CHECK(hipHostMalloc(&h_lp_to_vslot_, lpvslot_bytes));
    HIP_CHECK(hipHostMalloc(&h_mean_plist_, static_cast<size_t>(n_gqa_) * n_kv_ * w_cap * sizeof(int2)));

    HIP_CHECK(hipStreamCreateWithFlags(&stream_sdma_, hipStreamNonBlocking));
    for (int b = 0; b < 2; ++b) {
        HIP_CHECK(hipEventCreateWithFlags(&ev_h2d_free_[b], hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&ev_slab_ready_[b], hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&ev_slab_consumed_[b], hipEventDisableTiming));
    }
    HIP_CHECK(hipEventCreateWithFlags(&ev_plist_h2d_done_, hipEventDisableTiming));
    ev_wslots_h2d_done_.resize(n_gqa_, nullptr);
    ev_lp_h2d_done_.resize(n_gqa_, nullptr);
    ev_gqa_done_.resize(n_gqa_, nullptr);
    ev_mean_plist_done_.resize(n_gqa_, nullptr);
    ev_kv_written_.resize(n_gqa_, nullptr);
    ev_d2h_done_.resize(n_gqa_, nullptr);
    pending_d2h_.assign(n_gqa_, {});
    slot_to_lp_.assign(n_heads_total, std::vector<uint32_t>(pool_pages_, kInvalidPhysPage));
    for (uint32_t i = 0; i < n_gqa_; ++i) {
        HIP_CHECK(hipEventCreateWithFlags(&ev_wslots_h2d_done_[i], hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&ev_lp_h2d_done_[i], hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&ev_gqa_done_[i], hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&ev_mean_plist_done_[i], hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&ev_kv_written_[i], hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&ev_d2h_done_[i], hipEventDisableTiming));
    }

    stats_ = {};
    stats_.device_arena_bytes = total_bytes;
    initialized_ = true;
}

void Goss2KvSubstrate::release() noexcept {
    if (!initialized_) return;
    if (stream_sdma_) {
        (void)hipStreamSynchronize(stream_sdma_);
        (void)hipStreamDestroy(stream_sdma_);
        stream_sdma_ = nullptr;
    }
    for (int b = 0; b < 2; ++b) {
        if (ev_h2d_free_[b])      { (void)hipEventDestroy(ev_h2d_free_[b]);      ev_h2d_free_[b] = nullptr; }
        if (ev_slab_ready_[b])    { (void)hipEventDestroy(ev_slab_ready_[b]);    ev_slab_ready_[b] = nullptr; }
        if (ev_slab_consumed_[b]) { (void)hipEventDestroy(ev_slab_consumed_[b]); ev_slab_consumed_[b] = nullptr; }
        if (h_sdma_h2d_[b])       { (void)hipHostFree(h_sdma_h2d_[b]);           h_sdma_h2d_[b] = nullptr; }
        if (h_slab_plist_[b])     { (void)hipHostFree(h_slab_plist_[b]);         h_slab_plist_[b] = nullptr; }
    }
    if (ev_plist_h2d_done_) { (void)hipEventDestroy(ev_plist_h2d_done_); ev_plist_h2d_done_ = nullptr; }
    for (auto & ev : ev_wslots_h2d_done_) {
        if (ev) (void)hipEventDestroy(ev);
    }
    ev_wslots_h2d_done_.clear();
    for (auto & ev : ev_lp_h2d_done_) {
        if (ev) (void)hipEventDestroy(ev);
    }
    ev_lp_h2d_done_.clear();
    for (auto & ev : ev_gqa_done_) {
        if (ev) (void)hipEventDestroy(ev);
    }
    ev_gqa_done_.clear();
    for (auto & ev : ev_mean_plist_done_) {
        if (ev) (void)hipEventDestroy(ev);
    }
    ev_mean_plist_done_.clear();
    for (auto & ev : ev_kv_written_) {
        if (ev) (void)hipEventDestroy(ev);
    }
    ev_kv_written_.clear();
    for (auto & ev : ev_d2h_done_) {
        if (ev) (void)hipEventDestroy(ev);
    }
    ev_d2h_done_.clear();
    pending_d2h_.clear();
    slot_to_lp_.clear();
    prefetch_count_.clear();
    prefetch_coalesced_.clear();
    if (h_sdma_d2h_)           { (void)hipHostFree(h_sdma_d2h_);           h_sdma_d2h_ = nullptr; }
    if (h_sdma_d2h_layer_)     { (void)hipHostFree(h_sdma_d2h_layer_);     h_sdma_d2h_layer_ = nullptr; }
    if (h_scores_)             { (void)hipHostFree(h_scores_);             h_scores_ = nullptr; }
    if (h_page_list_)          { (void)hipHostFree(h_page_list_);          h_page_list_ = nullptr; }
    if (h_write_slots_)        { (void)hipHostFree(h_write_slots_);        h_write_slots_ = nullptr; }
    if (h_kmean_bounce_)       { (void)hipHostFree(h_kmean_bounce_);       h_kmean_bounce_ = nullptr; }
    if (h_kmean_bounce_layer_) { (void)hipHostFree(h_kmean_bounce_layer_); h_kmean_bounce_layer_ = nullptr; }
    if (h_lp_to_vslot_)        { (void)hipHostFree(h_lp_to_vslot_);        h_lp_to_vslot_ = nullptr; }
    if (h_mean_plist_)         { (void)hipHostFree(h_mean_plist_);         h_mean_plist_ = nullptr; }
    d_mean_plist_ = nullptr;
    if (d_arena_)        { (void)hipFree(d_arena_);            d_arena_ = nullptr; }
    cold_chunks_.clear();
    cold_valid_.clear();
    kmean_chunks_.clear();
    pools_.clear();
    lp_vslot_dirty_.clear();
    lp_vslot_node_.clear();
    lp_vslot_synced_pages_.clear();
    initialized_ = false;
}

goss::GossKvPageQ8Q8 * Goss2KvSubstrate::ensure_cold_page(uint32_t gqa_idx, uint32_t hkv, PhysPageId phys) {
    const size_t hidx = static_cast<size_t>(gqa_idx) * n_kv_ + hkv;
    auto & chunks = cold_chunks_[hidx];
    const size_t cidx = phys / kColdChunkPages;
    if (cidx >= chunks.size()) chunks.resize(cidx + 1u);
    if (!chunks[cidx]) {
        chunks[cidx] = std::make_unique<goss::GossKvPageQ8Q8[]>(kColdChunkPages);
        stats_.host_cold_bytes_alloc += kColdChunkPages * sizeof(goss::GossKvPageQ8Q8);
    }
    auto & valid = cold_valid_[hidx];
    if (phys >= valid.size()) valid.resize(static_cast<size_t>(phys) + 1u, 0);
    valid[phys] = 1;
    return &chunks[cidx][phys % kColdChunkPages];
}

const goss::GossKvPageQ8Q8 * Goss2KvSubstrate::get_cold_page(uint32_t gqa_idx, uint32_t hkv, PhysPageId phys) const noexcept {
    const size_t hidx = static_cast<size_t>(gqa_idx) * n_kv_ + hkv;
    const auto & valid = cold_valid_[hidx];
    if (phys >= valid.size() || valid[phys] == 0) return nullptr;
    const auto & chunks = cold_chunks_[hidx];
    const size_t cidx = phys / kColdChunkPages;
    if (cidx >= chunks.size() || !chunks[cidx]) return nullptr;
    return &chunks[cidx][phys % kColdChunkPages];
}

__half * Goss2KvSubstrate::ensure_host_kmean(uint32_t gqa_idx, uint32_t hkv, PhysPageId phys) {
    auto & chunks = kmean_chunks_[static_cast<size_t>(gqa_idx) * n_kv_ + hkv];
    const size_t cidx = phys / kColdChunkPages;
    if (cidx >= chunks.size()) chunks.resize(cidx + 1u);
    if (!chunks[cidx]) {
        chunks[cidx] = std::make_unique<__half[]>(kColdChunkPages * head_dim_);
    }
    return &chunks[cidx][(phys % kColdChunkPages) * head_dim_];
}

const __half * Goss2KvSubstrate::get_host_kmean(uint32_t gqa_idx, uint32_t hkv, PhysPageId phys) const noexcept {
    const auto & chunks = kmean_chunks_[static_cast<size_t>(gqa_idx) * n_kv_ + hkv];
    const size_t cidx = phys / kColdChunkPages;
    if (cidx >= chunks.size() || !chunks[cidx]) return nullptr;
    return &chunks[cidx][(phys % kColdChunkPages) * head_dim_];
}

void Goss2KvSubstrate::drain_pending_d2h(uint32_t gqa_idx) {
    if (gqa_idx >= pending_d2h_.size()) return;
    auto & pd = pending_d2h_[gqa_idx];
    if (!pd.active) return;
    HIP_CHECK(hipEventSynchronize(ev_d2h_done_[gqa_idx]));
    const goss::GossKvPageQ8Q8 * pages_src = h_d2h_layer_ptr(gqa_idx);
    const __half *               km_src    = h_kmean_layer_ptr(gqa_idx);
    for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
        for (uint32_t i = 0; i < pd.cnt; ++i) {
            const PhysPageId phys = pd.phys[static_cast<size_t>(hkv) * pd.cnt + i];
            std::memcpy(ensure_cold_page(gqa_idx, hkv, phys),
                        pages_src + static_cast<size_t>(hkv) * pd.cnt + i,
                        sizeof(goss::GossKvPageQ8Q8));
            std::memcpy(ensure_host_kmean(gqa_idx, hkv, phys),
                        km_src + (static_cast<size_t>(hkv) * pd.cnt + i) * head_dim_,
                        head_dim_ * sizeof(__half));
        }
    }
    pd.active = false;
    pd.cnt    = 0;
}

void Goss2KvSubstrate::drain_all_pending_d2h() {
    for (uint32_t gqa = 0; gqa < n_gqa_; ++gqa) {
        drain_pending_d2h(gqa);
    }
}

void Goss2KvSubstrate::flush_victims(uint32_t gqa_idx, const std::vector<VictimFlush> & victims, hipStream_t stream) {
    if (victims.empty()) return;
    const size_t cap = layer_d2h_pages_;
    for (size_t off = 0; off < victims.size(); off += cap) {
        const size_t cnt = std::min(cap, victims.size() - off);
        for (size_t i = 0; i < cnt; ++i) {
            const auto & v = victims[off + i];
            HIP_CHECK(hipMemcpyAsync(
                h_sdma_d2h_ + i,
                pool_slot_ptr(gqa_idx, v.hkv, v.vslot),
                sizeof(goss::GossKvPageQ8Q8), hipMemcpyDeviceToHost, stream));
            stats_.flush_d2h_bytes += sizeof(goss::GossKvPageQ8Q8);
            ++stats_.flush_d2h_calls;
            if (v.lp < max_pages_ && gpu_kmean_phys_[static_cast<size_t>(gqa_idx) * max_pages_ + v.lp] == v.phys) {
                const __half * d_km = kmean_layer_ptr(gqa_idx)
                                    + (static_cast<size_t>(v.hkv) * max_pages_ + v.lp) * head_dim_;
                HIP_CHECK(hipMemcpyAsync(
                    h_kmean_bounce_ + i * head_dim_,
                    d_km, head_dim_ * sizeof(__half), hipMemcpyDeviceToHost, stream));
                stats_.flush_d2h_bytes += head_dim_ * sizeof(__half);
                ++stats_.flush_d2h_calls;
            }
        }
        HIP_CHECK(hipStreamSynchronize(stream));
        for (size_t i = 0; i < cnt; ++i) {
            const auto & v = victims[off + i];
            std::memcpy(ensure_cold_page(gqa_idx, v.hkv, v.phys),
                        h_sdma_d2h_ + i, sizeof(goss::GossKvPageQ8Q8));
            if (v.lp < max_pages_ && gpu_kmean_phys_[static_cast<size_t>(gqa_idx) * max_pages_ + v.lp] == v.phys) {
                std::memcpy(ensure_host_kmean(gqa_idx, v.hkv, v.phys),
                            h_kmean_bounce_ + i * head_dim_, head_dim_ * sizeof(__half));
            }
        }
    }
    stats_.flush_evict_d2h_pages += victims.size();
}

void Goss2KvSubstrate::flush_all_unflushed_for_node(NodeId id, hipStream_t stream) {
    const auto & pt         = tree_.page_table(id);
    const uint32_t full_pgs = std::min<uint32_t>(tree_.seq_len(id) / page_tokens_,
                                                 static_cast<uint32_t>(pt.size()));
    std::vector<VictimFlush> victims;
    for (uint32_t gqa = 0; gqa < n_gqa_; ++gqa) {
        victims.clear();
        for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
            const auto & pool = pools_[static_cast<size_t>(gqa) * n_kv_ + hkv];
            for (uint32_t lp = 0; lp < full_pgs; ++lp) {
                const PhysPageId phys = pt[lp];
                if (get_cold_page(gqa, hkv, phys)) continue;
                const int32_t vslot = pool.lookup(phys);
                if (vslot >= 0) victims.push_back({hkv, phys, vslot, lp});
            }
        }
        if (!victims.empty()) {
            HIP_CHECK(hipStreamWaitEvent(stream, ev_gqa_done_[gqa], 0));
            flush_victims(gqa, victims, stream);
        }
    }
}

NodeId Goss2KvSubstrate::fork(NodeId src) {
    drain_all_pending_d2h();
    if (prefill_flush_mode_ == PrefillFlushMode::LazyEvict && tree_.is_alive(src)) {
        flush_all_unflushed_for_node(src, stream_sdma_);
        HIP_CHECK(hipStreamSynchronize(stream_sdma_));
    }
    return tree_.fork(src);
}

void Goss2KvSubstrate::evict_physical_everywhere(PhysPageId phys) noexcept {
    for (auto & p : pools_) p.evict_physical(phys);
    for (auto & v : cold_valid_) {
        if (phys < v.size()) v[phys] = 0;
    }
}

void Goss2KvSubstrate::reset_vram_pools_for_replay(NodeId id) {
    if ((tree_.seq_len(id) % page_tokens_) != 0u) {
        std::fprintf(stderr, "[Goss2Kv] reset_vram_pools_for_replay requires page-aligned seq_len (got %u)\n",
                     tree_.seq_len(id));
        std::exit(2);
    }
    drain_all_pending_d2h();
    flush_all_unflushed_for_node(id, stream_sdma_);
    HIP_CHECK(hipStreamSynchronize(stream_sdma_));
    for (auto & p : pools_) p.init(pool_pages_);
    for (auto & v : slot_to_lp_) std::fill(v.begin(), v.end(), kInvalidPhysPage);
    for (auto & v : prev_topk_) v.clear();
    for (auto & v : frontier_phys_) v.clear();
    std::fill(has_frontier_.begin(), has_frontier_.end(), 0);
    std::fill(prefetch_pending_.begin(), prefetch_pending_.end(), 0);
    std::fill(prefetch_recycled_cnt_.begin(), prefetch_recycled_cnt_.end(), 0);
    std::fill(prefetch_count_.begin(), prefetch_count_.end(), 0);
    std::fill(prefetch_coalesced_.begin(), prefetch_coalesced_.end(), 0);
    std::fill(lp_vslot_dirty_.begin(), lp_vslot_dirty_.end(), 1);
    std::fill(lp_vslot_node_.begin(), lp_vslot_node_.end(), kInvalidNode);
    std::fill(lp_vslot_synced_pages_.begin(), lp_vslot_synced_pages_.end(), 0);
    lru_stamp_ = 0;
}

void Goss2KvSubstrate::prepare_append(NodeId id, uint32_t n_tokens, hipStream_t stream) {
    drain_all_pending_d2h();
    const auto res = tree_.append_tokens(id, n_tokens);
    if (res.cow_copies == 0u) return;

    // True Copy-on-Write of a single shared partial tail page across all 16 GQA x 4 KV heads.
    stats_.cow_tail_page_copies += res.cow_copies;
    const PhysPageId src_p = res.cow_src_page;
    const PhysPageId dst_p = res.cow_dst_page;
    const uint64_t stamp   = ++lru_stamp_;

    for (uint32_t gqa = 0; gqa < n_gqa_; ++gqa) {
        struct CopyOp { uint32_t hkv; int32_t src_slot; int32_t dst_slot; uint32_t lp; };
        std::vector<CopyOp> ops;
        std::vector<VictimFlush> victims;
        ops.reserve(n_kv_);
        for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
            const size_t hidx = static_cast<size_t>(gqa) * n_kv_ + hkv;
            auto & pool = pools_[hidx];
            const int32_t src_slot = pool.lookup(src_p);
            bool hit = false, recycled = false;
            PhysPageId ev = kInvalidPhysPage;
            if (src_slot >= 0) pool.touch(src_slot, stamp);
            const int32_t dst_slot = pool.acquire(dst_p, stamp, hit, ev, recycled);
            if (dst_slot < 0) {
                std::fprintf(stderr, "[Goss2Kv] CoW acquire failed for dst phys=%u\n", dst_p);
                std::exit(1);
            }
            if (ev != kInvalidPhysPage && !get_cold_page(gqa, hkv, ev)) {
                victims.push_back({hkv, ev, dst_slot, slot_to_lp_[hidx][static_cast<size_t>(dst_slot)]});
            }
            const uint32_t lp = (src_slot >= 0) ? slot_to_lp_[hidx][static_cast<size_t>(src_slot)] : kInvalidPhysPage;
            ops.push_back({hkv, src_slot, dst_slot, lp});
        }
        if (!victims.empty()) flush_victims(gqa, victims, stream);
        for (const auto & op : ops) {
            const size_t hidx = static_cast<size_t>(gqa) * n_kv_ + op.hkv;
            slot_to_lp_[hidx][static_cast<size_t>(op.dst_slot)] = op.lp;
            if (op.src_slot >= 0) {
                // Fast D2D copy inside VRAM (34 KiB)!
                HIP_CHECK(hipMemcpyAsync(pool_slot_ptr(gqa, op.hkv, op.dst_slot),
                                         pool_slot_ptr(gqa, op.hkv, op.src_slot),
                                         sizeof(goss::GossKvPageQ8Q8),
                                         hipMemcpyDeviceToDevice, stream));
            } else {
                // Restore partial page from host cold store if evicted
                const auto * cold = get_cold_page(gqa, op.hkv, src_p);
                if (cold) {
                    std::memcpy(ensure_cold_page(gqa, op.hkv, dst_p), cold, sizeof(goss::GossKvPageQ8Q8));
                    load_single_page_from_cold(gqa, op.hkv, dst_p, op.dst_slot, stream);
                }
            }
        }
        lp_vslot_dirty_[gqa] = 1;
    }
    HIP_CHECK(hipStreamSynchronize(stream));
}

void Goss2KvSubstrate::sync_branch_meankeys_layer(uint32_t gqa_idx, NodeId id, hipStream_t stream) {
    drain_pending_d2h(gqa_idx);
    const auto & pt = tree_.page_table(id);
    const uint32_t full_pages = tree_.seq_len(id) / page_tokens_;
    bool any_upload = false;
    for (uint32_t p = 0; p < full_pages && p < pt.size(); ++p) {
        const PhysPageId phys = pt[p];
        auto & cur = gpu_kmean_phys_[static_cast<size_t>(gqa_idx) * max_pages_ + p];
        if (cur == phys) continue;
        for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
            const __half * src = get_host_kmean(gqa_idx, hkv, phys);
            if (!src) continue;
            std::memcpy(h_kmean_bounce_ + static_cast<size_t>(hkv) * head_dim_,
                        src, head_dim_ * sizeof(__half));
            __half * dst = kmean_layer_ptr(gqa_idx) + (static_cast<size_t>(hkv) * max_pages_ + p) * head_dim_;
            HIP_CHECK(hipMemcpyAsync(dst, h_kmean_bounce_ + static_cast<size_t>(hkv) * head_dim_,
                                     head_dim_ * sizeof(__half), hipMemcpyHostToDevice, stream));
            any_upload = true;
        }
        cur = phys;
        ++stats_.kmean_branch_refreshes;
    }
    if (any_upload) HIP_CHECK(hipStreamSynchronize(stream));
}

void Goss2KvSubstrate::sync_branch_meankeys(NodeId id, hipStream_t stream) {
    for (uint32_t gqa = 0; gqa < n_gqa_; ++gqa) {
        sync_branch_meankeys_layer(gqa, id, stream);
    }
}

uint32_t Goss2KvSubstrate::rollback(NodeId id, uint32_t new_seq_len, GdnSnapId snap) {
    drain_all_pending_d2h();
    // Capture candidate physical pages that might drop to refcount 0 so we evict from all 64 pools.
    const auto old_pages = tree_.page_table(id);
    const uint32_t keep_pages = (new_seq_len + page_tokens_ - 1u) / page_tokens_;
    std::vector<PhysPageId> dropped;
    for (uint32_t p = keep_pages; p < old_pages.size(); ++p) {
        if (tree_.refcount(old_pages[p]) == 1u) dropped.push_back(old_pages[p]);
    }
    const uint32_t freed = tree_.rollback_to(id, new_seq_len, snap, nullptr);
    for (PhysPageId phys : dropped) evict_physical_everywhere(phys);
    std::fill(has_frontier_.begin(), has_frontier_.end(), 0);
    std::fill(lp_vslot_dirty_.begin(), lp_vslot_dirty_.end(), 1);
    std::fill(lp_vslot_synced_pages_.begin(), lp_vslot_synced_pages_.end(), 0);
    return freed;
}

uint32_t Goss2KvSubstrate::release_node(NodeId id) {
    drain_all_pending_d2h();
    const auto old_pages = tree_.page_table(id);
    std::vector<PhysPageId> dropped;
    for (PhysPageId pid : old_pages) {
        if (tree_.refcount(pid) == 1u) dropped.push_back(pid);
    }
    const uint32_t freed = tree_.release(id, nullptr);
    for (PhysPageId phys : dropped) evict_physical_everywhere(phys);
    if (tree_.live_physical_pages() == 0u) {
        std::fill(gpu_kmean_phys_.begin(), gpu_kmean_phys_.end(), kInvalidPhysPage);
        for (auto & v : slot_to_lp_) std::fill(v.begin(), v.end(), kInvalidPhysPage);
    }
    std::fill(lp_vslot_dirty_.begin(), lp_vslot_dirty_.end(), 1);
    std::fill(lp_vslot_synced_pages_.begin(), lp_vslot_synced_pages_.end(), 0);
    std::fill(lp_vslot_node_.begin(), lp_vslot_node_.end(), kInvalidNode);
    return freed;
}

void Goss2KvSubstrate::load_single_page_from_cold(uint32_t gqa_idx, uint32_t hkv, PhysPageId phys,
                                                  int32_t vslot, hipStream_t stream) {
    const auto * src = get_cold_page(gqa_idx, hkv, phys);
    if (!src) return;
    HIP_CHECK(hipEventSynchronize(ev_h2d_free_[1]));
    std::memcpy(&h_sdma_h2d_[1][0], src, sizeof(goss::GossKvPageQ8Q8));
    HIP_CHECK(hipMemcpyAsync(pool_slot_ptr(gqa_idx, hkv, vslot), &h_sdma_h2d_[1][0],
                             sizeof(goss::GossKvPageQ8Q8), hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipEventRecord(ev_h2d_free_[1], stream));
    HIP_CHECK(hipStreamSynchronize(stream));
}

void Goss2KvSubstrate::load_miss_pages(uint32_t gqa_idx, const std::vector<MissPage> & misses,
                                       uint32_t recycled_writes, const MacroBlockStep * step,
                                       uint32_t verify_n, bool count_decode_stats,
                                       bool & synced_compute, hipStream_t stream) {
    if (misses.empty()) return;
    if (count_decode_stats) {
        stats_.decode_demand_miss_pages += misses.size();
        stats_.decode_demand_h2d_bytes  += misses.size() * sizeof(goss::GossKvPageQ8Q8);
    } else {
        stats_.prefill_h2d_bytes += misses.size() * sizeof(goss::GossKvPageQ8Q8);
    }
    const size_t cap       = static_cast<size_t>(n_kv_) * kSlabPages;
    const size_t chunk_cap = std::min(cap, static_cast<size_t>(miss_chunk_pages_));
    if ((gpu_scatter_ || shared_topk_) && async_sdma_kv_ && misses.size() > chunk_cap) {
        size_t ci = 0;
        for (size_t off = 0; off < misses.size(); off += chunk_cap, ++ci) {
            const int b      = static_cast<int>(ci & 1u);
            const size_t cnt = std::min(chunk_cap, misses.size() - off);
            HIP_CHECK(hipEventSynchronize(ev_h2d_free_[b]));
            for (size_t i = 0; i < cnt; ++i) {
                const auto & m = misses[off + i];
                std::memcpy(&h_sdma_h2d_[b][i], get_cold_page(gqa_idx, m.hkv, m.phys),
                            sizeof(goss::GossKvPageQ8Q8));
                h_slab_plist_[b][i] = make_int2(static_cast<int32_t>(m.hkv), m.vslot);
            }
            HIP_CHECK(hipStreamWaitEvent(stream_sdma_, ev_slab_consumed_[b], 0));
            HIP_CHECK(hipMemcpyAsync(d_slab_buf_[b], h_sdma_h2d_[b],
                                     cnt * sizeof(goss::GossKvPageQ8Q8),
                                     hipMemcpyHostToDevice, stream_sdma_));
            HIP_CHECK(hipMemcpyAsync(d_slab_plist_[b], h_slab_plist_[b],
                                     cnt * sizeof(int2),
                                     hipMemcpyHostToDevice, stream_sdma_));
            HIP_CHECK(hipEventRecord(ev_h2d_free_[b], stream_sdma_));
            HIP_CHECK(hipEventRecord(ev_slab_ready_[b], stream_sdma_));
            HIP_CHECK(hipStreamWaitEvent(stream, ev_slab_ready_[b], 0));
            goss2_launch_scatter_kv_pages(
                d_slab_buf_[b], d_slab_plist_[b], pool_layer_ptr(gqa_idx),
                static_cast<int>(pool_pages_), static_cast<int>(cnt), stream);
            HIP_CHECK(hipEventRecord(ev_slab_consumed_[b], stream));
        }
        return;
    }
    if (gpu_scatter_ || shared_topk_) {
        for (size_t off = 0; off < misses.size(); off += cap) {
            const size_t cnt = std::min(cap, misses.size() - off);
            HIP_CHECK(hipEventSynchronize(ev_h2d_free_[1]));
            HIP_CHECK(hipStreamWaitEvent(stream, ev_slab_consumed_[1], 0));
            for (size_t i = 0; i < cnt; ++i) {
                const auto & m = misses[off + i];
                std::memcpy(&h_sdma_h2d_[1][i], get_cold_page(gqa_idx, m.hkv, m.phys),
                            sizeof(goss::GossKvPageQ8Q8));
                h_slab_plist_[1][i] = make_int2(static_cast<int32_t>(m.hkv), m.vslot);
            }
            HIP_CHECK(hipMemcpyAsync(d_slab_buf_[1], h_sdma_h2d_[1],
                                     cnt * sizeof(goss::GossKvPageQ8Q8), hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipMemcpyAsync(d_slab_plist_[1], h_slab_plist_[1],
                                     cnt * sizeof(int2), hipMemcpyHostToDevice, stream));
            goss2_launch_scatter_kv_pages(
                d_slab_buf_[1], d_slab_plist_[1], pool_layer_ptr(gqa_idx),
                static_cast<int>(pool_pages_), static_cast<int>(cnt), stream);
            HIP_CHECK(hipEventRecord(ev_h2d_free_[1], stream));
            HIP_CHECK(hipEventRecord(ev_slab_consumed_[1], stream));
        }
        return;
    }
    for (size_t off = 0; off < misses.size(); off += cap) {
        const size_t cnt = std::min(cap, misses.size() - off);
        HIP_CHECK(hipEventSynchronize(ev_h2d_free_[1]));
        for (size_t i = 0; i < cnt; ++i) {
            const auto & m = misses[off + i];
            std::memcpy(&h_sdma_h2d_[1][i], get_cold_page(gqa_idx, m.hkv, m.phys),
                        sizeof(goss::GossKvPageQ8Q8));
            HIP_CHECK(hipMemcpyAsync(pool_slot_ptr(gqa_idx, m.hkv, m.vslot), &h_sdma_h2d_[1][i],
                                     sizeof(goss::GossKvPageQ8Q8), hipMemcpyHostToDevice, stream));
        }
        HIP_CHECK(hipEventRecord(ev_h2d_free_[1], stream));
    }
    if (step != nullptr) {
        const auto job = sdma_ring_.schedule_block(*step, verify_n,
                                                   static_cast<uint32_t>(misses.size()),
                                                   recycled_writes);
        if (job.coherency == CoherencyAction::FullSyncForRecycledKvSlot) {
            HIP_CHECK(hipStreamSynchronize(stream));
            synced_compute = true;
            ++stats_.recycled_slot_syncs;
        }
    }
}

void Goss2KvSubstrate::flush_completed_pages(uint32_t gqa_idx, NodeId id,
                                             uint32_t p_lo, uint32_t p_hi, hipStream_t stream) {
    if (p_hi < p_lo) return;
    const uint32_t cnt = p_hi - p_lo + 1u;
    const auto & pt    = tree_.page_table(id);

    if (prefill_flush_mode_ == PrefillFlushMode::StockSync) {
        // 1. Build FP16 Mean-Keys on GPU for newly completed pages [p_lo .. p_hi].
        // Wait for any prior async H2D from h_page_list_ (e.g. previous GQA layer's attend_prefill!)
        // before overwriting h_page_list_ on the CPU.
        HIP_CHECK(hipEventSynchronize(ev_plist_h2d_done_));
        for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
            const auto & pool = pools_[static_cast<size_t>(gqa_idx) * n_kv_ + hkv];
            for (uint32_t i = 0; i < cnt; ++i) {
                const uint32_t lp = p_lo + i;
                const int32_t vslot = pool.lookup(pt[lp]);
                h_page_list_[static_cast<size_t>(hkv) * cnt + i] = make_int2(vslot, static_cast<int32_t>(lp));
            }
        }
        HIP_CHECK(hipMemcpyAsync(d_page_list_, h_page_list_,
                                 static_cast<size_t>(n_kv_) * cnt * sizeof(int2),
                                 hipMemcpyHostToDevice, stream));
        goss::goss_launch_build_page_mean_paged_q8q8(
            pool_layer_ptr(gqa_idx), d_page_list_, kmean_layer_ptr(gqa_idx),
            static_cast<int>(cnt), static_cast<int>(n_kv_), static_cast<int>(pool_pages_),
            static_cast<int>(max_pages_), static_cast<int>(cnt), stream);

        // 2. Copy completed pages + their FP16 Mean-Keys to lazy Host-RAM physical store.
        for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
            const auto & pool = pools_[static_cast<size_t>(gqa_idx) * n_kv_ + hkv];
            for (uint32_t i = 0; i < cnt; ++i) {
                const uint32_t lp = p_lo + i;
                const int32_t vslot = pool.lookup(pt[lp]);
                HIP_CHECK(hipMemcpyAsync(
                    h_sdma_d2h_ + static_cast<size_t>(hkv) * cnt + i,
                    pool_slot_ptr(gqa_idx, hkv, vslot),
                    sizeof(goss::GossKvPageQ8Q8), hipMemcpyDeviceToHost, stream));
                stats_.flush_d2h_bytes += sizeof(goss::GossKvPageQ8Q8);
                ++stats_.flush_d2h_calls;
            }
            const __half * d_km = kmean_layer_ptr(gqa_idx)
                                + (static_cast<size_t>(hkv) * max_pages_ + p_lo) * head_dim_;
            HIP_CHECK(hipMemcpyAsync(
                h_kmean_bounce_ + static_cast<size_t>(hkv) * cnt * head_dim_,
                d_km, static_cast<size_t>(cnt) * head_dim_ * sizeof(__half),
                hipMemcpyDeviceToHost, stream));
            stats_.flush_d2h_bytes += static_cast<size_t>(cnt) * head_dim_ * sizeof(__half);
            ++stats_.flush_d2h_calls;
        }
        HIP_CHECK(hipStreamSynchronize(stream));

        for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
            for (uint32_t i = 0; i < cnt; ++i) {
                const uint32_t lp = p_lo + i;
                const PhysPageId phys = pt[lp];
                std::memcpy(ensure_cold_page(gqa_idx, hkv, phys),
                            h_sdma_d2h_ + static_cast<size_t>(hkv) * cnt + i,
                            sizeof(goss::GossKvPageQ8Q8));
                std::memcpy(ensure_host_kmean(gqa_idx, hkv, phys),
                            h_kmean_bounce_ + (static_cast<size_t>(hkv) * cnt + i) * head_dim_,
                            head_dim_ * sizeof(__half));
                gpu_kmean_phys_[static_cast<size_t>(gqa_idx) * max_pages_ + lp] = phys;
            }
        }
        return;
    }

    // AsyncSdma / LazyEvict: use dedicated per-layer Mean-Key page list buffer so
    // compute_stream never blocks on ev_plist_h2d_done_ or collides with attend_prefill.
    if (cnt > w_cap_) {
        std::fprintf(stderr, "[Goss2Kv] flush_completed_pages cnt=%u > w_cap=%zu\n", cnt, w_cap_);
        std::exit(2);
    }
    HIP_CHECK(hipEventSynchronize(ev_mean_plist_done_[gqa_idx]));
    int2 * h_mpl = h_mean_plist_layer_ptr(gqa_idx);
    int2 * d_mpl = d_mean_plist_layer_ptr(gqa_idx);
    for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
        const auto & pool = pools_[static_cast<size_t>(gqa_idx) * n_kv_ + hkv];
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint32_t lp   = p_lo + i;
            const int32_t vslot = pool.lookup(pt[lp]);
            h_mpl[static_cast<size_t>(hkv) * cnt + i] = make_int2(vslot, static_cast<int32_t>(lp));
        }
    }
    HIP_CHECK(hipMemcpyAsync(d_mpl, h_mpl, static_cast<size_t>(n_kv_) * cnt * sizeof(int2),
                             hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipEventRecord(ev_mean_plist_done_[gqa_idx], stream));
    goss::goss_launch_build_page_mean_paged_q8q8(
        pool_layer_ptr(gqa_idx), d_mpl, kmean_layer_ptr(gqa_idx),
        static_cast<int>(cnt), static_cast<int>(n_kv_), static_cast<int>(pool_pages_),
        static_cast<int>(max_pages_), static_cast<int>(cnt), stream);

    for (uint32_t i = 0; i < cnt; ++i) {
        const uint32_t lp = p_lo + i;
        gpu_kmean_phys_[static_cast<size_t>(gqa_idx) * max_pages_ + lp] = pt[lp];
    }

    if (prefill_flush_mode_ == PrefillFlushMode::LazyEvict) {
        // Pages remain resident in VRAM pool; cold D2H happens only if evicted before overwrite.
        return;
    }

    // PrefillFlushMode::AsyncSdma:
    // Drain prior layer D2H to host cold_chunks_ before reusing per-layer bounce buffer,
    // then coalesce contiguous vslot runs onto stream_sdma_ with event fencing.
    drain_pending_d2h(gqa_idx);
    HIP_CHECK(hipEventRecord(ev_kv_written_[gqa_idx], stream));
    HIP_CHECK(hipStreamWaitEvent(stream_sdma_, ev_kv_written_[gqa_idx], 0));

    auto & pd = pending_d2h_[gqa_idx];
    pd.active = true;
    pd.cnt    = cnt;
    pd.phys.resize(static_cast<size_t>(n_kv_) * cnt);
    pd.lps.resize(cnt);
    for (uint32_t i = 0; i < cnt; ++i) pd.lps[i] = p_lo + i;

    goss::GossKvPageQ8Q8 * pages_dst = h_d2h_layer_ptr(gqa_idx);
    __half *               km_dst    = h_kmean_layer_ptr(gqa_idx);
    for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
        const auto & pool = pools_[static_cast<size_t>(gqa_idx) * n_kv_ + hkv];
        std::vector<int32_t> vslots(cnt);
        for (uint32_t i = 0; i < cnt; ++i) {
            const PhysPageId phys = pt[p_lo + i];
            pd.phys[static_cast<size_t>(hkv) * cnt + i] = phys;
            vslots[i] = pool.lookup(phys);
        }
        uint32_t i = 0;
        while (i < cnt) {
            uint32_t j = i + 1u;
            while (j < cnt && vslots[j] == vslots[j - 1u] + 1) ++j;
            const uint32_t run_cnt = j - i;
            HIP_CHECK(hipMemcpyAsync(
                pages_dst + static_cast<size_t>(hkv) * cnt + i,
                pool_slot_ptr(gqa_idx, hkv, vslots[i]),
                static_cast<size_t>(run_cnt) * sizeof(goss::GossKvPageQ8Q8),
                hipMemcpyDeviceToHost, stream_sdma_));
            stats_.flush_d2h_bytes += static_cast<size_t>(run_cnt) * sizeof(goss::GossKvPageQ8Q8);
            ++stats_.flush_d2h_calls;
            i = j;
        }
        const __half * d_km = kmean_layer_ptr(gqa_idx)
                            + (static_cast<size_t>(hkv) * max_pages_ + p_lo) * head_dim_;
        HIP_CHECK(hipMemcpyAsync(
            km_dst + static_cast<size_t>(hkv) * cnt * head_dim_,
            d_km, static_cast<size_t>(cnt) * head_dim_ * sizeof(__half),
            hipMemcpyDeviceToHost, stream_sdma_));
        stats_.flush_d2h_bytes += static_cast<size_t>(cnt) * head_dim_ * sizeof(__half);
        ++stats_.flush_d2h_calls;
    }
    HIP_CHECK(hipEventRecord(ev_d2h_done_[gqa_idx], stream_sdma_));
}

void Goss2KvSubstrate::prefetch_for_block(uint32_t gqa_idx, NodeId id, uint32_t n, uint32_t pos_start) {
    if (!initialized_ || n > max_verify_n_ || gqa_idx >= n_gqa_ || prefetch_max_per_head_ == 0u) return;
    if (!has_frontier_[gqa_idx] || prefetch_pending_[gqa_idx]) return;

    const auto & pt       = tree_.page_table(id);
    const uint32_t n_pg   = (pos_start + n - 1u) / page_tokens_ + 1u;
    if (n_pg <= active_pages_) return;
    const uint32_t loc_lo = std::max(kSinkPages, (n_pg > kLocalPages) ? (n_pg - kLocalPages) : 0u);
    const uint64_t stamp  = ++lru_stamp_;
    const size_t max_items = static_cast<size_t>(n_kv_) * kSlabPages;

    std::vector<MissPage> items;
    std::vector<VictimFlush> victims;
    items.reserve(std::min(max_items, static_cast<size_t>(n_kv_) * prefetch_max_per_head_));
    uint32_t recycled_cnt = 0;

    drain_pending_d2h(gqa_idx);
    for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
        const size_t hidx = static_cast<size_t>(gqa_idx) * n_kv_ + hkv;
        auto & pool       = pools_[hidx];
        for (uint32_t p = 0; p < std::min(kSinkPages, n_pg) && p < pt.size(); ++p) pool.pin_if_resident(pt[p], stamp);
        for (uint32_t p = loc_lo; p < n_pg && p < pt.size(); ++p) pool.pin_if_resident(pt[p], stamp);
        for (PhysPageId phys : prev_topk_[hidx]) pool.pin_if_resident(phys, stamp);

        uint32_t queued = 0;
        for (PhysPageId phys : frontier_phys_[hidx]) {
            if (queued >= prefetch_max_per_head_ || items.size() >= max_items) break;
            if (pool.lookup(phys) >= 0) continue;
            if (!get_cold_page(gqa_idx, hkv, phys)) continue;
            bool hit = false, recycled = false;
            PhysPageId ev = kInvalidPhysPage;
            const int32_t vslot = pool.acquire(phys, stamp, hit, ev, recycled);
            if (vslot < 0) break;
            if (ev != kInvalidPhysPage && !get_cold_page(gqa_idx, hkv, ev)) {
                victims.push_back({hkv, ev, vslot, slot_to_lp_[hidx][static_cast<size_t>(vslot)]});
            }
            if (recycled) ++recycled_cnt;
            items.push_back({hkv, phys, vslot, kInvalidPhysPage});
            slot_to_lp_[hidx][static_cast<size_t>(vslot)] = kInvalidPhysPage;
            ++queued;
        }
    }
    if (!victims.empty()) {
        HIP_CHECK(hipStreamWaitEvent(stream_sdma_, ev_gqa_done_[gqa_idx], 0));
        flush_victims(gqa_idx, victims, stream_sdma_);
    }
    if (items.empty()) return;

    const size_t cnt = items.size();
    HIP_CHECK(hipEventSynchronize(ev_h2d_free_[0]));
    if (gpu_scatter_ && async_sdma_kv_) {
        for (size_t i = 0; i < cnt; ++i) {
            const auto & it = items[i];
            std::memcpy(&h_sdma_h2d_[0][i], get_cold_page(gqa_idx, it.hkv, it.phys),
                        sizeof(goss::GossKvPageQ8Q8));
            h_slab_plist_[0][i] = make_int2(static_cast<int32_t>(it.hkv), it.vslot);
        }
        HIP_CHECK(hipStreamWaitEvent(stream_sdma_, ev_slab_consumed_[0], 0));
        HIP_CHECK(hipMemcpyAsync(d_slab_buf_[0], h_sdma_h2d_[0],
                                 cnt * sizeof(goss::GossKvPageQ8Q8),
                                 hipMemcpyHostToDevice, stream_sdma_));
        HIP_CHECK(hipMemcpyAsync(d_slab_plist_[0], h_slab_plist_[0],
                                 cnt * sizeof(int2),
                                 hipMemcpyHostToDevice, stream_sdma_));
        HIP_CHECK(hipEventRecord(ev_h2d_free_[0], stream_sdma_));
        HIP_CHECK(hipEventRecord(ev_slab_ready_[0], stream_sdma_));
        prefetch_coalesced_[gqa_idx] = 1;
    } else {
        HIP_CHECK(hipStreamWaitEvent(stream_sdma_, ev_gqa_done_[gqa_idx], 0));
        for (size_t i = 0; i < cnt; ++i) {
            const auto & it = items[i];
            std::memcpy(&h_sdma_h2d_[0][i], get_cold_page(gqa_idx, it.hkv, it.phys), sizeof(goss::GossKvPageQ8Q8));
            HIP_CHECK(hipMemcpyAsync(pool_slot_ptr(gqa_idx, it.hkv, it.vslot), &h_sdma_h2d_[0][i],
                                     sizeof(goss::GossKvPageQ8Q8), hipMemcpyHostToDevice, stream_sdma_));
        }
        HIP_CHECK(hipEventRecord(ev_h2d_free_[0], stream_sdma_));
        prefetch_coalesced_[gqa_idx] = 0;
    }
    prefetch_pending_[gqa_idx]      = 1;
    prefetch_recycled_cnt_[gqa_idx] = recycled_cnt;
    prefetch_count_[gqa_idx]        = static_cast<uint32_t>(cnt);
    lp_vslot_dirty_[gqa_idx]        = 1;
    stats_.frontier_prefetched_pages += cnt;
}

bool Goss2KvSubstrate::store_and_attend(uint32_t gqa_idx, NodeId id,
                                        const float * d_q_rope, const float * d_k_proj, const float * d_v_proj,
                                        const float * k_norm_w, float * d_attn_out, float * d_splitk_buf,
                                        uint32_t n, uint32_t pos_start,
                                        const MacroBlockStep & step,
                                        hipStream_t compute_stream,
                                        bool use_f16_pv_pscale) {
    if (n == 0u) return false;
    bool synced_compute = false;

    // Fence any in-flight frontier prefetch for this GQA layer before mutating d_pool_.
    if (prefetch_pending_[gqa_idx]) {
        if (prefetch_coalesced_[gqa_idx]) {
            HIP_CHECK(hipStreamWaitEvent(compute_stream, ev_slab_ready_[0], 0));
            goss2_launch_scatter_kv_pages(
                d_slab_buf_[0], d_slab_plist_[0], pool_layer_ptr(gqa_idx),
                static_cast<int>(pool_pages_), static_cast<int>(prefetch_count_[gqa_idx]),
                compute_stream);
            HIP_CHECK(hipEventRecord(ev_slab_consumed_[0], compute_stream));
        } else {
            HIP_CHECK(hipStreamSynchronize(stream_sdma_));
            if (prefetch_recycled_cnt_[gqa_idx] > 0u) ++stats_.recycled_slot_syncs;
        }
        prefetch_pending_[gqa_idx]      = 0;
        prefetch_recycled_cnt_[gqa_idx] = 0;
        prefetch_count_[gqa_idx]        = 0;
        prefetch_coalesced_[gqa_idx]    = 0;
    }

    const auto & pt         = tree_.page_table(id);
    const uint32_t pq_max   = pos_start + n - 1u;
    const uint32_t n_pages  = pq_max / page_tokens_ + 1u;
    const uint32_t p_wlo    = pos_start / page_tokens_;
    const uint32_t p_whi    = pq_max / page_tokens_;
    const uint32_t n_wpages = p_whi - p_wlo + 1u;
    const uint32_t loc_lo   = std::max(kSinkPages, (n_pages > kLocalPages) ? (n_pages - kLocalPages) : 0u);
    const uint64_t w_stamp  = ++lru_stamp_;

    // Wait for this GQA layer's prior async H2D from its slice of h_write_slots_.
    HIP_CHECK(hipEventSynchronize(ev_wslots_h2d_done_[gqa_idx]));
    int32_t * h_wslots = h_write_slots_ + static_cast<size_t>(gqa_idx) * wslots_stride_;

    struct PartialReload { uint32_t hkv; PhysPageId phys; int32_t vslot; };
    std::vector<PartialReload> partial_reloads;
    std::vector<VictimFlush>   victims;
    bool any_evicted = false;

    // 1. Acquire VRAM pool slots for write target pages [p_wlo .. p_whi].
    for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
        const size_t hidx = static_cast<size_t>(gqa_idx) * n_kv_ + hkv;
        auto & pool = pools_[hidx];
        for (uint32_t p = 0; p < std::min(kSinkPages, n_pages); ++p) pool.pin_if_resident(pt[p], w_stamp);
        for (uint32_t p = loc_lo; p < n_pages; ++p) pool.pin_if_resident(pt[p], w_stamp);
        for (uint32_t p = p_wlo; p <= p_whi; ++p) pool.pin_if_resident(pt[p], w_stamp);

        for (uint32_t i = 0; i < n_wpages; ++i) {
            const uint32_t lp     = p_wlo + i;
            const PhysPageId phys = pt[lp];
            bool hit = false, recycled = false;
            PhysPageId ev = kInvalidPhysPage;
            const int32_t vslot = pool.acquire(phys, w_stamp, hit, ev, recycled);
            if (vslot < 0) {
                std::fprintf(stderr, "[Goss2Kv] Failed to acquire write slot (gqa=%u hkv=%u lp=%u)\n", gqa_idx, hkv, lp);
                std::exit(1);
            }
            if (ev != kInvalidPhysPage) {
                any_evicted = true;
                const uint32_t ev_lp = slot_to_lp_[hidx][static_cast<size_t>(vslot)];
                if (!get_cold_page(gqa_idx, hkv, ev)) {
                    victims.push_back({hkv, ev, vslot, ev_lp});
                }
            }
            slot_to_lp_[hidx][static_cast<size_t>(vslot)] = lp;
            if (!hit && lp == p_wlo && (pos_start & (page_tokens_ - 1u)) != 0u) {
                partial_reloads.push_back({hkv, phys, vslot});
            }
            if (!hit || recycled || lp >= lp_vslot_synced_pages_[gqa_idx]) {
                lp_vslot_dirty_[gqa_idx] = 1;
            }
            h_wslots[static_cast<size_t>(hkv) * n_wpages + i] = vslot;
        }
    }

    if ((any_evicted || !partial_reloads.empty()) && pending_d2h_[gqa_idx].active) {
        drain_pending_d2h(gqa_idx);
        for (auto it = victims.begin(); it != victims.end(); ) {
            if (get_cold_page(gqa_idx, it->hkv, it->phys)) it = victims.erase(it);
            else ++it;
        }
    }
    if (!victims.empty()) {
        flush_victims(gqa_idx, victims, compute_stream);
        synced_compute = true;
    }
    for (const auto & pr : partial_reloads) {
        load_single_page_from_cold(gqa_idx, pr.hkv, pr.phys, pr.vslot, compute_stream);
        synced_compute = true;
    }

    HIP_CHECK(hipMemcpyAsync(d_write_slots_, h_wslots,
                             static_cast<size_t>(n_kv_) * n_wpages * sizeof(int32_t),
                             hipMemcpyHostToDevice, compute_stream));
    HIP_CHECK(hipEventRecord(ev_wslots_h2d_done_[gqa_idx], compute_stream));
    goss::goss_launch_gqa_kv_norm_rope_store_paged_q8q8(
        d_k_proj, d_v_proj, k_norm_w,
        pool_layer_ptr(gqa_idx), d_write_slots_,
        static_cast<int>(n), static_cast<int>(n_kv_), static_cast<int>(head_dim_),
        static_cast<int>(pool_pages_), static_cast<int>(pos_start),
        static_cast<int>(p_wlo), static_cast<int>(n_wpages), compute_stream);

    // 2. Summarize & flush any newly completed 64-token pages to Host cold store + Mean-Key mirror.
    const uint32_t full_end = (pos_start + n) / page_tokens_;
    if (full_end > p_wlo) {
        flush_completed_pages(gqa_idx, id, p_wlo, full_end - 1u, compute_stream);
        if (prefill_flush_mode_ == PrefillFlushMode::StockSync) {
            synced_compute = true;
        }
    }

    // 3. Unified Attention
    if (n > max_verify_n_) {
        attend_prefill(gqa_idx, id, d_q_rope, d_attn_out, n, pos_start, p_wlo, p_whi, compute_stream, use_f16_pv_pscale);
    } else {
        if (attend_decode_or_verify(gqa_idx, id, d_q_rope, d_attn_out, d_splitk_buf, n, pos_start, step, compute_stream)) {
            synced_compute = true;
        }
    }
    return synced_compute;
}

void Goss2KvSubstrate::attend_prefill(uint32_t gqa_idx, NodeId id,
                                      const float * d_q_rope, float * d_attn_out,
                                      uint32_t n, uint32_t pos_start,
                                      uint32_t p_wlo, uint32_t p_whi,
                                      hipStream_t stream,
                                      bool use_f16_pv_pscale) {
    ++stats_.prefill_calls;
    const auto & pt      = tree_.page_table(id);
    const uint32_t n_pg  = p_whi + 1u;

    // Stage 2a: Mean-Key Sparse Prefill past `sparse_prefill_pages_` (O(L) vs O(L^2)).
    if (!all_pages_parity_ && sparse_prefill_pages_ > 0u && n_pg > sparse_prefill_pages_) {
        attend_prefill_sparse(gqa_idx, id, d_q_rope, d_attn_out, n, pos_start, p_wlo, p_whi, stream, use_f16_pv_pscale);
        return;
    }

    // Fast path: all pages [0 .. n_pg-1] already resident in VRAM pool (0 H2D!).
    bool all_in_pool = (n_pg <= pool_pages_);
    if (all_in_pool) {
        for (uint32_t hkv = 0; hkv < n_kv_ && all_in_pool; ++hkv) {
            const auto & pool = pools_[static_cast<size_t>(gqa_idx) * n_kv_ + hkv];
            for (uint32_t p = 0; p < n_pg; ++p) {
                if (pool.lookup(pt[p]) < 0) { all_in_pool = false; break; }
            }
        }
    }

    if (all_in_pool) {
        ++stats_.prefill_inpool_calls;
        stats_.prefill_resident_pages += static_cast<uint64_t>(n_kv_) * n_pg;
        HIP_CHECK(hipEventSynchronize(ev_plist_h2d_done_));
        for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
            const auto & pool = pools_[static_cast<size_t>(gqa_idx) * n_kv_ + hkv];
            for (uint32_t p = 0; p < n_pg; ++p) {
                h_page_list_[static_cast<size_t>(hkv) * n_pg + p] =
                    make_int2(pool.lookup(pt[p]), static_cast<int32_t>(p));
            }
        }
        HIP_CHECK(hipMemcpyAsync(d_page_list_, h_page_list_,
                                 static_cast<size_t>(n_kv_) * n_pg * sizeof(int2),
                                 hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipEventRecord(ev_plist_h2d_done_, stream));
        goss::goss_launch_gqa_flash_prefill_paged_q8q8(
            d_q_rope, pool_layer_ptr(gqa_idx), d_page_list_, d_attn_out, d_flash_acc_,
            static_cast<int>(n), static_cast<int>(n_heads_), static_cast<int>(n_kv_),
            static_cast<int>(pool_pages_), static_cast<int>(n_pg), static_cast<int>(n_pg),
            0, static_cast<int>(pos_start), /*init_acc=*/true, /*finalize=*/true, stream, use_f16_pv_pscale);
        HIP_CHECK(hipEventRecord(ev_gqa_done_[gqa_idx], stream));
        return;
    }

    // Oversubscribed prefill: walk [0 .. p_whi] in STRICT ASCENDING LOGICAL ORDER as
    // maximal contiguous runs of (all-heads-resident in VRAM) vs (cold in Host RAM).
    // Preserves 100% bit-exact FP32 softmax accumulation order vs dense prefill while
    // eliminating all redundant H2D for resident sink & tail pages (55-87% H2D saved!).
    drain_pending_d2h(gqa_idx);
    ++stats_.prefill_slab_calls;
    struct PageRun {
        bool     resident;
        uint32_t p_lo;
        uint32_t p_hi; // inclusive
    };
    std::vector<PageRun> runs;
    runs.reserve(8);
    for (uint32_t p = 0; p <= p_whi; ++p) {
        bool all_res = (p >= p_wlo);
        if (!all_res && enable_resident_reuse_) {
            all_res = true;
            for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
                if (pools_[static_cast<size_t>(gqa_idx) * n_kv_ + hkv].lookup(pt[p]) < 0) {
                    all_res = false;
                    break;
                }
            }
        }
        if (all_res) stats_.prefill_resident_pages += n_kv_;
        else         stats_.prefill_cold_pages     += n_kv_;
        if (!runs.empty() && runs.back().resident == all_res) {
            runs.back().p_hi = p;
        } else {
            runs.push_back({all_res, p, p});
        }
    }

    bool acc_inited = false;
    for (size_t ri = 0; ri < runs.size(); ++ri) {
        const auto & run   = runs[ri];
        const bool is_last_run = (ri + 1u == runs.size());
        const uint32_t run_len = run.p_hi - run.p_lo + 1u;

        if (run.resident) {
            HIP_CHECK(hipEventSynchronize(ev_plist_h2d_done_));
            for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
                const auto & pool = pools_[static_cast<size_t>(gqa_idx) * n_kv_ + hkv];
                for (uint32_t i = 0; i < run_len; ++i) {
                    const uint32_t lp = run.p_lo + i;
                    h_page_list_[static_cast<size_t>(hkv) * run_len + i] =
                        make_int2(pool.lookup(pt[lp]), static_cast<int32_t>(lp));
                }
            }
            HIP_CHECK(hipMemcpyAsync(d_page_list_, h_page_list_,
                                     static_cast<size_t>(n_kv_) * run_len * sizeof(int2),
                                     hipMemcpyHostToDevice, stream));
            HIP_CHECK(hipEventRecord(ev_plist_h2d_done_, stream));
            goss::goss_launch_gqa_flash_prefill_paged_q8q8(
                d_q_rope, pool_layer_ptr(gqa_idx), d_page_list_, d_attn_out, d_flash_acc_,
                static_cast<int>(n), static_cast<int>(n_heads_), static_cast<int>(n_kv_),
                static_cast<int>(pool_pages_), static_cast<int>(run_len), static_cast<int>(run_len),
                0, static_cast<int>(pos_start), /*init_acc=*/(!acc_inited), /*finalize=*/is_last_run, stream, use_f16_pv_pscale);
            acc_inited = true;
        } else {
            const uint32_t n_slabs = (run_len + kSlabPages - 1u) / kSlabPages;
            auto enqueue_slab = [&](uint32_t s) {
                const int b        = static_cast<int>(s & 1u);
                const uint32_t p0  = run.p_lo + s * kSlabPages;
                const uint32_t cnt = std::min(kSlabPages, run.p_hi - p0 + 1u);
                const size_t hbytes = static_cast<size_t>(cnt) * sizeof(goss::GossKvPageQ8Q8);

                HIP_CHECK(hipEventSynchronize(ev_h2d_free_[b]));
                HIP_CHECK(hipStreamWaitEvent(stream_sdma_, ev_slab_consumed_[b], 0));
                for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
                    goss::GossKvPageQ8Q8 * dst_h = h_sdma_h2d_[b] + static_cast<size_t>(hkv) * kSlabPages;
                    for (uint32_t i = 0; i < cnt; ++i) {
                        const auto * src = get_cold_page(gqa_idx, hkv, pt[p0 + i]);
                        if (!src) {
                            std::fprintf(stderr, "[Goss2Kv] Missing cold page (gqa=%u hkv=%u lp=%u phys=%u)\n",
                                         gqa_idx, hkv, p0 + i, pt[p0 + i]);
                            std::exit(1);
                        }
                        std::memcpy(dst_h + i, src, sizeof(goss::GossKvPageQ8Q8));
                    }
                    HIP_CHECK(hipMemcpyAsync(d_slab_buf_[b] + static_cast<size_t>(hkv) * kSlabPages,
                                             dst_h, hbytes, hipMemcpyHostToDevice, stream_sdma_));
                    stats_.prefill_h2d_bytes += hbytes;
                }
                HIP_CHECK(hipEventRecord(ev_h2d_free_[b], stream_sdma_));
                HIP_CHECK(hipEventRecord(ev_slab_ready_[b], stream_sdma_));
            };

            if (n_slabs > 0u) enqueue_slab(0u);
            for (uint32_t s = 0; s < n_slabs; ++s) {
                if (s + 1u < n_slabs) enqueue_slab(s + 1u);
                const int b        = static_cast<int>(s & 1u);
                const uint32_t p0  = run.p_lo + s * kSlabPages;
                const uint32_t cnt = std::min(kSlabPages, run.p_hi - p0 + 1u);
                const bool fin     = is_last_run && (s + 1u == n_slabs);
                HIP_CHECK(hipStreamWaitEvent(stream, ev_slab_ready_[b], 0));
                goss::goss_launch_gqa_flash_prefill_paged_q8q8(
                    d_q_rope, d_slab_buf_[b], nullptr, d_attn_out, d_flash_acc_,
                    static_cast<int>(n), static_cast<int>(n_heads_), static_cast<int>(n_kv_),
                    static_cast<int>(kSlabPages), static_cast<int>(cnt), 0,
                    static_cast<int>(p0), static_cast<int>(pos_start),
                    /*init_acc=*/(!acc_inited), /*finalize=*/fin, stream, use_f16_pv_pscale);
                acc_inited = true;
                HIP_CHECK(hipEventRecord(ev_slab_consumed_[b], stream));
            }
        }
    }
    HIP_CHECK(hipEventRecord(ev_gqa_done_[gqa_idx], stream));
}

void Goss2KvSubstrate::attend_prefill_sparse(uint32_t gqa_idx, NodeId id,
                                             const float * d_q_rope, float * d_attn_out,
                                             uint32_t n, uint32_t pos_start,
                                             uint32_t p_wlo, uint32_t p_whi,
                                             hipStream_t stream,
                                             bool use_f16_pv_pscale) {
    ++stats_.prefill_sparse_calls;
    const auto & pt        = tree_.page_table(id);
    const uint32_t n_pg    = p_whi + 1u;
    const uint32_t loc_lo  = std::max(kSinkPages, (p_wlo > kPrefillLocalPages) ? (p_wlo - kPrefillLocalPages) : 0u);
    const uint32_t n_mid   = (loc_lo > kSinkPages) ? (loc_lo - kSinkPages) : 0u;
    const uint32_t tail_n  = n_pg - loc_lo;
    const uint32_t k_mid   = (sparse_prefill_pages_ > kSinkPages + tail_n)
                           ? std::min(n_mid, sparse_prefill_pages_ - kSinkPages - tail_n)
                           : 0u;
    const int32_t pad_lp = static_cast<int32_t>(max_pages_ + 1024u);

    // Zero-sync GPU Mean-Key Prefill Sparse Top-K fast path when all [0..n_pg-1] are VRAM-resident.
    if (gpu_prefill_topk_ && n_pg <= pool_pages_) {
        bool all_resident = true;
        for (uint32_t hkv = 0; hkv < n_kv_ && all_resident; ++hkv) {
            const auto & pool = pools_[static_cast<size_t>(gqa_idx) * n_kv_ + hkv];
            for (uint32_t p = 0; p < n_pg; ++p) {
                if (pool.lookup(pt[p]) < 0) {
                    all_resident = false;
                    break;
                }
            }
        }
        if (all_resident) {
            const bool need_sync_lp = lp_vslot_dirty_[gqa_idx]
                                   || (lp_vslot_node_[gqa_idx] != id)
                                   || (n_pg > lp_vslot_synced_pages_[gqa_idx]);
            if (need_sync_lp) {
                HIP_CHECK(hipEventSynchronize(ev_lp_h2d_done_[gqa_idx]));
                int32_t * h_lp = host_lp_vslot_layer_ptr(gqa_idx);
                for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
                    const auto & pool = pools_[static_cast<size_t>(gqa_idx) * n_kv_ + hkv];
                    int32_t * row = h_lp + static_cast<size_t>(hkv) * max_pages_;
                    for (uint32_t p = 0; p < n_pg; ++p) {
                        row[p] = pool.lookup(pt[p]);
                    }
                }
                HIP_CHECK(hipMemcpyAsync(lp_vslot_layer_ptr(gqa_idx), h_lp,
                                         static_cast<size_t>(n_kv_) * max_pages_ * sizeof(int32_t),
                                         hipMemcpyHostToDevice, stream));
                HIP_CHECK(hipEventRecord(ev_lp_h2d_done_[gqa_idx], stream));
                lp_vslot_dirty_[gqa_idx]        = 0;
                lp_vslot_node_[gqa_idx]         = id;
                lp_vslot_synced_pages_[gqa_idx] = n_pg;
            }
            if (n_mid > 0u && k_mid > 0u) {
                goss2_launch_score_chunk_meankey_max(
                    d_q_rope, kmean_layer_ptr(gqa_idx), d_scores_,
                    static_cast<int>(n), static_cast<int>(n_heads_), static_cast<int>(n_kv_),
                    static_cast<int>(max_pages_), static_cast<int>(kSinkPages), static_cast<int>(n_mid), stream);
            }
            const uint32_t max_sel = kSinkPages + k_mid + tail_n;
            goss::goss_launch_prefill_topk_meankey_build_plist(
                d_scores_, lp_vslot_layer_ptr(gqa_idx), d_page_list_,
                static_cast<int>(n_kv_), static_cast<int>(max_pages_),
                static_cast<int>(n_pg), static_cast<int>(loc_lo),
                static_cast<int>(n_mid), static_cast<int>(k_mid),
                static_cast<int>(max_sel), pad_lp, stream);
            goss::goss_launch_gqa_flash_prefill_paged_q8q8(
                d_q_rope, pool_layer_ptr(gqa_idx), d_page_list_, d_attn_out, d_flash_acc_,
                static_cast<int>(n), static_cast<int>(n_heads_), static_cast<int>(n_kv_),
                static_cast<int>(pool_pages_), static_cast<int>(max_sel), static_cast<int>(max_sel),
                0, static_cast<int>(pos_start), /*init_acc=*/true, /*finalize=*/true, stream, use_f16_pv_pscale);
            stats_.prefill_sparse_skipped_pgs += static_cast<uint64_t>(n_kv_) * (n_pg - max_sel);
            stats_.prefill_resident_pages     += static_cast<uint64_t>(n_kv_) * max_sel;
            ++stats_.prefill_gpu_topk_calls;
            HIP_CHECK(hipEventRecord(ev_gqa_done_[gqa_idx], stream));
            return;
        }
    }

    ++stats_.prefill_cpu_topk_calls;
    drain_pending_d2h(gqa_idx);

    // 1. Score all middle pages [kSinkPages .. loc_lo - 1] via chunk max-over-queries Mean-Key kernel.
    if (n_mid > 0u && k_mid > 0u) {
        goss2_launch_score_chunk_meankey_max(
            d_q_rope, kmean_layer_ptr(gqa_idx), d_scores_,
            static_cast<int>(n), static_cast<int>(n_heads_), static_cast<int>(n_kv_),
            static_cast<int>(max_pages_), static_cast<int>(kSinkPages), static_cast<int>(n_mid), stream);
        HIP_CHECK(hipMemcpyAsync(h_scores_, d_scores_,
                                 static_cast<size_t>(n_kv_) * n_mid * sizeof(float),
                                 hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
    }

    // 2. Per KV head, build strictly ascending selected logical page lists
    //    [sink ++ sorted sel_mid ++ local+hot], ensure all selected pages are resident
    //    in VRAM pools, and attend in ONE single-pass flash prefill call.
    std::vector<uint32_t> sel[4];
    uint32_t max_sel = 0;

    for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
        auto & head_sel = sel[hkv];
        head_sel.reserve(sparse_prefill_pages_);
        for (uint32_t p = 0; p < kSinkPages; ++p) head_sel.push_back(p);

        if (k_mid > 0u && n_mid > 0u) {
            for (uint32_t i = 0; i < n_mid; ++i) scratch_idx_[i] = static_cast<int32_t>(i);
            const float * sc = h_scores_ + static_cast<size_t>(hkv) * n_mid;
            auto cmp = [sc](int32_t a, int32_t b) {
                return (sc[a] > sc[b]) || (sc[a] == sc[b] && a < b);
            };
            if (k_mid < n_mid) {
                std::nth_element(scratch_idx_.begin(), scratch_idx_.begin() + k_mid,
                                 scratch_idx_.begin() + n_mid, cmp);
            }
            std::vector<uint32_t> mid(k_mid);
            for (uint32_t i = 0; i < k_mid; ++i) mid[i] = kSinkPages + static_cast<uint32_t>(scratch_idx_[i]);
            std::sort(mid.begin(), mid.end());
            for (uint32_t lp : mid) head_sel.push_back(lp);
        }
        for (uint32_t p = loc_lo; p < n_pg; ++p) head_sel.push_back(p);

        if (head_sel.size() > pool_pages_) {
            std::fprintf(stderr, "[Goss2Kv] Sparse prefill sel=%zu exceeds pool_pages=%u (gqa=%u hkv=%u)\n",
                         head_sel.size(), pool_pages_, gqa_idx, hkv);
            std::exit(1);
        }
        stats_.prefill_sparse_skipped_pgs += (n_pg - static_cast<uint32_t>(head_sel.size()));
        max_sel = std::max<uint32_t>(max_sel, static_cast<uint32_t>(head_sel.size()));
    }

    std::vector<MissPage> misses;
    std::vector<VictimFlush> victims;
    const uint64_t stamp = ++lru_stamp_;
    for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
        const size_t hidx = static_cast<size_t>(gqa_idx) * n_kv_ + hkv;
        auto & pool = pools_[hidx];
        for (uint32_t lp : sel[hkv]) pool.pin_if_resident(pt[lp], stamp);
        for (uint32_t lp : sel[hkv]) {
            const PhysPageId phys = pt[lp];
            if (pool.lookup(phys) < 0) {
                if (!get_cold_page(gqa_idx, hkv, phys)) {
                    std::fprintf(stderr, "[Goss2Kv] Sparse prefill missing cold page (gqa=%u hkv=%u lp=%u)\n",
                                 gqa_idx, hkv, lp);
                    std::exit(1);
                }
                bool hit = false, recycled = false;
                PhysPageId ev = kInvalidPhysPage;
                const int32_t vslot = pool.acquire(phys, stamp, hit, ev, recycled);
                if (vslot < 0) {
                    std::fprintf(stderr, "[Goss2Kv] Sparse prefill pool acquire failed (gqa=%u hkv=%u lp=%u)\n",
                                 gqa_idx, hkv, lp);
                    std::exit(1);
                }
                if (ev != kInvalidPhysPage && !get_cold_page(gqa_idx, hkv, ev)) {
                    victims.push_back({hkv, ev, vslot, slot_to_lp_[hidx][static_cast<size_t>(vslot)]});
                }
                misses.push_back({hkv, phys, vslot, lp});
                slot_to_lp_[hidx][static_cast<size_t>(vslot)] = lp;
                ++stats_.prefill_cold_pages;
            } else {
                ++stats_.prefill_resident_pages;
            }
        }
    }

    if (!victims.empty()) {
        flush_victims(gqa_idx, victims, stream);
    }
    if (!misses.empty()) {
        lp_vslot_dirty_[gqa_idx] = 1;
        bool dummy_synced = false;
        load_miss_pages(gqa_idx, misses, 0u, nullptr, 0u, false, dummy_synced, stream);
    }

    if (max_sel > 0u) {
        HIP_CHECK(hipEventSynchronize(ev_plist_h2d_done_));
        for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
            const auto & pool = pools_[static_cast<size_t>(gqa_idx) * n_kv_ + hkv];
            for (uint32_t i = 0; i < max_sel; ++i) {
                if (i < sel[hkv].size()) {
                    const uint32_t lp = sel[hkv][i];
                    h_page_list_[static_cast<size_t>(hkv) * max_sel + i] =
                        make_int2(pool.lookup(pt[lp]), static_cast<int32_t>(lp));
                } else {
                    h_page_list_[static_cast<size_t>(hkv) * max_sel + i] = make_int2(0, pad_lp);
                }
            }
        }
        HIP_CHECK(hipMemcpyAsync(d_page_list_, h_page_list_,
                                 static_cast<size_t>(n_kv_) * max_sel * sizeof(int2),
                                 hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipEventRecord(ev_plist_h2d_done_, stream));
        goss::goss_launch_gqa_flash_prefill_paged_q8q8(
            d_q_rope, pool_layer_ptr(gqa_idx), d_page_list_, d_attn_out, d_flash_acc_,
            static_cast<int>(n), static_cast<int>(n_heads_), static_cast<int>(n_kv_),
            static_cast<int>(pool_pages_), static_cast<int>(max_sel), static_cast<int>(max_sel),
            0, static_cast<int>(pos_start), /*init_acc=*/true, /*finalize=*/true, stream, use_f16_pv_pscale);
    }
    HIP_CHECK(hipEventRecord(ev_gqa_done_[gqa_idx], stream));
}

bool Goss2KvSubstrate::attend_decode_or_verify(uint32_t gqa_idx, NodeId id,
                                               const float * d_q_rope, float * d_attn_out, float * d_splitk_buf,
                                               uint32_t n, uint32_t pos_start,
                                               const MacroBlockStep & step,
                                               hipStream_t stream) {
    bool synced_compute = false;
    const auto & pt           = tree_.page_table(id);
    const uint32_t committed  = (pos_start + n) / page_tokens_;
    const uint32_t p_wlo      = pos_start / page_tokens_;
    const uint32_t p_whi      = (pos_start + n - 1u) / page_tokens_;

    uint32_t n_pages_q[kMaxVerifyN], loc_lo_q[kMaxVerifyN], p_end_q[kMaxVerifyN], n_mid_q[kMaxVerifyN];
    uint32_t n_pages_max = 0, n_mid_max = 0;
    bool any_sparse = false;

    for (uint32_t tq = 0; tq < n; ++tq) {
        const uint32_t pq = pos_start + tq;
        n_pages_q[tq] = pq / page_tokens_ + 1u;
        loc_lo_q[tq]  = std::max(kSinkPages, (n_pages_q[tq] > kLocalPages) ? (n_pages_q[tq] - kLocalPages) : 0u);
        p_end_q[tq]   = std::min(loc_lo_q[tq], committed);
        n_mid_q[tq]   = (p_end_q[tq] > kSinkPages) ? (p_end_q[tq] - kSinkPages) : 0u;
        n_pages_max   = std::max(n_pages_max, n_pages_q[tq]);
        if (!all_pages_parity_ && n_pages_q[tq] > active_pages_) {
            any_sparse = true;
            n_mid_max  = std::max(n_mid_max, n_mid_q[tq]);
        }
    }

    // Fast / Exact Dense Path (n_pages_max <= active_pages_ or parity mode)
    if (!any_sparse) {
        ++stats_.decode_dense_calls;
        const uint64_t stamp = ++lru_stamp_;
        std::vector<MissPage> misses;
        std::vector<VictimFlush> victims;
        uint32_t recycled_writes = 0;
        bool need_drain = false;
        for (uint32_t hkv = 0; hkv < n_kv_ && !need_drain; ++hkv) {
            const auto & pool = pools_[static_cast<size_t>(gqa_idx) * n_kv_ + hkv];
            for (uint32_t p = 0; p < n_pages_max; ++p) {
                if (pool.lookup(pt[p]) < 0) { need_drain = true; break; }
            }
        }
        if (need_drain) drain_pending_d2h(gqa_idx);
        for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
            const size_t hidx = static_cast<size_t>(gqa_idx) * n_kv_ + hkv;
            auto & pool = pools_[hidx];
            for (uint32_t p = 0; p < n_pages_max; ++p) pool.pin_if_resident(pt[p], stamp);
            for (uint32_t p = 0; p < n_pages_max; ++p) {
                if (pool.lookup(pt[p]) < 0) {
                    bool hit = false, recycled = false;
                    PhysPageId ev = kInvalidPhysPage;
                    const int32_t vslot = pool.acquire(pt[p], stamp, hit, ev, recycled);
                    if (ev != kInvalidPhysPage && !get_cold_page(gqa_idx, hkv, ev)) {
                        victims.push_back({hkv, ev, vslot, slot_to_lp_[hidx][static_cast<size_t>(vslot)]});
                    }
                    if (recycled) ++recycled_writes;
                    misses.push_back({hkv, pt[p], vslot, p});
                    slot_to_lp_[hidx][static_cast<size_t>(vslot)] = p;
                }
            }
        }
        if (!victims.empty()) {
            flush_victims(gqa_idx, victims, stream);
            synced_compute = true;
        }
        load_miss_pages(gqa_idx, misses, recycled_writes, &step, n, true, synced_compute, stream);
        if (!misses.empty()) lp_vslot_dirty_[gqa_idx] = 1;

        HIP_CHECK(hipEventSynchronize(ev_plist_h2d_done_));
        for (uint32_t tq = 0; tq < n; ++tq) {
            for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
                const auto & pool = pools_[static_cast<size_t>(gqa_idx) * n_kv_ + hkv];
                int2 * dst = h_page_list_ + (static_cast<size_t>(tq) * n_kv_ + hkv) * n_pages_max;
                for (uint32_t p = 0; p < n_pages_q[tq]; ++p) {
                    dst[p] = make_int2(pool.lookup(pt[p]), static_cast<int32_t>(p));
                }
                for (uint32_t p = n_pages_q[tq]; p < n_pages_max; ++p) {
                    dst[p] = make_int2(-1, 0);
                }
            }
        }
        HIP_CHECK(hipMemcpyAsync(d_page_list_, h_page_list_,
                                 static_cast<size_t>(n) * n_kv_ * n_pages_max * sizeof(int2),
                                 hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipEventRecord(ev_plist_h2d_done_, stream));
        if (flash6_) {
            goss2_launch_gqa_attn_paged_q8q8_flash6(
                d_q_rope, pool_layer_ptr(gqa_idx), d_page_list_, d_attn_out, d_splitk_buf,
                static_cast<int>(n), static_cast<int>(n_heads_), static_cast<int>(n_kv_),
                static_cast<int>(pool_pages_), static_cast<int>(pos_start),
                static_cast<int>(n_pages_max), static_cast<int>(n_pages_max), stream);
        } else {
            goss::goss_launch_gqa_attn_paged_q8q8_splitk(
                d_q_rope, pool_layer_ptr(gqa_idx), d_page_list_, d_attn_out, d_splitk_buf,
                static_cast<int>(n), static_cast<int>(n_heads_), static_cast<int>(n_kv_),
                static_cast<int>(pool_pages_), static_cast<int>(pos_start),
                static_cast<int>(n_pages_max), static_cast<int>(n_pages_max), stream);
        }
        HIP_CHECK(hipEventRecord(ev_gqa_done_[gqa_idx], stream));
        return synced_compute;
    }

    // Sparse Mean-Key Top-K Path (active working set <= 64 MiB/L MALL cap!)
    ++stats_.decode_sparse_calls;
    if (gpu_topk_ && !shared_topk_ && !anchored_topk_ && n_pages_max <= pool_pages_) {
        bool all_resident = true;
        const bool need_sync_lp = lp_vslot_dirty_[gqa_idx]
                               || (lp_vslot_node_[gqa_idx] != id)
                               || (n_pages_max > lp_vslot_synced_pages_[gqa_idx]);
        if (need_sync_lp) {
            for (uint32_t hkv = 0; hkv < n_kv_ && all_resident; ++hkv) {
                const auto & pool = pools_[static_cast<size_t>(gqa_idx) * n_kv_ + hkv];
                for (uint32_t p = 0; p < n_pages_max; ++p) {
                    if (pool.lookup(pt[p]) < 0) {
                        all_resident = false;
                        break;
                    }
                }
            }
            if (all_resident) {
                HIP_CHECK(hipEventSynchronize(ev_lp_h2d_done_[gqa_idx]));
                int32_t * h_lp = host_lp_vslot_layer_ptr(gqa_idx);
                for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
                    const auto & pool = pools_[static_cast<size_t>(gqa_idx) * n_kv_ + hkv];
                    int32_t * row = h_lp + static_cast<size_t>(hkv) * max_pages_;
                    for (uint32_t p = 0; p < n_pages_max; ++p) {
                        row[p] = pool.lookup(pt[p]);
                    }
                }
                HIP_CHECK(hipMemcpyAsync(lp_vslot_layer_ptr(gqa_idx), h_lp,
                                         static_cast<size_t>(n_kv_) * max_pages_ * sizeof(int32_t),
                                         hipMemcpyHostToDevice, stream));
                HIP_CHECK(hipEventRecord(ev_lp_h2d_done_[gqa_idx], stream));
                lp_vslot_dirty_[gqa_idx]        = 0;
                lp_vslot_node_[gqa_idx]         = id;
                lp_vslot_synced_pages_[gqa_idx] = n_pages_max;
            }
        }
        if (all_resident) {
            if (n_mid_max > 0u) {
                goss::goss_launch_score_pages_meankey(
                    d_q_rope, kmean_layer_ptr(gqa_idx), d_scores_,
                    static_cast<int>(n), static_cast<int>(n_heads_), static_cast<int>(n_kv_),
                    static_cast<int>(max_pages_), static_cast<int>(kSinkPages), static_cast<int>(n_mid_max), stream);
            }
            const uint32_t max_sel = std::min(n_pages_max, std::max(active_pages_, kSinkPages + kLocalPages + 1u));
            goss2_launch_topk_meankey_build_plist(
                d_scores_, lp_vslot_layer_ptr(gqa_idx), d_page_list_,
                static_cast<int>(n), static_cast<int>(n_kv_), static_cast<int>(max_pages_),
                static_cast<int>(n_mid_max), static_cast<int>(active_pages_),
                static_cast<int>(pos_start), static_cast<int>(committed),
                static_cast<int>(max_sel), stream);
            if (flash6_) {
                goss2_launch_gqa_attn_paged_q8q8_flash6(
                    d_q_rope, pool_layer_ptr(gqa_idx), d_page_list_,
                    d_attn_out, d_splitk_buf,
                    static_cast<int>(n), static_cast<int>(n_heads_), static_cast<int>(n_kv_),
                    static_cast<int>(pool_pages_), static_cast<int>(pos_start),
                    static_cast<int>(max_sel), static_cast<int>(max_sel), stream);
            } else {
                goss::goss_launch_gqa_attn_paged_q8q8_splitk(
                    d_q_rope, pool_layer_ptr(gqa_idx), d_page_list_,
                    d_attn_out, d_splitk_buf,
                    static_cast<int>(n), static_cast<int>(n_heads_), static_cast<int>(n_kv_),
                    static_cast<int>(pool_pages_), static_cast<int>(pos_start),
                    static_cast<int>(max_sel), static_cast<int>(max_sel), stream);
            }
            has_frontier_[gqa_idx] = 0;
            HIP_CHECK(hipEventRecord(ev_gqa_done_[gqa_idx], stream));
            return synced_compute;
        }
    }

    if (n_mid_max > 0u) {
        goss::goss_launch_score_pages_meankey(
            d_q_rope, kmean_layer_ptr(gqa_idx), d_scores_,
            static_cast<int>(n), static_cast<int>(n_heads_), static_cast<int>(n_kv_),
            static_cast<int>(max_pages_), static_cast<int>(kSinkPages), static_cast<int>(n_mid_max), stream);
        HIP_CHECK(hipMemcpyAsync(h_scores_, d_scores_,
                                 static_cast<size_t>(n) * n_kv_ * n_mid_max * sizeof(float),
                                 hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        synced_compute = true;
    }

    std::vector<uint32_t> sel_lps[kMaxVerifyN][4];
    if (shared_topk_ && n > 1u && n_mid_max > 0u) {
        const uint32_t p_end_min = p_end_q[0];
        const uint32_t max_tail  = n_pages_max - p_end_min;
        const uint32_t k_mid_shared = (active_pages_ > kSinkPages + max_tail)
                                    ? std::min(n_mid_max, active_pages_ - kSinkPages - max_tail) : 0u;
        std::vector<float> agg(n_mid_max, -1e38f);
        for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
            std::fill(agg.begin(), agg.end(), -1e38f);
            for (uint32_t tq = 0; tq < n; ++tq) {
                const float * sc = h_scores_ + (static_cast<size_t>(tq) * n_kv_ + hkv) * n_mid_max;
                for (uint32_t i = 0; i < n_mid_q[tq]; ++i) {
                    if (sc[i] > agg[i]) agg[i] = sc[i];
                }
            }
            std::vector<uint32_t> sel_mid;
            if (k_mid_shared > 0u) {
                for (uint32_t i = 0; i < n_mid_max; ++i) scratch_idx_[i] = static_cast<int32_t>(i);
                const float * sc = agg.data();
                auto cmp = [sc](int32_t a, int32_t b) {
                    return (sc[a] > sc[b]) || (sc[a] == sc[b] && a < b);
                };
                const uint32_t k_front = std::min(n_mid_max, k_mid_shared + kFrontierK);
                if (k_front < n_mid_max) {
                    std::nth_element(scratch_idx_.begin(), scratch_idx_.begin() + k_front,
                                     scratch_idx_.begin() + n_mid_max, cmp);
                }
                if (k_mid_shared < k_front) {
                    std::nth_element(scratch_idx_.begin(), scratch_idx_.begin() + k_mid_shared,
                                     scratch_idx_.begin() + k_front, cmp);
                }
                sel_mid.resize(k_mid_shared);
                for (uint32_t i = 0; i < k_mid_shared; ++i) {
                    sel_mid[i] = kSinkPages + static_cast<uint32_t>(scratch_idx_[i]);
                }
                std::sort(sel_mid.begin(), sel_mid.end());

                const size_t hidx = static_cast<size_t>(gqa_idx) * n_kv_ + hkv;
                prev_topk_[hidx].clear();
                prev_topk_[hidx].reserve(k_mid_shared);
                for (uint32_t lp : sel_mid) prev_topk_[hidx].push_back(pt[lp]);
                auto & front = frontier_phys_[hidx];
                front.clear();
                const uint32_t nf = k_front - k_mid_shared;
                if (nf > 0u) {
                    std::sort(scratch_idx_.begin() + k_mid_shared, scratch_idx_.begin() + k_front, cmp);
                    front.reserve(nf);
                    for (uint32_t i = 0; i < nf; ++i) {
                        front.push_back(pt[kSinkPages + static_cast<uint32_t>(scratch_idx_[k_mid_shared + i])]);
                    }
                }
            }
            for (uint32_t tq = 0; tq < n; ++tq) {
                const uint32_t np = n_pages_q[tq];
                const uint32_t pe = p_end_q[tq];
                auto & out = sel_lps[tq][hkv];
                out.clear();
                if (np <= active_pages_ || n_mid_q[tq] == 0u) {
                    out.resize(np);
                    for (uint32_t p = 0; p < np; ++p) out[p] = p;
                } else {
                    out.reserve(kSinkPages + sel_mid.size() + (np - pe));
                    for (uint32_t p = 0; p < kSinkPages; ++p) out.push_back(p);
                    for (uint32_t lp : sel_mid) {
                        if (lp < pe) out.push_back(lp);
                    }
                    for (uint32_t p = pe; p < np; ++p) out.push_back(p);
                }
            }
        }
    } else if (anchored_topk_ && n > 1u && n_mid_max > 0u) {
        // Causal anchored Top-K: tq=0 scores and picks sel_mid identically to N=1;
        // tq=1..n-1 causally reuse only sel_mid pages strictly before p_end_q[tq].
        const uint32_t np0   = n_pages_q[0];
        const uint32_t pe0   = p_end_q[0];
        const uint32_t nmid0 = n_mid_q[0];
        const uint32_t tail0 = np0 - pe0;
        const uint32_t k_mid0 = (active_pages_ > kSinkPages + tail0)
                              ? std::min(nmid0, active_pages_ - kSinkPages - tail0) : 0u;
        auto select_mid_for = [&](uint32_t tq, uint32_t hkv, uint32_t nmid, uint32_t k_mid,
                                  bool save_frontier, std::vector<uint32_t> & out_mid) {
            out_mid.clear();
            if (k_mid == 0u || nmid == 0u) return;
            for (uint32_t i = 0; i < nmid; ++i) scratch_idx_[i] = static_cast<int32_t>(i);
            const float * sc = h_scores_ + (static_cast<size_t>(tq) * n_kv_ + hkv) * n_mid_max;
            auto cmp = [sc](int32_t a, int32_t b) {
                return (sc[a] > sc[b]) || (sc[a] == sc[b] && a < b);
            };
            const uint32_t k_front = save_frontier ? std::min(nmid, k_mid + kFrontierK) : k_mid;
            if (k_front < nmid) {
                std::nth_element(scratch_idx_.begin(), scratch_idx_.begin() + k_front,
                                 scratch_idx_.begin() + nmid, cmp);
            }
            if (k_mid < k_front) {
                std::nth_element(scratch_idx_.begin(), scratch_idx_.begin() + k_mid,
                                 scratch_idx_.begin() + k_front, cmp);
            }
            out_mid.resize(k_mid);
            for (uint32_t i = 0; i < k_mid; ++i) out_mid[i] = kSinkPages + static_cast<uint32_t>(scratch_idx_[i]);
            std::sort(out_mid.begin(), out_mid.end());
            if (save_frontier) {
                const size_t hidx = static_cast<size_t>(gqa_idx) * n_kv_ + hkv;
                prev_topk_[hidx].clear();
                prev_topk_[hidx].reserve(k_mid);
                for (uint32_t lp : out_mid) prev_topk_[hidx].push_back(pt[lp]);
                auto & front = frontier_phys_[hidx];
                front.clear();
                const uint32_t nf = k_front - k_mid;
                if (nf > 0u) {
                    std::sort(scratch_idx_.begin() + k_mid, scratch_idx_.begin() + k_front, cmp);
                    front.reserve(nf);
                    for (uint32_t i = 0; i < nf; ++i) {
                        front.push_back(pt[kSinkPages + static_cast<uint32_t>(scratch_idx_[k_mid + i])]);
                    }
                }
            }
        };

        std::vector<uint32_t> sel_mid;
        std::vector<uint32_t> tmp_mid;
        for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
            sel_mid.clear();
            if (np0 > active_pages_ && nmid0 > 0u && k_mid0 > 0u) {
                select_mid_for(0u, hkv, nmid0, k_mid0, true, sel_mid);
            }
            for (uint32_t tq = 0; tq < n; ++tq) {
                const uint32_t np = n_pages_q[tq];
                const uint32_t pe = p_end_q[tq];
                auto & out = sel_lps[tq][hkv];
                out.clear();
                if (np <= active_pages_ || n_mid_q[tq] == 0u) {
                    out.resize(np);
                    for (uint32_t p = 0; p < np; ++p) out[p] = p;
                } else if (!sel_mid.empty()) {
                    out.reserve(kSinkPages + sel_mid.size() + (np - pe));
                    for (uint32_t p = 0; p < kSinkPages; ++p) out.push_back(p);
                    for (uint32_t lp : sel_mid) {
                        if (lp < pe) out.push_back(lp);
                    }
                    for (uint32_t p = pe; p < np; ++p) out.push_back(p);
                } else {
                    const uint32_t nmid     = n_mid_q[tq];
                    const uint32_t tail_cnt = np - pe;
                    const uint32_t k_mid    = (active_pages_ > kSinkPages + tail_cnt)
                                            ? std::min(nmid, active_pages_ - kSinkPages - tail_cnt) : 0u;
                    select_mid_for(tq, hkv, nmid, k_mid, false, tmp_mid);
                    out.reserve(kSinkPages + tmp_mid.size() + tail_cnt);
                    for (uint32_t p = 0; p < kSinkPages; ++p) out.push_back(p);
                    for (uint32_t lp : tmp_mid) out.push_back(lp);
                    for (uint32_t p = pe; p < np; ++p) out.push_back(p);
                }
            }
        }
    } else {
    for (uint32_t tq = 0; tq < n; ++tq) {
        const uint32_t np   = n_pages_q[tq];
        const uint32_t pe   = p_end_q[tq];
        const uint32_t nmid = n_mid_q[tq];
        for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
            auto & out = sel_lps[tq][hkv];
            out.clear();
            if (np <= active_pages_ || nmid == 0u) {
                out.resize(np);
                for (uint32_t p = 0; p < np; ++p) out[p] = p;
            } else {
                const uint32_t tail_cnt = np - pe;
                const uint32_t k_mid = (active_pages_ > kSinkPages + tail_cnt)
                                     ? std::min(nmid, active_pages_ - kSinkPages - tail_cnt) : 0u;
                std::vector<uint32_t> sel_mid;
                if (k_mid > 0u) {
                    for (uint32_t i = 0; i < nmid; ++i) scratch_idx_[i] = static_cast<int32_t>(i);
                    const float * sc = h_scores_ + (static_cast<size_t>(tq) * n_kv_ + hkv) * n_mid_max;
                    auto cmp = [sc](int32_t a, int32_t b) {
                        return (sc[a] > sc[b]) || (sc[a] == sc[b] && a < b);
                    };
                    const uint32_t k_front = std::min(nmid, k_mid + kFrontierK);
                    if (k_front < nmid) {
                        std::nth_element(scratch_idx_.begin(), scratch_idx_.begin() + k_front,
                                         scratch_idx_.begin() + nmid, cmp);
                    }
                    if (k_mid < k_front) {
                        std::nth_element(scratch_idx_.begin(), scratch_idx_.begin() + k_mid,
                                         scratch_idx_.begin() + k_front, cmp);
                    }
                    sel_mid.resize(k_mid);
                    for (uint32_t i = 0; i < k_mid; ++i) sel_mid[i] = kSinkPages + static_cast<uint32_t>(scratch_idx_[i]);
                    std::sort(sel_mid.begin(), sel_mid.end());

                    if (tq == 0u) {
                        const size_t hidx = static_cast<size_t>(gqa_idx) * n_kv_ + hkv;
                        prev_topk_[hidx].clear();
                        prev_topk_[hidx].reserve(k_mid);
                        for (uint32_t lp : sel_mid) prev_topk_[hidx].push_back(pt[lp]);
                        auto & front = frontier_phys_[hidx];
                        front.clear();
                        const uint32_t nf = k_front - k_mid;
                        if (nf > 0u) {
                            std::sort(scratch_idx_.begin() + k_mid, scratch_idx_.begin() + k_front, cmp);
                            front.reserve(nf);
                            for (uint32_t i = 0; i < nf; ++i) {
                                front.push_back(pt[kSinkPages + static_cast<uint32_t>(scratch_idx_[k_mid + i])]);
                            }
                        }
                    }
                }
                out.reserve(kSinkPages + k_mid + tail_cnt);
                for (uint32_t p = 0; p < kSinkPages; ++p) out.push_back(p);
                for (uint32_t lp : sel_mid)               out.push_back(lp);
                for (uint32_t p = pe; p < np; ++p)        out.push_back(p);
            }
        }
    }
    }
    has_frontier_[gqa_idx] = (n_pages_q[0] > active_pages_ && n_mid_q[0] > 0u) ? 1 : 0;

    // Union residency batching (40K pool eliminates 2-batch splits for N=8!)
    std::vector<uint8_t> in_union(static_cast<size_t>(n_kv_) * max_pages_, 0);
    std::vector<uint32_t> union_lps[4];
    uint32_t b0 = 0;
    while (b0 < n) {
        uint32_t ucnt[4] = {0, 0, 0, 0};
        for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
            union_lps[hkv].clear();
            for (uint32_t p = p_wlo; p <= p_whi; ++p) {
                const size_t fi = static_cast<size_t>(hkv) * max_pages_ + p;
                if (!in_union[fi]) { in_union[fi] = 1; union_lps[hkv].push_back(p); ++ucnt[hkv]; }
            }
        }
        uint32_t b1 = b0;
        while (b1 < n) {
            bool fits = true;
            for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
                uint32_t add = 0;
                for (uint32_t lp : sel_lps[b1][hkv]) {
                    if (!in_union[static_cast<size_t>(hkv) * max_pages_ + lp]) ++add;
                }
                if (ucnt[hkv] + add > pool_pages_) { fits = false; break; }
            }
            if (!fits && b1 > b0) break;
            for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
                for (uint32_t lp : sel_lps[b1][hkv]) {
                    const size_t fi = static_cast<size_t>(hkv) * max_pages_ + lp;
                    if (!in_union[fi]) { in_union[fi] = 1; union_lps[hkv].push_back(lp); ++ucnt[hkv]; }
                }
            }
            ++b1;
        }
        for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
            for (uint32_t lp : union_lps[hkv]) in_union[static_cast<size_t>(hkv) * max_pages_ + lp] = 0;
        }

        const uint64_t stamp = ++lru_stamp_;
        std::vector<MissPage> misses;
        std::vector<VictimFlush> victims;
        uint32_t recycled_writes = 0;
        drain_pending_d2h(gqa_idx);
        for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
            const size_t hidx = static_cast<size_t>(gqa_idx) * n_kv_ + hkv;
            auto & pool = pools_[hidx];
            for (uint32_t lp : union_lps[hkv]) pool.pin_if_resident(pt[lp], stamp);
            for (uint32_t lp : union_lps[hkv]) {
                const PhysPageId phys = pt[lp];
                if (pool.lookup(phys) < 0) {
                    bool hit = false, recycled = false;
                    PhysPageId ev = kInvalidPhysPage;
                    const int32_t vslot = pool.acquire(phys, stamp, hit, ev, recycled);
                    if (ev != kInvalidPhysPage && !get_cold_page(gqa_idx, hkv, ev)) {
                        victims.push_back({hkv, ev, vslot, slot_to_lp_[hidx][static_cast<size_t>(vslot)]});
                    }
                    if (recycled) ++recycled_writes;
                    misses.push_back({hkv, phys, vslot, lp});
                    slot_to_lp_[hidx][static_cast<size_t>(vslot)] = lp;
                }
            }
        }
        if (!victims.empty()) {
            flush_victims(gqa_idx, victims, stream);
            synced_compute = true;
        }
        load_miss_pages(gqa_idx, misses, recycled_writes, &step, n, true, synced_compute, stream);
        if (!misses.empty()) lp_vslot_dirty_[gqa_idx] = 1;

        const uint32_t bn = b1 - b0;
        uint32_t max_sel = 0;
        for (uint32_t tq = b0; tq < b1; ++tq) {
            for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
                max_sel = std::max<uint32_t>(max_sel, static_cast<uint32_t>(sel_lps[tq][hkv].size()));
            }
        }
        HIP_CHECK(hipEventSynchronize(ev_plist_h2d_done_));
        for (uint32_t ti = 0; ti < bn; ++ti) {
            const uint32_t tq = b0 + ti;
            for (uint32_t hkv = 0; hkv < n_kv_; ++hkv) {
                const auto & pool = pools_[static_cast<size_t>(gqa_idx) * n_kv_ + hkv];
                int2 * dst = h_page_list_ + (static_cast<size_t>(ti) * n_kv_ + hkv) * max_sel;
                const auto & v = sel_lps[tq][hkv];
                for (uint32_t i = 0; i < v.size(); ++i) {
                    dst[i] = make_int2(pool.lookup(pt[v[i]]), static_cast<int32_t>(v[i]));
                }
                for (uint32_t i = static_cast<uint32_t>(v.size()); i < max_sel; ++i) {
                    dst[i] = make_int2(-1, 0);
                }
            }
        }
        HIP_CHECK(hipMemcpyAsync(d_page_list_, h_page_list_,
                                 static_cast<size_t>(bn) * n_kv_ * max_sel * sizeof(int2),
                                 hipMemcpyHostToDevice, stream));
        HIP_CHECK(hipEventRecord(ev_plist_h2d_done_, stream));
        const size_t q_off = static_cast<size_t>(b0) * n_heads_ * head_dim_;
        if (flash6_) {
            goss2_launch_gqa_attn_paged_q8q8_flash6(
                d_q_rope + q_off, pool_layer_ptr(gqa_idx), d_page_list_,
                d_attn_out + q_off, d_splitk_buf,
                static_cast<int>(bn), static_cast<int>(n_heads_), static_cast<int>(n_kv_),
                static_cast<int>(pool_pages_), static_cast<int>(pos_start + b0),
                static_cast<int>(max_sel), static_cast<int>(max_sel), stream);
        } else {
            goss::goss_launch_gqa_attn_paged_q8q8_splitk(
                d_q_rope + q_off, pool_layer_ptr(gqa_idx), d_page_list_,
                d_attn_out + q_off, d_splitk_buf,
                static_cast<int>(bn), static_cast<int>(n_heads_), static_cast<int>(n_kv_),
                static_cast<int>(pool_pages_), static_cast<int>(pos_start + b0),
                static_cast<int>(max_sel), static_cast<int>(max_sel), stream);
        }
        b0 = b1;
    }
    HIP_CHECK(hipEventRecord(ev_gqa_done_[gqa_idx], stream));
    return synced_compute;
}

} // namespace goss2
