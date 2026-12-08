// SPDX-License-Identifier: MIT
#pragma once

// =============================================================================
// goss2_state_tree.hpp — Unified Paged-Semantic KV + Copy-on-Write State Tree
//
// Clean-sheet replacement for flat KV arrays + linear prefix cache:
//   1. Logical sequences share immutable full pages (P=64 tok) via refcounted
//      PhysicalPageIds. Forking a 160K state is O(pages) with ZERO KV copy.
//   2. Appending into a shared partial tail page triggers true Copy-on-Write
//      (copies only that single page, leaving parent intact).
//   3. The VRAM hot pool (VramPagePool) is keyed by PhysicalPageId rather than
//      logical page index — so forked branches and shared prefixes reuse the
//      exact same VRAM slot with zero duplicate residency or redundant H2D.
//   4. Unified Prefill Planner reads already-resident VRAM pages in place and
//      supports both exact-dense and Mean-Key sparse prefill past the hot pool.
// =============================================================================

#include "goss2_hw.hpp"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace goss2 {

using PhysPageId = uint32_t;
using NodeId     = uint32_t;
using GdnSnapId  = uint32_t;

inline constexpr PhysPageId kInvalidPhysPage = 0xFFFFFFFFu;
inline constexpr NodeId     kInvalidNode     = 0xFFFFFFFFu;

// -----------------------------------------------------------------------------
// O(1) Intrusive VRAM LRU keyed by PhysicalPageId (shared across CoW branches)
// -----------------------------------------------------------------------------
class VramPagePool {
public:
    void init(uint32_t pool_slots) {
        pool_slots_ = pool_slots;
        slot_to_phys_.assign(pool_slots_, kInvalidPhysPage);
        lru_prev_.assign(pool_slots_, -1);
        lru_next_.assign(pool_slots_, -1);
        slot_stamp_.assign(pool_slots_, 0ull);
        free_stack_.resize(pool_slots_);
        phys_to_slot_.clear();
        phys_to_slot_.reserve(static_cast<size_t>(pool_slots_) * 2u + 16u);
        reset();
    }

    void reset() noexcept {
        phys_to_slot_.clear();
        std::fill(slot_to_phys_.begin(), slot_to_phys_.end(), kInvalidPhysPage);
        std::fill(lru_prev_.begin(), lru_prev_.end(), -1);
        std::fill(lru_next_.begin(), lru_next_.end(), -1);
        std::fill(slot_stamp_.begin(), slot_stamp_.end(), 0ull);
        for (uint32_t s = 0; s < pool_slots_; ++s) {
            free_stack_[s] = static_cast<int32_t>(pool_slots_ - 1u - s);
        }
        free_top_       = static_cast<int32_t>(pool_slots_);
        lru_head_       = -1;
        lru_tail_       = -1;
        resident_count_ = 0;
    }

    int32_t lookup(PhysPageId phys) const noexcept {
        auto it = phys_to_slot_.find(phys);
        return (it == phys_to_slot_.end()) ? -1 : it->second;
    }

    uint32_t capacity() const noexcept { return pool_slots_; }
    uint32_t resident_count() const noexcept { return resident_count_; }

    void touch(int32_t slot, uint64_t stamp) noexcept {
        slot_stamp_[static_cast<size_t>(slot)] = stamp;
        if (slot == lru_head_) return;
        unlink(slot);
        push_front(slot);
    }

    bool pin_if_resident(PhysPageId phys, uint64_t stamp) noexcept {
        const int32_t s = lookup(phys);
        if (s < 0) return false;
        touch(s, stamp);
        return true;
    }

    // Acquire VRAM slot for `phys`, protected by `stamp`.
    // `recycled_slot` is true when an evicted slot is reused (triggers gfx1030
    // small-H2D coherency fence in SdmaShadowRing!).
    int32_t acquire(PhysPageId phys, uint64_t stamp,
                    bool & was_hit, PhysPageId & evicted_phys, bool & recycled_slot) {
        evicted_phys  = kInvalidPhysPage;
        recycled_slot = false;
        const int32_t existing = lookup(phys);
        if (existing >= 0) {
            touch(existing, stamp);
            was_hit = true;
            return existing;
        }
        was_hit = false;

        int32_t slot = -1;
        if (free_top_ > 0) {
            slot = free_stack_[static_cast<size_t>(--free_top_)];
            ++resident_count_;
        } else {
            int32_t cur = lru_tail_;
            while (cur >= 0 && slot_stamp_[static_cast<size_t>(cur)] == stamp) {
                cur = lru_prev_[static_cast<size_t>(cur)];
            }
            if (cur < 0) return -1; // all pool slots pinned in this step
            slot = cur;
            evicted_phys = slot_to_phys_[static_cast<size_t>(slot)];
            if (evicted_phys != kInvalidPhysPage) {
                phys_to_slot_.erase(evicted_phys);
            }
            unlink(slot);
            recycled_slot = true;
        }

        slot_to_phys_[static_cast<size_t>(slot)] = phys;
        phys_to_slot_[phys]                      = slot;
        slot_stamp_[static_cast<size_t>(slot)]   = stamp;
        push_front(slot);
        return slot;
    }

    // Reclaim VRAM slot when a physical page's refcount drops to 0.
    bool evict_physical(PhysPageId phys) noexcept {
        auto it = phys_to_slot_.find(phys);
        if (it == phys_to_slot_.end()) return false;
        const int32_t s = it->second;
        phys_to_slot_.erase(it);
        unlink(s);
        slot_to_phys_[static_cast<size_t>(s)] = kInvalidPhysPage;
        slot_stamp_[static_cast<size_t>(s)]   = 0ull;
        free_stack_[static_cast<size_t>(free_top_++)] = s;
        --resident_count_;
        return true;
    }

private:
    void unlink(int32_t s) noexcept {
        const int32_t p = lru_prev_[static_cast<size_t>(s)];
        const int32_t n = lru_next_[static_cast<size_t>(s)];
        if (p >= 0) lru_next_[static_cast<size_t>(p)] = n; else lru_head_ = n;
        if (n >= 0) lru_prev_[static_cast<size_t>(n)] = p; else lru_tail_ = p;
        lru_prev_[static_cast<size_t>(s)] = -1;
        lru_next_[static_cast<size_t>(s)] = -1;
    }

    void push_front(int32_t s) noexcept {
        lru_prev_[static_cast<size_t>(s)] = -1;
        lru_next_[static_cast<size_t>(s)] = lru_head_;
        if (lru_head_ >= 0) lru_prev_[static_cast<size_t>(lru_head_)] = s;
        else                lru_tail_ = s;
        lru_head_ = s;
    }

    uint32_t pool_slots_     = 0;
    uint32_t resident_count_ = 0;
    int32_t  free_top_       = 0;
    int32_t  lru_head_       = -1;
    int32_t  lru_tail_       = -1;
    std::unordered_map<PhysPageId, int32_t> phys_to_slot_;
    std::vector<PhysPageId> slot_to_phys_;
    std::vector<int32_t>    lru_prev_;
    std::vector<int32_t>    lru_next_;
    std::vector<uint64_t>   slot_stamp_;
    std::vector<int32_t>    free_stack_;
};

// -----------------------------------------------------------------------------
// Copy-on-Write State Tree (page tables + refcounted physical pages + GDN snap)
// -----------------------------------------------------------------------------
struct AppendResult {
    uint32_t cow_copies      = 0; // 1 if shared partial tail page was copied
    uint32_t new_pages_alloc = 0;
    PhysPageId cow_src_page  = kInvalidPhysPage;
    PhysPageId cow_dst_page  = kInvalidPhysPage;
};

struct PrefillPartition {
    std::vector<int32_t>    resident_vram_slots; // read directly from VRAM (0 H2D!)
    std::vector<PhysPageId> cold_host_pages;     // must stream via SDMA slab
    uint32_t                skipped_sparse = 0;  // skipped by Mean-Key sparse prefill
};

class CowStateTree {
public:
    explicit CowStateTree(uint32_t page_tokens = 64) : page_tokens_(page_tokens) {}

    NodeId create_root() {
        const NodeId id = alloc_node_slot();
        auto & n        = nodes_[id];
        n.alive         = true;
        n.parent        = kInvalidNode;
        n.seq_len       = 0;
        n.gdn_snap_id   = 0;
        n.pages.clear();
        return id;
    }

    // O(num_pages) fork with ZERO KV byte duplication.
    NodeId fork(NodeId src_id) {
        if (!is_alive(src_id)) return kInvalidNode;
        const NodeId dst_id = alloc_node_slot();
        // Copy fields first because alloc_node_slot() may reallocate nodes_.
        const uint32_t seq     = nodes_[src_id].seq_len;
        const GdnSnapId snap   = nodes_[src_id].gdn_snap_id;
        std::vector<PhysPageId> pages = nodes_[src_id].pages;
        for (PhysPageId pid : pages) {
            ++page_refcounts_[pid];
        }
        auto & dst      = nodes_[dst_id];
        dst.alive       = true;
        dst.parent      = src_id;
        dst.seq_len     = seq;
        dst.gdn_snap_id = snap;
        dst.pages       = std::move(pages);
        return dst_id;
    }

    AppendResult append_tokens(NodeId id, uint32_t n_tokens) {
        AppendResult res{};
        if (!is_alive(id) || n_tokens == 0) return res;

        auto & node = nodes_[id];
        const uint32_t old_len    = node.seq_len;
        const uint32_t old_rem    = old_len % page_tokens_;
        const uint32_t new_len    = old_len + n_tokens;
        const uint32_t old_pages  = static_cast<uint32_t>(node.pages.size());
        const uint32_t need_pages = (new_len + page_tokens_ - 1u) / page_tokens_;

        // If appending into a partially filled tail page shared with another branch, CoW it!
        if (old_rem != 0u && old_pages > 0u) {
            const PhysPageId tail = node.pages.back();
            if (page_refcounts_[tail] > 1u) {
                --page_refcounts_[tail];
                const PhysPageId fresh = alloc_phys_page();
                node.pages.back()      = fresh;
                res.cow_copies         = 1;
                res.cow_src_page       = tail;
                res.cow_dst_page       = fresh;
            }
        }

        // Allocate fresh physical pages for any newly crossed page boundaries.
        for (uint32_t p = old_pages; p < need_pages; ++p) {
            node.pages.push_back(alloc_phys_page());
            ++res.new_pages_alloc;
        }
        node.seq_len = new_len;
        return res;
    }

    // Rewind a branch to `new_seq_len`, releasing unreferenced tail pages (and VRAM slots).
    uint32_t rollback_to(NodeId id, uint32_t new_seq_len, GdnSnapId restored_snap,
                         VramPagePool * vram_pool = nullptr) {
        if (!is_alive(id) || new_seq_len > nodes_[id].seq_len) return 0;
        auto & node = nodes_[id];
        const uint32_t keep_pages = (new_seq_len + page_tokens_ - 1u) / page_tokens_;
        uint32_t freed = 0;
        while (node.pages.size() > keep_pages) {
            const PhysPageId pid = node.pages.back();
            node.pages.pop_back();
            if (release_phys_page(pid, vram_pool)) ++freed;
        }
        node.seq_len     = new_seq_len;
        node.gdn_snap_id = restored_snap;
        return freed;
    }

    // Destroy a branch and reclaim every physical page no longer referenced anywhere.
    uint32_t release(NodeId id, VramPagePool * vram_pool = nullptr) {
        if (!is_alive(id)) return 0;
        auto & node = nodes_[id];
        uint32_t freed = 0;
        for (PhysPageId pid : node.pages) {
            if (release_phys_page(pid, vram_pool)) ++freed;
        }
        node.pages.clear();
        node.seq_len = 0;
        node.alive   = false;
        free_nodes_.push_back(id);
        return freed;
    }

    // Count shared full/identical physical pages from position 0 (instant radix prefix match).
    uint32_t shared_prefix_pages(NodeId a, NodeId b) const noexcept {
        if (!is_alive(a) || !is_alive(b)) return 0;
        const auto & pa = nodes_[a].pages;
        const auto & pb = nodes_[b].pages;
        const size_t lim = std::min(pa.size(), pb.size());
        uint32_t shared = 0;
        while (shared < lim && pa[shared] == pb[shared]) {
            ++shared;
        }
        return shared;
    }

    // Partition preceding pages for unified prefill:
    //   - Resident pages in `vram_pool` are read directly in VRAM (0 H2D).
    //   - Cold pages are queued for SDMA slab streaming.
    //   - When `sparse_active_pages > 0` and preceding pages exceed it, only
    //     [sink + local + selected_mid] are kept; the rest are skipped (O(L) prefill).
    PrefillPartition plan_prefill_window(NodeId id, uint32_t up_to_page_excl,
                                         const VramPagePool & vram_pool,
                                         uint32_t sparse_active_pages = 0,
                                         uint32_t sink_pages = 4,
                                         uint32_t local_pages = 16) const {
        PrefillPartition out{};
        if (!is_alive(id)) return out;
        const auto & pages = nodes_[id].pages;
        const uint32_t n   = std::min<uint32_t>(up_to_page_excl, static_cast<uint32_t>(pages.size()));

        const bool use_sparse = (sparse_active_pages > 0u && n > sparse_active_pages);
        const uint32_t keep_sink  = std::min(sink_pages, n);
        const uint32_t local_lo   = (n > local_pages) ? (n - local_pages) : keep_sink;
        const uint32_t mid_avail  = (local_lo > keep_sink) ? (local_lo - keep_sink) : 0u;
        const uint32_t fixed_keep = keep_sink + (n - local_lo);
        const uint32_t mid_budget = (use_sparse && sparse_active_pages > fixed_keep)
                                  ? std::min(mid_avail, sparse_active_pages - fixed_keep)
                                  : mid_avail;

        // Deterministic stride selection stand-in for Mean-Key Top-K in Stage 0 CPU planner.
        uint32_t mid_kept = 0;
        for (uint32_t p = 0; p < n; ++p) {
            const bool is_fixed = (p < keep_sink) || (p >= local_lo);
            bool keep = is_fixed;
            if (!is_fixed) {
                if (!use_sparse) {
                    keep = true;
                } else if (mid_kept < mid_budget) {
                    keep = true;
                    ++mid_kept;
                }
            }
            if (!keep) {
                ++out.skipped_sparse;
                continue;
            }
            const PhysPageId phys = pages[p];
            const int32_t slot    = vram_pool.lookup(phys);
            if (slot >= 0) out.resident_vram_slots.push_back(slot);
            else           out.cold_host_pages.push_back(phys);
        }
        return out;
    }

    bool     is_alive(NodeId id) const noexcept { return id < nodes_.size() && nodes_[id].alive; }
    uint32_t seq_len(NodeId id) const noexcept  { return is_alive(id) ? nodes_[id].seq_len : 0u; }
    uint32_t num_pages(NodeId id) const noexcept {
        return is_alive(id) ? static_cast<uint32_t>(nodes_[id].pages.size()) : 0u;
    }
    const std::vector<PhysPageId> & page_table(NodeId id) const { return nodes_[id].pages; }
    uint32_t live_physical_pages() const noexcept { return live_phys_pages_; }
    uint32_t refcount(PhysPageId pid) const noexcept {
        return (pid < page_refcounts_.size()) ? page_refcounts_[pid] : 0u;
    }

private:
    struct StateNode {
        bool     alive       = false;
        NodeId   parent      = kInvalidNode;
        uint32_t seq_len     = 0;
        GdnSnapId gdn_snap_id = 0;
        std::vector<PhysPageId> pages;
    };

    NodeId alloc_node_slot() {
        if (!free_nodes_.empty()) {
            const NodeId id = free_nodes_.back();
            free_nodes_.pop_back();
            return id;
        }
        const NodeId id = static_cast<NodeId>(nodes_.size());
        nodes_.emplace_back();
        return id;
    }

    PhysPageId alloc_phys_page() {
        ++live_phys_pages_;
        if (!free_phys_.empty()) {
            const PhysPageId pid = free_phys_.back();
            free_phys_.pop_back();
            page_refcounts_[pid] = 1u;
            return pid;
        }
        const PhysPageId pid = static_cast<PhysPageId>(page_refcounts_.size());
        page_refcounts_.push_back(1u);
        return pid;
    }

    bool release_phys_page(PhysPageId pid, VramPagePool * vram_pool) noexcept {
        if (pid >= page_refcounts_.size() || page_refcounts_[pid] == 0u) return false;
        if (--page_refcounts_[pid] == 0u) {
            if (vram_pool) vram_pool->evict_physical(pid);
            free_phys_.push_back(pid);
            --live_phys_pages_;
            return true;
        }
        return false;
    }

    uint32_t page_tokens_     = 64;
    uint32_t live_phys_pages_ = 0;
    std::vector<StateNode>  nodes_;
    std::vector<NodeId>     free_nodes_;
    std::vector<uint32_t>   page_refcounts_;
    std::vector<PhysPageId> free_phys_;
};

} // namespace goss2
