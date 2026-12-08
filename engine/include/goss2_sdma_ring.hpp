// SPDX-License-Identifier: MIT
#pragma once

// =============================================================================
// goss2_sdma_ring.hpp — Dual-Plane SDMA Shadow Ring Scheduler & Coherency Law
//
// Coordinates the async PCIe Gen4 SDMA plane behind [3xGDN -> 1xGQA]:
//   - Double-buffered staging ring (`slot = step & 1`) for auxiliary streams
//     (selective W8 GQA weights or Looped-Qwen adapters) alongside cold KV misses
//   - Enforces the Gate S3 shadow budgets (34 MiB/block @ N=8, 17 MiB @ N=1)
//   - Enforces the gfx1030 coherency law (PATH_B1): any small (34 KiB) H2D write
//     into a RECYCLED VRAM pool slot requires an explicit stream sync before
//     GQA reads that slot, preventing stale L2/MALL line reads.
// =============================================================================

#include "goss2_hw.hpp"
#include "goss2_macro_plan.hpp"

#include <cstdint>

namespace goss2 {

enum class CoherencyAction : uint8_t {
    None                      = 0, // no H2D this block
    EventWaitOnly             = 1, // fresh/ring-buffered write -> async hipStreamWaitEvent
    FullSyncForRecycledKvSlot = 2  // small H2D into recycled VRAM pool slot -> gfx1030 L2/MALL sync
};

struct BlockSdmaJob {
    uint32_t        step_idx               = 0;
    uint8_t         ring_slot              = 0;
    uint32_t        kv_miss_pages          = 0;
    uint32_t        kv_recycled_slot_writes = 0;
    uint64_t        kv_miss_bytes          = 0;
    uint64_t        aux_stream_bytes       = 0;
    uint64_t        total_bytes            = 0;
    bool            within_shadow_budget   = true;
    bool            fits_staging_ring      = true;
    CoherencyAction coherency              = CoherencyAction::None;
};

struct SdmaStepSummary {
    uint64_t total_kv_bytes        = 0;
    uint64_t total_aux_bytes       = 0;
    uint64_t peak_block_bytes      = 0;
    uint32_t blocks_over_shadow    = 0;
    uint32_t blocks_full_sync      = 0;
    uint32_t blocks_event_wait     = 0;
    uint32_t ring_overflow_errors  = 0;
};

class SdmaShadowRing {
public:
    void init(uint64_t total_ring_bytes, uint64_t kv_head_page_bytes = 34816ull) noexcept {
        slot_capacity_bytes_ = total_ring_bytes / 2ull; // double-buffered
        kv_head_page_bytes_  = kv_head_page_bytes;
        reset_stats();
    }

    void reset_stats() noexcept { summary_ = {}; }

    BlockSdmaJob schedule_block(const MacroBlockStep & step,
                                uint32_t verify_n,
                                uint32_t kv_miss_head_pages,
                                uint32_t kv_recycled_slot_writes) noexcept {
        BlockSdmaJob job{};
        job.step_idx                = step.step_idx;
        job.ring_slot               = step.sdma_ring_slot;
        job.kv_miss_pages           = kv_miss_head_pages;
        job.kv_recycled_slot_writes = kv_recycled_slot_writes;
        job.kv_miss_bytes           = uint64_t(kv_miss_head_pages) * kv_head_page_bytes_;
        job.aux_stream_bytes        = step.aux_stream_bytes;
        job.total_bytes             = job.kv_miss_bytes + job.aux_stream_bytes;

        const uint64_t shadow_cap = (verify_n >= 8u)
                                  ? Rx6800Spec::kSdmaShadowPerBlockN8
                                  : Rx6800Spec::kSdmaShadowPerBlockN1;
        job.within_shadow_budget = (job.total_bytes <= shadow_cap);
        job.fits_staging_ring    = (job.aux_stream_bytes <= slot_capacity_bytes_);

        if (kv_recycled_slot_writes > 0u) {
            job.coherency = CoherencyAction::FullSyncForRecycledKvSlot;
            ++summary_.blocks_full_sync;
        } else if (job.total_bytes > 0ull) {
            job.coherency = CoherencyAction::EventWaitOnly;
            ++summary_.blocks_event_wait;
        } else {
            job.coherency = CoherencyAction::None;
        }

        summary_.total_kv_bytes  += job.kv_miss_bytes;
        summary_.total_aux_bytes += job.aux_stream_bytes;
        if (job.total_bytes > summary_.peak_block_bytes) summary_.peak_block_bytes = job.total_bytes;
        if (!job.within_shadow_budget) ++summary_.blocks_over_shadow;
        if (!job.fits_staging_ring)    ++summary_.ring_overflow_errors;
        return job;
    }

    uint64_t slot_capacity_bytes() const noexcept { return slot_capacity_bytes_; }
    const SdmaStepSummary & summary() const noexcept { return summary_; }

private:
    uint64_t        slot_capacity_bytes_ = 32ull * kMiB;
    uint64_t        kv_head_page_bytes_  = 34816ull;
    SdmaStepSummary summary_{};
};

} // namespace goss2
