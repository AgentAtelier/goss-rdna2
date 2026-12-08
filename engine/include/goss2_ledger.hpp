// SPDX-License-Identifier: MIT
#pragma once

// =============================================================================
// goss2_ledger.hpp — Whole-Machine 4-Tier Resource Ledger & Hard Startup Gate
//
// Enforces the RX 6800 shadow-pricing law before any GPU allocation runs:
//   Tier 1: 128 MiB MALL invariants (active GQA KV <= 64 MiB/L, drafter <= 96 MiB,
//           pool >= 1.5x active to prevent Gate S2 thrashing)
//   Tier 2: 16,185 MiB VRAM budget (zero GTT spill, explicit headroom >= floor)
//   Tier 3: PCIe Gen4 SDMA shadow (544 MiB/step @ N=8, 272 MiB/step @ N=1)
//   Tier 4: Host DDR4 budget (cold KV + FP16 token_embd + CoW GDN snapshots)
// =============================================================================

#include "goss2_hw.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace goss2 {

struct LedgerConfig {
    ModelGeometry geom{};

    // Context & unified paged-semantic KV parameters (always quote at >= 100K)
    uint32_t ctx_len          = 163840; // 160K target
    uint32_t pool_tokens      = 40960;  // 40K VRAM hot pool (avoids 2-batch N=8 splits)
    uint32_t active_tokens    = 16384;  // 16K active Top-K (34 MiB/L < 64 MiB MALL cap)
    uint32_t ub               = 256;    // micro-batch scratch width
    uint32_t max_verify_n     = 8;      // N=8 verify (or N=16 for B=2 parallel branches)
    uint32_t slab_pages       = 64;     // 4,096 tok/slab (8.5 MiB/slab, double-buffered)

    // SDMA shadow staging ring (double-buffered VRAM ring for aux weights/adapters)
    uint64_t sdma_ring_bytes           = 64ull * kMiB;
    uint64_t est_kv_miss_per_block     = 3ull * kMiB;   // Gate S2 p95 = 2.79 MiB/L
    uint64_t aux_stream_per_block      = 0ull;          // e.g. 20 MiB/block for W8 GQA or adapters

    // Drafter / MTP policy (0 MiB in rough v0; <= 96 MiB for MALL burst in v1)
    uint64_t drafter_vram_bytes        = 0ull;
    bool     drafter_expects_mall      = false;
    uint64_t mall_drafter_vram_bytes   = 0ull;
    uint64_t verify_workspace_bytes   = 0ull;          // target taps and compact GDN commit tape

    // Variable-depth looping (e.g. Looped-Qwen3.8-27B: T=1..3 on macro-blocks 6..9)
    uint32_t loop_passes               = 1;             // T=1 stock, T=2 (80L), T=3 (96L)
    uint32_t loop_macro_blocks         = 4;             // 4 macro-blocks = 16 layers (24..39)
    uint64_t loop_adapter_vram_bytes   = 0ull;          // ~240 MiB if resident (0 if T=1 or SDMA-streamed)
    bool     loop_per_pass_kv          = false;         // true if passes t>=2 allocate own KV spaces

    // Host CoW snapshot slots (each GDN snapshot = ~149.6 MiB)
    uint32_t host_gdn_snapshots        = 4;

    // Mallard MLA (q4_1 g32) + FP8 Indexer (Top-4,096) full-VRAM KV mode
    bool     mallard_kv                      = false;
    uint64_t mallard_kv_bytes_per_token      = 12656ull;
    uint64_t mallard_max_layer_record_bytes  = 816ull;
    uint64_t mallard_weight_bytes            = 0ull;
    uint64_t mallard_workspace_bytes         = 0ull;
    uint32_t mallard_topk                    = 4096u;

    // Platform ceilings
    uint64_t vram_usable_bytes         = Rx6800Spec::kVramUsableBytes;
    uint64_t vram_reserve_bytes        = Rx6800Spec::kVramDefaultReserve;
    uint64_t host_ram_budget_bytes     = Rx6800Spec::kHostRamDefaultBudget;
};

struct LedgerReport {
    bool ok = false;
    std::vector<std::string> errors;
    std::vector<std::string> warnings;

    // Effective KV layer count (16 base, plus extra looped GQA layers if loop_per_pass_kv)
    uint32_t effective_gqa_kv_spaces = 0;

    // Tier 1: MALL (128 MiB)
    uint64_t mall_active_kv_per_layer_bytes = 0;
    uint64_t mall_drafter_bytes             = 0;
    double   pool_to_active_ratio           = 0.0;

    // Tier 2: VRAM (16,185 MiB)
    uint64_t vram_trunk_bytes        = 0;
    uint64_t vram_gdn_state_bytes    = 0;
    uint64_t vram_kv_pool_bytes      = 0;
    uint64_t vram_kv_meankey_bytes   = 0;
    uint64_t vram_kv_slab_meta_bytes = 0;
    uint64_t vram_kv_total_bytes     = 0;
    uint64_t vram_sdma_ring_bytes    = 0;
    uint64_t vram_scratch_bytes      = 0;
    uint64_t vram_drafter_bytes      = 0;
    uint64_t vram_loop_adapter_bytes = 0;
    uint64_t vram_total_alloc_bytes  = 0;
    int64_t  vram_free_after_alloc   = 0;

    // Tier 3: SDMA Shadow per macro-block (34 MiB @ N=8, 17 MiB @ N=1)
    uint64_t sdma_per_block_bytes    = 0;
    double   sdma_shadow_util_n8     = 0.0;
    double   sdma_shadow_util_n1     = 0.0;

    // Tier 4: Host RAM at full ctx occupancy
    uint64_t host_embed_bytes        = 0;
    uint64_t host_cold_kv_bytes      = 0;
    uint64_t host_gdn_snaps_bytes    = 0;
    uint64_t host_bounce_bytes       = 0;
    uint64_t host_total_bytes        = 0;

    // Decode bandwidth multiplier from variable-depth looping (1.0 at T=1)
    double   decode_weight_bw_mult   = 1.0;

    std::string format() const {
        auto mib = [](uint64_t b) { return double(b) / double(kMiB); };
        auto smib = [](int64_t b) { return double(b) / double(kMiB); };
        char buf[2048];
        std::string out;
        std::snprintf(buf, sizeof(buf),
            "=== GOSS2 4-Tier RX 6800 Resource Ledger [%s] ===\n"
            "Tier 1 (MALL 128 MiB):\n"
            "  Active GQA KV / layer : %7.2f MiB (cap %.0f MiB; pool/active = %.2fx)\n"
            "  MALL drafter burst    : %7.2f MiB (cap %.0f MiB)\n"
            "Tier 2 (VRAM %.0f MiB usable):\n"
            "  Trunk + head (+MLA)   : %8.2f MiB\n"
            "  GDN state (fixed)     : %8.2f MiB\n"
            "  Unified Paged KV (%2uL): %8.2f MiB (pool %.2f + meankey %.2f + slab/meta %.2f)\n"
            "  SDMA staging ring     : %8.2f MiB\n"
            "  Scratch arena         : %8.2f MiB\n"
            "  Drafter + Loop overlay: %8.2f MiB (drafter %.2f + adapter %.2f)\n"
            "  ---------------------------------------------\n"
            "  TOTAL VRAM ALLOC      : %8.2f MiB  |  FREE: %8.2f MiB\n"
            "Tier 3 (SDMA Shadow behind [3xGDN -> 1xGQA]):\n"
            "  Per macro-block H2D   : %7.2f MiB (%.1f%% of N=8 34 MiB | %.1f%% of N=1 17 MiB)\n"
            "Tier 4 (Host RAM @ full ctx occupancy):\n"
            "  Embed + Cold KV + GDN : %8.2f MiB (embed %.1f + cold_kv %.1f + snaps %.1f + bounce %.1f)\n"
            "Compute / BW Coupling:\n"
            "  Decode weight BW mult : %.3fx\n",
            ok ? "PASS" : "FAIL",
            mib(mall_active_kv_per_layer_bytes), double(Rx6800Spec::kMallActiveKvCapBytes) / double(kMiB),
            pool_to_active_ratio,
            mib(mall_drafter_bytes), double(Rx6800Spec::kMallBurstDrafterCap) / double(kMiB),
            mib(Rx6800Spec::kVramUsableBytes),
            mib(vram_trunk_bytes),
            mib(vram_gdn_state_bytes),
            effective_gqa_kv_spaces, mib(vram_kv_total_bytes),
            mib(vram_kv_pool_bytes), mib(vram_kv_meankey_bytes), mib(vram_kv_slab_meta_bytes),
            mib(vram_sdma_ring_bytes),
            mib(vram_scratch_bytes),
            mib(vram_drafter_bytes + vram_loop_adapter_bytes),
            mib(vram_drafter_bytes), mib(vram_loop_adapter_bytes),
            mib(vram_total_alloc_bytes), smib(vram_free_after_alloc),
            mib(sdma_per_block_bytes), sdma_shadow_util_n8 * 100.0, sdma_shadow_util_n1 * 100.0,
            mib(host_total_bytes), mib(host_embed_bytes), mib(host_cold_kv_bytes),
            mib(host_gdn_snaps_bytes), mib(host_bounce_bytes),
            decode_weight_bw_mult);
        out += buf;
        for (const auto & w : warnings) out += "  [WARN] " + w + "\n";
        for (const auto & e : errors)   out += "  [FAIL] " + e + "\n";
        return out;
    }
};

inline LedgerReport evaluate_ledger(const LedgerConfig & c) {
    LedgerReport r{};
    const auto & g = c.geom;

    if (c.ctx_len == 0 || c.active_tokens == 0 || c.loop_passes == 0 || (!c.mallard_kv && c.pool_tokens == 0)) {
        r.errors.push_back("ctx_len, pool_tokens, active_tokens, and loop_passes must be > 0");
        return r;
    }

    const uint32_t extra_passes = c.loop_passes - 1u;
    const uint32_t looped_gqa   = std::min(c.loop_macro_blocks, g.n_macro_blocks) * g.gqa_per_block;
    r.effective_gqa_kv_spaces   = g.n_gqa_layers() + (c.loop_per_pass_kv ? extra_passes * looped_gqa : 0u);

    // Tier 1: MALL invariants & Tier 2: KV VRAM budget
    const bool     need_slab    = !c.mallard_kv && (c.ctx_len > c.pool_tokens);
    const uint64_t n_spaces     = uint64_t(r.effective_gqa_kv_spaces);
    const uint64_t max_pages    = (uint64_t(c.ctx_len) + g.page_tokens - 1ull) / g.page_tokens;

    if (c.mallard_kv) {
        const uint64_t mall_d_bytes = (c.mall_drafter_vram_bytes > 0ull) ? c.mall_drafter_vram_bytes : c.drafter_vram_bytes;
        r.mall_active_kv_per_layer_bytes = uint64_t(c.mallard_topk) * c.mallard_max_layer_record_bytes;
        r.mall_drafter_bytes             = c.drafter_expects_mall ? mall_d_bytes : 0ull;
        r.pool_to_active_ratio           = double(c.ctx_len) / double(std::max<uint32_t>(1u, c.mallard_topk));

        if (r.mall_active_kv_per_layer_bytes > Rx6800Spec::kMallActiveKvCapBytes) {
            r.errors.push_back("Active GQA KV/layer exceeds 64 MiB MALL-safe cap");
        }
        if (c.drafter_expects_mall && mall_d_bytes > Rx6800Spec::kMallBurstDrafterCap) {
            r.errors.push_back("MALL-burst drafter exceeds 96 MiB MALL burst cap");
        }

        r.vram_trunk_bytes        = g.trunk_weight_bytes + c.mallard_weight_bytes;
        r.vram_gdn_state_bytes    = g.gdn_state_bytes();
        r.vram_kv_pool_bytes      = align256(uint64_t(c.ctx_len) * c.mallard_kv_bytes_per_token);
        r.vram_kv_meankey_bytes   = 0ull;
        r.vram_kv_slab_meta_bytes = align256(c.mallard_workspace_bytes);
        r.vram_kv_total_bytes     = r.vram_kv_pool_bytes + r.vram_kv_slab_meta_bytes;
    } else {
        const uint64_t active_pages = (uint64_t(c.active_tokens) + g.page_tokens - 1ull) / g.page_tokens;
        const uint64_t req_pool     = (uint64_t(c.pool_tokens) + g.page_tokens - 1ull) / g.page_tokens;
        const uint64_t pool_pages   = std::min(max_pages, req_pool);

        const uint64_t mall_d_bytes = (c.mall_drafter_vram_bytes > 0ull) ? c.mall_drafter_vram_bytes : c.drafter_vram_bytes;
        r.mall_active_kv_per_layer_bytes = active_pages * g.kv_layer_page_bytes();
        r.mall_drafter_bytes             = c.drafter_expects_mall ? mall_d_bytes : 0ull;
        r.pool_to_active_ratio           = double(pool_pages) / double(std::max<uint64_t>(1ull, active_pages));

        if (r.mall_active_kv_per_layer_bytes > Rx6800Spec::kMallActiveKvCapBytes) {
            r.errors.push_back("Active GQA KV/layer exceeds 64 MiB MALL-safe cap (triggers 2.38x C1b cliff)");
        }
        if (max_pages > pool_pages && r.pool_to_active_ratio < 1.5) {
            r.errors.push_back("VRAM pool/active ratio < 1.5x causes LRU thrashing (Gate S2 law)");
        }
        if (c.drafter_expects_mall && mall_d_bytes > Rx6800Spec::kMallBurstDrafterCap) {
            r.errors.push_back("MALL-burst drafter exceeds 96 MiB MALL burst cap");
        }

        const uint64_t w_cap    = uint64_t(c.ub) / g.page_tokens + 3ull;
        r.vram_trunk_bytes        = g.trunk_weight_bytes;
        r.vram_gdn_state_bytes    = g.gdn_state_bytes()
                                  + (c.loop_per_pass_kv
                                     ? (g.gdn_state_bytes() * extra_passes * std::min(c.loop_macro_blocks, g.n_macro_blocks))
                                       / g.n_macro_blocks
                                     : 0ull);
        r.vram_kv_pool_bytes      = align256(n_spaces * pool_pages * g.kv_layer_page_bytes());
        r.vram_kv_meankey_bytes   = align256(n_spaces * max_pages * g.n_kv_heads * g.mean_key_head_page_bytes());

        const uint64_t slab_b     = need_slab ? align256(2ull * c.slab_pages * g.kv_layer_page_bytes()) : 0ull;
        const uint64_t acc_b      = need_slab ? align256(uint64_t(c.ub) * g.n_heads * 258ull * 4ull) : 0ull;
        const uint64_t scores_b   = align256(uint64_t(c.max_verify_n) * g.n_kv_heads * max_pages * 4ull);
        const uint64_t plist_b    = align256(uint64_t(c.max_verify_n) * g.n_kv_heads * max_pages * 8ull);
        const uint64_t wslots_b   = align256(uint64_t(g.n_kv_heads) * w_cap * 4ull);
        const uint64_t lp_vslot_b = align256(n_spaces * g.n_kv_heads * max_pages * 4ull);
        r.vram_kv_slab_meta_bytes = slab_b + acc_b + scores_b + plist_b + wslots_b + lp_vslot_b;
        r.vram_kv_total_bytes     = r.vram_kv_pool_bytes + r.vram_kv_meankey_bytes + r.vram_kv_slab_meta_bytes;
    }

    r.vram_sdma_ring_bytes    = align256(c.sdma_ring_bytes);
    r.vram_scratch_bytes      = g.scratch_bytes(c.ub, c.max_verify_n) + c.verify_workspace_bytes;
    r.vram_drafter_bytes      = c.drafter_vram_bytes;
    r.vram_loop_adapter_bytes = c.loop_adapter_vram_bytes;

    r.vram_total_alloc_bytes  = r.vram_trunk_bytes
                              + r.vram_gdn_state_bytes
                              + r.vram_kv_total_bytes
                              + r.vram_sdma_ring_bytes
                              + r.vram_scratch_bytes
                              + r.vram_drafter_bytes
                              + r.vram_loop_adapter_bytes;
    r.vram_free_after_alloc   = int64_t(c.vram_usable_bytes) - int64_t(r.vram_total_alloc_bytes);

    const uint64_t hard_floor = std::min(Rx6800Spec::kVramFloorBytes, c.vram_reserve_bytes);
    if (r.vram_free_after_alloc < int64_t(hard_floor)) {
        r.errors.push_back("VRAM headroom below hard floor (risk of GTT spill)");
    } else if (r.vram_free_after_alloc < int64_t(c.vram_reserve_bytes)) {
        r.warnings.push_back("VRAM headroom below conservative reserve (above hard floor)");
    }

    // Tier 3: SDMA shadow per macro-block
    r.sdma_per_block_bytes = c.est_kv_miss_per_block + c.aux_stream_per_block;
    r.sdma_shadow_util_n8  = double(r.sdma_per_block_bytes) / double(Rx6800Spec::kSdmaShadowPerBlockN8);
    r.sdma_shadow_util_n1  = double(r.sdma_per_block_bytes) / double(Rx6800Spec::kSdmaShadowPerBlockN1);
    if (r.sdma_per_block_bytes > Rx6800Spec::kSdmaShadowPerBlockN8) {
        r.errors.push_back("Per-block SDMA H2D exceeds N=8 zero-stall shadow (34 MiB/block)");
    } else if (r.sdma_per_block_bytes > Rx6800Spec::kSdmaShadowPerBlockN1) {
        r.warnings.push_back("Per-block SDMA H2D fits N=8 shadow (34 MiB) but exceeds N=1 shadow (17 MiB)");
    }
    if (c.aux_stream_per_block > 0 && c.sdma_ring_bytes < 2ull * c.aux_stream_per_block) {
        r.errors.push_back("SDMA staging ring too small for double-buffered aux_stream_per_block");
    }

    // Tier 4: Host RAM at full occupancy
    r.host_embed_bytes     = g.host_embed_bytes();
    r.host_cold_kv_bytes   = c.mallard_kv ? 0ull : (n_spaces * max_pages * g.kv_layer_page_bytes());
    r.host_gdn_snaps_bytes = uint64_t(c.host_gdn_snapshots) * g.gdn_state_bytes();
    r.host_bounce_bytes    = (need_slab ? 2ull * c.slab_pages * g.kv_layer_page_bytes() : 0ull)
                           + 2ull * kMiB; // small pinned bounce buffers
    r.host_total_bytes     = r.host_embed_bytes + r.host_cold_kv_bytes
                           + r.host_gdn_snaps_bytes + r.host_bounce_bytes;
    if (r.host_total_bytes > c.host_ram_budget_bytes) {
        r.errors.push_back("Host RAM at full ctx occupancy exceeds host RAM budget");
    }

    // Compute / bandwidth coupling from variable-depth looping
    const uint32_t eff_blocks = g.n_macro_blocks + extra_passes * std::min(c.loop_macro_blocks, g.n_macro_blocks);
    r.decode_weight_bw_mult   = double(eff_blocks) / double(g.n_macro_blocks);

    r.ok = r.errors.empty();
    return r;
}

struct AutoPoolResult {
    bool ok = false;
    uint32_t pool_tokens = 0;
    LedgerReport report;
};

/// Search for the largest valid pool_tokens (<= ctx_len, aligned to `align_tokens` or `ctx_len` itself)
/// that fits within the VRAM reserve budget, falling back to the largest configuration above the hard floor.
inline AutoPoolResult auto_size_pool_tokens(LedgerConfig c, uint32_t align_tokens = 4096u) {
    if (c.mallard_kv) {
        const LedgerReport rep = evaluate_ledger(c);
        return {rep.ok, c.pool_tokens, rep};
    }
    const uint32_t page = std::max<uint32_t>(1u, c.geom.page_tokens);
    const uint32_t raw_step = (align_tokens > 0 && c.ctx_len >= align_tokens) ? align_tokens : page;
    const uint32_t step = ((raw_step + page - 1u) / page) * page;

    std::vector<uint32_t> candidates;
    if (c.ctx_len > 0) {
        candidates.push_back(c.ctx_len);
    }
    const uint32_t max_aligned = (c.ctx_len / step) * step;
    for (uint32_t p = max_aligned; p >= step; p -= step) {
        if (candidates.empty() || candidates.back() != p) {
            candidates.push_back(p);
        }
        if (p < step) break;
    }
    if (candidates.empty() || candidates.back() != page) {
        candidates.push_back(page);
    }

    AutoPoolResult fallback;
    bool has_fallback = false;
    for (uint32_t p : candidates) {
        LedgerConfig probe = c;
        probe.pool_tokens = p;
        const LedgerReport rep = evaluate_ledger(probe);
        if (rep.ok) {
            if (!has_fallback) {
                fallback = {true, p, rep};
                has_fallback = true;
            }
            if (rep.vram_free_after_alloc >= int64_t(probe.vram_reserve_bytes)) {
                return {true, p, rep};
            }
        }
    }
    if (has_fallback) {
        return fallback;
    }

    LedgerConfig min_cfg = c;
    min_cfg.pool_tokens = candidates.back();
    return {false, min_cfg.pool_tokens, evaluate_ledger(min_cfg)};
}

} // namespace goss2
