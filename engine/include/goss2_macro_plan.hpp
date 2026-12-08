// SPDX-License-Identifier: MIT
#pragma once

// =============================================================================
// goss2_macro_plan.hpp — Dual-Plane Macro-Block Scheduler & Continuous N Ladder
//
// Replaces the flat 64-layer synchronous loop with an explicit schedule of
// [3xGDN -> 1xGQA] macro-blocks paired with an SDMA shadow prefetch plane and
// native runtime-variable middle-block depth (T = 1, 2, 3 for Looped-Qwen).
// =============================================================================

#include "goss2_hw.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace goss2 {

// Continuous batch/tile ladder eliminating the N=20..32 3.28x BN=64 cliff (Gate C1a).
enum class TileRegime : uint8_t {
    VecN1_4   = 0,  // N=1..4:  454-458 GB/s bandwidth-saturated MMVQ
    SmallN8   = 1,  // N=5..8:  385 GB/s (1.00x verify baseline)
    SmallN16  = 2,  // N=9..16: 1.44x of N=8 -> B=2 parallel CoW branch sweet spot
    BridgeBN32 = 3, // N=17..32: Stage 2c BN=32 bridge (eliminates 3.28x BN=64 cliff)
    GemmBN64  = 4   // N>32:    prefill GEMM (45-50 TOPS W4A8)
};

inline constexpr const char * tile_regime_name(TileRegime r) noexcept {
    switch (r) {
        case TileRegime::VecN1_4:    return "VecN1_4";
        case TileRegime::SmallN8:    return "SmallN8";
        case TileRegime::SmallN16:   return "SmallN16";
        case TileRegime::BridgeBN32: return "BridgeBN32";
        case TileRegime::GemmBN64:   return "GemmBN64";
    }
    return "Unknown";
}

inline constexpr TileRegime select_tile_regime(uint32_t n_tokens) noexcept {
    if (n_tokens <= 4u)  return TileRegime::VecN1_4;
    if (n_tokens <= 8u)  return TileRegime::SmallN8;
    if (n_tokens <= 16u) return TileRegime::SmallN16;
    if (n_tokens <= 32u) return TileRegime::BridgeBN32;
    return TileRegime::GemmBN64;
}

struct LoopScheduleSpec {
    uint32_t passes           = 1;     // T=1 (64L), T=2 (80L), T=3 (96L)
    uint32_t start_block      = 6;     // macro-block 6 = layers 24..27
    uint32_t end_block_excl   = 10;    // macro-blocks 6..9 = layers 24..39 (Looped-Qwen3.8-27B)
    bool     per_pass_kv      = false; // false: share KV/GDN space across passes; true: distinct space
    uint64_t aux_bytes_per_block = 0;  // optional SDMA-streamed aux weights/adapter per block
};

struct MacroBlockStep {
    uint32_t step_idx          = 0;
    uint32_t block_idx         = 0;    // physical macro-block [0..15]
    uint32_t pass_idx          = 0;    // recurrence pass [0..T-1]
    std::array<uint32_t, 3> gdn_layers = {0, 0, 0};
    uint32_t gqa_layer         = 0;
    uint32_t kv_space_id       = 0;    // logical KV space index (0..15, or >=16 if per_pass_kv)
    int32_t  sdma_prefetch_step = -1;  // future step whose cold KV / aux is prefetched behind this step's 3xGDN
    uint64_t aux_stream_bytes  = 0;
    uint8_t  sdma_ring_slot    = 0;    // double-buffered staging ring slot (0 or 1)
    bool     apply_loop_mixer  = false; // true at pass_idx > 0 entry into start_block
};

struct MacroBlockPlan {
    uint32_t n_physical_blocks = 16;
    uint32_t total_layers_exec = 64;
    uint32_t total_kv_spaces   = 16;
    std::vector<MacroBlockStep> steps;
};

inline MacroBlockPlan build_macro_block_plan(const ModelGeometry & geom,
                                             const LoopScheduleSpec & loop = {}) {
    MacroBlockPlan plan{};
    plan.n_physical_blocks = geom.n_macro_blocks;

    const uint32_t T     = std::max(1u, loop.passes);
    const uint32_t b_lo  = std::min(loop.start_block, geom.n_macro_blocks);
    const uint32_t b_hi  = std::min(std::max(b_lo, loop.end_block_excl), geom.n_macro_blocks);
    const uint32_t l_cnt = b_hi - b_lo;

    auto push_block = [&](uint32_t block_idx, uint32_t pass_idx, bool mixer) {
        MacroBlockStep st{};
        st.step_idx   = static_cast<uint32_t>(plan.steps.size());
        st.block_idx  = block_idx;
        st.pass_idx   = pass_idx;
        const uint32_t base_layer = block_idx * 4u;
        st.gdn_layers = {base_layer, base_layer + 1u, base_layer + 2u};
        st.gqa_layer  = base_layer + 3u;
        if (pass_idx == 0 || !loop.per_pass_kv) {
            st.kv_space_id = block_idx;
        } else {
            st.kv_space_id = geom.n_macro_blocks + (pass_idx - 1u) * l_cnt + (block_idx - b_lo);
        }
        st.aux_stream_bytes = loop.aux_bytes_per_block;
        st.sdma_ring_slot   = static_cast<uint8_t>(st.step_idx & 1u);
        st.apply_loop_mixer = mixer;
        plan.steps.push_back(st);
    };

    // Prefix blocks before looped middle region
    for (uint32_t b = 0; b < b_lo; ++b) {
        push_block(b, 0, false);
    }
    // Looped middle blocks executed T times (pass 0 is stock T=1)
    for (uint32_t p = 0; p < T; ++p) {
        for (uint32_t b = b_lo; b < b_hi; ++b) {
            push_block(b, p, (p > 0 && b == b_lo));
        }
    }
    // Suffix blocks after looped middle region
    for (uint32_t b = b_hi; b < geom.n_macro_blocks; ++b) {
        push_block(b, 0, false);
    }

    // Wire dual-plane SDMA prefetch: during step `s`'s [3xGDN], SDMA prefetches for
    // step `s`'s own GQA layer (behind its 3 GDN layers) OR looks ahead to `s+1` for
    // aux weights. Here each step's own GQA cold KV + aux is shadowed behind its 3xGDN.
    for (size_t i = 0; i < plan.steps.size(); ++i) {
        plan.steps[i].sdma_prefetch_step = static_cast<int32_t>(i);
    }

    plan.total_layers_exec = static_cast<uint32_t>(plan.steps.size()) * 4u;
    plan.total_kv_spaces   = geom.n_macro_blocks
                           + ((loop.per_pass_kv && T > 1u) ? (T - 1u) * l_cnt : 0u);
    return plan;
}

// =============================================================================
// Milestone M0: W4A4 Prefill Plan (Mandatory Final-Token W4A8 Guard) &
//               Bit-Parallel NL4 -> Two's-Complement INT4 Remap
// =============================================================================
enum class PrefillA4Mode : uint8_t {
    Off     = 0, // Stock W4A8 / NL4_I8 prefill
    All     = 1, // Full-body W4A4_G256 prefill (GDN + GQA + FFN) + Final-Token W4A8 Guard
    FfnOnly = 2  // FFN-only sdot8 prefill (GDN + GQA stay W4A8 / NL4_I8) + Final-Token Guard
};

inline constexpr const char * prefill_a4_mode_name(PrefillA4Mode m) noexcept {
    switch (m) {
        case PrefillA4Mode::Off:     return "off";
        case PrefillA4Mode::All:     return "all";
        case PrefillA4Mode::FfnOnly: return "ffn";
    }
    return "off";
}

struct PrefillStepPlan {
    uint32_t offset = 0;
    uint32_t n      = 0;
    bool     use_a4 = false;
};

/// Build a chunked prefill schedule for `n_tokens` with micro-batch width `ub`.
/// When `mode != Off` and `guard_final == true` (`n_tokens >= 17`), tokens `[0 .. n_tokens - 2]`
/// execute in `ub`-sized slabs with `use_a4 = (chunk >= 16)`, and the final prompt token
/// `n_tokens - 1` ALWAYS executes separately with `use_a4 = false` (Final-Token Guard).
/// When `guard_final == false` (mid-prompt `compute_logits == false` chunks), all `n_tokens`
/// execute in `ub`-sized slabs with `use_a4 = (chunk >= 16)` without a 1-token W4A8 tail split.
inline void build_prefill_a4_plan(uint32_t n_tokens, uint32_t ub, PrefillA4Mode mode,
                                  std::vector<PrefillStepPlan> & out,
                                  bool guard_final = true) {
    out.clear();
    if (n_tokens == 0u || ub == 0u) return;

    if (mode == PrefillA4Mode::Off || (guard_final && n_tokens < 17u) || (!guard_final && n_tokens < 16u)) {
        uint32_t off = 0u;
        while (off < n_tokens) {
            const uint32_t chunk = std::min(ub, n_tokens - off);
            out.push_back(PrefillStepPlan{off, chunk, false});
            off += chunk;
        }
        return;
    }

    const uint32_t body = guard_final ? (n_tokens - 1u) : n_tokens;
    uint32_t off = 0u;
    while (off < body) {
        const uint32_t chunk = std::min(ub, body - off);
        out.push_back(PrefillStepPlan{off, chunk, chunk >= 16u});
        off += chunk;
    }
    if (guard_final) {
        out.push_back(PrefillStepPlan{n_tokens - 1u, 1u, false});
    }
}

// Optimal INT4 [-8,+7] scale factor for sign-magnitude NL4 codebook
// {+6,+18,+31,+44,+58,+75,+96,+127, -6,-18,-31,-44,-58,-75,-96,-127} / 127.0f
// mapped to {0,1,2,3,4,5,6,7, 0,-1,-2,-3,-4,-5,-6,-8} (21.44 dB SQNR).
inline constexpr float kNl4ToI4Scale = 15.3908f / 127.0f;

/// Bit-parallel 8-nibble NL4 sign-magnitude -> two's-complement INT4 [-8,+7] remap.
inline constexpr uint32_t nl4_to_i4_pack8_u32(uint32_t x) noexcept {
    const uint32_t mag  = x & 0x77777777u;
    const uint32_t s    = (x >> 3) & 0x11111111u;
    const uint32_t nz   = (mag | (mag >> 1) | (mag >> 2)) & 0x11111111u;
    const uint32_t snz  = s & nz;
    const uint32_t msk  = snz * 0xFu;
    const uint32_t tc   = (mag ^ msk) + snz;
    const uint32_t is_f = x & (x >> 1) & (x >> 2) & (x >> 3) & 0x11111111u;
    return tc - is_f;
}

} // namespace goss2
