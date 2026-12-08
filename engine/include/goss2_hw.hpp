// SPDX-License-Identifier: MIT
#pragma once

// =============================================================================
// goss2_hw.hpp — RX 6800 (gfx1030) + Ryzen 5600X hardware invariants and
// 64-layer hybrid GDN+GQA 27B geometry constants.
//
// All numbers trace directly to silicon-verified receipts in:
//   goss/docs/ENGINEERING_LAWS.md
//   goss/results/ps3_probes_20261129/PS3_HARDWARE_PROBES_20261129.md
//   goss/results/path_b1_20261129/PATH_B1_PAGED_KV_20261129.md
// =============================================================================

#include <cstddef>
#include <cstdint>

namespace goss2 {

inline constexpr uint64_t kKiB = 1024ull;
inline constexpr uint64_t kMiB = 1024ull * 1024ull;
inline constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;

inline constexpr uint64_t align256(uint64_t v) noexcept {
    return (v + 255ull) & ~uint64_t(255ull);
}

// -----------------------------------------------------------------------------
// RX 6800 (gfx1030, RDNA2 Wave32) + Host Platform Physical Constants
// -----------------------------------------------------------------------------
struct Rx6800Spec {
    static constexpr uint32_t kCus                   = 60;
    static constexpr uint32_t kWgps                  = 30;
    static constexpr uint32_t kWaveSize              = 32;
    static constexpr uint32_t kSweetSpotWavesPerSimd = 8;      // opt96 law: do not trade ILP past 8
    static constexpr uint32_t kTdpWatts              = 197;    // standing 197 W / -75 mV envelope
    static constexpr uint32_t kTdpSafetyCapWatts     = 215;    // strict board safety cap

    static constexpr uint64_t kVramUsableBytes       = 16185ull * kMiB; // hipMemGetInfo usable
    static constexpr uint64_t kVramFloorBytes        = 256ull * kMiB;   // hard refusal floor
    static constexpr uint64_t kVramDefaultReserve    = 384ull * kMiB;   // conservative default
    static constexpr uint64_t kVramAuditedReserve    = 128ull * kMiB;   // empirically verified 0 B GTT

    // 128 MiB Infinity Cache (MALL): non-pinnable across >256 MiB sweeps (IC-2/W1).
    static constexpr uint64_t kMallBytes             = 128ull * kMiB;
    static constexpr uint64_t kMallActiveKvCapBytes  = 64ull * kMiB;    // stays below 2.38x cliff (C1b)
    static constexpr uint64_t kMallBurstDrafterCap   = 96ull * kMiB;    // fits hot burst inside MALL

    // Async PCIe Gen4 SDMA shadow behind [3xGDN -> 1xGQA] (Gate S3: 27.98 GB/s H2D).
    static constexpr uint64_t kSdmaShadowPerBlockN1  = 17ull * kMiB;    // 272 MiB/step (+1.7% wall)
    static constexpr uint64_t kSdmaShadowPerBlockN8  = 34ull * kMiB;    // 544 MiB/step (-1.0% = 0 stall)

    // Host platform (Ryzen 5 5600X + 31 GiB DDR4; host MemAvailable budget = 13.5 GiB).
    static constexpr uint32_t kHostCores             = 6;
    static constexpr uint32_t kHostThreads           = 12;
    static constexpr uint64_t kHostRamDefaultBudget  = 13824ull * kMiB; // 13.5 GiB
};

// -----------------------------------------------------------------------------
// 64L Hybrid GDN+GQA 27B Geometry (DaisyRose-27B / Qwen3.8-27B / Qwen4-27B)
// -----------------------------------------------------------------------------
struct ModelGeometry {
    uint32_t n_macro_blocks  = 16;      // 16 x [3xGDN -> 1xGQA] = 64 layers
    uint32_t gdn_per_block   = 3;       // 48 GDN layers total
    uint32_t gqa_per_block   = 1;       // 16 GQA layers total
    uint32_t d_model         = 5120;
    uint32_t ff_dim          = 17408;
    uint32_t vocab_size      = 135400;  // P1G-EU pruned vocab (full, zero top-1 loss)

    // GQA parameters (partial RoPE n_rot=64 -> 192/256 dims NoPE -> Mean-Key optimal)
    uint32_t n_heads         = 24;
    uint32_t n_kv_heads      = 4;
    uint32_t head_dim        = 256;
    uint32_t page_tokens     = 64;      // P=64 unified paged-semantic quantum

    // GDN parameters (constant state across all ctx lengths)
    uint32_t gdn_k_heads     = 16;
    uint32_t gdn_v_heads     = 48;
    uint32_t gdn_head_dim    = 128;
    uint32_t gdn_conv_width  = 4;       // conv_state stores width-1 = 3 history steps
    uint32_t gdn_chunk       = 32;

    // Verified trunk weight arenas (Runtime callers override trunk_weight_bytes from probe_goss_file_info()).
    // W4_G256 / NL4_I8_G256 trunk + W8_ROW head = 13,069,894,656 B (12,464.42 MiB);
    // W4_G256 trunk + W4_H1024 head = 12,728,145,152 B (12,138.51 MiB).
    static constexpr uint64_t kTrunkW8HeadBytes = 13069894656ull;
    static constexpr uint64_t kTrunkW4HeadBytes = 12728145152ull;
    uint64_t trunk_weight_bytes = kTrunkW8HeadBytes;

    // Host FP16 token_embd table (kept in host memory, gathered per token).
    uint64_t host_embed_bytes() const noexcept {
        return uint64_t(vocab_size) * uint64_t(d_model) * 2ull;
    }

    uint32_t n_layers() const noexcept {
        return n_macro_blocks * (gdn_per_block + gqa_per_block);
    }
    uint32_t n_gdn_layers() const noexcept { return n_macro_blocks * gdn_per_block; }
    uint32_t n_gqa_layers() const noexcept { return n_macro_blocks * gqa_per_block; }

    // Q8/Q8 single KV-head page: P=64 x (K_q8 + K_d + V_q8 + V_d) = 64 x 544 = 34,816 B (34 KiB).
    uint64_t kv_head_page_bytes() const noexcept {
        const uint64_t per_tok = uint64_t(head_dim) + (uint64_t(head_dim) / 32ull) * 2ull
                               + uint64_t(head_dim) + (uint64_t(head_dim) / 32ull) * 2ull;
        return uint64_t(page_tokens) * per_tok;
    }

    // All KV heads for one GQA layer for one page (4 x 34 KiB = 136 KiB).
    uint64_t kv_layer_page_bytes() const noexcept {
        return uint64_t(n_kv_heads) * kv_head_page_bytes();
    }

    // All GQA layers for one logical token across the model (34,816 B/tok -> 3,400 MiB @ 100K).
    uint64_t kv_all_layers_per_token_bytes() const noexcept {
        return uint64_t(n_gqa_layers()) * (kv_layer_page_bytes() / uint64_t(page_tokens));
    }

    // FP16 Mean-Key descriptor per KV-head per page: head_dim * 2 = 512 B.
    uint64_t mean_key_head_page_bytes() const noexcept {
        return uint64_t(head_dim) * 2ull;
    }

    // Fixed FP32 GDN recurrent + conv state across all 48 GDN layers (~149.62 MiB).
    uint64_t gdn_state_bytes() const noexcept {
        const uint64_t conv_dim = (2ull * gdn_k_heads + gdn_v_heads) * gdn_head_dim;
        const uint64_t conv_b   = conv_dim * uint64_t(gdn_conv_width - 1u) * 4ull;
        const uint64_t s_b      = uint64_t(gdn_v_heads) * gdn_head_dim * gdn_head_dim * 4ull;
        return uint64_t(n_gdn_layers()) * align256(conv_b + s_b);
    }

    // Per-token active scratch + verify tape formula (matches GossEngine::load).
    uint64_t scratch_bytes(uint32_t ub, uint32_t max_verify_n) const noexcept {
        const uint64_t u = ub ? uint64_t(ub) : 1ull;
        const uint64_t v = max_verify_n ? uint64_t(max_verify_n) : 1ull;
        const auto slab = [u](uint64_t bpt) noexcept { return align256(u * bpt); };
        const uint64_t conv_dim = (2ull * gdn_k_heads + gdn_v_heads) * gdn_head_dim;
        const uint64_t qkvz_dim = conv_dim + uint64_t(gdn_v_heads) * gdn_head_dim;
        const uint64_t chunks   = (u + gdn_chunk - 1ull) / gdn_chunk;

        const uint64_t gdn_chunk_b = 2ull * slab(uint64_t(gdn_k_heads) * gdn_head_dim * 4ull)
            + 2ull * align256(chunks * gdn_v_heads * gdn_chunk * gdn_chunk * 4ull)
            + 2ull * align256(chunks * gdn_v_heads * gdn_chunk * 4ull);
        const uint64_t ffn_work = 2ull * slab(uint64_t(ff_dim) * 4ull) + slab(uint64_t(ff_dim) * 2ull);
        const uint64_t gdn_work = slab(qkvz_dim * 4ull) + slab(2ull * gdn_v_heads * 4ull)
            + slab(conv_dim * 4ull) + slab(uint64_t(gdn_v_heads) * gdn_head_dim * 4ull) + gdn_chunk_b;
        const uint64_t gqa_work = 4ull * slab(uint64_t(n_heads) * head_dim * 4ull)
            + 2ull * slab(uint64_t(n_kv_heads) * head_dim * 4ull);

        const uint64_t tape = uint64_t(n_gdn_layers()) * (
            align256(v * conv_dim * 4ull)
            + align256(v * gdn_k_heads * gdn_head_dim * 4ull)
            + align256(v * gdn_v_heads * gdn_head_dim * 4ull)
            + 2ull * align256(v * gdn_v_heads * 4ull));

        const uint64_t peak_work = (ffn_work >= gdn_work && ffn_work >= gqa_work) ? ffn_work
                                 : (gdn_work >= gqa_work ? gdn_work : gqa_work);

        return 2ull * slab(uint64_t(d_model) * 4ull)
             + 2ull * slab((uint64_t(ff_dim) / 8ull) * 4ull)
             + slab(4ull)
             + slab((uint64_t(ff_dim) / 256ull) * 2ull)
             + align256(v * vocab_size * 4ull)
             + align256(v * 4ull)
             + align256(4ull)
             + align256(v * n_heads * 32ull * 258ull * 4ull)
             + align256(v * 8ull * d_model * 4ull)
             + tape
             + peak_work;
    }
};

} // namespace goss2
