// SPDX-License-Identifier: MIT
// goss2_ledger_cli.cpp — Prints the 4-tier RX 6800 ResourceLedger for key
// clean-sheet profiles and verifies hard coupling gates on CPU.

#include "goss2_ledger.hpp"
#include "goss2_macro_plan.hpp"

#include <cstdio>

namespace {

void show_profile(const char * title, const goss2::LedgerConfig & cfg) {
    std::printf("\n--- %s ---\n", title);
    const auto rep = goss2::evaluate_ledger(cfg);
    std::printf("%s", rep.format().c_str());
}

} // namespace

int main() {
    using namespace goss2;

    // 1. Rough v0 Bootstrap (reuse .goss trunk, 40K hot pool, 160K ctx, 64 MiB SDMA ring)
    {
        LedgerConfig cfg{};
        cfg.ctx_len             = 163840;
        cfg.pool_tokens         = 40960;
        cfg.active_tokens       = 16384;
        cfg.ub                  = 256;
        cfg.max_verify_n        = 8;
        cfg.sdma_ring_bytes     = 64ull * kMiB;
        cfg.est_kv_miss_per_block = 3ull * kMiB;
        show_profile("Profile A: v0 Rough Bootstrap (160K ctx, 40K pool, no DFlash2)", cfg);
    }

    // 2. v1 Target: MALL-resident <80 MiB drafter + 20 MiB/block SDMA-streamed W8 GQA weights
    {
        LedgerConfig cfg{};
        cfg.ctx_len               = 163840;
        cfg.pool_tokens           = 40960;
        cfg.active_tokens         = 16384;
        cfg.ub                    = 256;
        cfg.max_verify_n          = 8;
        cfg.sdma_ring_bytes       = 64ull * kMiB;
        cfg.est_kv_miss_per_block = 3ull * kMiB;
        cfg.aux_stream_per_block  = 20ull * kMiB; // 320 MiB/step W8 attn_k/v+out at 0 MiB persistent VRAM
        cfg.drafter_vram_bytes    = 78ull * kMiB; // Nano-EAGLE3 d2048 V32K (1L) inside 128 MiB MALL
        cfg.drafter_expects_mall  = true;
        show_profile("Profile B: v1 Target (MALL 78 MiB drafter + 20 MiB/blk SDMA W8 GQA)", cfg);
    }

    // 3. Looped-Qwen3.8-27B (T=2, 80L, shared KV + 240 MiB resident adapter + 80 MiB native MTP)
    {
        LedgerConfig cfg{};
        cfg.ctx_len                 = 163840;
        cfg.pool_tokens             = 40960;
        cfg.active_tokens           = 16384;
        cfg.ub                      = 256;
        cfg.max_verify_n            = 8;
        cfg.sdma_ring_bytes         = 64ull * kMiB;
        cfg.est_kv_miss_per_block   = 3ull * kMiB;
        cfg.drafter_vram_bytes      = 80ull * kMiB;
        cfg.drafter_expects_mall    = true;
        cfg.loop_passes             = 2;
        cfg.loop_macro_blocks       = 4; // layers 24..39
        cfg.loop_adapter_vram_bytes = 240ull * kMiB;
        cfg.loop_per_pass_kv        = false;
        show_profile("Profile C1: Looped-Qwen T=2 (80L, shared KV, 240 MiB adapter, 80 MiB MTP)", cfg);

        cfg.loop_per_pass_kv = true;
        show_profile("Profile C2: Looped-Qwen T=2 (80L, per-pass KV on 4 looped GQA layers)", cfg);
    }

    // 4. Demonstrating hard-fail gate on coupled anti-pattern (MALL cliff + thrash + SDMA overflow)
    {
        LedgerConfig bad{};
        bad.ctx_len               = 163840;
        bad.pool_tokens           = 32768;
        bad.active_tokens         = 32768;       // 68 MiB/L > 64 MiB MALL cap AND pool/active = 1.0x!
        bad.ub                    = 2048;        // bloated scratch
        bad.aux_stream_per_block  = 35ull * kMiB; // blows 34 MiB N=8 shadow + 32 MiB slot
        bad.drafter_vram_bytes    = 1066ull * kMiB;
        bad.drafter_expects_mall  = true;        // DFlash2 cannot fit MALL!
        show_profile("Profile D (Expected FAIL): Unpriced Local Optimizations Combined", bad);
    }

    // 5. Mallard MLA (12,656 B/tok) + W4_H1024 head: 128K and 262K full-VRAM profiles
    {
        LedgerConfig m128{};
        m128.geom.trunk_weight_bytes    = ModelGeometry::kTrunkW4HeadBytes; // W4 + W4_H1024 head
        m128.ctx_len                    = 131072;
        m128.active_tokens              = 4096;
        m128.ub                         = 256;
        m128.max_verify_n               = 8;
        m128.sdma_ring_bytes            = 0;
        m128.mallard_kv                 = true;
        m128.mallard_kv_bytes_per_token = 12656ull;
        m128.mallard_weight_bytes       = 250ull * kMiB; // W8 MLA + FP16 k_b/v_b
        m128.mallard_workspace_bytes    = 38ull * kMiB;
        m128.vram_reserve_bytes         = Rx6800Spec::kVramAuditedReserve;
        show_profile("Profile M2-128K: Mallard MLA + W4_H1024 (128K Full-VRAM, 0 H2D)", m128);

        LedgerConfig m262 = m128;
        m262.ctx_len              = 262144;
        m262.mallard_weight_bytes = 95ull * kMiB; // W4_G256 MLA + FP16 k_b/v_b
        show_profile("Profile M2-262K: Mallard MLA + W4_H1024 (262K Full-VRAM, 0 H2D)", m262);

        // 6. M3 Profiles: Mallard MLA + compact MALL-DMTP (<=96 MiB MALL burst)
        LedgerConfig m3_128 = m128;
        m3_128.sdma_ring_bytes      = 128ull * kMiB; // W8 o_proj SDMA ring
        m3_128.aux_stream_per_block = 30ull * kMiB;
        m3_128.drafter_vram_bytes   = 96ull * kMiB;  // Compact 2L d=2048 MALL-DMTP active burst <= 96 MiB
        m3_128.drafter_expects_mall = true;
        show_profile("Profile M3-128K: Mallard 128K + Compact MALL-DMTP + W8 o_proj", m3_128);

        LedgerConfig m3_262 = m262;
        m3_262.drafter_vram_bytes   = 96ull * kMiB;
        m3_262.drafter_expects_mall = true;
        show_profile("Profile M3-262K: Mallard 262K + Compact MALL-DMTP + W4_H1024", m3_262);
    }

    return 0;
}
