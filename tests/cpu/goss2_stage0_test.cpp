// SPDX-License-Identifier: MIT
// goss2_stage0_test.cpp — Zero-GPU verification suite for Stage 0 contracts:
//   1. Exact RX 6800 & DaisyRose-27B byte constants vs Goss v1 receipts
//   2. 4-tier ResourceLedger PASS/FAIL coupling gates
//   3. Dual-plane MacroBlockPlan (T=1/2/3) & continuous N tile ladder
//   4. CowStateTree + PhysicalPageId-keyed VramPagePool + Unified Prefill planner
//   5. SdmaShadowRing double-buffer & gfx1030 recycled-slot coherency law

#include "goss2_dmtp_format.hpp"
#include "goss2_hw.hpp"
#include "goss2_ledger.hpp"
#include "goss2_macro_plan.hpp"
#include "goss2_mallard_format.hpp"
#include "goss2_sdma_ring.hpp"
#include "goss2_spec_compat.hpp"
#include "goss2_state_tree.hpp"
#include "goss2_trunk_probe.hpp"
#include "goss2_w8_gqa_sidecar.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

int g_checks   = 0;
int g_failures = 0;

void check_impl(bool cond, const char * expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

void test_hw_constants() {
    using namespace goss2;
    ModelGeometry g{};
    CHECK(g.n_layers() == 64u);
    CHECK(g.n_gdn_layers() == 48u);
    CHECK(g.n_gqa_layers() == 16u);
    CHECK(g.kv_head_page_bytes() == 34816ull);            // 34 KiB exact
    CHECK(g.kv_layer_page_bytes() == 4ull * 34816ull);    // 136 KiB
    CHECK(g.kv_all_layers_per_token_bytes() == 34816ull); // 3,400 MiB @ 100K
    CHECK(g.kv_all_layers_per_token_bytes() * 102400ull == 3400ull * kMiB);
    CHECK(g.mean_key_head_page_bytes() == 512ull);        // 256 FP16 dims

    // GDN fixed state = 149.625 MiB (matches Goss v1's 149.62 MiB receipt).
    const double gdn_mib = double(g.gdn_state_bytes()) / double(kMiB);
    CHECK(std::fabs(gdn_mib - 149.625) < 0.05);

    // Scratch matches Goss v1 / Astra pager_probe + fixed split_k=32 flash6 buffer (~95.35 MiB @ ub=256, ~152.14 MiB @ ub=512).
    const double sc256 = double(g.scratch_bytes(256, 8)) / double(kMiB);
    const double sc512 = double(g.scratch_bytes(512, 8)) / double(kMiB);
    CHECK(std::fabs(sc256 - 95.35) < 0.25);
    CHECK(std::fabs(sc512 - 152.14) < 0.25);
}

void test_ledger_gates() {
    using namespace goss2;

    // 1. Clean v0 bootstrap must PASS with >1.5 GiB free VRAM and healthy MALL/SDMA/Host budgets.
    {
        LedgerConfig c{};
        const auto r = evaluate_ledger(c);
        CHECK(r.ok);
        CHECK(r.errors.empty());
        CHECK(r.mall_active_kv_per_layer_bytes == 34ull * kMiB); // 16K active -> 34 MiB/L < 64 MiB
        CHECK(r.pool_to_active_ratio >= 2.49);
        CHECK(r.vram_free_after_alloc > int64_t(1500ull * kMiB));
        CHECK(r.decode_weight_bw_mult == 1.0);
    }

    // 2. Active KV crossing 64 MiB/L (32K = 68 MiB/L) must FAIL MALL cliff invariant.
    {
        LedgerConfig c{};
        c.pool_tokens   = 65536;
        c.active_tokens = 32768; // 68 MiB/L > 64 MiB cap
        const auto r = evaluate_ledger(c);
        CHECK(!r.ok);
        CHECK(r.mall_active_kv_per_layer_bytes == 68ull * kMiB);
    }

    // 3. pool == active (16K/16K @ 160K ctx) must FAIL Gate S2 thrashing law (<1.5x).
    {
        LedgerConfig c{};
        c.pool_tokens   = 16384;
        c.active_tokens = 16384;
        const auto r = evaluate_ledger(c);
        CHECK(!r.ok);
        CHECK(r.pool_to_active_ratio == 1.0);
    }

    // 4. MALL drafter > 96 MiB (e.g. DFlash2 1,066 MiB) must FAIL MALL burst cap.
    {
        LedgerConfig c{};
        c.drafter_vram_bytes   = 1066ull * kMiB;
        c.drafter_expects_mall = true;
        const auto r = evaluate_ledger(c);
        CHECK(!r.ok);
    }

    // 5. SDMA streaming 20 MiB/block + 3 MiB KV misses = 23 MiB <= 34 MiB N=8 shadow -> PASS (w/ N=1 warn).
    {
        LedgerConfig c{};
        c.est_kv_miss_per_block = 3ull * kMiB;
        c.aux_stream_per_block  = 20ull * kMiB;
        c.sdma_ring_bytes       = 64ull * kMiB; // 32 MiB/slot >= 20 MiB
        const auto r = evaluate_ledger(c);
        CHECK(r.ok);
        CHECK(!r.warnings.empty()); // exceeds 17 MiB N=1 shadow, warns cleanly
    }

    // 6. SDMA ring too small for double-buffering aux payload must FAIL.
    {
        LedgerConfig c{};
        c.aux_stream_per_block = 20ull * kMiB;
        c.sdma_ring_bytes      = 32ull * kMiB; // < 2 * 20 MiB
        const auto r = evaluate_ledger(c);
        CHECK(!r.ok);
    }

    // 7. Looped-Qwen T=2 (4 middle macro-blocks) reports exact 1.25x decode BW mult & extra KV if per_pass.
    {
        LedgerConfig c{};
        c.loop_passes             = 2;
        c.loop_macro_blocks       = 4;
        c.loop_adapter_vram_bytes = 240ull * kMiB;
        c.loop_per_pass_kv        = false;
        const auto r_shared = evaluate_ledger(c);
        CHECK(r_shared.ok);
        CHECK(r_shared.effective_gqa_kv_spaces == 16u);
        CHECK(std::fabs(r_shared.decode_weight_bw_mult - 1.25) < 1e-9);

        c.loop_per_pass_kv = true;
        const auto r_sep = evaluate_ledger(c);
        CHECK(r_sep.ok);
        CHECK(r_sep.effective_gqa_kv_spaces == 20u); // 16 + 4 looped GQA layers
        CHECK(r_sep.vram_kv_pool_bytes > r_shared.vram_kv_pool_bytes);
    }

    // 8. Host RAM exceeding 13.5 GiB budget must FAIL.
    {
        LedgerConfig c{};
        c.ctx_len = 524288; // 512K cold KV (~17 GiB) > 13.5 GiB
        const auto r = evaluate_ledger(c);
        CHECK(!r.ok);
    }
}

void test_macro_plan_and_tiles() {
    using namespace goss2;
    ModelGeometry g{};

    // T=1 stock: 16 macro-blocks = 64 layers, 16 KV spaces, 0 mixers.
    {
        const auto p = build_macro_block_plan(g, LoopScheduleSpec{.passes = 1});
        CHECK(p.steps.size() == 16u);
        CHECK(p.total_layers_exec == 64u);
        CHECK(p.total_kv_spaces == 16u);
        for (uint32_t i = 0; i < 16u; ++i) {
            CHECK(p.steps[i].block_idx == i);
            CHECK(p.steps[i].gdn_layers[0] == i * 4u);
            CHECK(p.steps[i].gqa_layer == i * 4u + 3u);
            CHECK(p.steps[i].kv_space_id == i);
            CHECK(p.steps[i].sdma_ring_slot == (i & 1u));
            CHECK(!p.steps[i].apply_loop_mixer);
        }
    }

    // T=2 Looped-Qwen (blocks 6..9 = layers 24..39): 20 steps = 80 layers.
    {
        LoopScheduleSpec ls{};
        ls.passes         = 2;
        ls.start_block    = 6;
        ls.end_block_excl = 10;
        ls.per_pass_kv    = true;
        const auto p = build_macro_block_plan(g, ls);
        CHECK(p.steps.size() == 20u);
        CHECK(p.total_layers_exec == 80u);
        CHECK(p.total_kv_spaces == 20u);
        // Step 10 is pass 1 entry of block 6 (layer 24) -> mixer true, new kv_space_id = 16.
        CHECK(p.steps[10].block_idx == 6u);
        CHECK(p.steps[10].pass_idx == 1u);
        CHECK(p.steps[10].gdn_layers[0] == 24u);
        CHECK(p.steps[10].apply_loop_mixer);
        CHECK(p.steps[10].kv_space_id == 16u);
        // Step 13 is pass 1 block 9 (layer 39 = gqa_layer) -> kv_space_id = 19.
        CHECK(p.steps[13].block_idx == 9u);
        CHECK(p.steps[13].gqa_layer == 39u);
        CHECK(p.steps[13].kv_space_id == 19u);
        CHECK(!p.steps[13].apply_loop_mixer);
        // Step 14 resumes suffix block 10 (layer 40).
        CHECK(p.steps[14].block_idx == 10u);
        CHECK(p.steps[14].pass_idx == 0u);
        CHECK(p.steps[14].kv_space_id == 10u);
    }

    // T=3: 24 steps = 96 layers.
    {
        const auto p = build_macro_block_plan(g, LoopScheduleSpec{.passes = 3, .start_block = 6, .end_block_excl = 10});
        CHECK(p.steps.size() == 24u);
        CHECK(p.total_layers_exec == 96u);
    }

    // Continuous N tile ladder (BN=32 bridge kills N=20..32 cliff).
    CHECK(select_tile_regime(1) == TileRegime::VecN1_4);
    CHECK(select_tile_regime(4) == TileRegime::VecN1_4);
    CHECK(select_tile_regime(8) == TileRegime::SmallN8);
    CHECK(select_tile_regime(16) == TileRegime::SmallN16);
    CHECK(select_tile_regime(24) == TileRegime::BridgeBN32);
    CHECK(select_tile_regime(32) == TileRegime::BridgeBN32);
    CHECK(select_tile_regime(64) == TileRegime::GemmBN64);
    CHECK(select_tile_regime(256) == TileRegime::GemmBN64);
}

void test_cow_state_tree_and_vram_pool() {
    using namespace goss2;
    CowStateTree tree(64);
    VramPagePool vram;
    vram.init(32); // 32-page hot pool for crisp eviction testing

    // 1. Build a 160K-like prefix? Let's test 100 pages + 13 partial tokens = 6,413 tokens.
    const NodeId root = tree.create_root();
    const auto r0 = tree.append_tokens(root, 64 * 100 + 13);
    CHECK(r0.cow_copies == 0u);
    CHECK(r0.new_pages_alloc == 101u);
    CHECK(tree.seq_len(root) == 6413u);
    CHECK(tree.num_pages(root) == 101u);
    CHECK(tree.live_physical_pages() == 101u);

    // 2. Fork two branches (B=2 parallel CoW) -> ZERO new physical pages allocated!
    const NodeId b1 = tree.fork(root);
    const NodeId b2 = tree.fork(root);
    CHECK(tree.live_physical_pages() == 101u);
    CHECK(tree.shared_prefix_pages(b1, b2) == 101u);
    CHECK(tree.refcount(tree.page_table(root)[0]) == 3u);
    CHECK(tree.refcount(tree.page_table(root)[100]) == 3u);

    // 3. Load page 0..31 into VRAM pool via b1; verify b2 hits the EXACT same VRAM slots!
    uint64_t stamp = 1;
    for (uint32_t i = 0; i < 32u; ++i) {
        bool hit = false, recycled = false;
        PhysPageId ev = kInvalidPhysPage;
        const int32_t slot = vram.acquire(tree.page_table(b1)[i], stamp, hit, ev, recycled);
        CHECK(slot >= 0);
        CHECK(!hit);
        CHECK(!recycled);
        CHECK(ev == kInvalidPhysPage);
        // Same physical page seen from b2 must be an immediate VRAM hit on the same slot!
        CHECK(vram.lookup(tree.page_table(b2)[i]) == slot);
    }
    CHECK(vram.resident_count() == 32u);

    // 4. Appending 8 tokens to b1 triggers EXACTLY 1 CoW copy of the shared partial tail page (page 100).
    const PhysPageId old_tail = tree.page_table(b1)[100];
    const auto rb1 = tree.append_tokens(b1, 8);
    CHECK(rb1.cow_copies == 1u);
    CHECK(rb1.cow_src_page == old_tail);
    CHECK(rb1.cow_dst_page != old_tail);
    CHECK(rb1.new_pages_alloc == 0u);
    CHECK(tree.live_physical_pages() == 102u);
    CHECK(tree.page_table(root)[100] == old_tail);
    CHECK(tree.page_table(b2)[100] == old_tail);
    CHECK(tree.refcount(old_tail) == 2u);
    CHECK(tree.refcount(rb1.cow_dst_page) == 1u);
    CHECK(tree.shared_prefix_pages(b1, b2) == 100u); // full 100 pages still shared!

    // 5. Append 200 tokens to b1 -> 21 + 200 = 221 tok from page 100 start = 4 pages (100..103) -> 3 new pages.
    const auto rb1_more = tree.append_tokens(b1, 200);
    CHECK(rb1_more.cow_copies == 0u);
    CHECK(rb1_more.new_pages_alloc == 3u);
    CHECK(tree.num_pages(b1) == 104u);
    CHECK(tree.live_physical_pages() == 105u);

    // 6. Acquiring a 33rd page into the 32-slot pool with a new stamp evicts LRU and sets recycled_slot=true!
    ++stamp;
    // Pin first 16 pages so they cannot be evicted.
    for (uint32_t i = 0; i < 16u; ++i) {
        CHECK(vram.pin_if_resident(tree.page_table(b1)[i], stamp));
    }
    bool hit = false, recycled = false;
    PhysPageId ev = kInvalidPhysPage;
    const PhysPageId b1_tail = tree.page_table(b1).back();
    const int32_t rec_slot = vram.acquire(b1_tail, stamp, hit, ev, recycled);
    CHECK(rec_slot >= 0);
    CHECK(!hit);
    CHECK(recycled);
    CHECK(ev == tree.page_table(b1)[16]); // oldest unpinned slot!

    // 7. Rollback b1 back to 6413 tokens -> frees its 3 unreferenced tail pages AND evicts b1_tail from VRAM!
    const uint32_t freed_rb = tree.rollback_to(b1, 6413u, /*restored_snap=*/1u, &vram);
    CHECK(freed_rb == 3u);
    CHECK(tree.num_pages(b1) == 101u);
    CHECK(vram.lookup(b1_tail) == -1);
    CHECK(vram.resident_count() == 31u);

    // 8. Unified prefill partitioner on b2 (100 preceding pages):
    //    - Dense resident-reuse: 31 pages already in VRAM (0 H2D!), only 69 cold host pages!
    {
        const auto part_dense = tree.plan_prefill_window(b2, 100u, vram, /*sparse_active=*/0u);
        CHECK(part_dense.resident_vram_slots.size() == 31u);
        CHECK(part_dense.cold_host_pages.size() == 69u);
        CHECK(part_dense.skipped_sparse == 0u);
    }
    //    - Sparse prefill (active=32 pages out of 100): skips 68 pages, keeps 32 total (4 sink + 16 local + 12 mid).
    {
        const auto part_sparse = tree.plan_prefill_window(b2, 100u, vram, /*sparse_active=*/32u);
        CHECK(part_sparse.resident_vram_slots.size() + part_sparse.cold_host_pages.size() == 32u);
        CHECK(part_sparse.skipped_sparse == 68u);
    }

    // 9. Release all branches -> ZERO live physical pages, ZERO resident VRAM slots!
    tree.release(b1, &vram);
    CHECK(tree.live_physical_pages() == 101u); // root + b2 still own original 101 pages
    tree.release(b2, &vram);
    CHECK(tree.live_physical_pages() == 101u); // root still owns them
    const uint32_t freed_root = tree.release(root, &vram);
    CHECK(freed_root == 101u);
    CHECK(tree.live_physical_pages() == 0u);
    CHECK(vram.resident_count() == 0u);
}

void test_sdma_shadow_ring() {
    using namespace goss2;
    ModelGeometry g{};
    LoopScheduleSpec ls{};
    ls.passes              = 1;
    ls.aux_bytes_per_block = 20ull * kMiB; // e.g. selective W8 GQA weights streamed behind 3xGDN
    const auto plan = build_macro_block_plan(g, ls);

    SdmaShadowRing ring;
    ring.init(64ull * kMiB, g.kv_head_page_bytes());
    CHECK(ring.slot_capacity_bytes() == 32ull * kMiB);

    // Run 16 macro-blocks at N=8 verify: 64 KV head-page misses (~2.125 MiB) + 20 MiB aux = 22.125 MiB <= 34 MiB.
    for (const auto & st : plan.steps) {
        const uint32_t recycled = (st.step_idx % 4u == 0u) ? 2u : 0u;
        const auto job = ring.schedule_block(st, /*verify_n=*/8u, /*kv_misses=*/64u, recycled);
        CHECK(job.within_shadow_budget);
        CHECK(job.fits_staging_ring);
        CHECK(job.ring_slot == (st.step_idx & 1u));
        if (recycled > 0u) {
            CHECK(job.coherency == CoherencyAction::FullSyncForRecycledKvSlot);
        } else {
            CHECK(job.coherency == CoherencyAction::EventWaitOnly);
        }
    }
    const auto & s = ring.summary();
    CHECK(s.blocks_over_shadow == 0u);
    CHECK(s.ring_overflow_errors == 0u);
    CHECK(s.blocks_full_sync == 4u);
    CHECK(s.blocks_event_wait == 12u);

    // At N=1 (17 MiB/block shadow cap), 20 MiB aux exceeds zero-stall shadow!
    ring.reset_stats();
    const auto over_n1 = ring.schedule_block(plan.steps[0], /*verify_n=*/1u, /*kv_misses=*/0u, 0u);
    CHECK(!over_n1.within_shadow_budget);
    CHECK(ring.summary().blocks_over_shadow == 1u);

    // Zero bytes -> CoherencyAction::None.
    MacroBlockStep empty_st = plan.steps[0];
    empty_st.aux_stream_bytes = 0;
    const auto idle_job = ring.schedule_block(empty_st, 8u, 0u, 0u);
    CHECK(idle_job.coherency == CoherencyAction::None);
}

void test_trunk_probe() {
    using namespace goss2;
    uint32_t nib8 = 0, nib15 = 0;
    std::vector<uint8_t> w4_buf(4096u);
    std::vector<uint8_t> nl4_buf(4096u);
    std::vector<uint8_t> zero_buf(4096u, 0u);
    std::vector<uint8_t> tie_buf(4096u, 0x8Fu);
    for (size_t i = 0; i < w4_buf.size(); ++i) {
        // W4 pattern: nibbles 0xF (~25%), 0x0 (~25%), 0x1 (~25%), 0xE (~25%)
        w4_buf[i]  = (i & 1u) ? 0xE1u : 0xF0u;
        // NL4 pattern: nibbles 0x8 (~25%), 0x0 (~25%), 0x1 (~25%), 0x9 (~25%)
        nl4_buf[i] = (i & 1u) ? 0x91u : 0x80u;
    }
    CHECK(classify_w4_nibble_block(w4_buf.data(), w4_buf.size(), &nib8, &nib15) == DetectedTrunk::SymW4G256);
    CHECK(nib15 >= 2u * nib8 && nib15 > 0u);
    CHECK(classify_w4_nibble_block(nl4_buf.data(), nl4_buf.size(), &nib8, &nib15) == DetectedTrunk::Nl4I8G256);
    CHECK(nib8 >= 2u * nib15 && nib8 > 0u);
    CHECK(classify_w4_nibble_block(zero_buf.data(), zero_buf.size()) == DetectedTrunk::Unknown);
    CHECK(classify_w4_nibble_block(tie_buf.data(), tie_buf.size()) == DetectedTrunk::Unknown);

    const std::string w4_path = "models/trunks/daisyrose-27b-w4h1024-w8head-p1g.goss";
    if (std::filesystem::exists(w4_path)) {
        std::string err;
        CHECK(probe_goss_file_trunk(w4_path, &err, &nib8, &nib15) == DetectedTrunk::SymW4G256);
        CHECK(err.empty());
        CHECK(nib15 > 2u * nib8);
    }
    const std::string nl4_path = "models/trunks/daisyrose-27b-nl4-i8-g256-p1g.goss";
    if (std::filesystem::exists(nl4_path)) {
        std::string err;
        CHECK(probe_goss_file_trunk(nl4_path, &err, &nib8, &nib15) == DetectedTrunk::Nl4I8G256);
        CHECK(err.empty());
        CHECK(nib8 > 2u * nib15);
    }
    const std::string w4h_path = "models/trunks/daisyrose-27b-w4h1024-p1g.goss";
    if (std::filesystem::exists(w4_path) && std::filesystem::exists(w4h_path)) {
        GossFileProbeInfo info_w8{}, info_w4h{};
        std::string err;
        CHECK(probe_goss_file_info(w4_path, info_w8, &err) && err.empty());
        CHECK(probe_goss_file_info(w4h_path, info_w4h, &err) && err.empty());
        CHECK(info_w8.trunk == DetectedTrunk::SymW4G256);
        CHECK(info_w4h.trunk == DetectedTrunk::SymW4G256);
        CHECK(info_w8.output_tier == 2u);
        CHECK(info_w4h.output_tier == 1u);
        CHECK((info_w4h.output_flags & 1u) != 0u);
        CHECK(info_w8.vram_weight_bytes > info_w4h.vram_weight_bytes);
        const uint64_t saved_bytes = info_w8.vram_weight_bytes - info_w4h.vram_weight_bytes;
        const double saved_mib = double(saved_bytes) / double(kMiB);
        CHECK(std::fabs(saved_mib - 325.92) < 1.0);
    }

    // Synthetic v1/v2 file probe checks (including header-vs-nibble mismatch detection).
    std::error_code ec;
    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path(ec) / "goss2-trunk-probe-test";
    std::filesystem::create_directories(tmp_dir, ec);
    auto write_probe_fixture = [&](const std::string & fname, uint32_t ver, uint32_t trunk_enc,
                                   const std::vector<uint8_t> & payload) -> std::string {
        const std::string p = (tmp_dir / fname).string();
        std::vector<uint8_t> hdr(4096u, 0u);
        hdr[0] = 'G'; hdr[1] = 'O'; hdr[2] = 'S'; hdr[3] = 'S';
        const uint32_t tensor_count = 1u;
        const uint64_t dir_offset = 4096ull;
        std::memcpy(hdr.data() + 4, &ver, sizeof(ver));
        std::memcpy(hdr.data() + 32, &tensor_count, sizeof(tensor_count));
        std::memcpy(hdr.data() + 40, &dir_offset, sizeof(dir_offset));
        std::memcpy(hdr.data() + 108, &trunk_enc, sizeof(trunk_enc));

        std::vector<uint8_t> desc(128u, 0u);
        const char * tname = "blk.0.ffn_gate.weight";
        std::memcpy(desc.data(), tname, std::strlen(tname));
        const uint32_t tier = 1u;
        const uint32_t flags = (ver == 2u && trunk_enc == 2u) ? (1u << 6) : (1u << 5);
        const uint64_t data_offset = 4352ull;
        const uint64_t data_bytes = payload.size();
        std::memcpy(desc.data() + 64, &tier, sizeof(tier));
        std::memcpy(desc.data() + 68, &flags, sizeof(flags));
        std::memcpy(desc.data() + 80, &data_offset, sizeof(data_offset));
        std::memcpy(desc.data() + 88, &data_bytes, sizeof(data_bytes));

        std::vector<uint8_t> pad(128u, 0u);
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char *>(hdr.data()), hdr.size());
        ofs.write(reinterpret_cast<const char *>(desc.data()), desc.size());
        ofs.write(reinterpret_cast<const char *>(pad.data()), pad.size());
        ofs.write(reinterpret_cast<const char *>(payload.data()), payload.size());
        return p;
    };
    {
        GossFileProbeInfo info{};
        std::string err;
        const std::string p_v1_w4 = write_probe_fixture("v1_w4.goss", 1u, 0u, w4_buf);
        CHECK(probe_goss_file_info(p_v1_w4, info, &err) && err.empty());
        CHECK(info.header_version == 1u && info.header_trunk == DetectedTrunk::Unknown);
        CHECK(info.trunk == DetectedTrunk::SymW4G256);

        const std::string p_v1_nl4 = write_probe_fixture("v1_nl4.goss", 1u, 0u, nl4_buf);
        CHECK(probe_goss_file_info(p_v1_nl4, info, &err) && err.empty());
        CHECK(info.header_version == 1u && info.trunk == DetectedTrunk::Nl4I8G256);

        const std::string p_v2_w4 = write_probe_fixture("v2_w4.goss", 2u, 1u, w4_buf);
        CHECK(probe_goss_file_info(p_v2_w4, info, &err) && err.empty());
        CHECK(info.header_version == 2u && info.header_trunk == DetectedTrunk::SymW4G256);
        CHECK(info.trunk == DetectedTrunk::SymW4G256);

        const std::string p_v2_nl4 = write_probe_fixture("v2_nl4.goss", 2u, 2u, nl4_buf);
        CHECK(probe_goss_file_info(p_v2_nl4, info, &err) && err.empty());
        CHECK(info.header_version == 2u && info.header_trunk == DetectedTrunk::Nl4I8G256);
        CHECK(info.trunk == DetectedTrunk::Nl4I8G256);

        const std::string p_v2_bad = write_probe_fixture("v2_mismatch.goss", 2u, 2u, w4_buf);
        CHECK(!probe_goss_file_info(p_v2_bad, info, &err) && !err.empty());
    }
    std::filesystem::remove_all(tmp_dir, ec);
}

void test_m0_prefill_plan_and_nl4_remap() {
    using namespace goss2;
    std::vector<PrefillStepPlan> plan;

    // 1. Off mode: never sets use_a4
    build_prefill_a4_plan(2048u, 512u, PrefillA4Mode::Off, plan);
    CHECK(plan.size() == 4u);
    for (const auto & st : plan) CHECK(!st.use_a4);

    // 2. Final-Token Guard & sub-16 tail checks for All and FfnOnly
    for (PrefillA4Mode m : {PrefillA4Mode::All, PrefillA4Mode::FfnOnly}) {
        build_prefill_a4_plan(1u, 512u, m, plan);
        CHECK(plan.size() == 1u && plan[0].offset == 0u && plan[0].n == 1u && !plan[0].use_a4);

        build_prefill_a4_plan(2u, 512u, m, plan);
        CHECK(plan.size() == 1u && plan[0].offset == 0u && plan[0].n == 2u && !plan[0].use_a4);

        build_prefill_a4_plan(16u, 512u, m, plan);
        CHECK(plan.size() == 1u && plan[0].offset == 0u && plan[0].n == 16u && !plan[0].use_a4);

        build_prefill_a4_plan(17u, 512u, m, plan);
        CHECK(plan.size() == 2u);
        CHECK(plan[0].offset == 0u && plan[0].n == 16u && plan[0].use_a4);
        CHECK(plan[1].offset == 16u && plan[1].n == 1u && !plan[1].use_a4);

        build_prefill_a4_plan(512u, 512u, m, plan);
        CHECK(plan.size() == 2u);
        CHECK(plan[0].offset == 0u && plan[0].n == 511u && plan[0].use_a4);
        CHECK(plan[1].offset == 511u && plan[1].n == 1u && !plan[1].use_a4);

        build_prefill_a4_plan(2048u, 512u, m, plan);
        CHECK(plan.size() == 5u);
        CHECK(plan[0].n == 512u && plan[0].use_a4);
        CHECK(plan[3].n == 511u && plan[3].use_a4);
        CHECK(plan[4].offset == 2047u && plan[4].n == 1u && !plan[4].use_a4);

        build_prefill_a4_plan(16352u, 512u, m, plan);
        CHECK(plan.back().offset == 16351u && plan.back().n == 1u && !plan.back().use_a4);

        build_prefill_a4_plan(512u, 512u, m, plan, /*guard_final=*/false);
        CHECK(plan.size() == 1u && plan[0].offset == 0u && plan[0].n == 512u && plan[0].use_a4);
    }

    // 3. Bit-parallel NL4 -> two's-complement INT4 remap (all 16 nibbles, zero cross-lane carry)
    static constexpr int expect[16] = {0, 1, 2, 3, 4, 5, 6, 7, 0, -1, -2, -3, -4, -5, -6, -8};
    for (int base = 0; base < 16; ++base) {
        uint32_t packed = 0u;
        for (int j = 0; j < 8; ++j) {
            packed |= static_cast<uint32_t>((base + j) & 0xF) << (4 * j);
        }
        const uint32_t out = nl4_to_i4_pack8_u32(packed);
        for (int j = 0; j < 8; ++j) {
            const int nib_in  = (base + j) & 0xF;
            int       nib_out = static_cast<int>((out >> (4 * j)) & 0xFu);
            if (nib_out >= 8) nib_out -= 16;
            CHECK(nib_out == expect[nib_in]);
        }
    }
}

void test_m1_g2dm_ledger_and_anchored_topk() {
    using namespace goss2;
    CHECK(sizeof(G2dmHeader) == 512u);
    CHECK(sizeof(G2dmDirEntry) == 64u);

    // Compact MALL-DMTP header parameterization check (2L, d=2048, ff=6144)
    G2dmHeader compact{};
    compact.magic               = kG2dmMagic;
    compact.version             = kG2dmVersion;
    compact.flags               = kG2dmFlagT1Residual;
    compact.n_layers            = 2u;
    compact.d_model             = 2048u;
    compact.target_d_model      = 5120u;
    compact.d_ff                = 6144u;
    compact.n_heads             = 16u;
    compact.n_kv_heads          = 4u;
    compact.head_dim            = 128u;
    compact.swa_window          = 2048u;
    compact.block_size          = 8u;
    compact.known_prefix_tokens = 2u;
    compact.mtp_prefix_rank     = 256u;
    compact.vocab_size          = 32768u;
    compact.n_taps              = 5u;
    CHECK(compact.magic == 0x4D443247u && compact.d_model == 2048u);

    // Ledger check 1: NL4 + W8_ROW + Native MTP (225.1 MiB) + Bootstrap DMTP (971.6 MiB) @ pool=40960
    {
        LedgerConfig cfg{};
        cfg.ctx_len                = 163840u;
        cfg.pool_tokens            = 40960u;
        cfg.active_tokens          = 16384u;
        cfg.ub                     = 256u;
        cfg.max_verify_n           = 8u;
        cfg.sdma_ring_bytes        = 64ull * kMiB;
        cfg.drafter_expects_mall   = false;
        cfg.drafter_vram_bytes     = 226ull * kMiB + 972ull * kMiB;
        cfg.verify_workspace_bytes = 30ull * kMiB;
        cfg.vram_reserve_bytes     = 64ull * kMiB;
        const auto rep = evaluate_ledger(cfg);
        CHECK(rep.ok);
        CHECK(rep.vram_free_after_alloc > int64_t(400ull * kMiB));
    }

    // Ledger check 2: W4 + W4_H1024 (-325.92 MiB) + Native MTP + Bootstrap DMTP @ pool=61440 (0 miss at 61K!)
    {
        LedgerConfig cfg{};
        cfg.geom.trunk_weight_bytes = 12465ull * kMiB - 326ull * kMiB;
        cfg.ctx_len                 = 163840u;
        cfg.pool_tokens             = 61440u;
        cfg.active_tokens           = 16384u;
        cfg.ub                      = 512u;
        cfg.max_verify_n            = 8u;
        cfg.sdma_ring_bytes         = 64ull * kMiB;
        cfg.drafter_expects_mall    = false;
        cfg.drafter_vram_bytes      = 226ull * kMiB + 972ull * kMiB;
        cfg.verify_workspace_bytes  = 30ull * kMiB;
        cfg.vram_reserve_bytes      = 64ull * kMiB;
        const auto rep = evaluate_ledger(cfg);
        CHECK(rep.ok);
        CHECK(rep.vram_free_after_alloc > int64_t(128ull * kMiB));
    }

    // Causal anchored Top-K contract: tq=0 selects exact N=1 pages, tq>0 only keeps lp < p_end_q[tq].
    {
        constexpr uint32_t kSink = 4u, kLocal = 16u, kActive = 256u, kPageTok = 64u, kN = 8u;
        const uint32_t pos_start = 60928u;
        const uint32_t committed = (pos_start + kN) / kPageTok;
        uint32_t n_pages_q[kN]{}, p_end_q[kN]{}, n_mid_q[kN]{};
        for (uint32_t tq = 0; tq < kN; ++tq) {
            n_pages_q[tq] = (pos_start + tq) / kPageTok + 1u;
            const uint32_t loc_lo = std::max(kSink, n_pages_q[tq] - kLocal);
            p_end_q[tq] = std::min(loc_lo, committed);
            n_mid_q[tq] = p_end_q[tq] - kSink;
        }
        const uint32_t k_mid0 = kActive - kSink - (n_pages_q[0] - p_end_q[0]);
        std::vector<float> scores0(n_mid_q[0]);
        for (uint32_t i = 0; i < n_mid_q[0]; ++i) scores0[i] = float((i * 73u) % 997u);
        std::vector<uint32_t> idx(n_mid_q[0]);
        for (uint32_t i = 0; i < n_mid_q[0]; ++i) idx[i] = i;
        std::nth_element(idx.begin(), idx.begin() + k_mid0, idx.end(), [&](uint32_t a, uint32_t b) {
            return (scores0[a] > scores0[b]) || (scores0[a] == scores0[b] && a < b);
        });
        std::vector<uint32_t> sel_mid(k_mid0);
        for (uint32_t i = 0; i < k_mid0; ++i) sel_mid[i] = kSink + idx[i];
        std::sort(sel_mid.begin(), sel_mid.end());

        std::vector<uint32_t> union_pages;
        for (uint32_t tq = 0; tq < kN; ++tq) {
            std::vector<uint32_t> q_pages;
            for (uint32_t p = 0; p < kSink; ++p) q_pages.push_back(p);
            for (uint32_t lp : sel_mid) {
                if (lp < p_end_q[tq]) q_pages.push_back(lp);
                CHECK(lp < p_end_q[tq]);
            }
            for (uint32_t p = p_end_q[tq]; p < n_pages_q[tq]; ++p) q_pages.push_back(p);
            if (tq == 0u) CHECK(q_pages.size() == kActive);
            union_pages.insert(union_pages.end(), q_pages.begin(), q_pages.end());
        }
        std::sort(union_pages.begin(), union_pages.end());
        union_pages.erase(std::unique(union_pages.begin(), union_pages.end()), union_pages.end());
        CHECK(union_pages.size() <= kActive + 1u);
    }
}

void test_m2_mallard_and_w8_sidecar() {
    using namespace goss2;
    CHECK(sizeof(G2mlHeader) == 512u);
    CHECK(sizeof(G2mlDirEntry) == 64u);
    CHECK(sizeof(G2w8Header) == 64u);

    // 1. Obit-Mallard-1.0-27B exact byte accounting (12,656 B/tok) & header validation (incl r=640)
    const uint32_t ranks[kMallardMaxGqaLayers] = {
        768u, 1024u, 768u, 768u, 1024u, 768u, 512u, 640u,
        768u, 1024u, 768u, 768u, 1024u, 768u, 512u, 512u
    };
    CHECK(mallard_mla_record_bytes(512u) == 496ull);
    CHECK(mallard_mla_record_bytes(640u) == 576ull);
    CHECK(mallard_mla_record_bytes(768u) == 656ull);
    CHECK(mallard_mla_record_bytes(1024u) == 816ull);
    CHECK(mallard_kv_bytes_per_token(ranks) == 12656ull);

    G2mlHeader hdr{};
    hdr.magic             = kG2mlMagic;
    hdr.version           = kG2mlVersion;
    hdr.flags             = kG2mlFlagH1024Rotated | kG2mlFlagKbTransposed | kG2mlFlagHasKScale;
    hdr.n_gqa_layers      = 16u;
    hdr.d_model           = 5120u;
    hdr.n_heads           = 24u;
    hdr.n_kv_heads        = 4u;
    hdr.head_dim          = 256u;
    hdr.rope_dim          = 64u;
    hdr.nope_dim          = 192u;
    hdr.index_n_heads     = 4u;
    hdr.index_head_dim    = 128u;
    hdr.index_rope_dim    = 64u;
    hdr.index_topk        = 4096u;
    hdr.index_head_weight = 0.25f;
    hdr.rope_theta        = 1e7f;
    hdr.rms_norm_eps      = 1e-6f;
    for (uint32_t i = 0u; i < 16u; ++i) {
        hdr.mla_kv_ranks[i]  = ranks[i];
        hdr.gqa_layer_ids[i] = 4u * i + 3u;
    }
    hdr.tensor_count   = 16u * 7u;
    hdr.dir_offset     = sizeof(G2mlHeader);
    hdr.payload_offset = hdr.dir_offset + hdr.tensor_count * sizeof(G2mlDirEntry);
    hdr.file_bytes     = hdr.payload_offset + 4096ull;
    CHECK(validate_g2ml_header(hdr));

    G2mlHeader bad_hdr = hdr;
    bad_hdr.mla_kv_ranks[7] = 644u; // not multiple of 32
    CHECK(!validate_g2ml_header(bad_hdr));

    // 2. q4_1 pack/unpack: constant block, halfway rounding, random r=640 (20 blocks)
    {
        float c_in[32];
        for (int i = 0; i < 32; ++i) c_in[i] = 3.25f;
        uint16_t d16 = 0u, m16 = 0u;
        uint8_t qs[16]{};
        q4_1_pack_block_cpu(c_in, d16, m16, qs);
        CHECK(mallard_fp16_to_fp32(d16) == 1.0f);
        CHECK(mallard_fp16_to_fp32(m16) == 3.25f);
        for (int j = 0; j < 16; ++j) CHECK(qs[j] == 0u);
        float c_out[32]{};
        q4_1_unpack_block_cpu(d16, m16, qs, c_out);
        for (int i = 0; i < 32; ++i) CHECK(c_out[i] == 3.25f);

        // Halfway rounding ties-to-even: x in [0..15] with step 1, test 0.5 -> 0, 1.5 -> 2, 2.5 -> 2, 3.5 -> 4
        float tie_in[32]{};
        tie_in[0] = 0.0f;
        tie_in[1] = 15.0f;
        tie_in[2] = 0.5f; // -> 0
        tie_in[3] = 1.5f; // -> 2
        tie_in[4] = 2.5f; // -> 2
        tie_in[5] = 3.5f; // -> 4
        q4_1_pack_block_cpu(tie_in, d16, m16, qs);
        CHECK((qs[2] & 0x0Fu) == 0u);
        CHECK((qs[3] & 0x0Fu) == 2u);
        CHECK((qs[4] & 0x0Fu) == 2u);
        CHECK((qs[5] & 0x0Fu) == 4u);
    }

    // 3. OCP FP8 E4M3FN all 256 codes round-trip, subnormals, saturation, zero NaN emission
    {
        const auto lut = make_fp8_e4m3fn_lut();
        for (uint32_t code = 0u; code < 256u; ++code) {
            const uint32_t exp  = (code >> 3) & 0xFu;
            const uint32_t mant = code & 0x7u;
            if (exp == 15u && mant == 7u) {
                CHECK(lut[code] == 0.0f);
                continue;
            }
            const float val = lut[code];
            const uint8_t enc = fp8_e4m3fn_encode_scalar_cpu(val);
            if (code == 0x80u) {
                CHECK(enc == 0x00u); // -0.0 maps cleanly to +0.0
            } else {
                CHECK(enc == static_cast<uint8_t>(code));
            }
            CHECK((enc & 0x7Fu) != 0x7Fu); // NaN slot never emitted
        }
        CHECK(fp8_e4m3fn_encode_scalar_cpu(1000.0f) == 0x7Eu);
        CHECK(fp8_e4m3fn_encode_scalar_cpu(-1000.0f) == 0xFEu);
        CHECK(fp8_e4m3fn_encode_scalar_cpu(std::ldexp(1.0f, -10)) == 0x00u); // ties-to-even 0.5*2^-9 -> 0
        CHECK(fp8_e4m3fn_encode_scalar_cpu(std::ldexp(1.5f, -9)) == 0x02u);  // 1.5*2^-9 -> 2*2^-9

        float zeros[128]{};
        uint8_t zcodes[128]{};
        uint16_t zs16 = 0u;
        fp8_pack_row_cpu(zeros, zcodes, zs16);
        CHECK(zs16 == 0x3C00u); // 1.0f
        for (int i = 0; i < 128; ++i) CHECK(zcodes[i] == 0u);
    }

    // 4. Deterministic lowest-index tie-break Top-K selection
    {
        // Dense: n_vis <= k
        std::vector<float> s_dense(128, 0.0f);
        std::vector<int32_t> idx;
        mallard_topk_select_cpu(s_dense.data(), 128u, 4096u, idx);
        CHECK(idx.size() == 128u);
        CHECK(idx.front() == 0 && idx.back() == 127);

        // Sparse all-zero tie: must pick lowest 4096 indices 0..4095
        std::vector<float> s_zero(5000, 0.0f);
        mallard_topk_select_cpu(s_zero.data(), 5000u, 4096u, idx);
        CHECK(idx.size() == 4096u);
        for (int32_t i = 0; i < 4096; ++i) CHECK(idx[i] == i);

        // Boundary tie at kth value: 4000 high values (>1), rest 1.0f -> picks first 96 of the 1.0f keys
        std::vector<float> s_tie(4500, 1.0f);
        for (uint32_t i = 0u; i < 4000u; ++i) s_tie[400u + i] = 2.0f; // indices 400..4399 are 2.0
        mallard_topk_select_cpu(s_tie.data(), 4500u, 4096u, idx);
        CHECK(idx.size() == 4096u);
        // Expected: [0..95] (first 96 of the 1.0f keys) + [400..4399] (all 4000 of the 2.0f keys)
        for (int32_t i = 0; i < 96; ++i) CHECK(idx[i] == i);
        for (int32_t i = 0; i < 4000; ++i) CHECK(idx[96 + i] == 400 + i);
    }

    // 5. 4-Tier Ledger Mallard 128K & 262K full-VRAM gates
    {
        LedgerConfig m128{};
        m128.geom.trunk_weight_bytes    = 12139ull * kMiB;
        m128.ctx_len                    = 131072u;
        m128.active_tokens              = 4096u;
        m128.ub                         = 256u;
        m128.max_verify_n               = 8u;
        m128.sdma_ring_bytes            = 0ull;
        m128.mallard_kv                 = true;
        m128.mallard_kv_bytes_per_token = 12656ull;
        m128.mallard_weight_bytes       = 250ull * kMiB;
        m128.mallard_workspace_bytes    = 38ull * kMiB;
        m128.vram_reserve_bytes         = Rx6800Spec::kVramAuditedReserve;
        const auto r128 = evaluate_ledger(m128);
        CHECK(r128.ok);
        CHECK(r128.host_cold_kv_bytes == 0ull);
        CHECK(r128.vram_free_after_alloc > int64_t(1900ull * kMiB));

        LedgerConfig m262 = m128;
        m262.ctx_len              = 262144u;
        m262.mallard_weight_bytes = 95ull * kMiB;
        const auto r262 = evaluate_ledger(m262);
        CHECK(r262.ok);
        CHECK(r262.vram_free_after_alloc > int64_t(500ull * kMiB));
    }

    // 6. W8 GQA sidecar mode parser & slot byte math
    {
        W8GqaMode m = W8GqaMode::Disabled;
        CHECK(w8_gqa_parse_mode("off", m) && m == W8GqaMode::Disabled);
        CHECK(w8_gqa_parse_mode("kv", m) && m == W8GqaMode::KvOnly);
        CHECK(w8_gqa_parse_mode("o", m) && m == W8GqaMode::OutOnly);
        CHECK(w8_gqa_parse_mode("kvo", m) && m == W8GqaMode::KvAndOut);
        CHECK(!w8_gqa_parse_mode("bogus", m));

        G2w8Header gh{};
        gh.off_k_w     = 0u;
        gh.off_o_w     = 10493952u;
        gh.block_bytes = 41971712u;
        CHECK(w8_gqa_slot_bytes(gh, W8GqaMode::Disabled) == 0ull);
        CHECK(w8_gqa_slot_bytes(gh, W8GqaMode::KvOnly) == 10493952ull);
        CHECK(w8_gqa_slot_bytes(gh, W8GqaMode::OutOnly) == 31477760ull);
        CHECK(w8_gqa_slot_bytes(gh, W8GqaMode::KvAndOut) == 41971712ull);
    }
}

void test_m3_compact_dmtp_and_split_topk() {
    using namespace goss2;

    // 1. Narrow compact MALL-DMTP header & Ledger M3-128K / M3-262K
    {
        G2dmHeader compact{};
        compact.magic          = kG2dmMagic;
        compact.version        = kG2dmVersion;
        compact.flags          = kG2dmFlagConv | kG2dmFlagT1Residual | kG2dmFlagNarrowProj;
        compact.n_layers       = 2u;
        compact.d_model        = 2048u;
        compact.target_d_model = 5120u;
        compact.d_ff           = 6144u;
        compact.n_heads        = 16u;
        compact.n_kv_heads     = 4u;
        compact.head_dim       = 128u;
        compact.swa_window     = 2048u;
        compact.block_size     = 8u;
        CHECK((compact.flags & kG2dmFlagNarrowProj) != 0u);
        CHECK(compact.d_model != compact.target_d_model);

        LedgerConfig m3_128{};
        m3_128.geom.trunk_weight_bytes    = 12139ull * kMiB;
        m3_128.ctx_len                    = 131072u;
        m3_128.active_tokens              = 4096u;
        m3_128.ub                         = 256u;
        m3_128.max_verify_n               = 8u;
        m3_128.sdma_ring_bytes            = 128ull * kMiB;
        m3_128.aux_stream_per_block       = 30ull * kMiB;
        m3_128.mallard_kv                 = true;
        m3_128.mallard_kv_bytes_per_token = 12656ull;
        m3_128.mallard_weight_bytes       = 250ull * kMiB;
        m3_128.mallard_workspace_bytes    = 41ull * kMiB;
        m3_128.drafter_vram_bytes         = 96ull * kMiB;
        m3_128.drafter_expects_mall       = true;
        m3_128.vram_reserve_bytes         = Rx6800Spec::kVramAuditedReserve;
        const auto r128 = evaluate_ledger(m3_128);
        CHECK(r128.ok);
        CHECK(r128.vram_free_after_alloc > int64_t(1600ull * kMiB));

        LedgerConfig m3_262 = m3_128;
        m3_262.ctx_len              = 262144u;
        m3_262.sdma_ring_bytes      = 0ull;
        m3_262.aux_stream_per_block = 0ull;
        m3_262.mallard_weight_bytes = 95ull * kMiB;
        const auto r262 = evaluate_ledger(m3_262);
        CHECK(r262.ok);
        CHECK(r262.vram_free_after_alloc > int64_t(400ull * kMiB));
    }

    // 2. CPU equivalence simulation of 32-partition split Top-K vs mallard_topk_select_cpu
    auto run_split32_cpu = [](const float * scores, uint32_t n_vis, uint32_t k_topk) {
        std::vector<int32_t> out;
        if (n_vis <= k_topk) {
            out.resize(n_vis);
            for (uint32_t i = 0u; i < n_vis; ++i) out[i] = static_cast<int32_t>(i);
            return out;
        }
        auto f2u = [](float v) -> uint32_t {
            uint32_t u = 0u;
            std::memcpy(&u, &v, sizeof(u));
            return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        };
        const uint32_t seg = ((n_vis + 32u * 256u - 1u) / (32u * 256u)) * 256u;
        uint32_t prefix = 0u;
        uint32_t rem_k  = k_topk;
        uint32_t part_gt[32]{};
        uint32_t peq[32]{};
        uint32_t win_bin = 0u;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            const uint32_t mask = (pass == 0) ? 0u : (~0u << (32 - 8 * pass));
            std::array<std::array<uint32_t, 256>, 32> hist{};
            for (uint32_t p = 0u; p < 32u; ++p) {
                const uint32_t p0 = p * seg;
                const uint32_t p1 = std::min(n_vis, p0 + seg);
                for (uint32_t i = p0; i < p1; ++i) {
                    const uint32_t key = f2u(scores[i]);
                    if ((key & mask) == prefix) {
                        ++hist[p][(key >> shift) & 0xFFu];
                    }
                }
            }
            uint32_t inc = 0u;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = 0u;
                for (uint32_t p = 0u; p < 32u; ++p) c += hist[p][b];
                const uint32_t exc = inc;
                inc += c;
                if (exc < rem_k && rem_k <= inc) {
                    win_bin = static_cast<uint32_t>(b);
                    prefix |= (win_bin << shift);
                    rem_k  -= exc;
                    break;
                }
            }
            for (uint32_t p = 0u; p < 32u; ++p) {
                for (uint32_t b = win_bin + 1u; b < 256u; ++b) part_gt[p] += hist[p][b];
                if (pass == 3) peq[p] = hist[p][win_bin];
            }
        }
        uint32_t eq_off[32]{}, out_off[32]{};
        uint32_t eq_acc = 0u, out_acc = 0u;
        for (uint32_t p = 0u; p < 32u; ++p) {
            eq_off[p]  = eq_acc;
            eq_acc    += peq[p];
            const uint32_t eq_take = (eq_off[p] >= rem_k) ? 0u : std::min(peq[p], rem_k - eq_off[p]);
            out_off[p] = out_acc;
            out_acc   += part_gt[p] + eq_take;
        }
        CHECK(out_acc == k_topk);
        out.resize(k_topk, -1);
        for (uint32_t p = 0u; p < 32u; ++p) {
            const uint32_t p0 = p * seg;
            const uint32_t p1 = std::min(n_vis, p0 + seg);
            uint32_t eq_s = eq_off[p], out_s = out_off[p];
            for (uint32_t i = p0; i < p1; ++i) {
                const uint32_t key = f2u(scores[i]);
                const bool gt = (key > prefix);
                const bool eq = (key == prefix);
                const uint32_t r = eq_s;
                if (eq) ++eq_s;
                if (gt || (eq && r < rem_k)) out[out_s++] = static_cast<int32_t>(i);
            }
        }
        return out;
    };

    for (uint32_t n_vis : {4500u, 12000u}) {
        std::vector<float> s(n_vis);
        for (uint32_t i = 0u; i < n_vis; ++i) {
            s[i] = (i % 7u == 0u) ? -0.5f : ((i % 5u == 0u) ? 0.0f : float((i * 13u) % 41));
        }
        std::vector<int32_t> ref;
        mallard_topk_select_cpu(s.data(), n_vis, 4096u, ref);
        const auto got = run_split32_cpu(s.data(), n_vis, 4096u);
        CHECK(got == ref);
    }
}

void test_auto_pool_sizing() {
    using namespace goss2;
    // 1. a4-dflash profile: ~240 MiB narrow DFlash2 + ~30 MiB verify workspace
    {
        LedgerConfig c{};
        c.ctx_len = 163840;
        c.active_tokens = 16384;
        c.drafter_expects_mall = false;
        c.drafter_vram_bytes = 240ull * kMiB;
        c.verify_workspace_bytes = 30ull * kMiB;
        const auto res = auto_size_pool_tokens(c);
        CHECK(res.ok);
        CHECK(res.pool_tokens >= 32768u);
        CHECK(res.pool_tokens <= c.ctx_len);
        CHECK((res.pool_tokens % c.geom.page_tokens) == 0u);
        CHECK(res.report.vram_free_after_alloc >= int64_t(c.vram_reserve_bytes));
    }
    // 2. a4-mtp profile: ~225 MiB native MTP + ~30 MiB verify workspace
    {
        LedgerConfig c{};
        c.ctx_len = 163840;
        c.active_tokens = 16384;
        c.drafter_expects_mall = false;
        c.drafter_vram_bytes = 225ull * kMiB;
        c.verify_workspace_bytes = 30ull * kMiB;
        const auto res = auto_size_pool_tokens(c);
        CHECK(res.ok);
        CHECK(res.pool_tokens >= 32768u);
        CHECK(res.report.vram_free_after_alloc >= int64_t(c.vram_reserve_bytes));
    }
    // 3. minimal profile: zero drafter / zero sidecar / zero verify workspace
    {
        LedgerConfig c{};
        c.ctx_len = 163840;
        c.active_tokens = 16384;
        const auto res = auto_size_pool_tokens(c);
        CHECK(res.ok);
        CHECK(res.pool_tokens >= 40960u);
        CHECK(res.report.vram_free_after_alloc >= int64_t(c.vram_reserve_bytes));
    }
    // 4. nl4-precision profile: W8 GQA sidecar ring + native MTP + higher weight footprint
    {
        LedgerConfig c{};
        c.ctx_len = 163840;
        c.active_tokens = 16384;
        c.geom.trunk_weight_bytes = 14100ull * kMiB;
        c.drafter_expects_mall = false;
        c.drafter_vram_bytes = 225ull * kMiB;
        c.sdma_ring_bytes = 128ull * kMiB;
        c.verify_workspace_bytes = 30ull * kMiB;
        const auto res = auto_size_pool_tokens(c);
        CHECK(res.ok);
        CHECK(res.pool_tokens >= 24576u);
        CHECK(res.report.vram_free_after_alloc >= int64_t(Rx6800Spec::kVramFloorBytes));
    }
    // 5. mallard profile: bypasses paged-KV search and evaluates Mallard ledger directly
    {
        LedgerConfig c{};
        c.ctx_len = 32768;
        c.pool_tokens = 40960;
        c.active_tokens = 16384;
        c.mallard_kv = true;
        c.mallard_weight_bytes = 300ull * kMiB;
        c.mallard_workspace_bytes = 200ull * kMiB;
        c.mallard_kv_bytes_per_token = 12800ull;
        const auto res = auto_size_pool_tokens(c);
        CHECK(res.ok);
        CHECK(res.pool_tokens == 40960u);
    }
    // 6. impossible over-budget failure (even minimum pool violates floor / Thrashing Law)
    {
        LedgerConfig c{};
        c.ctx_len = 163840;
        c.active_tokens = 16384;
        c.geom.trunk_weight_bytes = 15800ull * kMiB;
        const auto res = auto_size_pool_tokens(c);
        CHECK(!res.ok);
    }
}

void test_spec_compat_and_vnext_ledger() {
    using namespace goss2;
    const std::string dflash2_p   = "models/drafters/dflash2-qwen38-27b-w4g256-p1g.g2dm";
    const std::string dmtp_p      = "models/drafters/dmtp-qwen38-27b-w4g256-p1g.g2dm";
    const std::string mall_dmtp_p = "models/drafters/daisyrose-27b-mall-dmtp.g2dm";
    const std::string mtp_p       = "models/drafters/daisyrose-27b-mtp-nl4-i8-g256.g2mt";
    const std::string g2md_p      = "models/drafters/daisyrose-27b-mall-drafter-d2048-v32k.g2md";

    // 1. Probe all 5 staged drafter files if present.
    if (std::filesystem::exists(dflash2_p)) {
        G2dmHeader h{}; uint64_t vb = 0; std::string err;
        CHECK(probe_g2dm_header(dflash2_p, 256u, h, &vb, &err));
        CHECK((h.flags & kG2dmFlagT1Residual) == 0u);
        CHECK((h.flags & kG2dmFlagSelector) != 0u);
        CHECK(vb > 800ull * kMiB);
    }
    if (std::filesystem::exists(dmtp_p)) {
        G2dmHeader h{}; uint64_t vb = 0; std::string err;
        CHECK(probe_g2dm_header(dmtp_p, 256u, h, &vb, &err));
        CHECK((h.flags & kG2dmFlagT1Residual) != 0u);
        CHECK(h.d_model == h.target_d_model);
    }
    if (std::filesystem::exists(mall_dmtp_p)) {
        G2dmHeader h{}; uint64_t vb = 0; std::string err;
        CHECK(probe_g2dm_header(mall_dmtp_p, 512u, h, &vb, &err));
        CHECK((h.flags & kG2dmFlagT1Residual) != 0u);
        CHECK((h.flags & kG2dmFlagNarrowProj) != 0u);
        CHECK(h.d_model < h.target_d_model);
        CHECK(vb <= Rx6800Spec::kMallBurstDrafterCap);
    }
    if (std::filesystem::exists(mtp_p)) {
        G2mtHeader h{}; uint64_t vb = 0; std::string err;
        CHECK(probe_g2mt_header(mtp_p, 135400u, 4096u, h, &vb, &err));
        CHECK(h.d_model == 5120u);
        CHECK(vb > 200ull * kMiB && vb < 260ull * kMiB);
    }
    if (std::filesystem::exists(g2md_p)) {
        uint64_t vb = 0; std::string err;
        CHECK(probe_g2md_header(g2md_p, &vb, &err));
        CHECK(vb <= Rx6800Spec::kMallBurstDrafterCap);
    }

    // 2. Unified resolve_speculative_plan() checks on real staged files.
    if (std::filesystem::exists(mall_dmtp_p) && std::filesystem::exists(mtp_p)) {
        // vnext: mallard=true, mtp + mall-dmtp + sam
        {
            SpecPlanRequest req{};
            req.mallard_active = true;
            req.ub             = 512u;
            req.mtp_path       = mtp_p;
            req.mtp_steps      = 2u;
            req.dmtp_path      = mall_dmtp_p;
            req.use_sam        = true;
            req.sam_explicit   = true;
            const auto plan = resolve_speculative_plan(req);
            CHECK(plan.ok);
            CHECK(plan.kind == SpecDrafterKind::MallDmtpWithMtp);
            CHECK(plan.mode_name == "mall-dmtp+mtp+sam");
            CHECK(plan.spec_enabled && plan.mtp_active && plan.dmtp_active && plan.sam_active);
            CHECK(plan.drafter_expects_mall);
            CHECK(plan.mall_drafter_vram_bytes > 0ull && plan.mall_drafter_vram_bytes <= Rx6800Spec::kMallBurstDrafterCap);
            CHECK(plan.total_drafter_vram_bytes > 280ull * kMiB);
            CHECK(plan.eff_max_draft == 3u);
            CHECK(plan.warnings.empty());
        }
        // mall-dmtp explicit --max-draft 7 overrides auto default 3
        {
            SpecPlanRequest req{};
            req.mallard_active = true;
            req.ub             = 512u;
            req.mtp_path       = mtp_p;
            req.mtp_steps      = 2u;
            req.dmtp_path      = mall_dmtp_p;
            req.use_sam        = true;
            req.sam_explicit   = true;
            req.max_draft      = 7u;
            const auto plan = resolve_speculative_plan(req);
            CHECK(plan.ok);
            CHECK(plan.eff_max_draft == 7u);
        }
        // mall-dmtp without --mtp -> error
        {
            SpecPlanRequest req{};
            req.mallard_active = true;
            req.dmtp_path      = mall_dmtp_p;
            const auto plan = resolve_speculative_plan(req);
            CHECK(!plan.ok);
            CHECK(!plan.errors.empty());
        }
        // mall-dmtp with --mtp-steps 0 -> error
        {
            SpecPlanRequest req{};
            req.mallard_active = true;
            req.mtp_path       = mtp_p;
            req.mtp_steps      = 0u;
            req.dmtp_path      = mall_dmtp_p;
            const auto plan = resolve_speculative_plan(req);
            CHECK(!plan.ok);
        }
        // mall-dmtp on non-mallard -> ok with MLA warning
        {
            SpecPlanRequest req{};
            req.mallard_active = false;
            req.mtp_path       = mtp_p;
            req.mtp_steps      = 2u;
            req.dmtp_path      = mall_dmtp_p;
            const auto plan = resolve_speculative_plan(req);
            CHECK(plan.ok);
            CHECK(!plan.warnings.empty());
        }
    }

    if (std::filesystem::exists(dflash2_p) && std::filesystem::exists(mtp_p)) {
        // a4-dflash with dead --mtp passed -> ok, mtp_active=false, ignored_dead_mtp=true, warning emitted
        SpecPlanRequest req{};
        req.mtp_path  = mtp_p;
        req.mtp_steps = 2u;
        req.dmtp_path = dflash2_p;
        const auto plan = resolve_speculative_plan(req);
        CHECK(plan.ok);
        CHECK(plan.kind == SpecDrafterKind::DFlash2);
        CHECK(plan.mode_name == "dflash2+sam");
        CHECK(!plan.mtp_active);
        CHECK(plan.ignored_dead_mtp);
        CHECK(plan.eff_max_draft == 7u);
        CHECK(!plan.warnings.empty());
        CHECK(!plan.drafter_expects_mall);
    }

    // 3. Synthetic corrupt / mismatched G2dmHeader tests (unconditional, pure-CPU).
    {
        const std::string tmp_g2dm = "/tmp/goss2_stage0_bad_dmtp.g2dm";
        auto write_synth_g2dm = [&](const G2dmHeader & h) {
            std::ofstream out(tmp_g2dm, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char *>(&h), sizeof(h));
            std::vector<uint8_t> pad(512u, 0u);
            out.write(reinterpret_cast<const char *>(pad.data()), pad.size());
        };
        auto base_hdr = [&]() {
            G2dmHeader h{};
            h.magic               = kG2dmMagic;
            h.version             = kG2dmVersion;
            h.flags               = kG2dmFlagSelector;
            h.n_layers            = 2u;
            h.d_model             = 5120u;
            h.target_d_model      = 5120u;
            h.d_ff                = 17408u;
            h.n_heads             = 32u;
            h.n_kv_heads          = 8u;
            h.head_dim            = 128u;
            h.swa_window          = 2048u;
            h.block_size          = 8u;
            h.known_prefix_tokens = 1u;
            h.selector_rank       = 256u;
            h.selector_top_k      = 16u;
            h.vocab_size          = 135400u;
            h.mask_token_id       = 135150u;
            h.n_taps              = 5u;
            h.target_layers[0]    = 6u;
            h.target_layers[1]    = 20u;
            h.target_layers[2]    = 34u;
            h.target_layers[3]    = 48u;
            h.target_layers[4]    = 62u;
            h.n_entries           = 1u;
            h.dir_offset          = sizeof(G2dmHeader);
            h.payload_offset      = 768u;
            h.file_bytes          = 768u + 256u;
            return h;
        };
        auto test_bad = [&](auto mutator) {
            G2dmHeader h = base_hdr();
            mutator(h);
            write_synth_g2dm(h);
            SpecPlanRequest req{};
            req.dmtp_path = tmp_g2dm;
            const auto plan = resolve_speculative_plan(req);
            CHECK(!plan.ok);
        };
        // Good baseline
        {
            G2dmHeader h = base_hdr();
            write_synth_g2dm(h);
            SpecPlanRequest req{};
            req.dmtp_path = tmp_g2dm;
            const auto plan = resolve_speculative_plan(req);
            CHECK(plan.ok);
        }
        test_bad([](G2dmHeader & h) { h.vocab_size = 151936u; });
        test_bad([](G2dmHeader & h) { h.target_d_model = 4096u; h.d_model = 4096u; });
        test_bad([](G2dmHeader & h) { h.target_layers[4] = 64u; });
        test_bad([](G2dmHeader & h) { h.target_layers[4] = 6u; });
        test_bad([](G2dmHeader & h) { h.mask_token_id = 135400u; });
        std::filesystem::remove(tmp_g2dm);
    }

    // 4. Ledger MALL-burst cap enforcement with separate mall_drafter_vram_bytes.
    {
        LedgerConfig c{};
        c.mallard_kv               = true;
        c.ctx_len                  = 131072u;
        c.mallard_weight_bytes     = 229ull * kMiB;
        c.mallard_workspace_bytes  = 256ull * kMiB;
        c.drafter_vram_bytes       = 302ull * kMiB; // MTP + MALL-DMTP
        c.drafter_expects_mall     = true;
        c.mall_drafter_vram_bytes  = 78ull * kMiB;  // <= 96 MiB MALL cap
        const auto ok_rep = evaluate_ledger(c);
        CHECK(ok_rep.ok);
        CHECK(ok_rep.mall_drafter_bytes == 78ull * kMiB);

        c.mall_drafter_vram_bytes  = 100ull * kMiB; // > 96 MiB MALL cap -> FAIL
        const auto fail_rep = evaluate_ledger(c);
        CHECK(!fail_rep.ok);
    }
}

} // namespace

int main() {
    test_hw_constants();
    test_ledger_gates();
    test_macro_plan_and_tiles();
    test_cow_state_tree_and_vram_pool();
    test_sdma_shadow_ring();
    test_trunk_probe();
    test_m0_prefill_plan_and_nl4_remap();
    test_m1_g2dm_ledger_and_anchored_topk();
    test_m2_mallard_and_w8_sidecar();
    test_m3_compact_dmtp_and_split_topk();
    test_auto_pool_sizing();
    test_spec_compat_and_vnext_ledger();

    std::printf("[%s] goss2 Stage 0 CPU contract: %d check(s), %d failure(s)\n",
                g_failures == 0 ? "PASS" : "FAIL", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
