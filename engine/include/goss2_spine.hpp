// SPDX-License-Identifier: MIT
#pragma once

// =============================================================================
// goss2_spine.hpp — Clean-Sheet RX 6800 Dual-Plane Macro-Block Engine Spine
//
// Stage 1 rough vertical slice:
//   - Hard startup 4-tier ResourceLedger verification before GPU allocation
//   - Loads read-only daisyrose-27b-rx6800.goss trunk weights (zero repacking)
//   - Executes ONLY the Dual-Plane Macro-Block Plan (16 x [3xGDN -> 1xGQA])
//   - Unified Paged-Semantic KV Substrate + Copy-on-Write State Trees (fork,
//     activate, rollback, release) with zero legacy dense KV modes & zero GGUF
// =============================================================================

#include "goss2_hw.hpp"
#include "goss2_kv_substrate.hpp"
#include "goss2_ledger.hpp"
#include "goss2_macro_plan.hpp"
#include "goss2_mallard_kv.hpp"
#include "goss2_w8_gqa_sidecar.hpp"
#include "goss_common.hpp"
#include "goss_loader.hpp"
#include "kernels_seq.hpp"

#include <hip/hip_runtime.h>
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace goss2 {

enum class TrunkFormat : uint8_t {
    SymW4G256 = 0, // Stock symmetric INT4 [-8,+7] G=256 (sdot8 + A8_split)
    Nl4I8G256 = 1  // Stage 3b: 16-level INT8 Lloyd-Max G=256 (v_perm_b32 + sdot4 + native i8)
};

enum class HeadMode : uint8_t {
    W8_ROW   = 0,
    W4_UNROT = 1,
    W4_H1024 = 2
};

enum class Nl4GemmMode : uint8_t {
    U4      = 0, // Shipped 128x64 K-unroll 4
    U2      = 1, // Opt-in 128x64 K-unroll 2
    Swiz    = 2, // Opt-in 128x64 XOR-swizzled LDS (PENDING de1ab826)
    T128x32 = 3  // Opt-in 128x32 XOR-swizzled LDS, 2 blocks/CU (PENDING de1ab826)
};

struct LoopAdapterBinding {
    bool            enabled         = false;
    const uint8_t * h_base          = nullptr; // pinned [n_extra_steps * block_bytes]
    uint32_t        n_extra_steps   = 0;       // (T_max - 1) * (end_block_excl - start_block)
    uint32_t        block_bytes     = 0;       // 4 layers * pairs_per_layer * 2 * rank * d_model * 2B
    uint32_t        rank            = 128;     // <= 256
    uint32_t        pairs_per_layer = 2;       // 1 post-mixer + 1 post-FFN
    float           scale           = 0.0f;
};

struct SpineConfig {
    std::string model_path;
    std::string mallard_path;
    LedgerConfig ledger{};
    LoopScheduleSpec loop{};
    bool enable_resident_reuse = true;
    bool all_pages_parity      = false;
    bool verify_sha256         = true;
    uint32_t sparse_prefill_tokens = 0; // 0 = exact dense prefill; >0 = Mean-Key sparse prefill (Stage 2a)
    uint32_t max_parallel_branches = 1; // >= 2 enables resident B-way parallel CoW branching (Stage 2c)
    uint32_t sdma_ring_slots       = 2; // 2 (double-buffered) or 3 (race-free attn_output lookahead, Stage 3a)
    TrunkFormat trunk_format       = TrunkFormat::SymW4G256; // Stage 3b trunk quant format
    float loop_mix_alpha           = 1.0f; // Stage 3c pass boundary mix: alpha*h_recur + beta*h_entry
    float loop_mix_beta            = 0.0f;
    bool enable_eagle_taps         = false; // Stage 3d: capture L2, L31, L62 hidden taps for each chunk
    bool enable_dmtp_taps          = false; // M1: capture 5 DMTP hidden taps (e.g. L6,20,34,48,62) for verify
    bool enable_verify_tape        = false; // Wave 2B: allocate GDN commit tape without EAGLE taps (-15 MiB VRAM)
    PrefillA4Mode prefill_a4       = PrefillA4Mode::Off; // M0: W4A4 prefill + Final-Token Guard
    PrefillFlushMode prefill_flush_mode = PrefillFlushMode::LazyEvict; // PR1: defer cold D2H until eviction
    bool          gpu_prefill_topk = true;  // PR1: GPU radix Top-K during sparse prefill
    PrefillPvMode prefill_pv_mode  = PrefillPvMode::Auto; // PR4: PV3 on W4A4 prefill, PV1 on W4A8/guard
    int mallard_idx_int8           = -1; // -1 = G2ML header default, 0 = FP8, 1 = INT8 sdot4
    uint32_t mallard_block_topk    = 0u; //  0 = G2ML header default, 1 = per-token, 8 = block-8 prefill
};

struct DmtpTapHook {
    uint32_t min_pos = 0;
    std::function<void(const float * d_hidden, uint32_t n, uint32_t tap_slot, uint32_t pos_start, hipStream_t stream)> on_layer_tap;
    std::function<void(uint32_t n, uint32_t pos_start, hipStream_t stream)> on_chunk_done;
    std::function<void(uint32_t n, uint32_t pos_start)> on_chunk_skipped;
    explicit operator bool() const noexcept {
        return static_cast<bool>(on_layer_tap) || static_cast<bool>(on_chunk_done);
    }
};

struct BranchVerifyRequest {
    NodeId          id           = kInvalidNode;
    const int32_t * tokens       = nullptr;
    uint32_t        n            = 0;       // 1 <= n <= max_verify_n
    float *         h_logits_out = nullptr; // [n, vocab_size] (optional if nullptr)
};

enum class AuxVerifyMode : uint8_t {
    None      = 0, // Pure async SDMA shadow (stream_compute waits on ev_aux_ready_[slot])
    Strided   = 1, // GPU coherency probe across every 4 KiB page (512-u64 stride)
    FullBytes = 2  // 100%-byte GPU checksum over every u64 in the staging slot
};

struct AuxStreamBinding {
    const void * const * host_ptrs             = nullptr; // [n_blocks] pinned host payloads
    uint32_t             n_blocks              = 0;
    uint64_t             bytes_per_block       = 0;       // must be <= sdma_ring_bytes / 2
    const uint64_t *     expected_checksums    = nullptr; // optional [n_blocks] reference checksums
    AuxVerifyMode        verify_mode           = AuxVerifyMode::None;
    bool                 stream_on_decode_only = true;    // stream when n <= max_verify_n
    bool                 force_host_sync       = false;   // false: async hipStreamWaitEvent; true: host sync
};

struct AuxSdmaStats {
    uint64_t blocks_streamed       = 0;
    uint64_t total_aux_bytes       = 0;
    uint64_t blocks_verified       = 0;
    uint64_t checksum_mismatches   = 0;
    uint64_t ring_slot_reuses      = 0;
    uint64_t gpu_barriers_emitted  = 0;
    uint64_t gpu_barriers_elided   = 0;
};

class Goss2Spine {
public:
    Goss2Spine() = default;
    ~Goss2Spine() { release(); }

    Goss2Spine(const Goss2Spine &) = delete;
    Goss2Spine & operator=(const Goss2Spine &) = delete;

    // Validates ResourceLedger first, then loads weights and allocates clean arenas.
    void init(const SpineConfig & cfg);
    void release() noexcept;

    // Native CoW StateTree + GDN snapshot management (zero KV byte duplication on fork).
    NodeId create_root();
    NodeId fork(NodeId src);
    void   activate(NodeId id);
    void   rollback(NodeId id, uint32_t target_pos, const std::vector<uint8_t> & saved_gdn);
    void   release_node(NodeId id);

    // Capture a branch's 149.6 MiB GDN state into caller host buffer (for explicit rollback checkpoints).
    void   snapshot_gdn(NodeId id, std::vector<uint8_t> & dst_gdn);

    // Run `n` tokens on branch `id` (splits automatically into `ub` micro-batches if n > ub).
    // If compute_logits is true and h_logits_out != nullptr, writes final token's [vocab] FP32 logits.
    void forward(NodeId id, const int32_t * tokens, uint32_t n,
                 bool compute_logits, float * h_logits_out = nullptr);

    // Run `n <= 8` tokens returning all `n` token logits `[n, vocab]` (for N=8 parity checks).
    void forward_all_logits(NodeId id, const int32_t * tokens, uint32_t n, float * h_logits_out);

    // Stage 2c: Run B parallel CoW branches (e.g., B=2 x N=8 -> N=16, or B=4 x N=8 -> N=32)
    // sharing every 27B weight read across all B branches while isolating GDN states and CoW KV.
    void forward_batch_all_logits(const BranchVerifyRequest * reqs, uint32_t n_branches);

    uint32_t seq_len(NodeId id) const noexcept {
        return mallard_active() ? mallard_kv_.seq_len(id) : kv_.seq_len(id);
    }
    bool     mallard_active() const noexcept { return mallard_weights_.loaded(); }
    void     set_mallard_dsa_enabled(bool enable) noexcept { mallard_kv_.set_dsa_enabled(enable); }
    bool     mallard_dsa_enabled() const noexcept { return mallard_kv_.dsa_enabled(); }
    void     set_mallard_idx_int8(bool enable) noexcept { mallard_kv_.set_idx_int8(enable); }
    bool     mallard_idx_int8() const noexcept { return mallard_kv_.idx_int8(); }
    void     set_mallard_block_topk(uint32_t blk) noexcept { mallard_kv_.set_block_topk(blk); }
    uint32_t mallard_block_topk() const noexcept { return mallard_kv_.block_topk(); }
    const MallardKvStats & mallard_stats() const noexcept { return mallard_kv_.stats(); }
    void     reset_mallard_stats() noexcept { mallard_kv_.reset_stats(); }
    uint32_t vocab_size() const noexcept { return weights_.header.vocab_size; }
    size_t   gdn_arena_bytes() const noexcept { return gdn_arena_bytes_; }
    size_t   hip_free_bytes_after_init() const noexcept { return hip_free_after_init_; }

    const LedgerReport &     ledger_report() const noexcept { return ledger_report_; }
    const MacroBlockPlan &   plan() const noexcept { return plan_; }
    const KvSubstrateStats & kv_stats() const noexcept { return kv_.stats(); }
    void                     reset_kv_stats() noexcept { kv_.reset_stats(); }
    void reset_vram_pools_for_replay(NodeId id) {
        require_no_pending_verify("reset_vram_pools_for_replay");
        if (!mallard_active()) {
            kv_.reset_vram_pools_for_replay(id);
        }
    }
    void                     set_sparse_prefill_tokens(uint32_t tok) noexcept { kv_.set_sparse_prefill_tokens(tok); }
    void                     set_active_tokens(uint32_t tok) noexcept { kv_.set_active_tokens(tok); }
    uint32_t                 active_tokens() const noexcept { return kv_.active_tokens(); }
    void                     set_all_pages_parity(bool enable) noexcept { kv_.set_all_pages_parity(enable); }
    bool                     all_pages_parity() const noexcept { return kv_.all_pages_parity(); }
    void                     set_flash6(bool enable) noexcept { kv_.set_flash6(enable); }
    void                     set_shared_topk(bool enable) noexcept { kv_.set_shared_topk(enable); }
    void                     set_anchored_topk(bool enable) noexcept { kv_.set_anchored_topk(enable); }
    bool                     anchored_topk() const noexcept { return kv_.anchored_topk(); }
    void                     set_gpu_scatter(bool enable) noexcept { kv_.set_gpu_scatter(enable); }
    bool                     gpu_scatter() const noexcept { return kv_.gpu_scatter(); }
    void                     set_gpu_topk(bool enable) noexcept { kv_.set_gpu_topk(enable); }
    bool                     gpu_topk() const noexcept { return kv_.gpu_topk(); }
    void                     set_async_sdma_kv(bool enable) noexcept { kv_.set_async_sdma_kv(enable); }
    bool                     async_sdma_kv() const noexcept { return kv_.async_sdma_kv(); }
    void                     set_prefetch_max_per_head(uint32_t k) noexcept { kv_.set_prefetch_max_per_head(k); }
    uint32_t                 prefetch_max_per_head() const noexcept { return kv_.prefetch_max_per_head(); }
    void                     set_miss_chunk_pages(uint32_t p) noexcept { kv_.set_miss_chunk_pages(p); }
    uint32_t                 miss_chunk_pages() const noexcept { return kv_.miss_chunk_pages(); }
    void                     set_prefill_flush_mode(PrefillFlushMode m) noexcept { kv_.set_prefill_flush_mode(m); }
    PrefillFlushMode         prefill_flush_mode() const noexcept { return kv_.prefill_flush_mode(); }
    void                     set_gpu_prefill_topk(bool enable) noexcept { kv_.set_gpu_prefill_topk(enable); }
    bool                     gpu_prefill_topk() const noexcept { return kv_.gpu_prefill_topk(); }
    void                     set_prefill_pv_mode(PrefillPvMode mode) noexcept { prefill_pv_mode_ = mode; }
    PrefillPvMode            prefill_pv_mode() const noexcept { return prefill_pv_mode_; }
    void                     set_prefill_a4(PrefillA4Mode mode) noexcept { prefill_a4_ = mode; }
    PrefillA4Mode            prefill_a4() const noexcept { return prefill_a4_; }
    void                     set_w4_splitk2_17k(bool enable) noexcept { w4_splitk2_17k_ = enable; }
    bool                     w4_splitk2_17k() const noexcept { return w4_splitk2_17k_; }
    void                     set_nl4_fast_n1(bool enable) noexcept { nl4_fast_n1_ = enable; }
    bool                     nl4_fast_n1() const noexcept { return nl4_fast_n1_; }
    void                     set_nl4_splitk_n1(bool enable) noexcept { nl4_splitk_n1_ = enable; }
    bool                     nl4_splitk_n1() const noexcept { return nl4_splitk_n1_; }
    HeadMode                 head_mode() const noexcept { return head_mode_; }
    void                     set_force_exact_gemm_w4(bool enable) noexcept { force_exact_gemm_w4_ = enable; }
    void                     set_nl4_gemm_mode(Nl4GemmMode mode) noexcept { nl4_gemm_mode_ = mode; }
    Nl4GemmMode              nl4_gemm_mode() const noexcept { return nl4_gemm_mode_; }
    void                     set_nl4_gemm_u2(bool enable) noexcept {
        nl4_gemm_mode_ = enable ? Nl4GemmMode::U2 : Nl4GemmMode::U4;
    }
    bool                     nl4_gemm_u2() const noexcept { return nl4_gemm_mode_ == Nl4GemmMode::U2; }

    // Stage 2b: Dual-plane SDMA auxiliary shadow tier binding (double-buffered d_sdma_ring_).
    void                 bind_aux_stream(const AuxStreamBinding & binding);
    void                 clear_aux_stream() noexcept { aux_ = {}; }
    const AuxSdmaStats & aux_stats() const noexcept { return aux_stats_; }
    void                 reset_aux_stats() noexcept { aux_stats_ = {}; }
    uint64_t             sdma_ring_slot_bytes() const noexcept { return sdma_ring_slot_bytes_; }

    // Stage 3a: SDMA-streamed selective W8_ROW GQA overlay (0 MiB persistent weight VRAM).
    void                 bind_w8_gqa(const W8GqaBinding & binding);
    void                 clear_w8_gqa() noexcept { w8_gqa_ = {}; }

    // Stage 3c: Runtime variable-depth middle-block loop (T = 1..max_loop_passes) +
    // SDMA-streamed per-pass FP16 LoRA adapters (0 MiB persistent adapter VRAM).
    void                 set_active_loop_passes(uint32_t passes);
    uint32_t             active_loop_passes() const noexcept { return active_loop_.passes; }
    uint32_t             max_loop_passes() const noexcept { return max_loop_passes_; }
    void                 set_loop_mixer(float alpha, float beta) noexcept {
        loop_alpha_ = alpha;
        loop_beta_  = beta;
    }
    void                 bind_loop_adapter(const LoopAdapterBinding & binding);
    void                 clear_loop_adapter() noexcept { loop_adapter_ = {}; }

    // Stage 3d: 3-depth EAGLE-3 hidden taps and speculative verify at T=1.
    // Between verify and commit, the node contains tentative KV entries.
    // Commit the guaranteed token and any matching proposals before using it again.
    void                 forward_verify_readonly(NodeId id, const int32_t * tokens, uint32_t n, float * h_logits_out);
    void                 commit_verify(NodeId id, uint32_t k_accept);
    void                 set_eagle_tap_capture(bool enabled);
    const float *        eagle_tap(uint32_t slot) const noexcept { return (slot < 3u) ? d_eagle_taps_[slot] : nullptr; }
    uint32_t             eagle_tap_count() const noexcept { return eagle_tap_count_; }

    // M1: 5-depth DMTP target hidden taps + prefill streaming hook
    void                 set_dmtp_tap_layers(const uint32_t * layers, uint32_t n_taps);
    void                 set_dmtp_prefill_hook(DmtpTapHook hook);
    void                 clear_dmtp_prefill_hook() noexcept { dmtp_hook_ = {}; }
    void                 set_dmtp_tap_capture(bool enabled);
    const float *        dmtp_tap(uint32_t slot) const noexcept { return (slot < dmtp_n_taps_) ? d_dmtp_taps_[slot] : nullptr; }
    uint32_t             dmtp_tap_count() const noexcept { return dmtp_tap_count_; }
    uint32_t             dmtp_n_taps() const noexcept { return dmtp_n_taps_; }
    float *              device_logits_mut() const noexcept { return d_logits_; }
    void                 copy_last_hidden(float * h_dst, uint32_t n) const;
    const float *        last_hidden_device() const noexcept { return d_hidden_; }
    void                 export_post_l63_hidden(float * d_dst, uint32_t n, bool last_already_added) const;
    void                 lookup_embed_to_device(const int32_t * tokens, uint32_t n,
                                                float * d_dst, hipStream_t stream) const;
    void                 run_shared_lm_head_i8(const int32_t * d_a8, const float * d_da, uint32_t n,
                                               float * d_logits_out, hipStream_t stream) const;
    void                 run_shared_lm_head_from_hidden(const float * d_h, const float * d_norm_w, uint32_t n,
                                                        float * d_logits_out, hipStream_t stream) const;
    hipStream_t          compute_stream() const noexcept { return stream_compute_; }

private:
    void require_no_pending_verify(const char * operation) const;
    bool is_nl4_trunk() const noexcept { return cfg_.trunk_format == TrunkFormat::Nl4I8G256; }
    void launch_trunk_linear(const goss::GossTensorView & wv, float * out, int M, int N, int K);
    void launch_trunk_linear_a4(const goss::GossTensorView & wv, float * out, int M, int N, int K);
    void apply_loop_lora(const uint8_t * d_slot, uint32_t pair_idx, float * d_y, uint32_t n);
    void forward_chunk_impl(NodeId id, const int32_t * tokens, uint32_t n,
                            bool compute_logits, bool all_n_logits, float * h_logits_out,
                            bool verify_readonly = false,
                            PrefillA4Mode slab_a4 = PrefillA4Mode::Off);
    void run_gdn_layer(uint32_t il, uint32_t n, uint32_t gdn_slot, uint32_t gdn_space_idx,
                       bool verify_readonly = false, bool use_a4 = false);
    bool run_gqa_layer(uint32_t il, uint32_t gqa_idx, NodeId id, uint32_t n,
                       uint32_t pos_start, const MacroBlockStep & step,
                       const uint8_t * d_w8_slot = nullptr, bool use_a4 = false,
                       bool a4_mallard_q = false);
    void run_ffn_block(uint32_t il, uint32_t n, bool use_a4 = false);

    int32_t find_gdn_slot(NodeId id) const noexcept;
    void    save_gdn_slot_to_host(uint32_t slot);
    void    load_gdn_slot_from_host(uint32_t slot, NodeId id);
    uint32_t ensure_branch_in_slot(NodeId id, uint32_t preferred_slot);
    void    assign_batch_gdn_slots(const BranchVerifyRequest * reqs, uint32_t n_branches,
                                   std::vector<uint32_t> & slots_out);
    uint8_t * gdn_slot_base(uint32_t slot) const noexcept {
        return static_cast<uint8_t *>(d_gdn_arena_) + static_cast<size_t>(slot) * gdn_arena_bytes_;
    }

    bool                  initialized_ = false;
    bool                  force_exact_gemm_w4_ = false;
    bool                  w4_splitk2_17k_      = false; // M0: W4 split-K=2 for K%1024==0 (K=17408/5120)
    bool                  nl4_fast_n1_         = true;  // M0: NL4 dual_n1, qkv_n1 (bit-exact N=1)
    bool                  nl4_splitk_n1_       = false; // opt-in non-associative split-K N=1 (1-2 ULP drift vs N>1 verify)
    HeadMode              head_mode_           = HeadMode::W8_ROW;
    PrefillA4Mode         prefill_a4_          = PrefillA4Mode::Off;
    PrefillPvMode         prefill_pv_mode_     = PrefillPvMode::Auto;
    Nl4GemmMode           nl4_gemm_mode_ = Nl4GemmMode::Swiz;  // default bit-exact swiz 128x64 (de1ab826)
    SpineConfig           cfg_{};
    LoopScheduleSpec      active_loop_{};
    uint32_t              max_loop_passes_ = 1;
    uint32_t              max_kv_spaces_   = 16;
    uint32_t              n_gdn_spaces_    = 48;
    float                 loop_alpha_      = 1.0f;
    float                 loop_beta_       = 0.0f;
    LedgerReport          ledger_report_{};
    MacroBlockPlan        plan_{};
    goss::GossModelWeights weights_{};
    Goss2KvSubstrate      kv_{};
    Goss2MallardWeights   mallard_weights_{};
    Goss2MallardKv        mallard_kv_{};

    static constexpr uint32_t kMaxSdmaRingSlots = 3;
    hipStream_t           stream_compute_   = nullptr;
    hipStream_t           stream_sdma_aux_  = nullptr;
    hipEvent_t            ev_aux_ready_[kMaxSdmaRingSlots]    = {nullptr, nullptr, nullptr};
    hipEvent_t            ev_aux_consumed_[kMaxSdmaRingSlots] = {nullptr, nullptr, nullptr};
    bool                  aux_slot_used_[kMaxSdmaRingSlots]   = {false, false, false};
    uint32_t              sdma_ring_slots_  = 2;
    void *                d_gdn_arena_      = nullptr;
    size_t                gdn_arena_bytes_  = 0;       // per-branch GDN state (149.62 MiB @ 48L, 187.03 @ 60L, 224.44 @ 72L)
    uint32_t              max_parallel_branches_ = 1;
    std::vector<float *>  gdn_conv_state_; // [max_parallel_branches * n_gdn_spaces_]
    std::vector<float *>  gdn_s_state_;    // [max_parallel_branches * n_gdn_spaces_]
    std::vector<NodeId>   slot_nodes_;     // [max_parallel_branches]

    void *                d_sdma_ring_          = nullptr;
    uint64_t              sdma_ring_slot_bytes_ = 0;
    uint64_t *            d_aux_checksums_      = nullptr;
    uint64_t *            h_aux_checksums_      = nullptr;
    uint32_t              aux_checksum_cap_     = 0;
    AuxStreamBinding      aux_{};
    W8GqaBinding          w8_gqa_{};
    LoopAdapterBinding    loop_adapter_{};
    AuxSdmaStats          aux_stats_{};
    void *                d_scratch_            = nullptr;
    size_t                scratch_bytes_        = 0;

    // Scratch views
    float *               d_hidden_       = nullptr;
    int32_t *             d_ahi_          = nullptr;
    int32_t *             d_alo_          = nullptr;
    int32_t *             d_a8_trunk_     = nullptr; // aliases d_ahi_..d_alo_ for native i8 trunk (0 extra VRAM)
    int32_t *             d_a8_tmp_       = nullptr;
    float *               d_da_           = nullptr;
    __half *              d_dag_          = nullptr; // [K/256, ub] group-major FP16 scales for A4_G256
    float *               d_logits_       = nullptr;
    float *               d_splitk_buf_   = nullptr;
    float *               d_block_out_    = nullptr;
    float *               d_loop_entry_   = nullptr; // [ub, d_model] when max_loop_passes_ > 1
    float *               d_lora_z_       = nullptr; // [ub, 256] when max_loop_passes_ > 1
    float *               d_eagle_taps_[3] = {nullptr, nullptr, nullptr}; // [ub, d_model] x 3 (L2, L31, L62)
    uint32_t              eagle_tap_count_ = 0;
    bool                  capture_eagle_taps_ = false;
    static constexpr uint32_t kMaxDmtpTaps = 8u;
    std::array<float *, kMaxDmtpTaps> d_dmtp_taps_{}; // [max_verify_n, d_model] x dmtp_n_taps_
    std::array<uint32_t, kMaxDmtpTaps> dmtp_tap_layers_{6u, 20u, 34u, 48u, 62u, 0u, 0u, 0u};
    uint32_t              dmtp_n_taps_       = 5u;
    uint32_t              dmtp_tap_count_    = 0u;
    bool                  capture_dmtp_taps_ = false;
    DmtpTapHook           dmtp_hook_{};
    void *                d_gdn_tape_      = nullptr;
    size_t                gdn_conv_bytes_  = 0;
    size_t                gdn_layer_stride_ = 0;
    uint32_t              pending_verify_pos_start_ = 0;
    uint32_t              pending_verify_n_         = 0;
    NodeId                pending_verify_node_      = kInvalidNode;
    uint32_t              pending_verify_gdn_slot_  = 0;
    goss::GossGdnTapeLayout gdn_tape_layout_{};

    // Aliased work views
    float *               d_ffn_gate_     = nullptr;
    float *               d_ffn_up_       = nullptr;
    __half *              d_tmp_rot_      = nullptr;
    float *               d_gdn_qkvz_     = nullptr;
    float *               d_gdn_ba_       = nullptr;
    float *               d_gdn_conv_     = nullptr;
    float *               d_gdn_out_      = nullptr;
    void *                d_gdn_chunk_    = nullptr;
    float *               d_gqa_qg_       = nullptr;
    float *               d_gqa_k_        = nullptr;
    float *               d_gqa_v_        = nullptr;
    float *               d_gqa_qrope_    = nullptr;
    float *               d_gqa_out_      = nullptr;

    float *               h_embd_stage_   = nullptr; // pinned [ub, d_model]

    // Active GPU branch tracking + host-side GDN snapshots for inactive CoW branches
    NodeId                                         active_node_ = kInvalidNode;
    std::unordered_map<NodeId, std::vector<uint8_t>> host_gdn_snaps_;
    size_t                                         hip_free_after_init_ = 0;
};

} // namespace goss2
