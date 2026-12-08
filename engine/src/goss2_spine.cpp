// SPDX-License-Identifier: MIT
#include "goss2_spine.hpp"
#include "goss2_kernels.hpp"
#include "goss2_trunk_probe.hpp"

#include "kernels_fused.hpp"
#include "kernels_linear.hpp"
#include "kernels_seq.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

namespace goss2 {

namespace {

inline float fp16_to_fp32_host(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            f = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(float));
    return out;
}

} // namespace

void Goss2Spine::init(const SpineConfig & cfg) {
    release();
    cfg_ = cfg;
    prefill_a4_ = cfg_.prefill_a4;
    prefill_pv_mode_ = cfg_.prefill_pv_mode;
    capture_eagle_taps_ = cfg_.enable_eagle_taps;

    // 1. Sync the ledger loop parameters with LoopScheduleSpec.
    const uint32_t req_passes = std::max(1u, cfg_.loop.passes);
    if (req_passes > 3u) {
        std::fprintf(stderr, "[Goss2Spine] Loop passes=%u exceeds supported ceiling T=3.\n", req_passes);
        std::exit(2);
    }
    cfg_.ledger.loop_passes       = req_passes;
    cfg_.ledger.loop_macro_blocks = (cfg_.loop.end_block_excl > cfg_.loop.start_block)
                                  ? (cfg_.loop.end_block_excl - cfg_.loop.start_block) : 0u;
    cfg_.ledger.loop_per_pass_kv  = cfg_.loop.per_pass_kv;
    // 2. Build Dual-Plane Macro-Block Plan (16 x [3xGDN -> 1xGQA], native T=1..3).
    active_loop_     = cfg_.loop;
    active_loop_.passes = req_passes;
    max_loop_passes_ = req_passes;
    loop_alpha_      = cfg_.loop_mix_alpha;
    loop_beta_       = cfg_.loop_mix_beta;
    plan_            = build_macro_block_plan(cfg_.ledger.geom, active_loop_);
    max_kv_spaces_   = plan_.total_kv_spaces;
    n_gdn_spaces_    = max_kv_spaces_ * 3u;

    const auto & geom = cfg_.ledger.geom;
    const size_t tape_conv_width = (2ull * geom.gdn_k_heads + geom.gdn_v_heads) * geom.gdn_head_dim;
    const bool need_verify_tape  = cfg_.enable_eagle_taps || cfg_.enable_dmtp_taps || cfg_.enable_verify_tape;
    if (need_verify_tape) {
        if (cfg_.ledger.max_verify_n > cfg_.ledger.ub || cfg_.ledger.max_verify_n > 8u ||
            cfg_.ledger.max_verify_n == 0u) {
            std::fprintf(stderr, "[Goss2Spine] verify width must be in 1..8 and fit ub.\n");
            std::exit(2);
        }
        gdn_tape_layout_ = goss::goss_gdn_tape_layout(cfg_.ledger.max_verify_n, geom.gdn_k_heads,
                                                    geom.gdn_v_heads, geom.gdn_head_dim, tape_conv_width);
        cfg_.ledger.verify_workspace_bytes += n_gdn_spaces_ * gdn_tape_layout_.layer_bytes;
        if (cfg_.enable_eagle_taps) {
            cfg_.ledger.verify_workspace_bytes += 3ull * align256(uint64_t(cfg_.ledger.ub) * geom.d_model * sizeof(float));
        }
        if (cfg_.enable_dmtp_taps) {
            cfg_.ledger.verify_workspace_bytes += uint64_t(dmtp_n_taps_)
                                                * align256(uint64_t(cfg_.ledger.max_verify_n) * geom.d_model * sizeof(float));
        }
    }

    // 2b. Verify .goss trunk nibble encoding and exact VRAM weight bytes before ledger / GPU init.
    {
        GossFileProbeInfo info{};
        std::string probe_err;
        const bool probed = probe_goss_file_info(cfg_.model_path, info, &probe_err);
        const DetectedTrunk got  = probed ? info.trunk : DetectedTrunk::Unknown;
        const DetectedTrunk want = (cfg_.trunk_format == TrunkFormat::Nl4I8G256)
                                     ? DetectedTrunk::Nl4I8G256
                                     : DetectedTrunk::SymW4G256;
        if (got != want) {
            std::fprintf(stderr,
                         "[Goss2Spine] FATAL trunk mismatch on '%s': SpineConfig expects %s, "
                         "container nibbles encode %s (nib[8]=%u, nib[15]=%u%s%s). "
                         "Pass --trunk %s or switch --model.\n",
                         cfg_.model_path.c_str(),
                         detected_trunk_name(want),
                         detected_trunk_name(got),
                         info.nib8, info.nib15,
                         probe_err.empty() ? "" : ", err=",
                         probe_err.c_str(),
                         detected_trunk_name(got));
            std::exit(2);
        }
        if (info.vram_weight_bytes > 0ull) {
            cfg_.ledger.geom.trunk_weight_bytes = info.vram_weight_bytes;
        }
        std::printf("[Goss2Spine] Trunk verified: %s (%s, nib[8]=%u, nib[15]=%u, head_tier=%s%s)\n",
                    detected_trunk_name(got), cfg_.model_path.c_str(), info.nib8, info.nib15,
                    goss::tier_name(info.output_tier),
                    (info.output_flags & goss::GOSS_FLAG_H1024_ROTATED) ? "+H1024" : "");
    }

    if (!cfg_.mallard_path.empty()) {
        std::ifstream mf(cfg_.mallard_path, std::ios::binary);
        G2mlHeader mh{};
        if (!mf || !mf.read(reinterpret_cast<char *>(&mh), sizeof(mh)) || !validate_g2ml_header(mh)) {
            std::fprintf(stderr, "[Goss2Spine] Invalid Mallard G2ML header: %s\n", cfg_.mallard_path.c_str());
            std::exit(2);
        }
        if (mh.d_model != geom.d_model || mh.n_heads != geom.n_heads ||
            mh.n_kv_heads != geom.n_kv_heads || mh.head_dim != geom.head_dim ||
            mh.n_gqa_layers != geom.n_gqa_layers()) {
            std::fprintf(stderr, "[Goss2Spine] Mallard G2ML geometry disagrees with ModelGeometry\n");
            std::exit(2);
        }
        uint64_t max_rec = 0ull;
        for (uint32_t i = 0u; i < mh.n_gqa_layers; ++i) {
            max_rec = std::max(max_rec, mallard_mla_record_bytes(mh.mla_kv_ranks[i], mh.n_kv_heads, mh.rope_dim));
        }
        cfg_.ledger.mallard_kv                     = true;
        cfg_.ledger.mallard_kv_bytes_per_token     = mallard_kv_bytes_per_token(
            mh.mla_kv_ranks, mh.n_gqa_layers, mh.n_kv_heads, mh.rope_dim, mh.index_head_dim);
        cfg_.ledger.mallard_max_layer_record_bytes = max_rec;
        cfg_.ledger.mallard_weight_bytes           = mh.file_bytes - mh.payload_offset;
        cfg_.ledger.mallard_workspace_bytes        = Goss2MallardKv::compute_workspace_bytes(
            mh, cfg_.ledger.ctx_len, cfg_.ledger.ub, cfg_.ledger.max_verify_n);
        cfg_.ledger.mallard_topk                   = mh.index_topk;
    }

    ledger_report_ = evaluate_ledger(cfg_.ledger);
    if (!ledger_report_.ok) {
        std::fprintf(stderr, "%s", ledger_report_.format().c_str());
        std::fprintf(stderr, "[Goss2Spine] Startup blocked by 4-Tier ResourceLedger gate.\n");
        std::exit(2);
    }

    // 3. Load read-only .goss trunk weights (zero repacking) and optional .g2ml Mallard weights.
    goss::GossLoadStats lstats{};
    goss::GossLoader::load(cfg_.model_path, weights_, cfg_.verify_sha256, false, &lstats);
    if (!cfg_.mallard_path.empty()) {
        mallard_weights_.load(cfg_.mallard_path, cfg_.verify_sha256);
    }
    if (static_cast<goss::GossTier>(weights_.output.desc.tier) == goss::GossTier::W8_ROW) {
        head_mode_ = HeadMode::W8_ROW;
    } else if ((weights_.output.desc.flags & goss::GOSS_FLAG_H1024_ROTATED) != 0u) {
        head_mode_ = HeadMode::W4_H1024;
    } else {
        head_mode_ = HeadMode::W4_UNROT;
    }

    const auto & h = weights_.header;
    if (h.n_layers != 64u || h.full_attn_interval != 4u) {
        std::fprintf(stderr, "[Goss2Spine] Expected 64L 3:1 hybrid GDN+GQA model (got %uL interval %u)\n",
                     h.n_layers, h.full_attn_interval);
        std::exit(1);
    }

    if (need_verify_tape &&
        (h.d_model != geom.d_model || h.ssm_n_group != geom.gdn_k_heads ||
         h.ssm_dt_rank != geom.gdn_v_heads || h.ssm_d_state != geom.gdn_head_dim)) {
        std::fprintf(stderr, "[Goss2Spine] Model geometry disagrees with verify tape and taps.\n");
        std::exit(2);
    }

    HIP_CHECK(hipStreamCreateWithFlags(&stream_compute_, hipStreamNonBlocking));
    HIP_CHECK(hipStreamCreateWithFlags(&stream_sdma_aux_, hipStreamNonBlocking));
    sdma_ring_slots_ = std::clamp(cfg_.sdma_ring_slots, 2u, kMaxSdmaRingSlots);
    for (uint32_t s = 0; s < kMaxSdmaRingSlots; ++s) {
        HIP_CHECK(hipEventCreateWithFlags(&ev_aux_ready_[s], hipEventDisableTiming));
        HIP_CHECK(hipEventCreateWithFlags(&ev_aux_consumed_[s], hipEventDisableTiming));
        aux_slot_used_[s] = false;
    }

    // 4. Static GDN state arena (n_gdn_spaces_ = 48 @ T=1/shared, 60 @ T=2 per-pass, 72 @ T=3 per-pass).
    max_parallel_branches_  = std::max(1u, cfg_.max_parallel_branches);
    const size_t conv_dim   = (2ull * h.ssm_n_group + h.ssm_dt_rank) * h.ssm_d_state;
    const size_t conv_hist  = (h.ssm_d_conv > 1u) ? (h.ssm_d_conv - 1u) : 3u;
    const size_t per_conv_b = align256(conv_dim * conv_hist * sizeof(float));
    const size_t per_s_b    = align256(size_t(h.ssm_dt_rank) * h.ssm_d_state * h.ssm_d_state * sizeof(float));
    gdn_conv_bytes_         = per_conv_b;
    gdn_layer_stride_       = per_conv_b + per_s_b;
    gdn_arena_bytes_        = static_cast<size_t>(n_gdn_spaces_) * gdn_layer_stride_;
    const size_t total_gdn_b = static_cast<size_t>(max_parallel_branches_) * gdn_arena_bytes_;
    HIP_CHECK(hipMalloc(&d_gdn_arena_, total_gdn_b));
    HIP_CHECK(hipMemset(d_gdn_arena_, 0, total_gdn_b));

    d_gdn_tape_ = nullptr;
    if (need_verify_tape) {
        HIP_CHECK(hipMalloc(&d_gdn_tape_, static_cast<size_t>(n_gdn_spaces_) * gdn_tape_layout_.layer_bytes));
    }

    gdn_conv_state_.assign(static_cast<size_t>(max_parallel_branches_) * n_gdn_spaces_, nullptr);
    gdn_s_state_.assign(static_cast<size_t>(max_parallel_branches_) * n_gdn_spaces_, nullptr);
    slot_nodes_.assign(max_parallel_branches_, kInvalidNode);
    for (uint32_t slot = 0; slot < max_parallel_branches_; ++slot) {
        uint8_t * ptr = gdn_slot_base(slot);
        for (uint32_t gi = 0; gi < n_gdn_spaces_; ++gi) {
            const size_t idx = static_cast<size_t>(slot) * n_gdn_spaces_ + gi;
            gdn_conv_state_[idx] = reinterpret_cast<float *>(ptr); ptr += per_conv_b;
            gdn_s_state_[idx]    = reinterpret_cast<float *>(ptr); ptr += per_s_b;
        }
    }

    // 5. SDMA shadow staging ring (2-slot or 3-slot VRAM ring for Stage 2b/3a/3c streaming).
    sdma_ring_slot_bytes_ = 0;
    if (cfg_.ledger.sdma_ring_bytes > 0ull) {
        sdma_ring_slot_bytes_ = align256(cfg_.ledger.sdma_ring_bytes / static_cast<uint64_t>(sdma_ring_slots_));
        HIP_CHECK(hipMalloc(&d_sdma_ring_, static_cast<uint64_t>(sdma_ring_slots_) * sdma_ring_slot_bytes_));
    }
    aux_checksum_cap_ = std::max<uint32_t>(static_cast<uint32_t>(plan_.steps.size()), 64u);
    HIP_CHECK(hipMalloc(&d_aux_checksums_, static_cast<size_t>(aux_checksum_cap_) * sizeof(uint64_t)));
    HIP_CHECK(hipHostMalloc(&h_aux_checksums_, static_cast<size_t>(aux_checksum_cap_) * sizeof(uint64_t)));
    aux_          = {};
    w8_gqa_       = {};
    loop_adapter_ = {};
    aux_stats_    = {};

    // 6. KV substrate: Mallard MLA+FP8 full-VRAM or Unified Paged-Semantic Q8/Q8 KV.
    if (mallard_active()) {
        mallard_kv_.init(mallard_weights_, cfg_.ledger.ctx_len, cfg_.ledger.ub, cfg_.ledger.max_verify_n);
        if (cfg_.mallard_idx_int8 >= 0) mallard_kv_.set_idx_int8(cfg_.mallard_idx_int8 != 0);
        if (cfg_.mallard_block_topk > 0u) mallard_kv_.set_block_topk(cfg_.mallard_block_topk);
    } else {
        kv_.init(cfg_.ledger.geom,
                 cfg_.ledger.ctx_len, cfg_.ledger.pool_tokens, cfg_.ledger.active_tokens,
                 cfg_.ledger.ub, cfg_.ledger.max_verify_n, cfg_.ledger.sdma_ring_bytes,
                 cfg_.enable_resident_reuse, cfg_.all_pages_parity, cfg_.sparse_prefill_tokens,
                 max_kv_spaces_);
        kv_.set_prefill_flush_mode(cfg_.prefill_flush_mode);
        kv_.set_gpu_prefill_topk(cfg_.gpu_prefill_topk);
    }

    // 7. Static scratch arena sized strictly to cfg_.ledger.ub & max_verify_n.
    const size_t ub       = cfg_.ledger.ub;
    const size_t max_vn   = cfg_.ledger.max_verify_n;
    const size_t d_model  = h.d_model;
    const size_t d_ff     = h.d_ff;
    const size_t v_gdn    = size_t(h.ssm_dt_rank) * h.ssm_d_state;
    const size_t qkvz_dim = conv_dim + v_gdn;
    const size_t max_k    = std::max({d_model, v_gdn, size_t(h.n_heads) * h.head_dim, d_ff});

    const size_t hidden_b  = align256(ub * d_model * sizeof(float));
    const size_t ahi_b     = align256(ub * (max_k / 8u) * sizeof(int32_t));
    const size_t alo_b     = align256(ub * std::max(max_k / 8u, d_model / 4u) * sizeof(int32_t));
    const size_t a8_tmp_b  = align256(ub * (std::max(d_model, size_t(h.n_heads) * h.head_dim) / 4u) * sizeof(int32_t));
    const size_t da_b      = align256(ub * sizeof(float));
    const size_t dag_b     = align256(ub * (max_k / 256u) * sizeof(__half));
    const size_t logits_b  = align256(max_vn * h.vocab_size * sizeof(float));
    const size_t splitk_b  = align256(max_vn * size_t(h.n_heads) * 32u * 258u * sizeof(float));
    const size_t bout_b    = align256(ub * d_model * sizeof(float));
    const size_t loop_e_b  = (max_loop_passes_ > 1u) ? align256(ub * d_model * sizeof(float)) : 0u;
    const size_t lora_z_b  = (max_loop_passes_ > 1u) ? align256(ub * 256u * sizeof(float)) : 0u;
    const size_t tap_one_b = cfg_.enable_eagle_taps ? align256(ub * d_model * sizeof(float)) : 0u;
    const size_t dmtp_one_b = cfg_.enable_dmtp_taps ? align256(max_vn * d_model * sizeof(float)) : 0u;

    const size_t ffn_g_b   = align256(ub * d_ff * sizeof(float));
    const size_t ffn_u_b   = align256(ub * d_ff * sizeof(float));
    const size_t tmp_r_b   = align256(ub * d_ff * sizeof(__half));
    const size_t ffn_w_b   = ffn_g_b + ffn_u_b + tmp_r_b;

    const size_t gdn_q_b   = align256(ub * qkvz_dim * sizeof(float));
    const size_t gdn_ba_b  = align256(ub * 2u * h.ssm_dt_rank * sizeof(float));
    const size_t gdn_c_b   = align256(ub * conv_dim * sizeof(float));
    const size_t gdn_o_b   = align256(ub * v_gdn * sizeof(float));
    const size_t gdn_ch_b  = align256(goss::goss_gdn_chunked_scratch_bytes(
        static_cast<int>(ub), static_cast<int>(h.ssm_n_group),
        static_cast<int>(h.ssm_dt_rank), static_cast<int>(h.ssm_d_state)));
    const size_t gdn_w_b   = gdn_q_b + gdn_ba_b + gdn_c_b + gdn_o_b + gdn_ch_b;

    const size_t gqa_qg_b  = align256(ub * size_t(h.n_heads) * h.head_dim * 2u * sizeof(float));
    const size_t gqa_kv_b  = align256(ub * size_t(h.n_kv_heads) * h.head_dim * sizeof(float));
    const size_t gqa_qr_b  = align256(ub * size_t(h.n_heads) * h.head_dim * sizeof(float));
    const size_t gqa_o_b   = align256(ub * size_t(h.n_heads) * h.head_dim * sizeof(float));
    const size_t gqa_w_b   = gqa_qg_b + 2u * gqa_kv_b + gqa_qr_b + gqa_o_b;

    const size_t work_b = std::max({ffn_w_b, gdn_w_b, gqa_w_b});
    scratch_bytes_ = hidden_b + ahi_b + alo_b + a8_tmp_b + da_b + dag_b + logits_b + splitk_b + bout_b
                   + loop_e_b + lora_z_b + 3u * tap_one_b + size_t(dmtp_n_taps_) * dmtp_one_b + work_b;
    HIP_CHECK(hipMalloc(&d_scratch_, scratch_bytes_));

    uint8_t * sp  = static_cast<uint8_t *>(d_scratch_);
    d_hidden_     = reinterpret_cast<float *>(sp);   sp += hidden_b;
    d_ahi_        = reinterpret_cast<int32_t *>(sp); sp += ahi_b;
    d_alo_        = reinterpret_cast<int32_t *>(sp); sp += alo_b;
    d_a8_trunk_   = d_ahi_; // ahi_b + alo_b == ub * max_k B >= A8[ub, max_k/4] (0 extra VRAM)
    d_a8_tmp_     = reinterpret_cast<int32_t *>(sp); sp += a8_tmp_b;
    d_da_         = reinterpret_cast<float *>(sp);   sp += da_b;
    d_dag_        = reinterpret_cast<__half *>(sp);  sp += dag_b;
    d_logits_     = reinterpret_cast<float *>(sp);   sp += logits_b;
    d_splitk_buf_ = reinterpret_cast<float *>(sp);   sp += splitk_b;
    d_block_out_  = reinterpret_cast<float *>(sp);   sp += bout_b;
    d_loop_entry_ = (loop_e_b > 0u) ? reinterpret_cast<float *>(sp) : nullptr; sp += loop_e_b;
    d_lora_z_     = (lora_z_b > 0u) ? reinterpret_cast<float *>(sp) : nullptr; sp += lora_z_b;
    for (uint32_t t = 0; t < 3u; ++t) {
        d_eagle_taps_[t] = (tap_one_b > 0u) ? reinterpret_cast<float *>(sp) : nullptr;
        sp += tap_one_b;
    }
    eagle_tap_count_ = 0u;
    for (uint32_t t = 0; t < kMaxDmtpTaps; ++t) {
        d_dmtp_taps_[t] = (t < dmtp_n_taps_ && dmtp_one_b > 0u) ? reinterpret_cast<float *>(sp) : nullptr;
        if (t < dmtp_n_taps_) sp += dmtp_one_b;
    }
    dmtp_tap_count_ = 0u;
    uint8_t * wp0 = sp;

    uint8_t * wp  = wp0;
    d_ffn_gate_   = reinterpret_cast<float *>(wp); wp += ffn_g_b;
    d_ffn_up_     = reinterpret_cast<float *>(wp); wp += ffn_u_b;
    d_tmp_rot_    = reinterpret_cast<__half *>(wp);

    wp = wp0;
    d_gdn_qkvz_   = reinterpret_cast<float *>(wp); wp += gdn_q_b;
    d_gdn_ba_     = reinterpret_cast<float *>(wp); wp += gdn_ba_b;
    d_gdn_conv_   = reinterpret_cast<float *>(wp); wp += gdn_c_b;
    d_gdn_out_    = reinterpret_cast<float *>(wp); wp += gdn_o_b;
    d_gdn_chunk_  = wp;

    wp = wp0;
    d_gqa_qg_     = reinterpret_cast<float *>(wp); wp += gqa_qg_b;
    d_gqa_k_      = reinterpret_cast<float *>(wp); wp += gqa_kv_b;
    d_gqa_v_      = reinterpret_cast<float *>(wp); wp += gqa_kv_b;
    d_gqa_qrope_  = reinterpret_cast<float *>(wp); wp += gqa_qr_b;
    d_gqa_out_    = reinterpret_cast<float *>(wp);

    HIP_CHECK(hipHostMalloc(&h_embd_stage_, ub * d_model * sizeof(float)));

    size_t free_b = 0, total_b = 0;
    HIP_CHECK(hipMemGetInfo(&free_b, &total_b));
    hip_free_after_init_ = free_b;
    initialized_ = true;
}

void Goss2Spine::release() noexcept {
    if (!initialized_) return;
    if (stream_sdma_aux_) {
        (void)hipStreamSynchronize(stream_sdma_aux_);
        (void)hipStreamDestroy(stream_sdma_aux_);
        stream_sdma_aux_ = nullptr;
    }
    if (stream_compute_) {
        (void)hipStreamSynchronize(stream_compute_);
        (void)hipStreamDestroy(stream_compute_);
        stream_compute_ = nullptr;
    }
    for (uint32_t s = 0; s < kMaxSdmaRingSlots; ++s) {
        if (ev_aux_ready_[s])    { (void)hipEventDestroy(ev_aux_ready_[s]);    ev_aux_ready_[s] = nullptr; }
        if (ev_aux_consumed_[s]) { (void)hipEventDestroy(ev_aux_consumed_[s]); ev_aux_consumed_[s] = nullptr; }
        aux_slot_used_[s] = false;
    }
    mallard_kv_.release();
    mallard_weights_.release();
    kv_.release();
    if (h_aux_checksums_) { (void)hipHostFree(h_aux_checksums_); h_aux_checksums_ = nullptr; }
    if (d_aux_checksums_) { (void)hipFree(d_aux_checksums_);     d_aux_checksums_ = nullptr; }
    if (h_embd_stage_) { (void)hipHostFree(h_embd_stage_); h_embd_stage_ = nullptr; }
    if (d_scratch_)    { (void)hipFree(d_scratch_);        d_scratch_ = nullptr; }
    if (d_gdn_tape_)   { (void)hipFree(d_gdn_tape_);       d_gdn_tape_ = nullptr; }
    if (d_sdma_ring_)  { (void)hipFree(d_sdma_ring_);      d_sdma_ring_ = nullptr; }
    if (d_gdn_arena_)  { (void)hipFree(d_gdn_arena_);      d_gdn_arena_ = nullptr; }
    weights_.release();
    host_gdn_snaps_.clear();
    slot_nodes_.clear();
    aux_          = {};
    w8_gqa_       = {};
    loop_adapter_ = {};
    aux_stats_    = {};
    sdma_ring_slot_bytes_ = 0;
    sdma_ring_slots_      = 2;
    aux_checksum_cap_     = 0;
    max_parallel_branches_ = 1;
    max_loop_passes_      = 1;
    max_kv_spaces_        = 16;
    n_gdn_spaces_         = 48;
    std::fill(std::begin(d_eagle_taps_), std::end(d_eagle_taps_), nullptr);
    eagle_tap_count_ = 0;
    capture_eagle_taps_ = false;
    pending_verify_node_ = kInvalidNode;
    pending_verify_n_ = 0;
    d_loop_entry_         = nullptr;
    d_lora_z_             = nullptr;
    d_dag_                = nullptr;
    head_mode_            = HeadMode::W8_ROW;
    prefill_a4_           = PrefillA4Mode::Off;
    prefill_pv_mode_      = PrefillPvMode::Auto;
    active_node_ = kInvalidNode;
    initialized_ = false;
}

void Goss2Spine::set_active_loop_passes(uint32_t passes) {
    require_no_pending_verify("set_active_loop_passes");
    if (passes < 1u || passes > max_loop_passes_) {
        std::fprintf(stderr, "[Goss2Spine] set_active_loop_passes(%u) out of range [1..%u]\n",
                     passes, max_loop_passes_);
        std::exit(2);
    }
    active_loop_.passes = passes;
    plan_ = build_macro_block_plan(cfg_.ledger.geom, active_loop_);
}

void Goss2Spine::bind_loop_adapter(const LoopAdapterBinding & binding) {
    if (!binding.enabled || binding.h_base == nullptr || binding.block_bytes == 0u) {
        loop_adapter_ = {};
        return;
    }
    if (d_sdma_ring_ == nullptr || binding.block_bytes > sdma_ring_slot_bytes_) {
        std::fprintf(stderr, "[Goss2Spine] Loop adapter block_bytes=%u exceeds ring slot=%llu\n",
                     binding.block_bytes, static_cast<unsigned long long>(sdma_ring_slot_bytes_));
        std::exit(2);
    }
    if (binding.rank == 0u || binding.rank > 256u) {
        std::fprintf(stderr, "[Goss2Spine] Loop adapter rank=%u must be in [1..256]\n", binding.rank);
        std::exit(2);
    }
    loop_adapter_ = binding;
}

void Goss2Spine::apply_loop_lora(const uint8_t * d_slot, uint32_t pair_idx, float * d_y, uint32_t n) {
    if (d_slot == nullptr || !loop_adapter_.enabled || d_lora_z_ == nullptr) return;
    const int d_model = static_cast<int>(weights_.header.d_model);
    const int rank    = static_cast<int>(loop_adapter_.rank);
    const size_t mat_bytes  = static_cast<size_t>(rank) * static_cast<size_t>(d_model) * sizeof(__half);
    const size_t pair_bytes = 2u * mat_bytes;
    const uint8_t * base    = d_slot + static_cast<size_t>(pair_idx) * pair_bytes;
    const __half * d_A = reinterpret_cast<const __half *>(base);
    const __half * d_B = reinterpret_cast<const __half *>(base + mat_bytes);
    goss2_launch_lora_down_fp16(d_y, d_A, d_lora_z_, static_cast<int>(n), rank, d_model, stream_compute_);
    goss2_launch_lora_up_add_fp16(d_lora_z_, d_B, d_y, loop_adapter_.scale, static_cast<int>(n), d_model, rank, stream_compute_);
}

void Goss2Spine::bind_w8_gqa(const W8GqaBinding & binding) {
    if (binding.mode == W8GqaMode::Disabled || binding.h_base == nullptr) {
        w8_gqa_ = {};
        return;
    }
    W8GqaBinding eff = binding;
    if (mallard_active() && (eff.mode == W8GqaMode::KvOnly || eff.mode == W8GqaMode::KvAndOut)) {
        std::fprintf(stderr,
                     "[Goss2Spine] Mallard mode replaces dense attn_k/v; clamping W8GqaMode::%s -> OutOnly\n",
                     w8_gqa_mode_name(eff.mode));
        eff.mode = W8GqaMode::OutOnly;
    }
    uint64_t need_bytes = 0;
    if (eff.mode == W8GqaMode::KvOnly)        need_bytes = eff.off_o_w;
    else if (eff.mode == W8GqaMode::OutOnly)  need_bytes = eff.block_bytes - eff.off_o_w;
    else if (eff.mode == W8GqaMode::KvAndOut) need_bytes = eff.block_bytes;
    if (d_sdma_ring_ == nullptr || need_bytes > sdma_ring_slot_bytes_) {
        std::fprintf(stderr,
                     "[Goss2Spine] W8 GQA payload %llu B exceeds ring slot %llu B\n",
                     static_cast<unsigned long long>(need_bytes),
                     static_cast<unsigned long long>(sdma_ring_slot_bytes_));
        std::exit(2);
    }
    w8_gqa_ = eff;
}

void Goss2Spine::bind_aux_stream(const AuxStreamBinding & binding) {
    if (binding.host_ptrs == nullptr || binding.bytes_per_block == 0ull) {
        aux_ = {};
        return;
    }
    if (d_sdma_ring_ == nullptr || binding.bytes_per_block > sdma_ring_slot_bytes_) {
        std::fprintf(stderr,
                     "[Goss2Spine] Aux payload %llu B exceeds double-buffered ring slot %llu B\n",
                     static_cast<unsigned long long>(binding.bytes_per_block),
                     static_cast<unsigned long long>(sdma_ring_slot_bytes_));
        std::exit(2);
    }
    if (binding.n_blocks < plan_.steps.size()) {
        std::fprintf(stderr,
                     "[Goss2Spine] Aux binding n_blocks=%u < plan steps=%zu\n",
                     binding.n_blocks, plan_.steps.size());
        std::exit(2);
    }
    if ((binding.bytes_per_block % sizeof(uint64_t)) != 0ull) {
        std::fprintf(stderr,
                     "[Goss2Spine] Aux bytes_per_block (%llu) must be 8-byte aligned\n",
                     static_cast<unsigned long long>(binding.bytes_per_block));
        std::exit(2);
    }
    aux_ = binding;
}

int32_t Goss2Spine::find_gdn_slot(NodeId id) const noexcept {
    if (id == kInvalidNode) return -1;
    for (uint32_t s = 0; s < slot_nodes_.size(); ++s) {
        if (slot_nodes_[s] == id) return static_cast<int32_t>(s);
    }
    return -1;
}

void Goss2Spine::save_gdn_slot_to_host(uint32_t slot) {
    if (slot >= slot_nodes_.size() || slot_nodes_[slot] == kInvalidNode) return;
    auto & buf = host_gdn_snaps_[slot_nodes_[slot]];
    buf.resize(gdn_arena_bytes_);
    HIP_CHECK(hipMemcpyAsync(buf.data(), gdn_slot_base(slot), gdn_arena_bytes_,
                             hipMemcpyDeviceToHost, stream_compute_));
    HIP_CHECK(hipStreamSynchronize(stream_compute_));
}

void Goss2Spine::load_gdn_slot_from_host(uint32_t slot, NodeId id) {
    auto it = host_gdn_snaps_.find(id);
    if (it == host_gdn_snaps_.end() || it->second.empty()) {
        HIP_CHECK(hipMemsetAsync(gdn_slot_base(slot), 0, gdn_arena_bytes_, stream_compute_));
    } else {
        HIP_CHECK(hipMemcpyAsync(gdn_slot_base(slot), it->second.data(), gdn_arena_bytes_,
                                 hipMemcpyHostToDevice, stream_compute_));
    }
    HIP_CHECK(hipStreamSynchronize(stream_compute_));
    slot_nodes_[slot] = id;
}

uint32_t Goss2Spine::ensure_branch_in_slot(NodeId id, uint32_t preferred_slot) {
    const int32_t cur = find_gdn_slot(id);
    if (cur >= 0) return static_cast<uint32_t>(cur);
    if (slot_nodes_[preferred_slot] != kInvalidNode) {
        save_gdn_slot_to_host(preferred_slot);
    }
    load_gdn_slot_from_host(preferred_slot, id);
    return preferred_slot;
}

void Goss2Spine::assign_batch_gdn_slots(const BranchVerifyRequest * reqs, uint32_t n_branches,
                                        std::vector<uint32_t> & slots_out) {
    slots_out.assign(n_branches, 0u);
    std::vector<uint8_t> in_use(max_parallel_branches_, 0);

    // Pass 1: Keep any branch already resident in a GPU GDN slot (0 bytes copied!).
    for (uint32_t b = 0; b < n_branches; ++b) {
        const int32_t cur = find_gdn_slot(reqs[b].id);
        if (cur >= 0) {
            slots_out[b] = static_cast<uint32_t>(cur);
            in_use[static_cast<size_t>(cur)] = 1;
        }
    }
    // Pass 2: Place remaining branches into free/evictable slots.
    for (uint32_t b = 0; b < n_branches; ++b) {
        if (find_gdn_slot(reqs[b].id) >= 0) continue;
        uint32_t pick = 0;
        while (pick < max_parallel_branches_ && in_use[pick]) ++pick;
        if (pick >= max_parallel_branches_) {
            std::fprintf(stderr, "[Goss2Spine] Insufficient GDN slots for n_branches=%u (max=%u)\n",
                         n_branches, max_parallel_branches_);
            std::exit(2);
        }
        if (slot_nodes_[pick] != kInvalidNode) {
            save_gdn_slot_to_host(pick);
        }
        load_gdn_slot_from_host(pick, reqs[b].id);
        slots_out[b] = pick;
        in_use[pick] = 1;
    }
}

NodeId Goss2Spine::create_root() {
    require_no_pending_verify("create_root");
    if (slot_nodes_[0] != kInvalidNode) save_gdn_slot_to_host(0);
    const NodeId id = mallard_active() ? mallard_kv_.create_root() : kv_.create_root();
    HIP_CHECK(hipMemsetAsync(gdn_slot_base(0), 0, gdn_arena_bytes_, stream_compute_));
    HIP_CHECK(hipStreamSynchronize(stream_compute_));
    slot_nodes_[0] = id;
    active_node_   = id;
    return id;
}

NodeId Goss2Spine::fork(NodeId src) {
    require_no_pending_verify("fork");
    // Ensure `src` has an up-to-date host GDN snapshot, then share its CoW KV page table (0 KV bytes copied!).
    const int32_t cur = find_gdn_slot(src);
    if (cur >= 0) {
        save_gdn_slot_to_host(static_cast<uint32_t>(cur));
    }
    const NodeId dst = mallard_active() ? mallard_kv_.fork(src) : kv_.fork(src);
    if (dst == kInvalidNode) return kInvalidNode;
    auto it = host_gdn_snaps_.find(src);
    if (it != host_gdn_snaps_.end()) {
        host_gdn_snaps_[dst] = it->second;
    }
    return dst;
}

void Goss2Spine::activate(NodeId id) {
    require_no_pending_verify("activate");
    ensure_branch_in_slot(id, 0u);
    if (!mallard_active()) {
        kv_.sync_branch_meankeys(id, stream_compute_);
    }
    active_node_ = id;
}

void Goss2Spine::snapshot_gdn(NodeId id, std::vector<uint8_t> & dst_gdn) {
    require_no_pending_verify("snapshot_gdn");
    const int32_t cur = find_gdn_slot(id);
    if (cur >= 0) {
        dst_gdn.resize(gdn_arena_bytes_);
        HIP_CHECK(hipMemcpyAsync(dst_gdn.data(), gdn_slot_base(static_cast<uint32_t>(cur)), gdn_arena_bytes_,
                                 hipMemcpyDeviceToHost, stream_compute_));
        HIP_CHECK(hipStreamSynchronize(stream_compute_));
    } else {
        dst_gdn = host_gdn_snaps_[id];
    }
}

void Goss2Spine::rollback(NodeId id, uint32_t target_pos, const std::vector<uint8_t> & saved_gdn) {
    require_no_pending_verify("rollback");
    if (mallard_active()) {
        mallard_kv_.rollback(id, target_pos);
    } else {
        kv_.rollback(id, target_pos, /*snap=*/0u);
    }
    host_gdn_snaps_[id] = saved_gdn;
    const int32_t cur = find_gdn_slot(id);
    if (cur >= 0) {
        load_gdn_slot_from_host(static_cast<uint32_t>(cur), id);
        if (!mallard_active()) {
            kv_.sync_branch_meankeys(id, stream_compute_);
        }
    }
}

void Goss2Spine::release_node(NodeId id) {
    require_no_pending_verify("release_node");
    const int32_t cur = find_gdn_slot(id);
    if (cur >= 0) slot_nodes_[static_cast<size_t>(cur)] = kInvalidNode;
    if (active_node_ == id) active_node_ = kInvalidNode;
    host_gdn_snaps_.erase(id);
    if (mallard_active()) {
        mallard_kv_.release_node(id);
    } else {
        kv_.release_node(id);
    }
}

void Goss2Spine::launch_trunk_linear(const goss::GossTensorView & wv, float * out, int M, int N, int K) {
    if (is_nl4_trunk()) {
        if (force_exact_gemm_w4_) {
            goss2_launch_linear_nl4_i8_g256_exact_gemm(
                static_cast<const uint32_t *>(wv.data), static_cast<const __half *>(wv.scale),
                d_a8_trunk_, d_da_, out, M, N, K, stream_compute_);
        } else if (nl4_fast_n1_ && N == 1) {
            if (nl4_splitk_n1_ && M <= 256) {
                goss2_launch_linear_nl4_i8_g256_n1_smallm(
                    static_cast<const uint32_t *>(wv.data), static_cast<const __half *>(wv.scale),
                    d_a8_trunk_, d_da_, out, M, K, stream_compute_);
            } else if (nl4_splitk_n1_ && (K % 1024) == 0) {
                goss2_launch_linear_nl4_i8_g256_n1_splitk2(
                    static_cast<const uint32_t *>(wv.data), static_cast<const __half *>(wv.scale),
                    d_a8_trunk_, d_da_, out, M, K, stream_compute_);
            } else {
                goss2_launch_linear_nl4_i8_g256_n1(
                    static_cast<const uint32_t *>(wv.data), static_cast<const __half *>(wv.scale),
                    d_a8_trunk_, d_da_, out, M, K, stream_compute_);
            }
        } else if (nl4_gemm_mode_ == Nl4GemmMode::U4 && N >= 64 && (M % 128) == 0 && (N % 64) == 0) {
            goss2_launch_linear_nl4_i8_g256_128x64(
                static_cast<const uint32_t *>(wv.data), static_cast<const __half *>(wv.scale),
                d_a8_trunk_, d_da_, out, M, N, K, stream_compute_);
        } else if (nl4_gemm_mode_ == Nl4GemmMode::T128x32 && N >= 32 && (M % 128) == 0 && (N % 32) == 0) {
            goss2_launch_linear_nl4_i8_g256_128x32_swiz(
                static_cast<const uint32_t *>(wv.data), static_cast<const __half *>(wv.scale),
                d_a8_trunk_, d_da_, out, M, N, K, stream_compute_);
        } else if (nl4_gemm_mode_ == Nl4GemmMode::U2 && N >= 64 && (M % 128) == 0 && (N % 64) == 0) {
            goss2_launch_linear_nl4_i8_g256_128x64_u2(
                static_cast<const uint32_t *>(wv.data), static_cast<const __half *>(wv.scale),
                d_a8_trunk_, d_da_, out, M, N, K, stream_compute_);
        } else {
            goss2_launch_linear_nl4_i8_g256(
                static_cast<const uint32_t *>(wv.data), static_cast<const __half *>(wv.scale),
                d_a8_trunk_, d_da_, out, M, N, K, stream_compute_);
        }
    } else if (force_exact_gemm_w4_) {
        goss2_launch_linear_w4_g256_exact_gemm(
            static_cast<const int32_t *>(wv.data), static_cast<const __half *>(wv.scale),
            d_ahi_, d_alo_, d_da_, out, M, N, K, stream_compute_);
    } else if (w4_splitk2_17k_ && N == 1 && M > 256 && (K % 1024) == 0 && (K % 2048) != 0) {
        goss2_launch_linear_w4_g256_n1_splitk2(
            static_cast<const int32_t *>(wv.data), static_cast<const __half *>(wv.scale),
            d_ahi_, d_alo_, d_da_, out, M, K, stream_compute_);
    } else {
        goss2_launch_linear_w4_g256(
            static_cast<const int32_t *>(wv.data), static_cast<const __half *>(wv.scale),
            d_ahi_, d_alo_, d_da_, out, M, N, K, stream_compute_);
    }
}

void Goss2Spine::launch_trunk_linear_a4(const goss::GossTensorView & wv, float * out, int M, int N, int K) {
    if (is_nl4_trunk()) {
        goss2_launch_linear_nl4a4_g256(
            static_cast<const uint32_t *>(wv.data), static_cast<const __half *>(wv.scale),
            d_ahi_, d_dag_, out, M, N, K, stream_compute_);
    } else {
        goss2_launch_linear_w4a4_g256(
            static_cast<const int32_t *>(wv.data), static_cast<const __half *>(wv.scale),
            d_ahi_, d_dag_, out, M, N, K, stream_compute_);
    }
}

void Goss2Spine::run_gdn_layer(uint32_t il, uint32_t n, uint32_t gdn_slot, uint32_t gdn_space_idx,
                               bool verify_readonly, bool use_a4) {
    const auto & h  = weights_.header;
    const auto & lw = weights_.layers[il];
    const int d_model   = static_cast<int>(h.d_model);
    const int n_k       = static_cast<int>(h.ssm_n_group);
    const int n_v       = static_cast<int>(h.ssm_dt_rank);
    const int gdn_hd    = static_cast<int>(h.ssm_d_state);
    const int conv_dim  = 2 * n_k * gdn_hd + n_v * gdn_hd;
    const int v_dim     = n_v * gdn_hd;
    const int qkvz_dim  = conv_dim + v_dim;
    const int ni        = static_cast<int>(n);
    const size_t sidx   = static_cast<size_t>(gdn_slot) * n_gdn_spaces_ + gdn_space_idx;

    if (use_a4) {
        launch_trunk_linear_a4(lw.attn_qkv_gate,  d_gdn_qkvz_, qkvz_dim, ni, d_model);
        launch_trunk_linear_a4(lw.ssm_beta_alpha, d_gdn_ba_,   2 * n_v,  ni, d_model);
    } else {
        launch_trunk_linear(lw.attn_qkv_gate,  d_gdn_qkvz_, qkvz_dim, ni, d_model);
        launch_trunk_linear(lw.ssm_beta_alpha, d_gdn_ba_,   2 * n_v,  ni, d_model);
    }
    if (verify_readonly && d_gdn_tape_ != nullptr) {
        uint8_t * tbase = static_cast<uint8_t *>(d_gdn_tape_)
                        + static_cast<size_t>(gdn_space_idx) * gdn_tape_layout_.layer_bytes;
        goss::goss_launch_gdn_conv1d_silu_readonly(
            d_gdn_qkvz_, static_cast<const float *>(lw.ssm_conv1d.data),
            gdn_conv_state_[sidx], d_gdn_conv_,
            reinterpret_cast<float *>(tbase + gdn_tape_layout_.conv_in_off),
            ni, conv_dim, qkvz_dim, stream_compute_);
        goss::goss_launch_gdn_verify_readonly(
            d_gdn_conv_, d_gdn_ba_,
            static_cast<const float *>(lw.ssm_dt_bias.data),
            static_cast<const float *>(lw.ssm_a.data),
            gdn_s_state_[sidx], d_gdn_out_,
            reinterpret_cast<float *>(tbase + gdn_tape_layout_.k_norm_off),
            reinterpret_cast<float *>(tbase + gdn_tape_layout_.v_off),
            reinterpret_cast<float *>(tbase + gdn_tape_layout_.beta_off),
            reinterpret_cast<float *>(tbase + gdn_tape_layout_.g_off),
            ni, n_k, n_v, gdn_hd, conv_dim, stream_compute_);
    } else {
        goss::goss_launch_gdn_conv1d_silu(
            d_gdn_qkvz_, static_cast<const float *>(lw.ssm_conv1d.data),
            gdn_conv_state_[sidx], d_gdn_conv_, ni, conv_dim, qkvz_dim, stream_compute_);
        goss::goss_launch_gdn_recurrent(
            d_gdn_conv_, d_gdn_ba_,
            static_cast<const float *>(lw.ssm_dt_bias.data),
            static_cast<const float *>(lw.ssm_a.data),
            gdn_s_state_[sidx], d_gdn_out_,
            ni, n_k, n_v, gdn_hd, conv_dim, stream_compute_,
            (n > cfg_.ledger.max_verify_n) ? d_gdn_chunk_ : nullptr);
    }
    if (use_a4) {
        goss2_launch_postgate_gdn_h1024_a4_g256(
            d_gdn_out_, d_gdn_qkvz_, static_cast<const float *>(lw.ssm_norm.data),
            d_ahi_, d_dag_, ni, qkvz_dim, conv_dim, h.h_seed, stream_compute_);
        launch_trunk_linear_a4(lw.ssm_out, d_block_out_, d_model, ni, v_dim);
        return;
    }
    if (is_nl4_trunk()) {
        goss2_launch_postgate_gdn_h1024_i8(
            d_gdn_out_, d_gdn_qkvz_, static_cast<const float *>(lw.ssm_norm.data),
            d_a8_trunk_, d_da_, ni, qkvz_dim, conv_dim, h.h_seed, stream_compute_);
    } else {
        goss::goss_launch_postgate_gdn_h1024_a8_split(
            d_gdn_out_, d_gdn_qkvz_, static_cast<const float *>(lw.ssm_norm.data),
            d_ahi_, d_alo_, d_da_, ni, qkvz_dim, conv_dim, h.h_seed, stream_compute_);
    }
    launch_trunk_linear(lw.ssm_out, d_block_out_, d_model, ni, v_dim);
}

bool Goss2Spine::run_gqa_layer(uint32_t il, uint32_t gqa_idx, NodeId id, uint32_t n,
                               uint32_t pos_start, const MacroBlockStep & step,
                               const uint8_t * d_w8_slot, bool use_a4,
                               bool a4_mallard_q) {
    const auto & h  = weights_.header;
    const auto & lw = weights_.layers[il];
    const int d_model = static_cast<int>(h.d_model);
    const int n_heads = static_cast<int>(h.n_heads);
    const int n_kv    = static_cast<int>(h.n_kv_heads);
    const int hd      = static_cast<int>(h.head_dim);
    const int q_dim   = n_heads * hd;
    const int kv_dim  = n_kv * hd;
    const int ni      = static_cast<int>(n);

    const bool use_w8_kv = (!mallard_active() && d_w8_slot != nullptr
                            && (w8_gqa_.mode == W8GqaMode::KvOnly || w8_gqa_.mode == W8GqaMode::KvAndOut));
    const bool use_w8_o  = (d_w8_slot != nullptr
                            && (w8_gqa_.mode == W8GqaMode::OutOnly || w8_gqa_.mode == W8GqaMode::KvAndOut));

    bool synced_compute = false;
    if (mallard_active()) {
        bool a8_pre_unpacked = false;
        if (a4_mallard_q && !is_nl4_trunk()) {
            goss2_launch_unpack_a8split_to_i8(d_ahi_, d_alo_, d_a8_tmp_, ni, d_model, stream_compute_);
            goss2_launch_rmsnorm_h1024_a4_g256(
                d_hidden_, static_cast<const float *>(lw.attn_norm.data),
                d_ahi_, d_dag_, ni, d_model, h.h_seed, stream_compute_);
            launch_trunk_linear_a4(lw.attn_q, d_gqa_qg_, 2 * q_dim, ni, d_model);
            a8_pre_unpacked = true;
        } else if (use_a4) {
            launch_trunk_linear_a4(lw.attn_q, d_gqa_qg_, 2 * q_dim, ni, d_model);
        } else {
            launch_trunk_linear(lw.attn_q, d_gqa_qg_, 2 * q_dim, ni, d_model);
        }
        goss::goss_launch_gqa_q_norm_rope(
            d_gqa_qg_, static_cast<const float *>(lw.attn_q_norm.data),
            d_gqa_qrope_, ni, n_heads, hd, static_cast<int>(pos_start), stream_compute_, nullptr);
        mallard_kv_.store_and_attend(
            gqa_idx, id, d_gqa_qrope_, static_cast<const float *>(lw.attn_k_norm.data),
            &lw.attn_k, d_ahi_, d_alo_, d_a8_trunk_, d_a8_tmp_, d_da_,
            d_gqa_out_, n, pos_start, is_nl4_trunk(), force_exact_gemm_w4_, stream_compute_,
            a8_pre_unpacked);
    } else {
        if (use_a4) {
            launch_trunk_linear_a4(lw.attn_q, d_gqa_qg_, 2 * q_dim, ni, d_model);
            launch_trunk_linear_a4(lw.attn_k, d_gqa_k_,  kv_dim,    ni, d_model);
            launch_trunk_linear_a4(lw.attn_v, d_gqa_v_,  kv_dim,    ni, d_model);
        } else if (use_w8_kv) {
            launch_trunk_linear(lw.attn_q, d_gqa_qg_, 2 * q_dim, ni, d_model);
            const int32_t * a8_in = d_a8_trunk_;
            if (!is_nl4_trunk()) {
                goss2_launch_unpack_a8split_to_i8(d_ahi_, d_alo_, d_a8_tmp_, ni, d_model, stream_compute_);
                a8_in = d_a8_tmp_;
            }
            goss2_launch_linear_w8_row(
                reinterpret_cast<const int32_t *>(d_w8_slot + w8_gqa_.off_k_w),
                reinterpret_cast<const float *>(d_w8_slot + w8_gqa_.off_k_d),
                a8_in, d_da_, d_gqa_k_, kv_dim, ni, d_model, stream_compute_);
            goss2_launch_linear_w8_row(
                reinterpret_cast<const int32_t *>(d_w8_slot + w8_gqa_.off_v_w),
                reinterpret_cast<const float *>(d_w8_slot + w8_gqa_.off_v_d),
                a8_in, d_da_, d_gqa_v_, kv_dim, ni, d_model, stream_compute_);
        } else if (is_nl4_trunk()) {
            if (!force_exact_gemm_w4_ && nl4_fast_n1_ && n == 1u) {
                goss2_launch_linear_nl4_i8_g256_qkv_n1(
                    static_cast<const uint32_t *>(lw.attn_q.data), static_cast<const __half *>(lw.attn_q.scale), d_gqa_qg_, 2 * q_dim,
                    static_cast<const uint32_t *>(lw.attn_k.data), static_cast<const __half *>(lw.attn_k.scale), d_gqa_k_, kv_dim,
                    static_cast<const uint32_t *>(lw.attn_v.data), static_cast<const __half *>(lw.attn_v.scale), d_gqa_v_, kv_dim,
                    d_a8_trunk_, d_da_, d_model, stream_compute_);
            } else {
                launch_trunk_linear(lw.attn_q, d_gqa_qg_, 2 * q_dim, ni, d_model);
                launch_trunk_linear(lw.attn_k, d_gqa_k_,  kv_dim,    ni, d_model);
                launch_trunk_linear(lw.attn_v, d_gqa_v_,  kv_dim,    ni, d_model);
            }
        } else if (!force_exact_gemm_w4_ && n == 1u) {
            goss::goss_launch_linear_w4_g256_qkv_n1(
                static_cast<const int32_t *>(lw.attn_q.data), static_cast<const __half *>(lw.attn_q.scale), d_gqa_qg_, 2 * q_dim,
                static_cast<const int32_t *>(lw.attn_k.data), static_cast<const __half *>(lw.attn_k.scale), d_gqa_k_, kv_dim,
                static_cast<const int32_t *>(lw.attn_v.data), static_cast<const __half *>(lw.attn_v.scale), d_gqa_v_, kv_dim,
                d_ahi_, d_alo_, d_da_, d_model, stream_compute_);
        } else if (!force_exact_gemm_w4_ && n <= cfg_.ledger.max_verify_n) {
            goss::goss_launch_linear_w4_g256_qkv_smalln(
                static_cast<const int32_t *>(lw.attn_q.data), static_cast<const __half *>(lw.attn_q.scale), d_gqa_qg_, 2 * q_dim,
                static_cast<const int32_t *>(lw.attn_k.data), static_cast<const __half *>(lw.attn_k.scale), d_gqa_k_, kv_dim,
                static_cast<const int32_t *>(lw.attn_v.data), static_cast<const __half *>(lw.attn_v.scale), d_gqa_v_, kv_dim,
                d_ahi_, d_alo_, d_da_, ni, d_model, stream_compute_);
        } else {
            launch_trunk_linear(lw.attn_q, d_gqa_qg_, 2 * q_dim, ni, d_model);
            launch_trunk_linear(lw.attn_k, d_gqa_k_,  kv_dim,    ni, d_model);
            launch_trunk_linear(lw.attn_v, d_gqa_v_,  kv_dim,    ni, d_model);
        }

        goss::goss_launch_gqa_q_norm_rope(
            d_gqa_qg_, static_cast<const float *>(lw.attn_q_norm.data),
            d_gqa_qrope_, ni, n_heads, hd, static_cast<int>(pos_start), stream_compute_, nullptr);

        const bool use_f16_pv = (prefill_pv_mode_ == PrefillPvMode::F16Pscale) ? true
                              : (prefill_pv_mode_ == PrefillPvMode::Fp32Opt)   ? false
                              : use_a4;
        synced_compute = kv_.store_and_attend(
            gqa_idx, id, d_gqa_qrope_, d_gqa_k_, d_gqa_v_,
            static_cast<const float *>(lw.attn_k_norm.data),
            d_gqa_out_, d_splitk_buf_, n, pos_start, step, stream_compute_, use_f16_pv);
    }

    if (use_a4) {
        goss2_launch_postgate_gqa_h1024_a4_g256(
            d_gqa_out_, d_gqa_qg_, d_ahi_, d_dag_,
            ni, 2 * q_dim, hd, h.h_seed, stream_compute_);
        launch_trunk_linear_a4(lw.attn_output, d_block_out_, d_model, ni, q_dim);
        return synced_compute;
    }

    if (is_nl4_trunk()) {
        goss2_launch_postgate_gqa_h1024_i8(
            d_gqa_out_, d_gqa_qg_, d_a8_trunk_, d_da_,
            ni, 2 * q_dim, hd, h.h_seed, stream_compute_);
    } else {
        goss::goss_launch_postgate_gqa_h1024_a8_split(
            d_gqa_out_, d_gqa_qg_, d_ahi_, d_alo_, d_da_,
            ni, 2 * q_dim, hd, h.h_seed, stream_compute_);
    }
    if (use_w8_o) {
        const int32_t * a8_in = d_a8_trunk_;
        if (!is_nl4_trunk()) {
            goss2_launch_unpack_a8split_to_i8(d_ahi_, d_alo_, d_a8_tmp_, ni, q_dim, stream_compute_);
            a8_in = d_a8_tmp_;
        }
        const uint32_t o_w_off = (w8_gqa_.mode == W8GqaMode::OutOnly) ? 0u : w8_gqa_.off_o_w;
        const uint32_t o_d_off = o_w_off + (w8_gqa_.off_o_d - w8_gqa_.off_o_w);
        goss2_launch_linear_w8_row(
            reinterpret_cast<const int32_t *>(d_w8_slot + o_w_off),
            reinterpret_cast<const float *>(d_w8_slot + o_d_off),
            a8_in, d_da_, d_block_out_, d_model, ni, q_dim, stream_compute_);
    } else {
        launch_trunk_linear(lw.attn_output, d_block_out_, d_model, ni, q_dim);
    }
    return synced_compute;
}

void Goss2Spine::run_ffn_block(uint32_t il, uint32_t n, bool use_a4) {
    const auto & h  = weights_.header;
    const auto & lw = weights_.layers[il];
    const int d_model = static_cast<int>(h.d_model);
    const int d_ff    = static_cast<int>(h.d_ff);
    const int ni      = static_cast<int>(n);

    if (use_a4) {
        goss2_launch_add_rmsnorm_h1024_a4_g256(
            d_hidden_, d_block_out_, static_cast<const float *>(lw.post_attention_norm.data),
            d_ahi_, d_dag_, ni, d_model, h.h_seed, stream_compute_);
        launch_trunk_linear_a4(lw.ffn_gate, d_ffn_gate_, d_ff, ni, d_model);
        launch_trunk_linear_a4(lw.ffn_up,   d_ffn_up_,   d_ff, ni, d_model);
        goss2_launch_swiglu_h1024_a4_g256(
            d_ffn_gate_, d_ffn_up_, d_ahi_, d_dag_, ni, d_ff, h.h_seed, stream_compute_);
        launch_trunk_linear_a4(lw.ffn_down, d_block_out_, d_model, ni, d_ff);
        return;
    }

    if (is_nl4_trunk()) {
        goss2_launch_add_rmsnorm_h1024_i8(
            d_hidden_, d_block_out_, static_cast<const float *>(lw.post_attention_norm.data),
            d_a8_trunk_, d_da_, ni, d_model, h.h_seed, stream_compute_);
        if (!force_exact_gemm_w4_ && nl4_fast_n1_ && n == 1u) {
            goss2_launch_linear_nl4_i8_g256_dual_n1(
                static_cast<const uint32_t *>(lw.ffn_gate.data), static_cast<const __half *>(lw.ffn_gate.scale), d_ffn_gate_,
                static_cast<const uint32_t *>(lw.ffn_up.data),   static_cast<const __half *>(lw.ffn_up.scale),   d_ffn_up_,
                d_a8_trunk_, d_da_, d_ff, d_model, stream_compute_);
        } else {
            launch_trunk_linear(lw.ffn_gate, d_ffn_gate_, d_ff, ni, d_model);
            launch_trunk_linear(lw.ffn_up,   d_ffn_up_,   d_ff, ni, d_model);
        }
        goss2_launch_swiglu_h1024_i8(
            d_ffn_gate_, d_ffn_up_, d_a8_trunk_, d_da_, d_tmp_rot_, ni, d_ff, h.h_seed, stream_compute_);
        launch_trunk_linear(lw.ffn_down, d_block_out_, d_model, ni, d_ff);
        return;
    }

    goss::goss_launch_add_rmsnorm_h1024_a8_split(
        d_hidden_, d_block_out_, static_cast<const float *>(lw.post_attention_norm.data),
        d_ahi_, d_alo_, d_da_, ni, d_model, h.h_seed, stream_compute_);

    if (!force_exact_gemm_w4_ && n == 1u) {
        goss::goss_launch_linear_w4_g256_dual_n1(
            static_cast<const int32_t *>(lw.ffn_gate.data), static_cast<const __half *>(lw.ffn_gate.scale), d_ffn_gate_,
            static_cast<const int32_t *>(lw.ffn_up.data),   static_cast<const __half *>(lw.ffn_up.scale),   d_ffn_up_,
            d_ahi_, d_alo_, d_da_, d_ff, d_model, stream_compute_);
    } else if (!force_exact_gemm_w4_ && n <= cfg_.ledger.max_verify_n) {
        goss::goss_launch_linear_w4_g256_dual_smalln(
            static_cast<const int32_t *>(lw.ffn_gate.data), static_cast<const __half *>(lw.ffn_gate.scale), d_ffn_gate_,
            static_cast<const int32_t *>(lw.ffn_up.data),   static_cast<const __half *>(lw.ffn_up.scale),   d_ffn_up_,
            d_ahi_, d_alo_, d_da_, d_ff, ni, d_model, stream_compute_);
    } else {
        launch_trunk_linear(lw.ffn_gate, d_ffn_gate_, d_ff, ni, d_model);
        launch_trunk_linear(lw.ffn_up,   d_ffn_up_,   d_ff, ni, d_model);
    }

    goss::goss_launch_swiglu_h1024_a8_split(
        d_ffn_gate_, d_ffn_up_, d_ahi_, d_alo_, d_da_, d_tmp_rot_, ni, d_ff, h.h_seed, stream_compute_);
    launch_trunk_linear(lw.ffn_down, d_block_out_, d_model, ni, d_ff);
}

void Goss2Spine::forward_chunk_impl(NodeId id, const int32_t * tokens, uint32_t n,
                                    bool compute_logits, bool all_n_logits, float * h_logits_out,
                                    bool verify_readonly, PrefillA4Mode slab_a4) {
    activate(id);
    const uint32_t gdn_slot = static_cast<uint32_t>(find_gdn_slot(id));
    const uint32_t pos_start = seq_len(id);
    if (verify_readonly) {
        pending_verify_node_      = id;
        pending_verify_pos_start_ = pos_start;
        pending_verify_n_         = n;
        pending_verify_gdn_slot_  = gdn_slot;
    }
    if (pos_start + n > cfg_.ledger.ctx_len) {
        std::fprintf(stderr, "[Goss2Spine] Context overflow: %u + %u > %u\n",
                     pos_start, n, cfg_.ledger.ctx_len);
        std::exit(1);
    }

    // Dual-Plane Macro-Block Scheduler: 16..24 x [3xGDN -> 1xGQA] (T = 1..3)
    const bool run_loop_adp = (loop_adapter_.enabled && loop_adapter_.h_base != nullptr
                               && d_sdma_ring_ != nullptr && active_loop_.passes > 1u);
    const bool run_w8 = (!run_loop_adp && w8_gqa_.mode != W8GqaMode::Disabled
                         && w8_gqa_.h_base != nullptr && d_sdma_ring_ != nullptr);
    const bool run_aux = (!run_loop_adp && !run_w8 && aux_.host_ptrs != nullptr
                          && aux_.bytes_per_block > 0ull && d_sdma_ring_ != nullptr
                          && (!aux_.stream_on_decode_only || n <= cfg_.ledger.max_verify_n));
    const bool run_sdma_overlay = run_w8 || run_aux;
    const bool verify_aux = run_aux && (aux_.verify_mode != AuxVerifyMode::None);
    const bool w8_uses_out = run_w8 && (w8_gqa_.mode == W8GqaMode::OutOnly || w8_gqa_.mode == W8GqaMode::KvAndOut);

    if (compute_logits || verify_readonly || n < 16u) {
        slab_a4 = PrefillA4Mode::Off;
    }
    const bool a4_gdn       = (slab_a4 == PrefillA4Mode::All);
    const bool a4_gqa       = (slab_a4 == PrefillA4Mode::All) && !run_w8 && !mallard_active();
    const bool a4_mallard_q = (slab_a4 == PrefillA4Mode::All) && mallard_active() && !is_nl4_trunk()
                           && mallard_kv_.all_linears_w8();
    const bool a4_ffn       = (slab_a4 == PrefillA4Mode::All || slab_a4 == PrefillA4Mode::FfnOnly);

    const uint32_t ring_slots = (sdma_ring_slots_ >= 2u && sdma_ring_slots_ <= kMaxSdmaRingSlots)
                                ? sdma_ring_slots_ : 2u;
    const uint32_t loop_blocks = (active_loop_.end_block_excl > active_loop_.start_block)
                               ? (active_loop_.end_block_excl - active_loop_.start_block) : 0u;

    // Helper: enqueue aux, W8_ROW GQA, or Stage 3c Loop LoRA H2D for macro-block step `si`.
    auto enqueue_sdma_step = [&](size_t si) {
        const auto & st     = plan_.steps[si];
        if (run_loop_adp && st.pass_idx == 0u) return;
        const uint32_t slot = static_cast<uint32_t>(si % ring_slots);
        uint8_t * dst_slot  = static_cast<uint8_t *>(d_sdma_ring_)
                            + static_cast<size_t>(slot) * sdma_ring_slot_bytes_;
        if (aux_slot_used_[slot]) {
            if (hipEventQuery(ev_aux_consumed_[slot]) != hipSuccess) {
                HIP_CHECK(hipStreamWaitEvent(stream_sdma_aux_, ev_aux_consumed_[slot], 0));
                ++aux_stats_.gpu_barriers_emitted;
            } else {
                ++aux_stats_.gpu_barriers_elided;
            }
            aux_slot_used_[slot] = false;
        }
        if (aux_stats_.blocks_streamed >= uint64_t(ring_slots)) ++aux_stats_.ring_slot_reuses;

        const void * src_ptr = nullptr;
        uint64_t copy_bytes  = 0;
        if (run_loop_adp) {
            const uint32_t extra_idx = (st.pass_idx - 1u) * loop_blocks + (st.block_idx - active_loop_.start_block);
            const uint32_t clamped   = (loop_adapter_.n_extra_steps > 0u) ? (extra_idx % loop_adapter_.n_extra_steps) : 0u;
            src_ptr    = loop_adapter_.h_base + static_cast<size_t>(clamped) * loop_adapter_.block_bytes;
            copy_bytes = loop_adapter_.block_bytes;
        } else if (run_w8) {
            const uint8_t * blk = w8_gqa_.h_base + static_cast<size_t>(st.block_idx) * w8_gqa_.block_bytes;
            if (w8_gqa_.mode == W8GqaMode::KvOnly) {
                src_ptr    = blk;
                copy_bytes = w8_gqa_.off_o_w;
            } else if (w8_gqa_.mode == W8GqaMode::OutOnly) {
                src_ptr    = blk + w8_gqa_.off_o_w;
                copy_bytes = w8_gqa_.block_bytes - w8_gqa_.off_o_w;
            } else {
                src_ptr    = blk;
                copy_bytes = w8_gqa_.block_bytes;
            }
        } else {
            src_ptr    = aux_.host_ptrs[st.step_idx];
            copy_bytes = aux_.bytes_per_block;
        }

        HIP_CHECK(hipMemcpyAsync(dst_slot, src_ptr, copy_bytes,
                                 hipMemcpyHostToDevice, stream_sdma_aux_));
        HIP_CHECK(hipEventRecord(ev_aux_ready_[slot], stream_sdma_aux_));
        ++aux_stats_.blocks_streamed;
        aux_stats_.total_aux_bytes += copy_bytes;
    };

    // Prime step 0's SDMA overlay payload immediately (overlaps embedding H2D + 3xGDN[0]).
    if ((run_sdma_overlay || run_loop_adp) && !plan_.steps.empty()) {
        enqueue_sdma_step(0);
    }

    // Prepare KV append (CoW page table or Mallard seq_len advance).
    if (mallard_active()) {
        mallard_kv_.prepare_append(id, n);
    } else {
        kv_.prepare_append(id, n, stream_compute_);
    }

    // Stage FP16 -> FP32 embeddings on CPU and H2D into d_hidden_.
    const auto & h       = weights_.header;
    const size_t d_model = h.d_model;
    const uint16_t * emb = weights_.token_embd_f16.data();
    for (uint32_t t = 0; t < n; ++t) {
        const uint16_t * src = emb + static_cast<size_t>(tokens[t]) * d_model;
        float * dst          = h_embd_stage_ + static_cast<size_t>(t) * d_model;
        for (size_t k = 0; k < d_model; ++k) dst[k] = fp16_to_fp32_host(src[k]);
    }
    HIP_CHECK(hipMemcpyAsync(d_hidden_, h_embd_stage_, static_cast<size_t>(n) * d_model * sizeof(float),
                             hipMemcpyHostToDevice, stream_compute_));
    // Blocking H2D guard before overwriting h_embd_stage_ on the next chunk (ENGINEERING_LAWS §3.5).
    HIP_CHECK(hipStreamSynchronize(stream_compute_));

    if (verify_aux) {
        HIP_CHECK(hipMemsetAsync(d_aux_checksums_, 0, plan_.steps.size() * sizeof(uint64_t), stream_compute_));
    }

    bool first_layer = true;
    auto enter_layer_norm = [&](uint32_t il, bool use_a4_norm) {
        const auto & lw = weights_.layers[il];
        if (first_layer) {
            if (use_a4_norm) {
                goss2_launch_rmsnorm_h1024_a4_g256(
                    d_hidden_, static_cast<const float *>(lw.attn_norm.data),
                    d_ahi_, d_dag_, static_cast<int>(n), static_cast<int>(d_model), h.h_seed, stream_compute_);
            } else if (is_nl4_trunk()) {
                goss2_launch_rmsnorm_h1024_i8(
                    d_hidden_, static_cast<const float *>(lw.attn_norm.data),
                    d_a8_trunk_, d_da_, static_cast<int>(n), static_cast<int>(d_model), h.h_seed, stream_compute_);
            } else {
                goss::goss_launch_rmsnorm_h1024_a8_split(
                    d_hidden_, static_cast<const float *>(lw.attn_norm.data),
                    d_ahi_, d_alo_, d_da_, static_cast<int>(n), static_cast<int>(d_model), h.h_seed, stream_compute_);
            }
            first_layer = false;
        } else {
            if (use_a4_norm) {
                goss2_launch_add_rmsnorm_h1024_a4_g256(
                    d_hidden_, d_block_out_, static_cast<const float *>(lw.attn_norm.data),
                    d_ahi_, d_dag_, static_cast<int>(n), static_cast<int>(d_model), h.h_seed, stream_compute_);
            } else if (is_nl4_trunk()) {
                goss2_launch_add_rmsnorm_h1024_i8(
                    d_hidden_, d_block_out_, static_cast<const float *>(lw.attn_norm.data),
                    d_a8_trunk_, d_da_, static_cast<int>(n), static_cast<int>(d_model), h.h_seed, stream_compute_);
            } else {
                goss::goss_launch_add_rmsnorm_h1024_a8_split(
                    d_hidden_, d_block_out_, static_cast<const float *>(lw.attn_norm.data),
                    d_ahi_, d_alo_, d_da_, static_cast<int>(n), static_cast<int>(d_model), h.h_seed, stream_compute_);
            }
            if (capture_eagle_taps_) {
                int tap_slot = -1;
                if (il == 3u)       tap_slot = 0; // post-L2
                else if (il == 32u) tap_slot = 1; // post-L31
                else if (il == 63u) tap_slot = 2; // post-L62
                if (tap_slot >= 0) {
                    HIP_CHECK(hipMemcpyAsync(
                        d_eagle_taps_[tap_slot],
                        d_hidden_,
                        static_cast<size_t>(n) * d_model * sizeof(float),
                        hipMemcpyDeviceToDevice, stream_compute_));
                    eagle_tap_count_ = n;
                }
            }
            if (dmtp_hook_ || capture_dmtp_taps_) {
                for (uint32_t s = 0u; s < dmtp_n_taps_; ++s) {
                    if (il == dmtp_tap_layers_[s]) {
                        if (dmtp_hook_ && dmtp_hook_.on_layer_tap && (pos_start + n > dmtp_hook_.min_pos)) {
                            dmtp_hook_.on_layer_tap(d_hidden_, n, s, pos_start, stream_compute_);
                        }
                        if (capture_dmtp_taps_ && d_dmtp_taps_[s] != nullptr && n <= cfg_.ledger.max_verify_n) {
                            HIP_CHECK(hipMemcpyAsync(
                                d_dmtp_taps_[s],
                                d_hidden_,
                                static_cast<size_t>(n) * d_model * sizeof(float),
                                hipMemcpyDeviceToDevice, stream_compute_));
                            dmtp_tap_count_ = n;
                        }
                        break;
                    }
                }
            }
        }
    };

    int32_t pending_out_slot = -1;
    for (size_t si = 0; si < plan_.steps.size(); ++si) {
        const auto & step = plan_.steps[si];
        // Plane 2 (SDMA): kick off GDN-shadowed KV frontier prefetch for step `si` AND
        // 1-step lookahead aux / W8_ROW GQA / Loop LoRA H2D for step `si + 1`.
        if (!mallard_active()) {
            kv_.prefetch_for_block(step.kv_space_id, id, n, pos_start);
        }
        if ((run_sdma_overlay || run_loop_adp) && (si + 1u) < plan_.steps.size()) {
            enqueue_sdma_step(si + 1u);
        }

        // Stage 3c: Capture loop-entry hidden state on pass 0; mix at pass_idx > 0 boundary.
        if (active_loop_.passes > 1u && d_loop_entry_ != nullptr) {
            if (step.pass_idx == 0u && step.block_idx == active_loop_.start_block) {
                if (first_layer) {
                    HIP_CHECK(hipMemcpyAsync(d_loop_entry_, d_hidden_,
                                             static_cast<size_t>(n) * d_model * sizeof(float),
                                             hipMemcpyDeviceToDevice, stream_compute_));
                } else {
                    goss2_launch_vec_add_out(d_hidden_, d_block_out_, d_loop_entry_,
                                             static_cast<size_t>(n) * d_model, stream_compute_);
                }
            } else if (step.apply_loop_mixer) {
                goss2_launch_loop_mix_residual(d_hidden_, d_block_out_, d_loop_entry_,
                                               loop_alpha_, loop_beta_,
                                               static_cast<size_t>(n) * d_model, stream_compute_);
                first_layer = true;
            }
        }

        // Stage 3c: Wait/elide on SDMA-streamed per-pass LoRA adapter before step's layers.
        const uint32_t cur_slot = static_cast<uint32_t>(si % ring_slots);
        const uint8_t * d_lora_slot = nullptr;
        if (run_loop_adp && step.pass_idx > 0u) {
            if (hipEventQuery(ev_aux_ready_[cur_slot]) != hipSuccess) {
                HIP_CHECK(hipStreamWaitEvent(stream_compute_, ev_aux_ready_[cur_slot], 0));
                ++aux_stats_.gpu_barriers_emitted;
            } else {
                ++aux_stats_.gpu_barriers_elided;
            }
            d_lora_slot = static_cast<const uint8_t *>(d_sdma_ring_)
                        + static_cast<size_t>(cur_slot) * sdma_ring_slot_bytes_;
        }

        // Plane 1 (Compute): 3x GDN layers
        for (uint32_t k = 0; k < 3u; ++k) {
            const uint32_t il = step.gdn_layers[k];
            enter_layer_norm(il, a4_gdn);
            run_gdn_layer(il, n, gdn_slot, step.kv_space_id * 3u + k, verify_readonly, a4_gdn);
            if (d_lora_slot != nullptr) apply_loop_lora(d_lora_slot, k * 2u + 0u, d_block_out_, n);
            run_ffn_block(il, n, a4_ffn);
            if (d_lora_slot != nullptr) apply_loop_lora(d_lora_slot, k * 2u + 1u, d_block_out_, n);
        }

        // Plane 1 (Compute): 1x GQA layer
        enter_layer_norm(step.gqa_layer, a4_gqa);
        const uint8_t * d_w8_slot = nullptr;
        if (run_sdma_overlay) {
            if (run_aux && aux_.force_host_sync) {
                HIP_CHECK(hipEventSynchronize(ev_aux_ready_[cur_slot]));
            } else if (hipEventQuery(ev_aux_ready_[cur_slot]) != hipSuccess) {
                HIP_CHECK(hipStreamWaitEvent(stream_compute_, ev_aux_ready_[cur_slot], 0));
                ++aux_stats_.gpu_barriers_emitted;
            } else {
                ++aux_stats_.gpu_barriers_elided;
            }
            const uint8_t * slot_ptr = static_cast<const uint8_t *>(d_sdma_ring_)
                                     + static_cast<size_t>(cur_slot) * sdma_ring_slot_bytes_;
            if (run_w8) {
                d_w8_slot = slot_ptr;
            } else if (verify_aux) {
                const uint64_t * slot_u64 = reinterpret_cast<const uint64_t *>(slot_ptr);
                const uint64_t n_u64  = aux_.bytes_per_block / sizeof(uint64_t);
                const uint64_t stride = (aux_.verify_mode == AuxVerifyMode::FullBytes) ? 1ull : 512ull;
                goss2_launch_aux_checksum(slot_u64, n_u64, stride,
                                          d_aux_checksums_ + step.step_idx, stream_compute_);
            }
        }
        const bool synced_compute = run_gqa_layer(step.gqa_layer, step.kv_space_id, id, n, pos_start, step, d_w8_slot, a4_gqa, a4_mallard_q);
        if (d_lora_slot != nullptr) apply_loop_lora(d_lora_slot, 6u, d_block_out_, n);
        if (run_sdma_overlay) {
            if (synced_compute) {
                if (pending_out_slot >= 0) {
                    // `si`'s `score_pages_meankey` sync retired `si - 1`'s `attn_output` slot.
                    aux_slot_used_[pending_out_slot] = false;
                    pending_out_slot = -1;
                    ++aux_stats_.gpu_barriers_elided;
                }
                if (!w8_uses_out) {
                    // Pre-GQA consumer (`KvOnly` or Stage 2b aux) retired by `synced_compute`.
                    aux_slot_used_[cur_slot] = false;
                    ++aux_stats_.gpu_barriers_elided;
                } else if (ring_slots >= 3u) {
                    // `cur_slot` is still being read by `attn_output`; retired at `si + 1` before `si + 2` reuses it.
                    pending_out_slot = static_cast<int32_t>(cur_slot);
                } else {
                    HIP_CHECK(hipEventRecord(ev_aux_consumed_[cur_slot], stream_compute_));
                    aux_slot_used_[cur_slot] = true;
                }
            } else {
                // Dense short-ctx fallback (no host sync inside GQA): track completion via events.
                if (pending_out_slot >= 0) {
                    HIP_CHECK(hipEventRecord(ev_aux_consumed_[pending_out_slot], stream_compute_));
                    aux_slot_used_[pending_out_slot] = true;
                    pending_out_slot = -1;
                }
                HIP_CHECK(hipEventRecord(ev_aux_consumed_[cur_slot], stream_compute_));
                aux_slot_used_[cur_slot] = true;
            }
        }
        run_ffn_block(step.gqa_layer, n, a4_ffn);
        if (d_lora_slot != nullptr) {
            apply_loop_lora(d_lora_slot, 7u, d_block_out_, n);
            HIP_CHECK(hipEventRecord(ev_aux_consumed_[cur_slot], stream_compute_));
            aux_slot_used_[cur_slot] = true;
        }
    }
    if (pending_out_slot >= 0) {
        HIP_CHECK(hipEventRecord(ev_aux_consumed_[pending_out_slot], stream_compute_));
        aux_slot_used_[pending_out_slot] = true;
        pending_out_slot = -1;
    }

    if (dmtp_hook_) {
        if (pos_start + n > dmtp_hook_.min_pos) {
            if (dmtp_hook_.on_chunk_done) dmtp_hook_.on_chunk_done(n, pos_start, stream_compute_);
        } else {
            if (dmtp_hook_.on_chunk_skipped) dmtp_hook_.on_chunk_skipped(n, pos_start);
        }
    }

    if (compute_logits) {
        const uint32_t out_n = all_n_logits ? n : 1u;
        float * out_h        = all_n_logits ? d_hidden_    : (d_hidden_    + static_cast<size_t>(n - 1u) * d_model);
        const float * out_b  = all_n_logits ? d_block_out_ : (d_block_out_ + static_cast<size_t>(n - 1u) * d_model);
        const auto head_tier = static_cast<goss::GossTier>(weights_.output.desc.tier);

        switch (head_mode_) {
            case HeadMode::W8_ROW:
                goss::goss_launch_add_output_norm_a8(
                    out_h, out_b, static_cast<const float *>(weights_.output_norm.data),
                    d_alo_, d_da_, static_cast<int>(out_n), static_cast<int>(d_model), stream_compute_);
                goss::goss_launch_lm_head_n(
                    head_tier, weights_.output.data, weights_.output.scale,
                    d_alo_, nullptr, d_da_, d_logits_,
                    static_cast<int>(h.vocab_size), static_cast<int>(out_n), static_cast<int>(d_model), stream_compute_);
                break;
            case HeadMode::W4_UNROT:
                goss::goss_launch_add_output_norm_a8_split(
                    out_h, out_b, static_cast<const float *>(weights_.output_norm.data),
                    d_ahi_, d_alo_, d_da_, static_cast<int>(out_n), static_cast<int>(d_model), stream_compute_);
                goss::goss_launch_lm_head_n(
                    head_tier, weights_.output.data, weights_.output.scale,
                    d_ahi_, d_alo_, d_da_, d_logits_,
                    static_cast<int>(h.vocab_size), static_cast<int>(out_n), static_cast<int>(d_model), stream_compute_);
                break;
            case HeadMode::W4_H1024:
                goss::goss_launch_add_rmsnorm_h1024_a8_split(
                    out_h, out_b, static_cast<const float *>(weights_.output_norm.data),
                    d_ahi_, d_alo_, d_da_, static_cast<int>(out_n), static_cast<int>(d_model), h.h_seed, stream_compute_);
                goss::goss_launch_lm_head_n(
                    head_tier, weights_.output.data, weights_.output.scale,
                    d_ahi_, d_alo_, d_da_, d_logits_,
                    static_cast<int>(h.vocab_size), static_cast<int>(out_n), static_cast<int>(d_model), stream_compute_);
                break;
        }
        if (h_logits_out != nullptr) {
            HIP_CHECK(hipMemcpyAsync(h_logits_out, d_logits_,
                                     static_cast<size_t>(out_n) * h.vocab_size * sizeof(float),
                                     hipMemcpyDeviceToHost, stream_compute_));
        }
    } else {
        goss::goss_launch_vec_add_inplace(d_hidden_, d_block_out_, static_cast<size_t>(n) * d_model, stream_compute_);
    }
    if (verify_aux) {
        HIP_CHECK(hipMemcpyAsync(h_aux_checksums_, d_aux_checksums_,
                                 plan_.steps.size() * sizeof(uint64_t),
                                 hipMemcpyDeviceToHost, stream_compute_));
    }
    HIP_CHECK(hipStreamSynchronize(stream_compute_));
    for (uint32_t s = 0; s < kMaxSdmaRingSlots; ++s) aux_slot_used_[s] = false;

    if (verify_aux && aux_.expected_checksums != nullptr) {
        for (size_t s = 0; s < plan_.steps.size(); ++s) {
            ++aux_stats_.blocks_verified;
            if (h_aux_checksums_[s] != aux_.expected_checksums[s]) {
                ++aux_stats_.checksum_mismatches;
                if (aux_stats_.checksum_mismatches <= 8ull) {
                    std::fprintf(stderr,
                                 "[Goss2Spine] AUX CHECKSUM MISMATCH step=%zu got=0x%016llx expect=0x%016llx\n",
                                 s,
                                 static_cast<unsigned long long>(h_aux_checksums_[s]),
                                 static_cast<unsigned long long>(aux_.expected_checksums[s]));
                }
            }
        }
    }
}

void Goss2Spine::forward(NodeId id, const int32_t * tokens, uint32_t n,
                         bool compute_logits, float * h_logits_out) {
    if (n == 0u) return;
    std::vector<PrefillStepPlan> steps;
    build_prefill_a4_plan(n, cfg_.ledger.ub, prefill_a4_, steps, compute_logits);
    for (size_t i = 0; i < steps.size(); ++i) {
        const auto & st     = steps[i];
        const bool is_last  = (i + 1u == steps.size());
        const PrefillA4Mode step_mode = st.use_a4 ? prefill_a4_ : PrefillA4Mode::Off;
        forward_chunk_impl(id, tokens + st.offset, st.n, is_last && compute_logits, false,
                           is_last ? h_logits_out : nullptr, false, step_mode);
    }
}

void Goss2Spine::forward_all_logits(NodeId id, const int32_t * tokens, uint32_t n, float * h_logits_out) {
    if (n == 0u || n > cfg_.ledger.max_verify_n) {
        std::fprintf(stderr, "[Goss2Spine] forward_all_logits requires 1 <= n <= %u (got %u)\n",
                     cfg_.ledger.max_verify_n, n);
        std::exit(1);
    }
    forward_chunk_impl(id, tokens, n, true, true, h_logits_out, false);
}

void Goss2Spine::copy_last_hidden(float * h_dst, uint32_t n) const {
    if (n == 0u || n > cfg_.ledger.ub || d_hidden_ == nullptr || h_dst == nullptr) {
        std::fprintf(stderr, "[Goss2Spine] copy_last_hidden invalid args (n=%u ub=%u)\n",
                     n, cfg_.ledger.ub);
        std::exit(1);
    }
    const size_t bytes = static_cast<size_t>(n) * weights_.header.d_model * sizeof(float);
    HIP_CHECK(hipMemcpy(h_dst, d_hidden_, bytes, hipMemcpyDeviceToHost));
}

void Goss2Spine::export_post_l63_hidden(float * d_dst, uint32_t n, bool last_already_added) const {
    if (n == 0u) return;
    const size_t d_model = weights_.header.d_model;
    if (n > cfg_.ledger.ub || d_hidden_ == nullptr || d_block_out_ == nullptr || d_dst == nullptr) {
        std::fprintf(stderr, "[Goss2Spine] export_post_l63_hidden invalid args (n=%u ub=%u)\n",
                     n, cfg_.ledger.ub);
        std::exit(1);
    }
    const uint32_t n_add = last_already_added ? (n - 1u) : n;
    if (n_add > 0u) {
        goss2_launch_vec_add_out(d_hidden_, d_block_out_, d_dst,
                                static_cast<size_t>(n_add) * d_model, stream_compute_);
    }
    if (last_already_added) {
        HIP_CHECK(hipMemcpyAsync(d_dst + static_cast<size_t>(n - 1u) * d_model,
                                 d_hidden_ + static_cast<size_t>(n - 1u) * d_model,
                                 d_model * sizeof(float), hipMemcpyDeviceToDevice, stream_compute_));
    }
}

void Goss2Spine::lookup_embed_to_device(const int32_t * tokens, uint32_t n,
                                        float * d_dst, hipStream_t stream) const {
    if (n == 0u) return;
    const size_t d_model = weights_.header.d_model;
    if (n > cfg_.ledger.ub || tokens == nullptr || d_dst == nullptr || h_embd_stage_ == nullptr) {
        std::fprintf(stderr, "[Goss2Spine] lookup_embed_to_device invalid args (n=%u ub=%u)\n",
                     n, cfg_.ledger.ub);
        std::exit(1);
    }
    const uint16_t * emb = weights_.token_embd_f16.data();
    const uint32_t vocab = weights_.header.vocab_size;
    for (uint32_t t = 0; t < n; ++t) {
        const int32_t tid = tokens[t];
        if (tid < 0 || static_cast<uint32_t>(tid) >= vocab) {
            std::fprintf(stderr, "[Goss2Spine] token id %d out of range [0, %u)\n", tid, vocab);
            std::exit(1);
        }
        const uint16_t * src = emb + static_cast<size_t>(tid) * d_model;
        float * dst          = h_embd_stage_ + static_cast<size_t>(t) * d_model;
        for (size_t k = 0; k < d_model; ++k) dst[k] = fp16_to_fp32_host(src[k]);
    }
    HIP_CHECK(hipMemcpyAsync(d_dst, h_embd_stage_, static_cast<size_t>(n) * d_model * sizeof(float),
                             hipMemcpyHostToDevice, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
}

void Goss2Spine::run_shared_lm_head_i8(const int32_t * d_a8, const float * d_da, uint32_t n,
                                       float * d_logits_out, hipStream_t stream) const {
    if (n == 0u) return;
    if (weights_.output.desc.tier != static_cast<uint32_t>(goss::GossTier::W8_ROW)) {
        std::fprintf(stderr, "[Goss2Spine] run_shared_lm_head_i8 requires W8_ROW output head (got tier=%u)\n",
                     weights_.output.desc.tier);
        std::exit(1);
    }
    goss::goss_launch_lm_head_n(
        goss::GossTier::W8_ROW, weights_.output.data, weights_.output.scale,
        d_a8, nullptr, d_da, d_logits_out,
        static_cast<int>(weights_.header.vocab_size), static_cast<int>(n),
        static_cast<int>(weights_.header.d_model), stream);
}

void Goss2Spine::run_shared_lm_head_from_hidden(const float * d_h, const float * d_norm_w, uint32_t n,
                                                float * d_logits_out, hipStream_t stream) const {
    if (n == 0u) return;
    const auto & h       = weights_.header;
    const int ni         = static_cast<int>(n);
    const int d_model    = static_cast<int>(h.d_model);
    const int vocab      = static_cast<int>(h.vocab_size);
    const auto head_tier = static_cast<goss::GossTier>(weights_.output.desc.tier);
    switch (head_mode_) {
        case HeadMode::W8_ROW:
            goss::goss_launch_rmsnorm_a8_row(
                d_h, d_norm_w, d_alo_, d_da_, ni, d_model, stream);
            goss::goss_launch_lm_head_n(
                head_tier, weights_.output.data, weights_.output.scale,
                d_alo_, nullptr, d_da_, d_logits_out, vocab, ni, d_model, stream);
            break;
        case HeadMode::W4_UNROT:
            goss::goss_launch_rmsnorm_a8_split_row(
                d_h, d_norm_w, d_ahi_, d_alo_, d_da_, ni, d_model, stream);
            goss::goss_launch_lm_head_n(
                head_tier, weights_.output.data, weights_.output.scale,
                d_ahi_, d_alo_, d_da_, d_logits_out, vocab, ni, d_model, stream);
            break;
        case HeadMode::W4_H1024:
            goss::goss_launch_rmsnorm_h1024_a8_split(
                d_h, d_norm_w, d_ahi_, d_alo_, d_da_, ni, d_model, h.h_seed, stream);
            goss::goss_launch_lm_head_n(
                head_tier, weights_.output.data, weights_.output.scale,
                d_ahi_, d_alo_, d_da_, d_logits_out, vocab, ni, d_model, stream);
            break;
    }
}

void Goss2Spine::require_no_pending_verify(const char * operation) const {
    if (pending_verify_n_ != 0u) {
        std::fprintf(stderr, "[Goss2Spine] Commit pending verification before %s.\n", operation);
        std::exit(1);
    }
}

void Goss2Spine::set_eagle_tap_capture(bool enabled) {
    require_no_pending_verify("set_eagle_tap_capture");
    capture_eagle_taps_ = enabled && cfg_.enable_eagle_taps;
    eagle_tap_count_ = 0;
}

void Goss2Spine::set_dmtp_tap_layers(const uint32_t * layers, uint32_t n_taps) {
    require_no_pending_verify("set_dmtp_tap_layers");
    if (n_taps == 0u || n_taps > kMaxDmtpTaps || layers == nullptr) {
        std::fprintf(stderr, "[Goss2Spine] invalid DMTP tap layers (n_taps=%u)\n", n_taps);
        std::exit(2);
    }
    if (initialized_ && cfg_.enable_dmtp_taps && n_taps != dmtp_n_taps_) {
        std::fprintf(stderr, "[Goss2Spine] cannot change DMTP n_taps after init (%u vs %u)\n",
                     n_taps, dmtp_n_taps_);
        std::exit(2);
    }
    dmtp_n_taps_ = n_taps;
    for (uint32_t i = 0u; i < n_taps; ++i) dmtp_tap_layers_[i] = layers[i];
    for (uint32_t i = n_taps; i < kMaxDmtpTaps; ++i) dmtp_tap_layers_[i] = 0u;
}

void Goss2Spine::set_dmtp_prefill_hook(DmtpTapHook hook) {
    require_no_pending_verify("set_dmtp_prefill_hook");
    dmtp_hook_ = std::move(hook);
}

void Goss2Spine::set_dmtp_tap_capture(bool enabled) {
    require_no_pending_verify("set_dmtp_tap_capture");
    capture_dmtp_taps_ = enabled && cfg_.enable_dmtp_taps;
    dmtp_tap_count_ = 0u;
}

void Goss2Spine::forward_verify_readonly(NodeId id, const int32_t * tokens, uint32_t n, float * h_logits_out) {
    if (n == 0u || n > cfg_.ledger.max_verify_n || d_gdn_tape_ == nullptr ||
        pending_verify_n_ != 0u || active_loop_.passes != 1u) {
        std::fprintf(stderr, "[Goss2Spine] invalid verify (n=%u, pending=%u, passes=%u, tape=%p)\n",
                     n, pending_verify_n_, active_loop_.passes, d_gdn_tape_);
        std::exit(1);
    }
    forward_chunk_impl(id, tokens, n, true, true, h_logits_out, true);
}

void Goss2Spine::commit_verify(NodeId id, uint32_t k_accept) {
    if (pending_verify_node_ != id || k_accept == 0u || k_accept > pending_verify_n_ ||
        slot_nodes_[pending_verify_gdn_slot_] != id ||
        seq_len(id) != pending_verify_pos_start_ + pending_verify_n_) {
        std::fprintf(stderr, "[Goss2Spine] commit_verify invalid (node=%u k=%u pending_n=%u)\n",
                     id, k_accept, pending_verify_n_);
        std::exit(1);
    }
    const auto & h = weights_.header;
    const int n_k      = static_cast<int>(h.ssm_n_group);
    const int n_v      = static_cast<int>(h.ssm_dt_rank);
    const int gdn_hd   = static_cast<int>(h.ssm_d_state);
    const int conv_dim = 2 * n_k * gdn_hd + n_v * gdn_hd;
    const int n_active_gdn = static_cast<int>(plan_.total_kv_spaces * 3u);

    goss::goss_launch_gdn_commit_tape_all(
        gdn_slot_base(pending_verify_gdn_slot_),
        gdn_layer_stride_, gdn_conv_bytes_,
        d_gdn_tape_, gdn_tape_layout_,
        n_active_gdn, static_cast<int>(k_accept),
        n_k, n_v, gdn_hd, conv_dim, stream_compute_);

    if (k_accept < pending_verify_n_) {
        if (mallard_active()) {
            mallard_kv_.rollback(id, pending_verify_pos_start_ + k_accept);
        } else {
            kv_.rollback(id, pending_verify_pos_start_ + k_accept, 0u);
        }
    }
    HIP_CHECK(hipStreamSynchronize(stream_compute_));
    eagle_tap_count_     = capture_eagle_taps_ ? k_accept : 0u;
    dmtp_tap_count_      = capture_dmtp_taps_ ? k_accept : 0u;
    pending_verify_node_ = kInvalidNode;
    pending_verify_n_    = 0u;
}

void Goss2Spine::forward_batch_all_logits(const BranchVerifyRequest * reqs, uint32_t n_branches) {
    if (n_branches == 0u || reqs == nullptr) return;
    require_no_pending_verify("forward_batch_all_logits");
    if (n_branches == 1u) {
        forward_all_logits(reqs[0].id, reqs[0].tokens, reqs[0].n, reqs[0].h_logits_out);
        return;
    }
    if (mallard_active()) {
        std::fprintf(stderr, "[Goss2Spine] forward_batch_all_logits with n_branches>1 not supported in Mallard mode\n");
        std::exit(2);
    }
    if (n_branches > max_parallel_branches_) {
        std::fprintf(stderr, "[Goss2Spine] n_branches=%u exceeds max_parallel_branches=%u\n",
                     n_branches, max_parallel_branches_);
        std::exit(2);
    }

    uint32_t total_n = 0;
    std::vector<uint32_t> tok_offs(n_branches, 0u);
    std::vector<uint32_t> pos_starts(n_branches, 0u);
    for (uint32_t b = 0; b < n_branches; ++b) {
        if (reqs[b].n == 0u || reqs[b].n > cfg_.ledger.max_verify_n) {
            std::fprintf(stderr, "[Goss2Spine] Branch %u invalid n=%u (max_verify_n=%u)\n",
                         b, reqs[b].n, cfg_.ledger.max_verify_n);
            std::exit(2);
        }
        for (uint32_t p = 0; p < b; ++p) {
            if (reqs[p].id == reqs[b].id) {
                std::fprintf(stderr, "[Goss2Spine] Duplicate NodeId=%u in parallel batch\n", reqs[b].id);
                std::exit(2);
            }
        }
        pos_starts[b] = kv_.seq_len(reqs[b].id);
        if (pos_starts[b] + reqs[b].n > cfg_.ledger.ctx_len) {
            std::fprintf(stderr, "[Goss2Spine] Branch %u context overflow: %u + %u > %u\n",
                         b, pos_starts[b], reqs[b].n, cfg_.ledger.ctx_len);
            std::exit(1);
        }
        tok_offs[b] = total_n;
        total_n += reqs[b].n;
    }
    if (total_n > cfg_.ledger.ub) {
        std::fprintf(stderr, "[Goss2Spine] Batch total_n=%u exceeds ub=%u\n", total_n, cfg_.ledger.ub);
        std::exit(2);
    }

    // 1. Keep/load all B branches into distinct GPU GDN state slots (0 copies once resident!).
    std::vector<uint32_t> gdn_slots;
    assign_batch_gdn_slots(reqs, n_branches, gdn_slots);

    // 2. Prepare CoW page tables for each branch (independent tail-page CoW copies if needed).
    for (uint32_t b = 0; b < n_branches; ++b) {
        kv_.prepare_append(reqs[b].id, reqs[b].n, stream_compute_);
    }

    // 3. Stage all `total_n` token embeddings contiguously into d_hidden_.
    const auto & h       = weights_.header;
    const size_t d_model = h.d_model;
    const uint16_t * emb = weights_.token_embd_f16.data();
    for (uint32_t b = 0; b < n_branches; ++b) {
        for (uint32_t t = 0; t < reqs[b].n; ++t) {
            const uint16_t * src = emb + static_cast<size_t>(reqs[b].tokens[t]) * d_model;
            float * dst          = h_embd_stage_ + static_cast<size_t>(tok_offs[b] + t) * d_model;
            for (size_t k = 0; k < d_model; ++k) dst[k] = fp16_to_fp32_host(src[k]);
        }
    }
    HIP_CHECK(hipMemcpyAsync(d_hidden_, h_embd_stage_, static_cast<size_t>(total_n) * d_model * sizeof(float),
                             hipMemcpyHostToDevice, stream_compute_));
    HIP_CHECK(hipStreamSynchronize(stream_compute_));

    const int n_k      = static_cast<int>(h.ssm_n_group);
    const int n_v      = static_cast<int>(h.ssm_dt_rank);
    const int gdn_hd   = static_cast<int>(h.ssm_d_state);
    const int conv_dim = 2 * n_k * gdn_hd + n_v * gdn_hd;
    const int v_dim    = n_v * gdn_hd;
    const int qkvz_dim = conv_dim + v_dim;
    const int n_heads  = static_cast<int>(h.n_heads);
    const int n_kv     = static_cast<int>(h.n_kv_heads);
    const int hd       = static_cast<int>(h.head_dim);
    const int q_dim    = n_heads * hd;
    const int kv_dim   = n_kv * hd;
    const int tot_ni   = static_cast<int>(total_n);

    bool first_layer = true;
    auto enter_layer_norm = [&](uint32_t il) {
        const auto & lw = weights_.layers[il];
        if (first_layer) {
            if (is_nl4_trunk()) {
                goss2_launch_rmsnorm_h1024_i8(
                    d_hidden_, static_cast<const float *>(lw.attn_norm.data),
                    d_a8_trunk_, d_da_, tot_ni, static_cast<int>(d_model), h.h_seed, stream_compute_);
            } else {
                goss::goss_launch_rmsnorm_h1024_a8_split(
                    d_hidden_, static_cast<const float *>(lw.attn_norm.data),
                    d_ahi_, d_alo_, d_da_, tot_ni, static_cast<int>(d_model), h.h_seed, stream_compute_);
            }
            first_layer = false;
        } else {
            if (is_nl4_trunk()) {
                goss2_launch_add_rmsnorm_h1024_i8(
                    d_hidden_, d_block_out_, static_cast<const float *>(lw.attn_norm.data),
                    d_a8_trunk_, d_da_, tot_ni, static_cast<int>(d_model), h.h_seed, stream_compute_);
            } else {
                goss::goss_launch_add_rmsnorm_h1024_a8_split(
                    d_hidden_, d_block_out_, static_cast<const float *>(lw.attn_norm.data),
                    d_ahi_, d_alo_, d_da_, tot_ni, static_cast<int>(d_model), h.h_seed, stream_compute_);
            }
        }
    };

    // 4. Dual-Plane 16..24 x [3xGDN -> 1xGQA]: share EVERY 27B weight read across all B branches!
    for (const auto & step : plan_.steps) {
        if (active_loop_.passes > 1u && d_loop_entry_ != nullptr) {
            if (step.pass_idx == 0u && step.block_idx == active_loop_.start_block) {
                if (first_layer) {
                    HIP_CHECK(hipMemcpyAsync(d_loop_entry_, d_hidden_,
                                             static_cast<size_t>(total_n) * d_model * sizeof(float),
                                             hipMemcpyDeviceToDevice, stream_compute_));
                } else {
                    goss2_launch_vec_add_out(d_hidden_, d_block_out_, d_loop_entry_,
                                             static_cast<size_t>(total_n) * d_model, stream_compute_);
                }
            } else if (step.apply_loop_mixer) {
                goss2_launch_loop_mix_residual(d_hidden_, d_block_out_, d_loop_entry_,
                                               loop_alpha_, loop_beta_,
                                               static_cast<size_t>(total_n) * d_model, stream_compute_);
                first_layer = true;
            }
        }

        // 3x GDN layers
        for (uint32_t k = 0; k < 3u; ++k) {
            const uint32_t il = step.gdn_layers[k];
            enter_layer_norm(il);
            const auto & lw = weights_.layers[il];
            launch_trunk_linear(lw.attn_qkv_gate,  d_gdn_qkvz_, qkvz_dim, tot_ni, static_cast<int>(d_model));
            launch_trunk_linear(lw.ssm_beta_alpha, d_gdn_ba_,   2 * n_v,  tot_ni, static_cast<int>(d_model));

            // Branch-isolated recurrent GDN updates on each branch's own GPU GDN state slot.
            for (uint32_t b = 0; b < n_branches; ++b) {
                const size_t sidx = static_cast<size_t>(gdn_slots[b]) * n_gdn_spaces_ + (step.kv_space_id * 3u + k);
                const size_t off  = tok_offs[b];
                const int    nb   = static_cast<int>(reqs[b].n);
                goss::goss_launch_gdn_conv1d_silu(
                    d_gdn_qkvz_ + off * static_cast<size_t>(qkvz_dim),
                    static_cast<const float *>(lw.ssm_conv1d.data),
                    gdn_conv_state_[sidx],
                    d_gdn_conv_ + off * static_cast<size_t>(conv_dim),
                    nb, conv_dim, qkvz_dim, stream_compute_);
                goss::goss_launch_gdn_recurrent(
                    d_gdn_conv_ + off * static_cast<size_t>(conv_dim),
                    d_gdn_ba_   + off * static_cast<size_t>(2 * n_v),
                    static_cast<const float *>(lw.ssm_dt_bias.data),
                    static_cast<const float *>(lw.ssm_a.data),
                    gdn_s_state_[sidx],
                    d_gdn_out_  + off * static_cast<size_t>(v_dim),
                    nb, n_k, n_v, gdn_hd, conv_dim, stream_compute_, nullptr);
            }

            if (is_nl4_trunk()) {
                goss2_launch_postgate_gdn_h1024_i8(
                    d_gdn_out_, d_gdn_qkvz_, static_cast<const float *>(lw.ssm_norm.data),
                    d_a8_trunk_, d_da_, tot_ni, qkvz_dim, conv_dim, h.h_seed, stream_compute_);
            } else {
                goss::goss_launch_postgate_gdn_h1024_a8_split(
                    d_gdn_out_, d_gdn_qkvz_, static_cast<const float *>(lw.ssm_norm.data),
                    d_ahi_, d_alo_, d_da_, tot_ni, qkvz_dim, conv_dim, h.h_seed, stream_compute_);
            }
            launch_trunk_linear(lw.ssm_out, d_block_out_, static_cast<int>(d_model), tot_ni, v_dim);
            run_ffn_block(il, total_n);
        }

        // 1x GQA layer
        const uint32_t il      = step.gqa_layer;
        const uint32_t gqa_idx = step.kv_space_id;
        const auto & lw        = weights_.layers[il];
        enter_layer_norm(il);

        launch_trunk_linear(lw.attn_q, d_gqa_qg_, 2 * q_dim, tot_ni, static_cast<int>(d_model));
        launch_trunk_linear(lw.attn_k, d_gqa_k_,  kv_dim,    tot_ni, static_cast<int>(d_model));
        launch_trunk_linear(lw.attn_v, d_gqa_v_,  kv_dim,    tot_ni, static_cast<int>(d_model));

        // Branch-isolated RoPE + CoW KV store & attention (sharing prefix VRAM slots!).
        for (uint32_t b = 0; b < n_branches; ++b) {
            const size_t off = tok_offs[b];
            const int    nb  = static_cast<int>(reqs[b].n);
            goss::goss_launch_gqa_q_norm_rope(
                d_gqa_qg_ + off * static_cast<size_t>(2 * q_dim),
                static_cast<const float *>(lw.attn_q_norm.data),
                d_gqa_qrope_ + off * static_cast<size_t>(q_dim),
                nb, n_heads, hd, static_cast<int>(pos_starts[b]), stream_compute_, nullptr);
            kv_.sync_branch_meankeys_layer(gqa_idx, reqs[b].id, stream_compute_);
            kv_.store_and_attend(
                gqa_idx, reqs[b].id,
                d_gqa_qrope_ + off * static_cast<size_t>(q_dim),
                d_gqa_k_     + off * static_cast<size_t>(kv_dim),
                d_gqa_v_     + off * static_cast<size_t>(kv_dim),
                static_cast<const float *>(lw.attn_k_norm.data),
                d_gqa_out_   + off * static_cast<size_t>(q_dim),
                d_splitk_buf_, reqs[b].n, pos_starts[b], step, stream_compute_);
        }

        if (is_nl4_trunk()) {
            goss2_launch_postgate_gqa_h1024_i8(
                d_gqa_out_, d_gqa_qg_, d_a8_trunk_, d_da_,
                tot_ni, 2 * q_dim, hd, h.h_seed, stream_compute_);
        } else {
            goss::goss_launch_postgate_gqa_h1024_a8_split(
                d_gqa_out_, d_gqa_qg_, d_ahi_, d_alo_, d_da_,
                tot_ni, 2 * q_dim, hd, h.h_seed, stream_compute_);
        }
        launch_trunk_linear(lw.attn_output, d_block_out_, static_cast<int>(d_model), tot_ni, q_dim);
        run_ffn_block(il, total_n);
    }

    // 5. Output norm + lm_head per branch (each branch n_b <= max_verify_n = 8 fits W8_ROW TILE_N=8).
    const auto head_tier = static_cast<goss::GossTier>(weights_.output.desc.tier);
    for (uint32_t b = 0; b < n_branches; ++b) {
        const size_t off   = tok_offs[b];
        const uint32_t nb  = reqs[b].n;
        float * out_h      = d_hidden_    + off * d_model;
        const float * out_b = d_block_out_ + off * d_model;
        switch (head_mode_) {
            case HeadMode::W8_ROW:
                goss::goss_launch_add_output_norm_a8(
                    out_h, out_b, static_cast<const float *>(weights_.output_norm.data),
                    d_alo_, d_da_, static_cast<int>(nb), static_cast<int>(d_model), stream_compute_);
                goss::goss_launch_lm_head_n(
                    head_tier, weights_.output.data, weights_.output.scale,
                    d_alo_, nullptr, d_da_, d_logits_,
                    static_cast<int>(h.vocab_size), static_cast<int>(nb), static_cast<int>(d_model), stream_compute_);
                break;
            case HeadMode::W4_UNROT:
                goss::goss_launch_add_output_norm_a8_split(
                    out_h, out_b, static_cast<const float *>(weights_.output_norm.data),
                    d_ahi_, d_alo_, d_da_, static_cast<int>(nb), static_cast<int>(d_model), stream_compute_);
                goss::goss_launch_lm_head_n(
                    head_tier, weights_.output.data, weights_.output.scale,
                    d_ahi_, d_alo_, d_da_, d_logits_,
                    static_cast<int>(h.vocab_size), static_cast<int>(nb), static_cast<int>(d_model), stream_compute_);
                break;
            case HeadMode::W4_H1024:
                goss::goss_launch_add_rmsnorm_h1024_a8_split(
                    out_h, out_b, static_cast<const float *>(weights_.output_norm.data),
                    d_ahi_, d_alo_, d_da_, static_cast<int>(nb), static_cast<int>(d_model), h.h_seed, stream_compute_);
                goss::goss_launch_lm_head_n(
                    head_tier, weights_.output.data, weights_.output.scale,
                    d_ahi_, d_alo_, d_da_, d_logits_,
                    static_cast<int>(h.vocab_size), static_cast<int>(nb), static_cast<int>(d_model), stream_compute_);
                break;
        }
        if (reqs[b].h_logits_out != nullptr) {
            HIP_CHECK(hipMemcpyAsync(reqs[b].h_logits_out, d_logits_,
                                     static_cast<size_t>(nb) * h.vocab_size * sizeof(float),
                                     hipMemcpyDeviceToHost, stream_compute_));
            HIP_CHECK(hipStreamSynchronize(stream_compute_));
        }
    }
    HIP_CHECK(hipStreamSynchronize(stream_compute_));
}

} // namespace goss2
