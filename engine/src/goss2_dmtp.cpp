// SPDX-License-Identifier: MIT
#include "goss2_dmtp.hpp"
#include "goss2_kernels.hpp"
#include "kernels_fused.hpp"
#include "kernels_linear.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace goss2 {
namespace {

inline size_t align256_sz(size_t n) noexcept {
    return (n + 255u) & ~size_t(255u);
}

struct DmtpBufferSizes {
    uint32_t kv_ring_slots = 0;
    size_t   per_kv_b      = 0;
    size_t   kv_arena_b    = 0;
    size_t   fc_b = 0, a8_b = 0, da_b = 0, inj_kv_b = 0, tgt_io_b = 0;
    size_t   h_b = 0, dyn_b = 0, q_b = 0, kv_tmp_b = 0, ffn_b = 0, block_union_b = 0;
    size_t   res_r_b = 0, res_z_b = 0, sel_tk = 0, gate_b = 0, cand_b = 0;
    size_t   unary_b = 0, scores_b = 0, tkv_b = 0, tki_b = 0;
    size_t   scratch_b     = 0;
};

DmtpBufferSizes compute_dmtp_buffer_sizes(const G2dmHeader & hdr, uint32_t max_ub) noexcept {
    DmtpBufferSizes s{};
    const uint32_t d_m    = hdr.d_model;
    const uint32_t d_tgt  = hdr.target_d_model;
    const uint32_t q_dim  = hdr.n_heads * hdr.head_dim;
    const uint32_t kv_dim = hdr.n_kv_heads * hdr.head_dim;
    const uint32_t dyn_dim = (hdr.conv_group_size > 0u)
                           ? (2u * hdr.conv_kernel_size * (d_m / hdr.conv_group_size))
                           : 0u;

    s.kv_ring_slots = ((hdr.swa_window + max_ub + 7u) / 8u) * 8u;
    s.per_kv_b      = align256_sz(size_t(hdr.n_kv_heads) * s.kv_ring_slots * hdr.head_dim * sizeof(__half));
    s.kv_arena_b    = size_t(hdr.n_layers) * 2u * s.per_kv_b;

    const size_t max_k = std::max<size_t>({d_tgt, d_m, hdr.d_ff, q_dim});
    s.fc_b     = align256_sz(size_t(max_ub) * d_m * sizeof(float));
    s.a8_b     = align256_sz(size_t(max_ub) * (max_k / 8u) * sizeof(int32_t));
    s.da_b     = align256_sz(size_t(max_ub) * sizeof(float));
    s.inj_kv_b = align256_sz(64u * kv_dim * sizeof(float));
    s.tgt_io_b = (d_m != d_tgt) ? align256_sz(size_t(Goss2DmtpDrafter::kMaxBlock) * d_tgt * sizeof(float)) : 0u;

    s.h_b      = align256_sz(size_t(Goss2DmtpDrafter::kMaxBlock) * d_m * sizeof(float));
    s.dyn_b    = align256_sz(size_t(Goss2DmtpDrafter::kMaxBlock) * std::max<size_t>(1280u, dyn_dim) * sizeof(float));
    s.q_b      = align256_sz(size_t(Goss2DmtpDrafter::kMaxBlock) * q_dim * sizeof(float));
    s.kv_tmp_b = align256_sz(size_t(Goss2DmtpDrafter::kMaxBlock) * kv_dim * sizeof(float));
    s.ffn_b    = align256_sz(size_t(Goss2DmtpDrafter::kMaxBlock) * hdr.d_ff * sizeof(float));
    s.res_r_b  = align256_sz(size_t(d_tgt) * sizeof(float));
    s.res_z_b  = align256_sz(std::max<size_t>(256u, hdr.mtp_prefix_rank) * sizeof(float));
    const size_t sel_rk = std::max<size_t>(256u, hdr.selector_rank);
    s.sel_tk   = std::max<size_t>(16u, hdr.selector_top_k);
    s.gate_b   = align256_sz(size_t(Goss2DmtpDrafter::kMaxBlock) * sel_rk * sizeof(float));
    s.cand_b   = align256_sz(size_t(Goss2DmtpDrafter::kMaxBlock) * s.sel_tk * sizeof(int32_t));
    s.unary_b  = align256_sz(size_t(Goss2DmtpDrafter::kMaxBlock) * s.sel_tk * sizeof(float));
    s.scores_b = align256_sz(size_t(Goss2DmtpDrafter::kMaxBlock) * s.sel_tk * s.sel_tk * sizeof(float));
    s.tkv_b    = align256_sz(size_t(Goss2DmtpDrafter::kMaxBlock) * 64u * 16u * sizeof(float));
    s.tki_b    = align256_sz(size_t(Goss2DmtpDrafter::kMaxBlock) * 64u * 16u * sizeof(int32_t));

    s.block_union_b = std::max(s.q_b + 2u * s.kv_tmp_b + s.q_b, 3u * s.ffn_b);
    s.scratch_b = 2u * s.fc_b + 2u * s.a8_b + s.da_b + 2u * s.inj_kv_b + s.tgt_io_b
                + 3u * s.h_b + s.dyn_b + s.block_union_b
                + s.res_r_b + s.res_z_b + s.gate_b + s.cand_b + s.unary_b + s.scores_b + s.tkv_b + s.tki_b;
    return s;
}

size_t read_and_validate_g2dm_header(const std::string & g2dm_path, uint32_t max_ub,
                                     G2dmHeader & hdr, std::ifstream * out_stream = nullptr) {
    if (max_ub < Goss2DmtpDrafter::kMaxBlock || max_ub > 1024u) {
        throw std::runtime_error("Goss2DmtpDrafter invalid max_ub");
    }
    std::ifstream f(g2dm_path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Goss2DmtpDrafter cannot open " + g2dm_path);
    const size_t fsize = static_cast<size_t>(f.tellg());
    if (fsize <= sizeof(G2dmHeader)) {
        throw std::runtime_error("Goss2DmtpDrafter truncated file " + g2dm_path);
    }
    f.seekg(0);
    if (!f.read(reinterpret_cast<char *>(&hdr), sizeof(hdr))) {
        throw std::runtime_error("Goss2DmtpDrafter failed reading header");
    }
    if (hdr.magic != kG2dmMagic || hdr.version != kG2dmVersion ||
        hdr.file_bytes != fsize || hdr.dir_offset != sizeof(G2dmHeader) ||
        hdr.n_layers == 0u || hdr.n_taps == 0u || hdr.n_taps > Goss2DmtpDrafter::kMaxTaps ||
        hdr.d_model == 0u || hdr.target_d_model == 0u || hdr.d_model > hdr.target_d_model ||
        (hdr.d_model != hdr.target_d_model && (hdr.flags & kG2dmFlagNarrowProj) == 0u) ||
        (hdr.d_model % 256u) != 0u || (hdr.target_d_model % 256u) != 0u || (hdr.d_ff % 256u) != 0u ||
        hdr.head_dim != 128u || hdr.block_size == 0u || hdr.block_size > Goss2DmtpDrafter::kMaxBlock ||
        hdr.n_entries == 0u) {
        throw std::runtime_error("Goss2DmtpDrafter unsupported header in " + g2dm_path);
    }
    const size_t dir_bytes = static_cast<size_t>(hdr.n_entries) * sizeof(G2dmDirEntry);
    if (hdr.payload_offset < sizeof(G2dmHeader) + dir_bytes ||
        (hdr.payload_offset % 256u) != 0u || hdr.payload_offset >= fsize) {
        throw std::runtime_error("Goss2DmtpDrafter invalid directory bounds in " + g2dm_path);
    }
    if (out_stream != nullptr) *out_stream = std::move(f);
    return fsize - static_cast<size_t>(hdr.payload_offset);
}

#ifndef HIP_CHECK
#define HIP_CHECK(expr)                                                                     \
    do {                                                                                    \
        hipError_t err__ = (expr);                                                          \
        if (err__ != hipSuccess) {                                                          \
            std::fprintf(stderr, "HIP error %d (%s) at %s:%d\n", static_cast<int>(err__),   \
                         hipGetErrorString(err__), __FILE__, __LINE__);                     \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)
#endif

} // namespace

uint64_t Goss2DmtpDrafter::estimate_vram_bytes(const std::string & g2dm_path, uint32_t max_ub, G2dmHeader * out_hdr) {
    G2dmHeader hdr{};
    const size_t weights_b = read_and_validate_g2dm_header(g2dm_path, max_ub, hdr);
    const DmtpBufferSizes s = compute_dmtp_buffer_sizes(hdr, max_ub);
    if (out_hdr != nullptr) *out_hdr = hdr;
    return static_cast<uint64_t>(weights_b) + s.kv_arena_b + s.scratch_b;
}

void Goss2DmtpDrafter::init(const std::string & g2dm_path, uint32_t max_ub) {
    release();
    max_ub_ = max_ub;

    std::ifstream f;
    weights_bytes_ = read_and_validate_g2dm_header(g2dm_path, max_ub, hdr_, &f);
    const size_t fsize = static_cast<size_t>(hdr_.file_bytes);
    const size_t dir_bytes = static_cast<size_t>(hdr_.n_entries) * sizeof(G2dmDirEntry);

    std::vector<G2dmDirEntry> dir(hdr_.n_entries);
    if (!f.read(reinterpret_cast<char *>(dir.data()), dir_bytes)) {
        throw std::runtime_error("Goss2DmtpDrafter::init failed reading directory");
    }

    std::unordered_map<std::string, G2dmDirEntry> by_name;
    by_name.reserve(dir.size());
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    spans.reserve(dir.size() * 2u);
    for (const auto & e : dir) {
        const auto end = std::find(std::begin(e.name), std::end(e.name), '\0');
        const std::string nm(e.name, static_cast<size_t>(end - e.name));
        if (e.data_offset < hdr_.payload_offset || (e.data_offset % 256u) != 0u ||
            e.data_offset > fsize || e.data_size == 0u || e.data_size > fsize - e.data_offset) {
            throw std::runtime_error("Goss2DmtpDrafter::init bad data range for " + nm);
        }
        spans.emplace_back(e.data_offset, e.data_offset + e.data_size);
        if (e.scale_size > 0u) {
            if (e.scale_offset < hdr_.payload_offset || (e.scale_offset % 256u) != 0u ||
                e.scale_offset > fsize || e.scale_size > fsize - e.scale_offset) {
                throw std::runtime_error("Goss2DmtpDrafter::init bad scale range for " + nm);
            }
            spans.emplace_back(e.scale_offset, e.scale_offset + e.scale_size);
        }
        if (!by_name.emplace(nm, e).second) {
            throw std::runtime_error("Goss2DmtpDrafter::init duplicate entry " + nm);
        }
    }
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1u; i < spans.size(); ++i) {
        if (spans[i - 1u].second > spans[i].first) {
            throw std::runtime_error("Goss2DmtpDrafter::init overlapping payload entries");
        }
    }

    weights_bytes_ = fsize - static_cast<size_t>(hdr_.payload_offset);
    std::vector<uint8_t> payload(weights_bytes_);
    f.seekg(static_cast<std::streamoff>(hdr_.payload_offset));
    if (!f.read(reinterpret_cast<char *>(payload.data()), weights_bytes_)) {
        throw std::runtime_error("Goss2DmtpDrafter::init failed reading payload");
    }

    HIP_CHECK(hipMalloc(&d_weights_, weights_bytes_));
    HIP_CHECK(hipMemcpy(d_weights_, payload.data(), weights_bytes_, hipMemcpyHostToDevice));
    uint8_t * wbase = static_cast<uint8_t *>(d_weights_);

    auto get_entry = [&](const std::string & nm) -> const G2dmDirEntry & {
        const auto it = by_name.find(nm);
        if (it == by_name.end()) {
            throw std::runtime_error("Goss2DmtpDrafter::init missing tensor " + nm);
        }
        return it->second;
    };
    auto ptr_at = [&](uint64_t off) -> const void * {
        return wbase + (off - hdr_.payload_offset);
    };
    auto bind_w4 = [&](const std::string & nm, uint32_t rows, uint32_t cols) -> G2dmW4View {
        const auto & e = get_entry(nm);
        if (e.kind != kG2dmKindW4G256 || e.rows != rows || e.cols != cols ||
            e.data_size != size_t(rows) * (cols / 8u) * sizeof(int32_t) ||
            e.scale_size != size_t(cols / 256u) * rows * sizeof(__half)) {
            throw std::runtime_error("Goss2DmtpDrafter::init W4 shape/size mismatch for " + nm);
        }
        return {static_cast<const int32_t *>(ptr_at(e.data_offset)),
                static_cast<const __half *>(ptr_at(e.scale_offset)),
                static_cast<int>(rows), static_cast<int>(cols)};
    };
    auto bind_f32 = [&](const std::string & nm, size_t elems) -> const float * {
        const auto & e = get_entry(nm);
        if (e.kind != kG2dmKindF32 || e.data_size != elems * sizeof(float)) {
            throw std::runtime_error("Goss2DmtpDrafter::init F32 size mismatch for " + nm);
        }
        return static_cast<const float *>(ptr_at(e.data_offset));
    };
    auto bind_f16 = [&](const std::string & nm, uint32_t rows, uint32_t cols) -> const __half * {
        const auto & e = get_entry(nm);
        if (e.kind != kG2dmKindF16 || e.rows != rows || e.cols != cols ||
            e.data_size != size_t(rows) * cols * sizeof(__half)) {
            throw std::runtime_error("Goss2DmtpDrafter::init F16 shape/size mismatch for " + nm);
        }
        return static_cast<const __half *>(ptr_at(e.data_offset));
    };

    const uint32_t d_m   = hdr_.d_model;
    const uint32_t d_tgt = hdr_.target_d_model;
    const uint32_t q_dim = hdr_.n_heads * hdr_.head_dim;
    const uint32_t kv_dim = hdr_.n_kv_heads * hdr_.head_dim;

    w_enc_norm_    = bind_f32("enc_output_norm", d_m);
    w_output_norm_ = bind_f32("output_norm", d_m);
    if (is_narrow()) {
        w_embed_proj_ = bind_w4("embed_proj", d_m, d_tgt);
        w_head_proj_  = bind_w4("head_proj", d_tgt, d_m);
        w_head_norm_  = bind_f32("head_norm", d_tgt);
    }
    for (uint32_t s = 0u; s < hdr_.n_taps; ++s) {
        fc_taps_[s] = bind_w4("fc_tap." + std::to_string(s), d_m, d_tgt);
    }
    if (has_selector()) {
        w_sel_hidden_ = bind_w4("selector_hidden", hdr_.selector_rank, d_m);
        w_sel_prev_   = bind_w4("selector_prev", hdr_.vocab_size, hdr_.selector_rank);
        w_sel_next_   = bind_w4("selector_next", hdr_.vocab_size, hdr_.selector_rank);
    }
    if (has_t1_residual()) {
        w_mtp_down_ = bind_f16("mtp_down", hdr_.mtp_prefix_rank, d_tgt);
        w_mtp_up_t_ = bind_f16("mtp_up_t", hdr_.mtp_prefix_rank, d_m);
    }

    const uint32_t dyn_dim = (hdr_.conv_group_size > 0u)
                           ? (2u * hdr_.conv_kernel_size * (d_m / hdr_.conv_group_size))
                           : 0u;
    const size_t conv_base_elems = 2ull * hdr_.conv_kernel_size * d_m;

    layers_.resize(hdr_.n_layers);
    for (uint32_t il = 0u; il < hdr_.n_layers; ++il) {
        const std::string p = "l" + std::to_string(il) + ".";
        auto & lw = layers_[il];
        lw.attn_norm   = bind_f32(p + "attn_norm", d_m);
        lw.attn_q      = bind_w4(p + "attn_q", q_dim, d_m);
        lw.attn_k      = bind_w4(p + "attn_k", kv_dim, d_m);
        lw.attn_v      = bind_w4(p + "attn_v", kv_dim, d_m);
        lw.attn_q_norm = bind_f32(p + "attn_q_norm", hdr_.head_dim);
        lw.attn_k_norm = bind_f32(p + "attn_k_norm", hdr_.head_dim);
        lw.attn_output = bind_w4(p + "attn_output", d_m, q_dim);
        lw.ffn_norm    = bind_f32(p + "ffn_norm", d_m);
        lw.ffn_gate    = bind_w4(p + "ffn_gate", hdr_.d_ff, d_m);
        lw.ffn_up      = bind_w4(p + "ffn_up", hdr_.d_ff, d_m);
        lw.ffn_down    = bind_w4(p + "ffn_down", d_m, hdr_.d_ff);
        if (has_conv()) {
            lw.attn_conv_base = bind_f32(p + "attn_conv_base", conv_base_elems);
            lw.attn_conv_proj = bind_w4(p + "attn_conv_proj", dyn_dim, d_m);
            lw.ffn_conv_base  = bind_f32(p + "ffn_conv_base", conv_base_elems);
            lw.ffn_conv_proj  = bind_w4(p + "ffn_conv_proj", dyn_dim, d_m);
        }
    }

    // 2. O(1) Circular SWA KV Ring (sized >= swa_window + max_ub, multiple of 8).
    const DmtpBufferSizes s = compute_dmtp_buffer_sizes(hdr_, max_ub_);
    kv_ring_slots_ = s.kv_ring_slots;
    kv_arena_bytes_ = s.kv_arena_b;
    HIP_CHECK(hipMalloc(&d_kv_arena_, kv_arena_bytes_));
    HIP_CHECK(hipMemset(d_kv_arena_, 0, kv_arena_bytes_));
    kv_k_.resize(hdr_.n_layers);
    kv_v_.resize(hdr_.n_layers);
    uint8_t * kp = static_cast<uint8_t *>(d_kv_arena_);
    for (uint32_t il = 0u; il < hdr_.n_layers; ++il) {
        kv_k_[il] = reinterpret_cast<__half *>(kp); kp += s.per_kv_b;
        kv_v_[il] = reinterpret_cast<__half *>(kp); kp += s.per_kv_b;
    }

    // 3. Dedicated scratch arena (never aliases Goss2Spine scratch during prefill tap callbacks).
    scratch_bytes_ = s.scratch_b;
    HIP_CHECK(hipMalloc(&d_scratch_, scratch_bytes_));
    uint8_t * sp = static_cast<uint8_t *>(d_scratch_);
    d_fc_out_       = reinterpret_cast<float *>(sp);   sp += s.fc_b;
    d_fc_tmp_       = reinterpret_cast<float *>(sp);   sp += s.fc_b;
    d_a8_hi_        = reinterpret_cast<int32_t *>(sp); sp += s.a8_b;
    d_a8_lo_        = reinterpret_cast<int32_t *>(sp); sp += s.a8_b;
    d_da_           = reinterpret_cast<float *>(sp);   sp += s.da_b;
    d_inj_k_        = reinterpret_cast<float *>(sp);   sp += s.inj_kv_b;
    d_inj_v_        = reinterpret_cast<float *>(sp);   sp += s.inj_kv_b;
    d_tgt_io_       = is_narrow() ? reinterpret_cast<float *>(sp) : nullptr;
    sp += s.tgt_io_b;

    d_h_            = reinterpret_cast<float *>(sp);   sp += s.h_b;
    d_norm_         = reinterpret_cast<float *>(sp);   sp += s.h_b;
    d_conv_         = reinterpret_cast<float *>(sp);   sp += s.h_b;
    d_dyn_          = reinterpret_cast<float *>(sp);   sp += s.dyn_b;

    uint8_t * up    = sp;
    d_q_            = reinterpret_cast<float *>(up);   up += s.q_b;
    d_k_            = reinterpret_cast<float *>(up);   up += s.kv_tmp_b;
    d_v_            = reinterpret_cast<float *>(up);   up += s.kv_tmp_b;
    d_attn_out_     = reinterpret_cast<float *>(up);

    up              = sp;
    d_ffn_gate_     = reinterpret_cast<float *>(up);   up += s.ffn_b;
    d_ffn_up_       = reinterpret_cast<float *>(up);   up += s.ffn_b;
    d_ffn_act_      = reinterpret_cast<float *>(up);
    sp += s.block_union_b;

    d_res_rms_      = reinterpret_cast<float *>(sp);   sp += s.res_r_b;
    d_res_z_        = reinterpret_cast<float *>(sp);   sp += s.res_z_b;
    d_gate_         = reinterpret_cast<float *>(sp);   sp += s.gate_b;
    d_cand_         = reinterpret_cast<int32_t *>(sp); sp += s.cand_b;
    d_unary_        = reinterpret_cast<float *>(sp);   sp += s.unary_b;
    d_scores_       = reinterpret_cast<float *>(sp);   sp += s.scores_b;
    d_topk_tmp_val_ = reinterpret_cast<float *>(sp);   sp += s.tkv_b;
    d_topk_tmp_id_  = reinterpret_cast<int32_t *>(sp);

    HIP_CHECK(hipHostMalloc(&h_cand_,   size_t(kMaxBlock) * s.sel_tk * sizeof(int32_t), hipHostMallocDefault));
    HIP_CHECK(hipHostMalloc(&h_scores_, size_t(kMaxBlock) * s.sel_tk * s.sel_tk * sizeof(float), hipHostMallocDefault));

    total_vram_bytes_ = static_cast<uint64_t>(weights_bytes_) + kv_arena_bytes_ + scratch_bytes_;
    reset();
    initialized_ = true;
}

void Goss2DmtpDrafter::release() noexcept {
    if (h_cand_)     { (void)hipHostFree(h_cand_); h_cand_ = nullptr; }
    if (h_scores_)   { (void)hipHostFree(h_scores_); h_scores_ = nullptr; }
    if (d_scratch_)  { (void)hipFree(d_scratch_); d_scratch_ = nullptr; }
    if (d_kv_arena_) { (void)hipFree(d_kv_arena_); d_kv_arena_ = nullptr; }
    if (d_weights_)  { (void)hipFree(d_weights_); d_weights_ = nullptr; }
    kv_k_.clear();
    kv_v_.clear();
    layers_.clear();
    w_embed_proj_     = {};
    w_head_proj_      = {};
    w_head_norm_      = nullptr;
    d_tgt_io_         = nullptr;
    initialized_      = false;
    total_vram_bytes_ = 0;
    kv_len_           = 0;
    kv_start_pos_     = 0;
}

void Goss2DmtpDrafter::snapshot_kv(std::vector<uint8_t> & out, int32_t & kv_len_out,
                                   int32_t & kv_start_pos_out, hipStream_t stream) const {
    out.resize(kv_arena_bytes_);
    if (kv_arena_bytes_ > 0u && d_kv_arena_ != nullptr) {
        HIP_CHECK(hipStreamSynchronize(stream));
        HIP_CHECK(hipMemcpy(out.data(), d_kv_arena_, kv_arena_bytes_, hipMemcpyDeviceToHost));
    }
    kv_len_out       = kv_len_;
    kv_start_pos_out = kv_start_pos_;
}

void Goss2DmtpDrafter::restore_kv(const std::vector<uint8_t> & in, int32_t kv_len_in,
                                  int32_t kv_start_pos_in, hipStream_t stream) {
    if (in.size() != kv_arena_bytes_) {
        throw std::runtime_error("Goss2DmtpDrafter::restore_kv buffer size mismatch");
    }
    if (kv_arena_bytes_ > 0u) {
        HIP_CHECK(hipMemcpyAsync(d_kv_arena_, in.data(), kv_arena_bytes_, hipMemcpyHostToDevice, stream));
    }
    kv_len_       = kv_len_in;
    kv_start_pos_ = kv_start_pos_in;
}

void Goss2DmtpDrafter::inject_projected_chunk(uint32_t n, uint32_t pos_start, hipStream_t stream) {
    if (n == 0u) return;
    const int ni     = static_cast<int>(n);
    const int d_m    = static_cast<int>(hdr_.d_model);
    const int kv_dim = static_cast<int>(hdr_.n_kv_heads * hdr_.head_dim);

    goss2_launch_dflash_rmsnorm(d_fc_out_, w_enc_norm_, d_fc_out_, ni, d_m, hdr_.rms_eps, stream);
    for (uint32_t off = 0u; off < n; off += 64u) {
        const int sub = static_cast<int>(std::min<uint32_t>(64u, n - off));
        const float * inp = d_fc_out_ + static_cast<size_t>(off) * d_m;
        goss2_launch_quant_f32_to_a8_split(inp, nullptr, d_a8_hi_, d_a8_lo_, d_da_, sub, d_m, hdr_.rms_eps, stream);
        for (uint32_t il = 0u; il < hdr_.n_layers; ++il) {
            const auto & lw = layers_[il];
            goss::goss_launch_linear_w4_g256(
                lw.attn_k.w4, lw.attn_k.scales, d_a8_hi_, d_a8_lo_, d_da_, d_inj_k_,
                kv_dim, sub, d_m, stream);
            goss::goss_launch_linear_w4_g256(
                lw.attn_v.w4, lw.attn_v.scales, d_a8_hi_, d_a8_lo_, d_da_, d_inj_v_,
                kv_dim, sub, d_m, stream);
            goss2_launch_dflash_kv_norm_mrope_store_f16(
                d_inj_k_, d_inj_v_, lw.attn_k_norm, kv_k_[il], kv_v_[il],
                sub, static_cast<int>(hdr_.n_kv_heads), static_cast<int>(hdr_.head_dim),
                static_cast<int>(kv_ring_slots_), static_cast<int>(pos_start + off),
                hdr_.rope_theta, hdr_.rms_eps, stream);
        }
    }
    kv_len_       = static_cast<int32_t>(pos_start + n);
    kv_start_pos_ = std::max(kv_start_pos_, kv_len_ - static_cast<int32_t>(kv_ring_slots_));
}

DmtpTapHook Goss2DmtpDrafter::make_prefill_hook(uint32_t total_end_pos) {
    DmtpTapHook hook{};
    hook.min_pos = (total_end_pos > hdr_.swa_window) ? (total_end_pos - hdr_.swa_window) : 0u;
    hook.on_layer_tap = [this](const float * d_hidden, uint32_t n, uint32_t tap_slot,
                               uint32_t /*pos_start*/, hipStream_t stream) {
        const int ni    = static_cast<int>(n);
        const int d_tgt = static_cast<int>(hdr_.target_d_model);
        const int d_m   = static_cast<int>(hdr_.d_model);
        goss2_launch_quant_f32_to_a8_split(d_hidden, nullptr, d_a8_hi_, d_a8_lo_, d_da_,
                                           ni, d_tgt, hdr_.rms_eps, stream);
        float * dst = (tap_slot == 0u) ? d_fc_out_ : d_fc_tmp_;
        goss::goss_launch_linear_w4_g256(
            fc_taps_[tap_slot].w4, fc_taps_[tap_slot].scales,
            d_a8_hi_, d_a8_lo_, d_da_, dst, d_m, ni, d_tgt, stream);
        if (tap_slot > 0u) {
            goss::goss_launch_vec_add_inplace(d_fc_out_, d_fc_tmp_, static_cast<size_t>(n) * d_m, stream);
        }
    };
    hook.on_chunk_done = [this](uint32_t n, uint32_t pos_start, hipStream_t stream) {
        inject_projected_chunk(n, pos_start, stream);
    };
    hook.on_chunk_skipped = [this](uint32_t n, uint32_t pos_start) {
        kv_len_       = static_cast<int32_t>(pos_start + n);
        kv_start_pos_ = std::max(kv_start_pos_, kv_len_);
    };
    return hook;
}

void Goss2DmtpDrafter::inject_verify_taps(const Goss2Spine & spine, uint32_t k_accept, uint32_t pos_start) {
    if (!initialized_ || k_accept == 0u) return;
    if (k_accept > max_ub_) {
        throw std::runtime_error("Goss2DmtpDrafter::inject_verify_taps k_accept > max_ub");
    }
    hipStream_t stream = spine.compute_stream();
    const int ni    = static_cast<int>(k_accept);
    const int d_tgt = static_cast<int>(hdr_.target_d_model);
    const int d_m   = static_cast<int>(hdr_.d_model);

    for (uint32_t s = 0u; s < hdr_.n_taps; ++s) {
        const float * tap = spine.dmtp_tap(s);
        if (tap == nullptr) {
            throw std::runtime_error("Goss2DmtpDrafter::inject_verify_taps missing spine DMTP tap");
        }
        goss2_launch_quant_f32_to_a8_split(tap, nullptr, d_a8_hi_, d_a8_lo_, d_da_,
                                           ni, d_tgt, hdr_.rms_eps, stream);
        float * dst = (s == 0u) ? d_fc_out_ : d_fc_tmp_;
        goss::goss_launch_linear_w4_g256(
            fc_taps_[s].w4, fc_taps_[s].scales,
            d_a8_hi_, d_a8_lo_, d_da_, dst, d_m, ni, d_tgt, stream);
        if (s > 0u) {
            goss::goss_launch_vec_add_inplace(d_fc_out_, d_fc_tmp_, static_cast<size_t>(k_accept) * d_m, stream);
        }
    }
    inject_projected_chunk(k_accept, pos_start, stream);
}

void Goss2DmtpDrafter::run_block_forward_and_select(Goss2Spine & spine, uint32_t n_block, uint32_t n_pred,
                                                    uint32_t pred_slot_offset, int32_t selector_anchor_tok,
                                                    uint32_t pos0, int32_t * out_toks,
                                                    float * out_p_surv) {
    hipStream_t stream = spine.compute_stream();
    const int nb     = static_cast<int>(n_block);
    const int np     = static_cast<int>(n_pred);
    const int d_m    = static_cast<int>(hdr_.d_model);
    const int d_ff   = static_cast<int>(hdr_.d_ff);
    const int q_dim  = static_cast<int>(hdr_.n_heads * hdr_.head_dim);
    const int kv_dim = static_cast<int>(hdr_.n_kv_heads * hdr_.head_dim);
    const int dyn_dim = (hdr_.conv_group_size > 0u)
                      ? static_cast<int>(2u * hdr_.conv_kernel_size * (hdr_.d_model / hdr_.conv_group_size))
                      : 0;

    for (uint32_t il = 0u; il < hdr_.n_layers; ++il) {
        const auto & lw = layers_[il];
        const float * attn_in = d_norm_;
        if (has_conv()) {
            goss2_launch_dflash_rmsnorm(d_h_, lw.attn_norm, d_norm_, nb, d_m, hdr_.rms_eps, stream);
            goss2_launch_quant_f32_to_a8_split(d_norm_, nullptr, d_a8_hi_, d_a8_lo_, d_da_, nb, d_m, hdr_.rms_eps, stream);
            goss::goss_launch_linear_w4_g256(
                lw.attn_conv_proj.w4, lw.attn_conv_proj.scales,
                d_a8_hi_, d_a8_lo_, d_da_, d_dyn_, dyn_dim, nb, d_m, stream);
            goss2_launch_dflash2_conv(
                d_norm_, d_dyn_, lw.attn_conv_base, d_conv_,
                nb, d_m, static_cast<int>(hdr_.conv_kernel_size), static_cast<int>(hdr_.conv_group_size), nb, 0, stream);
            attn_in = d_conv_;
        } else {
            goss2_launch_dflash_rmsnorm(d_h_, lw.attn_norm, d_norm_, nb, d_m, hdr_.rms_eps, stream);
        }

        goss2_launch_quant_f32_to_a8_split(attn_in, nullptr, d_a8_hi_, d_a8_lo_, d_da_, nb, d_m, hdr_.rms_eps, stream);
        goss::goss_launch_linear_w4_g256_qkv_smalln(
            lw.attn_q.w4, lw.attn_q.scales, d_q_, q_dim,
            lw.attn_k.w4, lw.attn_k.scales, d_k_, kv_dim,
            lw.attn_v.w4, lw.attn_v.scales, d_v_, kv_dim,
            d_a8_hi_, d_a8_lo_, d_da_, nb, d_m, stream);

        goss2_launch_dflash_qk_norm_mrope(
            d_q_, d_k_, lw.attn_q_norm, lw.attn_k_norm,
            nb, static_cast<int>(hdr_.n_heads), static_cast<int>(hdr_.n_kv_heads),
            static_cast<int>(hdr_.head_dim), static_cast<int>(pos0), hdr_.rope_theta, hdr_.rms_eps, stream);

        goss2_launch_dflash_swa_attn(
            d_q_, d_k_, d_v_, kv_k_[il], kv_v_[il], d_attn_out_,
            nb, static_cast<int>(hdr_.n_heads), static_cast<int>(hdr_.n_kv_heads),
            static_cast<int>(hdr_.head_dim), static_cast<int>(kv_ring_slots_),
            kv_start_pos_, kv_len_, static_cast<int>(pos0), static_cast<int>(hdr_.swa_window), stream);

        goss2_launch_quant_f32_to_a8_split(d_attn_out_, nullptr, d_a8_hi_, d_a8_lo_, d_da_, nb, q_dim, hdr_.rms_eps, stream);
        goss::goss_launch_linear_w4_g256(
            lw.attn_output.w4, lw.attn_output.scales,
            d_a8_hi_, d_a8_lo_, d_da_, d_norm_, d_m, nb, q_dim, stream);
        if (has_conv()) {
            goss2_launch_dflash2_conv_add(
                d_norm_, d_dyn_, lw.attn_conv_base, d_h_, d_h_,
                nb, d_m, static_cast<int>(hdr_.conv_kernel_size), static_cast<int>(hdr_.conv_group_size), nb, 1, stream);
        } else {
            goss::goss_launch_vec_add_inplace(d_h_, d_norm_, static_cast<size_t>(n_block) * hdr_.d_model, stream);
        }

        const float * ffn_in = d_norm_;
        if (has_conv()) {
            goss2_launch_dflash_rmsnorm(d_h_, lw.ffn_norm, d_norm_, nb, d_m, hdr_.rms_eps, stream);
            goss2_launch_quant_f32_to_a8_split(d_norm_, nullptr, d_a8_hi_, d_a8_lo_, d_da_, nb, d_m, hdr_.rms_eps, stream);
            goss::goss_launch_linear_w4_g256(
                lw.ffn_conv_proj.w4, lw.ffn_conv_proj.scales,
                d_a8_hi_, d_a8_lo_, d_da_, d_dyn_, dyn_dim, nb, d_m, stream);
            goss2_launch_dflash2_conv(
                d_norm_, d_dyn_, lw.ffn_conv_base, d_conv_,
                nb, d_m, static_cast<int>(hdr_.conv_kernel_size), static_cast<int>(hdr_.conv_group_size), nb, 0, stream);
            ffn_in = d_conv_;
        } else {
            goss2_launch_dflash_rmsnorm(d_h_, lw.ffn_norm, d_norm_, nb, d_m, hdr_.rms_eps, stream);
        }

        goss2_launch_quant_f32_to_a8_split(ffn_in, nullptr, d_a8_hi_, d_a8_lo_, d_da_, nb, d_m, hdr_.rms_eps, stream);
        goss::goss_launch_linear_w4_g256_dual_smalln(
            lw.ffn_gate.w4, lw.ffn_gate.scales, d_ffn_gate_,
            lw.ffn_up.w4,   lw.ffn_up.scales,   d_ffn_up_,
            d_a8_hi_, d_a8_lo_, d_da_, d_ff, nb, d_m, stream);
        goss2_launch_dflash_swiglu(d_ffn_gate_, d_ffn_up_, d_ffn_act_, nb, d_ff, stream);
        goss2_launch_quant_f32_to_a8_split(d_ffn_act_, nullptr, d_a8_hi_, d_a8_lo_, d_da_, nb, d_ff, hdr_.rms_eps, stream);
        goss::goss_launch_linear_w4_g256(
            lw.ffn_down.w4, lw.ffn_down.scales,
            d_a8_hi_, d_a8_lo_, d_da_, d_norm_, d_m, nb, d_ff, stream);
        if (has_conv()) {
            goss2_launch_dflash2_conv_add(
                d_norm_, d_dyn_, lw.ffn_conv_base, d_h_, d_h_,
                nb, d_m, static_cast<int>(hdr_.conv_kernel_size), static_cast<int>(hdr_.conv_group_size), nb, 1, stream);
        } else {
            goss::goss_launch_vec_add_inplace(d_h_, d_norm_, static_cast<size_t>(n_block) * hdr_.d_model, stream);
        }
    }

    const float * d_pred_h = d_h_ + static_cast<size_t>(pred_slot_offset) * hdr_.d_model;
    float * d_logits       = spine.device_logits_mut();
    if (is_narrow()) {
        goss2_launch_dflash_rmsnorm(d_pred_h, w_output_norm_, d_norm_, np, d_m, hdr_.rms_eps, stream);
        goss2_launch_quant_f32_to_a8_split(d_norm_, nullptr, d_a8_hi_, d_a8_lo_, d_da_, np, d_m, hdr_.rms_eps, stream);
        goss::goss_launch_linear_w4_g256(
            w_head_proj_.w4, w_head_proj_.scales,
            d_a8_hi_, d_a8_lo_, d_da_, d_tgt_io_, static_cast<int>(hdr_.target_d_model), np, d_m, stream);
        spine.run_shared_lm_head_from_hidden(d_tgt_io_, w_head_norm_, n_pred, d_logits, stream);
    } else {
        spine.run_shared_lm_head_from_hidden(d_pred_h, w_output_norm_, n_pred, d_logits, stream);
    }

    if (has_selector()) {
        if (!is_narrow()) {
            goss2_launch_dflash_rmsnorm(d_pred_h, w_output_norm_, d_norm_, np, d_m, hdr_.rms_eps, stream);
            goss2_launch_quant_f32_to_a8_split(d_norm_, nullptr, d_a8_hi_, d_a8_lo_, d_da_, np, d_m, hdr_.rms_eps, stream);
        }
        goss::goss_launch_linear_w4_g256(
            w_sel_hidden_.w4, w_sel_hidden_.scales,
            d_a8_hi_, d_a8_lo_, d_da_, d_gate_, static_cast<int>(hdr_.selector_rank), np, d_m, stream);
        goss2_launch_dflash_topk16(
            d_logits, d_cand_, d_unary_, d_topk_tmp_val_, d_topk_tmp_id_,
            np, static_cast<int>(hdr_.vocab_size), stream);
        goss2_launch_dflash_selector_score_w4_g256(
            w_sel_prev_.w4, w_sel_prev_.scales,
            w_sel_next_.w4, w_sel_next_.scales,
            d_gate_, d_cand_, d_unary_, d_scores_,
            np, static_cast<int>(hdr_.selector_rank), static_cast<int>(hdr_.selector_top_k),
            selector_anchor_tok, stream);

        const uint32_t top_k = hdr_.selector_top_k;
        HIP_CHECK(hipMemcpyAsync(h_cand_, d_cand_,
                                 static_cast<size_t>(n_pred) * top_k * sizeof(int32_t),
                                 hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipMemcpyAsync(h_scores_, d_scores_,
                                 static_cast<size_t>(n_pred) * top_k * top_k * sizeof(float),
                                 hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));

        uint32_t pred = 0u;
        double surv = 1.0;
        for (uint32_t pos = 0u; pos < n_pred; ++pos) {
            const float * sc = h_scores_ + (static_cast<size_t>(pos) * top_k + pred) * top_k;
            uint32_t best_k = 0u;
            for (uint32_t k = 1u; k < top_k; ++k) {
                if (sc[k] > sc[best_k]) best_k = k;
            }
            if (out_p_surv != nullptr) {
                const float smax = sc[best_k];
                double sum_e = 0.0;
                for (uint32_t k = 0u; k < top_k; ++k) {
                    sum_e += std::exp(static_cast<double>(sc[k] - smax));
                }
                const double p1 = (sum_e > 0.0) ? (1.0 / sum_e) : 1.0;
                surv *= p1;
                out_p_surv[pos] = static_cast<float>(surv);
            }
            out_toks[pos] = h_cand_[static_cast<size_t>(pos) * top_k + best_k];
            pred = best_k;
        }
    } else {
        uint32_t * d_arg = reinterpret_cast<uint32_t *>(d_cand_);
        for (uint32_t pos = 0u; pos < n_pred; ++pos) {
            goss2_launch_argmax_f32(d_logits + static_cast<size_t>(pos) * hdr_.vocab_size,
                                    d_arg + pos, static_cast<int>(hdr_.vocab_size), stream);
        }
        HIP_CHECK(hipMemcpyAsync(h_cand_, d_arg, static_cast<size_t>(n_pred) * sizeof(uint32_t),
                                 hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        for (uint32_t pos = 0u; pos < n_pred; ++pos) {
            out_toks[pos] = h_cand_[pos];
            if (out_p_surv != nullptr) out_p_surv[pos] = 1.0f;
        }
    }
}

void Goss2DmtpDrafter::propose_greedy_dmtp(Goss2Spine & spine, int32_t anchor_tok, int32_t t1_tok,
                                           const float * d_h_mtp, uint32_t pos0, uint32_t n_cont,
                                           int32_t * out_cont_toks, bool apply_residual,
                                           float * out_p_surv) {
    if (!initialized_ || n_cont == 0u || 2u + n_cont > hdr_.block_size || out_cont_toks == nullptr) {
        throw std::runtime_error("Goss2DmtpDrafter::propose_greedy_dmtp invalid args");
    }
    hipStream_t stream = spine.compute_stream();
    const uint32_t n_block = 2u + n_cont;
    int32_t blk_toks[kMaxBlock]{};
    blk_toks[0] = anchor_tok;
    blk_toks[1] = t1_tok;
    for (uint32_t i = 2u; i < n_block; ++i) {
        blk_toks[i] = static_cast<int32_t>(hdr_.mask_token_id);
    }
    if (is_narrow()) {
        spine.lookup_embed_to_device(blk_toks, n_block, d_tgt_io_, stream);
        goss2_launch_quant_f32_to_a8_split(
            d_tgt_io_, nullptr, d_a8_hi_, d_a8_lo_, d_da_,
            static_cast<int>(n_block), static_cast<int>(hdr_.target_d_model), hdr_.rms_eps, stream);
        goss::goss_launch_linear_w4_g256(
            w_embed_proj_.w4, w_embed_proj_.scales,
            d_a8_hi_, d_a8_lo_, d_da_, d_h_,
            static_cast<int>(hdr_.d_model), static_cast<int>(n_block), static_cast<int>(hdr_.target_d_model), stream);
    } else {
        spine.lookup_embed_to_device(blk_toks, n_block, d_h_, stream);
    }

    if (has_t1_residual() && apply_residual && d_h_mtp != nullptr) {
        goss2_launch_dflash_rmsnorm(
            d_h_mtp, nullptr, d_res_rms_, 1, static_cast<int>(hdr_.target_d_model), hdr_.rms_eps, stream);
        goss2_launch_lora_down_fp16(
            d_res_rms_, w_mtp_down_, d_res_z_, 1,
            static_cast<int>(hdr_.mtp_prefix_rank), static_cast<int>(hdr_.target_d_model), stream);
        goss2_launch_lora_up_add_fp16(
            d_res_z_, w_mtp_up_t_, d_h_ + hdr_.d_model, 1.0f, 1,
            static_cast<int>(hdr_.d_model), static_cast<int>(hdr_.mtp_prefix_rank), stream);
    }

    run_block_forward_and_select(spine, n_block, n_cont, 2u, t1_tok, pos0, out_cont_toks, out_p_surv);
}

void Goss2DmtpDrafter::propose_greedy_dflash2(Goss2Spine & spine, int32_t anchor_tok, uint32_t pos0,
                                              uint32_t n_draft, int32_t * out_draft_toks,
                                              float * out_p_surv) {
    if (!initialized_ || n_draft == 0u || 1u + n_draft > hdr_.block_size || out_draft_toks == nullptr) {
        throw std::runtime_error("Goss2DmtpDrafter::propose_greedy_dflash2 invalid args");
    }
    hipStream_t stream = spine.compute_stream();
    const uint32_t n_block = 1u + n_draft;
    int32_t blk_toks[kMaxBlock]{};
    blk_toks[0] = anchor_tok;
    for (uint32_t i = 1u; i < n_block; ++i) {
        blk_toks[i] = static_cast<int32_t>(hdr_.mask_token_id);
    }
    if (is_narrow()) {
        spine.lookup_embed_to_device(blk_toks, n_block, d_tgt_io_, stream);
        goss2_launch_quant_f32_to_a8_split(
            d_tgt_io_, nullptr, d_a8_hi_, d_a8_lo_, d_da_,
            static_cast<int>(n_block), static_cast<int>(hdr_.target_d_model), hdr_.rms_eps, stream);
        goss::goss_launch_linear_w4_g256(
            w_embed_proj_.w4, w_embed_proj_.scales,
            d_a8_hi_, d_a8_lo_, d_da_, d_h_,
            static_cast<int>(hdr_.d_model), static_cast<int>(n_block), static_cast<int>(hdr_.target_d_model), stream);
    } else {
        spine.lookup_embed_to_device(blk_toks, n_block, d_h_, stream);
    }

    run_block_forward_and_select(spine, n_block, n_draft, 1u, anchor_tok, pos0, out_draft_toks, out_p_surv);
}

} // namespace goss2
