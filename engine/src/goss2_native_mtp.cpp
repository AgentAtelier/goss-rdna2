// SPDX-License-Identifier: MIT
#include "goss2_native_mtp.hpp"
#include "goss2_native_mtp_format.hpp"
#include "goss2_kernels.hpp"
#include "kernels_seq.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace goss2 {

namespace {

inline size_t align256_sz(size_t n) noexcept {
    return (n + 255u) & ~size_t(255u);
}

struct MtpBufferSizes {
    size_t kv_one_bytes = 0;
    size_t kv_bytes     = 0;
    size_t emb_b = 0, skip_b = 0, x_b = 0, hmtp_b = 0, hmtp_n_b = 0;
    size_t a8_b = 0, da_b = 0, qg_b = 0, ktmp_b = 0, vtmp_b = 0;
    size_t qrope_b = 0, attn_b = 0, proj_b = 0, gate_b = 0, up_b = 0;
    size_t logits_b = 0, argmax_b = 0;
    size_t work_bytes   = 0;
};

MtpBufferSizes compute_mtp_buffer_sizes(uint32_t vocab_size, uint32_t ring_len) noexcept {
    MtpBufferSizes s{};
    const size_t kv_half_elems = static_cast<size_t>(ring_len) * Goss2NativeMtp::kNKvHeads * Goss2NativeMtp::kHeadDim;
    s.kv_one_bytes = align256_sz(kv_half_elems * sizeof(__half));
    s.kv_bytes     = 2u * s.kv_one_bytes;

    const size_t q_dim  = Goss2NativeMtp::kNHeads * Goss2NativeMtp::kHeadDim;
    const size_t kv_dim = Goss2NativeMtp::kNKvHeads * Goss2NativeMtp::kHeadDim;
    s.emb_b     = align256_sz(size_t(Goss2NativeMtp::kMaxBatch) * Goss2NativeMtp::kDModel * sizeof(float));
    s.skip_b    = s.emb_b;
    s.x_b       = s.emb_b;
    s.hmtp_b    = s.emb_b;
    s.hmtp_n_b  = align256_sz(size_t(Goss2NativeMtp::kDModel) * sizeof(float));
    s.a8_b      = align256_sz(size_t(Goss2NativeMtp::kMaxBatch) * (Goss2NativeMtp::kDFf / 4u) * sizeof(int32_t));
    s.da_b      = align256_sz(size_t(Goss2NativeMtp::kMaxBatch) * sizeof(float));
    s.qg_b      = align256_sz(size_t(Goss2NativeMtp::kMaxBatch) * 2u * q_dim * sizeof(float));
    s.ktmp_b    = align256_sz(size_t(Goss2NativeMtp::kMaxBatch) * kv_dim * sizeof(float));
    s.vtmp_b    = s.ktmp_b;
    s.qrope_b   = align256_sz(size_t(Goss2NativeMtp::kMaxBatch) * q_dim * sizeof(float));
    s.attn_b    = s.qrope_b;
    s.proj_b    = s.emb_b;
    s.gate_b    = align256_sz(size_t(Goss2NativeMtp::kMaxBatch) * Goss2NativeMtp::kDFf * sizeof(float));
    s.up_b      = s.gate_b;
    s.logits_b  = align256_sz(size_t(vocab_size) * sizeof(float));
    s.argmax_b  = 256u;

    s.work_bytes = s.emb_b + s.skip_b + s.x_b + s.hmtp_b + s.hmtp_n_b + s.a8_b + s.da_b + s.qg_b
                 + s.ktmp_b + s.vtmp_b + s.qrope_b + s.attn_b + s.proj_b + s.gate_b + s.up_b + s.logits_b + s.argmax_b;
    return s;
}

size_t read_and_validate_g2mt_header(const std::string & g2mt_path, uint32_t vocab_size, uint32_t ring_len,
                                     G2mtHeader & hdr, std::ifstream * out_stream = nullptr) {
    if (vocab_size == 0u || ring_len < 64u) {
        throw std::runtime_error("Goss2NativeMtp invalid vocab_size or ring_len");
    }
    std::ifstream f(g2mt_path, std::ios::binary | std::ios::ate);
    if (!f) {
        throw std::runtime_error("Goss2NativeMtp cannot open " + g2mt_path);
    }
    const auto fsize = static_cast<size_t>(f.tellg());
    if (fsize <= sizeof(G2mtHeader)) {
        throw std::runtime_error("Goss2NativeMtp truncated file " + g2mt_path);
    }
    f.seekg(0);
    if (!f.read(reinterpret_cast<char *>(&hdr), sizeof(hdr))) {
        throw std::runtime_error("Goss2NativeMtp failed reading header");
    }
    if (hdr.magic != Goss2NativeMtp::kG2mtMagic || hdr.version != Goss2NativeMtp::kG2mtVersion ||
        hdr.d_model != Goss2NativeMtp::kDModel || hdr.n_heads != Goss2NativeMtp::kNHeads ||
        hdr.n_kv_heads != Goss2NativeMtp::kNKvHeads || hdr.head_dim != Goss2NativeMtp::kHeadDim ||
        hdr.d_ff != Goss2NativeMtp::kDFf) {
        throw std::runtime_error("Goss2NativeMtp header mismatch in " + g2mt_path);
    }
    for (int i = 0; i < 24; ++i) {
        if (hdr.slots[i].offset < sizeof(G2mtHeader) ||
            hdr.slots[i].offset + hdr.slots[i].bytes > fsize) {
            throw std::runtime_error("Goss2NativeMtp out-of-bounds slot in " + g2mt_path);
        }
    }
    if (out_stream != nullptr) *out_stream = std::move(f);
    return fsize - sizeof(G2mtHeader);
}

} // namespace

uint64_t Goss2NativeMtp::estimate_vram_bytes(const std::string & g2mt_path, uint32_t vocab_size, uint32_t ring_len) {
    G2mtHeader hdr{};
    const size_t payload_bytes = read_and_validate_g2mt_header(g2mt_path, vocab_size, ring_len, hdr);
    const MtpBufferSizes s = compute_mtp_buffer_sizes(vocab_size, ring_len);
    return static_cast<uint64_t>(payload_bytes) + s.kv_bytes + s.work_bytes;
}

void Goss2NativeMtp::init(const std::string & g2mt_path, uint32_t vocab_size, uint32_t ring_len) {
    release();
    vocab_size_ = vocab_size;
    ring_len_   = ring_len;

    G2mtHeader hdr{};
    std::ifstream f;
    const size_t payload_bytes = read_and_validate_g2mt_header(g2mt_path, vocab_size, ring_len, hdr, &f);
    std::vector<uint8_t> host_buf(payload_bytes);
    if (!f.read(reinterpret_cast<char *>(host_buf.data()), payload_bytes)) {
        throw std::runtime_error("Goss2NativeMtp::init failed reading payload");
    }

    HIP_CHECK(hipMalloc(&d_weights_, payload_bytes));
    HIP_CHECK(hipMemcpy(d_weights_, host_buf.data(), payload_bytes, hipMemcpyHostToDevice));

    auto ptr_at = [&](int idx) -> void * {
        return static_cast<uint8_t *>(d_weights_) + (hdr.slots[idx].offset - sizeof(G2mtHeader));
    };
    w_pre_emb_   = static_cast<float *>(ptr_at(0));
    w_pre_hid_   = static_cast<float *>(ptr_at(1));
    w_input_ln_  = static_cast<float *>(ptr_at(2));
    w_q_norm_    = static_cast<float *>(ptr_at(3));
    w_k_norm_    = static_cast<float *>(ptr_at(4));
    w_post_ln_   = static_cast<float *>(ptr_at(5));
    w_norm_      = static_cast<float *>(ptr_at(6));
    w_fc_h_diag_ = static_cast<float *>(ptr_at(7));

    w_fc_   = static_cast<uint32_t *>(ptr_at(8));
    w_q_    = static_cast<uint32_t *>(ptr_at(9));
    w_k_    = static_cast<uint32_t *>(ptr_at(10));
    w_v_    = static_cast<uint32_t *>(ptr_at(11));
    w_o_    = static_cast<uint32_t *>(ptr_at(12));
    w_gate_ = static_cast<uint32_t *>(ptr_at(13));
    w_up_   = static_cast<uint32_t *>(ptr_at(14));
    w_down_ = static_cast<uint32_t *>(ptr_at(15));

    d_fc_   = static_cast<__half *>(ptr_at(16));
    d_q_    = static_cast<__half *>(ptr_at(17));
    d_k_    = static_cast<__half *>(ptr_at(18));
    d_v_    = static_cast<__half *>(ptr_at(19));
    d_o_    = static_cast<__half *>(ptr_at(20));
    d_gate_ = static_cast<__half *>(ptr_at(21));
    d_up_   = static_cast<__half *>(ptr_at(22));
    d_down_ = static_cast<__half *>(ptr_at(23));

    const MtpBufferSizes s = compute_mtp_buffer_sizes(vocab_size_, ring_len_);
    HIP_CHECK(hipMalloc(&d_kv_buf_, s.kv_bytes));
    HIP_CHECK(hipMemset(d_kv_buf_, 0, s.kv_bytes));
    d_k_cache_ = static_cast<__half *>(d_kv_buf_);
    d_v_cache_ = reinterpret_cast<__half *>(static_cast<uint8_t *>(d_kv_buf_) + s.kv_one_bytes);

    HIP_CHECK(hipMalloc(&d_work_, s.work_bytes));
    uint8_t * wp = static_cast<uint8_t *>(d_work_);
    d_emb_          = reinterpret_cast<float *>(wp);    wp += s.emb_b;
    d_diag_skip_    = reinterpret_cast<float *>(wp);    wp += s.skip_b;
    d_x_            = reinterpret_cast<float *>(wp);    wp += s.x_b;
    d_h_mtp_        = reinterpret_cast<float *>(wp);    wp += s.hmtp_b;
    d_h_mtp_normed_ = reinterpret_cast<float *>(wp);    wp += s.hmtp_n_b;
    d_a8_        = reinterpret_cast<int32_t *>(wp);  wp += s.a8_b;
    d_da_        = reinterpret_cast<float *>(wp);    wp += s.da_b;
    d_qg_        = reinterpret_cast<float *>(wp);    wp += s.qg_b;
    d_k_tmp_     = reinterpret_cast<float *>(wp);    wp += s.ktmp_b;
    d_v_tmp_     = reinterpret_cast<float *>(wp);    wp += s.vtmp_b;
    d_q_rope_    = reinterpret_cast<float *>(wp);    wp += s.qrope_b;
    d_attn_out_  = reinterpret_cast<float *>(wp);    wp += s.attn_b;
    d_proj_out_  = reinterpret_cast<float *>(wp);    wp += s.proj_b;
    d_gate_buf_  = reinterpret_cast<float *>(wp);    wp += s.gate_b;
    d_up_buf_    = reinterpret_cast<float *>(wp);    wp += s.up_b;
    d_logits_    = reinterpret_cast<float *>(wp);    wp += s.logits_b;
    d_argmax_    = reinterpret_cast<uint32_t *>(wp);

    total_vram_bytes_ = static_cast<uint64_t>(payload_bytes) + s.kv_bytes + s.work_bytes;
    kv_min_pos_       = 1;
    kv_end_pos_       = 0;
    initialized_      = true;
}

void Goss2NativeMtp::release() noexcept {
    if (d_work_)    { (void)hipFree(d_work_); d_work_ = nullptr; }
    if (d_kv_buf_)  { (void)hipFree(d_kv_buf_); d_kv_buf_ = nullptr; }
    if (d_weights_) { (void)hipFree(d_weights_); d_weights_ = nullptr; }
    initialized_      = false;
    total_vram_bytes_ = 0;
}

void Goss2NativeMtp::reset(int32_t min_pos) noexcept {
    kv_min_pos_ = std::max(1, min_pos);
    kv_end_pos_ = kv_min_pos_ - 1;
}

void Goss2NativeMtp::forward_hidden_steps(const Goss2Spine & spine, const int32_t * tokens, const float * d_h_in,
                                          uint32_t n, int32_t pos_start, bool kv_only, bool compute_logits) {
    if (!initialized_ || n == 0u || n > kMaxBatch || pos_start < 1) {
        std::fprintf(stderr, "[Goss2NativeMtp] invalid args (init=%d n=%u pos=%d)\n",
                     initialized_ ? 1 : 0, n, pos_start);
        std::exit(1);
    }
    hipStream_t stream = spine.compute_stream();
    const int ni     = static_cast<int>(n);
    const int D      = static_cast<int>(kDModel);
    const int q_dim  = static_cast<int>(kNHeads * kHeadDim);
    const int kv_dim = static_cast<int>(kNKvHeads * kHeadDim);
    const int d_ff   = static_cast<int>(kDFf);

    spine.lookup_embed_to_device(tokens, n, d_emb_, stream);
    goss2_launch_mtp_concat_norm_i8(
        d_emb_, d_h_in, w_pre_emb_, w_pre_hid_, w_fc_h_diag_,
        d_a8_, d_da_, d_diag_skip_, ni, D, stream);
    goss2_launch_linear_nl4_i8_g256(w_fc_, d_fc_, d_a8_, d_da_, d_x_, D, ni, 2 * D, stream);
    goss2_launch_rmsnorm_i8(d_x_, d_diag_skip_, w_input_ln_, d_a8_, d_da_, ni, D, stream);

    goss2_launch_linear_nl4_i8_g256(w_k_, d_k_, d_a8_, d_da_, d_k_tmp_, kv_dim, ni, D, stream);
    goss2_launch_linear_nl4_i8_g256(w_v_, d_v_, d_a8_, d_da_, d_v_tmp_, kv_dim, ni, D, stream);
    goss2_launch_mtp_kv_norm_rope_ring_store(
        d_k_tmp_, d_v_tmp_, w_k_norm_, d_k_cache_, d_v_cache_,
        ni, static_cast<int>(kNKvHeads), static_cast<int>(kHeadDim),
        pos_start, static_cast<int>(ring_len_), stream);

    if (kv_only) return;

    goss2_launch_linear_nl4_i8_g256(w_q_, d_q_, d_a8_, d_da_, d_qg_, 2 * q_dim, ni, D, stream);
    goss::goss_launch_gqa_q_norm_rope(
        d_qg_, w_q_norm_, d_q_rope_, ni, static_cast<int>(kNHeads),
        static_cast<int>(kHeadDim), pos_start, stream, nullptr);
    goss2_launch_mtp_gqa_ring_attn(
        d_q_rope_, d_k_cache_, d_v_cache_, d_attn_out_, ni,
        static_cast<int>(kNHeads), static_cast<int>(kNKvHeads), static_cast<int>(kHeadDim),
        pos_start, kv_min_pos_, static_cast<int>(ring_len_), stream);
    goss2_launch_mtp_postgate_i8(d_attn_out_, d_qg_, d_a8_, d_da_, ni, q_dim, stream);
    goss2_launch_linear_nl4_i8_g256(w_o_, d_o_, d_a8_, d_da_, d_proj_out_, D, ni, q_dim, stream);

    goss2_launch_rmsnorm_i8(d_x_, d_proj_out_, w_post_ln_, d_a8_, d_da_, ni, D, stream);
    goss2_launch_linear_nl4_i8_g256(w_gate_, d_gate_, d_a8_, d_da_, d_gate_buf_, d_ff, ni, D, stream);
    goss2_launch_linear_nl4_i8_g256(w_up_, d_up_, d_a8_, d_da_, d_up_buf_, d_ff, ni, D, stream);
    goss2_launch_draft_swiglu_i8(d_gate_buf_, d_up_buf_, d_a8_, d_da_, ni, d_ff, stream);
    goss2_launch_linear_nl4_i8_g256(w_down_, d_down_, d_a8_, d_da_, d_proj_out_, D, ni, d_ff, stream);
    goss2_launch_vec_add_out(d_x_, d_proj_out_, d_h_mtp_, static_cast<size_t>(n) * kDModel, stream);

    if (compute_logits) {
        if (spine.head_mode() == HeadMode::W8_ROW) {
            goss2_launch_rmsnorm_i8(d_h_mtp_, nullptr, w_norm_, d_a8_, d_da_, ni, D, stream);
            spine.run_shared_lm_head_i8(d_a8_, d_da_, n, d_logits_, stream);
        } else {
            spine.run_shared_lm_head_from_hidden(d_h_mtp_, w_norm_, n, d_logits_, stream);
        }
    }
}

void Goss2NativeMtp::advance_kv(const Goss2Spine & spine, const int32_t * tokens, const float * d_h_l63,
                                uint32_t n, int32_t pos_start) {
    if (n == 0u) return;
    uint32_t off = 0u;
    while (off < n) {
        const uint32_t chunk = std::min(kMaxBatch, n - off);
        forward_hidden_steps(
            spine, tokens + off, d_h_l63 + static_cast<size_t>(off) * kDModel,
            chunk, pos_start + static_cast<int32_t>(off), true, false);
        off += chunk;
    }
    const int32_t new_end = pos_start + static_cast<int32_t>(n) - 1;
    if (new_end > kv_end_pos_) kv_end_pos_ = new_end;
}

void Goss2NativeMtp::propose_greedy(const Goss2Spine & spine, int32_t cur_tok, const float * d_h_l63_cur,
                                    int32_t cur_pos, uint32_t k_steps, int32_t * out_draft_toks) {
    if (k_steps == 0u || k_steps > 4u || out_draft_toks == nullptr) {
        std::fprintf(stderr, "[Goss2NativeMtp] propose_greedy expects k_steps in 1..4\n");
        std::exit(1);
    }
    hipStream_t stream = spine.compute_stream();
    for (uint32_t s = 0u; s < k_steps; ++s) {
        const int32_t  tok_in  = (s == 0u) ? cur_tok : out_draft_toks[s - 1u];
        const float *  h_in    = (s == 0u) ? d_h_l63_cur : d_h_mtp_;
        const int32_t  pos_s   = cur_pos + static_cast<int32_t>(s);
        // s == 0 uses exact (cur_tok, h_l63_cur) -> KV slot cur_pos becomes exact.
        // s >= 1 uses tentative (out_draft_toks[s-1], d_h_mtp_) -> does NOT advance kv_end_pos_.
        forward_hidden_steps(spine, &tok_in, h_in, 1u, pos_s, false, true);
        if (s == 0u && cur_pos > kv_end_pos_) kv_end_pos_ = cur_pos;
        goss2_launch_argmax_f32(d_logits_, d_argmax_, static_cast<int>(vocab_size_), stream);
        uint32_t tok_u = 0u;
        HIP_CHECK(hipMemcpyAsync(&tok_u, d_argmax_, sizeof(uint32_t), hipMemcpyDeviceToHost, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        out_draft_toks[s] = static_cast<int32_t>(tok_u);
    }
}

void Goss2NativeMtp::propose_step_logits(const Goss2Spine & spine, int32_t cur_tok, const float * d_h_l63_cur,
                                         int32_t cur_pos, bool use_prev_h_mtp, float * h_logits_out) {
    if (h_logits_out == nullptr) return;
    hipStream_t stream = spine.compute_stream();
    const float * h_in = use_prev_h_mtp ? d_h_mtp_ : d_h_l63_cur;
    forward_hidden_steps(spine, &cur_tok, h_in, 1u, cur_pos, false, true);
    if (!use_prev_h_mtp && cur_pos > kv_end_pos_) kv_end_pos_ = cur_pos;
    if (!use_prev_h_mtp) {
        goss2_launch_dflash_rmsnorm(d_h_mtp_, w_norm_, d_h_mtp_normed_, 1, static_cast<int>(kDModel), 1e-6f, stream);
    }
    HIP_CHECK(hipMemcpyAsync(h_logits_out, d_logits_, static_cast<size_t>(vocab_size_) * sizeof(float),
                             hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
}

void Goss2NativeMtp::propose_one_for_dmtp(const Goss2Spine & spine, int32_t cur_tok, const float * d_h_l63_cur,
                                          int32_t cur_pos, int32_t & out_t1) {
    hipStream_t stream = spine.compute_stream();
    forward_hidden_steps(spine, &cur_tok, d_h_l63_cur, 1u, cur_pos, false, true);
    if (cur_pos > kv_end_pos_) kv_end_pos_ = cur_pos;
    goss2_launch_dflash_rmsnorm(d_h_mtp_, w_norm_, d_h_mtp_normed_, 1, static_cast<int>(kDModel), 1e-6f, stream);
    goss2_launch_argmax_f32(d_logits_, d_argmax_, static_cast<int>(vocab_size_), stream);
    uint32_t tok_u = 0u;
    HIP_CHECK(hipMemcpyAsync(&tok_u, d_argmax_, sizeof(uint32_t), hipMemcpyDeviceToHost, stream));
    HIP_CHECK(hipStreamSynchronize(stream));
    out_t1 = static_cast<int32_t>(tok_u);
}

} // namespace goss2
