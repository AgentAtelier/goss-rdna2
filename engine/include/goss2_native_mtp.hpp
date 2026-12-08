// SPDX-License-Identifier: MIT
#pragma once

#include "goss2_spine.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <string>

namespace goss2 {

// Native DaisyRose-27B 1-layer MTP sidecar (`G2MT` v1 container, NL4_I8_G256 weights).
// Reuses the target spine's resident token_embd_f16 and W8_ROW lm_head (0 MiB vocab overhead).
class Goss2NativeMtp {
public:
    static constexpr uint32_t kG2mtMagic   = 0x544D3247u; // 'G2MT'
    static constexpr uint32_t kG2mtVersion = 1u;
    static constexpr uint32_t kDModel      = 5120u;
    static constexpr uint32_t kNHeads      = 24u;
    static constexpr uint32_t kNKvHeads    = 4u;
    static constexpr uint32_t kHeadDim     = 256u;
    static constexpr uint32_t kDFf         = 17408u;
    static constexpr uint32_t kMaxBatch    = 8u;

    Goss2NativeMtp() = default;
    ~Goss2NativeMtp() { release(); }

    Goss2NativeMtp(const Goss2NativeMtp &) = delete;
    Goss2NativeMtp & operator=(const Goss2NativeMtp &) = delete;

    static uint64_t estimate_vram_bytes(const std::string & g2mt_path, uint32_t vocab_size,
                                        uint32_t ring_len = 4096u);

    void init(const std::string & g2mt_path, uint32_t vocab_size, uint32_t ring_len = 4096u);
    void release() noexcept;

    // Resets KV ring logical bounds before priming a sequence or new prompt suffix.
    void reset(int32_t min_pos = 1) noexcept;

    // Fast KV-only advance for `(tokens[i], d_h_l63[i])` at `pos = pos_start + i` (skips Q/attn/o/FFN/lm_head).
    // `d_h_l63` is a device pointer to `[n, 5120]` FP32 target hidden states.
    void advance_kv(const Goss2Spine & spine, const int32_t * tokens, const float * d_h_l63,
                    uint32_t n, int32_t pos_start);

    // Propose `k_steps` (1 or 2) greedy tokens using native MTP.
    // `cur_tok` at `cur_pos` pairs with `d_h_l63_cur` (post-L63 hidden of position `cur_pos - 1`).
    // Stores exact KV at `cur_pos` (`kv_end_pos_ = cur_pos`), and tentative KV at `cur_pos + 1` if k_steps == 2.
    void propose_greedy(const Goss2Spine & spine, int32_t cur_tok, const float * d_h_l63_cur,
                        int32_t cur_pos, uint32_t k_steps, int32_t * out_draft_toks);

    // Single-step MTP forward returning host FP32 `[vocab_size]` logits (for stochastic rejection sampling).
    // When `use_prev_h_mtp` is false: uses `(cur_tok, d_h_l63_cur)` and advances `kv_end_pos_ = cur_pos`.
    // When `use_prev_h_mtp` is true:  uses `(cur_tok, internal d_h_mtp_)` at tentative `cur_pos` (keeps `kv_end_pos_`).
    void propose_step_logits(const Goss2Spine & spine, int32_t cur_tok, const float * d_h_l63_cur,
                             int32_t cur_pos, bool use_prev_h_mtp, float * h_logits_out);

    // M1 DMTP: Single-step MTP forward returning greedy T1 and retaining both pre-norm `d_h_mtp_`
    // and post-mtp.norm `d_h_mtp_normed_` on GPU for the T1 low-rank residual adapter.
    void propose_one_for_dmtp(const Goss2Spine & spine, int32_t cur_tok, const float * d_h_l63_cur,
                              int32_t cur_pos, int32_t & out_t1);

    const float * last_h_mtp_normed() const noexcept { return d_h_mtp_normed_; }
    const float * last_h_mtp_pre_norm() const noexcept { return d_h_mtp_; }

    bool     initialized() const noexcept { return initialized_; }
    uint64_t vram_bytes() const noexcept { return total_vram_bytes_; }
    int32_t  kv_min_pos() const noexcept { return kv_min_pos_; }
    int32_t  kv_end_pos() const noexcept { return kv_end_pos_; }
    uint32_t ring_len() const noexcept { return ring_len_; }

private:
    void forward_hidden_steps(const Goss2Spine & spine, const int32_t * tokens, const float * d_h_in,
                              uint32_t n, int32_t pos_start, bool kv_only, bool compute_logits);

    bool     initialized_      = false;
    uint32_t vocab_size_       = 0;
    uint32_t ring_len_         = 4096u;
    uint64_t total_vram_bytes_ = 0;
    int32_t  kv_min_pos_       = 1;
    int32_t  kv_end_pos_       = 0;

    // Single contiguous weight buffer
    void *   d_weights_        = nullptr;
    float *  w_pre_emb_        = nullptr;
    float *  w_pre_hid_        = nullptr;
    float *  w_input_ln_       = nullptr;
    float *  w_q_norm_         = nullptr;
    float *  w_k_norm_         = nullptr;
    float *  w_post_ln_        = nullptr;
    float *  w_norm_           = nullptr;
    float *  w_fc_h_diag_      = nullptr;

    uint32_t * w_fc_           = nullptr;
    uint32_t * w_q_            = nullptr;
    uint32_t * w_k_            = nullptr;
    uint32_t * w_v_            = nullptr;
    uint32_t * w_o_            = nullptr;
    uint32_t * w_gate_         = nullptr;
    uint32_t * w_up_           = nullptr;
    uint32_t * w_down_         = nullptr;

    __half * d_fc_             = nullptr;
    __half * d_q_              = nullptr;
    __half * d_k_              = nullptr;
    __half * d_v_              = nullptr;
    __half * d_o_              = nullptr;
    __half * d_gate_           = nullptr;
    __half * d_up_             = nullptr;
    __half * d_down_           = nullptr;

    // Contiguous FP16 KV ring cache
    void *   d_kv_buf_         = nullptr;
    __half * d_k_cache_        = nullptr;
    __half * d_v_cache_        = nullptr;

    // Contiguous small workspace
    void *     d_work_         = nullptr;
    float *    d_emb_          = nullptr;
    float *    d_diag_skip_    = nullptr;
    float *    d_x_            = nullptr;
    float *    d_h_mtp_        = nullptr;
    float *    d_h_mtp_normed_ = nullptr;
    int32_t *  d_a8_           = nullptr;
    float *    d_da_           = nullptr;
    float *    d_qg_           = nullptr;
    float *    d_k_tmp_        = nullptr;
    float *    d_v_tmp_        = nullptr;
    float *    d_q_rope_       = nullptr;
    float *    d_attn_out_     = nullptr;
    float *    d_proj_out_     = nullptr;
    float *    d_gate_buf_     = nullptr;
    float *    d_up_buf_       = nullptr;
    float *    d_logits_       = nullptr;
    uint32_t * d_argmax_       = nullptr;
};

} // namespace goss2
