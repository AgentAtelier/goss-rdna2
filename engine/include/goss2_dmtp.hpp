// SPDX-License-Identifier: MIT
#pragma once

#include "goss2_dmtp_format.hpp"
#include "goss2_spine.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace goss2 {

struct G2dmW4View {
    const int32_t * w4     = nullptr;
    const __half *  scales = nullptr;
    int             rows   = 0;
    int             cols   = 0;
};

struct G2dmLayerView {
    const float * attn_norm      = nullptr;
    const float * attn_conv_base = nullptr;
    G2dmW4View    attn_conv_proj {};
    G2dmW4View    attn_q         {};
    G2dmW4View    attn_k         {};
    G2dmW4View    attn_v         {};
    const float * attn_q_norm    = nullptr;
    const float * attn_k_norm    = nullptr;
    G2dmW4View    attn_output    {};
    const float * ffn_norm       = nullptr;
    const float * ffn_conv_base  = nullptr;
    G2dmW4View    ffn_conv_proj  {};
    G2dmW4View    ffn_gate       {};
    G2dmW4View    ffn_up         {};
    G2dmW4View    ffn_down       {};
};

// Parameterized DMTP / DFlash2 drafter supporting both 5L W4_G256 bootstrap and compact MALL-DMTP.
class Goss2DmtpDrafter {
public:
    static constexpr uint32_t kMaxBlock = 8u;
    static constexpr uint32_t kMaxTaps  = 8u;

    Goss2DmtpDrafter() = default;
    ~Goss2DmtpDrafter() { release(); }

    Goss2DmtpDrafter(const Goss2DmtpDrafter &) = delete;
    Goss2DmtpDrafter & operator=(const Goss2DmtpDrafter &) = delete;

    static uint64_t estimate_vram_bytes(const std::string & g2dm_path, uint32_t max_ub = 256u,
                                        G2dmHeader * out_hdr = nullptr);

    void init(const std::string & g2dm_path, uint32_t max_ub = 256u);
    void release() noexcept;

    void reset() noexcept {
        kv_len_       = 0;
        kv_start_pos_ = 0;
    }

    size_t kv_state_bytes() const noexcept { return kv_arena_bytes_; }
    void snapshot_kv(std::vector<uint8_t> & out, int32_t & kv_len_out, int32_t & kv_start_pos_out,
                     hipStream_t stream) const;
    void restore_kv(const std::vector<uint8_t> & in, int32_t kv_len_in, int32_t kv_start_pos_in,
                    hipStream_t stream);

    // Prefill hook that streams only the last SWA window of target taps into draft KV.
    DmtpTapHook make_prefill_hook(uint32_t total_end_pos);

    // Inject k_accept committed verify taps from spine.dmtp_tap(0..n_taps-1) starting at pos_start.
    void inject_verify_taps(const Goss2Spine & spine, uint32_t k_accept, uint32_t pos_start);

    // DMTP parallel continuation:
    //   Inputs: [anchor_tok, t1_tok, mask_token_id * n_cont], with optional rank-R T1 residual from d_h_mtp.
    //   Outputs: n_cont continuation tokens (T2..T_{1+n_cont}) via shared lm_head + selector lattice.
    void propose_greedy_dmtp(Goss2Spine & spine, int32_t anchor_tok, int32_t t1_tok,
                             const float * d_h_mtp, uint32_t pos0, uint32_t n_cont,
                             int32_t * out_cont_toks, bool apply_residual = true,
                             float * out_p_surv = nullptr);

    // DFlash2 control (no T1):
    //   Inputs: [anchor_tok, mask_token_id * n_draft].
    //   Outputs: n_draft tokens (T1..T_{n_draft}) via shared lm_head + selector lattice.
    void propose_greedy_dflash2(Goss2Spine & spine, int32_t anchor_tok, uint32_t pos0,
                                uint32_t n_draft, int32_t * out_draft_toks,
                                float * out_p_surv = nullptr);

    bool               initialized() const noexcept { return initialized_; }
    bool               has_t1_residual() const noexcept { return (hdr_.flags & kG2dmFlagT1Residual) != 0u; }
    bool               has_selector() const noexcept { return (hdr_.flags & kG2dmFlagSelector) != 0u; }
    bool               has_conv() const noexcept { return (hdr_.flags & kG2dmFlagConv) != 0u; }
    bool               is_narrow() const noexcept { return hdr_.d_model != hdr_.target_d_model; }
    const G2dmHeader & header() const noexcept { return hdr_; }
    uint64_t           vram_bytes() const noexcept { return total_vram_bytes_; }
    int32_t            kv_len() const noexcept { return kv_len_; }
    int32_t            kv_start_pos() const noexcept { return kv_start_pos_; }
    uint32_t           kv_ring_slots() const noexcept { return kv_ring_slots_; }

private:
    void inject_projected_chunk(uint32_t n, uint32_t pos_start, hipStream_t stream);
    void run_block_forward_and_select(Goss2Spine & spine, uint32_t n_block, uint32_t n_pred,
                                      uint32_t pred_slot_offset, int32_t selector_anchor_tok,
                                      uint32_t pos0, int32_t * out_toks,
                                      float * out_p_surv = nullptr);

    bool                       initialized_      = false;
    uint32_t                   max_ub_           = 256u;
    uint32_t                   kv_ring_slots_    = 2304u;
    int32_t                    kv_len_           = 0;
    int32_t                    kv_start_pos_     = 0;
    uint64_t                   total_vram_bytes_ = 0;
    G2dmHeader                 hdr_{};

    void *                     d_weights_        = nullptr;
    size_t                     weights_bytes_    = 0;
    std::array<G2dmW4View, kMaxTaps> fc_taps_{};
    const float *              w_enc_norm_       = nullptr;
    const float *              w_output_norm_    = nullptr;
    G2dmW4View                 w_embed_proj_{};
    G2dmW4View                 w_head_proj_{};
    const float *              w_head_norm_      = nullptr;
    G2dmW4View                 w_sel_hidden_{};
    G2dmW4View                 w_sel_prev_{};
    G2dmW4View                 w_sel_next_{};
    const __half *             w_mtp_down_       = nullptr;
    const __half *             w_mtp_up_t_       = nullptr;
    std::vector<G2dmLayerView> layers_;

    void *                     d_kv_arena_       = nullptr;
    size_t                     kv_arena_bytes_   = 0;
    std::vector<__half *>      kv_k_;
    std::vector<__half *>      kv_v_;

    void *                     d_scratch_        = nullptr;
    size_t                     scratch_bytes_    = 0;
    float *                    d_fc_out_         = nullptr;
    float *                    d_fc_tmp_         = nullptr;
    int32_t *                  d_a8_hi_          = nullptr;
    int32_t *                  d_a8_lo_          = nullptr;
    float *                    d_da_             = nullptr;
    float *                    d_inj_k_          = nullptr;
    float *                    d_inj_v_          = nullptr;
    float *                    d_tgt_io_         = nullptr;
    float *                    d_h_              = nullptr;
    float *                    d_norm_           = nullptr;
    float *                    d_conv_           = nullptr;
    float *                    d_dyn_            = nullptr;
    float *                    d_q_              = nullptr;
    float *                    d_k_              = nullptr;
    float *                    d_v_              = nullptr;
    float *                    d_attn_out_       = nullptr;
    float *                    d_ffn_gate_       = nullptr;
    float *                    d_ffn_up_         = nullptr;
    float *                    d_ffn_act_        = nullptr;
    float *                    d_res_rms_        = nullptr;
    float *                    d_res_z_          = nullptr;
    float *                    d_gate_           = nullptr;
    int32_t *                  d_cand_           = nullptr;
    float *                    d_unary_          = nullptr;
    float *                    d_scores_         = nullptr;
    float *                    d_topk_tmp_val_   = nullptr;
    int32_t *                  d_topk_tmp_id_    = nullptr;

    int32_t *                  h_cand_           = nullptr;
    float *                    h_scores_         = nullptr;
};

} // namespace goss2
