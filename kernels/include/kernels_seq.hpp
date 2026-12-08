#pragma once

#include "goss_common.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstddef>
#include <cstdint>

namespace goss {

struct GossKvLayerPtrs {
    int8_t *   k_q   = nullptr; // Q8Q4/Q8Q8: [n_kv, ctx_len, 256]
    __half *   k_d   = nullptr; // Q8Q4/Q8Q8: [n_kv, ctx_len, 8]
    uint32_t * v_q   = nullptr; // Q8Q4:      [n_kv, ctx_len, 32]
    int8_t *   v_q8  = nullptr; // Q8Q8:      [n_kv, ctx_len, 256]
    __half *   v_d   = nullptr; // Q8Q4/Q8Q8: [n_kv, ctx_len, 8]
    __half *   k_f16 = nullptr; // F16:       [n_kv, ctx_len, 256]
    __half *   v_f16 = nullptr; // F16:       [n_kv, ctx_len, 256]
};

struct GossGdnTapeLayout {
    size_t conv_in_off = 0;
    size_t k_norm_off  = 0;
    size_t v_off       = 0;
    size_t beta_off    = 0;
    size_t g_off       = 0;
    size_t layer_bytes = 0;
};

// Per-layer compact tape layout for speculative verify (max_n <= 8)
GossGdnTapeLayout goss_gdn_tape_layout(
    int max_n,
    int n_k_heads,
    int n_v_heads,
    int head_dim,
    int conv_dim);

// GDN 1D causal depthwise conv (d_conv=4) + SiLU
void goss_launch_gdn_conv1d_silu(
    const float * qkvz,
    const float * conv_w,
    float *       conv_state,
    float *       conv_out,
    int           n,
    int           conv_dim,
    int           qkvz_stride,
    hipStream_t   stream);

// Non-destructive GDN 1D causal depthwise conv + SiLU, recording raw conv inputs to tape_conv_in
void goss_launch_gdn_conv1d_silu_readonly(
    const float * qkvz,
    const float * conv_w,
    const float * conv_state,
    float *       conv_out,
    float *       tape_conv_in,
    int           n,
    int           conv_dim,
    int           qkvz_stride,
    hipStream_t   stream);

// Scratch byte size required for chunked GDN prefill (max_n tokens)
size_t goss_gdn_chunked_scratch_bytes(
    int max_n,
    int n_k_heads,
    int n_v_heads,
    int head_dim);

// GDN recurrent delta rule (chunked prefill when n >= 8 and d_chunk_scratch != nullptr, else sequential)
void goss_launch_gdn_recurrent(
    const float * conv_out,
    const float * ba,
    const float * ssm_dt_bias,
    const float * ssm_a,
    float *       state,
    float *       gdn_out,
    int           n,
    int           n_k_heads,
    int           n_v_heads,
    int           head_dim,
    int           conv_dim,
    hipStream_t   stream,
    void *        d_chunk_scratch = nullptr);

// Non-destructive GDN verify: reads S_committed without mutating it and records compact tape
void goss_launch_gdn_verify_readonly(
    const float * conv_out,
    const float * ba,
    const float * ssm_dt_bias,
    const float * ssm_a,
    const float * state,
    float *       gdn_out,
    float *       tape_k_norm,
    float *       tape_v,
    float *       tape_beta,
    float *       tape_g,
    int           n,
    int           n_k_heads,
    int           n_v_heads,
    int           head_dim,
    int           conv_dim,
    hipStream_t   stream);

// Replay k_accept steps from compact tape across all n_gdn_layers into committed conv_state & S
void goss_launch_gdn_commit_tape_all(
    void *                    d_gdn_arena,
    size_t                    gdn_layer_stride,
    size_t                    gdn_conv_bytes,
    const void *              d_tape_arena,
    const GossGdnTapeLayout & tape_layout,
    int                       n_gdn_layers,
    int                       k_accept,
    int                       n_k_heads,
    int                       n_v_heads,
    int                       head_dim,
    int                       conv_dim,
    hipStream_t               stream);

// GQA Q RMSNorm + partial NeoX RoPE (n_rot=64, theta=1e7)
void goss_launch_gqa_q_norm_rope(
    const float *     d_qg,
    const float *     q_norm_w,
    float *           d_q_rope,
    int               n,
    int               n_heads,
    int               head_dim,
    int               pos_start,
    hipStream_t       stream,
    const int32_t *   d_pos = nullptr);

// GQA K RMSNorm + partial NeoX RoPE + KV cache store (Q8Q4 or F16)
void goss_launch_gqa_kv_norm_rope_store(
    GossKvType              kv_type,
    const float *           d_k_proj,
    const float *           d_v_proj,
    const float *           k_norm_w,
    const GossKvLayerPtrs & kv,
    int                     n,
    int                     n_kv_heads,
    int                     head_dim,
    int                     ctx_len,
    int                     pos_start,
    hipStream_t             stream,
    const int32_t *         d_pos = nullptr);

// GQA causal attention (prefill & decode, uses split-K when n == 1 && (d_pos != nullptr || pos_start >= 256))
void goss_launch_gqa_attn(
    GossKvType              kv_type,
    const float *           d_q_rope,
    const GossKvLayerPtrs & kv,
    float *                 d_attn_out,
    float *                 d_splitk_buf,
    int                     n,
    int                     n_heads,
    int                     n_kv_heads,
    int                     head_dim,
    int                     ctx_len,
    int                     pos_start,
    hipStream_t             stream,
    const int32_t *         d_pos = nullptr);

} // namespace goss
