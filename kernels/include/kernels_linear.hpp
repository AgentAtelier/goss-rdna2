#pragma once

#include "goss_format.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace goss {

void goss_launch_linear_w4_g256(
    const int32_t * W4,
    const __half *  D_wg,
    const int32_t * A_hi,
    const int32_t * A_lo,
    const float *   D_a,
    float *         C,
    int             M,
    int             N,
    int             K,
    hipStream_t     stream);

// WGP-compiled large-N (N > 8) W4_G256 GEMM dispatcher (called by goss_launch_linear_w4_g256)
void goss_launch_gemm_w4_g256_wgp(
    const int32_t * W4,
    const __half *  D_wg,
    const int32_t * A_hi,
    const int32_t * A_lo,
    const float *   D_a,
    float *         C,
    int             M,
    int             N,
    int             K,
    hipStream_t     stream);

// Fused dual n=1 W4_G256 MMVQ (ffn_gate + ffn_up sharing A8_split input)
void goss_launch_linear_w4_g256_dual_n1(
    const int32_t * W4_0,
    const __half *  D_wg_0,
    float *         C_0,
    const int32_t * W4_1,
    const __half *  D_wg_1,
    float *         C_1,
    const int32_t * A_hi,
    const int32_t * A_lo,
    const float *   D_a,
    int             M,
    int             K,
    hipStream_t     stream);

// Fused QKV n=1 W4_G256 MMVQ (attn_q + attn_k + attn_v sharing A8_split input)
void goss_launch_linear_w4_g256_qkv_n1(
    const int32_t * W_q,
    const __half *  D_q,
    float *         C_q,
    int             M_q,
    const int32_t * W_k,
    const __half *  D_k,
    float *         C_k,
    int             M_k,
    const int32_t * W_v,
    const __half *  D_v,
    float *         C_v,
    int             M_v,
    const int32_t * A_hi,
    const int32_t * A_lo,
    const float *   D_a,
    int             K,
    hipStream_t     stream);

// Fused dual small-N (2 <= N <= 8) W4_G256 MMVQ (ffn_gate + ffn_up sharing A8_split input)
void goss_launch_linear_w4_g256_dual_smalln(
    const int32_t * W4_0,
    const __half *  D_wg_0,
    float *         C_0,
    const int32_t * W4_1,
    const __half *  D_wg_1,
    float *         C_1,
    const int32_t * A_hi,
    const int32_t * A_lo,
    const float *   D_a,
    int             M,
    int             N,
    int             K,
    hipStream_t     stream);

// Fused QKV small-N (2 <= N <= 8) W4_G256 MMVQ (attn_q + attn_k + attn_v sharing A8_split input)
void goss_launch_linear_w4_g256_qkv_smalln(
    const int32_t * W_q,
    const __half *  D_q,
    float *         C_q,
    int             M_q,
    const int32_t * W_k,
    const __half *  D_k,
    float *         C_k,
    int             M_k,
    const int32_t * W_v,
    const __half *  D_v,
    float *         C_v,
    int             M_v,
    const int32_t * A_hi,
    const int32_t * A_lo,
    const float *   D_a,
    int             N,
    int             K,
    hipStream_t     stream);

void goss_launch_lm_head(
    GossTier        tier,
    const void *    W,
    const void *    D_w,
    const int32_t * A0,   // A8 for W8_ROW, A_hi for W4_G256
    const int32_t * A1,   // nullptr for W8_ROW, A_lo for W4_G256
    const float *   D_a,
    float *         C,
    int             M,
    int             K,
    hipStream_t     stream);

void goss_launch_lm_head_n(
    GossTier        tier,
    const void *    W,
    const void *    D_w,
    const int32_t * A0,   // A8 for W8_ROW, A_hi for W4_G256
    const int32_t * A1,   // nullptr for W8_ROW, A_lo for W4_G256
    const float *   D_a,
    float *         C,
    int             M,
    int             N,
    int             K,
    hipStream_t     stream);

} // namespace goss
