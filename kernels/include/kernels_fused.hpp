#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstddef>
#include <cstdint>

namespace goss {

// K = 5120: RMSNorm(gamma) -> H_1024 -> A8_split (zero Tmp_rot DRAM)
void goss_launch_rmsnorm_h1024_a8_split(
    const float * X,
    const float * Gamma,
    int32_t *     A_hi,
    int32_t *     A_lo,
    float *       D_a,
    int           N,
    int           K,
    uint32_t      h_seed,
    hipStream_t   stream);

// K = 5120: Residual Add (X += Res) + RMSNorm(gamma) -> H_1024 -> A8_split
void goss_launch_add_rmsnorm_h1024_a8_split(
    float *       X,
    const float * Res,
    const float * Gamma,
    int32_t *     A_hi,
    int32_t *     A_lo,
    float *       D_a,
    int           N,
    int           K,
    uint32_t      h_seed,
    hipStream_t   stream);

// K = 6144 GDN: per-head RMSNorm(ssm_norm) * silu(z) -> H_1024 -> A8_split (zero Tmp_rot DRAM)
void goss_launch_postgate_gdn_h1024_a8_split(
    const float * gdn_out,
    const float * qkvz,
    const float * ssm_norm,
    int32_t *     A_hi,
    int32_t *     A_lo,
    float *       D_a,
    int           N,
    int           qkvz_stride,
    int           z_offset,
    uint32_t      h_seed,
    hipStream_t   stream);

// K = 6144 GQA: attn_out * sigmoid(gate) -> H_1024 -> A8_split (zero Tmp_rot DRAM)
void goss_launch_postgate_gqa_h1024_a8_split(
    const float * attn_out,
    const float * qg,
    int32_t *     A_hi,
    int32_t *     A_lo,
    float *       D_a,
    int           N,
    int           qg_stride,
    int           head_dim,
    uint32_t      h_seed,
    hipStream_t   stream);

// K = 17408 (or any K % 1024 == 0): SwiGLU(gate, up) -> H_1024 -> A8_split
void goss_launch_swiglu_h1024_a8_split(
    const float * Gate,
    const float * Up,
    int32_t *     A_hi,
    int32_t *     A_lo,
    float *       D_a,
    __half *      Tmp_rot,
    int           N,
    int           K,
    uint32_t      h_seed,
    hipStream_t   stream);

// Unrotated RMSNorm(gamma) -> A8 ([-127, 127], for W8_ROW output.weight)
void goss_launch_rmsnorm_a8_row(
    const float * X,
    const float * Gamma,
    int32_t *     A8,
    float *       D_a,
    int           N,
    int           K,
    hipStream_t   stream);

// Unrotated RMSNorm(gamma) -> A8_split ([-119, 119], for W4_G256 output.weight)
void goss_launch_rmsnorm_a8_split_row(
    const float * X,
    const float * Gamma,
    int32_t *     A_hi,
    int32_t *     A_lo,
    float *       D_a,
    int           N,
    int           K,
    hipStream_t   stream);

// Fused Residual Add (X += Res) + Unrotated RMSNorm(gamma) -> A8 ([-127, 127], W8_ROW head)
void goss_launch_add_output_norm_a8(
    float *       X,
    const float * Res,
    const float * Gamma,
    int32_t *     A8,
    float *       D_a,
    int           N,
    int           K,
    hipStream_t   stream);

// Fused Residual Add (X += Res) + Unrotated RMSNorm(gamma) -> A8_split ([-119, 119], W4_G256 unrot head)
void goss_launch_add_output_norm_a8_split(
    float *       X,
    const float * Res,
    const float * Gamma,
    int32_t *     A_hi,
    int32_t *     A_lo,
    float *       D_a,
    int           N,
    int           K,
    hipStream_t   stream);

void goss_launch_vec_add_inplace(
    float *       dst,
    const float * src,
    size_t        n,
    hipStream_t   stream);

void goss_launch_copy_dflash_tap(
    const float * src_hidden,
    float *       dst_tap,
    int           N,
    int           D,
    int           n_taps,
    int           tap_slot,
    hipStream_t   stream);

void goss_launch_argmax(
    const float * logits,
    int32_t *     out_idx,
    int           vocab_size,
    hipStream_t   stream);

void goss_launch_argmax_batch(
    const float * logits,
    int32_t *     out_idx,
    int           vocab_size,
    int           N,
    hipStream_t   stream);

} // namespace goss
