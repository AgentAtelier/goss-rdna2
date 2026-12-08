// SPDX-License-Identifier: MIT
#pragma once

// =============================================================================
// goss2_kernels.hpp — Clean-sheet RX 6800 (gfx1030) HIP kernels for goss2
//
// Every kernel in this unit MUST pass static HSACO audit:
//   SCR=0, VSpill=0, SSpill=0 (enforced by `make audit`).
// =============================================================================

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace goss { struct GossKvPageQ8Q8; }

namespace goss2 {

// Chunk-level Mean-Key max-pool scorer for Mean-Key Sparse Prefill (Stage 2a).
// Computes per-(kv_head, middle_page):
//   d_scores[hkv * n_mid + mid_i] =
//       max_{tq in [0..n-1]} max_{g in [0..n_heads/n_kv_heads - 1]}
//           dot(Q[tq, hkv*kv_group + g], K_mean[hkv, p_start + mid_i]) * (1/sqrt(256))
// Loads K_mean once into registers and streams Q hot through RX 6800's 128 MiB MALL.
void goss2_launch_score_chunk_meankey_max(
    const float *  d_q_rope,
    const __half * d_kmean,
    float *        d_scores,
    int            n,
    int            n_heads,
    int            n_kv_heads,
    int            max_pages,
    int            p_start,
    int            n_mid,
    hipStream_t    stream);

// Position- and value-sensitive 64-bit mixing function shared by CPU reference & GPU kernel.
inline constexpr uint64_t goss2_mix_u64_pos(uint64_t val, uint64_t idx) noexcept {
    uint64_t x = val ^ (idx * 0x9E3779B97F4A7C15ull + 0xBF58476D1CE4E5B9ull);
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return x;
}

// Host reference checksum matching goss2_launch_aux_checksum bit-for-bit.
inline uint64_t goss2_host_aux_checksum(const uint64_t * data, uint64_t n_u64, uint64_t stride_u64) noexcept {
    const uint64_t step = (stride_u64 == 0ull) ? 1ull : stride_u64;
    uint64_t sum = 0ull;
    for (uint64_t i = 0; i < n_u64; i += step) {
        sum += goss2_mix_u64_pos(data[i], i);
    }
    return sum;
}

// GPU coherency & integrity checksum over an SDMA staging ring slot (Stage 2b).
// Accumulates sum_{i = 0, stride, 2*stride, ... < n_u64} goss2_mix_u64_pos(d_buf[i], i)
// into *d_out (caller must ensure *d_out == 0 prior to launch).
void goss2_launch_aux_checksum(
    const uint64_t * d_buf,
    uint64_t         n_u64,
    uint64_t         stride_u64,
    uint64_t *       d_out,
    hipStream_t      stream);

// Stage 2c: BN=32 W4_G256 Tile Bridge (BM=32, BN=32, BK=128, WG=64, SCR=0).
// Eliminates the N=20..32 3.28x BN=64 cliff (Gate C1a) while remaining bit-exact
// with gemm_w4_g256_32x16 and gemm_w4_g256_1p_8x4.
void goss2_launch_linear_w4_g256_bn32(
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

// Unified goss2 W4_G256 dispatcher implementing the continuous N=1..512 tile ladder:
//   N=1..8   -> VecN1_4 / SmallN8  (audited goss::goss_launch_linear_w4_g256)
//   N=9..16  -> SmallN16           (audited goss::goss_launch_linear_w4_g256 32x16)
//   N=17..32 -> BridgeBN32         (goss2_launch_linear_w4_g256_bn32 32x32)
//   N>32     -> GemmBN64           (audited goss::goss_launch_linear_w4_g256 128x64)
void goss2_launch_linear_w4_g256(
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

// Exact-GEMM W4_G256 dispatcher (forces 32x32/32x16/128x64 exact INT32-per-group
// reduction even for N<=8, used for bit-exact B=1 vs B=2/B=4 serial parity proofs).
void goss2_launch_linear_w4_g256_exact_gemm(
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

// Stage 3a: Lossless unpack of H_1024-rotated A8_split (A_hi, A_lo in [-119..119])
// to packed int8 A8 [N, K/4] for SDMA-streamed W8_ROW GQA layers (zero rounding error).
void goss2_launch_unpack_a8split_to_i8(
    const int32_t * A_hi,
    const int32_t * A_lo,
    int32_t *       A8,
    int             N,
    int             K,
    hipStream_t     stream);

// Stage 3a: General W8_ROW sdot4 GEMM (BM=32, BN=32, BK=64, WG=64, SCR=0),
// bit-exact (MaxAbs=0.000e+00) with mmvq_w8_row_{n1,smalln} for all M, N, K%16==0.
void goss2_launch_linear_w8_row_gemm(
    const int32_t * W8,
    const float *   D_w,
    const int32_t * A8,
    const float *   D_a,
    float *         C,
    int             M,
    int             N,
    int             K,
    hipStream_t     stream);

// Unified W8_ROW dispatcher: N<=8 uses Track 6 mmvq_w8_row (472 GB/s N=1, 442 GB/s N=8);
// N>8 uses goss2_launch_linear_w8_row_gemm.
void goss2_launch_linear_w8_row(
    const int32_t * W8,
    const float *   D_w,
    const int32_t * A8,
    const float *   D_a,
    float *         C,
    int             M,
    int             N,
    int             K,
    hipStream_t     stream);

// =============================================================================
// Stage 3b: Full-64L nl4_i8_g256 Trunk (+0 MiB VRAM, v_perm_b32 + sdot4)
// Native int8 [-127, 127] fused H_1024 activation quantizers + continuous N=1..512
// nl4_i8_g256 linear ladder (all SCR=0, VSpill=0, SSpill=0).
// =============================================================================
void goss2_launch_rmsnorm_h1024_i8(
    const float * X,
    const float * Gamma,
    int32_t *     A8,
    float *       D_a,
    int           N,
    int           K,
    uint32_t      h_seed,
    hipStream_t   stream);

void goss2_launch_add_rmsnorm_h1024_i8(
    float *       X,
    const float * Res,
    const float * Gamma,
    int32_t *     A8,
    float *       D_a,
    int           N,
    int           K,
    uint32_t      h_seed,
    hipStream_t   stream);

void goss2_launch_postgate_gdn_h1024_i8(
    const float * gdn_out,
    const float * qkvz,
    const float * ssm_norm,
    int32_t *     A8,
    float *       D_a,
    int           N,
    int           qkvz_stride,
    int           z_offset,
    uint32_t      h_seed,
    hipStream_t   stream);

void goss2_launch_postgate_gqa_h1024_i8(
    const float * attn_out,
    const float * qg,
    int32_t *     A8,
    float *       D_a,
    int           N,
    int           qg_stride,
    int           head_dim,
    uint32_t      h_seed,
    hipStream_t   stream);

void goss2_launch_swiglu_h1024_i8(
    const float * Gate,
    const float * Up,
    int32_t *     A8,
    float *       D_a,
    __half *      Tmp_rot,
    int           N,
    int           K,
    uint32_t      h_seed,
    hipStream_t   stream);

// Direct nl4_i8_g256 kernel entry points (for parity testing and unified dispatch).
void goss2_launch_linear_nl4_i8_g256_n1(
    const uint32_t * W4,
    const __half *   D_wg,
    const int32_t *  A8,
    const float *    D_a,
    float *          C,
    int              M,
    int              K,
    hipStream_t      stream);

void goss2_launch_linear_nl4_i8_g256_smalln(
    const uint32_t * W4,
    const __half *   D_wg,
    const int32_t *  A8,
    const float *    D_a,
    float *          C,
    int              M,
    int              N,
    int              K,
    hipStream_t      stream);

void goss2_launch_linear_nl4_i8_g256_bn32(
    const uint32_t * W4,
    const __half *   D_wg,
    const int32_t *  A8,
    const float *    D_a,
    float *          C,
    int              M,
    int              N,
    int              K,
    hipStream_t      stream);

void goss2_launch_linear_nl4_i8_g256_128x64(
    const uint32_t * W4,
    const __half *   D_wg,
    const int32_t *  A8,
    const float *    D_a,
    float *          C,
    int              M,
    int              N,
    int              K,
    hipStream_t      stream);

// Opt-in prefill variant of the 128x64 tile: K-loop unroll 2 + min 2 blocks/CU (same math).
// Only valid for N >= 64 with M % 128 == 0 and N % 64 == 0; other shapes use the standard path.
void goss2_launch_linear_nl4_i8_g256_128x64_u2(
        const uint32_t * W4, const __half * D_wg,
        const int32_t * A8, const float * D_a,
        float * C, int M, int N, int K, hipStream_t stream);

// Opt-in prefill variant (PENDING de1ab826): 128x64 XOR-swizzled LDS (zero write bank conflicts).
void goss2_launch_linear_nl4_i8_g256_128x64_swiz(
        const uint32_t * W4, const __half * D_wg,
        const int32_t * A8, const float * D_a,
        float * C, int M, int N, int K, hipStream_t stream);

// Opt-in prefill variant (PENDING de1ab826): 128x32 XOR-swizzled LDS, 2 blocks/CU occupancy target.
// Valid for N >= 32 with M % 128 == 0 and N % 32 == 0.
void goss2_launch_linear_nl4_i8_g256_128x32_swiz(
        const uint32_t * W4, const __half * D_wg,
        const int32_t * A8, const float * D_a,
        float * C, int M, int N, int K, hipStream_t stream);

// Continuous N=1..512 nl4_i8_g256 dispatcher:
//   N=1      -> mmvq_nl4_i8_n1
//   N=2..8   -> mmvq_nl4_i8_smalln<4/8>
//   N=9..63  -> gemm_nl4_i8_32x32
//   N>=64    -> gemm_nl4_i8_128x64 (when M%128==0 && N%64==0), else 32x32
void goss2_launch_linear_nl4_i8_g256(
    const uint32_t * W4,
    const __half *   D_wg,
    const int32_t *  A8,
    const float *    D_a,
    float *          C,
    int              M,
    int              N,
    int              K,
    hipStream_t      stream);

void goss2_launch_linear_nl4_i8_g256_exact_gemm(
    const uint32_t * W4,
    const __half *   D_wg,
    const int32_t *  A8,
    const float *    D_a,
    float *          C,
    int              M,
    int              N,
    int              K,
    hipStream_t      stream);

// =============================================================================
// Stage 3c: Variable-Depth Middle-Block Loop (T=1..3) & SDMA-Streamed LoRA
// =============================================================================
// Mixes loop entry hidden state with completed previous-pass hidden state:
//   h_out[i] = alpha * (h_cur[i] + block_out[i]) + beta * h_entry[i]
void goss2_launch_loop_mix_residual(
    float *       d_hidden,
    const float * d_block_out,
    const float * d_loop_entry,
    float         alpha,
    float         beta,
    size_t        total_elems,
    hipStream_t   stream);

// Captures exact block entry residual (d_entry[i] = d_hidden[i] + d_block_out[i]).
void goss2_launch_vec_add_out(
    const float * d_a,
    const float * d_b,
    float *       d_out,
    size_t        total_elems,
    hipStream_t   stream);

// SDMA-streamed FP16 rank-R residual LoRA adapter (0 MiB persistent adapter VRAM):
//   1) Z[N, R] = X[N, D] @ A[R, D]^T        (goss2_launch_lora_down_fp16)
//   2) Y[N, D] += scale * (Z[N, R] @ B[D, R]^T)  (goss2_launch_lora_up_add_fp16)
void goss2_launch_lora_down_fp16(
    const float *  X,
    const __half * A,
    float *        Z,
    int            N,
    int            R,
    int            D,
    hipStream_t    stream);

void goss2_launch_lora_up_add_fp16(
    const float *  Z,
    const __half * B,
    float *        Y,
    float          scale,
    int            N,
    int            D,
    int            R,
    hipStream_t    stream);

// =============================================================================
// Stage 3d: MALL-Native <96 MiB Drafter (Nano-EAGLE3, zero GGUF, all SCR=0)
// =============================================================================
// Optional residual add (if Res != nullptr: X += Res) + optional RMSNorm (if Gamma != nullptr)
// -> dynamic int8 [-127, 127] (A8, D_a). Works for any K % 4 == 0.
void goss2_launch_rmsnorm_i8(
    float *       X,
    const float * Res,
    const float * Gamma,
    int32_t *     A8,
    float *       D_a,
    int           N,
    int           K,
    hipStream_t   stream);

// 3-depth target tap fusion: concat(RMSNorm(h0,w0), RMSNorm(h1,w1), RMSNorm(h2,w2)) -> (A8, D_a)
void goss2_launch_draft_fuse3_norm_i8(
    const float * h0,
    const float * h1,
    const float * h2,
    const float * w0,
    const float * w1,
    const float * w2,
    int32_t *     A8,
    float *       D_a,
    int           N,
    int           d_target,
    hipStream_t   stream);

// Tied NL4_I8_G256 embedding lookup (reads sid directly from GPU d_sids[n]) + concat with g_in:
//   [g_in(D), embed[sid](D)] -> dynamic int8 A8[N, 2*D/4], D_a[N].
void goss2_launch_draft_embed_concat_i8(
    const float *    g_in,
    const uint32_t * d_sids,
    const uint32_t * W4_embed,
    const __half *   D_wg_embed,
    const float *    oov_embed,
    int32_t *        A8,
    float *          D_a,
    int              N,
    int              D,
    int              vocab_k,
    hipStream_t      stream);

// 1-layer drafter NeoX RoPE (theta=1e6) + FP16 KV ring store
void goss2_launch_draft_kv_rope_store(
    const float * d_k,
    const float * d_v,
    __half *      d_k_cache,
    __half *      d_v_cache,
    int           N,
    int           n_kv_heads,
    int           head_dim,
    int           pos_start,
    int           max_ctx,
    hipStream_t   stream);

// 1-layer drafter NeoX RoPE on Q + exact causal FP32-accumulated GQA attention
void goss2_launch_draft_gqa_rope_attn(
    const float *  d_q,
    const __half * d_k_cache,
    const __half * d_v_cache,
    float *        d_out,
    int            N,
    int            n_heads,
    int            n_kv_heads,
    int            head_dim,
    int            pos_start,
    int            max_ctx,
    hipStream_t    stream);

// Unrotated SwiGLU(gate, up) -> dynamic int8 (A8, D_a)
void goss2_launch_draft_swiglu_i8(
    const float * Gate,
    const float * Up,
    int32_t *     A8,
    float *       D_a,
    int           N,
    int           K,
    hipStream_t   stream);

// BW-1: 6-warp (192-thread) LDS-resident GQA-grouped FlashDecoding over paged Q8Q8 KV
void goss2_launch_gqa_attn_paged_q8q8_flash6(
    const float *               d_q_rope,
    const goss::GossKvPageQ8Q8 * d_pool_pages,
    const int2 *                d_active_pages,
    float *                     d_attn_out,
    float *                     d_splitk_buf,
    int                         n,
    int                         n_heads,
    int                         n_kv_heads,
    int                         pool_pages_per_head,
    int                         pos_start,
    int                         n_sel_pages,
    int                         max_sel_pages,
    hipStream_t                 stream);

// BW-5: GPU page scatter from contiguous coalesced H2D staging buffer into paged pool
void goss2_launch_scatter_kv_pages(
    const goss::GossKvPageQ8Q8 * d_src_stage,
    const int2 *                d_dst_list,
    goss::GossKvPageQ8Q8 *      d_pool_layer,
    int                         pool_pages_per_head,
    int                         cnt,
    hipStream_t                 stream);

// GPU argmax over [V] FP32 logits -> writes winning index to *d_out_idx
void goss2_launch_argmax_f32(
    const float * d_logits,
    uint32_t *    d_out_idx,
    int           V,
    hipStream_t   stream);

// Wave 2B: Native DaisyRose-27B MTP sidecar launchers
void goss2_launch_mtp_concat_norm_i8(
    const float * d_emb,
    const float * d_h,
    const float * w_emb,
    const float * w_h,
    const float * fc_h_diag,
    int32_t *     A8,
    float *       D_a,
    float *       d_diag_skip,
    int           N,
    int           D,
    hipStream_t   stream);

void goss2_launch_mtp_kv_norm_rope_ring_store(
    const float *  d_k,
    const float *  d_v,
    const float *  k_norm_w,
    __half *       d_k_cache,
    __half *       d_v_cache,
    int            N,
    int            n_kv_heads,
    int            head_dim,
    int            pos_start,
    int            ring_len,
    hipStream_t    stream);

void goss2_launch_mtp_gqa_ring_attn(
    const float *  d_q_rope,
    const __half * d_k_cache,
    const __half * d_v_cache,
    float *        d_out,
    int            N,
    int            n_heads,
    int            n_kv_heads,
    int            head_dim,
    int            pos_start,
    int            kv_min_pos,
    int            ring_len,
    hipStream_t    stream);

void goss2_launch_mtp_postgate_i8(
    const float * d_attn_out,
    const float * d_qg,
    int32_t *     A8,
    float *       D_a,
    int           N,
    int           q_dim,
    hipStream_t   stream);

// =============================================================================
// Milestone M0: W4A4 Prefill (v_dot8) + In-Place NL4->INT4 + Fast N=1 + GPU Top-K
// =============================================================================
void goss2_launch_linear_w4a4_g256(
    const int32_t * W4,
    const __half *  D_wg,
    const int32_t * A4,
    const __half *  D_ag,
    float *         C,
    int             M,
    int             N,
    int             K,
    hipStream_t     stream);

void goss2_launch_linear_nl4a4_g256(
    const uint32_t * W4,
    const __half *   D_wg,
    const int32_t *  A4,
    const __half *   D_ag,
    float *          C,
    int              M,
    int              N,
    int              K,
    hipStream_t      stream);

void goss2_launch_rmsnorm_h1024_a4_g256(
    const float * X,
    const float * Gamma,
    int32_t *     A4,
    __half *      D_ag,
    int           N,
    int           K,
    uint32_t      h_seed,
    hipStream_t   stream);

void goss2_launch_add_rmsnorm_h1024_a4_g256(
    float *       X,
    const float * Res,
    const float * Gamma,
    int32_t *     A4,
    __half *      D_ag,
    int           N,
    int           K,
    uint32_t      h_seed,
    hipStream_t   stream);

void goss2_launch_postgate_gdn_h1024_a4_g256(
    const float * gdn_out,
    const float * qkvz,
    const float * ssm_norm,
    int32_t *     A4,
    __half *      D_ag,
    int           N,
    int           qkvz_stride,
    int           z_offset,
    uint32_t      h_seed,
    hipStream_t   stream);

void goss2_launch_postgate_gqa_h1024_a4_g256(
    const float * attn_out,
    const float * qg,
    int32_t *     A4,
    __half *      D_ag,
    int           N,
    int           qg_stride,
    int           head_dim,
    uint32_t      h_seed,
    hipStream_t   stream);

void goss2_launch_swiglu_h1024_a4_g256(
    const float * Gate,
    const float * Up,
    int32_t *     A4,
    __half *      D_ag,
    int           N,
    int           K,
    uint32_t      h_seed,
    hipStream_t   stream);

// Fast N=1 decode launchers
void goss2_launch_linear_w4_g256_n1_splitk2(
    const int32_t * W4,
    const __half *  D_wg,
    const int32_t * A_hi,
    const int32_t * A_lo,
    const float *   D_a,
    float *         C,
    int             M,
    int             K,
    hipStream_t     stream);

void goss2_launch_linear_nl4_i8_g256_dual_n1(
    const uint32_t * W4_0,
    const __half *   D_wg_0,
    float *          C_0,
    const uint32_t * W4_1,
    const __half *   D_wg_1,
    float *          C_1,
    const int32_t *  A8,
    const float *    D_a,
    int              M,
    int              K,
    hipStream_t      stream);

void goss2_launch_linear_nl4_i8_g256_qkv_n1(
    const uint32_t * W_q,
    const __half *   D_q,
    float *          C_q,
    int              M_q,
    const uint32_t * W_k,
    const __half *   D_k,
    float *          C_k,
    int              M_k,
    const uint32_t * W_v,
    const __half *   D_v,
    float *          C_v,
    int              M_v,
    const int32_t *  A8,
    const float *    D_a,
    int              K,
    hipStream_t      stream);

void goss2_launch_linear_nl4_i8_g256_n1_splitk2(
    const uint32_t * W4,
    const __half *   D_wg,
    const int32_t *  A8,
    const float *    D_a,
    float *          C,
    int              M,
    int              K,
    hipStream_t      stream);

void goss2_launch_linear_nl4_i8_g256_n1_smallm(
    const uint32_t * W4,
    const __half *   D_wg,
    const int32_t *  A8,
    const float *    D_a,
    float *          C,
    int              M,
    int              K,
    hipStream_t      stream);

// Exact deterministic GPU Top-K + page-list builder (matches std::nth_element + sort bit-for-bit)
void goss2_launch_topk_meankey_build_plist(
    const float *   d_scores,
    const int32_t * d_lp_to_vslot,
    int2 *          d_page_list,
    int             n,
    int             n_kv_heads,
    int             max_pages,
    int             n_mid_max,
    int             active_pages,
    int             pos_start,
    int             committed,
    int             max_sel,
    hipStream_t     stream);

// =============================================================================
// Milestone M1: DMTP / DFlash2 W4_G256 Drafter Kernels (11 kernels, all SCR=0)
// =============================================================================
void goss2_launch_quant_f32_to_a8_split(
    const float * X,
    const float * Gamma,
    int32_t *     A_hi,
    int32_t *     A_lo,
    float *       D_a,
    int           N,
    int           K,
    float         eps,
    hipStream_t   stream);

void goss2_launch_dflash_rmsnorm(
    const float * X,
    const float * Gamma,
    float *       Out,
    int           N,
    int           D,
    float         eps,
    hipStream_t   stream);

void goss2_launch_dflash2_conv(
    const float * Hidden,
    const float * Dynamic,
    const float * Base,
    float *       Dst,
    int           N,
    int           D,
    int           kernel_size,
    int           group_size,
    int           block_size,
    int           side,
    hipStream_t   stream);

void goss2_launch_dflash2_conv_add(
    const float * Hidden,
    const float * Dynamic,
    const float * Base,
    const float * Residual,
    float *       Dst,
    int           N,
    int           D,
    int           kernel_size,
    int           group_size,
    int           block_size,
    int           side,
    hipStream_t   stream);

void goss2_launch_dflash_swiglu(
    const float * Gate,
    const float * Up,
    float *       Out,
    int           N,
    int           D_ff,
    hipStream_t   stream);

void goss2_launch_dflash_qk_norm_mrope(
    float *       Q,
    float *       K,
    const float * q_norm_w,
    const float * k_norm_w,
    int           N,
    int           n_heads,
    int           n_kv_heads,
    int           head_dim,
    int           pos_start,
    float         rope_theta,
    float         eps,
    hipStream_t   stream);

void goss2_launch_dflash_kv_norm_mrope_store_f16(
    const float * K_proj,
    const float * V_proj,
    const float * k_norm_w,
    __half *      k_ring_f16,
    __half *      v_ring_f16,
    int           N,
    int           n_kv_heads,
    int           head_dim,
    int           kv_ring_slots,
    int           pos_start,
    float         rope_theta,
    float         eps,
    hipStream_t   stream);

void goss2_launch_dflash_swa_attn(
    const float *  Q,
    const float *  K_blk,
    const float *  V_blk,
    const __half * k_ring_f16,
    const __half * v_ring_f16,
    float *        Out,
    int            N_q,
    int            n_heads,
    int            n_kv_heads,
    int            head_dim,
    int            kv_ring_slots,
    int            kv_start_pos,
    int            kv_len,
    int            pos_start,
    int            swa_window,
    hipStream_t    stream);

void goss2_launch_dflash_topk16(
    const float * Logits,
    int32_t *     Cand,
    float *       Unary,
    float *       Tmp_val,
    int32_t *     Tmp_id,
    int           N_pos,
    int           vocab_size,
    hipStream_t   stream);

void goss2_launch_dflash_selector_score_w4_g256(
    const int32_t * Prev_q,
    const __half *  Prev_d,
    const int32_t * Next_q,
    const __half *  Next_d,
    const float *   Gate,
    const int32_t * Cand,
    const float *   Unary,
    float *         Scores,
    int             N_pos,
    int             rank,
    int             top_k,
    int32_t         anchor_tok,
    hipStream_t     stream);

// =============================================================================
// Milestone M2: Mallard MLA (q4_1 g32) + FP8 Indexer + Absorbed Attention
// =============================================================================
void goss2_launch_mallard_rms_scale_s(
    const float * d_k_pre,
    float *       d_s_scale,
    int           n,
    int           n_kv_heads,
    int           head_dim,
    int           pos_start,
    float         eps,
    hipStream_t   stream);

void goss2_launch_mallard_q4_pack_latent(
    const float * d_c,
    __half2 *     d_latent_dm,
    uint8_t *     d_latent_qs,
    int           n,
    int           rank,
    int           pos_start,
    hipStream_t   stream);

void goss2_launch_mallard_krope_scale_rope_q4_pack(
    const float * d_kr_raw,
    const float * d_s_scale,
    const float * d_k_norm_eff,
    __half2 *     d_krope_dm,
    uint8_t *     d_krope_qs,
    int           n,
    int           n_kv_heads,
    int           pos_start,
    float         rope_theta,
    hipStream_t   stream);

void goss2_launch_mallard_idx_k_rope_fp8_pack(
    const float * d_ki_raw,
    uint8_t *     d_idx_k_fp8,
    __half *      d_idx_k_scale,
    int           n,
    int           pos_start,
    float         rope_theta,
    hipStream_t   stream);

void goss2_launch_mallard_idx_k_rope_i8_pack(
    const float * d_ki_raw,
    int8_t *      d_idx_k_i8,
    __half *      d_idx_k_scale,
    int           n,
    int           pos_start,
    float         rope_theta,
    hipStream_t   stream);

void goss2_launch_mallard_idx_q_rope(
    float *     d_qi,
    int         n,
    int         n_idx_heads,
    int         pos_start,
    float       rope_theta,
    hipStream_t stream);

void goss2_launch_mallard_indexer_score(
    const float *   d_qi,
    const uint8_t * d_idx_k_fp8,
    const __half *  d_idx_k_scale,
    float *         d_scores,
    int             tq,
    int             S,
    int             pos_q0,
    float           head_weight,
    hipStream_t     stream,
    int             blk_pool = 1);

void goss2_launch_mallard_indexer_score_i8(
    const float *  d_qi,
    const int8_t * d_idx_k_i8,
    const __half * d_idx_k_scale,
    float *        d_scores,
    int            tq,
    int            S,
    int            pos_q0,
    float          head_weight,
    int            blk_pool,
    hipStream_t    stream);

void goss2_launch_mallard_topk_select(
    const float * d_scores,
    int32_t *     d_sel_idx,
    int32_t *     d_sel_cnt,
    int           tq,
    int           S,
    int           pos_q0,
    int           k_topk,
    int           max_sel,
    hipStream_t   stream,
    uint32_t *    d_topk_hist = nullptr,
    uint32_t *    d_topk_meta = nullptr,
    int           block_stride = 1);

void goss2_launch_mallard_absorb_q(
    const float *  d_q_rope,
    const float *  d_k_norm_eff,
    const __half * d_k_b_f16,
    float *        d_q_abs,
    int            tq,
    int            n_heads,
    int            n_kv_heads,
    int            rank,
    hipStream_t    stream,
    bool           force_matvec = false);

void goss2_launch_mallard_attn_absorbed(
    const float *   d_q_abs,
    const float *   d_q_rope,
    const __half2 * d_latent_dm,
    const uint8_t * d_latent_qs,
    const __half2 * d_krope_dm,
    const uint8_t * d_krope_qs,
    const float *   d_s_scale,
    const int32_t * d_sel_idx,
    const int32_t * d_sel_cnt,
    float *         d_splitk,
    float *         d_o_abs,
    int             tq,
    int             n_heads,
    int             n_kv_heads,
    int             rank,
    int             S,
    int             pos_q0,
    int             max_sel,
    bool            use_sel,
    bool            use_splitk,
    hipStream_t     stream);

void goss2_launch_mallard_attn_absorbed_tiled(
    const float *   d_q_abs,
    const float *   d_q_rope,
    const __half2 * d_latent_dm,
    const uint8_t * d_latent_qs,
    const __half2 * d_krope_dm,
    const uint8_t * d_krope_qs,
    const float *   d_s_scale,
    const int32_t * d_sel_idx,
    const int32_t * d_sel_cnt,
    float *         d_attn_scores,
    float *         d_o_abs,
    int             tq,
    int             n_heads,
    int             n_kv_heads,
    int             rank,
    int             S,
    int             pos_q0,
    int             max_sel,
    int             block_topk,
    hipStream_t     stream);

void goss2_launch_mallard_unabsorb_o(
    const float *  d_o_abs,
    const __half * d_v_b_f16,
    float *        d_gqa_out,
    int            tq,
    int            n_heads,
    int            n_kv_heads,
    int            rank,
    hipStream_t    stream,
    bool           force_matvec = false);

} // namespace goss2
