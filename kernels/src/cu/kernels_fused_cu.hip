#include "kernels_fused.hpp"
#include "kernels_common.cuh"

namespace goss {

// =============================================================================
// Shared in-register H_1024 + A8_split helper (NBLK * 1024 elements)
// Uses 4 KiB LDS (s_blk[8][128]) and ZERO Tmp_rot DRAM buffer.
// Note: Loops over NBLK MUST be #pragma unroll so r[NBLK] stays in VGPRs (SCR=0).
// =============================================================================
template <int NBLK>
static __device__ __forceinline__ float fwht1024_reg_step(
        float4 (&r)[NBLK],
        float (&s_blk)[8][128],
        int b,
        int tid, int warp, int lane) {
    float v0 = r[b].x, v1 = r[b].y, v2 = r[b].z, v3 = r[b].w;
    fwht128_wave(v0, v1, v2, v3, lane);

    s_blk[warp][lane * 4 + 0] = v0;
    s_blk[warp][lane * 4 + 1] = v1;
    s_blk[warp][lane * 4 + 2] = v2;
    s_blk[warp][lane * 4 + 3] = v3;
    lds_barrier();

    const int c_idx = tid >> 1;
    const int h     = tid & 1;
    const int wb    = h * 4;
    float u0 = s_blk[wb + 0][c_idx];
    float u1 = s_blk[wb + 1][c_idx];
    float u2 = s_blk[wb + 2][c_idx];
    float u3 = s_blk[wb + 3][c_idx];
    fwht4_reg(u0, u1, u2, u3);

    const float q0 = __shfl_xor(u0, 1, 32);
    const float q1 = __shfl_xor(u1, 1, 32);
    const float q2 = __shfl_xor(u2, 1, 32);
    const float q3 = __shfl_xor(u3, 1, 32);
    u0 = (h ? (q0 - u0) : (u0 + q0)) * 0.03125f;
    u1 = (h ? (q1 - u1) : (u1 + q1)) * 0.03125f;
    u2 = (h ? (q2 - u2) : (u2 + q2)) * 0.03125f;
    u3 = (h ? (q3 - u3) : (u3 + q3)) * 0.03125f;
    lds_barrier();

    s_blk[wb + 0][c_idx] = u0;
    s_blk[wb + 1][c_idx] = u1;
    s_blk[wb + 2][c_idx] = u2;
    s_blk[wb + 3][c_idx] = u3;
    lds_barrier();

    v0 = s_blk[warp][lane * 4 + 0];
    v1 = s_blk[warp][lane * 4 + 1];
    v2 = s_blk[warp][lane * 4 + 2];
    v3 = s_blk[warp][lane * 4 + 3];
    lds_barrier();

    r[b] = make_float4(v0, v1, v2, v3);
    return fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
}

template <int NBLK>
static __device__ __forceinline__ void emit_a8_split_from_regs(
        const float4 (&r)[NBLK],
        float (&s_max)[8],
        float local_amax,
        int32_t * __restrict__ ah_row,
        int32_t * __restrict__ al_row,
        float * __restrict__ D_a,
        int col, int tid, int warp, int lane) {
    float amax = warp_reduce_max<32>(local_amax);
    if (lane == 0) s_max[warp] = amax;
    lds_barrier();
    float row_amax = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) row_amax = fmaxf(row_amax, s_max[w]);

    const float scale = row_amax * (1.0f / 119.0f);
    const float inv   = (row_amax > 0.0f) ? (119.0f / row_amax) : 0.0f;
    if (tid == 0) D_a[col] = scale;

#pragma unroll
    for (int b = 0; b < NBLK; ++b) {
        const float n0 = __shfl_xor(r[b].x, 1, 32);
        const float n1 = __shfl_xor(r[b].y, 1, 32);
        const float n2 = __shfl_xor(r[b].z, 1, 32);
        const float n3 = __shfl_xor(r[b].w, 1, 32);
        if ((tid & 1) == 0) {
            const float vf[8] = {r[b].x, r[b].y, r[b].z, r[b].w, n0, n1, n2, n3};
            int32_t ph, pl;
            pack8_a8_split(vf, inv, ph, pl);
            const int k8 = b * 128 + (tid >> 1);
            ah_row[k8] = ph;
            al_row[k8] = pl;
        }
    }
}

// =============================================================================
// 1. Fused RMSNorm(gamma) -> H_1024 -> A8_split (K = 5120, NBLK = 5)
// =============================================================================
template <int NBLK>
__global__ __launch_bounds__(256)
void quant_rmsnorm_h1024_a8_split_kernel(
        const float * __restrict__ X,
        const float * __restrict__ Gamma,
        int32_t * __restrict__ A_hi,
        int32_t * __restrict__ A_lo,
        float * __restrict__ D_a,
        const int N,
        const uint32_t h_seed) {
    constexpr int K = NBLK * 1024;
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_blk[8][128];
    __shared__ float s_red[8];

    const float4 * x4 = reinterpret_cast<const float4 *>(X + (size_t)col * K);
    const float4 * g4 = reinterpret_cast<const float4 *>(Gamma);

    float4 r[NBLK];
    float sum2 = 0.0f;
#pragma unroll
    for (int b = 0; b < NBLK; ++b) {
        const int idx4 = b * 256 + tid;
        const float4 xv = x4[idx4];
        const float4 gv = g4[idx4];
        sum2 += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        const uint32_t k0 = (uint32_t)(idx4 * 4);
        r[b] = make_float4(
            xv.x * gv.x * goss_sign_dev(k0 + 0u, h_seed),
            xv.y * gv.y * goss_sign_dev(k0 + 1u, h_seed),
            xv.z * gv.z * goss_sign_dev(k0 + 2u, h_seed),
            xv.w * gv.w * goss_sign_dev(k0 + 3u, h_seed));
    }

    sum2 = warp_reduce_sum<32>(sum2);
    if (lane == 0) s_red[warp] = sum2;
    lds_barrier();
    float tot2 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot2 += s_red[w];
    const float inv_rms = rsqrtf(tot2 * (1.0f / (float)K) + 1e-6f);
    lds_barrier();

    float amax = 0.0f;
#pragma unroll
    for (int b = 0; b < NBLK; ++b) {
        r[b].x *= inv_rms;
        r[b].y *= inv_rms;
        r[b].z *= inv_rms;
        r[b].w *= inv_rms;
        amax = fmaxf(amax, fwht1024_reg_step<NBLK>(r, s_blk, b, tid, warp, lane));
    }

    int32_t * ah_row = A_hi + (size_t)col * (K >> 3);
    int32_t * al_row = A_lo + (size_t)col * (K >> 3);
    emit_a8_split_from_regs<NBLK>(r, s_red, amax, ah_row, al_row, D_a, col, tid, warp, lane);
}

// =============================================================================
// 1b. Fused Residual Add (X += Res) + RMSNorm(gamma) -> H_1024 -> A8_split (K = 5120, NBLK = 5)
// =============================================================================
template <int NBLK>
__global__ __launch_bounds__(256)
void quant_add_rmsnorm_h1024_a8_split_kernel(
        float * __restrict__ X,
        const float * __restrict__ Res,
        const float * __restrict__ Gamma,
        int32_t * __restrict__ A_hi,
        int32_t * __restrict__ A_lo,
        float * __restrict__ D_a,
        const int N,
        const uint32_t h_seed) {
    constexpr int K = NBLK * 1024;
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_blk[8][128];
    __shared__ float s_red[8];

    float4 * x4       = reinterpret_cast<float4 *>(X + (size_t)col * K);
    const float4 * p4 = reinterpret_cast<const float4 *>(Res + (size_t)col * K);
    const float4 * g4 = reinterpret_cast<const float4 *>(Gamma);

    float4 r[NBLK];
    float sum2 = 0.0f;
#pragma unroll
    for (int b = 0; b < NBLK; ++b) {
        const int idx4 = b * 256 + tid;
        float4 xv = x4[idx4];
        const float4 pv = p4[idx4];
        xv.x += pv.x;
        xv.y += pv.y;
        xv.z += pv.z;
        xv.w += pv.w;
        x4[idx4] = xv;

        const float4 gv = g4[idx4];
        sum2 += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        const uint32_t k0 = (uint32_t)(idx4 * 4);
        r[b] = make_float4(
            xv.x * gv.x * goss_sign_dev(k0 + 0u, h_seed),
            xv.y * gv.y * goss_sign_dev(k0 + 1u, h_seed),
            xv.z * gv.z * goss_sign_dev(k0 + 2u, h_seed),
            xv.w * gv.w * goss_sign_dev(k0 + 3u, h_seed));
    }

    sum2 = warp_reduce_sum<32>(sum2);
    if (lane == 0) s_red[warp] = sum2;
    lds_barrier();
    float tot2 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot2 += s_red[w];
    const float inv_rms = rsqrtf(tot2 * (1.0f / (float)K) + 1e-6f);
    lds_barrier();

    float amax = 0.0f;
#pragma unroll
    for (int b = 0; b < NBLK; ++b) {
        r[b].x *= inv_rms;
        r[b].y *= inv_rms;
        r[b].z *= inv_rms;
        r[b].w *= inv_rms;
        amax = fmaxf(amax, fwht1024_reg_step<NBLK>(r, s_blk, b, tid, warp, lane));
    }

    int32_t * ah_row = A_hi + (size_t)col * (K >> 3);
    int32_t * al_row = A_lo + (size_t)col * (K >> 3);
    emit_a8_split_from_regs<NBLK>(r, s_red, amax, ah_row, al_row, D_a, col, tid, warp, lane);
}

// =============================================================================
// 2. Fused GDN PostGate: RMSNorm(gdn_out, ssm_norm) * silu(z) -> H_1024 -> A8_split
//    K = 6144 (NBLK = 6), 48 heads x 128 dims -> 1 head per warp per 1024-block!
// =============================================================================
template <int NBLK>
__global__ __launch_bounds__(256)
void quant_postgate_gdn_h1024_a8_split_kernel(
        const float * __restrict__ gdn_out,
        const float * __restrict__ qkvz,
        const float * __restrict__ ssm_norm,
        int32_t * __restrict__ A_hi,
        int32_t * __restrict__ A_lo,
        float * __restrict__ D_a,
        const int N,
        const int qkvz_stride,
        const int z_offset,
        const uint32_t h_seed) {
    constexpr int K = NBLK * 1024;
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_blk[8][128];
    __shared__ float s_red[8];

    const float4 * y4 = reinterpret_cast<const float4 *>(gdn_out + (size_t)col * K);
    const float4 * z4 = reinterpret_cast<const float4 *>(qkvz + (size_t)col * qkvz_stride + z_offset);
    const float4 * w4 = reinterpret_cast<const float4 *>(ssm_norm);
    const float4 wv = w4[lane];

    float4 r[NBLK];
    float amax = 0.0f;

#pragma unroll
    for (int b = 0; b < NBLK; ++b) {
        const int idx4 = b * 256 + tid;
        const float4 yv = y4[idx4];
        const float4 zv = z4[idx4];

        // Each warp owns 128 contiguous elements = 1 complete GDN head
        const float sum2 = warp_reduce_sum<32>(yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w);
        const float inv_rms = rsqrtf(sum2 * (1.0f / 128.0f) + 1e-6f);

        const uint32_t k0 = (uint32_t)(idx4 * 4);
        r[b] = make_float4(
            yv.x * inv_rms * wv.x * silu_f32(zv.x) * goss_sign_dev(k0 + 0u, h_seed),
            yv.y * inv_rms * wv.y * silu_f32(zv.y) * goss_sign_dev(k0 + 1u, h_seed),
            yv.z * inv_rms * wv.z * silu_f32(zv.z) * goss_sign_dev(k0 + 2u, h_seed),
            yv.w * inv_rms * wv.w * silu_f32(zv.w) * goss_sign_dev(k0 + 3u, h_seed));

        amax = fmaxf(amax, fwht1024_reg_step<NBLK>(r, s_blk, b, tid, warp, lane));
    }

    int32_t * ah_row = A_hi + (size_t)col * (K >> 3);
    int32_t * al_row = A_lo + (size_t)col * (K >> 3);
    emit_a8_split_from_regs<NBLK>(r, s_red, amax, ah_row, al_row, D_a, col, tid, warp, lane);
}

// =============================================================================
// 3. Fused GQA PostGate: attn_out * sigmoid(gate) -> H_1024 -> A8_split
//    K = 6144 (NBLK = 6); qg has [n_heads, 2 * head_dim] where gate is second half
// =============================================================================
template <int NBLK>
__global__ __launch_bounds__(256)
void quant_postgate_gqa_h1024_a8_split_kernel(
        const float * __restrict__ attn_out,
        const float * __restrict__ qg,
        int32_t * __restrict__ A_hi,
        int32_t * __restrict__ A_lo,
        float * __restrict__ D_a,
        const int N,
        const int qg_stride,
        const int head_dim,
        const uint32_t h_seed) {
    constexpr int K = NBLK * 1024;
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_blk[8][128];
    __shared__ float s_red[8];

    const float4 * a4 = reinterpret_cast<const float4 *>(attn_out + (size_t)col * K);
    const float * qg_row = qg + (size_t)col * qg_stride;

    float4 r[NBLK];
    float amax = 0.0f;

#pragma unroll
    for (int b = 0; b < NBLK; ++b) {
        const int idx4 = b * 256 + tid;
        const int k0   = idx4 * 4;
        const int h    = k0 / head_dim;
        const int d    = k0 - h * head_dim;
        const float4 av = a4[idx4];
        const float4 gv = *reinterpret_cast<const float4 *>(qg_row + (size_t)h * (2 * head_dim) + head_dim + d);

        r[b] = make_float4(
            av.x * sigmoid_f32(gv.x) * goss_sign_dev((uint32_t)(k0 + 0), h_seed),
            av.y * sigmoid_f32(gv.y) * goss_sign_dev((uint32_t)(k0 + 1), h_seed),
            av.z * sigmoid_f32(gv.z) * goss_sign_dev((uint32_t)(k0 + 2), h_seed),
            av.w * sigmoid_f32(gv.w) * goss_sign_dev((uint32_t)(k0 + 3), h_seed));

        amax = fmaxf(amax, fwht1024_reg_step<NBLK>(r, s_blk, b, tid, warp, lane));
    }

    int32_t * ah_row = A_hi + (size_t)col * (K >> 3);
    int32_t * al_row = A_lo + (size_t)col * (K >> 3);
    emit_a8_split_from_regs<NBLK>(r, s_red, amax, ah_row, al_row, D_a, col, tid, warp, lane);
}

// =============================================================================
// 4. Fused SwiGLU(gate, up) -> H_1024 -> A8_split (K = 17408, Sprint 2 E7)
// =============================================================================
__global__ __launch_bounds__(256)
void quant_swiglu_h1024_a8_split_kernel(
        const float * __restrict__ Gate,
        const float * __restrict__ Up,
        int32_t * __restrict__ A_hi,
        int32_t * __restrict__ A_lo,
        float * __restrict__ D_a,
        __half * __restrict__ Tmp_rot,
        const int N, const int K,
        const uint32_t h_seed) {
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int n1024 = K >> 10;

    __shared__ float s_blk[8][128];
    __shared__ float s_max[8];

    const float4 * g_row = reinterpret_cast<const float4 *>(Gate + (size_t)col * K);
    const float4 * u_row = reinterpret_cast<const float4 *>(Up   + (size_t)col * K);
    __half2 * t_row2     = reinterpret_cast<__half2 *>(Tmp_rot + (size_t)col * K);

    float amax = 0.0f;
    for (int b = 0; b < n1024; ++b) {
        const int idx4 = b * 256 + tid;
        const float4 gv = g_row[idx4];
        const float4 uv = u_row[idx4];
        const uint32_t k0 = (uint32_t)(idx4 * 4);

        float v0 = silu_f32(gv.x) * uv.x * goss_sign_dev(k0 + 0u, h_seed);
        float v1 = silu_f32(gv.y) * uv.y * goss_sign_dev(k0 + 1u, h_seed);
        float v2 = silu_f32(gv.z) * uv.z * goss_sign_dev(k0 + 2u, h_seed);
        float v3 = silu_f32(gv.w) * uv.w * goss_sign_dev(k0 + 3u, h_seed);

        fwht128_wave(v0, v1, v2, v3, lane);

        s_blk[warp][lane * 4 + 0] = v0;
        s_blk[warp][lane * 4 + 1] = v1;
        s_blk[warp][lane * 4 + 2] = v2;
        s_blk[warp][lane * 4 + 3] = v3;
        lds_barrier();

        const int c_idx = tid >> 1;
        const int h     = tid & 1;
        const int wb    = h * 4;
        float u0 = s_blk[wb + 0][c_idx];
        float u1 = s_blk[wb + 1][c_idx];
        float u2 = s_blk[wb + 2][c_idx];
        float u3 = s_blk[wb + 3][c_idx];
        fwht4_reg(u0, u1, u2, u3);

        const float q0 = __shfl_xor(u0, 1, 32);
        const float q1 = __shfl_xor(u1, 1, 32);
        const float q2 = __shfl_xor(u2, 1, 32);
        const float q3 = __shfl_xor(u3, 1, 32);
        u0 = (h ? (q0 - u0) : (u0 + q0)) * 0.03125f;
        u1 = (h ? (q1 - u1) : (u1 + q1)) * 0.03125f;
        u2 = (h ? (q2 - u2) : (u2 + q2)) * 0.03125f;
        u3 = (h ? (q3 - u3) : (u3 + q3)) * 0.03125f;
        lds_barrier();

        s_blk[wb + 0][c_idx] = u0;
        s_blk[wb + 1][c_idx] = u1;
        s_blk[wb + 2][c_idx] = u2;
        s_blk[wb + 3][c_idx] = u3;
        lds_barrier();

        v0 = s_blk[warp][lane * 4 + 0];
        v1 = s_blk[warp][lane * 4 + 1];
        v2 = s_blk[warp][lane * 4 + 2];
        v3 = s_blk[warp][lane * 4 + 3];
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        t_row2[idx4 * 2 + 0] = __floats2half2_rn(v0, v1);
        t_row2[idx4 * 2 + 1] = __floats2half2_rn(v2, v3);
        lds_barrier();
    }

    amax = warp_reduce_max<32>(amax);
    if (lane == 0) s_max[warp] = amax;
    lds_barrier();
    float row_amax = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) row_amax = fmaxf(row_amax, s_max[w]);

    const float scale = row_amax * (1.0f / 119.0f);
    const float inv   = (row_amax > 0.0f) ? (119.0f / row_amax) : 0.0f;
    if (tid == 0) D_a[col] = scale;

    const int K8 = K >> 3;
    const uint4 * t_row8 = reinterpret_cast<const uint4 *>(Tmp_rot + (size_t)col * K);
    int32_t * ah_row = A_hi + (size_t)col * K8;
    int32_t * al_row = A_lo + (size_t)col * K8;
    for (int k8 = tid; k8 < K8; k8 += 256) {
        const uint4 raw = t_row8[k8];
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&raw.w));
        const float vf[8] = {f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y};
        int32_t ph, pl;
        pack8_a8_split(vf, inv, ph, pl);
        ah_row[k8] = ph;
        al_row[k8] = pl;
    }
}

// =============================================================================
// 5. Unrotated RMSNorm(gamma) -> A8 / A8_split (for unrotated output.weight)
// =============================================================================
__global__ __launch_bounds__(256)
void quant_rmsnorm_a8_row_kernel(
        const float * __restrict__ X,
        const float * __restrict__ Gamma,
        int32_t * __restrict__ A8,
        float * __restrict__ D_a,
        const int N, const int K) {
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K8   = K >> 3;
    const float * xrow = X + (size_t)col * K;

    float4 c0[3], c1[3];
    float sum2 = 0.0f;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int k8 = p * 256 + tid;
        if (k8 < K8) {
            const float4 v0 = *reinterpret_cast<const float4 *>(xrow + k8 * 8 + 0);
            const float4 v1 = *reinterpret_cast<const float4 *>(xrow + k8 * 8 + 4);
            const float4 g0 = *reinterpret_cast<const float4 *>(Gamma + k8 * 8 + 0);
            const float4 g1 = *reinterpret_cast<const float4 *>(Gamma + k8 * 8 + 4);
            sum2 += v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
                  + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
            c0[p] = make_float4(v0.x * g0.x, v0.y * g0.y, v0.z * g0.z, v0.w * g0.w);
            c1[p] = make_float4(v1.x * g1.x, v1.y * g1.y, v1.z * g1.z, v1.w * g1.w);
        }
    }
    sum2 = warp_reduce_sum<32>(sum2);
    __shared__ float smem[8];
    if (lane == 0) smem[warp] = sum2;
    lds_barrier();
    float tot2 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot2 += smem[w];
    const float inv_rms = rsqrtf(tot2 / (float)K + 1e-6f);

    float amax = 0.0f;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int k8 = p * 256 + tid;
        if (k8 < K8) {
            c0[p].x *= inv_rms; c0[p].y *= inv_rms; c0[p].z *= inv_rms; c0[p].w *= inv_rms;
            c1[p].x *= inv_rms; c1[p].y *= inv_rms; c1[p].z *= inv_rms; c1[p].w *= inv_rms;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(c0[p].x), fabsf(c0[p].y)), fmaxf(fabsf(c0[p].z), fabsf(c0[p].w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(c1[p].x), fabsf(c1[p].y)), fmaxf(fabsf(c1[p].z), fabsf(c1[p].w))));
        }
    }
    amax = warp_reduce_max<32>(amax);
    if (lane == 0) smem[warp] = amax;
    lds_barrier();
    float row_amax = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) row_amax = fmaxf(row_amax, smem[w]);

    const float scale = row_amax * (1.0f / 127.0f);
    const float inv   = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (tid == 0) D_a[col] = scale;

    int32_t * a_row = A8 + (size_t)col * (K >> 2);
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int k8 = p * 256 + tid;
        if (k8 < K8) {
            a_row[k8 * 2 + 0] = pack4_i8(c0[p].x, c0[p].y, c0[p].z, c0[p].w, inv);
            a_row[k8 * 2 + 1] = pack4_i8(c1[p].x, c1[p].y, c1[p].z, c1[p].w, inv);
        }
    }
}

__global__ __launch_bounds__(256)
void quant_rmsnorm_a8_split_row_kernel(
        const float * __restrict__ X,
        const float * __restrict__ Gamma,
        int32_t * __restrict__ A_hi,
        int32_t * __restrict__ A_lo,
        float * __restrict__ D_a,
        const int N, const int K) {
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K8   = K >> 3;
    const float * xrow = X + (size_t)col * K;

    float4 c0[3], c1[3];
    float sum2 = 0.0f;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int k8 = p * 256 + tid;
        if (k8 < K8) {
            const float4 v0 = *reinterpret_cast<const float4 *>(xrow + k8 * 8 + 0);
            const float4 v1 = *reinterpret_cast<const float4 *>(xrow + k8 * 8 + 4);
            const float4 g0 = *reinterpret_cast<const float4 *>(Gamma + k8 * 8 + 0);
            const float4 g1 = *reinterpret_cast<const float4 *>(Gamma + k8 * 8 + 4);
            sum2 += v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
                  + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
            c0[p] = make_float4(v0.x * g0.x, v0.y * g0.y, v0.z * g0.z, v0.w * g0.w);
            c1[p] = make_float4(v1.x * g1.x, v1.y * g1.y, v1.z * g1.z, v1.w * g1.w);
        }
    }
    sum2 = warp_reduce_sum<32>(sum2);
    __shared__ float smem[8];
    if (lane == 0) smem[warp] = sum2;
    lds_barrier();
    float tot2 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot2 += smem[w];
    const float inv_rms = rsqrtf(tot2 / (float)K + 1e-6f);

    float amax = 0.0f;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int k8 = p * 256 + tid;
        if (k8 < K8) {
            c0[p].x *= inv_rms; c0[p].y *= inv_rms; c0[p].z *= inv_rms; c0[p].w *= inv_rms;
            c1[p].x *= inv_rms; c1[p].y *= inv_rms; c1[p].z *= inv_rms; c1[p].w *= inv_rms;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(c0[p].x), fabsf(c0[p].y)), fmaxf(fabsf(c0[p].z), fabsf(c0[p].w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(c1[p].x), fabsf(c1[p].y)), fmaxf(fabsf(c1[p].z), fabsf(c1[p].w))));
        }
    }
    amax = warp_reduce_max<32>(amax);
    if (lane == 0) smem[warp] = amax;
    lds_barrier();
    float row_amax = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) row_amax = fmaxf(row_amax, smem[w]);

    const float scale = row_amax * (1.0f / 119.0f);
    const float inv   = (row_amax > 0.0f) ? (119.0f / row_amax) : 0.0f;
    if (tid == 0) D_a[col] = scale;

    int32_t * ah_row = A_hi + (size_t)col * K8;
    int32_t * al_row = A_lo + (size_t)col * K8;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int k8 = p * 256 + tid;
        if (k8 < K8) {
            const float vf[8] = {c0[p].x, c0[p].y, c0[p].z, c0[p].w, c1[p].x, c1[p].y, c1[p].z, c1[p].w};
            int32_t ph, pl;
            pack8_a8_split(vf, inv, ph, pl);
            ah_row[k8] = ph;
            al_row[k8] = pl;
        }
    }
}

__global__ __launch_bounds__(256)
void quant_add_output_norm_a8_kernel(
        float * __restrict__ X,
        const float * __restrict__ Res,
        const float * __restrict__ Gamma,
        int32_t * __restrict__ A8,
        float * __restrict__ D_a,
        const int N, const int K) {
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K8   = K >> 3;
    float * xrow       = X + (size_t)col * K;
    const float * rrow = Res + (size_t)col * K;

    float4 c0[3], c1[3];
    float sum2 = 0.0f;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int k8 = p * 256 + tid;
        if (k8 < K8) {
            float4 v0 = *reinterpret_cast<const float4 *>(xrow + k8 * 8 + 0);
            float4 v1 = *reinterpret_cast<const float4 *>(xrow + k8 * 8 + 4);
            const float4 r0 = *reinterpret_cast<const float4 *>(rrow + k8 * 8 + 0);
            const float4 r1 = *reinterpret_cast<const float4 *>(rrow + k8 * 8 + 4);
            v0.x += r0.x; v0.y += r0.y; v0.z += r0.z; v0.w += r0.w;
            v1.x += r1.x; v1.y += r1.y; v1.z += r1.z; v1.w += r1.w;
            *reinterpret_cast<float4 *>(xrow + k8 * 8 + 0) = v0;
            *reinterpret_cast<float4 *>(xrow + k8 * 8 + 4) = v1;

            const float4 g0 = *reinterpret_cast<const float4 *>(Gamma + k8 * 8 + 0);
            const float4 g1 = *reinterpret_cast<const float4 *>(Gamma + k8 * 8 + 4);
            sum2 += v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
                  + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
            c0[p] = make_float4(v0.x * g0.x, v0.y * g0.y, v0.z * g0.z, v0.w * g0.w);
            c1[p] = make_float4(v1.x * g1.x, v1.y * g1.y, v1.z * g1.z, v1.w * g1.w);
        }
    }
    sum2 = warp_reduce_sum<32>(sum2);
    __shared__ float smem[8];
    if (lane == 0) smem[warp] = sum2;
    lds_barrier();
    float tot2 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot2 += smem[w];
    const float inv_rms = rsqrtf(tot2 / (float)K + 1e-6f);

    float amax = 0.0f;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int k8 = p * 256 + tid;
        if (k8 < K8) {
            c0[p].x *= inv_rms; c0[p].y *= inv_rms; c0[p].z *= inv_rms; c0[p].w *= inv_rms;
            c1[p].x *= inv_rms; c1[p].y *= inv_rms; c1[p].z *= inv_rms; c1[p].w *= inv_rms;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(c0[p].x), fabsf(c0[p].y)), fmaxf(fabsf(c0[p].z), fabsf(c0[p].w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(c1[p].x), fabsf(c1[p].y)), fmaxf(fabsf(c1[p].z), fabsf(c1[p].w))));
        }
    }
    amax = warp_reduce_max<32>(amax);
    if (lane == 0) smem[warp] = amax;
    lds_barrier();
    float row_amax = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) row_amax = fmaxf(row_amax, smem[w]);

    const float scale = row_amax * (1.0f / 127.0f);
    const float inv   = (row_amax > 0.0f) ? (127.0f / row_amax) : 0.0f;
    if (tid == 0) D_a[col] = scale;

    int32_t * a_row = A8 + (size_t)col * (K >> 2);
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int k8 = p * 256 + tid;
        if (k8 < K8) {
            a_row[k8 * 2 + 0] = pack4_i8(c0[p].x, c0[p].y, c0[p].z, c0[p].w, inv);
            a_row[k8 * 2 + 1] = pack4_i8(c1[p].x, c1[p].y, c1[p].z, c1[p].w, inv);
        }
    }
}

__global__ __launch_bounds__(256)
void quant_add_output_norm_a8_split_kernel(
        float * __restrict__ X,
        const float * __restrict__ Res,
        const float * __restrict__ Gamma,
        int32_t * __restrict__ A_hi,
        int32_t * __restrict__ A_lo,
        float * __restrict__ D_a,
        const int N, const int K) {
    const int col = blockIdx.x;
    if (col >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K8   = K >> 3;
    float * xrow       = X + (size_t)col * K;
    const float * rrow = Res + (size_t)col * K;

    float4 c0[3], c1[3];
    float sum2 = 0.0f;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int k8 = p * 256 + tid;
        if (k8 < K8) {
            float4 v0 = *reinterpret_cast<const float4 *>(xrow + k8 * 8 + 0);
            float4 v1 = *reinterpret_cast<const float4 *>(xrow + k8 * 8 + 4);
            const float4 r0 = *reinterpret_cast<const float4 *>(rrow + k8 * 8 + 0);
            const float4 r1 = *reinterpret_cast<const float4 *>(rrow + k8 * 8 + 4);
            v0.x += r0.x; v0.y += r0.y; v0.z += r0.z; v0.w += r0.w;
            v1.x += r1.x; v1.y += r1.y; v1.z += r1.z; v1.w += r1.w;
            *reinterpret_cast<float4 *>(xrow + k8 * 8 + 0) = v0;
            *reinterpret_cast<float4 *>(xrow + k8 * 8 + 4) = v1;

            const float4 g0 = *reinterpret_cast<const float4 *>(Gamma + k8 * 8 + 0);
            const float4 g1 = *reinterpret_cast<const float4 *>(Gamma + k8 * 8 + 4);
            sum2 += v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
                  + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
            c0[p] = make_float4(v0.x * g0.x, v0.y * g0.y, v0.z * g0.z, v0.w * g0.w);
            c1[p] = make_float4(v1.x * g1.x, v1.y * g1.y, v1.z * g1.z, v1.w * g1.w);
        }
    }
    sum2 = warp_reduce_sum<32>(sum2);
    __shared__ float smem[8];
    if (lane == 0) smem[warp] = sum2;
    lds_barrier();
    float tot2 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot2 += smem[w];
    const float inv_rms = rsqrtf(tot2 / (float)K + 1e-6f);

    float amax = 0.0f;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int k8 = p * 256 + tid;
        if (k8 < K8) {
            c0[p].x *= inv_rms; c0[p].y *= inv_rms; c0[p].z *= inv_rms; c0[p].w *= inv_rms;
            c1[p].x *= inv_rms; c1[p].y *= inv_rms; c1[p].z *= inv_rms; c1[p].w *= inv_rms;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(c0[p].x), fabsf(c0[p].y)), fmaxf(fabsf(c0[p].z), fabsf(c0[p].w))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(c1[p].x), fabsf(c1[p].y)), fmaxf(fabsf(c1[p].z), fabsf(c1[p].w))));
        }
    }
    amax = warp_reduce_max<32>(amax);
    if (lane == 0) smem[warp] = amax;
    lds_barrier();
    float row_amax = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) row_amax = fmaxf(row_amax, smem[w]);

    const float scale = row_amax * (1.0f / 119.0f);
    const float inv   = (row_amax > 0.0f) ? (119.0f / row_amax) : 0.0f;
    if (tid == 0) D_a[col] = scale;

    int32_t * ah_row = A_hi + (size_t)col * K8;
    int32_t * al_row = A_lo + (size_t)col * K8;
#pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int k8 = p * 256 + tid;
        if (k8 < K8) {
            const float vf[8] = {c0[p].x, c0[p].y, c0[p].z, c0[p].w, c1[p].x, c1[p].y, c1[p].z, c1[p].w};
            int32_t ph, pl;
            pack8_a8_split(vf, inv, ph, pl);
            ah_row[k8] = ph;
            al_row[k8] = pl;
        }
    }
}

// =============================================================================
// 6. Residual add & Argmax
// =============================================================================
__global__ __launch_bounds__(256)
void vec_add_inplace_f32_kernel(float * __restrict__ dst, const float * __restrict__ src, size_t n) {
    const size_t idx4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t n4   = n >> 2;
    if (idx4 < n4) {
        float4 a = reinterpret_cast<const float4 *>(dst)[idx4];
        const float4 b = reinterpret_cast<const float4 *>(src)[idx4];
        a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
        reinterpret_cast<float4 *>(dst)[idx4] = a;
    }
    if (idx4 == n4) {
        for (size_t i = n4 * 4; i < n; ++i) {
            dst[i] += src[i];
        }
    }
}

__global__ __launch_bounds__(256)
void copy_dflash_tap_f32_kernel(
        const float * __restrict__ src_hidden,
        float * __restrict__ dst_tap,
        const int D,
        const int n_taps,
        const int tap_slot) {
    const int t    = blockIdx.y;
    const int idx4 = blockIdx.x * 256 + threadIdx.x;
    const int d4   = D >> 2;
    if (idx4 < d4) {
        const float4 v = reinterpret_cast<const float4 *>(src_hidden + (size_t)t * D)[idx4];
        reinterpret_cast<float4 *>(dst_tap + ((size_t)t * n_taps + tap_slot) * D)[idx4] = v;
    }
}

__global__ __launch_bounds__(256)
void argmax_f32_kernel(const float * __restrict__ logits, int32_t * __restrict__ out_idx, int vocab_size) {
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float * row = logits + (size_t)t * vocab_size;

    float best_v = -1e38f;
    int   best_i = 0;
    for (int i = tid; i < vocab_size; i += 256) {
        const float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const int   oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float s_val[8];
    __shared__ int   s_idx[8];
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    lds_barrier();

    if (tid == 0) {
        float fv = s_val[0];
        int   fi = s_idx[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) {
                fv = s_val[w];
                fi = s_idx[w];
            }
        }
        out_idx[t] = fi;
    }
}

// =============================================================================
// Host Launchers
// =============================================================================
void goss_launch_rmsnorm_h1024_a8_split(
        const float * X, const float * Gamma,
        int32_t * A_hi, int32_t * A_lo, float * D_a,
        int N, int K, uint32_t h_seed, hipStream_t stream) {
    if (N <= 0) return;
    if (K == 5120) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(quant_rmsnorm_h1024_a8_split_kernel<5>),
                           dim3(N), dim3(256), 0, stream, X, Gamma, A_hi, A_lo, D_a, N, h_seed);
    } else if (K == 6144) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(quant_rmsnorm_h1024_a8_split_kernel<6>),
                           dim3(N), dim3(256), 0, stream, X, Gamma, A_hi, A_lo, D_a, N, h_seed);
    } else if (K == 1024) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(quant_rmsnorm_h1024_a8_split_kernel<1>),
                           dim3(N), dim3(256), 0, stream, X, Gamma, A_hi, A_lo, D_a, N, h_seed);
    }
}

void goss_launch_add_rmsnorm_h1024_a8_split(
        float * X, const float * Res, const float * Gamma,
        int32_t * A_hi, int32_t * A_lo, float * D_a,
        int N, int K, uint32_t h_seed, hipStream_t stream) {
    if (N <= 0) return;
    if (K == 5120) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(quant_add_rmsnorm_h1024_a8_split_kernel<5>),
                           dim3(N), dim3(256), 0, stream, X, Res, Gamma, A_hi, A_lo, D_a, N, h_seed);
    }
}

void goss_launch_postgate_gdn_h1024_a8_split(
        const float * gdn_out, const float * qkvz, const float * ssm_norm,
        int32_t * A_hi, int32_t * A_lo, float * D_a,
        int N, int qkvz_stride, int z_offset, uint32_t h_seed, hipStream_t stream) {
    if (N <= 0) return;
    hipLaunchKernelGGL(HIP_KERNEL_NAME(quant_postgate_gdn_h1024_a8_split_kernel<6>),
                       dim3(N), dim3(256), 0, stream,
                       gdn_out, qkvz, ssm_norm, A_hi, A_lo, D_a, N, qkvz_stride, z_offset, h_seed);
}

void goss_launch_postgate_gqa_h1024_a8_split(
        const float * attn_out, const float * qg,
        int32_t * A_hi, int32_t * A_lo, float * D_a,
        int N, int qg_stride, int head_dim, uint32_t h_seed, hipStream_t stream) {
    if (N <= 0) return;
    hipLaunchKernelGGL(HIP_KERNEL_NAME(quant_postgate_gqa_h1024_a8_split_kernel<6>),
                       dim3(N), dim3(256), 0, stream,
                       attn_out, qg, A_hi, A_lo, D_a, N, qg_stride, head_dim, h_seed);
}

void goss_launch_swiglu_h1024_a8_split(
        const float * Gate, const float * Up,
        int32_t * A_hi, int32_t * A_lo, float * D_a, __half * Tmp_rot,
        int N, int K, uint32_t h_seed, hipStream_t stream) {
    if (N <= 0) return;
    hipLaunchKernelGGL(quant_swiglu_h1024_a8_split_kernel,
                       dim3(N), dim3(256), 0, stream,
                       Gate, Up, A_hi, A_lo, D_a, Tmp_rot, N, K, h_seed);
}

void goss_launch_rmsnorm_a8_row(
        const float * X, const float * Gamma,
        int32_t * A8, float * D_a, int N, int K, hipStream_t stream) {
    if (N <= 0) return;
    hipLaunchKernelGGL(quant_rmsnorm_a8_row_kernel,
                       dim3(N), dim3(256), 0, stream, X, Gamma, A8, D_a, N, K);
}

void goss_launch_rmsnorm_a8_split_row(
        const float * X, const float * Gamma,
        int32_t * A_hi, int32_t * A_lo, float * D_a, int N, int K, hipStream_t stream) {
    if (N <= 0) return;
    hipLaunchKernelGGL(quant_rmsnorm_a8_split_row_kernel,
                       dim3(N), dim3(256), 0, stream, X, Gamma, A_hi, A_lo, D_a, N, K);
}

void goss_launch_add_output_norm_a8(
        float * X, const float * Res, const float * Gamma,
        int32_t * A8, float * D_a, int N, int K, hipStream_t stream) {
    if (N <= 0) return;
    hipLaunchKernelGGL(quant_add_output_norm_a8_kernel,
                       dim3(N), dim3(256), 0, stream, X, Res, Gamma, A8, D_a, N, K);
}

void goss_launch_add_output_norm_a8_split(
        float * X, const float * Res, const float * Gamma,
        int32_t * A_hi, int32_t * A_lo, float * D_a, int N, int K, hipStream_t stream) {
    if (N <= 0) return;
    hipLaunchKernelGGL(quant_add_output_norm_a8_split_kernel,
                       dim3(N), dim3(256), 0, stream, X, Res, Gamma, A_hi, A_lo, D_a, N, K);
}

void goss_launch_vec_add_inplace(float * dst, const float * src, size_t n, hipStream_t stream) {
    if (n == 0) return;
    const size_t n4 = (n + 3) >> 2;
    const dim3 grid(static_cast<unsigned int>((n4 + 255) / 256));
    hipLaunchKernelGGL(vec_add_inplace_f32_kernel, grid, dim3(256), 0, stream, dst, src, n);
}

void goss_launch_copy_dflash_tap(
        const float * src_hidden, float * dst_tap,
        int N, int D, int n_taps, int tap_slot, hipStream_t stream) {
    if (N <= 0 || D <= 0) return;
    const int d4 = D >> 2;
    const dim3 grid(static_cast<unsigned int>((d4 + 255) / 256), static_cast<unsigned int>(N));
    hipLaunchKernelGGL(copy_dflash_tap_f32_kernel, grid, dim3(256), 0, stream,
                       src_hidden, dst_tap, D, n_taps, tap_slot);
}

void goss_launch_argmax(const float * logits, int32_t * out_idx, int vocab_size, hipStream_t stream) {
    hipLaunchKernelGGL(argmax_f32_kernel, dim3(1), dim3(256), 0, stream, logits, out_idx, vocab_size);
}

void goss_launch_argmax_batch(const float * logits, int32_t * out_idx, int vocab_size, int N, hipStream_t stream) {
    if (N <= 0) return;
    hipLaunchKernelGGL(argmax_f32_kernel, dim3(N), dim3(256), 0, stream, logits, out_idx, vocab_size);
}

} // namespace goss
