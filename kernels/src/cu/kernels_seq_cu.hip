#include "kernels_seq.hpp"
#include "kernels_common.cuh"

#include <cmath>

namespace goss {

// =============================================================================
// 1. GDN Causal Depthwise Conv1D (d_conv = 4) + SiLU
//    conv_dim = 10240 (80 WGs x 128 threads), updates conv_state [10240, 3] in-place.
// =============================================================================
__global__ __launch_bounds__(128)
void gdn_conv1d_silu_f32_kernel(
        const float * __restrict__ qkvz,
        const float * __restrict__ conv_w,
        float * __restrict__ conv_state,
        float * __restrict__ conv_out,
        const int n,
        const int conv_dim,
        const int qkvz_stride) {
    const int c = blockIdx.x * 128 + threadIdx.x;
    if (c >= conv_dim) return;

    const float4 w4 = *reinterpret_cast<const float4 *>(conv_w + (size_t)c * 4);
    float * st = conv_state + (size_t)c * 3;
    float r0 = st[0];
    float r1 = st[1];
    float r2 = st[2];

    for (int t = 0; t < n; ++t) {
        const float x = qkvz[(size_t)t * qkvz_stride + c];
        const float s = r0 * w4.x + r1 * w4.y + r2 * w4.z + x * w4.w;
        conv_out[(size_t)t * conv_dim + c] = silu_f32(s);
        r0 = r1;
        r1 = r2;
        r2 = x;
    }

    st[0] = r0;
    st[1] = r1;
    st[2] = r2;
}

__global__ __launch_bounds__(128)
void gdn_conv1d_silu_readonly_f32_kernel(
        const float * __restrict__ qkvz,
        const float * __restrict__ conv_w,
        const float * __restrict__ conv_state,
        float * __restrict__ conv_out,
        float * __restrict__ tape_conv_in,
        const int n,
        const int conv_dim,
        const int qkvz_stride) {
    const int c = blockIdx.x * 128 + threadIdx.x;
    if (c >= conv_dim) return;

    const float4 w4 = *reinterpret_cast<const float4 *>(conv_w + (size_t)c * 4);
    const float * st = conv_state + (size_t)c * 3;
    float r0 = st[0];
    float r1 = st[1];
    float r2 = st[2];

    for (int t = 0; t < n; ++t) {
        const float x = qkvz[(size_t)t * qkvz_stride + c];
        tape_conv_in[(size_t)t * conv_dim + c] = x;
        const float s = r0 * w4.x + r1 * w4.y + r2 * w4.z + x * w4.w;
        conv_out[(size_t)t * conv_dim + c] = silu_f32(s);
        r0 = r1;
        r1 = r2;
        r2 = x;
    }
}

__global__ __launch_bounds__(128)
void gdn_conv1d_commit_all_f32_kernel(
        uint8_t * __restrict__ gdn_arena,
        const size_t gdn_layer_stride,
        const uint8_t * __restrict__ tape_arena,
        const size_t tape_layer_stride,
        const size_t conv_in_off,
        const int k_accept,
        const int conv_dim) {
    const int c = blockIdx.x * 128 + threadIdx.x;
    if (c >= conv_dim) return;
    const int il_gdn = blockIdx.y;

    float * st = reinterpret_cast<float *>(gdn_arena + (size_t)il_gdn * gdn_layer_stride) + (size_t)c * 3;
    const float * tape_in = reinterpret_cast<const float *>(
        tape_arena + (size_t)il_gdn * tape_layer_stride + conv_in_off);

    float r0 = st[0];
    float r1 = st[1];
    float r2 = st[2];
    for (int t = 0; t < k_accept; ++t) {
        r0 = r1;
        r1 = r2;
        r2 = tape_in[(size_t)t * conv_dim + c];
    }
    st[0] = r0;
    st[1] = r1;
    st[2] = r2;
}

// =============================================================================
// 2. GDN Recurrent DeltaNet (S_v = 128, H_v = 48, H_k = 16, GDN_V_TILED)
//    blockDim = (32, 4), gridDim = (H_v=48, 1, 8)
//    Note: V heads are tiled (16, 3) -> (3, 16), so hk = h_idx % 16.
// =============================================================================
__global__ __launch_bounds__(128, 2)
void gdn_recurrent_f32_kernel(
        const float * __restrict__ conv_out,
        const float * __restrict__ ba,
        const float * __restrict__ ssm_dt_bias,
        const float * __restrict__ ssm_a,
        float * __restrict__ state,
        float * __restrict__ gdn_out,
        const int n,
        const int n_k_heads,
        const int n_v_heads,
        const int conv_dim) {
    constexpr int S_v = 128;
    constexpr int cols_per_warp = 4;
    constexpr int lanes_per_col = 8; // 32 / 4
    constexpr int rows_per_lane = S_v / lanes_per_col; // 16
    constexpr float kInvSqrtD = 0.08838834764831844f;  // 1 / sqrt(128)

    const int h_idx = blockIdx.x;
    const int hk    = h_idx % n_k_heads;
    const int lane  = threadIdx.x;
    const int col_in_warp = lane >> 3;
    const int lane_in_col = lane & 7;
    const int col = (blockIdx.z * 4 + threadIdx.y) * cols_per_warp + col_in_warp;

    float * st_col = state + ((size_t)h_idx * S_v + col) * S_v;
    float s_shard[rows_per_lane];
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r] = st_col[i];
    }

    const float dt_b  = ssm_dt_bias[h_idx];
    const float a_val = ssm_a[h_idx];
    const int k_base  = n_k_heads * S_v;
    const int v_base  = 2 * n_k_heads * S_v;
    const int ba_stride = 2 * n_v_heads;

    for (int t = 0; t < n; ++t) {
        const float * tok_c = conv_out + (size_t)t * conv_dim;
        const float * q_t   = tok_c + hk * S_v;
        const float * k_t   = tok_c + k_base + hk * S_v;
        const float * v_t   = tok_c + v_base + h_idx * S_v;

        float q_reg[rows_per_lane];
        float k_reg[rows_per_lane];
        float q2 = 0.0f;
        float k2 = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            const int i = r * lanes_per_col + lane_in_col;
            const float qv = q_t[i];
            const float kv = k_t[i];
            q_reg[r] = qv;
            k_reg[r] = kv;
            q2 += qv * qv;
            k2 += kv * kv;
        }
        q2 = warp_reduce_sum<lanes_per_col>(q2);
        k2 = warp_reduce_sum<lanes_per_col>(k2);
        const float q_inv = rsqrtf(q2 + 1e-6f) * kInvSqrtD;
        const float k_inv = rsqrtf(k2 + 1e-6f);
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            q_reg[r] *= q_inv;
            k_reg[r] *= k_inv;
        }

        const float beta_raw  = ba[(size_t)t * ba_stride + h_idx];
        const float alpha_raw = ba[(size_t)t * ba_stride + n_v_heads + h_idx];
        const float beta_val  = sigmoid_f32(beta_raw);
        const float x_a = alpha_raw + dt_b;
        const float sp  = (x_a > 20.0f) ? x_a : log1pf(__expf(x_a));
        const float g_val = __expf(sp * a_val);

        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            kv_shard += s_shard[r] * k_reg[r];
        }
        const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
        const float delta_col = (v_t[col] - g_val * kv_col) * beta_val;

        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            s_shard[r] = fmaf(k_reg[r], delta_col, g_val * s_shard[r]);
            attn_partial += s_shard[r] * q_reg[r];
        }
        const float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);

        if (lane_in_col == 0) {
            gdn_out[(size_t)t * (n_v_heads * S_v) + h_idx * S_v + col] = attn_col;
        }
    }

#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        const int i = r * lanes_per_col + lane_in_col;
        st_col[i] = s_shard[r];
    }
}

// =============================================================================
// 2a-bis. Non-Destructive GDN Verify + Compact Commit-Tape Replay (Option A)
//         Reads S_committed without mutating it; records k_norm, v, beta, g.
// =============================================================================
__global__ __launch_bounds__(128, 2)
void gdn_verify_readonly_f32_kernel(
        const float * __restrict__ conv_out,
        const float * __restrict__ ba,
        const float * __restrict__ ssm_dt_bias,
        const float * __restrict__ ssm_a,
        const float * __restrict__ state,
        float * __restrict__ gdn_out,
        float * __restrict__ tape_k_norm,
        float * __restrict__ tape_v,
        float * __restrict__ tape_beta,
        float * __restrict__ tape_g,
        const int n,
        const int n_k_heads,
        const int n_v_heads,
        const int conv_dim) {
    constexpr int S_v = 128;
    constexpr int cols_per_warp = 4;
    constexpr int lanes_per_col = 8;
    constexpr int rows_per_lane = S_v / lanes_per_col;
    constexpr float kInvSqrtD = 0.08838834764831844f;

    const int h_idx = blockIdx.x;
    const int hk    = h_idx % n_k_heads;
    const int lane  = threadIdx.x;
    const int col_in_warp = lane >> 3;
    const int lane_in_col = lane & 7;
    const int col = (blockIdx.z * 4 + threadIdx.y) * cols_per_warp + col_in_warp;

    const float * st_col = state + ((size_t)h_idx * S_v + col) * S_v;
    float s_shard[rows_per_lane];
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r] = st_col[i];
    }

    const float dt_b  = ssm_dt_bias[h_idx];
    const float a_val = ssm_a[h_idx];
    const int k_base  = n_k_heads * S_v;
    const int v_base  = 2 * n_k_heads * S_v;
    const int ba_stride = 2 * n_v_heads;

    for (int t = 0; t < n; ++t) {
        const float * tok_c = conv_out + (size_t)t * conv_dim;
        const float * q_t   = tok_c + hk * S_v;
        const float * k_t   = tok_c + k_base + hk * S_v;
        const float * v_t   = tok_c + v_base + h_idx * S_v;

        float q_reg[rows_per_lane];
        float k_reg[rows_per_lane];
        float q2 = 0.0f;
        float k2 = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            const int i = r * lanes_per_col + lane_in_col;
            const float qv = q_t[i];
            const float kv = k_t[i];
            q_reg[r] = qv;
            k_reg[r] = kv;
            q2 += qv * qv;
            k2 += kv * kv;
        }
        q2 = warp_reduce_sum<lanes_per_col>(q2);
        k2 = warp_reduce_sum<lanes_per_col>(k2);
        const float q_inv = rsqrtf(q2 + 1e-6f) * kInvSqrtD;
        const float k_inv = rsqrtf(k2 + 1e-6f);
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            q_reg[r] *= q_inv;
            k_reg[r] *= k_inv;
        }

        if (h_idx < n_k_heads && col == 0) {
            float * dst_k = tape_k_norm + ((size_t)t * n_k_heads + h_idx) * S_v;
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                dst_k[r * lanes_per_col + lane_in_col] = k_reg[r];
            }
        }

        const float beta_raw  = ba[(size_t)t * ba_stride + h_idx];
        const float alpha_raw = ba[(size_t)t * ba_stride + n_v_heads + h_idx];
        const float beta_val  = sigmoid_f32(beta_raw);
        const float x_a = alpha_raw + dt_b;
        const float sp  = (x_a > 20.0f) ? x_a : log1pf(__expf(x_a));
        const float g_val = __expf(sp * a_val);

        const float v_col = v_t[col];
        if (lane_in_col == 0) {
            tape_v[((size_t)t * n_v_heads + h_idx) * S_v + col] = v_col;
            if (col == 0) {
                tape_beta[(size_t)t * n_v_heads + h_idx] = beta_val;
                tape_g[(size_t)t * n_v_heads + h_idx]    = g_val;
            }
        }

        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            kv_shard += s_shard[r] * k_reg[r];
        }
        const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
        const float delta_col = (v_col - g_val * kv_col) * beta_val;

        float attn_partial = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            s_shard[r] = fmaf(k_reg[r], delta_col, g_val * s_shard[r]);
            attn_partial += s_shard[r] * q_reg[r];
        }
        const float attn_col = warp_reduce_sum<lanes_per_col>(attn_partial);

        if (lane_in_col == 0) {
            gdn_out[(size_t)t * (n_v_heads * S_v) + h_idx * S_v + col] = attn_col;
        }
    }
}

__global__ __launch_bounds__(128, 2)
void gdn_s_commit_all_f32_kernel(
        uint8_t * __restrict__ gdn_arena,
        const size_t gdn_layer_stride,
        const size_t gdn_conv_bytes,
        const uint8_t * __restrict__ tape_arena,
        const size_t tape_layer_stride,
        const size_t k_norm_off,
        const size_t v_off,
        const size_t beta_off,
        const size_t g_off,
        const int k_accept,
        const int n_k_heads,
        const int n_v_heads) {
    constexpr int S_v = 128;
    constexpr int cols_per_warp = 4;
    constexpr int lanes_per_col = 8;
    constexpr int rows_per_lane = S_v / lanes_per_col;

    const int h_idx  = blockIdx.x;
    const int il_gdn = blockIdx.y;
    const int hk     = h_idx % n_k_heads;
    const int lane   = threadIdx.x;
    const int col_in_warp = lane >> 3;
    const int lane_in_col = lane & 7;
    const int col = (blockIdx.z * 4 + threadIdx.y) * cols_per_warp + col_in_warp;

    float * state = reinterpret_cast<float *>(gdn_arena + (size_t)il_gdn * gdn_layer_stride + gdn_conv_bytes);
    float * st_col = state + ((size_t)h_idx * S_v + col) * S_v;
    float s_shard[rows_per_lane];
#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        const int i = r * lanes_per_col + lane_in_col;
        s_shard[r] = st_col[i];
    }

    const uint8_t * tape_base = tape_arena + (size_t)il_gdn * tape_layer_stride;
    const float * tape_k_norm = reinterpret_cast<const float *>(tape_base + k_norm_off);
    const float * tape_v      = reinterpret_cast<const float *>(tape_base + v_off);
    const float * tape_beta   = reinterpret_cast<const float *>(tape_base + beta_off);
    const float * tape_g      = reinterpret_cast<const float *>(tape_base + g_off);

    for (int t = 0; t < k_accept; ++t) {
        const float * k_t = tape_k_norm + ((size_t)t * n_k_heads + hk) * S_v;
        float k_reg[rows_per_lane];
        float kv_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            const int i = r * lanes_per_col + lane_in_col;
            const float kr = k_t[i];
            k_reg[r] = kr;
            kv_shard += s_shard[r] * kr;
        }
        const float beta_val  = tape_beta[(size_t)t * n_v_heads + h_idx];
        const float g_val     = tape_g[(size_t)t * n_v_heads + h_idx];
        const float v_col     = tape_v[((size_t)t * n_v_heads + h_idx) * S_v + col];
        const float kv_col    = warp_reduce_sum<lanes_per_col>(kv_shard);
        const float delta_col = (v_col - g_val * kv_col) * beta_val;

#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            s_shard[r] = fmaf(k_reg[r], delta_col, g_val * s_shard[r]);
        }
    }

#pragma unroll
    for (int r = 0; r < rows_per_lane; ++r) {
        const int i = r * lanes_per_col + lane_in_col;
        st_col[i] = s_shard[r];
    }
}

// =============================================================================
// 2b. Chunked GDN Prefill (C = 32, pure FP32, WY intra-chunk + inter-chunk)
// =============================================================================
__global__ __launch_bounds__(128)
void gdn_prep_qk_norm_f32_kernel(
        const float * __restrict__ conv_out,
        float * __restrict__ q_norm,
        float * __restrict__ k_norm,
        const int n,
        const int n_k_heads,
        const int conv_dim) {
    constexpr int S_v = 128;
    constexpr float kInvSqrtD = 0.08838834764831844f; // 1 / sqrt(128)
    const int t    = blockIdx.x;
    const int hk   = blockIdx.y;
    const int d    = threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;

    const float * tok_c = conv_out + (size_t)t * conv_dim;
    const float qv = tok_c[(size_t)hk * S_v + d];
    const float kv = tok_c[(size_t)(n_k_heads + hk) * S_v + d];

    const float q2_w = warp_reduce_sum<32>(qv * qv);
    const float k2_w = warp_reduce_sum<32>(kv * kv);
    __shared__ float s_q2[4];
    __shared__ float s_k2[4];
    if (lane == 0) {
        s_q2[warp] = q2_w;
        s_k2[warp] = k2_w;
    }
    lds_barrier();

    const float tot_q2 = s_q2[0] + s_q2[1] + s_q2[2] + s_q2[3];
    const float tot_k2 = s_k2[0] + s_k2[1] + s_k2[2] + s_k2[3];
    const float q_inv = rsqrtf(tot_q2 + 1e-6f) * kInvSqrtD;
    const float k_inv = rsqrtf(tot_k2 + 1e-6f);

    const size_t out_off = ((size_t)hk * n + t) * S_v + d;
    q_norm[out_off] = qv * q_inv;
    k_norm[out_off] = kv * k_inv;
}

__global__ __launch_bounds__(256, 2)
void gdn_chunked_prep_tp_f32_kernel(
        const float * __restrict__ q_norm,
        const float * __restrict__ k_norm,
        const float * __restrict__ ba,
        const float * __restrict__ ssm_dt_bias,
        const float * __restrict__ ssm_a,
        float * __restrict__ T_mat,
        float * __restrict__ P_mat,
        float * __restrict__ Gamma_out,
        float * __restrict__ Beta_out,
        const int n,
        const int n_k_heads,
        const int n_v_heads) {
    constexpr int C   = 32;
    constexpr int S_v = 128;

    const int c_idx = blockIdx.x;
    const int h_idx = blockIdx.y;
    const int hk    = h_idx % n_k_heads;
    const int t0    = c_idx * C;
    const int valid = min(C, n - t0);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int my   = tid >> 4;
    const int mx   = tid & 15;

    __shared__ float lds_q[64][32];
    __shared__ float lds_k[64][32];
    __shared__ float lds_m[32][32];
    __shared__ float lds_pref[32];
    __shared__ float lds_beta[32];

    float kk[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
    float qk[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};

    const int tl    = tid >> 3;       // 0..31
    const int d_off = (tid & 7) * 8;  // 0,8,...,56

    for (int d_half = 0; d_half < 2; ++d_half) {
        if (tl < valid) {
            const size_t qk_off = ((size_t)hk * n + (t0 + tl)) * S_v + d_half * 64 + d_off;
            const float4 q0 = *reinterpret_cast<const float4 *>(q_norm + qk_off + 0);
            const float4 q1 = *reinterpret_cast<const float4 *>(q_norm + qk_off + 4);
            const float4 k0 = *reinterpret_cast<const float4 *>(k_norm + qk_off + 0);
            const float4 k1 = *reinterpret_cast<const float4 *>(k_norm + qk_off + 4);
            lds_q[d_off + 0][tl] = q0.x; lds_q[d_off + 1][tl] = q0.y;
            lds_q[d_off + 2][tl] = q0.z; lds_q[d_off + 3][tl] = q0.w;
            lds_q[d_off + 4][tl] = q1.x; lds_q[d_off + 5][tl] = q1.y;
            lds_q[d_off + 6][tl] = q1.z; lds_q[d_off + 7][tl] = q1.w;
            lds_k[d_off + 0][tl] = k0.x; lds_k[d_off + 1][tl] = k0.y;
            lds_k[d_off + 2][tl] = k0.z; lds_k[d_off + 3][tl] = k0.w;
            lds_k[d_off + 4][tl] = k1.x; lds_k[d_off + 5][tl] = k1.y;
            lds_k[d_off + 6][tl] = k1.z; lds_k[d_off + 7][tl] = k1.w;
        } else {
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                lds_q[d_off + m][tl] = 0.0f;
                lds_k[d_off + m][tl] = 0.0f;
            }
        }
        lds_barrier();

#pragma unroll 4
        for (int d = 0; d < 64; ++d) {
            const float kr0 = lds_k[d][my * 2 + 0];
            const float kr1 = lds_k[d][my * 2 + 1];
            const float qr0 = lds_q[d][my * 2 + 0];
            const float qr1 = lds_q[d][my * 2 + 1];
            const float kc0 = lds_k[d][mx * 2 + 0];
            const float kc1 = lds_k[d][mx * 2 + 1];
            kk[0][0] = fmaf(kr0, kc0, kk[0][0]);
            kk[0][1] = fmaf(kr0, kc1, kk[0][1]);
            kk[1][0] = fmaf(kr1, kc0, kk[1][0]);
            kk[1][1] = fmaf(kr1, kc1, kk[1][1]);
            qk[0][0] = fmaf(qr0, kc0, qk[0][0]);
            qk[0][1] = fmaf(qr0, kc1, qk[0][1]);
            qk[1][0] = fmaf(qr1, kc0, qk[1][0]);
            qk[1][1] = fmaf(qr1, kc1, qk[1][1]);
        }
        lds_barrier();
    }

    if (warp == 0) {
        const int ba_stride = 2 * n_v_heads;
        float beta_val = 0.0f;
        float log_g    = 0.0f;
        if (lane < valid) {
            const float beta_raw  = ba[(size_t)(t0 + lane) * ba_stride + h_idx];
            const float alpha_raw = ba[(size_t)(t0 + lane) * ba_stride + n_v_heads + h_idx];
            beta_val = sigmoid_f32(beta_raw);
            const float x_a = alpha_raw + ssm_dt_bias[h_idx];
            const float sp  = (x_a > 20.0f) ? x_a : log1pf(__expf(x_a));
            log_g = sp * ssm_a[h_idx];
        }
        float g_pref = log_g;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up(g_pref, off, 32);
            if (lane >= off) g_pref += prev;
        }
        lds_pref[lane] = g_pref;
        lds_beta[lane] = beta_val;
        const size_t gb_off = ((size_t)c_idx * n_v_heads + h_idx) * C + lane;
        Gamma_out[gb_off] = g_pref;
        Beta_out[gb_off]  = beta_val;
    }
    lds_barrier();

    float * P_out = P_mat + ((size_t)c_idx * n_v_heads + h_idx) * (C * C);
#pragma unroll
    for (int ir = 0; ir < 2; ++ir) {
#pragma unroll
        for (int ic = 0; ic < 2; ++ic) {
            const int r = my * 2 + ir;
            const int c = mx * 2 + ic;
            if (r < valid && c <= r) {
                const float decay = __expf(lds_pref[r] - lds_pref[c]);
                P_out[r * C + c] = qk[ir][ic] * decay;
                lds_m[r][c]      = (c < r) ? (kk[ir][ic] * decay * lds_beta[r]) : 0.0f;
            } else {
                P_out[r * C + c] = 0.0f;
                lds_m[r][c]      = 0.0f;
            }
        }
    }
    lds_barrier();

    float * T_out = T_mat + ((size_t)c_idx * n_v_heads + h_idx) * (C * C);
    for (int row = warp; row < C; row += 8) {
        float x = (lane == row) ? 1.0f : ((lane < row) ? -lds_m[row][lane] : 0.0f);
        for (int pivot = row - 1; pivot > 0; --pivot) {
            const float xp = __shfl(x, pivot, 32);
            if (lane < pivot) {
                x -= xp * lds_m[pivot][lane];
            }
        }
        T_out[row * C + lane] = x;
    }
}

__global__ __launch_bounds__(256, 2)
void gdn_chunked_state_f32_kernel(
        const float * __restrict__ q_norm,
        const float * __restrict__ k_norm,
        const float * __restrict__ conv_out,
        const float * __restrict__ T_mat,
        const float * __restrict__ P_mat,
        const float * __restrict__ Gamma_in,
        const float * __restrict__ Beta_in,
        float * __restrict__ state,
        float * __restrict__ gdn_out,
        const int n,
        const int n_k_heads,
        const int n_v_heads,
        const int conv_dim) {
    constexpr int C   = 32;
    constexpr int S_v = 128;

    const int h_idx    = blockIdx.x;
    const int v0       = blockIdx.y * 32;
    const int hk       = h_idx % n_k_heads;
    const int n_chunks = (n + C - 1) / C;
    const int v_base   = 2 * n_k_heads * S_v;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float lds_s[128][32];
    __shared__ union {
        float qk[2][32][64];
        struct {
            float r[32][32];
            float u[32][32];
            float tp[32][32];
            float pref[32];
            float beta[32];
            float gamma[32];
        } st;
    } lds_w;

    // Load initial state S[128, 32] into lds_s and s_reg[4][4]
    {
        const int vl = tid >> 3;       // 0..31
        const int rb = (tid & 7) * 16; // 0,16,...,112
        const float * st_ptr = state + ((size_t)h_idx * S_v + v0 + vl) * S_v + rb;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float4 f4 = *reinterpret_cast<const float4 *>(st_ptr + m * 4);
            lds_s[rb + m * 4 + 0][vl] = f4.x;
            lds_s[rb + m * 4 + 1][vl] = f4.y;
            lds_s[rb + m * 4 + 2][vl] = f4.z;
            lds_s[rb + m * 4 + 3][vl] = f4.w;
        }
    }
    lds_barrier();

    const int sy = tid >> 3; // 0..31 (4 rows: sy*4 + 0..3)
    const int sx = tid & 7;  // 0..7  (4 cols: sx*4 + 0..3)
    float s_reg[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 f4 = *reinterpret_cast<const float4 *>(&lds_s[sy * 4 + i][sx * 4]);
        s_reg[i][0] = f4.x;
        s_reg[i][1] = f4.y;
        s_reg[i][2] = f4.z;
        s_reg[i][3] = f4.w;
    }
    lds_barrier();

    const int sp = warp >> 2;
    const int qy = (warp & 3) * 4 + (lane >> 3); // 0..15
    const int qx = lane & 7;                     // 0..7
    const int my = tid >> 4;
    const int mx = tid & 15;

#pragma unroll 1
    for (int c_idx = 0; c_idx < n_chunks; ++c_idx) {
        const int t0    = c_idx * C;
        const int valid = min(C, n - t0);

        // Step A: Fused KS = K_c @ S and QS = Q_c @ S ([64, 128] @ [128, 32] -> [64, 32])
        float acc[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

        {
            const int htid  = tid & 127;
            const int row64 = htid >> 1;      // 0..63 (0..31=K, 32..63=Q)
            const int d_off = (htid & 1) * 16;
            const int tl    = row64 & 31;
            const float * qk_src = (row64 >= 32) ? q_norm : k_norm;

            for (int d_sub = 0; d_sub < 64; d_sub += 32) {
                if (tl < valid) {
                    const size_t off = ((size_t)hk * n + (t0 + tl)) * S_v + sp * 64 + d_sub + d_off;
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const float4 f4 = *reinterpret_cast<const float4 *>(qk_src + off + m * 4);
                        lds_w.qk[sp][d_off + m * 4 + 0][row64] = f4.x;
                        lds_w.qk[sp][d_off + m * 4 + 1][row64] = f4.y;
                        lds_w.qk[sp][d_off + m * 4 + 2][row64] = f4.z;
                        lds_w.qk[sp][d_off + m * 4 + 3][row64] = f4.w;
                    }
                } else {
#pragma unroll
                    for (int dk = 0; dk < 16; ++dk) {
                        lds_w.qk[sp][d_off + dk][row64] = 0.0f;
                    }
                }
                lds_barrier();

#pragma unroll 4
                for (int dk = 0; dk < 32; ++dk) {
                    const float4 qv = *reinterpret_cast<const float4 *>(&lds_w.qk[sp][dk][qy * 4]);
                    const float4 sv = *reinterpret_cast<const float4 *>(&lds_s[sp * 64 + d_sub + dk][qx * 4]);
                    acc[0][0] = fmaf(qv.x, sv.x, acc[0][0]); acc[0][1] = fmaf(qv.x, sv.y, acc[0][1]);
                    acc[0][2] = fmaf(qv.x, sv.z, acc[0][2]); acc[0][3] = fmaf(qv.x, sv.w, acc[0][3]);
                    acc[1][0] = fmaf(qv.y, sv.x, acc[1][0]); acc[1][1] = fmaf(qv.y, sv.y, acc[1][1]);
                    acc[1][2] = fmaf(qv.y, sv.z, acc[1][2]); acc[1][3] = fmaf(qv.y, sv.w, acc[1][3]);
                    acc[2][0] = fmaf(qv.z, sv.x, acc[2][0]); acc[2][1] = fmaf(qv.z, sv.y, acc[2][1]);
                    acc[2][2] = fmaf(qv.z, sv.z, acc[2][2]); acc[2][3] = fmaf(qv.z, sv.w, acc[2][3]);
                    acc[3][0] = fmaf(qv.w, sv.x, acc[3][0]); acc[3][1] = fmaf(qv.w, sv.y, acc[3][1]);
                    acc[3][2] = fmaf(qv.w, sv.z, acc[3][2]); acc[3][3] = fmaf(qv.w, sv.w, acc[3][3]);
                }
                lds_barrier();
            }
        }

        if (sp == 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                *reinterpret_cast<float4 *>(&lds_s[qy * 4 + i][qx * 4]) =
                    make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            }
        }
        lds_barrier();

        if (sp == 1) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 prev = *reinterpret_cast<const float4 *>(&lds_s[qy * 4 + i][qx * 4]);
                *reinterpret_cast<float4 *>(&lds_s[qy * 4 + i][qx * 4]) =
                    make_float4(prev.x + acc[i][0], prev.y + acc[i][1], prev.z + acc[i][2], prev.w + acc[i][3]);
            }
        }
        if (tid < C) {
            const size_t gb_off = ((size_t)c_idx * n_v_heads + h_idx) * C + tid;
            const float pref    = Gamma_in[gb_off];
            lds_w.st.pref[tid]  = pref;
            lds_w.st.beta[tid]  = Beta_in[gb_off];
            lds_w.st.gamma[tid] = __expf(pref);
        }
        lds_barrier();

        // Step B: R = beta * (V - gamma * KS) into lds_w.st.r, load T_c into lds_w.st.tp
        const size_t tp_base = ((size_t)c_idx * n_v_heads + h_idx) * (C * C);
        {
            const int tl  = tid >> 3;
            const int vl4 = (tid & 7) * 4;
            float4 v4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (tl < valid) {
                v4 = *reinterpret_cast<const float4 *>(
                    conv_out + (size_t)(t0 + tl) * conv_dim + v_base + h_idx * S_v + v0 + vl4);
            }
            const float4 ks4 = *reinterpret_cast<const float4 *>(&lds_s[tl][vl4]);
            const float b    = lds_w.st.beta[tl];
            const float gm   = lds_w.st.gamma[tl];
            *reinterpret_cast<float4 *>(&lds_w.st.r[tl][vl4]) = make_float4(
                b * (v4.x - gm * ks4.x),
                b * (v4.y - gm * ks4.y),
                b * (v4.z - gm * ks4.z),
                b * (v4.w - gm * ks4.w));
            *reinterpret_cast<float4 *>(&lds_w.st.tp[tl][vl4]) =
                *reinterpret_cast<const float4 *>(T_mat + tp_base + tl * C + vl4);
        }
        lds_barrier();

        // Step C: U = T_c @ R into lds_w.st.u
        {
            float u22[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
            const int r0 = my * 2;
            const int c0 = mx * 2;
            const int k_max = r0 + 1;
            for (int k = 0; k <= k_max; ++k) {
                const float t0_v = lds_w.st.tp[r0 + 0][k];
                const float t1_v = lds_w.st.tp[r0 + 1][k];
                const float rk0  = lds_w.st.r[k][c0 + 0];
                const float rk1  = lds_w.st.r[k][c0 + 1];
                u22[0][0] = fmaf(t0_v, rk0, u22[0][0]);
                u22[0][1] = fmaf(t0_v, rk1, u22[0][1]);
                u22[1][0] = fmaf(t1_v, rk0, u22[1][0]);
                u22[1][1] = fmaf(t1_v, rk1, u22[1][1]);
            }
            lds_w.st.u[r0 + 0][c0 + 0] = u22[0][0];
            lds_w.st.u[r0 + 0][c0 + 1] = u22[0][1];
            lds_w.st.u[r0 + 1][c0 + 0] = u22[1][0];
            lds_w.st.u[r0 + 1][c0 + 1] = u22[1][1];
        }
        lds_barrier();

        // Step D: Load P_c into lds_w.st.tp, compute O = gamma * QS + P_c @ U, store gdn_out
        {
            const int tl  = tid >> 3;
            const int vl4 = (tid & 7) * 4;
            *reinterpret_cast<float4 *>(&lds_w.st.tp[tl][vl4]) =
                *reinterpret_cast<const float4 *>(P_mat + tp_base + tl * C + vl4);
        }
        lds_barrier();

        {
            float pu[2][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
            const int r0 = my * 2;
            const int c0 = mx * 2;
            const int k_max = r0 + 1;
            for (int k = 0; k <= k_max; ++k) {
                const float p0_v = lds_w.st.tp[r0 + 0][k];
                const float p1_v = lds_w.st.tp[r0 + 1][k];
                const float uk0  = lds_w.st.u[k][c0 + 0];
                const float uk1  = lds_w.st.u[k][c0 + 1];
                pu[0][0] = fmaf(p0_v, uk0, pu[0][0]);
                pu[0][1] = fmaf(p0_v, uk1, pu[0][1]);
                pu[1][0] = fmaf(p1_v, uk0, pu[1][0]);
                pu[1][1] = fmaf(p1_v, uk1, pu[1][1]);
            }
#pragma unroll
            for (int ir = 0; ir < 2; ++ir) {
                const int r = r0 + ir;
                if (r < valid) {
                    const float gm = lds_w.st.gamma[r];
#pragma unroll
                    for (int ic = 0; ic < 2; ++ic) {
                        const int c = c0 + ic;
                        gdn_out[(size_t)(t0 + r) * (n_v_heads * S_v) + h_idx * S_v + v0 + c] =
                            fmaf(gm, lds_s[32 + r][c], pu[ir][ic]);
                    }
                }
            }
        }
        lds_barrier();

        // Step E: S = gamma_end * S + K_scaled^T @ U
        float (*lds_ks)[128] = reinterpret_cast<float (*)[128]>(lds_s);
        const float pref_end = lds_w.st.pref[valid - 1];
        {
            const int tl = tid >> 3;
            const int db = (tid & 7) * 16;
            if (tl < valid) {
                const float sc = __expf(pref_end - lds_w.st.pref[tl]);
                const float * kp = k_norm + ((size_t)hk * n + (t0 + tl)) * S_v + db;
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const float4 f4 = *reinterpret_cast<const float4 *>(kp + m * 4);
                    lds_ks[tl][db + m * 4 + 0] = f4.x * sc;
                    lds_ks[tl][db + m * 4 + 1] = f4.y * sc;
                    lds_ks[tl][db + m * 4 + 2] = f4.z * sc;
                    lds_ks[tl][db + m * 4 + 3] = f4.w * sc;
                }
            } else {
#pragma unroll
                for (int dk = 0; dk < 16; ++dk) {
                    lds_ks[tl][db + dk] = 0.0f;
                }
            }
        }
        lds_barrier();

        const float g_end = __expf(pref_end);
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) s_reg[i][j] *= g_end;

#pragma unroll 4
        for (int k = 0; k < C; ++k) {
            const float4 kv = *reinterpret_cast<const float4 *>(&lds_ks[k][sy * 4]);
            const float4 uv = *reinterpret_cast<const float4 *>(&lds_w.st.u[k][sx * 4]);
            s_reg[0][0] = fmaf(kv.x, uv.x, s_reg[0][0]); s_reg[0][1] = fmaf(kv.x, uv.y, s_reg[0][1]);
            s_reg[0][2] = fmaf(kv.x, uv.z, s_reg[0][2]); s_reg[0][3] = fmaf(kv.x, uv.w, s_reg[0][3]);
            s_reg[1][0] = fmaf(kv.y, uv.x, s_reg[1][0]); s_reg[1][1] = fmaf(kv.y, uv.y, s_reg[1][1]);
            s_reg[1][2] = fmaf(kv.y, uv.z, s_reg[1][2]); s_reg[1][3] = fmaf(kv.y, uv.w, s_reg[1][3]);
            s_reg[2][0] = fmaf(kv.z, uv.x, s_reg[2][0]); s_reg[2][1] = fmaf(kv.z, uv.y, s_reg[2][1]);
            s_reg[2][2] = fmaf(kv.z, uv.z, s_reg[2][2]); s_reg[2][3] = fmaf(kv.z, uv.w, s_reg[2][3]);
            s_reg[3][0] = fmaf(kv.w, uv.x, s_reg[3][0]); s_reg[3][1] = fmaf(kv.w, uv.y, s_reg[3][1]);
            s_reg[3][2] = fmaf(kv.w, uv.z, s_reg[3][2]); s_reg[3][3] = fmaf(kv.w, uv.w, s_reg[3][3]);
        }
        lds_barrier();

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            *reinterpret_cast<float4 *>(&lds_s[sy * 4 + i][sx * 4]) =
                make_float4(s_reg[i][0], s_reg[i][1], s_reg[i][2], s_reg[i][3]);
        }
        lds_barrier();
    }

    // Store final S back to global state
    {
        const int vl = tid >> 3;
        const int rb = (tid & 7) * 16;
        float * st_ptr = state + ((size_t)h_idx * S_v + v0 + vl) * S_v + rb;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            *reinterpret_cast<float4 *>(st_ptr + m * 4) = make_float4(
                lds_s[rb + m * 4 + 0][vl],
                lds_s[rb + m * 4 + 1][vl],
                lds_s[rb + m * 4 + 2][vl],
                lds_s[rb + m * 4 + 3][vl]);
        }
    }
}

// =============================================================================
// 3. GQA Q RMSNorm + Partial NeoX RoPE (n_rot = 64, theta = 1e7, head_dim = 256)
// =============================================================================
template <bool USE_DPOS>
__global__ __launch_bounds__(256)
void gqa_q_norm_rope_f32_kernel(
        const float * __restrict__ d_qg,
        const float * __restrict__ q_norm_w,
        float * __restrict__ d_q_rope,
        const int n_heads,
        const int head_dim,
        const int pos_start,
        const int32_t * __restrict__ d_pos) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;

    const float * q_in = d_qg + ((size_t)t * n_heads + h) * (2 * head_dim);
    const float x = q_in[d];
    const float g = q_norm_w[d];

    float sum2 = warp_reduce_sum<32>(x * x);
    __shared__ float s_red[8];
    __shared__ float sq[256];
    if (lane == 0) s_red[warp] = sum2;
    lds_barrier();

    float tot2 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot2 += s_red[w];
    const float inv_rms = rsqrtf(tot2 * (1.0f / (float)head_dim) + 1e-6f);
    sq[d] = x * inv_rms * g;
    lds_barrier();

    float * q_out = d_q_rope + ((size_t)t * n_heads + h) * head_dim;
    if (d < 32) {
        const int p0      = USE_DPOS ? *d_pos : pos_start;
        const float pos   = (float)(p0 + t);
        const float theta = pos * powf(10000000.0f, -2.0f * (float)d / 64.0f);
        float s, c;
        sincosf(theta, &s, &c);
        const float x0 = sq[d];
        const float x1 = sq[d + 32];
        q_out[d]      = x0 * c - x1 * s;
        q_out[d + 32] = x0 * s + x1 * c;
    } else if (d >= 64) {
        q_out[d] = sq[d];
    }
}

// =============================================================================
// 4. GQA K RMSNorm + Partial NeoX RoPE + KV Cache Store (Q8Q4 / Q8Q8 / F16)
// =============================================================================
enum KvKernelMode : int {
    KV_MODE_F16  = 0,
    KV_MODE_Q8Q4 = 1,
    KV_MODE_Q8Q8 = 2,
};

template <int MODE, bool USE_DPOS>
__global__ __launch_bounds__(256)
void gqa_kv_norm_rope_store_kernel(
        const float * __restrict__ d_k_proj,
        const float * __restrict__ d_v_proj,
        const float * __restrict__ k_norm_w,
        int8_t * __restrict__ k_q,
        __half * __restrict__ k_d,
        uint32_t * __restrict__ v_q,
        int8_t * __restrict__ v_q8,
        __half * __restrict__ v_d,
        __half * __restrict__ k_f16,
        __half * __restrict__ v_f16,
        const int n_kv_heads,
        const int head_dim,
        const int ctx_len,
        const int pos_start,
        const int32_t * __restrict__ d_pos) {
    const int t    = blockIdx.x;
    const int hkv  = blockIdx.y;
    const int d    = threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;
    const int p0   = USE_DPOS ? *d_pos : pos_start;

    const float x = d_k_proj[((size_t)t * n_kv_heads + hkv) * head_dim + d];
    const float g = k_norm_w[d];

    float sum2 = warp_reduce_sum<32>(x * x);
    __shared__ float s_red[8];
    __shared__ union {
        float   f[256];
        int32_t i[256];
    } smem;
    if (lane == 0) s_red[warp] = sum2;
    lds_barrier();

    float tot2 = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot2 += s_red[w];
    const float inv_rms = rsqrtf(tot2 * (1.0f / (float)head_dim) + 1e-6f);
    smem.f[d] = x * inv_rms * g;
    lds_barrier();

    if (d < 32) {
        const float pos   = (float)(p0 + t);
        const float theta = pos * powf(10000000.0f, -2.0f * (float)d / 64.0f);
        float s, c;
        sincosf(theta, &s, &c);
        const float x0 = smem.f[d];
        const float x1 = smem.f[d + 32];
        smem.f[d]      = x0 * c - x1 * s;
        smem.f[d + 32] = x0 * s + x1 * c;
    }
    lds_barrier();

    const float k_val = smem.f[d];
    const float v_val = d_v_proj[((size_t)t * n_kv_heads + hkv) * head_dim + d];
    const size_t slot = (size_t)hkv * ctx_len + (p0 + t);

    if constexpr (MODE == KV_MODE_F16) {
        k_f16[slot * head_dim + d] = __float2half(k_val);
        v_f16[slot * head_dim + d] = __float2half(v_val);
    } else if constexpr (MODE == KV_MODE_Q8Q8) {
        // Warp-local Q8 per-32 for both K and V: zero extra lds_barrier().
        const float amax_k = warp_reduce_max<32>(fabsf(k_val));
        const float sk_sc  = amax_k * (1.0f / 127.0f);
        const float ik_inv = (amax_k > 0.0f) ? (127.0f / amax_k) : 0.0f;
        const int   qk     = max(-127, min(127, __float2int_rn(k_val * ik_inv)));
        k_q[slot * head_dim + d] = (int8_t)qk;
        if (lane == 0) k_d[slot * 8 + warp] = __float2half(sk_sc);

        const float amax_v = warp_reduce_max<32>(fabsf(v_val));
        const float sv_sc  = amax_v * (1.0f / 127.0f);
        const float iv_inv = (amax_v > 0.0f) ? (127.0f / amax_v) : 0.0f;
        const int   qv     = max(-127, min(127, __float2int_rn(v_val * iv_inv)));
        v_q8[slot * head_dim + d] = (int8_t)qv;
        if (lane == 0) v_d[slot * 8 + warp] = __float2half(sv_sc);
    } else {
        const float amax_k = warp_reduce_max<32>(fabsf(k_val));
        const float sk_sc  = amax_k * (1.0f / 127.0f);
        const float ik_inv = (amax_k > 0.0f) ? (127.0f / amax_k) : 0.0f;
        const int   qk     = max(-127, min(127, __float2int_rn(k_val * ik_inv)));
        k_q[slot * head_dim + d] = (int8_t)qk;
        if (lane == 0) k_d[slot * 8 + warp] = __float2half(sk_sc);

        const float amax_v = warp_reduce_max<32>(fabsf(v_val));
        const float sv_sc  = amax_v * (1.0f / 7.5f);
        const float iv_inv = (amax_v > 0.0f) ? (7.5f / amax_v) : 0.0f;
        const int   qv     = max(-8, min(7, __float2int_rn(v_val * iv_inv)));
        if (lane == 0) v_d[slot * 8 + warp] = __float2half(sv_sc);

        lds_barrier();
        smem.i[d] = qv;
        lds_barrier();

        if (d < 32) {
            uint32_t packed = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                packed |= ((uint32_t)(smem.i[d * 8 + j] & 0xF)) << (4 * j);
            }
            v_q[slot * 32 + d] = packed;
        }
    }
}

// =============================================================================
// 5. GQA Causal Attention (Prefill & Short-Context Decode)
//    WG = 256 (8 warps); each lane holds 8 dims of Q (d = lane*8 .. +7).
// =============================================================================
template <int MODE, bool USE_DPOS>
__global__ __launch_bounds__(256, 2)
void gqa_attn_causal_kernel(
        const float * __restrict__ d_q_rope,
        const int8_t * __restrict__ k_q,
        const __half * __restrict__ k_d,
        const uint32_t * __restrict__ v_q,
        const int8_t * __restrict__ v_q8,
        const __half * __restrict__ v_d,
        const __half * __restrict__ k_f16,
        const __half * __restrict__ v_f16,
        float * __restrict__ d_attn_out,
        const int n_heads,
        const int n_kv_heads,
        const int ctx_len,
        const int pos_start,
        const int32_t * __restrict__ d_pos) {
    constexpr int D = 256;
    constexpr float kKqScale = 0.0625f; // 1 / sqrt(256)
    const int tq   = blockIdx.x;
    const int hq   = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int kv_group = n_heads / n_kv_heads;
    const int hkv = hq / kv_group;
    const int p0  = USE_DPOS ? *d_pos : pos_start;
    const int p_q = p0 + tq;

    const float * q_ptr = d_q_rope + ((size_t)tq * n_heads + hq) * D + lane * 8;
    const float4 q4_0 = *reinterpret_cast<const float4 *>(q_ptr + 0);
    const float4 q4_1 = *reinterpret_cast<const float4 *>(q_ptr + 4);
    const float q_r[8] = {
        q4_0.x * kKqScale, q4_0.y * kKqScale, q4_0.z * kKqScale, q4_0.w * kKqScale,
        q4_1.x * kKqScale, q4_1.y * kKqScale, q4_1.z * kKqScale, q4_1.w * kKqScale
    };

    float m_i = -1e38f;
    float l_i = 0.0f;
    float o_r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const size_t kv_head_base = (size_t)hkv * ctx_len;
    const int grp32 = lane >> 2;

    for (int tk = warp; tk <= p_q; tk += 8) {
        const size_t slot = kv_head_base + tk;
        float dot = 0.0f;
        float vv[8];

        if constexpr (MODE == KV_MODE_Q8Q4 || MODE == KV_MODE_Q8Q8) {
            const float ks = __half2float(k_d[slot * 8 + grp32]);
            const int2 kp  = *reinterpret_cast<const int2 *>(k_q + slot * D + lane * 8);
            const uint32_t kp0 = (uint32_t)kp.x;
            const uint32_t kp1 = (uint32_t)kp.y;
            dot += q_r[0] * (float)(int8_t)(kp0 & 0xFFu);
            dot += q_r[1] * (float)(int8_t)((kp0 >> 8) & 0xFFu);
            dot += q_r[2] * (float)(int8_t)((kp0 >> 16) & 0xFFu);
            dot += q_r[3] * (float)(int8_t)((kp0 >> 24) & 0xFFu);
            dot += q_r[4] * (float)(int8_t)(kp1 & 0xFFu);
            dot += q_r[5] * (float)(int8_t)((kp1 >> 8) & 0xFFu);
            dot += q_r[6] * (float)(int8_t)((kp1 >> 16) & 0xFFu);
            dot += q_r[7] * (float)(int8_t)((kp1 >> 24) & 0xFFu);
            dot *= ks;

            const float vs = __half2float(v_d[slot * 8 + grp32]);
            if constexpr (MODE == KV_MODE_Q8Q8) {
                const int2 vp = *reinterpret_cast<const int2 *>(v_q8 + slot * D + lane * 8);
                const uint32_t vp0 = (uint32_t)vp.x;
                const uint32_t vp1 = (uint32_t)vp.y;
                vv[0] = (float)(int8_t)(vp0 & 0xFFu) * vs;
                vv[1] = (float)(int8_t)((vp0 >> 8) & 0xFFu) * vs;
                vv[2] = (float)(int8_t)((vp0 >> 16) & 0xFFu) * vs;
                vv[3] = (float)(int8_t)((vp0 >> 24) & 0xFFu) * vs;
                vv[4] = (float)(int8_t)(vp1 & 0xFFu) * vs;
                vv[5] = (float)(int8_t)((vp1 >> 8) & 0xFFu) * vs;
                vv[6] = (float)(int8_t)((vp1 >> 16) & 0xFFu) * vs;
                vv[7] = (float)(int8_t)((vp1 >> 24) & 0xFFu) * vs;
            } else {
                const uint32_t vp = v_q[slot * 32 + lane];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int qv = ((int32_t)(vp << (28 - 4 * j))) >> 28;
                    vv[j] = (float)qv * vs;
                }
            }
        } else {
            const __half2 * kh = reinterpret_cast<const __half2 *>(k_f16 + slot * D + lane * 8);
            const float2 kf0 = __half22float2(kh[0]);
            const float2 kf1 = __half22float2(kh[1]);
            const float2 kf2 = __half22float2(kh[2]);
            const float2 kf3 = __half22float2(kh[3]);
            dot = q_r[0] * kf0.x + q_r[1] * kf0.y + q_r[2] * kf1.x + q_r[3] * kf1.y
                + q_r[4] * kf2.x + q_r[5] * kf2.y + q_r[6] * kf3.x + q_r[7] * kf3.y;

            const __half2 * vh = reinterpret_cast<const __half2 *>(v_f16 + slot * D + lane * 8);
            const float2 vf0 = __half22float2(vh[0]);
            const float2 vf1 = __half22float2(vh[1]);
            const float2 vf2 = __half22float2(vh[2]);
            const float2 vf3 = __half22float2(vh[3]);
            vv[0] = vf0.x; vv[1] = vf0.y; vv[2] = vf1.x; vv[3] = vf1.y;
            vv[4] = vf2.x; vv[5] = vf2.y; vv[6] = vf3.x; vv[7] = vf3.y;
        }

        const float score = warp_reduce_sum<32>(dot);
        const float m_new = fmaxf(m_i, score);
        const float alpha = __expf(m_i - m_new);
        const float p     = __expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            o_r[j] = fmaf(p, vv[j], o_r[j] * alpha);
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];
    if (lane == 0) {
        s_m[warp] = m_i;
        s_l[warp] = l_i;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s_o[warp][lane * 8 + j] = o_r[j];
    }
    lds_barrier();

    float m_max = -1e38f;
#pragma unroll
    for (int w = 0; w < 8; ++w) m_max = fmaxf(m_max, s_m[w]);

    float l_tot = 0.0f;
    float o_tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float sw = (s_l[w] > 0.0f) ? __expf(s_m[w] - m_max) : 0.0f;
        l_tot += s_l[w] * sw;
        o_tot += s_o[w][tid] * sw;
    }
    d_attn_out[((size_t)tq * n_heads + hq) * D + tid] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
}

// =============================================================================
// 6. GQA Decode Split-K (n <= 8): SPLIT_K = 4 -> 96 WGs saturate 60 CUs
// =============================================================================
template <int MODE, bool USE_DPOS>
__global__ __launch_bounds__(256, 2)
void gqa_attn_decode_splitk_kernel(
        const float * __restrict__ d_q_rope,
        const int8_t * __restrict__ k_q,
        const __half * __restrict__ k_d,
        const uint32_t * __restrict__ v_q,
        const int8_t * __restrict__ v_q8,
        const __half * __restrict__ v_d,
        const __half * __restrict__ k_f16,
        const __half * __restrict__ v_f16,
        float * __restrict__ splitk_buf, // [n_heads, SPLIT_K, 258]: [m, l, o[256]]
        const int n_heads,
        const int n_kv_heads,
        const int ctx_len,
        const int p_q,
        const int32_t * __restrict__ d_pos) {
    constexpr int D = 256;
    constexpr int SPLIT_K = 4;
    constexpr int STRIDE  = 258;
    constexpr float kKqScale = 0.0625f;

    const int sp   = blockIdx.x;
    const int hq   = blockIdx.y;
    const int tq   = blockIdx.z;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pq   = (USE_DPOS ? *d_pos : p_q) + tq;

    const int kv_group = n_heads / n_kv_heads;
    const int hkv = hq / kv_group;

    const float * q_ptr = d_q_rope + ((size_t)tq * n_heads + hq) * D + lane * 8;
    const float4 q4_0 = *reinterpret_cast<const float4 *>(q_ptr + 0);
    const float4 q4_1 = *reinterpret_cast<const float4 *>(q_ptr + 4);
    const float q_r[8] = {
        q4_0.x * kKqScale, q4_0.y * kKqScale, q4_0.z * kKqScale, q4_0.w * kKqScale,
        q4_1.x * kKqScale, q4_1.y * kKqScale, q4_1.z * kKqScale, q4_1.w * kKqScale
    };

    float m_i = -1e38f;
    float l_i = 0.0f;
    float o_r[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const size_t kv_head_base = (size_t)hkv * ctx_len;
    const int grp32 = lane >> 2;

    for (int tk = sp * 8 + warp; tk <= pq; tk += SPLIT_K * 8) {
        const size_t slot = kv_head_base + tk;
        float dot = 0.0f;
        float vv[8];

        if constexpr (MODE == KV_MODE_Q8Q4 || MODE == KV_MODE_Q8Q8) {
            const float ks = __half2float(k_d[slot * 8 + grp32]);
            const int2 kp  = *reinterpret_cast<const int2 *>(k_q + slot * D + lane * 8);
            const uint32_t kp0 = (uint32_t)kp.x;
            const uint32_t kp1 = (uint32_t)kp.y;
            dot += q_r[0] * (float)(int8_t)(kp0 & 0xFFu);
            dot += q_r[1] * (float)(int8_t)((kp0 >> 8) & 0xFFu);
            dot += q_r[2] * (float)(int8_t)((kp0 >> 16) & 0xFFu);
            dot += q_r[3] * (float)(int8_t)((kp0 >> 24) & 0xFFu);
            dot += q_r[4] * (float)(int8_t)(kp1 & 0xFFu);
            dot += q_r[5] * (float)(int8_t)((kp1 >> 8) & 0xFFu);
            dot += q_r[6] * (float)(int8_t)((kp1 >> 16) & 0xFFu);
            dot += q_r[7] * (float)(int8_t)((kp1 >> 24) & 0xFFu);
            dot *= ks;

            const float vs = __half2float(v_d[slot * 8 + grp32]);
            if constexpr (MODE == KV_MODE_Q8Q8) {
                const int2 vp = *reinterpret_cast<const int2 *>(v_q8 + slot * D + lane * 8);
                const uint32_t vp0 = (uint32_t)vp.x;
                const uint32_t vp1 = (uint32_t)vp.y;
                vv[0] = (float)(int8_t)(vp0 & 0xFFu) * vs;
                vv[1] = (float)(int8_t)((vp0 >> 8) & 0xFFu) * vs;
                vv[2] = (float)(int8_t)((vp0 >> 16) & 0xFFu) * vs;
                vv[3] = (float)(int8_t)((vp0 >> 24) & 0xFFu) * vs;
                vv[4] = (float)(int8_t)(vp1 & 0xFFu) * vs;
                vv[5] = (float)(int8_t)((vp1 >> 8) & 0xFFu) * vs;
                vv[6] = (float)(int8_t)((vp1 >> 16) & 0xFFu) * vs;
                vv[7] = (float)(int8_t)((vp1 >> 24) & 0xFFu) * vs;
            } else {
                const uint32_t vp = v_q[slot * 32 + lane];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int qv = ((int32_t)(vp << (28 - 4 * j))) >> 28;
                    vv[j] = (float)qv * vs;
                }
            }
        } else {
            const __half2 * kh = reinterpret_cast<const __half2 *>(k_f16 + slot * D + lane * 8);
            const float2 kf0 = __half22float2(kh[0]);
            const float2 kf1 = __half22float2(kh[1]);
            const float2 kf2 = __half22float2(kh[2]);
            const float2 kf3 = __half22float2(kh[3]);
            dot = q_r[0] * kf0.x + q_r[1] * kf0.y + q_r[2] * kf1.x + q_r[3] * kf1.y
                + q_r[4] * kf2.x + q_r[5] * kf2.y + q_r[6] * kf3.x + q_r[7] * kf3.y;

            const __half2 * vh = reinterpret_cast<const __half2 *>(v_f16 + slot * D + lane * 8);
            const float2 vf0 = __half22float2(vh[0]);
            const float2 vf1 = __half22float2(vh[1]);
            const float2 vf2 = __half22float2(vh[2]);
            const float2 vf3 = __half22float2(vh[3]);
            vv[0] = vf0.x; vv[1] = vf0.y; vv[2] = vf1.x; vv[3] = vf1.y;
            vv[4] = vf2.x; vv[5] = vf2.y; vv[6] = vf3.x; vv[7] = vf3.y;
        }

        const float score = warp_reduce_sum<32>(dot);
        const float m_new = fmaxf(m_i, score);
        const float alpha = __expf(m_i - m_new);
        const float p     = __expf(score - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            o_r[j] = fmaf(p, vv[j], o_r[j] * alpha);
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][256];
    if (lane == 0) {
        s_m[warp] = m_i;
        s_l[warp] = l_i;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        s_o[warp][lane * 8 + j] = o_r[j];
    }
    lds_barrier();

    float m_max = -1e38f;
#pragma unroll
    for (int w = 0; w < 8; ++w) m_max = fmaxf(m_max, s_m[w]);

    float l_tot = 0.0f;
    float o_tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float sw = (s_l[w] > 0.0f) ? __expf(s_m[w] - m_max) : 0.0f;
        l_tot += s_l[w] * sw;
        o_tot += s_o[w][tid] * sw;
    }

    float * dst = splitk_buf + (((size_t)tq * n_heads + hq) * SPLIT_K + sp) * STRIDE;
    if (tid == 0) {
        dst[0] = m_max;
        dst[1] = l_tot;
    }
    dst[2 + tid] = o_tot;
}

__global__ __launch_bounds__(256)
void gqa_attn_decode_reduce_kernel(
        const float * __restrict__ splitk_buf,
        float * __restrict__ d_attn_out,
        const int n_heads) {
    constexpr int SPLIT_K = 4;
    constexpr int STRIDE  = 258;
    const int hq  = blockIdx.x;
    const int tq  = blockIdx.y;
    const int tid = threadIdx.x;

    const float * base = splitk_buf + ((size_t)tq * n_heads + hq) * SPLIT_K * STRIDE;
    float m_max = -1e38f;
#pragma unroll
    for (int sp = 0; sp < SPLIT_K; ++sp) {
        m_max = fmaxf(m_max, base[sp * STRIDE + 0]);
    }

    float l_tot = 0.0f;
    float o_tot = 0.0f;
#pragma unroll
    for (int sp = 0; sp < SPLIT_K; ++sp) {
        const float l_s = base[sp * STRIDE + 1];
        const float sw  = (l_s > 0.0f) ? __expf(base[sp * STRIDE + 0] - m_max) : 0.0f;
        l_tot += l_s * sw;
        o_tot += base[sp * STRIDE + 2 + tid] * sw;
    }
    d_attn_out[((size_t)tq * n_heads + hq) * 256 + tid] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
}

// =============================================================================
// 7. Tiled Flash-GQA Prefill (n > 1, BQ=32, BK=64, D=256, gfx1030 fdot2)
// =============================================================================
template <bool USE_Q8Q4>
__global__ __launch_bounds__(256, 2)
void gqa_flash_prefill_kernel(
        const float * __restrict__ d_q_rope,
        const int8_t * __restrict__ k_q,
        const __half * __restrict__ k_d,
        const uint32_t * __restrict__ v_q,
        const __half * __restrict__ v_d,
        const __half * __restrict__ k_f16,
        const __half * __restrict__ v_f16,
        float * __restrict__ d_attn_out,
        const int n,
        const int n_heads,
        const int n_kv_heads,
        const int ctx_len,
        const int pos_start) {
    constexpr int D  = 256;
    constexpr int BQ = 32;
    constexpr int BK = 64;
    constexpr float kKqScale = 0.0625f; // 1 / sqrt(256)

    const int t_base = blockIdx.x * BQ;
    const int hq     = blockIdx.y;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;

    const int kv_group = n_heads / n_kv_heads;
    const int hkv      = hq / kv_group;

    __shared__ f16x2_t lds_q[32][128]; // 16 KiB
    __shared__ union {
        f16x2_t k[64][64];             // 16 KiB
        struct {
            f16x2_t p[32][32];         // 4 KiB
            f16x2_t v[8][256];         // 8 KiB
        } pv;
    } lds_kv;

    // Load Q tile [32, 256] once into lds_q
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int q_row = warp * 4 + r;
        const int tq    = t_base + q_row;
        if (tq < n) {
            const float * qp = d_q_rope + ((size_t)tq * n_heads + hq) * D + lane * 8;
            const float4 q0  = *reinterpret_cast<const float4 *>(qp + 0);
            const float4 q1  = *reinterpret_cast<const float4 *>(qp + 4);
            lds_q[q_row][lane * 4 + 0] = pack_f16x2(q0.x, q0.y);
            lds_q[q_row][lane * 4 + 1] = pack_f16x2(q0.z, q0.w);
            lds_q[q_row][lane * 4 + 2] = pack_f16x2(q1.x, q1.y);
            lds_q[q_row][lane * 4 + 3] = pack_f16x2(q1.z, q1.w);
        } else {
            const f16x2_t z = pack_f16x2(0.0f, 0.0f);
            lds_q[q_row][lane * 4 + 0] = z;
            lds_q[q_row][lane * 4 + 1] = z;
            lds_q[q_row][lane * 4 + 2] = z;
            lds_q[q_row][lane * 4 + 3] = z;
        }
    }
    lds_barrier();

    float m_i[4] = {-1e38f, -1e38f, -1e38f, -1e38f};
    float l_i[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o[4][8];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int j = 0; j < 8; ++j) o[r][j] = 0.0f;

    const int t_last = min(t_base + BQ, n) - 1;
    const int kv_max = pos_start + t_last;
    const size_t kv_head_base = (size_t)hkv * ctx_len;

    const int tok      = tid >> 2; // 0..63
    const int g        = tid & 3;  // 0..3
    const int col_swiz = (tok & 32) | ((tok & 31) ^ (g << 3));

#pragma unroll 1
    for (int k0 = 0; k0 <= kv_max; k0 += BK) {
        // Phase 1: S = Q @ K^T across 2 D-halves
        float s[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        const int k_pos = k0 + tok;

        for (int d_half = 0; d_half < 2; ++d_half) {
            if (k_pos <= kv_max) {
                const size_t slot = kv_head_base + k_pos;
                if constexpr (USE_Q8Q4) {
                    const float ks = __half2float(k_d[slot * 8 + d_half * 4 + g]);
                    const int4 * kq_ptr = reinterpret_cast<const int4 *>(
                        k_q + slot * D + d_half * 128 + g * 32);
                    const int4 kq0 = kq_ptr[0];
                    const int4 kq1 = kq_ptr[1];
                    const uint32_t words[8] = {
                        (uint32_t)kq0.x, (uint32_t)kq0.y, (uint32_t)kq0.z, (uint32_t)kq0.w,
                        (uint32_t)kq1.x, (uint32_t)kq1.y, (uint32_t)kq1.z, (uint32_t)kq1.w
                    };
#pragma unroll
                    for (int wi = 0; wi < 8; ++wi) {
                        const uint32_t w = words[wi];
                        const float f0 = (float)(int8_t)(w & 0xFFu) * ks;
                        const float f1 = (float)(int8_t)((w >> 8) & 0xFFu) * ks;
                        const float f2 = (float)(int8_t)((w >> 16) & 0xFFu) * ks;
                        const float f3 = (float)(int8_t)((w >> 24) & 0xFFu) * ks;
                        lds_kv.k[g * 16 + wi * 2 + 0][col_swiz] = pack_f16x2(f0, f1);
                        lds_kv.k[g * 16 + wi * 2 + 1][col_swiz] = pack_f16x2(f2, f3);
                    }
                } else {
                    union { uint4 u[4]; __half2 h2[16]; } ku;
                    const uint4 * kp = reinterpret_cast<const uint4 *>(
                        k_f16 + slot * D + d_half * 128 + g * 32);
                    ku.u[0] = kp[0]; ku.u[1] = kp[1]; ku.u[2] = kp[2]; ku.u[3] = kp[3];
#pragma unroll
                    for (int p = 0; p < 16; ++p) {
                        lds_kv.k[g * 16 + p][col_swiz] = h2_to_f16x2(ku.h2[p]);
                    }
                }
            } else {
                const f16x2_t z = pack_f16x2(0.0f, 0.0f);
#pragma unroll
                for (int p = 0; p < 16; ++p) {
                    lds_kv.k[g * 16 + p][col_swiz] = z;
                }
            }
            lds_barrier();

#pragma unroll 4
            for (int dp = 0; dp < 64; ++dp) {
                const int g_rd = dp >> 4;
                const int c0   = lane ^ (g_rd << 3);
                const int c1   = 32 + c0;
                const f16x2_t kv0 = lds_kv.k[dp][c0];
                const f16x2_t kv1 = lds_kv.k[dp][c1];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const f16x2_t qv = lds_q[warp * 4 + r][d_half * 64 + dp];
                    s[r][0] = fdot2(qv, kv0, s[r][0]);
                    s[r][1] = fdot2(qv, kv1, s[r][1]);
                }
            }
            lds_barrier();
        }

        // Phase 2: Causal mask, online softmax, and stage P into lds_kv.pv.p
        const bool need_mask = (k0 + BK - 1 > pos_start + t_base);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int tq    = t_base + warp * 4 + r;
            const int q_pos = pos_start + tq;
            if (need_mask) {
                s[r][0] = (tq < n && (k0 + lane) <= q_pos) ? (s[r][0] * kKqScale) : -1e38f;
                s[r][1] = (tq < n && (k0 + 32 + lane) <= q_pos) ? (s[r][1] * kKqScale) : -1e38f;
            } else {
                s[r][0] *= kKqScale;
                s[r][1] *= kKqScale;
            }

            const float m_tile    = warp_reduce_max<32>(fmaxf(s[r][0], s[r][1]));
            const bool has_valid  = (m_tile > -1e30f);
            const float m_new     = has_valid ? fmaxf(m_i[r], m_tile) : m_i[r];
            const float alpha     = (has_valid && m_i[r] > -1e30f) ? __expf(m_i[r] - m_new) : 1.0f;
            const float p0        = (s[r][0] > -1e30f) ? __expf(s[r][0] - m_new) : 0.0f;
            const float p1        = (s[r][1] > -1e30f) ? __expf(s[r][1] - m_new) : 0.0f;
            const float l_add     = warp_reduce_sum<32>(p0 + p1);
            l_i[r] = l_i[r] * alpha + l_add;
            m_i[r] = m_new;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                o[r][j] *= alpha;
            }

            const float p0_nbr = __shfl_xor(p0, 1, 32);
            const float p1_nbr = __shfl_xor(p1, 1, 32);
            if ((lane & 1) == 0) {
                lds_kv.pv.p[warp * 4 + r][lane >> 1]        = pack_f16x2(p0, p0_nbr);
                lds_kv.pv.p[warp * 4 + r][16 + (lane >> 1)] = pack_f16x2(p1, p1_nbr);
            }
        }

        // Phase 3: O += P @ V in 4 sub-tiles of 16 KV tokens
        const int kp    = warp;
        const int grp32 = lane >> 2;
#pragma unroll 1
        for (int sub = 0; sub < 4; ++sub) {
            const int t0 = k0 + sub * 16 + 2 * kp;
            const int t1 = t0 + 1;
            if constexpr (USE_Q8Q4) {
                uint32_t vp0 = 0, vp1 = 0;
                float vs0 = 0.0f, vs1 = 0.0f;
                if (t0 <= kv_max) {
                    const size_t slot0 = kv_head_base + t0;
                    vp0 = v_q[slot0 * 32 + lane];
                    vs0 = __half2float(v_d[slot0 * 8 + grp32]);
                }
                if (t1 <= kv_max) {
                    const size_t slot1 = kv_head_base + t1;
                    vp1 = v_q[slot1 * 32 + lane];
                    vs1 = __half2float(v_d[slot1 * 8 + grp32]);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int qv0 = ((int32_t)(vp0 << (28 - 4 * j))) >> 28;
                    const int qv1 = ((int32_t)(vp1 << (28 - 4 * j))) >> 28;
                    lds_kv.pv.v[kp][(lane * 8) | (j ^ grp32)] = pack_f16x2((float)qv0 * vs0, (float)qv1 * vs1);
                }
            } else {
                union { uint4 u; __half h[8]; } vu0, vu1;
                vu0.u = make_uint4(0, 0, 0, 0);
                vu1.u = make_uint4(0, 0, 0, 0);
                if (t0 <= kv_max) {
                    const size_t slot0 = kv_head_base + t0;
                    vu0.u = *reinterpret_cast<const uint4 *>(v_f16 + slot0 * D + lane * 8);
                }
                if (t1 <= kv_max) {
                    const size_t slot1 = kv_head_base + t1;
                    vu1.u = *reinterpret_cast<const uint4 *>(v_f16 + slot1 * D + lane * 8);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    lds_kv.pv.v[kp][(lane * 8) | (j ^ grp32)] = h2_to_f16x2(__halves2half2(vu0.h[j], vu1.h[j]));
                }
            }
            lds_barrier();

#pragma unroll 2
            for (int kpi = 0; kpi < 8; ++kpi) {
                f16x2_t pv[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    pv[r] = lds_kv.pv.p[warp * 4 + r][sub * 8 + kpi];
                }
                f16x2_t vv[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    vv[j] = lds_kv.pv.v[kpi][j * 32 + (lane ^ j)];
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        o[r][j] = fdot2(pv[r], vv[j], o[r][j]);
                    }
                }
            }
            lds_barrier();
        }
    }

    // Epilogue: normalize & store d_attn_out
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int tq = t_base + warp * 4 + r;
        if (tq < n) {
            const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
            float * out_ptr = d_attn_out + ((size_t)tq * n_heads + hq) * D;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                out_ptr[j * 32 + lane] = o[r][j] * inv_l;
            }
        }
    }
}

// =============================================================================
// 7b. Tiled Flash-GQA Prefill for Q8Q8 with exact FP32 Phase-3 (P @ V)
//     Phase 1 (Q @ K^T) uses FP16 fdot2 (lossless); Phase 3 uses pure FP32 fmaf
//     (Study Q5A: eliminates +0.00512 prose_2k KLD leak at 105 VGPR, SCR=0).
// =============================================================================
__global__ __launch_bounds__(256, 2)
void gqa_flash_prefill_q8q8_fp32pv_kernel(
        const float * __restrict__ d_q_rope,
        const int8_t * __restrict__ k_q,
        const __half * __restrict__ k_d,
        const int8_t * __restrict__ v_q8,
        const __half * __restrict__ v_d,
        float * __restrict__ d_attn_out,
        const int n,
        const int n_heads,
        const int n_kv_heads,
        const int ctx_len,
        const int pos_start) {
    constexpr int D = 256, BQ = 32, BK = 64;
    constexpr float kKqScale = 0.0625f;

    const int t_base = blockIdx.x * BQ;
    const int hq     = blockIdx.y;
    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int hkv    = hq / (n_heads / n_kv_heads);

    __shared__ f16x2_t lds_q[32][128]; // 16 KiB
    __shared__ union {
        f16x2_t k[64][64];             // 16 KiB
        struct {
            float p[32][64];           //  8 KiB (exact FP32 softmax probabilities)
            float v[8][256];           //  8 KiB (exact FP32 dequantized V, 8 KV tok/sub-tile)
        } pv;
    } lds_kv;

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int q_row = warp * 4 + r;
        const int tq    = t_base + q_row;
        if (tq < n) {
            const float * qp = d_q_rope + ((size_t)tq * n_heads + hq) * D + lane * 8;
            const float4 q0  = *reinterpret_cast<const float4 *>(qp + 0);
            const float4 q1  = *reinterpret_cast<const float4 *>(qp + 4);
            lds_q[q_row][lane * 4 + 0] = pack_f16x2(q0.x, q0.y);
            lds_q[q_row][lane * 4 + 1] = pack_f16x2(q0.z, q0.w);
            lds_q[q_row][lane * 4 + 2] = pack_f16x2(q1.x, q1.y);
            lds_q[q_row][lane * 4 + 3] = pack_f16x2(q1.z, q1.w);
        } else {
            const f16x2_t z = pack_f16x2(0.0f, 0.0f);
            lds_q[q_row][lane * 4 + 0] = z; lds_q[q_row][lane * 4 + 1] = z;
            lds_q[q_row][lane * 4 + 2] = z; lds_q[q_row][lane * 4 + 3] = z;
        }
    }
    lds_barrier();

    float m_i[4] = {-1e38f, -1e38f, -1e38f, -1e38f};
    float l_i[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o[4][8];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int j = 0; j < 8; ++j) o[r][j] = 0.0f;

    const int t_last = min(t_base + BQ, n) - 1;
    const int kv_max = pos_start + t_last;
    const size_t kv_head_base = (size_t)hkv * ctx_len;

    const int tok      = tid >> 2;
    const int g        = tid & 3;
    const int col_swiz = (tok & 32) | ((tok & 31) ^ (g << 3));

#pragma unroll 1
    for (int k0 = 0; k0 <= kv_max; k0 += BK) {
        float s[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        const int k_pos = k0 + tok;
        for (int d_half = 0; d_half < 2; ++d_half) {
            if (k_pos <= kv_max) {
                const size_t slot = kv_head_base + k_pos;
                const float ks = __half2float(k_d[slot * 8 + d_half * 4 + g]);
                const int4 * kq_ptr = reinterpret_cast<const int4 *>(k_q + slot * D + d_half * 128 + g * 32);
                const int4 kq0 = kq_ptr[0], kq1 = kq_ptr[1];
                const uint32_t words[8] = {
                    (uint32_t)kq0.x, (uint32_t)kq0.y, (uint32_t)kq0.z, (uint32_t)kq0.w,
                    (uint32_t)kq1.x, (uint32_t)kq1.y, (uint32_t)kq1.z, (uint32_t)kq1.w
                };
#pragma unroll
                for (int wi = 0; wi < 8; ++wi) {
                    const uint32_t w = words[wi];
                    lds_kv.k[g * 16 + wi * 2 + 0][col_swiz] = pack_f16x2(
                        (float)(int8_t)(w & 0xFFu) * ks, (float)(int8_t)((w >> 8) & 0xFFu) * ks);
                    lds_kv.k[g * 16 + wi * 2 + 1][col_swiz] = pack_f16x2(
                        (float)(int8_t)((w >> 16) & 0xFFu) * ks, (float)(int8_t)((w >> 24) & 0xFFu) * ks);
                }
            } else {
                const f16x2_t z = pack_f16x2(0.0f, 0.0f);
#pragma unroll
                for (int p = 0; p < 16; ++p) lds_kv.k[g * 16 + p][col_swiz] = z;
            }
            lds_barrier();
#pragma unroll 4
            for (int dp = 0; dp < 64; ++dp) {
                const int g_rd = dp >> 4;
                const int c0   = lane ^ (g_rd << 3);
                const int c1   = 32 + c0;
                const f16x2_t kv0 = lds_kv.k[dp][c0];
                const f16x2_t kv1 = lds_kv.k[dp][c1];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const f16x2_t qv = lds_q[warp * 4 + r][d_half * 64 + dp];
                    s[r][0] = fdot2(qv, kv0, s[r][0]);
                    s[r][1] = fdot2(qv, kv1, s[r][1]);
                }
            }
            lds_barrier();
        }

        const bool need_mask = (k0 + BK - 1 > pos_start + t_base);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int tq    = t_base + warp * 4 + r;
            const int q_pos = pos_start + tq;
            if (need_mask) {
                s[r][0] = (tq < n && (k0 + lane) <= q_pos) ? (s[r][0] * kKqScale) : -1e38f;
                s[r][1] = (tq < n && (k0 + 32 + lane) <= q_pos) ? (s[r][1] * kKqScale) : -1e38f;
            } else {
                s[r][0] *= kKqScale;
                s[r][1] *= kKqScale;
            }
            const float m_tile   = warp_reduce_max<32>(fmaxf(s[r][0], s[r][1]));
            const bool has_valid = (m_tile > -1e30f);
            const float m_new    = has_valid ? fmaxf(m_i[r], m_tile) : m_i[r];
            const float alpha    = (has_valid && m_i[r] > -1e30f) ? __expf(m_i[r] - m_new) : 1.0f;
            const float p0       = (s[r][0] > -1e30f) ? __expf(s[r][0] - m_new) : 0.0f;
            const float p1       = (s[r][1] > -1e30f) ? __expf(s[r][1] - m_new) : 0.0f;
            const float l_add    = warp_reduce_sum<32>(p0 + p1);
            l_i[r] = l_i[r] * alpha + l_add;
            m_i[r] = m_new;
#pragma unroll
            for (int j = 0; j < 8; ++j) o[r][j] *= alpha;

            lds_kv.pv.p[warp * 4 + r][lane]      = p0;
            lds_kv.pv.p[warp * 4 + r][32 + lane] = p1;
        }

        const int grp32 = lane >> 2;
#pragma unroll 1
        for (int sub = 0; sub < 8; ++sub) {
            const int tv = k0 + sub * 8 + warp;
            int2 vp = make_int2(0, 0);
            float vs = 0.0f;
            if (tv <= kv_max) {
                const size_t slot = kv_head_base + tv;
                vp = *reinterpret_cast<const int2 *>(v_q8 + slot * D + lane * 8);
                vs = __half2float(v_d[slot * 8 + grp32]);
            }
            const uint32_t a0 = (uint32_t)vp.x, a1 = (uint32_t)vp.y;
            const int q0[8] = {
                (int8_t)(a0 & 0xFFu), (int8_t)((a0 >> 8) & 0xFFu), (int8_t)((a0 >> 16) & 0xFFu), (int8_t)((a0 >> 24) & 0xFFu),
                (int8_t)(a1 & 0xFFu), (int8_t)((a1 >> 8) & 0xFFu), (int8_t)((a1 >> 16) & 0xFFu), (int8_t)((a1 >> 24) & 0xFFu)
            };
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                lds_kv.pv.v[warp][lane * 8 + j] = (float)q0[j] * vs;
            }
            lds_barrier();

#pragma unroll 2
            for (int ki = 0; ki < 8; ++ki) {
                const float p0 = lds_kv.pv.p[warp * 4 + 0][sub * 8 + ki];
                const float p1 = lds_kv.pv.p[warp * 4 + 1][sub * 8 + ki];
                const float p2 = lds_kv.pv.p[warp * 4 + 2][sub * 8 + ki];
                const float p3 = lds_kv.pv.p[warp * 4 + 3][sub * 8 + ki];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float vv = lds_kv.pv.v[ki][j * 32 + lane];
                    o[0][j] = fmaf(p0, vv, o[0][j]);
                    o[1][j] = fmaf(p1, vv, o[1][j]);
                    o[2][j] = fmaf(p2, vv, o[2][j]);
                    o[3][j] = fmaf(p3, vv, o[3][j]);
                }
            }
            lds_barrier();
        }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int tq = t_base + warp * 4 + r;
        if (tq < n) {
            const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
            float * out_ptr = d_attn_out + ((size_t)tq * n_heads + hq) * D;
#pragma unroll
            for (int j = 0; j < 8; ++j) out_ptr[j * 32 + lane] = o[r][j] * inv_l;
        }
    }
}

namespace {

inline size_t align_up_256(size_t v) noexcept {
    return (v + 255u) & ~size_t(255u);
}

struct GdnChunkedLayout {
    size_t q_off;
    size_t k_off;
    size_t t_off;
    size_t p_off;
    size_t g_off;
    size_t b_off;
    size_t total;
};

inline GdnChunkedLayout compute_gdn_chunked_layout(int n, int n_k_heads, int n_v_heads, int head_dim) noexcept {
    constexpr int C = 32;
    const int n_chunks = (n + C - 1) / C;
    const size_t qk_bytes = align_up_256(static_cast<size_t>(n_k_heads) * n * head_dim * sizeof(float));
    const size_t tp_bytes = align_up_256(static_cast<size_t>(n_chunks) * n_v_heads * C * C * sizeof(float));
    const size_t gb_bytes = align_up_256(static_cast<size_t>(n_chunks) * n_v_heads * C * sizeof(float));

    GdnChunkedLayout l{};
    l.q_off = 0;
    l.k_off = l.q_off + qk_bytes;
    l.t_off = l.k_off + qk_bytes;
    l.p_off = l.t_off + tp_bytes;
    l.g_off = l.p_off + tp_bytes;
    l.b_off = l.g_off + gb_bytes;
    l.total = l.b_off + gb_bytes;
    return l;
}

} // namespace

size_t goss_gdn_chunked_scratch_bytes(int max_n, int n_k_heads, int n_v_heads, int head_dim) {
    if (max_n <= 0) return 0;
    return compute_gdn_chunked_layout(max_n, n_k_heads, n_v_heads, head_dim).total;
}

GossGdnTapeLayout goss_gdn_tape_layout(
        int max_n, int n_k_heads, int n_v_heads, int head_dim, int conv_dim) {
    GossGdnTapeLayout l{};
    if (max_n <= 0) return l;
    const size_t conv_in_bytes = align_up_256(static_cast<size_t>(max_n) * conv_dim * sizeof(float));
    const size_t k_norm_bytes  = align_up_256(static_cast<size_t>(max_n) * n_k_heads * head_dim * sizeof(float));
    const size_t v_bytes       = align_up_256(static_cast<size_t>(max_n) * n_v_heads * head_dim * sizeof(float));
    const size_t scalar_bytes  = align_up_256(static_cast<size_t>(max_n) * n_v_heads * sizeof(float));

    l.conv_in_off = 0;
    l.k_norm_off  = l.conv_in_off + conv_in_bytes;
    l.v_off       = l.k_norm_off  + k_norm_bytes;
    l.beta_off    = l.v_off       + v_bytes;
    l.g_off       = l.beta_off    + scalar_bytes;
    l.layer_bytes = l.g_off       + scalar_bytes;
    return l;
}

// =============================================================================
// Host Launchers
// =============================================================================
void goss_launch_gdn_conv1d_silu(
        const float * qkvz, const float * conv_w, float * conv_state, float * conv_out,
        int n, int conv_dim, int qkvz_stride, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(gdn_conv1d_silu_f32_kernel, dim3((conv_dim + 127) / 128), dim3(128), 0, stream,
                       qkvz, conv_w, conv_state, conv_out, n, conv_dim, qkvz_stride);
}

void goss_launch_gdn_conv1d_silu_readonly(
        const float * qkvz, const float * conv_w, const float * conv_state,
        float * conv_out, float * tape_conv_in,
        int n, int conv_dim, int qkvz_stride, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(gdn_conv1d_silu_readonly_f32_kernel, dim3((conv_dim + 127) / 128), dim3(128), 0, stream,
                       qkvz, conv_w, conv_state, conv_out, tape_conv_in, n, conv_dim, qkvz_stride);
}

void goss_launch_gdn_recurrent(
        const float * conv_out, const float * ba, const float * ssm_dt_bias, const float * ssm_a,
        float * state, float * gdn_out,
        int n, int n_k_heads, int n_v_heads, int head_dim, int conv_dim, hipStream_t stream,
        void * d_chunk_scratch) {
    if (n <= 0) return;
    if (n >= 8 && d_chunk_scratch != nullptr && head_dim == 128) {
        const auto lay = compute_gdn_chunked_layout(n, n_k_heads, n_v_heads, head_dim);
        uint8_t * base = static_cast<uint8_t *>(d_chunk_scratch);
        float * d_q_norm = reinterpret_cast<float *>(base + lay.q_off);
        float * d_k_norm = reinterpret_cast<float *>(base + lay.k_off);
        float * d_T      = reinterpret_cast<float *>(base + lay.t_off);
        float * d_P      = reinterpret_cast<float *>(base + lay.p_off);
        float * d_Gamma  = reinterpret_cast<float *>(base + lay.g_off);
        float * d_Beta   = reinterpret_cast<float *>(base + lay.b_off);

        const int n_chunks = (n + 31) / 32;
        hipLaunchKernelGGL(gdn_prep_qk_norm_f32_kernel, dim3(n, n_k_heads), dim3(128), 0, stream,
                           conv_out, d_q_norm, d_k_norm, n, n_k_heads, conv_dim);
        hipLaunchKernelGGL(gdn_chunked_prep_tp_f32_kernel, dim3(n_chunks, n_v_heads), dim3(256), 0, stream,
                           d_q_norm, d_k_norm, ba, ssm_dt_bias, ssm_a,
                           d_T, d_P, d_Gamma, d_Beta, n, n_k_heads, n_v_heads);
        hipLaunchKernelGGL(gdn_chunked_state_f32_kernel, dim3(n_v_heads, 4), dim3(256), 0, stream,
                           d_q_norm, d_k_norm, conv_out, d_T, d_P, d_Gamma, d_Beta,
                           state, gdn_out, n, n_k_heads, n_v_heads, conv_dim);
        return;
    }
    (void)head_dim;
    // 128 cols split across 8 grid.z blocks (16 cols/WG = 4 warps * 4 cols/warp)
    const dim3 grid(n_v_heads, 1, 8);
    const dim3 block(32, 4);
    hipLaunchKernelGGL(gdn_recurrent_f32_kernel, grid, block, 0, stream,
                       conv_out, ba, ssm_dt_bias, ssm_a, state, gdn_out,
                       n, n_k_heads, n_v_heads, conv_dim);
}

void goss_launch_gdn_verify_readonly(
        const float * conv_out, const float * ba, const float * ssm_dt_bias, const float * ssm_a,
        const float * state, float * gdn_out,
        float * tape_k_norm, float * tape_v, float * tape_beta, float * tape_g,
        int n, int n_k_heads, int n_v_heads, int head_dim, int conv_dim, hipStream_t stream) {
    if (n <= 0) return;
    (void)head_dim;
    const dim3 grid(n_v_heads, 1, 8);
    const dim3 block(32, 4);
    hipLaunchKernelGGL(gdn_verify_readonly_f32_kernel, grid, block, 0, stream,
                       conv_out, ba, ssm_dt_bias, ssm_a, state, gdn_out,
                       tape_k_norm, tape_v, tape_beta, tape_g,
                       n, n_k_heads, n_v_heads, conv_dim);
}

void goss_launch_gdn_commit_tape_all(
        void * d_gdn_arena, size_t gdn_layer_stride, size_t gdn_conv_bytes,
        const void * d_tape_arena, const GossGdnTapeLayout & tape_layout,
        int n_gdn_layers, int k_accept, int n_k_heads, int n_v_heads,
        int head_dim, int conv_dim, hipStream_t stream) {
    if (k_accept <= 0 || n_gdn_layers <= 0) return;
    (void)head_dim;
    uint8_t * gdn_ptr = static_cast<uint8_t *>(d_gdn_arena);
    const uint8_t * tape_ptr = static_cast<const uint8_t *>(d_tape_arena);

    hipLaunchKernelGGL(gdn_conv1d_commit_all_f32_kernel,
                       dim3((conv_dim + 127) / 128, n_gdn_layers), dim3(128), 0, stream,
                       gdn_ptr, gdn_layer_stride, tape_ptr, tape_layout.layer_bytes,
                       tape_layout.conv_in_off, k_accept, conv_dim);

    hipLaunchKernelGGL(gdn_s_commit_all_f32_kernel,
                       dim3(n_v_heads, n_gdn_layers, 8), dim3(32, 4), 0, stream,
                       gdn_ptr, gdn_layer_stride, gdn_conv_bytes,
                       tape_ptr, tape_layout.layer_bytes,
                       tape_layout.k_norm_off, tape_layout.v_off,
                       tape_layout.beta_off, tape_layout.g_off,
                       k_accept, n_k_heads, n_v_heads);
}

void goss_launch_gqa_q_norm_rope(
        const float * d_qg, const float * q_norm_w, float * d_q_rope,
        int n, int n_heads, int head_dim, int pos_start, hipStream_t stream,
        const int32_t * d_pos) {
    if (n <= 0) return;
    if (d_pos != nullptr) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(gqa_q_norm_rope_f32_kernel<true>),
                           dim3(n, n_heads), dim3(256), 0, stream,
                           d_qg, q_norm_w, d_q_rope, n_heads, head_dim, pos_start, d_pos);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(gqa_q_norm_rope_f32_kernel<false>),
                           dim3(n, n_heads), dim3(256), 0, stream,
                           d_qg, q_norm_w, d_q_rope, n_heads, head_dim, pos_start, nullptr);
    }
}

void goss_launch_gqa_kv_norm_rope_store(
        GossKvType kv_type,
        const float * d_k_proj, const float * d_v_proj, const float * k_norm_w,
        const GossKvLayerPtrs & kv,
        int n, int n_kv_heads, int head_dim, int ctx_len, int pos_start, hipStream_t stream,
        const int32_t * d_pos) {
    if (n <= 0) return;
    const bool use_dpos = (d_pos != nullptr);
    if (kv_type == GossKvType::Q8Q4) {
        if (use_dpos) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gqa_kv_norm_rope_store_kernel<KV_MODE_Q8Q4, true>),
                               dim3(n, n_kv_heads), dim3(256), 0, stream,
                               d_k_proj, d_v_proj, k_norm_w,
                               kv.k_q, kv.k_d, kv.v_q, kv.v_q8, kv.v_d, kv.k_f16, kv.v_f16,
                               n_kv_heads, head_dim, ctx_len, pos_start, d_pos);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gqa_kv_norm_rope_store_kernel<KV_MODE_Q8Q4, false>),
                               dim3(n, n_kv_heads), dim3(256), 0, stream,
                               d_k_proj, d_v_proj, k_norm_w,
                               kv.k_q, kv.k_d, kv.v_q, kv.v_q8, kv.v_d, kv.k_f16, kv.v_f16,
                               n_kv_heads, head_dim, ctx_len, pos_start, nullptr);
        }
    } else if (kv_type == GossKvType::Q8Q8) {
        if (use_dpos) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gqa_kv_norm_rope_store_kernel<KV_MODE_Q8Q8, true>),
                               dim3(n, n_kv_heads), dim3(256), 0, stream,
                               d_k_proj, d_v_proj, k_norm_w,
                               kv.k_q, kv.k_d, kv.v_q, kv.v_q8, kv.v_d, kv.k_f16, kv.v_f16,
                               n_kv_heads, head_dim, ctx_len, pos_start, d_pos);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gqa_kv_norm_rope_store_kernel<KV_MODE_Q8Q8, false>),
                               dim3(n, n_kv_heads), dim3(256), 0, stream,
                               d_k_proj, d_v_proj, k_norm_w,
                               kv.k_q, kv.k_d, kv.v_q, kv.v_q8, kv.v_d, kv.k_f16, kv.v_f16,
                               n_kv_heads, head_dim, ctx_len, pos_start, nullptr);
        }
    } else {
        if (use_dpos) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gqa_kv_norm_rope_store_kernel<KV_MODE_F16, true>),
                               dim3(n, n_kv_heads), dim3(256), 0, stream,
                               d_k_proj, d_v_proj, k_norm_w,
                               kv.k_q, kv.k_d, kv.v_q, kv.v_q8, kv.v_d, kv.k_f16, kv.v_f16,
                               n_kv_heads, head_dim, ctx_len, pos_start, d_pos);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gqa_kv_norm_rope_store_kernel<KV_MODE_F16, false>),
                               dim3(n, n_kv_heads), dim3(256), 0, stream,
                               d_k_proj, d_v_proj, k_norm_w,
                               kv.k_q, kv.k_d, kv.v_q, kv.v_q8, kv.v_d, kv.k_f16, kv.v_f16,
                               n_kv_heads, head_dim, ctx_len, pos_start, nullptr);
        }
    }
}

void goss_launch_gqa_attn(
        GossKvType kv_type,
        const float * d_q_rope,
        const GossKvLayerPtrs & kv,
        float * d_attn_out,
        float * d_splitk_buf,
        int n, int n_heads, int n_kv_heads, int head_dim, int ctx_len, int pos_start, hipStream_t stream,
        const int32_t * d_pos) {
    if (n <= 0) return;
    (void)head_dim;
    if (n <= 8 && d_splitk_buf != nullptr && (d_pos != nullptr || pos_start >= 256)) {
        const bool use_dpos = (d_pos != nullptr);
        if (kv_type == GossKvType::Q8Q4) {
            if (use_dpos) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(gqa_attn_decode_splitk_kernel<KV_MODE_Q8Q4, true>),
                                   dim3(4, n_heads, n), dim3(256), 0, stream,
                                   d_q_rope, kv.k_q, kv.k_d, kv.v_q, kv.v_q8, kv.v_d, kv.k_f16, kv.v_f16,
                                   d_splitk_buf, n_heads, n_kv_heads, ctx_len, pos_start, d_pos);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(gqa_attn_decode_splitk_kernel<KV_MODE_Q8Q4, false>),
                                   dim3(4, n_heads, n), dim3(256), 0, stream,
                                   d_q_rope, kv.k_q, kv.k_d, kv.v_q, kv.v_q8, kv.v_d, kv.k_f16, kv.v_f16,
                                   d_splitk_buf, n_heads, n_kv_heads, ctx_len, pos_start, nullptr);
            }
        } else if (kv_type == GossKvType::Q8Q8) {
            if (use_dpos) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(gqa_attn_decode_splitk_kernel<KV_MODE_Q8Q8, true>),
                                   dim3(4, n_heads, n), dim3(256), 0, stream,
                                   d_q_rope, kv.k_q, kv.k_d, kv.v_q, kv.v_q8, kv.v_d, kv.k_f16, kv.v_f16,
                                   d_splitk_buf, n_heads, n_kv_heads, ctx_len, pos_start, d_pos);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(gqa_attn_decode_splitk_kernel<KV_MODE_Q8Q8, false>),
                                   dim3(4, n_heads, n), dim3(256), 0, stream,
                                   d_q_rope, kv.k_q, kv.k_d, kv.v_q, kv.v_q8, kv.v_d, kv.k_f16, kv.v_f16,
                                   d_splitk_buf, n_heads, n_kv_heads, ctx_len, pos_start, nullptr);
            }
        } else {
            if (use_dpos) {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(gqa_attn_decode_splitk_kernel<KV_MODE_F16, true>),
                                   dim3(4, n_heads, n), dim3(256), 0, stream,
                                   d_q_rope, kv.k_q, kv.k_d, kv.v_q, kv.v_q8, kv.v_d, kv.k_f16, kv.v_f16,
                                   d_splitk_buf, n_heads, n_kv_heads, ctx_len, pos_start, d_pos);
            } else {
                hipLaunchKernelGGL(HIP_KERNEL_NAME(gqa_attn_decode_splitk_kernel<KV_MODE_F16, false>),
                                   dim3(4, n_heads, n), dim3(256), 0, stream,
                                   d_q_rope, kv.k_q, kv.k_d, kv.v_q, kv.v_q8, kv.v_d, kv.k_f16, kv.v_f16,
                                   d_splitk_buf, n_heads, n_kv_heads, ctx_len, pos_start, nullptr);
            }
        }
        hipLaunchKernelGGL(gqa_attn_decode_reduce_kernel, dim3(n_heads, n), dim3(256), 0, stream,
                           d_splitk_buf, d_attn_out, n_heads);
        return;
    }

    if (n > 8) {
        const dim3 grid((n + 31) / 32, n_heads);
        if (kv_type == GossKvType::Q8Q8) {
            hipLaunchKernelGGL(gqa_flash_prefill_q8q8_fp32pv_kernel,
                               grid, dim3(256), 0, stream,
                               d_q_rope, kv.k_q, kv.k_d, kv.v_q8, kv.v_d,
                               d_attn_out, n, n_heads, n_kv_heads, ctx_len, pos_start);
        } else if (kv_type == GossKvType::Q8Q4) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gqa_flash_prefill_kernel<true>),
                               grid, dim3(256), 0, stream,
                               d_q_rope, kv.k_q, kv.k_d, kv.v_q, kv.v_d, kv.k_f16, kv.v_f16,
                               d_attn_out, n, n_heads, n_kv_heads, ctx_len, pos_start);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gqa_flash_prefill_kernel<false>),
                               grid, dim3(256), 0, stream,
                               d_q_rope, kv.k_q, kv.k_d, kv.v_q, kv.v_d, kv.k_f16, kv.v_f16,
                               d_attn_out, n, n_heads, n_kv_heads, ctx_len, pos_start);
        }
        return;
    }

    const bool use_dpos = (d_pos != nullptr);
    if (kv_type == GossKvType::Q8Q4) {
        if (use_dpos) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gqa_attn_causal_kernel<KV_MODE_Q8Q4, true>),
                               dim3(n, n_heads), dim3(256), 0, stream,
                               d_q_rope, kv.k_q, kv.k_d, kv.v_q, kv.v_q8, kv.v_d, kv.k_f16, kv.v_f16,
                               d_attn_out, n_heads, n_kv_heads, ctx_len, pos_start, d_pos);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gqa_attn_causal_kernel<KV_MODE_Q8Q4, false>),
                               dim3(n, n_heads), dim3(256), 0, stream,
                               d_q_rope, kv.k_q, kv.k_d, kv.v_q, kv.v_q8, kv.v_d, kv.k_f16, kv.v_f16,
                               d_attn_out, n_heads, n_kv_heads, ctx_len, pos_start, nullptr);
        }
    } else if (kv_type == GossKvType::Q8Q8) {
        if (use_dpos) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gqa_attn_causal_kernel<KV_MODE_Q8Q8, true>),
                               dim3(n, n_heads), dim3(256), 0, stream,
                               d_q_rope, kv.k_q, kv.k_d, kv.v_q, kv.v_q8, kv.v_d, kv.k_f16, kv.v_f16,
                               d_attn_out, n_heads, n_kv_heads, ctx_len, pos_start, d_pos);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gqa_attn_causal_kernel<KV_MODE_Q8Q8, false>),
                               dim3(n, n_heads), dim3(256), 0, stream,
                               d_q_rope, kv.k_q, kv.k_d, kv.v_q, kv.v_q8, kv.v_d, kv.k_f16, kv.v_f16,
                               d_attn_out, n_heads, n_kv_heads, ctx_len, pos_start, nullptr);
        }
    } else {
        if (use_dpos) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gqa_attn_causal_kernel<KV_MODE_F16, true>),
                               dim3(n, n_heads), dim3(256), 0, stream,
                               d_q_rope, kv.k_q, kv.k_d, kv.v_q, kv.v_q8, kv.v_d, kv.k_f16, kv.v_f16,
                               d_attn_out, n_heads, n_kv_heads, ctx_len, pos_start, d_pos);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(gqa_attn_causal_kernel<KV_MODE_F16, false>),
                               dim3(n, n_heads), dim3(256), 0, stream,
                               d_q_rope, kv.k_q, kv.k_d, kv.v_q, kv.v_q8, kv.v_d, kv.k_f16, kv.v_f16,
                               d_attn_out, n_heads, n_kv_heads, ctx_len, pos_start, nullptr);
        }
    }
}

} // namespace goss
