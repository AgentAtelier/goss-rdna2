#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace goss {

static __device__ __forceinline__ int sdot8(int a, int b, int c) {
    return __builtin_amdgcn_sdot8(a, b, c, false);
}

static __device__ __forceinline__ int sdot4(int a, int b, int c) {
    return __builtin_amdgcn_sdot4(a, b, c, false);
}

static __device__ __forceinline__ void lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

static __device__ __forceinline__ void swizzle_tile(int & bm_idx, int & bn_idx, int grid_m, int grid_n) {
    constexpr int GROUP_M = 8;
    const int linear = blockIdx.y * grid_m + blockIdx.x;
    const int group_size = GROUP_M * grid_n;
    const int group_id = linear / group_size;
    const int first_m = group_id * GROUP_M;
    const int cur_gm = min(grid_m - first_m, GROUP_M);
    const int rem = linear - group_id * group_size;
    bm_idx = first_m + (rem % cur_gm);
    bn_idx = rem / cur_gm;
}

static __device__ __forceinline__ float goss_sign_dev(uint32_t k, uint32_t h_seed) {
    uint32_t h = (k ^ h_seed) * 2654435761u;
    h ^= h >> 16;
    h *= 2246822519u;
    return (h & 1u) ? -1.0f : 1.0f;
}

static __device__ __forceinline__ void pack8_a8_split(const float vf[8], float inv, int32_t & out_hi, int32_t & out_lo) {
    uint32_t ph = 0, pl = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int a  = max(-119, min(119, __float2int_rn(vf[j] * inv)));
        const int ah = (a + 8) >> 4;
        const int al = a - (ah << 4);
        ph |= ((uint32_t)(ah & 0xF)) << (4 * j);
        pl |= ((uint32_t)(al & 0xF)) << (4 * j);
    }
    out_hi = (int32_t)ph;
    out_lo = (int32_t)pl;
}

static __device__ __forceinline__ int32_t pack4_i8(float f0, float f1, float f2, float f3, float inv) {
    const int q0 = max(-127, min(127, __float2int_rn(f0 * inv)));
    const int q1 = max(-127, min(127, __float2int_rn(f1 * inv)));
    const int q2 = max(-127, min(127, __float2int_rn(f2 * inv)));
    const int q3 = max(-127, min(127, __float2int_rn(f3 * inv)));
    const uint32_t p = (uint32_t)(q0 & 0xFF)
                     | ((uint32_t)(q1 & 0xFF) << 8)
                     | ((uint32_t)(q2 & 0xFF) << 16)
                     | ((uint32_t)(q3 & 0xFF) << 24);
    return (int32_t)p;
}

static __device__ __forceinline__ void fwht4_reg(float & v0, float & v1, float & v2, float & v3) {
    const float a0 = v0 + v1, a1 = v0 - v1;
    const float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;
}

static __device__ __forceinline__ void fwht128_wave(float & v0, float & v1, float & v2, float & v3, int lane) {
    fwht4_reg(v0, v1, v2, v3);
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const float o0 = __shfl_xor(v0, s, 32);
        const float o1 = __shfl_xor(v1, s, 32);
        const float o2 = __shfl_xor(v2, s, 32);
        const float o3 = __shfl_xor(v3, s, 32);
        const bool hi = (lane & s) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
        v2 = hi ? (o2 - v2) : (v2 + o2);
        v3 = hi ? (o3 - v3) : (v3 + o3);
    }
}

template <int WIDTH = 32>
static __device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = WIDTH >> 1; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, WIDTH);
    }
    return v;
}

template <int WIDTH = 32>
static __device__ __forceinline__ float warp_reduce_max(float v) {
#pragma unroll
    for (int off = WIDTH >> 1; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor(v, off, WIDTH));
    }
    return v;
}

static __device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

static __device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));

static __device__ __forceinline__ float fdot2(f16x2_t a, f16x2_t b, float c) {
    return __builtin_amdgcn_fdot2(a, b, c, false);
}

static __device__ __forceinline__ f16x2_t h2_to_f16x2(__half2 h) {
    union { __half2 h2; f16x2_t v2; } u;
    u.h2 = h;
    return u.v2;
}

static __device__ __forceinline__ f16x2_t pack_f16x2(float a, float b) {
    return h2_to_f16x2(__float22half2_rn(make_float2(a, b)));
}

} // namespace goss
