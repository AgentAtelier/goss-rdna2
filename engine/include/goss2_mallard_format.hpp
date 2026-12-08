// SPDX-License-Identifier: MIT
#pragma once

// =============================================================================
// goss2_mallard_format.hpp — G2ML v1 Container & Byte-Exact Mallard Math
//
// Implements the Goss2 Mallard (.g2ml) binary format specification for:
//   - G2ML v1 binary weight container (16 converted GQA layers: MLA + Indexer)
//   - q4_1 group-32 cache pack/unpack (20 B/block, IEEE round-half-even)
//   - OCP FP8 E4M3FN + fp16 scale cache pack/unpack (130 B/row, never 0x7F/0xFF)
//   - Deterministic lowest-index tie-break Top-K selection
// =============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace goss2 {

inline constexpr uint32_t kG2mlMagic   = 0x4C4D3247u; // 'G2ML'
inline constexpr uint32_t kG2mlVersion = 1u;

inline constexpr uint32_t kMallardMaxGqaLayers = 16u;
inline constexpr uint32_t kMallardQ4Group      = 32u;
inline constexpr uint32_t kMallardQ4BlockBytes = 20u;
inline constexpr uint32_t kMallardIdxRecBytes  = 130u; // 128 FP8 + 2B fp16 scale
inline constexpr float    kMallardE4m3Max      = 448.0f;

enum G2mlFlags : uint32_t {
    kG2mlFlagNone         = 0u,
    kG2mlFlagH1024Rotated = 1u << 0, // kv_a, k_rope, idx_q, idx_k, k_scale right-folded w/ H_1024
    kG2mlFlagKbTransposed = 1u << 1, // k_b stored [4, r, 192] FP16 (contiguous 192 for absorb_q)
    kG2mlFlagHasKScale    = 1u << 2, // k_scale_proj weights present in .g2ml
    kG2mlFlagIdxInt8      = 1u << 3, // Indexer keys & scores quantized to symmetric INT8 (sdot4)
    kG2mlFlagBlockTopk    = 1u << 4, // Prefill shares top-K KV indices across 8-token query blocks
};

enum G2mlTensorRole : uint32_t {
    kG2mlRoleKvA    = 0u, // [r, d_model]        W8_ROW or W4_G256 (H1024)
    kG2mlRoleKB     = 1u, // [G*r, nope_dim]     F16 ([G, r, 192] contiguous)
    kG2mlRoleVB     = 2u, // [G*head_dim, r]     F16 ([G, 256, r] contiguous)
    kG2mlRoleKRope  = 3u, // [G*rope_dim, d_model] W8_ROW or W4_G256 (H1024)
    kG2mlRoleIdxQ   = 4u, // [H_I*d_I, d_model]  W8_ROW or W4_G256 (H1024)
    kG2mlRoleIdxK   = 5u, // [d_I, d_model]      W8_ROW or W4_G256 (H1024)
    kG2mlRoleKScale = 6u, // [G*head_dim, d_model] W8_ROW or W4_G256 (H1024), optional
};

enum G2mlTensorKind : uint32_t {
    kG2mlKindW4G256 = 1u,
    kG2mlKindW8Row  = 2u,
    kG2mlKindF16    = 3u,
    kG2mlKindF32    = 4u,
};

struct G2mlHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t flags;
    uint32_t n_gqa_layers;      // 16
    uint32_t d_model;           // 5120
    uint32_t n_heads;           // 24
    uint32_t n_kv_heads;        // 4
    uint32_t head_dim;          // 256
    uint32_t rope_dim;          // 64
    uint32_t nope_dim;          // 192
    uint32_t index_n_heads;     // 4
    uint32_t index_head_dim;    // 128
    uint32_t index_rope_dim;    // 64
    uint32_t index_topk;        // 4096
    uint32_t h_seed;            // 0
    float    index_head_weight; // 0.25f
    float    rope_theta;        // 1e7f
    float    rms_norm_eps;      // 1e-6f
    uint32_t mla_kv_ranks[kMallardMaxGqaLayers];
    uint32_t gqa_layer_ids[kMallardMaxGqaLayers];
    uint32_t tensor_count;
    uint32_t dir_offset;
    uint64_t payload_offset;
    uint64_t file_bytes;
    uint8_t  dir_sha256[32];
    uint8_t  pad[256];
};
static_assert(sizeof(G2mlHeader) == 512u, "G2mlHeader must be exactly 512 bytes");

struct G2mlDirEntry {
    uint32_t layer_idx;    // 0..15 (index into mla_kv_ranks / gqa_layer_ids)
    uint32_t role;         // G2mlTensorRole
    uint32_t kind;         // G2mlTensorKind
    uint32_t flags;
    uint32_t rows;
    uint32_t cols;
    uint64_t data_offset;  // absolute file offset
    uint64_t data_bytes;
    uint64_t scale_offset; // absolute file offset (0 if none)
    uint64_t scale_bytes;
    uint64_t reserved;
};
static_assert(sizeof(G2mlDirEntry) == 64u, "G2mlDirEntry must be exactly 64 bytes");

inline constexpr uint64_t mallard_mla_record_bytes(uint32_t r, uint32_t g = 4u, uint32_t rot = 64u) noexcept {
    return uint64_t(r / kMallardQ4Group) * kMallardQ4BlockBytes
         + uint64_t((g * rot) / kMallardQ4Group) * kMallardQ4BlockBytes
         + 4ull * uint64_t(g);
}

inline constexpr uint64_t mallard_kv_bytes_per_token(const uint32_t (&ranks)[kMallardMaxGqaLayers],
                                                     uint32_t n_gqa = kMallardMaxGqaLayers,
                                                     uint32_t g = 4u,
                                                     uint32_t rot = 64u,
                                                     uint32_t d_i = 128u) noexcept {
    uint64_t total = 0ull;
    for (uint32_t i = 0u; i < n_gqa && i < kMallardMaxGqaLayers; ++i) {
        total += mallard_mla_record_bytes(ranks[i], g, rot) + uint64_t(d_i + 2u);
    }
    return total;
}

inline bool validate_g2ml_header(const G2mlHeader & h) noexcept {
    if (h.magic != kG2mlMagic || h.version != kG2mlVersion) return false;
    if (h.n_gqa_layers == 0u || h.n_gqa_layers > kMallardMaxGqaLayers) return false;
    if (h.d_model == 0u || (h.d_model % 256u) != 0u) return false;
    if (h.n_heads == 0u || h.n_kv_heads == 0u || (h.n_heads % h.n_kv_heads) != 0u) return false;
    if (h.head_dim != 256u || h.rope_dim != 64u || h.nope_dim != 192u) return false;
    if (h.index_n_heads != 4u || h.index_head_dim != 128u || h.index_rope_dim != 64u) return false;
    if (h.index_topk == 0u) return false;
    for (uint32_t i = 0u; i < h.n_gqa_layers; ++i) {
        const uint32_t r = h.mla_kv_ranks[i];
        if (r == 0u || (r % kMallardQ4Group) != 0u || r > 1024u) return false;
    }
    if (h.tensor_count == 0u || h.dir_offset < sizeof(G2mlHeader)) return false;
    if (h.payload_offset < uint64_t(h.dir_offset) + uint64_t(h.tensor_count) * sizeof(G2mlDirEntry)) {
        return false;
    }
    if (h.file_bytes < h.payload_offset) return false;
    return true;
}

// -----------------------------------------------------------------------------
// Pure CPU IEEE FP16 / q4_1 / FP8 E4M3FN / Top-K Reference Implementations
// -----------------------------------------------------------------------------
inline float mallard_fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            f = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            f = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(float));
    return out;
}

inline uint16_t mallard_fp32_to_fp16(float x) noexcept {
    uint32_t f = 0u;
    std::memcpy(&f, &x, sizeof(float));
    const uint16_t sign = static_cast<uint16_t>((f >> 16) & 0x8000u);
    const uint32_t absf = f & 0x7FFFFFFFu;
    if (absf > 0x7F800000u) return static_cast<uint16_t>(sign | 0x7E00u); // NaN
    if (absf >= 0x47800000u) return static_cast<uint16_t>(sign | 0x7C00u); // >= 65536 -> Inf
    if (absf < 0x38800000u) {
        // Subnormal or zero (min normal FP16 = 2^-14 = 0x38800000)
        if (absf < 0x33000000u) return sign; // < 2^-25 -> 0
        const uint32_t exp = (absf >> 23) & 0xFFu;
        const uint32_t mant = (absf & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 113u - exp + 13u; // shift in [14..24]
        const uint32_t half_bit = 1u << (shift - 1u);
        const uint32_t low_mask = (1u << shift) - 1u;
        const uint32_t rem = mant & low_mask;
        uint32_t m = mant >> shift;
        if (rem > half_bit || (rem == half_bit && (m & 1u) != 0u)) ++m;
        return static_cast<uint16_t>(sign | m);
    }
    const uint32_t exp  = ((absf >> 23) - 112u);
    const uint32_t mant = absf & 0x007FFFFFu;
    uint32_t m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u) != 0u)) {
        ++m;
        if (m == 0x0400u) {
            m = 0u;
            const uint32_t e_up = exp + 1u;
            if (e_up >= 31u) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (e_up << 10));
        }
    }
    return static_cast<uint16_t>(sign | (exp << 10) | m);
}

inline float mallard_round_half_to_even(float x) noexcept {
    const float fl = std::floor(x);
    const float fr = x - fl;
    if (fr < 0.5f) return fl;
    if (fr > 0.5f) return fl + 1.0f;
    // Exact halfway: round to even integer
    const double q = static_cast<double>(fl) * 0.5;
    return (q == std::floor(q)) ? fl : (fl + 1.0f);
}

inline void q4_1_pack_block_cpu(const float in[32],
                                uint16_t & out_d,
                                uint16_t & out_m,
                                uint8_t out_qs[16]) noexcept {
    float mn = in[0];
    float mx = in[0];
    for (int i = 1; i < 32; ++i) {
        if (in[i] < mn) mn = in[i];
        if (in[i] > mx) mx = in[i];
    }
    float d = (mx - mn) / 15.0f;
    if (d == 0.0f) d = 1.0f;
    uint8_t q[32]{};
    for (int i = 0; i < 32; ++i) {
        const float r = mallard_round_half_to_even((in[i] - mn) / d);
        const int qi = std::clamp(static_cast<int>(r), 0, 15);
        q[i] = static_cast<uint8_t>(qi);
    }
    for (int j = 0; j < 16; ++j) {
        out_qs[j] = static_cast<uint8_t>(q[j] | (q[j + 16] << 4));
    }
    out_d = mallard_fp32_to_fp16(d);
    out_m = mallard_fp32_to_fp16(mn);
}

inline void q4_1_unpack_block_cpu(uint16_t d16,
                                  uint16_t m16,
                                  const uint8_t qs[16],
                                  float out[32]) noexcept {
    const float d = mallard_fp16_to_fp32(d16);
    const float m = mallard_fp16_to_fp32(m16);
    for (int j = 0; j < 16; ++j) {
        const uint8_t b = qs[j];
        out[j]      = static_cast<float>(b & 0x0Fu) * d + m;
        out[j + 16] = static_cast<float>((b >> 4) & 0x0Fu) * d + m;
    }
}

inline std::array<float, 256> make_fp8_e4m3fn_lut() noexcept {
    std::array<float, 256> lut{};
    for (uint32_t code = 0u; code < 256u; ++code) {
        const uint32_t sign = (code >> 7) & 1u;
        const uint32_t exp  = (code >> 3) & 0xFu;
        const uint32_t mant = code & 0x7u;
        float val = 0.0f;
        if (exp == 15u && mant == 7u) {
            val = 0.0f; // NaN slot (never emitted)
        } else if (exp == 0u) {
            val = std::ldexp(static_cast<float>(mant), -9);
        } else {
            val = std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
        }
        lut[code] = (sign != 0u && val != 0.0f) ? -val : val;
    }
    return lut;
}

inline uint8_t fp8_e4m3fn_encode_scalar_cpu(float v) noexcept {
    if (!std::isfinite(v)) v = (v > 0.0f) ? kMallardE4m3Max : (v < 0.0f ? -kMallardE4m3Max : 0.0f);
    const uint8_t sign_bit = (v < 0.0f) ? 0x80u : 0x00u;
    float a = std::fabs(v);
    if (a > kMallardE4m3Max) a = kMallardE4m3Max;
    if (a == 0.0f) return 0x00u;

    // FORMAT.md §5.2 & modeling_mallard.py round_e4m3: ties-to-even with subnormals down to 2^-9
    const float clamped = std::max(a, std::ldexp(1.0f, -9));
    int e = static_cast<int>(std::floor(std::log2(clamped)));
    if (e < -6) e = -6;
    const float step = std::ldexp(1.0f, e - 3);
    const float q_units = mallard_round_half_to_even(a / step);
    const float r = std::min(q_units * step, kMallardE4m3Max);
    if (r == 0.0f) return 0x00u;

    // Encode exact finite magnitude r into E4M3FN code
    if (r < std::ldexp(1.0f, -6)) {
        const int mant = std::clamp(static_cast<int>(mallard_round_half_to_even(r * 512.0f)), 0, 7);
        return (mant == 0) ? 0x00u : static_cast<uint8_t>(sign_bit | static_cast<uint8_t>(mant));
    }
    int re = static_cast<int>(std::floor(std::log2(r)));
    if (re > 8) re = 8;
    const uint32_t exp_bits = static_cast<uint32_t>(re + 7);
    const float base = std::ldexp(1.0f, re);
    int mant = static_cast<int>(mallard_round_half_to_even((r / base - 1.0f) * 8.0f));
    if (mant >= 8) {
        if (exp_bits < 15u) {
            return static_cast<uint8_t>(sign_bit | ((exp_bits + 1u) << 3));
        }
        mant = 6;
    }
    if (exp_bits == 15u && mant > 6) mant = 6;
    return static_cast<uint8_t>(sign_bit | (exp_bits << 3) | static_cast<uint32_t>(mant));
}

inline void fp8_pack_row_cpu(const float in[128],
                             uint8_t out_codes[128],
                             uint16_t & out_scale16) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < 128; ++i) {
        const float a = std::fabs(in[i]);
        if (a > amax) amax = a;
    }
    uint16_t s16 = mallard_fp32_to_fp16(amax / kMallardE4m3Max);
    float s = mallard_fp16_to_fp32(s16);
    if (s == 0.0f) {
        s = 1.0f;
        s16 = 0x3C00u; // fp16(1.0)
    }
    for (int i = 0; i < 128; ++i) {
        out_codes[i] = fp8_e4m3fn_encode_scalar_cpu(in[i] / s);
    }
    out_scale16 = s16;
}

inline void fp8_unpack_row_cpu(const uint8_t codes[128],
                               uint16_t scale16,
                               float out[128]) noexcept {
    static const auto lut = make_fp8_e4m3fn_lut();
    const float s = mallard_fp16_to_fp32(scale16);
    for (int i = 0; i < 128; ++i) {
        out[i] = lut[codes[i]] * s;
    }
}

/// Exact FORMAT.md §4.6 deterministic lowest-index tie-break Top-K selection.
/// Returns sorted ascending key indices in `out_sorted_idx`.
inline void mallard_topk_select_cpu(const float * scores,
                                    uint32_t n_vis,
                                    uint32_t k,
                                    std::vector<int32_t> & out_sorted_idx) {
    out_sorted_idx.clear();
    if (n_vis == 0u || k == 0u) return;
    if (n_vis <= k) {
        out_sorted_idx.resize(n_vis);
        for (uint32_t s = 0u; s < n_vis; ++s) out_sorted_idx[s] = static_cast<int32_t>(s);
        return;
    }
    std::vector<uint32_t> perm(n_vis);
    for (uint32_t s = 0u; s < n_vis; ++s) perm[s] = s;
    auto cmp_score_desc_idx_asc = [&](uint32_t a, uint32_t b) noexcept {
        const float sa = scores[a];
        const float sb = scores[b];
        if (sa != sb) return sa > sb;
        return a < b;
    };
    std::nth_element(perm.begin(), perm.begin() + k, perm.end(), cmp_score_desc_idx_asc);
    out_sorted_idx.resize(k);
    for (uint32_t i = 0u; i < k; ++i) out_sorted_idx[i] = static_cast<int32_t>(perm[i]);
    std::sort(out_sorted_idx.begin(), out_sorted_idx.end());
}

} // namespace goss2
