#pragma once

// =============================================================================
// goss_format.h — Goss (.goss) Binary Format Specification
//
// Target: DaisyRose-27B (Qwen3.5 hybrid: 48 Gated DeltaNet + 16 Full GQA)
//         packed directly from BF16 for AMD Radeon RX 6800 (gfx1030).
//
// Locked Design Decisions:
//   - Unrotated residual stream (primal basis; gamma = 1 + w kept in norms).
//   - Uniform online block-1024 randomized Walsh-Hadamard (H_1024) right-folded
//     offline into all 2D trunk linear projections (K in {5120, 6144, 17408}),
//     and optionally into W4_G256 output.weight (GOSS_FLAG_H1024_ROTATED).
//   - 100% W4_G256 (16-level signed INT4 [-8, +7], exact v_dot8_i32_i4 nibble
//     order) + separate group-major [K/256, M] FP16 scales (4.0625 bpw).
//   - Built-in vocabulary pruning via uint32_t token_remap[vocab_size].
//   - Pure SoA binary payload: all 256-byte-aligned data buffers contiguous,
//     followed by all 256-byte-aligned scale buffers contiguous.
//   - Backward-compatible with legacy "SF1\0" magic headers.
// =============================================================================

#include <cstddef>
#include <cstdint>

namespace goss {

// Format identity & version
inline constexpr char     GOSS_MAGIC[4]          = {'G', 'O', 'S', 'S'};
inline constexpr char     SF1_MAGIC[4]           = {'S', 'F', '1', '\0'}; // Backward-compat magic
inline constexpr uint32_t GOSS_VERSION_V1        = 1u;
inline constexpr uint32_t GOSS_VERSION_V2        = 2u;
inline constexpr uint32_t GOSS_VERSION           = GOSS_VERSION_V1; // Backward-compat alias

inline constexpr bool is_supported_version(uint32_t version) noexcept {
    return version == GOSS_VERSION_V1 || version == GOSS_VERSION_V2;
}

// Alignment & geometry constants
inline constexpr uint64_t GOSS_HEADER_BYTES      = 4096ull;
inline constexpr uint64_t GOSS_DESC_BYTES        = 128ull;
inline constexpr uint64_t GOSS_PAYLOAD_ALIGN     = 256ull;
inline constexpr uint32_t GOSS_W4_GROUP_SIZE     = 256u;
inline constexpr uint32_t GOSS_DEFAULT_H_BLOCK   = 1024u;
inline constexpr uint32_t GOSS_DEFAULT_H_SEED    = 0u;

inline bool is_valid_magic(const char magic[4]) noexcept {
    return (magic[0] == GOSS_MAGIC[0] && magic[1] == GOSS_MAGIC[1] &&
            magic[2] == GOSS_MAGIC[2] && magic[3] == GOSS_MAGIC[3]) ||
           (magic[0] == SF1_MAGIC[0] && magic[1] == SF1_MAGIC[1] &&
            magic[2] == SF1_MAGIC[2] && magic[3] == SF1_MAGIC[3]);
}

// Helper: round up to next multiple of align (align must be a power of 2)
inline constexpr uint64_t align_up(uint64_t val, uint64_t align = GOSS_PAYLOAD_ALIGN) noexcept {
    return (val + (align - 1ull)) & ~(align - 1ull);
}

// Quantization / storage tiers
enum class GossTier : uint32_t {
    W4_ROW  = 0u, // [M, K/8] int32 (8x i4 [-8,+7] per int32) + [M] fp32 scales
    W4_G256 = 1u, // [M, K/8] int32 (8x i4 [-8,+7] per int32) + [K/256, M] fp16 scales
    W8_ROW  = 2u, // [M, K/4] int32 (4x i8 [-127,+127] per int32) + [M] fp32 scales
    F16     = 3u, // [M, K] IEEE-754 fp16, scale_bytes = 0
    F32     = 4u, // [M, K] IEEE-754 fp32, scale_bytes = 0
};

inline constexpr const char * tier_name(uint32_t tier) noexcept {
    switch (static_cast<GossTier>(tier)) {
        case GossTier::W4_ROW:  return "W4_ROW";
        case GossTier::W4_G256: return "W4_G256";
        case GossTier::W8_ROW:  return "W8_ROW";
        case GossTier::F16:     return "F16";
        case GossTier::F32:     return "F32";
        default:                return "UNKNOWN";
    }
}

// Header flags
inline constexpr uint32_t GOSS_HDR_FLAG_NONE            = 0u;
inline constexpr uint32_t GOSS_HDR_FLAG_SOA_SPLIT       = 1u << 0; // Contiguous data region followed by contiguous scale region
inline constexpr uint32_t GOSS_HDR_FLAG_GDN_V_TILED     = 1u << 1; // GDN V heads reordered (16,3)->(3,16) for qwen35

// Per-tensor descriptor flags
inline constexpr uint32_t GOSS_FLAG_NONE                = 0u;
inline constexpr uint32_t GOSS_FLAG_H1024_ROTATED       = 1u << 0; // Right-folded with block-H_1024 along cols (K)
inline constexpr uint32_t GOSS_FLAG_SCALE_GROUP_MAJOR   = 1u << 1; // W4_G256 scales laid out as [K/256, M] fp16
inline constexpr uint32_t GOSS_FLAG_GDN_V_TILED         = 1u << 2; // GDN V heads tiled (16,3)->(3,16)
inline constexpr uint32_t GOSS_FLAG_NORM_PLUS_ONE       = 1u << 3; // Zero-centered RMSNorm stored as effective gamma = 1 + w
inline constexpr uint32_t GOSS_FLAG_VOCAB_SLICED        = 1u << 4; // Rows sliced via token_remap[vocab_size]
inline constexpr uint32_t GOSS_FLAG_INT4_FULL_RANGE     = 1u << 5; // 16-level signed INT4 [-8, +7] (v_dot8_i32_i4)
inline constexpr uint32_t GOSS_FLAG_NL4_LLOYD_I8        = 1u << 6; // 16-level sign-magnitude INT8 Lloyd-Max codebook (v2)

// Trunk 4-bit encoding identity (explicit in v2 header; 0=unspecified in v1)
enum class GossTrunkEncoding : uint32_t {
    Unspecified = 0u,
    SymW4G256   = 1u, // Two's-complement 16-level [-8, +7]
    Nl4I8G256   = 2u, // Sign-magnitude INT8 Gaussian Lloyd-Max
};

inline constexpr const char * trunk_encoding_name(uint32_t enc) noexcept {
    switch (static_cast<GossTrunkEncoding>(enc)) {
        case GossTrunkEncoding::Unspecified: return "unspecified";
        case GossTrunkEncoding::SymW4G256:   return "w4";
        case GossTrunkEncoding::Nl4I8G256:   return "nl4";
        default:                             return "unknown";
    }
}

// Exact deterministic Rademacher sign hash (identical on CPU packer, verifier, and gfx1030 runtime).
// When h_seed == 0, matches ROTATION_RESEARCH.md §6.2A bit-for-bit.
inline float goss_sign(uint32_t k, uint32_t h_seed = GOSS_DEFAULT_H_SEED) noexcept {
    uint32_t h = (k ^ h_seed) * 2654435761u;
    h ^= h >> 16;
    h *= 2246822519u;
    return (h & 1u) ? -1.0f : 1.0f;
}

// Expected payload byte counts for a tensor descriptor
inline constexpr uint64_t expected_data_bytes(GossTier tier, uint32_t rows, uint32_t cols) noexcept {
    const uint64_t r = rows;
    const uint64_t c = cols;
    switch (tier) {
        case GossTier::W4_ROW:
        case GossTier::W4_G256:
            return r * (c / 8ull) * 4ull; // [M, K/8] int32_t
        case GossTier::W8_ROW:
            return r * (c / 4ull) * 4ull; // [M, K/4] int32_t (== [M, K] int8_t)
        case GossTier::F16:
            return r * c * 2ull;
        case GossTier::F32:
            return r * c * 4ull;
        default:
            return 0ull;
    }
}

inline constexpr uint64_t expected_scale_bytes(GossTier tier, uint32_t rows, uint32_t cols) noexcept {
    const uint64_t r = rows;
    const uint64_t c = cols;
    switch (tier) {
        case GossTier::W4_ROW:
        case GossTier::W8_ROW:
            return r * 4ull; // [M] fp32
        case GossTier::W4_G256:
            return (c / GOSS_W4_GROUP_SIZE) * r * 2ull; // [K/256, M] fp16
        case GossTier::F16:
        case GossTier::F32:
        default:
            return 0ull;
    }
}

// =============================================================================
// Fixed 4096-byte File Header (@ offset 0)
//
// header_dir_sha256[32] = SHA-256(
//     GossHeader[0..4096) with header_dir_sha256[0..32) zeroed
//     || GossTensorDesc[0..tensor_count) @ dir_offset
//     || uint32_t token_remap[0..vocab_size) @ remap_offset
// )
// =============================================================================
struct GossHeader {
    char     magic[4];              // "GOSS" (or legacy "SF1\0")
    uint32_t version;               // 1
    uint32_t d_model;               // 5120
    uint32_t d_ff;                  // 17408
    uint32_t n_layers;              // 64 (or N for --max-layers N)
    uint32_t vocab_size;            // 135400 (P1G-EU pruned vocab)
    uint32_t h_block;               // 1024
    uint32_t h_seed;                // 0 (fixed seed for goss_sign)
    uint32_t tensor_count;          // 755 for full 64L model
    uint32_t flags;                 // GOSS_HDR_FLAG_*
    uint64_t dir_offset;            // 4096 (256B aligned)
    uint64_t remap_offset;          // align_up(dir_offset + tensor_count * 128, 256)
    uint64_t payload_offset;        // align_up(remap_offset + vocab_size * 4, 256)
    uint64_t file_bytes;            // Exact total file size in bytes (256B aligned)
    uint32_t orig_vocab_size;       // 248320
    uint32_t full_attn_interval;    // 4
    uint32_t ssm_d_state;           // 128
    uint32_t ssm_n_group;           // 16
    uint32_t ssm_dt_rank;           // 48
    uint32_t ssm_d_conv;            // 4
    uint32_t head_dim;              // 256
    uint32_t n_heads;               // 24
    uint32_t n_kv_heads;            // 4
    uint32_t trunk_encoding;        // 0 in v1 (unspecified); GossTrunkEncoding in v2
    uint8_t  header_dir_sha256[32]; // SHA-256 of zeroed-hash header + dir + token_remap
    // Extended metadata (zero in v1, populated in v2)
    uint32_t rope_dim;              // 64 (rotary dims per head)
    float    rope_theta;            // 10000000.0f
    float    rms_norm_eps;          // 1e-6f
    uint32_t quant_group_size;      // 256 (GOSS_W4_GROUP_SIZE)
    uint32_t head_tier;             // GossTier of output.weight (W8_ROW or W4_G256)
    uint32_t head_flags;            // Descriptor flags of output.weight
    uint8_t  payload_sha256[32];    // Optional SHA-256 of [payload_offset, file_bytes), all-zero if unset
    uint8_t  reserved[3896];        // Zero padding to 4096 B
};

// =============================================================================
// Fixed 128-byte Tensor Descriptor (@ dir_offset + i * 128)
// =============================================================================
struct GossTensorDesc {
    char     name[64];     // Null-terminated ASCII tensor name
    uint32_t tier;         // GossTier enum value
    uint32_t flags;        // GOSS_FLAG_* bitmask
    uint32_t rows;         // Outer dimension M (for 1D tensors: length)
    uint32_t cols;         // Inner dimension K (for 1D tensors: 1)
    uint64_t data_offset;  // Absolute file offset, 256B aligned
    uint64_t data_bytes;   // Exact byte length of data buffer
    uint64_t scale_offset; // Absolute file offset, 256B aligned (0 if scale_bytes == 0)
    uint64_t scale_bytes;  // Exact byte length of scale buffer (0 for F16/F32)
    uint64_t reserved[2];  // Zero padding to 128 B
};

static_assert(sizeof(GossHeader) == 4096, "GossHeader must be exactly 4096 bytes");
static_assert(sizeof(GossTensorDesc) == 128, "GossTensorDesc must be exactly 128 bytes");
static_assert(offsetof(GossHeader, dir_offset) == 40, "GossHeader::dir_offset alignment check");
static_assert(offsetof(GossHeader, trunk_encoding) == 108, "GossHeader::trunk_encoding offset check");
static_assert(offsetof(GossHeader, header_dir_sha256) == 112, "GossHeader::header_dir_sha256 offset check");
static_assert(offsetof(GossHeader, rope_dim) == 144, "GossHeader::rope_dim offset check");
static_assert(offsetof(GossHeader, payload_sha256) == 168, "GossHeader::payload_sha256 offset check");
static_assert(offsetof(GossHeader, reserved) == 200, "GossHeader::reserved offset check");
static_assert(offsetof(GossTensorDesc, data_offset) == 80, "GossTensorDesc::data_offset alignment check");
static_assert(offsetof(GossTensorDesc, scale_bytes) == 104, "GossTensorDesc::scale_bytes offset check");

} // namespace goss
