// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

namespace goss2 {

enum G2dmFlags : uint32_t {
    kG2dmFlagConv       = 1u << 0,
    kG2dmFlagSelector   = 1u << 1,
    kG2dmFlagT1Residual = 1u << 2,
    kG2dmFlagNarrowProj = 1u << 3,
};

enum G2dmTensorKind : uint32_t {
    kG2dmKindW4G256 = 1u,
    kG2dmKindF32    = 2u,
    kG2dmKindF16    = 3u,
};

struct G2dmHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t flags;
    uint32_t n_layers;
    uint32_t d_model;
    uint32_t target_d_model;
    uint32_t d_ff;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t swa_window;
    uint32_t block_size;
    uint32_t known_prefix_tokens;
    uint32_t conv_kernel_size;
    uint32_t conv_group_size;
    uint32_t selector_rank;
    uint32_t selector_top_k;
    uint32_t mtp_prefix_rank;
    uint32_t vocab_size;
    uint32_t mask_token_id;
    uint32_t n_taps;
    uint32_t target_layers[8];
    float    rope_theta;
    float    rms_eps;
    uint32_t n_entries;
    uint32_t dir_offset;
    uint32_t reserved_u32;
    uint64_t payload_offset;
    uint64_t file_bytes;
    uint8_t  pad[360];
};
static_assert(sizeof(G2dmHeader) == 512u, "G2dmHeader must be exactly 512 bytes");

struct G2dmDirEntry {
    char     name[20];
    uint32_t kind;
    uint32_t rows;
    uint32_t cols;
    uint64_t data_offset;
    uint64_t data_size;
    uint64_t scale_offset;
    uint64_t scale_size;
};
static_assert(sizeof(G2dmDirEntry) == 64u, "G2dmDirEntry must be exactly 64 bytes");

inline constexpr uint32_t kG2dmMagic   = 0x4D443247u; // 'G2DM'
inline constexpr uint32_t kG2dmVersion = 1u;

} // namespace goss2
