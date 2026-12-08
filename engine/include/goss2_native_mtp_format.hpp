// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>

namespace goss2 {

inline constexpr uint32_t kG2mtMagic   = 0x544D3247u; // 'G2MT'
inline constexpr uint32_t kG2mtVersion = 1u;

struct G2mtHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t d_model;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t d_ff;
    uint32_t rope_dim;
    float    rope_theta;
    float    rms_eps;
    uint32_t reserved[6];
    struct Slot {
        uint64_t offset;
        uint64_t bytes;
    } slots[24];
    uint8_t pad[64];
};
static_assert(sizeof(G2mtHeader) == 512u, "G2mtHeader must be exactly 512 bytes");

} // namespace goss2
