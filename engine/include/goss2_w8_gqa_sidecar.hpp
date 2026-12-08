// SPDX-License-Identifier: MIT
#pragma once

// =============================================================================
// goss2_w8_gqa_sidecar.hpp — Reusable G2W8 v1 Pinned-Host Sidecar Loader
//
// Streams selective H1024-rotated W8_ROW GQA weights (attn_k, attn_v, attn_o)
// across the PCIe Gen4 SDMA shadow ring at 0 MiB persistent weight VRAM.
// =============================================================================

#include "goss2_hw.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#include <cstdio>
#endif

namespace goss2 {

inline constexpr uint32_t kG2w8Magic   = 0x38573247u; // 'G2W8'
inline constexpr uint32_t kG2w8Version = 1u;

enum class W8GqaMode : uint8_t {
    Disabled = 0, // stock W4_G256 everywhere
    KvOnly   = 1, // SDMA-stream W8_ROW attn_k + attn_v (10.01 MiB/blk)
    OutOnly  = 2, // SDMA-stream W8_ROW attn_output     (30.02 MiB/blk)
    KvAndOut = 3  // SDMA-stream W8_ROW attn_k + attn_v + attn_output (40.03 MiB/blk)
};

struct W8GqaBinding {
    W8GqaMode       mode        = W8GqaMode::Disabled;
    const uint8_t * h_base      = nullptr; // pinned host sidecar [16 * block_bytes]
    uint32_t        block_bytes = 0;
    uint32_t        off_k_w     = 0;
    uint32_t        off_k_d     = 0;
    uint32_t        off_v_w     = 0;
    uint32_t        off_v_d     = 0;
    uint32_t        off_o_w     = 0;
    uint32_t        off_o_d     = 0;
};

struct G2w8Header {
    uint32_t magic;
    uint32_t version;
    uint32_t n_gqa;
    uint32_t h_seed;
    uint32_t block_bytes;
    uint32_t off_k_w;
    uint32_t off_k_d;
    uint32_t off_v_w;
    uint32_t off_v_d;
    uint32_t off_o_w;
    uint32_t off_o_d;
    uint32_t kv_dim;
    uint32_t d_model;
    uint32_t o_m;
    uint32_t o_k;
    uint32_t reserved;
};
static_assert(sizeof(G2w8Header) == 64u, "G2w8Header must be 64 bytes");

inline bool w8_gqa_parse_mode(std::string_view s, W8GqaMode & out) noexcept {
    if (s == "off" || s == "none" || s == "disabled") {
        out = W8GqaMode::Disabled;
        return true;
    }
    if (s == "kv") {
        out = W8GqaMode::KvOnly;
        return true;
    }
    if (s == "o" || s == "out") {
        out = W8GqaMode::OutOnly;
        return true;
    }
    if (s == "kvo" || s == "all") {
        out = W8GqaMode::KvAndOut;
        return true;
    }
    return false;
}

inline constexpr const char * w8_gqa_mode_name(W8GqaMode m) noexcept {
    switch (m) {
        case W8GqaMode::Disabled: return "off";
        case W8GqaMode::KvOnly:   return "kv";
        case W8GqaMode::OutOnly:  return "o";
        case W8GqaMode::KvAndOut: return "kvo";
        default:                  return "off";
    }
}

inline constexpr uint64_t w8_gqa_slot_bytes(const G2w8Header & hdr, W8GqaMode mode) noexcept {
    if (mode == W8GqaMode::Disabled) return 0ull;
    if (mode == W8GqaMode::KvOnly)   return align256(uint64_t(hdr.off_o_w));
    if (mode == W8GqaMode::OutOnly)  return align256(uint64_t(hdr.block_bytes - hdr.off_o_w));
    return align256(uint64_t(hdr.block_bytes));
}

inline bool probe_w8_gqa_header(const std::string & path, G2w8Header & out_hdr,
                                 std::string * err_out = nullptr, std::ifstream * out_stream = nullptr) {
    auto fail = [&](const std::string & msg) -> bool {
        if (err_out != nullptr) *err_out = msg;
        out_hdr = {};
        return false;
    };
    std::ifstream f(path, std::ios::binary);
    if (!f) return fail("cannot open W8 GQA sidecar: " + path);
    uint8_t hdr_buf[256]{};
    f.read(reinterpret_cast<char *>(hdr_buf), sizeof(hdr_buf));
    if (!f || f.gcount() != static_cast<std::streamsize>(sizeof(hdr_buf))) {
        return fail("short G2W8 header in: " + path);
    }
    std::memcpy(&out_hdr, hdr_buf, sizeof(G2w8Header));
    if (out_hdr.magic != kG2w8Magic || out_hdr.version != kG2w8Version || out_hdr.n_gqa != 16u) {
        return fail("invalid G2W8 header in: " + path);
    }
    if (out_hdr.block_bytes == 0u || out_hdr.off_o_w > out_hdr.block_bytes) {
        return fail("corrupt G2W8 offsets in: " + path);
    }
    if (out_stream != nullptr) *out_stream = std::move(f);
    if (err_out != nullptr) err_out->clear();
    return true;
}

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)

class Goss2W8GqaSidecar {
public:
    Goss2W8GqaSidecar() = default;
    ~Goss2W8GqaSidecar() { release(); }

    Goss2W8GqaSidecar(const Goss2W8GqaSidecar &) = delete;
    Goss2W8GqaSidecar & operator=(const Goss2W8GqaSidecar &) = delete;

    bool load(const std::string & path, std::string * err_out = nullptr) {
        release();
        auto fail = [&](const std::string & msg) -> bool {
            if (err_out != nullptr) *err_out = msg;
            release();
            return false;
        };

        std::ifstream f;
        if (!probe_w8_gqa_header(path, hdr_, err_out, &f)) {
            release();
            return false;
        }

        payload_bytes_ = static_cast<size_t>(hdr_.n_gqa) * static_cast<size_t>(hdr_.block_bytes);
        if (hipHostMalloc(&h_pinned_, payload_bytes_) != hipSuccess) {
            h_pinned_ = nullptr;
            return fail("hipHostMalloc failed for G2W8 sidecar");
        }
        f.read(reinterpret_cast<char *>(h_pinned_), static_cast<std::streamsize>(payload_bytes_));
        if (!f || static_cast<size_t>(f.gcount()) != payload_bytes_) {
            return fail("short G2W8 payload read in: " + path);
        }
        if (err_out != nullptr) err_out->clear();
        return true;
    }

    void release() noexcept {
        if (h_pinned_ != nullptr) {
            (void)hipHostFree(h_pinned_);
            h_pinned_ = nullptr;
        }
        payload_bytes_ = 0u;
        hdr_           = {};
    }

    bool loaded() const noexcept { return h_pinned_ != nullptr; }
    const G2w8Header & header() const noexcept { return hdr_; }
    size_t payload_bytes() const noexcept { return payload_bytes_; }

    W8GqaBinding binding(W8GqaMode mode) const noexcept {
        W8GqaBinding b{};
        if (!loaded() || mode == W8GqaMode::Disabled) return b;
        b.mode        = mode;
        b.h_base      = h_pinned_;
        b.block_bytes = hdr_.block_bytes;
        b.off_k_w     = hdr_.off_k_w;
        b.off_k_d     = hdr_.off_k_d;
        b.off_v_w     = hdr_.off_v_w;
        b.off_v_d     = hdr_.off_v_d;
        b.off_o_w     = hdr_.off_o_w;
        b.off_o_d     = hdr_.off_o_d;
        return b;
    }

    uint64_t required_ring_bytes(W8GqaMode mode, uint32_t slots = 3u) const noexcept {
        if (!loaded() || mode == W8GqaMode::Disabled) return 0ull;
        return static_cast<uint64_t>(slots) * w8_gqa_slot_bytes(hdr_, mode);
    }

private:
    G2w8Header hdr_{};
    uint8_t *  h_pinned_      = nullptr;
    size_t     payload_bytes_ = 0u;
};

#endif // __HIPCC__ || __HIP_PLATFORM_AMD__

} // namespace goss2
