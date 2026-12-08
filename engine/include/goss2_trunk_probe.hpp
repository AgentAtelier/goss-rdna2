// SPDX-License-Identifier: MIT
#pragma once

// =============================================================================
// goss2_trunk_probe.hpp — CPU-side .goss nibble signature check
//
// `.goss` v1 headers store GossTier::W4_G256 (tier=1) for both two's-complement
// SymW4G256 and sign-magnitude Nl4I8G256 trunks (sharing identical
// header_dir_sha256). Inspecting the first trunk tensor's nibble histogram
// before GossLoader / HIP init prevents silent trunk-decoder mismatches.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>

namespace goss2 {

enum class DetectedTrunk : uint8_t {
    Unknown   = 0,
    SymW4G256 = 1,
    Nl4I8G256 = 2
};

inline constexpr const char * detected_trunk_name(DetectedTrunk t) noexcept {
    switch (t) {
        case DetectedTrunk::SymW4G256: return "w4";
        case DetectedTrunk::Nl4I8G256: return "nl4";
        case DetectedTrunk::Unknown:
        default:                       return "unknown";
    }
}

/// Classify a packed 4-bit trunk buffer as SymW4G256 (two's-complement, -1 -> 0xF)
/// or Nl4I8G256 (sign-magnitude Lloyd-Max, -6 -> 0x8) from its nibble histogram.
inline DetectedTrunk classify_w4_nibble_block(const uint8_t * bytes, size_t n_bytes,
                                              uint32_t * out_nib8 = nullptr,
                                              uint32_t * out_nib15 = nullptr) noexcept {
    if (out_nib8 != nullptr) *out_nib8 = 0u;
    if (out_nib15 != nullptr) *out_nib15 = 0u;
    if (bytes == nullptr || n_bytes < 256u) return DetectedTrunk::Unknown;

    uint32_t cnt[16]{};
    for (size_t i = 0; i < n_bytes; ++i) {
        const uint8_t b = bytes[i];
        ++cnt[b & 0x0Fu];
        ++cnt[(b >> 4) & 0x0Fu];
    }
    if (out_nib8 != nullptr) *out_nib8 = cnt[8];
    if (out_nib15 != nullptr) *out_nib15 = cnt[15];

    const uint32_t min_mass = static_cast<uint32_t>((2u * n_bytes) / 32u);
    if ((cnt[8] + cnt[15]) < min_mass) return DetectedTrunk::Unknown;
    if (cnt[15] >= 2u * cnt[8]) return DetectedTrunk::SymW4G256;
    if (cnt[8] >= 2u * cnt[15]) return DetectedTrunk::Nl4I8G256;
    return DetectedTrunk::Unknown;
}

struct GossFileProbeInfo {
    DetectedTrunk trunk             = DetectedTrunk::Unknown;
    DetectedTrunk header_trunk      = DetectedTrunk::Unknown;
    uint32_t      header_version    = 0;
    uint32_t      output_tier       = 0;
    uint32_t      output_flags      = 0;
    uint64_t      vram_weight_bytes = 0;
    uint32_t      nib8              = 0;
    uint32_t      nib15             = 0;
};

/// Scan a `.goss` v1/v2 (or legacy `SF1\0`) container once to classify its trunk nibble
/// encoding (and cross-check v2 explicit `trunk_encoding`), capture `output.weight` tier/flags
/// (`W8_ROW` vs `W4_G256` / `H1024`), and compute exact VRAM weight arena bytes.
inline bool probe_goss_file_info(const std::string & path,
                                 GossFileProbeInfo & out,
                                 std::string * err_out = nullptr) {
    out = GossFileProbeInfo{};
    auto fail = [&](const std::string & msg) -> bool {
        if (err_out != nullptr) *err_out = msg;
        return false;
    };

    std::ifstream f(path, std::ios::binary);
    if (!f) return fail("cannot open container");

    uint8_t hdr[4096]{};
    f.read(reinterpret_cast<char *>(hdr), sizeof(hdr));
    if (!f || f.gcount() != static_cast<std::streamsize>(sizeof(hdr))) {
        return fail("short container header");
    }
    const bool magic_goss = (hdr[0] == 'G' && hdr[1] == 'O' && hdr[2] == 'S' && hdr[3] == 'S');
    const bool magic_sf1  = (hdr[0] == 'S' && hdr[1] == 'F' && hdr[2] == '1' && hdr[3] == '\0');
    if (!magic_goss && !magic_sf1) return fail("invalid container magic");

    uint32_t version = 0, tensor_count = 0, trunk_encoding = 0;
    uint64_t dir_offset = 0;
    std::memcpy(&version, hdr + 4, sizeof(version));
    std::memcpy(&tensor_count, hdr + 32, sizeof(tensor_count));
    std::memcpy(&dir_offset, hdr + 40, sizeof(dir_offset));
    std::memcpy(&trunk_encoding, hdr + 108, sizeof(trunk_encoding));
    if (version != 1u && version != 2u) return fail("unsupported container version");
    out.header_version = version;
    if (version == 2u) {
        if (trunk_encoding == 1u) out.header_trunk = DetectedTrunk::SymW4G256;
        else if (trunk_encoding == 2u) out.header_trunk = DetectedTrunk::Nl4I8G256;
        else return fail("invalid v2 header trunk_encoding");
    }
    if (tensor_count == 0u || dir_offset < 4096ull) return fail("invalid tensor directory");

    f.seekg(static_cast<std::streamoff>(dir_offset), std::ios::beg);
    if (!f) return fail("seek to directory failed");

    bool     found_trunk   = false;
    uint64_t sample_offset = 0;
    auto align256_u64 = [](uint64_t v) noexcept -> uint64_t {
        return (v + 255ull) & ~uint64_t(255ull);
    };

    for (uint32_t i = 0; i < tensor_count; ++i) {
        uint8_t desc[128]{};
        f.read(reinterpret_cast<char *>(desc), sizeof(desc));
        if (!f || f.gcount() != static_cast<std::streamsize>(sizeof(desc))) {
            return fail("short tensor descriptor");
        }
        uint32_t tier = 0, flags = 0;
        uint64_t data_offset = 0, data_bytes = 0, scale_bytes = 0;
        std::memcpy(&tier, desc + 64, sizeof(tier));
        std::memcpy(&flags, desc + 68, sizeof(flags));
        std::memcpy(&data_offset, desc + 80, sizeof(data_offset));
        std::memcpy(&data_bytes, desc + 88, sizeof(data_bytes));
        std::memcpy(&scale_bytes, desc + 104, sizeof(scale_bytes));

        const char * name = reinterpret_cast<const char *>(desc);
        if (std::strncmp(name, "token_embd.weight", 64) != 0) {
            out.vram_weight_bytes += align256_u64(data_bytes) + align256_u64(scale_bytes);
        }
        if (std::strncmp(name, "output.weight", 64) == 0) {
            out.output_tier  = tier;
            out.output_flags = flags;
        }
        if (!found_trunk && tier == 1u && std::strncmp(name, "blk.", 4) == 0 && data_bytes >= 4096ull) {
            found_trunk   = true;
            sample_offset = data_offset;
        }
    }
    if (!found_trunk) return fail("no blk.* W4_G256 tensor found");

    uint8_t buf[4096]{};
    f.seekg(static_cast<std::streamoff>(sample_offset), std::ios::beg);
    if (!f) return fail("seek to trunk tensor failed");
    f.read(reinterpret_cast<char *>(buf), sizeof(buf));
    if (!f || f.gcount() != static_cast<std::streamsize>(sizeof(buf))) {
        return fail("short read on trunk tensor");
    }
    if (err_out != nullptr) err_out->clear();
    const DetectedTrunk nibble_trunk = classify_w4_nibble_block(buf, sizeof(buf), &out.nib8, &out.nib15);
    if (version == 2u) {
        if (nibble_trunk != DetectedTrunk::Unknown && nibble_trunk != out.header_trunk) {
            return fail("v2 header trunk_encoding disagrees with payload nibble histogram");
        }
        out.trunk = out.header_trunk;
    } else {
        out.trunk = nibble_trunk;
    }
    return true;
}

/// Read the first `blk.*` W4_G256 (tier == 1) tensor's leading 4,096 bytes from
/// a `.goss` v1 (or legacy `SF1\0`) container and classify its nibble encoding.
inline DetectedTrunk probe_goss_file_trunk(const std::string & path,
                                           std::string * err_out = nullptr,
                                           uint32_t * out_nib8 = nullptr,
                                           uint32_t * out_nib15 = nullptr) {
    GossFileProbeInfo info{};
    const bool ok = probe_goss_file_info(path, info, err_out);
    if (out_nib8 != nullptr) *out_nib8 = info.nib8;
    if (out_nib15 != nullptr) *out_nib15 = info.nib15;
    return ok ? info.trunk : DetectedTrunk::Unknown;
}

} // namespace goss2
