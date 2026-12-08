// SPDX-License-Identifier: MIT

#pragma once

// =============================================================================
// goss_validate.h — authoritative .goss structural validation
//
// This header is deliberately free of HIP, Python and model dependencies. It is
// the single implementation used by:
//   * engine/src/goss_loader.cpp         (before any host or device allocation)
//   * packers/goss_verify.cpp            (standalone audit)
//   * tests/cpu/goss_container_test.cpp  (malformed-container regression tests)
//
// Scope
// -----
// "Structural validation" means: the file can be safely addressed. It checks
// header geometry, checked integer arithmetic, metadata bounds, tensor names,
// duplicate names, tier/dimension/payload agreement, alignment, SoA ordering,
// overlap, token-remap bounds/uniqueness and the required tensor inventory.
//
// "Format digest" is the SHA-256 stored in the header. It covers the header
// (with the digest field zeroed), the tensor directory and the token remap. It
// does NOT cover the weight payload. See goss::sha256_file() for an independent
// full-file digest; the two are reported separately and are not equivalent.
//
// A structurally valid container can still contain corrupted weights. Only the
// full-file digest (or a numerical spot check) detects payload corruption.
// =============================================================================

#include "goss_format.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace goss {

// Conservative limits. They are far above the published 755-tensor model and
// exist to keep malformed headers from causing huge allocations or overflows.
struct ValidationLimits {
    uint32_t max_tensors      = 8192u;
    uint32_t max_vocab        = 2'000'000u;
    uint32_t max_orig_vocab   = 4'000'000u;
    uint32_t max_layers       = 512u;
    uint32_t max_dim          = 1u << 20;
    uint32_t max_heads        = 4096u;
    uint32_t max_head_dim     = 4096u;
};

struct ValidationOptions {
    ValidationLimits limits{};
    // Verify the header's header+directory+remap SHA-256. This is a metadata
    // integrity check, not a weight-payload check.
    bool check_header_digest      = true;
    // Check the complete required tensor inventory and shapes for
    // header.n_layers. Disable only for deliberately experimental containers.
    bool check_required_inventory = true;
    // Reject descriptor flags outside the documented mask.
    bool check_descriptor_flags   = true;
};

struct ValidationIssue {
    std::string code;
    std::string message;
};

// The exact option set the runtime loader uses. Keeping this in one place makes
// the loader gate testable without HIP: a fixture rejected under these options
// can never reach GossLoader's host/device allocations.
inline ValidationOptions loader_validation_options(bool verify_header_digest = true) {
    ValidationOptions o;
    o.check_header_digest      = verify_header_digest;
    o.check_required_inventory = true;
    o.check_descriptor_flags   = true;
    return o;
}

struct ContainerInfo {
    GossHeader                header{};
    std::vector<GossTensorDesc> descs;
    std::vector<uint32_t>     remap;
    uint64_t                  actual_file_bytes = 0;
    std::array<uint8_t, 32>   computed_header_dir_sha256{};
    bool                      header_dir_sha256_match = false;
    bool                      header_dir_sha256_checked = false;

    uint64_t total_data_bytes  = 0;
    uint64_t total_scale_bytes = 0;
    uint64_t max_data_end      = 0;
    uint64_t min_scale_offset  = std::numeric_limits<uint64_t>::max();
    uint64_t gpu_resident_bytes = 0;
    uint64_t gpu_resident_params = 0;
};

// =============================================================================
// Minimal FIPS 180-4 SHA-256 (zero external libraries)
// =============================================================================
struct Sha256 {
    uint32_t state[8];
    uint64_t bitlen = 0;
    uint8_t  buf[64]{};
    size_t   buflen = 0;

    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    Sha256() {
        state[0] = 0x6a09e667u; state[1] = 0xbb67ae85u; state[2] = 0x3c6ef372u; state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu; state[5] = 0x9b05688cu; state[6] = 0x1f83d9abu; state[7] = 0x5be0cd19u;
    }

    void transform(const uint8_t block[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16)
                 | (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const void * data, size_t len) {
        const auto * p = static_cast<const uint8_t *>(data);
        bitlen += uint64_t(len) * 8ull;
        if (buflen > 0) {
            size_t take = std::min(len, size_t(64) - buflen);
            std::memcpy(buf + buflen, p, take);
            buflen += take;
            p += take;
            len -= take;
            if (buflen == 64) {
                transform(buf);
                buflen = 0;
            }
        }
        while (len >= 64) {
            transform(p);
            p += 64;
            len -= 64;
        }
        if (len > 0) {
            std::memcpy(buf, p, len);
            buflen = len;
        }
    }

    std::array<uint8_t, 32> finalize() {
        buf[buflen++] = 0x80u;
        if (buflen > 56) {
            std::memset(buf + buflen, 0, 64 - buflen);
            transform(buf);
            buflen = 0;
        }
        std::memset(buf + buflen, 0, 56 - buflen);
        for (int i = 0; i < 8; ++i) {
            buf[56 + i] = uint8_t((bitlen >> (56 - 8 * i)) & 0xFFu);
        }
        transform(buf);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = uint8_t((state[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = uint8_t((state[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = uint8_t((state[i] >> 8) & 0xFFu);
            out[i * 4 + 3] = uint8_t(state[i] & 0xFFu);
        }
        return out;
    }
};

inline std::string hex32(const uint8_t d[32]) {
    static const char * hx = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) {
        s[size_t(i) * 2]     = hx[(d[i] >> 4) & 0xF];
        s[size_t(i) * 2 + 1] = hx[d[i] & 0xF];
    }
    return s;
}

// =============================================================================
// Small checked-arithmetic and I/O helpers
// =============================================================================
inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t & out) {
    return !__builtin_add_overflow(a, b, &out);
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t & out) {
    return !__builtin_mul_overflow(a, b, &out);
}

inline bool pread_exact(int fd, void * dst, size_t len, uint64_t offset) {
    auto * p = static_cast<uint8_t *>(dst);
    size_t done = 0;
    while (done < len) {
        const ssize_t n = ::pread(fd, p + done, len - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

inline bool sha256_fd_range(int fd, uint64_t offset, uint64_t byte_count,
                            std::array<uint8_t, 32> & out, std::string & error,
                            uint64_t chunk_bytes = 8ull << 20) {
    std::vector<uint8_t> chunk(static_cast<size_t>(std::min<uint64_t>(chunk_bytes, 1ull << 20)));
    Sha256 sha;
    uint64_t done = 0;
    while (done < byte_count) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(chunk.size(), byte_count - done));
        if (!pread_exact(fd, chunk.data(), n, offset + done)) {
            error = "read failed at offset " + std::to_string(offset + done);
            return false;
        }
        sha.update(chunk.data(), n);
        done += n;
    }
    out = sha.finalize();
    return true;
}

inline bool sha256_fd(int fd, uint64_t byte_count, std::array<uint8_t, 32> & out,
                      std::string & error, uint64_t chunk_bytes = 8ull << 20) {
    return sha256_fd_range(fd, 0ull, byte_count, out, error, chunk_bytes);
}

inline bool sha256_file(const std::string & path, std::array<uint8_t, 32> & out, std::string & error) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        error = "cannot open " + path + ": " + std::strerror(errno);
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        error = "fstat failed: " + std::string(std::strerror(errno));
        ::close(fd);
        return false;
    }
    const bool ok = sha256_fd(fd, static_cast<uint64_t>(st.st_size), out, error);
    ::close(fd);
    return ok;
}

// =============================================================================
// Descriptor payload arithmetic with explicit overflow checks
// =============================================================================
inline bool expected_data_bytes_checked(GossTier tier, uint32_t rows, uint32_t cols,
                                        uint64_t & out) {
    uint64_t elems = 0;
    if (!checked_mul_u64(uint64_t(rows), uint64_t(cols), elems)) return false;
    switch (tier) {
        case GossTier::W4_ROW:
        case GossTier::W4_G256:
            if (cols % 8u != 0u) return false;
            return checked_mul_u64(uint64_t(rows), uint64_t(cols / 8u) * 4ull, out);
        case GossTier::W8_ROW:
            if (cols % 4u != 0u) return false;
            return checked_mul_u64(uint64_t(rows), uint64_t(cols / 4u) * 4ull, out);
        case GossTier::F16:
            return checked_mul_u64(elems, 2ull, out);
        case GossTier::F32:
            return checked_mul_u64(elems, 4ull, out);
        default:
            return false;
    }
}

inline bool expected_scale_bytes_checked(GossTier tier, uint32_t rows, uint32_t cols,
                                         uint64_t & out) {
    switch (tier) {
        case GossTier::W4_ROW:
        case GossTier::W8_ROW:
            return checked_mul_u64(uint64_t(rows), 4ull, out);
        case GossTier::W4_G256: {
            if (cols % GOSS_W4_GROUP_SIZE != 0u) return false;
            const uint64_t groups = uint64_t(cols / GOSS_W4_GROUP_SIZE);
            uint64_t tmp = 0;
            if (!checked_mul_u64(groups, uint64_t(rows), tmp)) return false;
            return checked_mul_u64(tmp, 2ull, out);
        }
        case GossTier::F16:
        case GossTier::F32:
            out = 0;
            return true;
        default:
            return false;
    }
}

// =============================================================================
// Validation
// =============================================================================
namespace validate_detail {

inline void add_issue(std::vector<ValidationIssue> & issues, const char * code,
                      const std::string & message) {
    issues.push_back({code, message});
}

inline bool name_is_valid(const char name[64], std::string & out) {
    const void * nul = std::memchr(name, '\0', 64);
    if (nul == nullptr) return false;
    const size_t len = static_cast<const char *>(nul) - name;
    if (len == 0) return false;
    for (size_t i = 0; i < len; ++i) {
        const unsigned char c = static_cast<unsigned char>(name[i]);
        if (c < 0x20u || c > 0x7eu) return false;
    }
    out.assign(name, len);
    return true;
}

struct ExpectedTensor {
    std::string name;
    uint32_t    tier;   // UINT32_MAX means either W8_ROW or W4_G256
    uint32_t    rows;
    uint32_t    cols;
    uint32_t    required_flags;
};

inline void expect(std::vector<ExpectedTensor> & v, std::string name, GossTier tier,
                   uint32_t rows, uint32_t cols, uint32_t flags = GOSS_FLAG_NONE) {
    v.push_back({std::move(name), static_cast<uint32_t>(tier), rows, cols, flags});
}

inline void build_inventory(const GossHeader & h, std::vector<ExpectedTensor> & v) {
    const uint32_t d_model = h.d_model;
    const uint32_t d_ff    = h.d_ff;
    const uint32_t q_dim   = h.ssm_n_group * h.ssm_d_state;
    const uint32_t v_dim   = h.ssm_dt_rank * h.ssm_d_state;
    const uint32_t conv_dim = 2u * q_dim + v_dim;
    const uint32_t qkvz_rows = conv_dim + v_dim;

    expect(v, "token_embd.weight", GossTier::F16, h.vocab_size, d_model, GOSS_FLAG_VOCAB_SLICED);

    for (uint32_t il = 0; il < h.n_layers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool full_attn = (h.full_attn_interval != 0u) &&
                               (((il + 1u) % h.full_attn_interval) == 0u);
        expect(v, p + "attn_norm.weight", GossTier::F32, d_model, 1, GOSS_FLAG_NORM_PLUS_ONE);
        expect(v, p + "post_attention_norm.weight", GossTier::F32, d_model, 1,
               GOSS_FLAG_NORM_PLUS_ONE);
        expect(v, p + "ffn_gate.weight", GossTier::W4_G256, d_ff, d_model);
        expect(v, p + "ffn_up.weight",   GossTier::W4_G256, d_ff, d_model);
        expect(v, p + "ffn_down.weight", GossTier::W4_G256, d_model, d_ff);
        if (full_attn) {
            expect(v, p + "attn_q.weight", GossTier::W4_G256,
                   h.n_heads * h.head_dim * 2u, d_model);
            expect(v, p + "attn_k.weight", GossTier::W4_G256,
                   h.n_kv_heads * h.head_dim, d_model);
            expect(v, p + "attn_v.weight", GossTier::W4_G256,
                   h.n_kv_heads * h.head_dim, d_model);
            expect(v, p + "attn_output.weight", GossTier::W4_G256,
                   d_model, h.n_heads * h.head_dim);
            expect(v, p + "attn_q_norm.weight", GossTier::F32, h.head_dim, 1,
                   GOSS_FLAG_NORM_PLUS_ONE);
            expect(v, p + "attn_k_norm.weight", GossTier::F32, h.head_dim, 1,
                   GOSS_FLAG_NORM_PLUS_ONE);
        } else {
            expect(v, p + "attn_qkv_gate.weight", GossTier::W4_G256, qkvz_rows, d_model);
            expect(v, p + "ssm_beta_alpha.weight", GossTier::W4_G256,
                   2u * h.ssm_dt_rank, d_model);
            expect(v, p + "ssm_conv1d.weight", GossTier::F32, conv_dim, h.ssm_d_conv);
            expect(v, p + "ssm_a", GossTier::F32, h.ssm_dt_rank, 1);
            expect(v, p + "ssm_dt.bias", GossTier::F32, h.ssm_dt_rank, 1);
            expect(v, p + "ssm_norm.weight", GossTier::F32, h.ssm_d_state, 1);
            expect(v, p + "ssm_out.weight", GossTier::W4_G256, d_model, v_dim);
        }
    }

    expect(v, "output_norm.weight", GossTier::F32, d_model, 1, GOSS_FLAG_NORM_PLUS_ONE);
    v.push_back({"output.weight", std::numeric_limits<uint32_t>::max(),
                 h.vocab_size, d_model, GOSS_FLAG_VOCAB_SLICED});
}

inline bool header_geometry_ok(const GossHeader & h, const ValidationLimits & lim,
                               uint64_t file_size, std::vector<ValidationIssue> & issues) {
    const size_t before = issues.size();
    auto bad = [&](const char * code, const std::string & msg) { add_issue(issues, code, msg); };

    if (!is_valid_magic(h.magic)) bad("header.magic", "invalid GOSS/SF1 magic");
    if (!is_supported_version(h.version)) {
        bad("header.version", "unsupported format version " + std::to_string(h.version));
    }
    if (h.version == GOSS_VERSION_V1) {
        if (h.trunk_encoding != static_cast<uint32_t>(GossTrunkEncoding::Unspecified)) {
            bad("header.trunk_encoding", "v1 header must have trunk_encoding == 0");
        }
    } else if (h.version == GOSS_VERSION_V2) {
        if (h.trunk_encoding != static_cast<uint32_t>(GossTrunkEncoding::SymW4G256) &&
            h.trunk_encoding != static_cast<uint32_t>(GossTrunkEncoding::Nl4I8G256)) {
            bad("header.trunk_encoding",
                "v2 header requires trunk_encoding SymW4G256(1) or Nl4I8G256(2), got " +
                std::to_string(h.trunk_encoding));
        }
        if (h.quant_group_size != GOSS_W4_GROUP_SIZE) {
            bad("header.quant_group_size",
                "v2 header requires quant_group_size == " + std::to_string(GOSS_W4_GROUP_SIZE) +
                ", got " + std::to_string(h.quant_group_size));
        }
        if (h.rope_dim == 0u || h.rope_dim > h.head_dim || (h.rope_dim % 2u) != 0u) {
            bad("header.rope_dim", "v2 header rope_dim must be even and in (0, head_dim]");
        }
        if (!std::isfinite(h.rope_theta) || h.rope_theta <= 0.0f) {
            bad("header.rope_theta", "v2 header rope_theta must be finite and > 0");
        }
        if (!std::isfinite(h.rms_norm_eps) || h.rms_norm_eps <= 0.0f) {
            bad("header.rms_norm_eps", "v2 header rms_norm_eps must be finite and > 0");
        }
        if (h.head_tier != static_cast<uint32_t>(GossTier::W8_ROW) &&
            h.head_tier != static_cast<uint32_t>(GossTier::W4_G256)) {
            bad("header.head_tier", "v2 header head_tier must be W8_ROW or W4_G256");
        }
    }
    const bool h_block_ok = (h.h_block == GOSS_DEFAULT_H_BLOCK);
    if (!h_block_ok) {
        bad("header.h_block", "unsupported h_block " + std::to_string(h.h_block));
    }
    if (h.tensor_count == 0u) bad("header.tensor_count", "tensor_count is zero");
    if (h.tensor_count > lim.max_tensors) {
        bad("header.tensor_count", "tensor_count " + std::to_string(h.tensor_count) +
                                   " exceeds limit " + std::to_string(lim.max_tensors));
    }
    if (h.vocab_size == 0u) bad("header.vocab_size", "vocab_size is zero");
    if (h.vocab_size > lim.max_vocab) {
        bad("header.vocab_size", "vocab_size exceeds limit");
    }
    if (h.orig_vocab_size < h.vocab_size) {
        bad("header.orig_vocab_size", "orig_vocab_size is smaller than vocab_size");
    }
    if (h.orig_vocab_size > lim.max_orig_vocab) {
        bad("header.orig_vocab_size", "orig_vocab_size exceeds limit");
    }
    if (h.n_layers == 0u) bad("header.n_layers", "n_layers is zero");
    if (h.n_layers > lim.max_layers) {
        bad("header.n_layers", "n_layers exceeds limit");
    }
    if (h.d_model == 0u || h.d_model > lim.max_dim) bad("header.d_model", "d_model out of range");
    if (h.d_ff == 0u || h.d_ff > lim.max_dim) bad("header.d_ff", "d_ff out of range");
    if (h_block_ok && h.d_model % h.h_block != 0u) {
        bad("header.d_model", "d_model is not a multiple of h_block");
    }
    if (h_block_ok && h.d_ff % h.h_block != 0u) {
        bad("header.d_ff", "d_ff is not a multiple of h_block");
    }
    if (h.head_dim == 0u || h.head_dim > lim.max_head_dim) bad("header.head_dim", "head_dim out of range");
    if (h.n_heads == 0u || h.n_heads > lim.max_heads) bad("header.n_heads", "n_heads out of range");
    if (h.n_kv_heads == 0u || h.n_kv_heads > h.n_heads) bad("header.n_kv_heads", "n_kv_heads out of range");
    if (h.n_kv_heads != 0u && h.n_heads % h.n_kv_heads != 0u) {
        bad("header.n_kv_heads", "n_heads not divisible by n_kv_heads");
    }
    if (h.full_attn_interval == 0u) bad("header.full_attn_interval", "full_attn_interval is zero");
    if (h.ssm_d_state == 0u || h.ssm_d_state > lim.max_dim) bad("header.ssm_d_state", "ssm_d_state out of range");
    if (h.ssm_n_group == 0u || h.ssm_n_group > lim.max_heads) bad("header.ssm_n_group", "ssm_n_group out of range");
    if (h.ssm_dt_rank == 0u || h.ssm_dt_rank > lim.max_dim) bad("header.ssm_dt_rank", "ssm_dt_rank out of range");
    if (h.ssm_d_conv == 0u || h.ssm_d_conv > 64u) bad("header.ssm_d_conv", "ssm_d_conv out of range");
    const uint32_t known_flags = GOSS_HDR_FLAG_SOA_SPLIT | GOSS_HDR_FLAG_GDN_V_TILED;
    if ((h.flags & ~known_flags) != 0u) bad("header.flags", "unknown header flags");
    if (h.file_bytes != file_size) {
        bad("header.file_bytes", "header file_bytes " + std::to_string(h.file_bytes) +
                                  " != actual size " + std::to_string(file_size));
    }
    if (h.file_bytes % GOSS_PAYLOAD_ALIGN != 0u) bad("header.file_bytes", "file_bytes not 256B aligned");
    if (h.dir_offset != GOSS_HEADER_BYTES) bad("header.dir_offset", "dir_offset is not 4096");
    if (h.dir_offset % GOSS_PAYLOAD_ALIGN != 0u ||
        h.remap_offset % GOSS_PAYLOAD_ALIGN != 0u ||
        h.payload_offset % GOSS_PAYLOAD_ALIGN != 0u) {
        bad("header.alignment", "top-level offsets are not 256B aligned");
    }

    uint64_t dir_end = 0;
    uint64_t remap_end = 0;
    uint64_t expect_remap = 0;
    uint64_t expect_payload = 0;
    if (!checked_mul_u64(uint64_t(h.tensor_count), GOSS_DESC_BYTES, dir_end) ||
        !checked_add_u64(h.dir_offset, dir_end, dir_end) ||
        !checked_mul_u64(uint64_t(h.vocab_size), 4ull, remap_end) ||
        !checked_add_u64(h.remap_offset, remap_end, remap_end)) {
        bad("header.arithmetic", "directory or remap size overflows 64-bit arithmetic");
    } else {
        expect_remap = align_up(dir_end);
        expect_payload = align_up(remap_end);
        if (h.remap_offset != expect_remap) {
            bad("header.remap_offset", "remap_offset does not follow the directory");
        }
        if (h.payload_offset != expect_payload) {
            bad("header.payload_offset", "payload_offset does not follow the remap table");
        }
        if (h.payload_offset > file_size) bad("header.payload_offset", "payload_offset beyond EOF");
        if (h.file_bytes < h.payload_offset) bad("header.file_bytes", "file_bytes smaller than payload start");
    }

    // Reject geometry arithmetic that would overflow before it is used.
    const uint64_t heads_q = uint64_t(h.n_heads) * h.head_dim * 2ull;
    const uint64_t heads_kv = uint64_t(h.n_kv_heads) * h.head_dim;
    const uint64_t qdim = uint64_t(h.ssm_n_group) * h.ssm_d_state;
    const uint64_t vdim = uint64_t(h.ssm_dt_rank) * h.ssm_d_state;
    const uint64_t conv = 2ull * qdim + vdim;
    if (heads_q > lim.max_dim * 4ull || heads_kv > lim.max_dim * 4ull ||
        qdim > lim.max_dim * 4ull || vdim > lim.max_dim * 4ull ||
        conv + vdim > lim.max_dim * 8ull) {
        bad("header.geometry", "derived attention/SSM geometry exceeds limits");
    }
    return issues.size() == before;
}

} // namespace validate_detail

// Validate an open file descriptor. On failure, `issues` explains every
// independently detectable defect. No allocation is proportional to unbounded
// header values: tensor_count and vocab_size are checked against limits first.
inline bool validate_container_fd(int fd, uint64_t file_size,
                                  const ValidationOptions & options,
                                  ContainerInfo & info,
                                  std::vector<ValidationIssue> & issues) {
    using namespace validate_detail;
    info = ContainerInfo{};
    info.actual_file_bytes = file_size;

    if (file_size < GOSS_HEADER_BYTES) {
        add_issue(issues, "file.size", "file is smaller than the 4096-byte header");
        return false;
    }
    if (!pread_exact(fd, &info.header, sizeof(info.header), 0)) {
        add_issue(issues, "file.read", "failed to read the 4096-byte header");
        return false;
    }

    header_geometry_ok(info.header, options.limits, file_size, issues);
    GossHeader & h = info.header;

    // Only read metadata after the counts are bounded; a corrupt header must
    // not be able to trigger a multi-gigabyte allocation here.
    const bool counts_bounded =
        h.tensor_count > 0u && h.tensor_count <= options.limits.max_tensors &&
        h.vocab_size > 0u && h.vocab_size <= options.limits.max_vocab;
    const bool offsets_bounded =
        h.dir_offset == GOSS_HEADER_BYTES &&
        h.payload_offset <= file_size;

    if (!counts_bounded || !offsets_bounded) {
        return false;
    }

    uint64_t dir_bytes = 0;
    uint64_t remap_bytes = 0;
    uint64_t dir_end = 0;
    uint64_t remap_end = 0;
    if (!checked_mul_u64(uint64_t(h.tensor_count), GOSS_DESC_BYTES, dir_bytes) ||
        !checked_mul_u64(uint64_t(h.vocab_size), 4ull, remap_bytes) ||
        !checked_add_u64(h.dir_offset, dir_bytes, dir_end) ||
        !checked_add_u64(h.remap_offset, remap_bytes, remap_end)) {
        add_issue(issues, "file.arithmetic", "metadata sizes overflow 64-bit arithmetic");
        return false;
    }
    if (dir_end > file_size || remap_end > file_size) {
        add_issue(issues, "file.truncated", "directory or token remap extends beyond EOF");
        return false;
    }
    if (remap_end > h.payload_offset) {
        add_issue(issues, "file.overlap", "token remap overlaps the payload region");
        return false;
    }

    info.descs.resize(h.tensor_count);
    if (!pread_exact(fd, info.descs.data(), size_t(dir_bytes), h.dir_offset)) {
        add_issue(issues, "file.read", "failed to read the tensor directory");
        return false;
    }
    info.remap.resize(h.vocab_size);
    if (!pread_exact(fd, info.remap.data(), size_t(remap_bytes), h.remap_offset)) {
        add_issue(issues, "file.read", "failed to read the token remap table");
        return false;
    }

    // ---- Header + directory + remap digest (metadata only) ----
    if (options.check_header_digest) {
        info.header_dir_sha256_checked = true;
        GossHeader hdr_zero = h;
        std::memset(hdr_zero.header_dir_sha256, 0, sizeof(hdr_zero.header_dir_sha256));
        Sha256 sha;
        sha.update(&hdr_zero, sizeof(hdr_zero));
        sha.update(info.descs.data(), info.descs.size() * sizeof(GossTensorDesc));
        sha.update(info.remap.data(), info.remap.size() * sizeof(uint32_t));
        info.computed_header_dir_sha256 = sha.finalize();
        info.header_dir_sha256_match =
            std::memcmp(info.computed_header_dir_sha256.data(), h.header_dir_sha256, 32) == 0;
        if (!info.header_dir_sha256_match) {
            add_issue(issues, "digest.header_dir",
                      "header+directory+remap SHA-256 mismatch (expected " +
                      hex32(h.header_dir_sha256) + ", computed " +
                      hex32(info.computed_header_dir_sha256.data()) + ")");
        }
    }

    // ---- Token remap: range, uniqueness and monotonicity ----
    for (uint32_t i = 0; i < h.vocab_size; ++i) {
        if (info.remap[i] >= h.orig_vocab_size) {
            add_issue(issues, "remap.range",
                      "token_remap[" + std::to_string(i) + "]=" + std::to_string(info.remap[i]) +
                      " >= orig_vocab_size " + std::to_string(h.orig_vocab_size));
            break;
        }
        if (i > 0u && info.remap[i] <= info.remap[i - 1u]) {
            add_issue(issues, "remap.order",
                      "token_remap is not strictly increasing at index " + std::to_string(i));
            break;
        }
    }

    // ---- Descriptors ----
    struct Region {
        uint64_t lo;
        uint64_t hi;
        size_t   index;
        bool     scale;
    };
    std::vector<Region> regions;
    regions.reserve(info.descs.size() * 2);

    std::unordered_map<std::string, size_t> by_name;
    by_name.reserve(info.descs.size());

    for (size_t i = 0; i < info.descs.size(); ++i) {
        const GossTensorDesc & d = info.descs[i];
        const std::string prefix = "descriptor[" + std::to_string(i) + "]";

        std::string name;
        if (!name_is_valid(d.name, name)) {
            add_issue(issues, "tensor.name",
                      prefix + ": name is empty, not null-terminated within 64 bytes, or non-printable");
            continue;
        }
        if (!by_name.emplace(name, i).second) {
            add_issue(issues, "tensor.duplicate", "duplicate tensor name '" + name + "'");
        }
        if (d.tier > static_cast<uint32_t>(GossTier::F32)) {
            add_issue(issues, "tensor.tier",
                      "tensor '" + name + "' has unknown tier " + std::to_string(d.tier));
            continue;
        }
        const auto tier = static_cast<GossTier>(d.tier);
        if (d.rows == 0u || d.cols == 0u) {
            add_issue(issues, "tensor.dims", "tensor '" + name + "' has a zero dimension");
            continue;
        }
        if (d.rows > options.limits.max_dim || d.cols > options.limits.max_dim) {
            add_issue(issues, "tensor.dims", "tensor '" + name + "' dimensions exceed limits");
            continue;
        }
        if (options.check_descriptor_flags) {
            const uint32_t known = GOSS_FLAG_H1024_ROTATED | GOSS_FLAG_SCALE_GROUP_MAJOR |
                                   GOSS_FLAG_GDN_V_TILED | GOSS_FLAG_NORM_PLUS_ONE |
                                   GOSS_FLAG_VOCAB_SLICED | GOSS_FLAG_INT4_FULL_RANGE |
                                   GOSS_FLAG_NL4_LLOYD_I8;
            if ((d.flags & ~known) != 0u) {
                add_issue(issues, "tensor.flags", "tensor '" + name + "' has unknown flags");
            }
            if ((d.flags & GOSS_FLAG_INT4_FULL_RANGE) != 0u &&
                (d.flags & GOSS_FLAG_NL4_LLOYD_I8) != 0u) {
                add_issue(issues, "tensor.flags",
                          "tensor '" + name + "' sets both INT4_FULL_RANGE and NL4_LLOYD_I8");
            }
            if (h.version == GOSS_VERSION_V1 && (d.flags & GOSS_FLAG_NL4_LLOYD_I8) != 0u) {
                add_issue(issues, "tensor.flags",
                          "v1 tensor '" + name + "' cannot set NL4_LLOYD_I8");
            }
            if (tier == GossTier::W4_G256 && (d.flags & GOSS_FLAG_SCALE_GROUP_MAJOR) == 0u) {
                add_issue(issues, "tensor.flags",
                          "W4_G256 tensor '" + name + "' is missing SCALE_GROUP_MAJOR");
            }
            if ((d.flags & GOSS_FLAG_H1024_ROTATED) != 0u && h.h_block != 0u &&
                d.cols % h.h_block != 0u) {
                add_issue(issues, "tensor.flags",
                          "H1024_ROTATED tensor '" + name + "' has cols not divisible by h_block");
            }
            if ((d.flags & GOSS_FLAG_VOCAB_SLICED) != 0u && d.rows != h.vocab_size) {
                add_issue(issues, "tensor.flags",
                          "VOCAB_SLICED tensor '" + name + "' rows != vocab_size");
            }
        }

        uint64_t exp_data = 0;
        uint64_t exp_scale = 0;
        if (!expected_data_bytes_checked(tier, d.rows, d.cols, exp_data) ||
            !expected_scale_bytes_checked(tier, d.rows, d.cols, exp_scale)) {
            add_issue(issues, "tensor.arithmetic",
                      "tensor '" + name + "' payload size overflows or is not representable");
            continue;
        }
        if (d.data_bytes != exp_data) {
            add_issue(issues, "tensor.data_bytes",
                      "tensor '" + name + "' data_bytes " + std::to_string(d.data_bytes) +
                      " != expected " + std::to_string(exp_data));
        }
        if (d.scale_bytes != exp_scale) {
            add_issue(issues, "tensor.scale_bytes",
                      "tensor '" + name + "' scale_bytes " + std::to_string(d.scale_bytes) +
                      " != expected " + std::to_string(exp_scale));
        }

        uint64_t data_end = 0;
        if (d.data_offset % GOSS_PAYLOAD_ALIGN != 0u) {
            add_issue(issues, "tensor.data_align", "tensor '" + name + "' data_offset is misaligned");
        }
        if (d.data_offset < h.payload_offset) {
            add_issue(issues, "tensor.data_bounds",
                      "tensor '" + name + "' data_offset is inside the metadata region");
        }
        if (!checked_add_u64(d.data_offset, d.data_bytes, data_end) || data_end > file_size) {
            add_issue(issues, "tensor.data_bounds", "tensor '" + name + "' data region exceeds EOF");
        } else {
            regions.push_back({d.data_offset, data_end, i, false});
            info.max_data_end = std::max(info.max_data_end, data_end);
        }
        info.total_data_bytes += d.data_bytes;

        if (d.scale_bytes > 0u) {
            uint64_t scale_end = 0;
            if (d.scale_offset % GOSS_PAYLOAD_ALIGN != 0u) {
                add_issue(issues, "tensor.scale_align",
                          "tensor '" + name + "' scale_offset is misaligned");
            }
            if (d.scale_offset < h.payload_offset) {
                add_issue(issues, "tensor.scale_bounds",
                          "tensor '" + name + "' scale_offset is inside the metadata region");
            }
            if (!checked_add_u64(d.scale_offset, d.scale_bytes, scale_end) || scale_end > file_size) {
                add_issue(issues, "tensor.scale_bounds",
                          "tensor '" + name + "' scale region exceeds EOF");
            } else {
                regions.push_back({d.scale_offset, scale_end, i, true});
                info.min_scale_offset = std::min(info.min_scale_offset, d.scale_offset);
            }
            info.total_scale_bytes += d.scale_bytes;
        } else if (d.scale_offset != 0u) {
            add_issue(issues, "tensor.scale_offset",
                      "tensor '" + name + "' has scale_bytes==0 but scale_offset!=0");
        }

        if (name != "token_embd.weight") {
            info.gpu_resident_bytes += d.data_bytes + d.scale_bytes;
            info.gpu_resident_params += uint64_t(d.rows) * uint64_t(d.cols);
        }
    }

    // ---- Strict SoA separation: every scale region after every data region ----
    if (info.min_scale_offset != std::numeric_limits<uint64_t>::max() &&
        info.min_scale_offset < info.max_data_end) {
        add_issue(issues, "payload.soa",
                  "scale region starts before the data region ends (" +
                  std::to_string(info.min_scale_offset) + " < " +
                  std::to_string(info.max_data_end) + ")");
    }

    // ---- Overlap ----
    std::sort(regions.begin(), regions.end(), [](const Region & a, const Region & b) {
        if (a.lo != b.lo) return a.lo < b.lo;
        return a.hi < b.hi;
    });
    for (size_t i = 1; i < regions.size(); ++i) {
        if (regions[i].lo < regions[i - 1].hi) {
            const std::string a(regions[i - 1].index < info.descs.size()
                                    ? info.descs[regions[i - 1].index].name : "?");
            const std::string b(regions[i].index < info.descs.size()
                                    ? info.descs[regions[i].index].name : "?");
            add_issue(issues, "payload.overlap",
                      "overlapping payload regions for '" + a + "' and '" + b + "'");
            break;
        }
    }

    // ---- Required tensor inventory and expected shapes ----
    if (options.check_required_inventory) {
        std::vector<ExpectedTensor> expected;
        const uint64_t n = uint64_t(h.n_layers) * 21ull + 3ull;
        if (n < (1ull << 20)) expected.reserve(static_cast<size_t>(n));
        build_inventory(h, expected);

        for (const auto & e : expected) {
            auto it = by_name.find(e.name);
            if (it == by_name.end()) {
                add_issue(issues, "inventory.missing", "missing required tensor '" + e.name + "'");
                continue;
            }
            const GossTensorDesc & d = info.descs[it->second];
            const bool tier_ok = (e.tier == std::numeric_limits<uint32_t>::max())
                ? (d.tier == static_cast<uint32_t>(GossTier::W8_ROW) ||
                   d.tier == static_cast<uint32_t>(GossTier::W4_G256))
                : (d.tier == e.tier);
            if (!tier_ok) {
                add_issue(issues, "inventory.tier",
                          "tensor '" + e.name + "' has tier " + std::to_string(d.tier) +
                          ", expected " + (e.tier == std::numeric_limits<uint32_t>::max()
                                              ? std::string("W8_ROW or W4_G256")
                                              : std::string(tier_name(e.tier))));
            }
            if (d.rows != e.rows || d.cols != e.cols) {
                add_issue(issues, "inventory.shape",
                          "tensor '" + e.name + "' has shape [" + std::to_string(d.rows) + ", " +
                          std::to_string(d.cols) + "], expected [" + std::to_string(e.rows) + ", " +
                          std::to_string(e.cols) + "]");
            }
            if ((d.flags & e.required_flags) != e.required_flags) {
                add_issue(issues, "inventory.flags",
                          "tensor '" + e.name + "' is missing required flags");
            }
            if (h.version == GOSS_VERSION_V2) {
                if (e.name.rfind("blk.", 0) == 0 &&
                    d.tier == static_cast<uint32_t>(GossTier::W4_G256)) {
                    const bool is_nl4 = (d.flags & GOSS_FLAG_NL4_LLOYD_I8) != 0u;
                    const bool is_w4  = (d.flags & GOSS_FLAG_INT4_FULL_RANGE) != 0u;
                    if (h.trunk_encoding == static_cast<uint32_t>(GossTrunkEncoding::Nl4I8G256)) {
                        if (!is_nl4 || is_w4) {
                            add_issue(issues, "inventory.trunk_encoding",
                                      "v2 Nl4I8G256 trunk tensor '" + e.name +
                                      "' must set NL4_LLOYD_I8 and clear INT4_FULL_RANGE");
                        }
                    } else if (h.trunk_encoding == static_cast<uint32_t>(GossTrunkEncoding::SymW4G256)) {
                        if (!is_w4 || is_nl4) {
                            add_issue(issues, "inventory.trunk_encoding",
                                      "v2 SymW4G256 trunk tensor '" + e.name +
                                      "' must set INT4_FULL_RANGE and clear NL4_LLOYD_I8");
                        }
                    }
                }
                if (e.name == "output.weight") {
                    if (d.tier != h.head_tier || d.flags != h.head_flags) {
                        add_issue(issues, "inventory.head_meta",
                                  "v2 output.weight tier/flags do not match header head_tier/head_flags");
                    }
                }
            }
        }
    }

    return issues.empty();
}

inline bool validate_container_file(const std::string & path,
                                    const ValidationOptions & options,
                                    ContainerInfo & info,
                                    std::vector<ValidationIssue> & issues) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        issues.push_back({"file.open", "cannot open " + path + ": " + std::strerror(errno)});
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        issues.push_back({"file.stat", "fstat failed: " + std::string(std::strerror(errno))});
        ::close(fd);
        return false;
    }
    const bool ok = validate_container_fd(fd, static_cast<uint64_t>(st.st_size), options, info, issues);
    ::close(fd);
    return ok;
}

inline std::string format_issues(const std::vector<ValidationIssue> & issues, size_t max_lines = 0) {
    std::string out;
    const size_t n = (max_lines == 0 || issues.size() <= max_lines) ? issues.size() : max_lines;
    for (size_t i = 0; i < n; ++i) {
        out += "  [" + issues[i].code + "] " + issues[i].message + "\n";
    }
    if (n < issues.size()) {
        out += "  ... " + std::to_string(issues.size() - n) + " more issue(s)\n";
    }
    return out;
}

} // namespace goss
