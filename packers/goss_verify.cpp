// SPDX-License-Identifier: MIT

// =============================================================================
// goss_verify.cpp — Zero-dependency C++20 pread() Verifier for .goss / .sf1 files
//
// Verifies:
//   1. Header magic ("GOSS" or legacy "SF1\0"), version, geometry, total file
//      size, and 256B alignment.
//   2. Full FIPS 180-4 SHA-256 over (zeroed-hash header || dir || token_remap).
//   3. All tensor descriptors: bounds, expected byte lengths, 256B alignment,
//      non-overlapping SoA data & scale regions, and monotonic token_remap.
//   4. Numerical spot-check of dequantized W4_G256 (and W8_ROW / F16 / F32)
//      tensors against reference BF16 (+ optional H_1024) from safetensors.
//
// Build: g++ -O2 -std=c++20 -Wall -Wextra -Werror -I../include goss_verify.cpp -o ../bin/goss-verify
// =============================================================================

#include "goss_format.h"
#include "goss_validate.h"
#include "goss2_trunk_probe.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

// =============================================================================
// POSIX pread() helper + IEEE-754 FP16 / BF16 conversions
// =============================================================================
bool pread_all(int fd, void * dst, size_t len, uint64_t offset) {
    auto * p = static_cast<uint8_t *>(dst);
    size_t done = 0;
    while (done < len) {
        ssize_t n = ::pread(fd, p + done, len - done, static_cast<off_t>(offset + done));
        if (n <= 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            u = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline int sign_extend_i4(int32_t word, int nibble_idx) {
    int shift = nibble_idx * 4;
    return static_cast<int32_t>(static_cast<uint32_t>(word) << (28 - shift)) >> 28;
}

void fwht_1024_row_inplace(float * row, uint32_t cols, uint32_t h_block, uint32_t h_seed) {
    for (uint32_t k = 0; k < cols; ++k) {
        row[k] *= goss::goss_sign(k, h_seed);
    }
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(h_block));
    for (uint32_t base = 0; base < cols; base += h_block) {
        for (uint32_t len = 1; len < h_block; len <<= 1) {
            for (uint32_t i = base; i < base + h_block; i += (len << 1)) {
                for (uint32_t j = 0; j < len; ++j) {
                    float a = row[i + j];
                    float b = row[i + j + len];
                    row[i + j] = a + b;
                    row[i + j + len] = a - b;
                }
            }
        }
        for (uint32_t i = base; i < base + h_block; ++i) {
            row[i] *= inv_sqrt;
        }
    }
}

// =============================================================================
// Minimal Safetensors Index & BF16 Row Reader (zero external dependencies)
// =============================================================================
bool load_file_string(const std::string & path, std::string & out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    std::ostringstream ss;
    ss << ifs.rdbuf();
    out = ss.str();
    return true;
}

bool find_json_string_value(const std::string & json, const std::string & key, std::string & out) {
    std::string needle = "\"" + key + "\"";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + needle.size());
    if (pos == std::string::npos) return false;
    size_t q1 = json.find('"', pos + 1);
    if (q1 == std::string::npos) return false;
    size_t q2 = json.find('"', q1 + 1);
    if (q2 == std::string::npos) return false;
    out = json.substr(q1 + 1, q2 - q1 - 1);
    return true;
}

bool find_safetensor_offsets(const std::string & hdr_json, const std::string & key, uint64_t & o0, uint64_t & o1) {
    std::string needle = "\"" + key + "\"";
    size_t pos = hdr_json.find(needle);
    if (pos == std::string::npos) return false;
    size_t dopos = hdr_json.find("\"data_offsets\"", pos + needle.size());
    if (dopos == std::string::npos) return false;
    size_t lb = hdr_json.find('[', dopos);
    size_t cm = hdr_json.find(',', lb);
    size_t rb = hdr_json.find(']', cm);
    if (lb == std::string::npos || cm == std::string::npos || rb == std::string::npos) return false;
    o0 = std::stoull(hdr_json.substr(lb + 1, cm - lb - 1));
    o1 = std::stoull(hdr_json.substr(cm + 1, rb - cm - 1));
    return true;
}

bool read_bf16_rows_from_safetensors(
    const std::string & bf16_dir,
    const std::string & index_json,
    const std::string & hf_name,
    uint32_t cols,
    const std::vector<uint32_t> & row_indices,
    std::vector<float> & out_f32
) {
    std::string shard_rel;
    if (!find_json_string_value(index_json, hf_name, shard_rel)) {
        std::fprintf(stderr, "  [ERR] HF tensor '%s' not found in index\n", hf_name.c_str());
        return false;
    }
    std::string shard_path = bf16_dir + "/" + shard_rel;
    int fd = ::open(shard_path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "  [ERR] Failed to open shard %s\n", shard_path.c_str());
        return false;
    }
    uint64_t hdr_len = 0;
    if (!pread_all(fd, &hdr_len, 8, 0)) { ::close(fd); return false; }
    std::string hdr_json(hdr_len, '\0');
    if (!pread_all(fd, hdr_json.data(), hdr_len, 8)) { ::close(fd); return false; }

    uint64_t o0 = 0, o1 = 0;
    if (!find_safetensor_offsets(hdr_json, hf_name, o0, o1)) {
        ::close(fd);
        std::fprintf(stderr, "  [ERR] data_offsets missing for '%s'\n", hf_name.c_str());
        return false;
    }
    uint64_t base = 8ull + hdr_len + o0;
    out_f32.resize(row_indices.size() * cols);
    std::vector<uint16_t> raw_row(cols);
    for (size_t i = 0; i < row_indices.size(); ++i) {
        uint64_t row_off = base + uint64_t(row_indices[i]) * cols * 2ull;
        if (!pread_all(fd, raw_row.data(), cols * 2ull, row_off)) {
            ::close(fd);
            return false;
        }
        for (uint32_t c = 0; c < cols; ++c) {
            out_f32[i * cols + c] = bf16_to_fp32(raw_row[c]);
        }
    }
    ::close(fd);
    return true;
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c) & 0xFFu);
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

struct ErrStats {
    double rel_err = 0.0;
    double max_abs = 0.0;
    double cosine  = 0.0;
};

ErrStats compute_err(const std::vector<float> & ref, const std::vector<float> & got) {
    double err2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0, max_a = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double r = ref[i], g = got[i];
        double d = g - r;
        err2 += d * d;
        ref2 += r * r;
        got2 += g * g;
        dot  += r * g;
        max_a = std::max(max_a, std::abs(d));
    }
    ErrStats st;
    st.rel_err = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    st.max_abs = max_a;
    st.cosine  = (ref2 > 0.0 && got2 > 0.0) ? (dot / std::sqrt(ref2 * got2)) : 1.0;
    return st;
}

// Reorder a single GDN out_proj row's columns: grouped (16, 3, 128) -> tiled (3, 16, 128)
void reorder_gdn_cols_row(std::vector<float> & row, uint32_t n_k, uint32_t n_v_per_k, uint32_t head_dim) {
    std::vector<float> tmp(row.size());
    for (uint32_t vp = 0; vp < n_v_per_k; ++vp) {
        for (uint32_t kh = 0; kh < n_k; ++kh) {
            uint32_t dst_h = vp * n_k + kh;
            uint32_t src_h = kh * n_v_per_k + vp;
            std::memcpy(tmp.data() + dst_h * head_dim, row.data() + src_h * head_dim, head_dim * sizeof(float));
        }
    }
    row.swap(tmp);
}

bool spot_check_tensor(
    int fd,
    const goss::GossHeader & hdr,
    const goss::GossTensorDesc & desc,
    const std::vector<uint32_t> & remap,
    const std::string & bf16_dir,
    const std::string & index_json,
    const std::string & hf_name,
    uint32_t sample_rows
) {
    const uint32_t M = desc.rows;
    const uint32_t K = desc.cols;
    const uint32_t R = std::min(sample_rows, M);

    // Build source row indices in BF16 safetensors
    std::vector<uint32_t> src_rows(R);
    std::vector<uint32_t> model_rows(R);
    for (uint32_t i = 0; i < R; ++i) {
        uint32_t r = (R == M) ? i : static_cast<uint32_t>((uint64_t(i) * M) / R);
        model_rows[i] = r;
        src_rows[i] = ((desc.flags & goss::GOSS_FLAG_VOCAB_SLICED) != 0) ? remap[r] : r;
    }

    // Load reference BF16 rows
    std::vector<float> ref;
    if (K == 1) {
        std::vector<uint32_t> zero_row = {0};
        if (!read_bf16_rows_from_safetensors(bf16_dir, index_json, hf_name, M, zero_row, ref)) return false;
        if ((desc.flags & goss::GOSS_FLAG_NORM_PLUS_ONE) != 0) {
            for (float & v : ref) v += 1.0f;
        }
        std::vector<float> sub(R);
        for (uint32_t i = 0; i < R; ++i) sub[i] = ref[model_rows[i]];
        ref.swap(sub);
    } else {
        if (!read_bf16_rows_from_safetensors(bf16_dir, index_json, hf_name, K, src_rows, ref)) return false;
        if ((desc.flags & goss::GOSS_FLAG_GDN_V_TILED) != 0 && std::string(desc.name).find(".ssm_out.") != std::string::npos) {
            const uint32_t n_k = hdr.ssm_n_group;
            const uint32_t n_v_per_k = hdr.ssm_dt_rank / n_k;
            for (uint32_t i = 0; i < R; ++i) {
                std::vector<float> row(ref.begin() + i * K, ref.begin() + (i + 1) * K);
                reorder_gdn_cols_row(row, n_k, n_v_per_k, hdr.ssm_d_state);
                std::memcpy(ref.data() + i * K, row.data(), K * sizeof(float));
            }
        }
        if ((desc.flags & goss::GOSS_FLAG_H1024_ROTATED) != 0) {
            for (uint32_t i = 0; i < R; ++i) {
                fwht_1024_row_inplace(ref.data() + i * K, K, hdr.h_block, hdr.h_seed);
            }
        }
    }

    // Read & dequantize sampled rows via pread()
    std::vector<float> got(R * K, 0.0f);
    const auto tier = static_cast<goss::GossTier>(desc.tier);

    if (tier == goss::GossTier::W4_G256) {
        const uint32_t K8 = K / 8u;
        const uint32_t ngrp = K / goss::GOSS_W4_GROUP_SIZE;
        std::vector<int32_t> packed_row(K8);
        std::vector<uint16_t> grp_scales(ngrp);
        for (uint32_t i = 0; i < R; ++i) {
            const uint32_t r = model_rows[i];
            if (!pread_all(fd, packed_row.data(), K8 * 4ull, desc.data_offset + uint64_t(r) * K8 * 4ull)) {
                return false;
            }
            for (uint32_t g = 0; g < ngrp; ++g) {
                uint64_t sc_off = desc.scale_offset + (uint64_t(g) * M + r) * 2ull;
                if (!pread_all(fd, &grp_scales[g], 2ull, sc_off)) return false;
            }
            for (uint32_t k = 0; k < K; ++k) {
                int q = sign_extend_i4(packed_row[k >> 3], static_cast<int>(k & 7u));
                float s = fp16_to_fp32(grp_scales[k >> 8]);
                got[i * K + k] = s * static_cast<float>(q);
            }
        }
    } else if (tier == goss::GossTier::W8_ROW) {
        std::vector<int8_t> q_row(K);
        for (uint32_t i = 0; i < R; ++i) {
            const uint32_t r = model_rows[i];
            float sc = 0.0f;
            if (!pread_all(fd, q_row.data(), K, desc.data_offset + uint64_t(r) * K)) return false;
            if (!pread_all(fd, &sc, 4ull, desc.scale_offset + uint64_t(r) * 4ull)) return false;
            for (uint32_t k = 0; k < K; ++k) {
                got[i * K + k] = sc * static_cast<float>(q_row[k]);
            }
        }
    } else if (tier == goss::GossTier::F16) {
        std::vector<uint16_t> f16_row(K);
        for (uint32_t i = 0; i < R; ++i) {
            const uint32_t r = model_rows[i];
            if (!pread_all(fd, f16_row.data(), K * 2ull, desc.data_offset + uint64_t(r) * K * 2ull)) return false;
            for (uint32_t k = 0; k < K; ++k) got[i * K + k] = fp16_to_fp32(f16_row[k]);
        }
    } else if (tier == goss::GossTier::F32) {
        for (uint32_t i = 0; i < R; ++i) {
            const uint32_t r = model_rows[i];
            if (!pread_all(fd, got.data() + i * K, K * 4ull, desc.data_offset + uint64_t(r) * K * 4ull)) return false;
        }
    } else {
        std::fprintf(stderr, "  [ERR] Unsupported spot-check tier %u\n", desc.tier);
        return false;
    }

    ErrStats st = compute_err(ref, got);
    double max_allowed = 0.16;
    if (tier == goss::GossTier::W8_ROW) max_allowed = 0.025;
    else if (tier == goss::GossTier::F16) max_allowed = 0.002;
    else if (tier == goss::GossTier::F32) max_allowed = 1e-6;

    const char * rot_tag = ((desc.flags & goss::GOSS_FLAG_H1024_ROTATED) != 0) ? "H1024" : "unrot";
    bool pass = (st.rel_err <= max_allowed) && std::isfinite(st.rel_err);
    std::printf("  [%-4s] %-32s %-7s %-5s (%u/%u rows) | RelErr = %.6f | CosSim = %.6f | MaxAbs = %.6f\n",
                pass ? "PASS" : "FAIL",
                desc.name,
                goss::tier_name(desc.tier),
                rot_tag,
                R, M,
                st.rel_err,
                st.cosine,
                st.max_abs);
    return pass;
}

} // namespace

int main(int argc, char ** argv) {
    std::string model_path;
    std::string bf16_dir;
    std::string manifest_path;
    uint32_t sample_rows = 64;
    bool full_sha256 = false;
    bool no_inventory = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bf16-dir" && i + 1 < argc) {
            bf16_dir = argv[++i];
        } else if (a == "--sample-rows" && i + 1 < argc) {
            sample_rows = static_cast<uint32_t>(std::stoul(argv[++i]));
        } else if (a == "--full-sha256") {
            full_sha256 = true;
        } else if (a == "--emit-manifest" && i + 1 < argc) {
            manifest_path = argv[++i];
        } else if (a == "--no-inventory") {
            no_inventory = true;
        } else if (a == "-h" || a == "--help") {
            std::printf("Usage: %s <file.goss|file.sf1> [--bf16-dir <dir>] [--sample-rows N]\n"
                        "       [--full-sha256] [--emit-manifest <path>] [--no-inventory]\n\n"
                        "  --full-sha256     hash the complete file (weights included);\n"
                        "                    independent of the header's metadata digest\n"
                        "  --emit-manifest   write a JSON reproducibility manifest\n"
                        "  --no-inventory    skip the required-tensor inventory check\n",
                        argv[0]);
            return 0;
        } else if (model_path.empty()) {
            model_path = a;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return 2;
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "Usage: %s <file.goss|file.sf1> [--bf16-dir <dir>] [--sample-rows N]\n",
                     argv[0]);
        return 2;
    }

    int fd = ::open(model_path.c_str(), O_RDONLY);
    if (fd < 0) {
        std::perror("open(.goss)");
        return 1;
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        std::perror("fstat");
        ::close(fd);
        return 1;
    }
    const uint64_t actual_size = static_cast<uint64_t>(st.st_size);

    // One authoritative structural validator, shared with the runtime loader.
    // It never allocates from unbounded header values and never touches HIP.
    goss::ValidationOptions vopt;
    vopt.check_header_digest = true;
    vopt.check_required_inventory = !no_inventory;
    goss::ContainerInfo info;
    std::vector<goss::ValidationIssue> issues;
    const bool structural_ok = goss::validate_container_fd(fd, actual_size, vopt, info, issues);
    if (!structural_ok) {
        std::fprintf(stderr, "=== goss-verify Structural Audit ===\n");
        std::fprintf(stderr, "  File   : %s (%llu B)\n", model_path.c_str(),
                     (unsigned long long)actual_size);
        std::fprintf(stderr, "  Result : REJECTED\n");
        std::fprintf(stderr, "%s", goss::format_issues(issues, 40).c_str());
        ::close(fd);
        std::printf("\n[RESULT] VERIFICATION FAILED\n");
        return 1;
    }

    const goss::GossHeader & hdr = info.header;
    const std::vector<goss::GossTensorDesc> & dir = info.descs;
    const std::vector<uint32_t> & remap = info.remap;
    bool ok = true;

    std::array<uint8_t, 32> full_digest{};
    bool full_digest_ok = false;
    if (full_sha256) {
        std::string digest_err;
        full_digest_ok = goss::sha256_fd(fd, actual_size, full_digest, digest_err);
        if (!full_digest_ok) {
            std::fprintf(stderr, "[FAIL] Full-file SHA-256 failed: %s\n", digest_err.c_str());
            ok = false;
        }
    }

    const char * magic_label = (std::memcmp(hdr.magic, goss::GOSS_MAGIC, 4) == 0) ? "GOSS" : "SF1\\0";

    goss2::GossFileProbeInfo probe_info{};
    std::string probe_err;
    const bool probe_ok = goss2::probe_goss_file_info(model_path, probe_info, &probe_err);
    if (!probe_ok) {
        std::fprintf(stderr, "[FAIL] Trunk probe failed: %s\n", probe_err.c_str());
        ok = false;
    }
    const char * trunk_label = probe_ok ? goss2::detected_trunk_name(probe_info.trunk)
                                        : goss::trunk_encoding_name(hdr.trunk_encoding);

    // Check optional v2 payload_sha256 when --full-sha256 is requested and non-zero
    bool has_payload_sha = false;
    for (uint8_t b : hdr.payload_sha256) {
        if (b != 0u) { has_payload_sha = true; break; }
    }
    if (hdr.version >= goss::GOSS_VERSION_V2 && full_sha256 && has_payload_sha) {
        std::array<uint8_t, 32> computed_payload{};
        std::string payload_err;
        const uint64_t payload_bytes = hdr.file_bytes - hdr.payload_offset;
        if (!goss::sha256_fd_range(fd, hdr.payload_offset, payload_bytes, computed_payload, payload_err)) {
            std::fprintf(stderr, "[FAIL] Payload SHA-256 read failed: %s\n", payload_err.c_str());
            ok = false;
        } else if (std::memcmp(computed_payload.data(), hdr.payload_sha256, 32) != 0) {
            std::fprintf(stderr, "[FAIL] v2 payload_sha256 MISMATCH (expected %s, computed %s)\n",
                         goss::hex32(hdr.payload_sha256).c_str(),
                         goss::hex32(computed_payload.data()).c_str());
            ok = false;
        }
    }

    std::printf("=== goss-verify Structural Audit ===\n");
    std::printf("  File           : %s (%llu B, %.2f MiB)\n", model_path.c_str(),
                (unsigned long long)actual_size, double(actual_size) / (1024.0 * 1024.0));
    std::printf("  Header         : magic=%s ver=%u D=%u FF=%u L=%u V=%u/%u H_block=%u H_seed=%u\n",
                magic_label, hdr.version, hdr.d_model, hdr.d_ff, hdr.n_layers, hdr.vocab_size,
                hdr.orig_vocab_size, hdr.h_block, hdr.h_seed);
    std::printf("  Trunk          : %s (header=%s, probe=%s, nib8=%u, nib15=%u)\n",
                trunk_label,
                goss::trunk_encoding_name(hdr.trunk_encoding),
                probe_ok ? goss2::detected_trunk_name(probe_info.trunk) : "error",
                probe_info.nib8, probe_info.nib15);
    if (hdr.version >= goss::GOSS_VERSION_V2) {
        std::printf("  V2 Geometry    : rope_dim=%u rope_theta=%.1f rms_eps=%.2e group=%u head=%s(flags=0x%x)\n",
                    hdr.rope_dim, hdr.rope_theta, hdr.rms_norm_eps, hdr.quant_group_size,
                    goss::tier_name(hdr.head_tier), hdr.head_flags);
    }
    std::printf("  Format digest  : %s (%s)\n", goss::hex32(info.computed_header_dir_sha256.data()).c_str(),
                info.header_dir_sha256_match ? "MATCH" : "MISMATCH");
    std::printf("                   covers header + directory + token_remap only, NOT the weight payload\n");
    if (full_sha256) {
        std::printf("  Full-file SHA  : %s%s\n",
                    full_digest_ok ? goss::hex32(full_digest.data()).c_str() : "unavailable",
                    full_digest_ok ? " (covers every byte of the container)" : "");
    } else {
        std::printf("  Full-file SHA  : not computed (pass --full-sha256)\n");
    }
    std::printf("  Offsets (256B) : dir=%llu remap=%llu payload=%llu scale_start=%llu (ALL ALIGNED)\n",
                (unsigned long long)hdr.dir_offset, (unsigned long long)hdr.remap_offset,
                (unsigned long long)hdr.payload_offset,
                (unsigned long long)(info.min_scale_offset == UINT64_MAX ? 0ull : info.min_scale_offset));
    std::printf("  Tensors        : %u verified | data=%.2f MiB | scales=%.2f MiB | SoA=OK | overlaps=0\n",
                hdr.tensor_count,
                double(info.total_data_bytes) / (1024.0 * 1024.0),
                double(info.total_scale_bytes) / (1024.0 * 1024.0));
    std::printf("  Inventory      : %s\n", no_inventory ? "SKIPPED (--no-inventory)" : "PASS");
    if (info.gpu_resident_params > 0) {
        std::printf("  GPU Resident   : %.4f bpw (%llu params)\n",
                    double(info.gpu_resident_bytes) * 8.0 / double(info.gpu_resident_params),
                    (unsigned long long)info.gpu_resident_params);
    }

    std::unordered_map<std::string, size_t> name_to_idx;
    name_to_idx.reserve(dir.size());
    for (size_t i = 0; i < dir.size(); ++i) {
        name_to_idx.emplace(std::string(dir[i].name), i);
    }

    if (!manifest_path.empty()) {
        std::ofstream mf(manifest_path, std::ios::binary | std::ios::trunc);
        if (!mf) {
            std::fprintf(stderr, "[FAIL] Cannot open manifest output: %s\n", manifest_path.c_str());
            ok = false;
        } else {
            mf << "{\n";
            mf << "  \"file\": \"" << json_escape(model_path) << "\",\n";
            mf << "  \"file_bytes\": " << actual_size << ",\n";
            mf << "  \"format_version\": " << hdr.version << ",\n";
            mf << "  \"trunk_encoding\": \"" << json_escape(trunk_label) << "\",\n";
            mf << "  \"d_model\": " << hdr.d_model << ",\n";
            mf << "  \"d_ff\": " << hdr.d_ff << ",\n";
            mf << "  \"n_layers\": " << hdr.n_layers << ",\n";
            mf << "  \"vocab_size\": " << hdr.vocab_size << ",\n";
            mf << "  \"orig_vocab_size\": " << hdr.orig_vocab_size << ",\n";
            mf << "  \"tensor_count\": " << hdr.tensor_count << ",\n";
            mf << "  \"header_dir_sha256\": \"" << goss::hex32(info.computed_header_dir_sha256.data()) << "\",\n";
            mf << "  \"header_dir_sha256_scope\": \"header+directory+token_remap; excludes weights\",\n";
            mf << "  \"full_file_sha256\": ";
            if (full_sha256 && full_digest_ok) {
                mf << "\"" << goss::hex32(full_digest.data()) << "\",\n";
            } else {
                mf << "null,\n";
            }
            mf << "  \"full_file_sha256_scope\": \"every byte of the container\",\n";
            mf << "  \"data_bytes\": " << info.total_data_bytes << ",\n";
            mf << "  \"scale_bytes\": " << info.total_scale_bytes << ",\n";
            mf << "  \"gpu_resident_bytes\": " << info.gpu_resident_bytes << ",\n";
            mf << "  \"gpu_resident_params\": " << info.gpu_resident_params << "\n";
            mf << "}\n";
            if (!mf) {
                std::fprintf(stderr, "[FAIL] Failed writing manifest: %s\n", manifest_path.c_str());
                ok = false;
            }
        }
    }

    // 6. Optional numerical spot-check against BF16 safetensors
    if (!bf16_dir.empty()) {
        if (probe_ok && probe_info.trunk == goss2::DetectedTrunk::Nl4I8G256) {
            std::printf("\n=== Numerical Spot-Check vs BF16 ===\n");
            std::printf("  [SKIP] Nl4I8G256 trunk is GPTQ-calibrated Lloyd-Max INT8 (not RTN SymW4); skipping RTN spot-check.\n");
        } else {
            std::string index_json;
            if (!load_file_string(bf16_dir + "/model.safetensors.index.json", index_json)) {
                std::fprintf(stderr, "[FAIL] Cannot read %s/model.safetensors.index.json\n", bf16_dir.c_str());
                ::close(fd);
                return 1;
            }
            std::printf("\n=== Numerical Spot-Check vs BF16 + H_%u ===\n", hdr.h_block);
            struct CheckPair { std::string goss_name; std::string hf_name; };
            std::vector<CheckPair> checks = {
                {"blk.0.ffn_gate.weight",  "model.language_model.layers.0.mlp.gate_proj.weight"},
                {"blk.0.ffn_down.weight",  "model.language_model.layers.0.mlp.down_proj.weight"},
                {"blk.0.ssm_out.weight",   "model.language_model.layers.0.linear_attn.out_proj.weight"},
                {"blk.0.attn_norm.weight", "model.language_model.layers.0.input_layernorm.weight"},
                {"blk.1.ffn_up.weight",    "model.language_model.layers.1.mlp.up_proj.weight"},
                {"blk.3.attn_q.weight",    "model.language_model.layers.3.self_attn.q_proj.weight"},
                {"output_norm.weight",     "model.language_model.norm.weight"},
                {"output.weight",          "lm_head.weight"},
                {"token_embd.weight",      "model.language_model.embed_tokens.weight"},
            };
            int checked = 0;
            for (const auto & cp : checks) {
                auto it = name_to_idx.find(cp.goss_name);
                if (it == name_to_idx.end()) continue;
                bool pass = spot_check_tensor(fd, hdr, dir[it->second], remap, bf16_dir, index_json, cp.hf_name, sample_rows);
                ok &= pass;
                checked++;
            }
            if (checked == 0) {
                std::fprintf(stderr, "[FAIL] Zero spot-check tensors matched!\n");
                ok = false;
            }
        }
    }

    ::close(fd);
    std::printf("\n[RESULT] %s\n", ok ? "ALL CHECKS PASSED" : "VERIFICATION FAILED");
    return ok ? 0 : 1;
}
