// SPDX-License-Identifier: MIT

// =============================================================================
// goss_container_test.cpp — zero-GPU malformed-container regression tests
//
// Builds a tiny, structurally valid .goss container in a temporary directory,
// then mutates one field at a time. Every case asserts that the authoritative
// validator rejects the container with a specific issue code using the exact
// option set the runtime loader uses. No model download, no HIP, no GPU.
//
// The fixture is deliberately tiny (vocabulary 8, one GDN layer). It is not
// numerically meaningful; it exists only to exercise the container contract.
// =============================================================================

#include "goss_validate.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

namespace {

using goss::GossHeader;
using goss::GossTensorDesc;
using goss::GossTier;

struct Fixture {
    GossHeader header{};
    std::vector<GossTensorDesc> descs;
    std::vector<uint32_t> remap;
    std::vector<uint8_t> bytes;

    void refresh_digest() {
        GossHeader zero = header;
        std::memset(zero.header_dir_sha256, 0, sizeof(zero.header_dir_sha256));
        goss::Sha256 sha;
        sha.update(&zero, sizeof(zero));
        sha.update(descs.data(), descs.size() * sizeof(GossTensorDesc));
        sha.update(remap.data(), remap.size() * sizeof(uint32_t));
        const auto d = sha.finalize();
        std::memcpy(header.header_dir_sha256, d.data(), d.size());
    }
};

GossTensorDesc& by_name(Fixture& f, const std::string& name) {
    for (auto& d : f.descs) {
        if (name == d.name) return d;
    }
    std::fprintf(stderr, "fixture bug: no tensor %s\n", name.c_str());
    std::exit(2);
}

GossHeader base_header() {
    GossHeader h{};
    std::memcpy(h.magic, goss::GOSS_MAGIC, 4);
    h.version = goss::GOSS_VERSION;
    h.d_model = 1024;
    h.d_ff = 2048;
    h.n_layers = 1;
    h.vocab_size = 8;
    h.orig_vocab_size = 16;
    h.h_block = goss::GOSS_DEFAULT_H_BLOCK;
    h.h_seed = 0;
    h.flags = goss::GOSS_HDR_FLAG_SOA_SPLIT | goss::GOSS_HDR_FLAG_GDN_V_TILED;
    h.orig_vocab_size = 16;
    h.full_attn_interval = 4;
    h.ssm_d_state = 64;
    h.ssm_n_group = 2;
    h.ssm_dt_rank = 8;
    h.ssm_d_conv = 4;
    h.head_dim = 64;
    h.n_heads = 2;
    h.n_kv_heads = 1;
    return h;
}

void add(Fixture& f, const char* name, GossTier tier, uint32_t flags,
         uint32_t rows, uint32_t cols) {
    GossTensorDesc d{};
    std::snprintf(d.name, sizeof(d.name), "%s", name);
    d.tier = static_cast<uint32_t>(tier);
    d.flags = flags;
    d.rows = rows;
    d.cols = cols;
    goss::expected_data_bytes_checked(tier, rows, cols, d.data_bytes);
    goss::expected_scale_bytes_checked(tier, rows, cols, d.scale_bytes);
    f.descs.push_back(d);
}

Fixture make_valid_fixture() {
    Fixture f;
    f.header = base_header();
    f.remap = {0, 2, 4, 6, 8, 10, 12, 14};

    const uint32_t w4 = goss::GOSS_FLAG_SCALE_GROUP_MAJOR | goss::GOSS_FLAG_INT4_FULL_RANGE;

    add(f, "token_embd.weight", GossTier::F16, goss::GOSS_FLAG_VOCAB_SLICED, 8, 1024);
    add(f, "blk.0.attn_norm.weight", GossTier::F32, goss::GOSS_FLAG_NORM_PLUS_ONE, 1024, 1);
    add(f, "blk.0.attn_qkv_gate.weight", GossTier::W4_G256, w4, 1280, 1024);
    add(f, "blk.0.ssm_beta_alpha.weight", GossTier::W4_G256, w4, 16, 1024);
    add(f, "blk.0.ssm_conv1d.weight", GossTier::F32, goss::GOSS_FLAG_NONE, 768, 4);
    add(f, "blk.0.ssm_a", GossTier::F32, goss::GOSS_FLAG_NONE, 8, 1);
    add(f, "blk.0.ssm_dt.bias", GossTier::F32, goss::GOSS_FLAG_NONE, 8, 1);
    add(f, "blk.0.ssm_norm.weight", GossTier::F32, goss::GOSS_FLAG_NONE, 64, 1);
    add(f, "blk.0.ssm_out.weight", GossTier::W4_G256, w4, 1024, 512);
    add(f, "blk.0.post_attention_norm.weight", GossTier::F32,
        goss::GOSS_FLAG_NORM_PLUS_ONE, 1024, 1);
    add(f, "blk.0.ffn_gate.weight", GossTier::W4_G256, w4, 2048, 1024);
    add(f, "blk.0.ffn_up.weight", GossTier::W4_G256, w4, 2048, 1024);
    add(f, "blk.0.ffn_down.weight", GossTier::W4_G256, w4, 1024, 2048);
    add(f, "output_norm.weight", GossTier::F32, goss::GOSS_FLAG_NORM_PLUS_ONE, 1024, 1);
    add(f, "output.weight", GossTier::W8_ROW, goss::GOSS_FLAG_VOCAB_SLICED, 8, 1024);

    f.header.tensor_count = static_cast<uint32_t>(f.descs.size());

    const uint64_t dir_off = goss::GOSS_HEADER_BYTES;
    const uint64_t remap_off = goss::align_up(dir_off + f.descs.size() * goss::GOSS_DESC_BYTES);
    const uint64_t payload_off = goss::align_up(remap_off + f.remap.size() * 4ull);

    f.header.dir_offset = dir_off;
    f.header.remap_offset = remap_off;
    f.header.payload_offset = payload_off;

    uint64_t cur = payload_off;
    for (auto& d : f.descs) {
        d.data_offset = cur;
        cur = goss::align_up(cur + d.data_bytes);
    }
    for (auto& d : f.descs) {
        if (d.scale_bytes > 0) {
            d.scale_offset = cur;
            cur = goss::align_up(cur + d.scale_bytes);
        } else {
            d.scale_offset = 0;
        }
    }
    f.header.file_bytes = goss::align_up(cur);
    f.bytes.assign(static_cast<size_t>(f.header.file_bytes), 0);
    f.refresh_digest();
    return f;
}

Fixture make_valid_v2_fixture(goss::GossTrunkEncoding enc) {
    Fixture f = make_valid_fixture();
    f.header.version = goss::GOSS_VERSION_V2;
    f.header.trunk_encoding = static_cast<uint32_t>(enc);
    f.header.rope_dim = 32;
    f.header.rope_theta = 10000000.0f;
    f.header.rms_norm_eps = 1e-6f;
    f.header.quant_group_size = goss::GOSS_W4_GROUP_SIZE;
    f.header.head_tier = static_cast<uint32_t>(GossTier::W8_ROW);
    f.header.head_flags = goss::GOSS_FLAG_VOCAB_SLICED;
    if (enc == goss::GossTrunkEncoding::Nl4I8G256) {
        for (auto& d : f.descs) {
            if (std::strncmp(d.name, "blk.", 4) == 0 &&
                d.tier == static_cast<uint32_t>(GossTier::W4_G256)) {
                d.flags &= ~goss::GOSS_FLAG_INT4_FULL_RANGE;
                d.flags |= goss::GOSS_FLAG_NL4_LLOYD_I8;
            }
        }
    }
    f.refresh_digest();
    return f;
}

std::vector<uint8_t> serialize(const Fixture& f) {
    std::vector<uint8_t> out = f.bytes;
    // Always make the on-disk size exactly what the header claims, so each test
    // isolates the defect it mutates instead of failing on a size mismatch.
    out.resize(static_cast<size_t>(f.header.file_bytes), 0);
    std::memcpy(out.data(), &f.header, sizeof(f.header));
    std::memcpy(out.data() + f.header.dir_offset, f.descs.data(),
                f.descs.size() * sizeof(GossTensorDesc));
    std::memcpy(out.data() + f.header.remap_offset, f.remap.data(),
                f.remap.size() * sizeof(uint32_t));
    return out;
}

bool write_fixture(const Fixture& f, const std::string& path) {
    const std::vector<uint8_t> out = serialize(f);
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    ofs.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    return static_cast<bool>(ofs);
}

struct Result {
    bool        rejected = false;
    std::string detail;
};

Result validate_path(const std::string& path) {
    goss::ContainerInfo info;
    std::vector<goss::ValidationIssue> issues;
    const bool ok = goss::validate_container_file(
        path, goss::loader_validation_options(), info, issues);
    Result r;
    r.rejected = !ok;
    r.detail = goss::format_issues(issues, 3);
    return r;
}

struct Case {
    std::string name;
    std::string expected_code;
    std::function<void(Fixture&)> mutate;
    bool refresh_digest = true;
    uint64_t truncate_bytes = 0;
};

int failures = 0;
int checks = 0;

void check(bool condition, const std::string& what) {
    ++checks;
    if (!condition) {
        std::fprintf(stderr, "  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

std::string sha_hex(const std::string& bytes) {
    goss::Sha256 sha;
    sha.update(bytes.data(), bytes.size());
    const auto d = sha.finalize();
    return goss::hex32(d.data());
}

void run_with_base(const std::string& dir, const Case& c, Fixture base) {
    c.mutate(base);
    if (c.refresh_digest) base.refresh_digest();

    const std::string path = dir + "/" + c.name + ".goss";
    if (!write_fixture(base, path)) {
        std::fprintf(stderr, "  [FAIL] %s: could not write fixture\n", c.name.c_str());
        ++failures;
        return;
    }
    if (c.truncate_bytes > 0) {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(path, ec);
        if (!ec && sz > c.truncate_bytes) {
            std::filesystem::resize_file(path, sz - c.truncate_bytes, ec);
        }
    }

    const Result r = validate_path(path);
    const bool code_ok = r.rejected && r.detail.find(c.expected_code) != std::string::npos;
    check(code_ok, c.name + " expected " + c.expected_code + (r.rejected ? "" : " (accepted!)") +
                       (r.rejected && !code_ok ? "\n" + r.detail : ""));
    std::printf("  [%s] %-34s -> %s\n", code_ok ? "PASS" : "FAIL", c.name.c_str(),
                code_ok ? c.expected_code.c_str() : "unexpected result");
    std::filesystem::remove(path);
}

void run(const std::string& dir, const Case& c) {
    run_with_base(dir, c, make_valid_fixture());
}

} // namespace

int main() {
    // SHA-256 known-answer tests (FIPS 180-4).
    check(sha_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "SHA-256 empty string");
    check(sha_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "SHA-256 'abc'");

    std::error_code ec;
    const std::filesystem::path tmp =
        std::filesystem::temp_directory_path(ec) / "goss-container-test";
    std::filesystem::remove_all(tmp, ec);
    std::filesystem::create_directories(tmp, ec);
    const std::string dir = tmp.string();

    // Positive control: the unmodified fixture must be accepted. Without this,
    // every rejection test below could pass for the wrong reason.
    {
        Fixture f = make_valid_fixture();
        const std::string path = dir + "/valid.goss";
        check(write_fixture(f, path), "write valid fixture");
        const Result r = validate_path(path);
        check(!r.rejected, "valid fixture accepted" + (r.rejected ? "\n" + r.detail : ""));
        std::printf("  [%s] %-34s -> accepted\n", r.rejected ? "FAIL" : "PASS", "valid_baseline");

        std::array<uint8_t, 32> full{};
        std::string err;
        check(goss::sha256_file(path, full, err), "full-file digest readable");
        const std::vector<uint8_t> serialized = serialize(f);
        goss::Sha256 probe;
        probe.update(serialized.data(), serialized.size());
        const auto probe_digest = probe.finalize();
        check(goss::hex32(full.data()) == goss::hex32(probe_digest.data()),
              "full-file digest covers every byte");

        // The format digest must NOT depend on the weight payload. Flip one
        // payload byte: the header digest stays valid, the full-file digest
        // changes. This is the exact distinction the documentation makes.
        Fixture mutated = f;
        mutated.bytes[static_cast<size_t>(f.header.payload_offset)] ^= 0x01u;
        const std::vector<uint8_t> mutated_bytes = serialize(mutated);
        goss::Sha256 mutated_probe;
        mutated_probe.update(mutated_bytes.data(), mutated_bytes.size());
        check(goss::hex32(full.data()) != goss::hex32(mutated_probe.finalize().data()),
              "full-file digest changes with one payload byte");
        const std::string mutated_path = dir + "/valid_payload_mutation.goss";
        check(write_fixture(mutated, mutated_path), "write payload-mutated fixture");
        const Result mutated_result = validate_path(mutated_path);
        check(!mutated_result.rejected, "format digest still accepts a payload mutation");
        std::filesystem::remove(mutated_path);
        std::filesystem::remove(path);
    }

    std::vector<Case> cases;

    cases.push_back({"bad_magic", "header.magic", [](Fixture& f) { f.header.magic[0] = 'X'; }});
    cases.push_back({"bad_version", "header.version", [](Fixture& f) { f.header.version = 99; }});
    cases.push_back({"zero_h_block", "header.h_block", [](Fixture& f) { f.header.h_block = 0; }});
    cases.push_back({"bad_h_block", "header.h_block", [](Fixture& f) { f.header.h_block = 512; }});
    cases.push_back({"zero_layers", "header.n_layers", [](Fixture& f) { f.header.n_layers = 0; }});
    cases.push_back({"zero_vocab", "header.vocab_size", [](Fixture& f) { f.header.vocab_size = 0; }});
    cases.push_back({"huge_tensors", "header.tensor_count",
                     [](Fixture& f) { f.header.tensor_count = 0xFFFFFFFFu; }});
    cases.push_back({"huge_vocab", "header.vocab_size",
                     [](Fixture& f) { f.header.vocab_size = 0xFFFFFFFFu; }});
    cases.push_back({"d_model_not_multiple", "header.d_model",
                     [](Fixture& f) { f.header.d_model = 1000; }});
    cases.push_back({"zero_d_ff", "header.d_ff", [](Fixture& f) { f.header.d_ff = 0; }});
    cases.push_back({"bad_n_kv_heads", "header.n_kv_heads",
                     [](Fixture& f) { f.header.n_kv_heads = 0; }});
    cases.push_back({"bad_dir_offset", "header.dir_offset",
                     [](Fixture& f) { f.header.dir_offset = 2048; }});
    cases.push_back({"bad_remap_offset", "header.remap_offset",
                     [](Fixture& f) { f.header.remap_offset += 256; }});
    cases.push_back({"bad_payload_offset", "header.payload_offset",
                     [](Fixture& f) { f.header.payload_offset += 256; }});
    cases.push_back({"truncated_file", "header.file_bytes", [](Fixture&) {}, true, 256});
    cases.push_back({"unknown_header_flag", "header.flags",
                     [](Fixture& f) { f.header.flags |= 0x80000000u; }});

    cases.push_back({"name_unterminated", "tensor.name", [](Fixture& f) {
        auto& d = by_name(f, "blk.0.ssm_a");
        std::memset(d.name, 'A', sizeof(d.name));
    }});
    cases.push_back({"name_nonprintable", "tensor.name", [](Fixture& f) {
        auto& d = by_name(f, "blk.0.ssm_a");
        d.name[0] = '\x01';
    }});
    cases.push_back({"duplicate_name", "tensor.duplicate", [](Fixture& f) {
        auto& d = by_name(f, "blk.0.ssm_a");
        std::snprintf(d.name, sizeof(d.name), "%s", "blk.0.ssm_norm.weight");
    }});
    cases.push_back({"bad_tier", "tensor.tier", [](Fixture& f) {
        by_name(f, "blk.0.ssm_a").tier = 99;
    }});
    cases.push_back({"zero_rows", "tensor.dims", [](Fixture& f) {
        by_name(f, "blk.0.ssm_a").rows = 0;
    }});
    cases.push_back({"huge_rows", "tensor.dims", [](Fixture& f) {
        by_name(f, "blk.0.ssm_a").rows = 0xFFFFFFFFu;
    }});
    cases.push_back({"cols_not_grouped", "tensor.arithmetic", [](Fixture& f) {
        auto& d = by_name(f, "blk.0.ffn_gate.weight");
        d.cols = 1000;
    }});
    cases.push_back({"data_bytes_mismatch", "tensor.data_bytes", [](Fixture& f) {
        by_name(f, "blk.0.ffn_gate.weight").data_bytes -= 256;
    }});
    cases.push_back({"scale_bytes_mismatch", "tensor.scale_bytes", [](Fixture& f) {
        by_name(f, "blk.0.ffn_gate.weight").scale_bytes -= 256;
    }});
    cases.push_back({"data_misaligned", "tensor.data_align", [](Fixture& f) {
        by_name(f, "blk.0.ffn_gate.weight").data_offset += 128;
    }});
    cases.push_back({"data_in_metadata", "tensor.data_bounds", [](Fixture& f) {
        auto& d = by_name(f, "blk.0.ffn_gate.weight");
        d.data_offset = 4096;
    }});
    cases.push_back({"scale_misaligned", "tensor.scale_align", [](Fixture& f) {
        auto& d = by_name(f, "blk.0.ffn_gate.weight");
        d.scale_offset += 128;
    }});
    cases.push_back({"scale_zero_with_offset", "tensor.scale_offset", [](Fixture& f) {
        auto& d = by_name(f, "blk.0.ssm_a");
        d.scale_offset = 8192;
    }});
    cases.push_back({"overlapping_tensors", "payload.overlap", [](Fixture& f) {
        const uint64_t off = by_name(f, "blk.0.ffn_gate.weight").data_offset;
        by_name(f, "blk.0.ffn_up.weight").data_offset = off;
    }});
    cases.push_back({"soa_violation", "payload.soa", [](Fixture& f) {
        auto& d = by_name(f, "blk.0.ffn_gate.weight");
        d.scale_offset = d.data_offset;
    }});
    cases.push_back({"unknown_tensor_flag", "tensor.flags", [](Fixture& f) {
        by_name(f, "blk.0.ffn_gate.weight").flags |= 0x80000000u;
    }});
    cases.push_back({"missing_scale_group_flag", "tensor.flags", [](Fixture& f) {
        by_name(f, "blk.0.ffn_gate.weight").flags &= ~goss::GOSS_FLAG_SCALE_GROUP_MAJOR;
    }});
    cases.push_back({"vocab_sliced_rows", "tensor.flags", [](Fixture& f) {
        by_name(f, "output.weight").rows = 7;
    }});

    cases.push_back({"remap_out_of_range", "remap.range", [](Fixture& f) { f.remap[3] = 16; }});
    cases.push_back({"remap_duplicate", "remap.order", [](Fixture& f) { f.remap[3] = f.remap[2]; }});

    cases.push_back({"missing_tensor", "inventory.missing", [](Fixture& f) {
        auto& d = by_name(f, "blk.0.ssm_conv1d.weight");
        std::snprintf(d.name, sizeof(d.name), "%s", "blk.0.ssm_conv1d.extra");
    }});
    cases.push_back({"wrong_inventory_shape", "inventory.shape", [](Fixture& f) {
        // Keep byte counts consistent so this is a pure inventory failure.
        auto& d = by_name(f, "blk.0.ssm_norm.weight");
        d.rows = 32;
        goss::expected_data_bytes_checked(static_cast<GossTier>(d.tier), d.rows, d.cols, d.data_bytes);
    }});
    cases.push_back({"wrong_inventory_tier", "inventory.tier", [](Fixture& f) {
        auto& d = by_name(f, "output.weight");
        d.tier = static_cast<uint32_t>(GossTier::F16);
        goss::expected_data_bytes_checked(GossTier::F16, d.rows, d.cols, d.data_bytes);
        goss::expected_scale_bytes_checked(GossTier::F16, d.rows, d.cols, d.scale_bytes);
        d.scale_offset = 0;
    }});
    cases.push_back({"missing_norm_flag", "inventory.flags", [](Fixture& f) {
        by_name(f, "output_norm.weight").flags &= ~goss::GOSS_FLAG_NORM_PLUS_ONE;
    }});

    cases.push_back({"digest_mismatch", "digest.header_dir", [](Fixture& f) {
        f.header.header_dir_sha256[0] ^= 0xFFu;
    }, false});
    cases.push_back({"truncated_payload", "tensor.scale_bounds", [](Fixture& f) {
        f.header.file_bytes -= 512;
    }});

    for (const auto& c : cases) {
        run(dir, c);
    }

    // Positive controls for .goss v2 (SymW4G256 and Nl4I8G256).
    for (auto enc : {goss::GossTrunkEncoding::SymW4G256, goss::GossTrunkEncoding::Nl4I8G256}) {
        Fixture fv2 = make_valid_v2_fixture(enc);
        const std::string name = std::string("valid_v2_") + goss::trunk_encoding_name(static_cast<uint32_t>(enc));
        const std::string path = dir + "/" + name + ".goss";
        check(write_fixture(fv2, path), "write " + name);
        const Result r = validate_path(path);
        check(!r.rejected, name + " accepted" + (r.rejected ? "\n" + r.detail : ""));
        std::printf("  [%s] %-34s -> accepted\n", r.rejected ? "FAIL" : "PASS", name.c_str());
        std::filesystem::remove(path);
    }

    // v1/v2 encoding & geometry rejection cases.
    run(dir, {"v1_nonzero_trunk_encoding", "header.trunk_encoding", [](Fixture& f) {
        f.header.trunk_encoding = static_cast<uint32_t>(goss::GossTrunkEncoding::SymW4G256);
    }});
    run(dir, {"v1_nl4_flag_forbidden", "tensor.flags", [](Fixture& f) {
        by_name(f, "blk.0.ffn_gate.weight").flags |= goss::GOSS_FLAG_NL4_LLOYD_I8;
    }});

    std::vector<Case> v2_cases;
    v2_cases.push_back({"v2_unspecified_trunk", "header.trunk_encoding", [](Fixture& f) {
        f.header.trunk_encoding = 0u;
    }});
    v2_cases.push_back({"v2_bad_quant_group", "header.quant_group_size", [](Fixture& f) {
        f.header.quant_group_size = 128u;
    }});
    v2_cases.push_back({"v2_bad_rope_dim", "header.rope_dim", [](Fixture& f) {
        f.header.rope_dim = 0u;
    }});
    v2_cases.push_back({"v2_bad_rope_theta", "header.rope_theta", [](Fixture& f) {
        f.header.rope_theta = -1.0f;
    }});
    v2_cases.push_back({"v2_bad_rms_eps", "header.rms_norm_eps", [](Fixture& f) {
        f.header.rms_norm_eps = 0.0f;
    }});
    v2_cases.push_back({"v2_both_w4_and_nl4_flags", "tensor.flags", [](Fixture& f) {
        by_name(f, "blk.0.ffn_gate.weight").flags |= goss::GOSS_FLAG_NL4_LLOYD_I8;
    }});
    v2_cases.push_back({"v2_w4_hdr_with_nl4_tensor", "inventory.trunk_encoding", [](Fixture& f) {
        auto& d = by_name(f, "blk.0.ffn_gate.weight");
        d.flags = (d.flags & ~goss::GOSS_FLAG_INT4_FULL_RANGE) | goss::GOSS_FLAG_NL4_LLOYD_I8;
    }});
    v2_cases.push_back({"v2_head_meta_mismatch", "inventory.head_meta", [](Fixture& f) {
        f.header.head_tier = static_cast<uint32_t>(GossTier::W4_G256);
    }});
    for (const auto& c : v2_cases) {
        run_with_base(dir, c, make_valid_v2_fixture(goss::GossTrunkEncoding::SymW4G256));
    }
    run_with_base(dir, {"v2_nl4_hdr_with_w4_tensor", "inventory.trunk_encoding", [](Fixture& f) {
        auto& d = by_name(f, "blk.0.ffn_gate.weight");
        d.flags = (d.flags & ~goss::GOSS_FLAG_NL4_LLOYD_I8) | goss::GOSS_FLAG_INT4_FULL_RANGE;
    }}, make_valid_v2_fixture(goss::GossTrunkEncoding::Nl4I8G256));

    std::filesystem::remove_all(tmp, ec);

    std::printf("\n[%s] %d check(s), %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", checks, failures);
    return failures == 0 ? 0 : 1;
}
