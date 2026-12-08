// SPDX-License-Identifier: MIT
#pragma once

// =============================================================================
// goss2_spec_compat.hpp — Pure-CPU Speculative Drafter Probes, Compatibility
// Validation, and Unified Plan Resolution
//
// Zero HIP headers: safe for pure-CPU `--dry-run` and Stage 0 ASan/UBSan tests.
// =============================================================================

#include "goss2_dmtp_format.hpp"
#include "goss2_hw.hpp"
#include "goss2_native_mtp_format.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace goss2 {

enum class SpecDrafterKind : uint8_t {
    None            = 0,
    SamOnly         = 1,
    NativeMtp       = 2,
    DFlash2         = 3,
    DmtpWithMtp     = 4,
    MallDmtpWithMtp = 5,
};

inline std::string spec_drafter_kind_name(SpecDrafterKind kind, bool sam_active) {
    std::string base;
    switch (kind) {
        case SpecDrafterKind::None:            return sam_active ? "sam" : "none";
        case SpecDrafterKind::SamOnly:         return "sam";
        case SpecDrafterKind::NativeMtp:       base = "mtp"; break;
        case SpecDrafterKind::DFlash2:         base = "dflash2"; break;
        case SpecDrafterKind::DmtpWithMtp:     base = "dmtp+mtp"; break;
        case SpecDrafterKind::MallDmtpWithMtp: base = "mall-dmtp+mtp"; break;
        default:                               return "none";
    }
    if (sam_active) base += "+sam";
    return base;
}

inline uint64_t estimate_dmtp_vram_from_header(const G2dmHeader & hdr, uint32_t max_ub) noexcept {
    constexpr uint32_t kMaxBlock = 8u;
    const uint32_t d_m     = hdr.d_model;
    const uint32_t d_tgt   = hdr.target_d_model;
    const uint32_t q_dim   = hdr.n_heads * hdr.head_dim;
    const uint32_t kv_dim  = hdr.n_kv_heads * hdr.head_dim;
    const uint32_t dyn_dim = (hdr.conv_group_size > 0u)
                           ? (2u * hdr.conv_kernel_size * (d_m / hdr.conv_group_size))
                           : 0u;

    const uint32_t kv_ring_slots = ((hdr.swa_window + max_ub + 7u) / 8u) * 8u;
    const uint64_t per_kv_b      = align256(uint64_t(hdr.n_kv_heads) * kv_ring_slots * hdr.head_dim * sizeof(uint16_t));
    const uint64_t kv_arena_b    = uint64_t(hdr.n_layers) * 2ull * per_kv_b;

    const uint64_t max_k   = std::max<uint64_t>({d_tgt, d_m, hdr.d_ff, q_dim});
    const uint64_t fc_b    = align256(uint64_t(max_ub) * d_m * sizeof(float));
    const uint64_t a8_b    = align256(uint64_t(max_ub) * (max_k / 8u) * sizeof(int32_t));
    const uint64_t da_b    = align256(uint64_t(max_ub) * sizeof(float));
    const uint64_t inj_kv_b = align256(64ull * kv_dim * sizeof(float));
    const uint64_t tgt_io_b = (d_m != d_tgt) ? align256(uint64_t(kMaxBlock) * d_tgt * sizeof(float)) : 0ull;

    const uint64_t h_b     = align256(uint64_t(kMaxBlock) * d_m * sizeof(float));
    const uint64_t dyn_b   = align256(uint64_t(kMaxBlock) * std::max<uint64_t>(1280u, dyn_dim) * sizeof(float));
    const uint64_t q_b     = align256(uint64_t(kMaxBlock) * q_dim * sizeof(float));
    const uint64_t kv_tmp_b = align256(uint64_t(kMaxBlock) * kv_dim * sizeof(float));
    const uint64_t ffn_b   = align256(uint64_t(kMaxBlock) * hdr.d_ff * sizeof(float));
    const uint64_t res_r_b = align256(uint64_t(d_tgt) * sizeof(float));
    const uint64_t res_z_b = align256(std::max<uint64_t>(256u, hdr.mtp_prefix_rank) * sizeof(float));
    const uint64_t sel_rk  = std::max<uint64_t>(256u, hdr.selector_rank);
    const uint64_t sel_tk  = std::max<uint64_t>(16u, hdr.selector_top_k);
    const uint64_t gate_b  = align256(uint64_t(kMaxBlock) * sel_rk * sizeof(float));
    const uint64_t cand_b  = align256(uint64_t(kMaxBlock) * sel_tk * sizeof(int32_t));
    const uint64_t unary_b = align256(uint64_t(kMaxBlock) * sel_tk * sizeof(float));
    const uint64_t scores_b = align256(uint64_t(kMaxBlock) * sel_tk * sel_tk * sizeof(float));
    const uint64_t tkv_b   = align256(uint64_t(kMaxBlock) * 64ull * 16ull * sizeof(float));
    const uint64_t tki_b   = align256(uint64_t(kMaxBlock) * 64ull * 16ull * sizeof(int32_t));

    const uint64_t block_union_b = std::max(q_b + 2ull * kv_tmp_b + q_b, 3ull * ffn_b);
    const uint64_t scratch_b = 2ull * fc_b + 2ull * a8_b + da_b + 2ull * inj_kv_b + tgt_io_b
                             + 3ull * h_b + dyn_b + block_union_b
                             + res_r_b + res_z_b + gate_b + cand_b + unary_b + scores_b + tkv_b + tki_b;
    const uint64_t weights_b = hdr.file_bytes - hdr.payload_offset;
    return weights_b + kv_arena_b + scratch_b;
}

inline bool probe_g2dm_header(const std::string & path, uint32_t max_ub,
                              G2dmHeader & out_hdr, uint64_t * out_vram_bytes = nullptr,
                              std::string * err_out = nullptr) {
    out_hdr = G2dmHeader{};
    auto fail = [&](const std::string & msg) -> bool {
        if (err_out != nullptr) *err_out = msg;
        return false;
    };
    if (max_ub < 8u || max_ub > 1024u) {
        return fail("Goss2DmtpDrafter invalid max_ub");
    }
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return fail("Goss2DmtpDrafter cannot open " + path);
    const uint64_t fsize = static_cast<uint64_t>(f.tellg());
    if (fsize <= sizeof(G2dmHeader)) {
        return fail("Goss2DmtpDrafter truncated file " + path);
    }
    f.seekg(0);
    if (!f.read(reinterpret_cast<char *>(&out_hdr), sizeof(out_hdr))) {
        return fail("Goss2DmtpDrafter failed reading header " + path);
    }
    if (out_hdr.magic != kG2dmMagic || out_hdr.version != kG2dmVersion ||
        out_hdr.file_bytes != fsize || out_hdr.dir_offset != sizeof(G2dmHeader) ||
        out_hdr.n_layers == 0u || out_hdr.n_taps == 0u || out_hdr.n_taps > 8u ||
        out_hdr.d_model == 0u || out_hdr.target_d_model == 0u || out_hdr.d_model > out_hdr.target_d_model ||
        (out_hdr.d_model != out_hdr.target_d_model && (out_hdr.flags & kG2dmFlagNarrowProj) == 0u) ||
        (out_hdr.d_model % 256u) != 0u || (out_hdr.target_d_model % 256u) != 0u ||
        (out_hdr.d_ff % 256u) != 0u || out_hdr.head_dim != 128u ||
        out_hdr.block_size == 0u || out_hdr.block_size > 8u || out_hdr.n_entries == 0u) {
        return fail("Goss2DmtpDrafter unsupported header in " + path);
    }
    const uint64_t dir_bytes = uint64_t(out_hdr.n_entries) * sizeof(G2dmDirEntry);
    if (out_hdr.payload_offset < sizeof(G2dmHeader) + dir_bytes ||
        (out_hdr.payload_offset % 256u) != 0u || out_hdr.payload_offset >= fsize) {
        return fail("Goss2DmtpDrafter invalid directory bounds in " + path);
    }
    if (out_vram_bytes != nullptr) {
        *out_vram_bytes = estimate_dmtp_vram_from_header(out_hdr, max_ub);
    }
    if (err_out != nullptr) err_out->clear();
    return true;
}

inline uint64_t estimate_mtp_vram_from_header(const G2mtHeader & hdr, uint32_t vocab_size,
                                              uint64_t payload_bytes, uint32_t ring_len = 4096u) noexcept {
    constexpr uint32_t kMaxBatch = 8u;
    const uint64_t kv_one_bytes = align256(uint64_t(ring_len) * hdr.n_kv_heads * hdr.head_dim * sizeof(uint16_t));
    const uint64_t kv_bytes     = 2ull * kv_one_bytes;

    const uint64_t q_dim  = uint64_t(hdr.n_heads) * hdr.head_dim;
    const uint64_t kv_dim = uint64_t(hdr.n_kv_heads) * hdr.head_dim;
    const uint64_t emb_b  = align256(uint64_t(kMaxBatch) * hdr.d_model * sizeof(float));
    const uint64_t skip_b = emb_b;
    const uint64_t x_b    = emb_b;
    const uint64_t hmtp_b = emb_b;
    const uint64_t hmtp_n_b = align256(uint64_t(hdr.d_model) * sizeof(float));
    const uint64_t a8_b   = align256(uint64_t(kMaxBatch) * (hdr.d_ff / 4u) * sizeof(int32_t));
    const uint64_t da_b   = align256(uint64_t(kMaxBatch) * sizeof(float));
    const uint64_t qg_b   = align256(uint64_t(kMaxBatch) * 2ull * q_dim * sizeof(float));
    const uint64_t ktmp_b = align256(uint64_t(kMaxBatch) * kv_dim * sizeof(float));
    const uint64_t vtmp_b = ktmp_b;
    const uint64_t qrope_b = align256(uint64_t(kMaxBatch) * q_dim * sizeof(float));
    const uint64_t attn_b = qrope_b;
    const uint64_t proj_b = emb_b;
    const uint64_t gate_b = align256(uint64_t(kMaxBatch) * hdr.d_ff * sizeof(float));
    const uint64_t up_b   = gate_b;
    const uint64_t logits_b = align256(uint64_t(vocab_size) * sizeof(float));
    const uint64_t argmax_b = 256ull;

    const uint64_t work_bytes = emb_b + skip_b + x_b + hmtp_b + hmtp_n_b + a8_b + da_b + qg_b
                              + ktmp_b + vtmp_b + qrope_b + attn_b + proj_b + gate_b + up_b + logits_b + argmax_b;
    return payload_bytes + kv_bytes + work_bytes;
}

inline bool probe_g2mt_header(const std::string & path, uint32_t vocab_size, uint32_t ring_len,
                              G2mtHeader & out_hdr, uint64_t * out_vram_bytes = nullptr,
                              std::string * err_out = nullptr) {
    out_hdr = G2mtHeader{};
    auto fail = [&](const std::string & msg) -> bool {
        if (err_out != nullptr) *err_out = msg;
        return false;
    };
    if (vocab_size == 0u || ring_len < 64u) {
        return fail("Goss2NativeMtp invalid vocab_size or ring_len");
    }
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return fail("Goss2NativeMtp cannot open " + path);
    const uint64_t fsize = static_cast<uint64_t>(f.tellg());
    if (fsize <= sizeof(G2mtHeader)) {
        return fail("Goss2NativeMtp truncated file " + path);
    }
    f.seekg(0);
    if (!f.read(reinterpret_cast<char *>(&out_hdr), sizeof(out_hdr))) {
        return fail("Goss2NativeMtp failed reading header " + path);
    }
    if (out_hdr.magic != kG2mtMagic || out_hdr.version != kG2mtVersion ||
        out_hdr.d_model == 0u || out_hdr.n_heads == 0u || out_hdr.n_kv_heads == 0u ||
        out_hdr.head_dim == 0u || out_hdr.d_ff == 0u) {
        return fail("Goss2NativeMtp header mismatch in " + path);
    }
    for (int i = 0; i < 24; ++i) {
        if (out_hdr.slots[i].offset < sizeof(G2mtHeader) ||
            out_hdr.slots[i].offset + out_hdr.slots[i].bytes > fsize) {
            return fail("Goss2NativeMtp out-of-bounds slot in " + path);
        }
    }
    if (out_vram_bytes != nullptr) {
        *out_vram_bytes = estimate_mtp_vram_from_header(out_hdr, vocab_size, fsize - sizeof(G2mtHeader), ring_len);
    }
    if (err_out != nullptr) err_out->clear();
    return true;
}

inline bool probe_g2md_header(const std::string & path, uint64_t * out_vram_bytes = nullptr,
                              std::string * err_out = nullptr) {
    auto fail = [&](const std::string & msg) -> bool {
        if (err_out != nullptr) *err_out = msg;
        return false;
    };
    constexpr int kD = 2048;
    constexpr int kFfn = 6144;
    constexpr int kHeads = 16;
    constexpr int kKvHeads = 4;
    constexpr int kHeadDim = kD / kHeads;
    constexpr int kKvWidth = kKvHeads * kHeadDim;
    constexpr int kVocab = 32768;
    constexpr int kTargetVocab = 135400;
    constexpr int kTargetWidth = 5120;
    constexpr int kBatch = 64;
    constexpr int kMaxProposals = 7;
    constexpr int kContext = 2048;
    constexpr size_t kHeaderBytes = 256;
    constexpr size_t kPayloadStart = 2304;
    constexpr size_t kTensorCount = 19;

    struct Spec {
        std::string_view name;
        uint32_t kind;
        int rows;
        int cols;
    };
    constexpr std::array<Spec, kTensorCount> kSpecs{{
        {"lm_head", 1, kVocab, kD}, {"fc_in", 1, kD, 2 * kD}, {"q_proj", 1, kD, kD},
        {"k_proj", 1, kKvWidth, kD}, {"v_proj", 1, kKvWidth, kD}, {"o_proj", 1, kD, kD},
        {"gate_proj", 1, kFfn, kD}, {"up_proj", 1, kFfn, kD}, {"down_proj", 1, kD, kFfn},
        {"fc_fuse", 1, kD, 3 * kTargetWidth}, {"tap_norm0", 2, kTargetWidth, 1},
        {"tap_norm1", 2, kTargetWidth, 1}, {"tap_norm2", 2, kTargetWidth, 1},
        {"norm1", 2, kD, 1}, {"norm2", 2, kD, 1}, {"out_norm", 2, kD, 1},
        {"oov_embed", 2, kD, 1}, {"d2t", 3, kVocab, 1}, {"t2d", 3, kTargetVocab, 1},
    }};
    struct DirectoryEntry {
        char name[16];
        uint32_t kind, rows, cols, reserved;
        uint64_t data_offset, data_size, scale_offset, scale_size;
    };
    static_assert(sizeof(DirectoryEntry) == 64 && std::endian::native == std::endian::little);

    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) return fail("cannot open G2MD file: " + path);
    const auto length = input.tellg();
    if (length < std::streamoff(kPayloadStart) || length > std::streamoff(Rx6800Spec::kMallBurstDrafterCap)) {
        return fail("invalid G2MD file length: " + path);
    }
    const uint64_t fsize = static_cast<uint64_t>(length);
    std::vector<uint8_t> head_buf(kPayloadStart);
    input.seekg(0);
    if (!input.read(reinterpret_cast<char *>(head_buf.data()), kPayloadStart)) {
        return fail("short read in G2MD header: " + path);
    }
    std::array<uint32_t, 16> header{};
    std::memcpy(header.data(), head_buf.data(), sizeof(header));
    constexpr std::array<uint32_t, 11> expected{
        0x444d3247u, 1, kTargetWidth, kD, kFfn, kHeads, kKvHeads, kVocab,
        kTargetVocab, uint32_t(kTensorCount), uint32_t(kPayloadStart),
    };
    if (!std::equal(expected.begin(), expected.end(), header.begin()) || header[11] != fsize) {
        return fail("unsupported G2MD header in " + path);
    }

    std::array<bool, kTensorCount> seen{};
    std::vector<std::pair<uint64_t, uint64_t>> regions;
    uint64_t hot_weights = 0;
    uint64_t all_weights = 0;
    auto check_region = [&](uint64_t offset, uint64_t size, uint64_t expected_size) -> bool {
        if (size != expected_size || offset % 256 != 0 || offset < kPayloadStart ||
            offset > fsize || size > fsize - offset) {
            return false;
        }
        regions.emplace_back(offset, offset + size);
        return true;
    };
    for (size_t i = 0; i < kTensorCount; ++i) {
        DirectoryEntry entry{};
        std::memcpy(&entry, head_buf.data() + kHeaderBytes + i * sizeof(entry), sizeof(entry));
        const auto end = std::find(std::begin(entry.name), std::end(entry.name), '\0');
        const std::string_view name(entry.name, size_t(end - entry.name));
        const auto spec = std::find_if(kSpecs.begin(), kSpecs.end(),
                                       [&](const Spec & s) { return s.name == name; });
        if (spec == kSpecs.end() || entry.kind != spec->kind || entry.rows != uint32_t(spec->rows) ||
            entry.cols != uint32_t(spec->cols) || entry.reserved != 0) {
            return fail("invalid G2MD tensor: " + std::string(name));
        }
        const size_t index = static_cast<size_t>(spec - kSpecs.begin());
        if (seen[index]) return fail("duplicate G2MD tensor");
        seen[index] = true;
        const size_t elements = size_t(spec->rows) * size_t(spec->cols);
        if (entry.kind == 1) {
            if (!check_region(entry.data_offset, entry.data_size, elements / 2) ||
                !check_region(entry.scale_offset, entry.scale_size, elements / 256 * sizeof(uint16_t))) {
                return fail("out-of-range or misaligned G2MD tensor data");
            }
            const uint64_t bytes = align256(entry.data_size) + align256(entry.scale_size);
            if (index != 9u) hot_weights += bytes; // index 9 == fc_fuse
            all_weights += bytes;
        } else {
            if (!check_region(entry.data_offset, entry.data_size, elements * sizeof(uint32_t))) {
                return fail("out-of-range or misaligned G2MD vector data");
            }
            if (entry.scale_offset || entry.scale_size) return fail("unexpected G2MD vector scale");
            if (entry.kind == 2) all_weights += align256(entry.data_size);
        }
    }
    std::sort(regions.begin(), regions.end());
    for (size_t i = 1; i < regions.size(); ++i) {
        if (regions[i - 1].second > regions[i].first) return fail("overlapping G2MD tensors");
    }
    if (header[12] != hot_weights || header[13] != all_weights) {
        return fail("G2MD weight byte mismatch");
    }
    const uint64_t weights = fsize - kPayloadStart;
    uint64_t offset = align256(weights);
    auto add_buf = [&](size_t count, size_t elem_size) {
        offset += align256(uint64_t(count) * uint64_t(elem_size));
    };
    add_buf(kBatch * kD, sizeof(float));
    add_buf(kBatch * kD, sizeof(float));
    add_buf(kBatch * kKvWidth, sizeof(float));
    add_buf(kBatch * kKvWidth, sizeof(float));
    add_buf(kD, sizeof(float));
    add_buf(kD, sizeof(float));
    add_buf(kD, sizeof(float));
    add_buf(kFfn, sizeof(float));
    add_buf(kFfn, sizeof(float));
    add_buf(kVocab, sizeof(float));
    add_buf(kContext * kKvWidth, sizeof(uint16_t));
    add_buf(kContext * kKvWidth, sizeof(uint16_t));
    add_buf(kBatch * 3 * kTargetWidth / 4, sizeof(int32_t));
    add_buf(kBatch, sizeof(float));
    add_buf(kBatch, sizeof(uint32_t));
    add_buf(kMaxProposals, sizeof(uint32_t));
    if (offset > Rx6800Spec::kMallBurstDrafterCap) {
        return fail("G2MD allocation exceeds MALL budget");
    }
    if (out_vram_bytes != nullptr) *out_vram_bytes = offset;
    if (err_out != nullptr) err_out->clear();
    return true;
}

struct SpecPlanRequest {
    ModelGeometry geom{};
    uint32_t      target_vocab_size = 135400u;
    uint32_t      max_verify_n      = 8u;
    uint32_t      ub                = 256u;
    bool          mallard_active    = false;
    std::string   mtp_path;
    uint32_t      mtp_steps         = 2u;
    std::string   dmtp_path;
    bool          use_sam           = false;
    bool          sam_explicit      = false;
    bool          adaptive_draft    = true;
    uint32_t      max_draft         = 0u; // 0 = auto/drafter max, 1..7 explicit cap
};

struct SpecPlanResult {
    bool                     ok                      = false;
    std::vector<std::string> errors;
    std::vector<std::string> warnings;

    SpecDrafterKind          kind                    = SpecDrafterKind::None;
    std::string              mode_name               = "none";

    bool                     spec_enabled            = false;
    bool                     mtp_active              = false;
    bool                     dmtp_active             = false;
    bool                     sam_active              = false;
    bool                     adaptive_active         = false;
    uint32_t                 eff_mtp_steps           = 0u;
    uint32_t                 eff_max_draft           = 7u;
    uint32_t                 dmtp_n_taps             = 0u;
    bool                     dmtp_has_t1_residual    = false;
    bool                     dmtp_has_selector       = false;
    bool                     dmtp_narrow             = false;
    bool                     ignored_dead_mtp        = false;

    G2dmHeader               dmtp_hdr{};
    G2mtHeader               mtp_hdr{};

    uint64_t                 dmtp_vram_bytes         = 0ull;
    uint64_t                 mtp_vram_bytes          = 0ull;
    uint64_t                 total_drafter_vram_bytes = 0ull;
    bool                     drafter_expects_mall    = false;
    uint64_t                 mall_drafter_vram_bytes = 0ull;
};

inline SpecPlanResult resolve_speculative_plan(const SpecPlanRequest & req) {
    SpecPlanResult res{};
    res.sam_active = req.use_sam;
    if (!req.sam_explicit && (!req.mtp_path.empty() || !req.dmtp_path.empty())) {
        res.sam_active = true;
    }

    if (req.max_draft > 7u) {
        res.errors.push_back("--max-draft must be in 0..7");
    }

    uint32_t req_mtp_steps = req.mtp_path.empty() ? 0u : req.mtp_steps;

    if (!req.dmtp_path.empty()) {
        std::string err;
        if (!probe_g2dm_header(req.dmtp_path, req.ub, res.dmtp_hdr, &res.dmtp_vram_bytes, &err)) {
            res.errors.push_back(err);
        } else {
            res.dmtp_active          = true;
            res.dmtp_n_taps          = res.dmtp_hdr.n_taps;
            res.dmtp_has_t1_residual = (res.dmtp_hdr.flags & kG2dmFlagT1Residual) != 0u;
            res.dmtp_has_selector    = (res.dmtp_hdr.flags & kG2dmFlagSelector) != 0u;
            res.dmtp_narrow          = (res.dmtp_hdr.d_model != res.dmtp_hdr.target_d_model);

            if (res.dmtp_hdr.target_d_model != req.geom.d_model) {
                res.errors.push_back("DMTP target_d_model disagrees with trunk ModelGeometry");
            }
            if (res.dmtp_hdr.vocab_size != req.target_vocab_size) {
                res.errors.push_back("DMTP vocab_size disagrees with target vocabulary");
            }
            if (res.dmtp_hdr.mask_token_id >= req.target_vocab_size) {
                res.errors.push_back("DMTP mask_token_id out of target vocabulary range");
            }
            if (res.dmtp_hdr.block_size < 2u || res.dmtp_hdr.block_size > req.max_verify_n) {
                res.errors.push_back("DMTP block_size outside [2, max_verify_n]");
            }
            for (uint32_t i = 0u; i < res.dmtp_hdr.n_taps; ++i) {
                if (res.dmtp_hdr.target_layers[i] >= req.geom.n_layers()) {
                    res.errors.push_back("DMTP target_layers entry out of trunk layer range");
                    break;
                }
                bool dup = false;
                for (uint32_t j = 0u; j < i; ++j) {
                    if (res.dmtp_hdr.target_layers[j] == res.dmtp_hdr.target_layers[i]) {
                        dup = true;
                        break;
                    }
                }
                if (dup) {
                    res.errors.push_back("DMTP target_layers contains duplicate layer index");
                    break;
                }
            }
            if (res.dmtp_has_t1_residual) {
                if (res.dmtp_hdr.known_prefix_tokens != 2u || res.dmtp_hdr.mtp_prefix_rank == 0u) {
                    res.errors.push_back("DMTP T1-residual flag requires known_prefix_tokens == 2 and mtp_prefix_rank > 0");
                }
            } else {
                if (res.dmtp_hdr.known_prefix_tokens != 1u) {
                    res.errors.push_back("DFlash2 non-residual drafter requires known_prefix_tokens == 1");
                }
            }
            if (res.dmtp_has_selector) {
                if (res.dmtp_hdr.selector_rank == 0u ||
                    res.dmtp_hdr.selector_top_k == 0u ||
                    res.dmtp_hdr.selector_top_k > 16u) {
                    res.errors.push_back("DMTP selector flag requires selector_rank > 0 and selector_top_k in 1..16");
                }
            }
            if (res.dmtp_narrow && (res.dmtp_hdr.flags & kG2dmFlagNarrowProj) == 0u) {
                res.errors.push_back("Narrow DMTP drafter missing kG2dmFlagNarrowProj");
            }
        }
    }

    if (res.dmtp_active && !res.dmtp_has_t1_residual) {
        if (!req.mtp_path.empty() && req_mtp_steps > 0u) {
            res.ignored_dead_mtp = true;
            res.warnings.push_back("ignoring unused --mtp alongside non-residual DFlash2 drafter (saves ~225 MiB VRAM)");
        }
        req_mtp_steps = 0u;
    } else if (!req.mtp_path.empty() && req_mtp_steps > 0u) {
        if (req_mtp_steps > 4u) {
            res.errors.push_back("--mtp-steps must be in 0..4");
        } else {
            std::string err;
            if (!probe_g2mt_header(req.mtp_path, req.target_vocab_size, 4096u, res.mtp_hdr, &res.mtp_vram_bytes, &err)) {
                res.errors.push_back(err);
            } else {
                if (res.mtp_hdr.d_model != req.geom.d_model ||
                    res.mtp_hdr.n_heads != req.geom.n_heads ||
                    res.mtp_hdr.n_kv_heads != req.geom.n_kv_heads ||
                    res.mtp_hdr.head_dim != req.geom.head_dim ||
                    res.mtp_hdr.d_ff != req.geom.ff_dim) {
                    res.errors.push_back("Native MTP G2MT geometry disagrees with trunk ModelGeometry");
                } else {
                    res.mtp_active    = true;
                    res.eff_mtp_steps = req_mtp_steps;
                }
            }
        }
    }

    if (res.dmtp_active && res.dmtp_has_t1_residual && !res.mtp_active) {
        res.errors.push_back("--dmtp with T1 residual requires --mtp and --mtp-steps >= 1");
    }

    if (res.dmtp_active && res.dmtp_narrow && !req.mallard_active) {
        res.warnings.push_back("narrow MALL-DMTP drafter was trained on MLA taps and adds ~0 tau on paged-KV trunks; use --mallard (vnext) or DFlash2/Native MTP");
    }

    res.total_drafter_vram_bytes = res.dmtp_vram_bytes + res.mtp_vram_bytes;
    if (res.dmtp_active && res.dmtp_narrow) {
        res.drafter_expects_mall    = true;
        res.mall_drafter_vram_bytes = res.dmtp_vram_bytes;
    } else {
        res.drafter_expects_mall    = false;
        res.mall_drafter_vram_bytes = 0ull;
    }

    res.spec_enabled   = res.mtp_active || res.dmtp_active || res.sam_active;
    res.adaptive_active = req.adaptive_draft && res.dmtp_active && res.dmtp_has_selector;

    uint32_t hard_max = 7u;
    if (res.dmtp_active) {
        hard_max = std::min<uint32_t>(7u, res.dmtp_hdr.block_size - 1u);
    } else if (res.mtp_active && !res.sam_active) {
        hard_max = std::min<uint32_t>(7u, res.eff_mtp_steps);
    }
    uint32_t default_max = hard_max;
    // Narrow non-selector MALL-DMTP peaks at N=4 (max_draft=3, +10.8% vs N=8 per Branch 4 cert).
    if (res.dmtp_active && res.dmtp_narrow && !res.dmtp_has_selector) {
        default_max = std::min<uint32_t>(hard_max, 3u);
    }
    res.eff_max_draft = (req.max_draft > 0u) ? std::min<uint32_t>(req.max_draft, hard_max) : default_max;

    if (res.dmtp_active) {
        if (res.dmtp_narrow) res.kind = SpecDrafterKind::MallDmtpWithMtp;
        else if (res.dmtp_has_t1_residual) res.kind = SpecDrafterKind::DmtpWithMtp;
        else res.kind = SpecDrafterKind::DFlash2;
    } else if (res.mtp_active) {
        res.kind = SpecDrafterKind::NativeMtp;
    } else if (res.sam_active) {
        res.kind = SpecDrafterKind::SamOnly;
    } else {
        res.kind = SpecDrafterKind::None;
    }
    res.mode_name = spec_drafter_kind_name(res.kind, res.sam_active);
    res.ok = res.errors.empty();
    return res;
}

} // namespace goss2
