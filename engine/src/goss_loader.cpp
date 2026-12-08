// SPDX-License-Identifier: MIT

#include "goss_loader.hpp"
#include "goss_validate.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace goss {
namespace {

void pread_all(int fd, void * dst, size_t nbytes, uint64_t offset) {
    uint8_t * p = static_cast<uint8_t *>(dst);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            std::fprintf(stderr, "pread failed at offset %llu: %s\n",
                         static_cast<unsigned long long>(offset + done), std::strerror(errno));
            std::exit(1);
        }
        if (r == 0) {
            std::fprintf(stderr, "Unexpected EOF in pread at offset %llu\n",
                         static_cast<unsigned long long>(offset + done));
            std::exit(1);
        }
        done += static_cast<size_t>(r);
    }
}

void fail_msg(const std::string & msg) {
    std::fprintf(stderr, "[GossLoader ERROR] %s\n", msg.c_str());
    std::exit(1);
}

GossTensorView require_tensor(const std::unordered_map<std::string, GossTensorView> & map,
                              const std::string & name,
                              GossTier expected_tier,
                              uint32_t expected_rows,
                              uint32_t expected_cols) {
    auto it = map.find(name);
    if (it == map.end()) {
        fail_msg("Missing required tensor: " + name);
    }
    const GossTensorView & tv = it->second;
    if (tv.desc.tier != static_cast<uint32_t>(expected_tier)) {
        fail_msg("Tensor " + name + " has unexpected tier " + std::to_string(tv.desc.tier));
    }
    if (tv.desc.rows != expected_rows || tv.desc.cols != expected_cols) {
        fail_msg("Tensor " + name + " shape mismatch: got [" + std::to_string(tv.desc.rows) + ", " +
                 std::to_string(tv.desc.cols) + "], expected [" + std::to_string(expected_rows) + ", " +
                 std::to_string(expected_cols) + "]");
    }
    return tv;
}

} // namespace

void GossLoader::load(const std::string & path, GossModelWeights & out,
                      bool verify_sha256, bool verify_full, GossLoadStats * stats) {
    using clock = std::chrono::steady_clock;
    GossLoadStats local_stats{};
    GossLoadStats & lst = (stats != nullptr) ? *stats : local_stats;
    lst = GossLoadStats{};
    const auto t_start = clock::now();

    out.release();

    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        fail_msg("Failed to open " + path + ": " + std::strerror(errno));
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        fail_msg("fstat failed on " + path);
    }
    const uint64_t actual_size = static_cast<uint64_t>(st.st_size);

    // The one authoritative structural check. It runs before this function
    // allocates any host buffer or device arena, and it never calls into HIP.
    // A malformed container is rejected here, not after a partial GPU load.
    const auto t_validate0 = clock::now();
    const ValidationOptions vopt = loader_validation_options(verify_sha256);
    ContainerInfo info;
    std::vector<ValidationIssue> issues;
    const bool validated = validate_container_fd(fd, actual_size, vopt, info, issues);
    lst.hash_ms += std::chrono::duration<double, std::milli>(clock::now() - t_validate0).count();
    if (!validated) {
        std::fprintf(stderr, "[GossLoader ERROR] Container validation failed for %s:\n%s",
                     path.c_str(), format_issues(issues).c_str());
        ::close(fd);
        std::exit(1);
    }

    // Opt-in whole-file digest (P1 M7): structural validation above covers only
    // the 642,336-byte header+directory+remap metadata. This hashes every byte.
    if (verify_full) {
        const auto t_full0 = clock::now();
        std::array<uint8_t, 32> full_digest{};
        std::string full_err;
        if (!sha256_file(path, full_digest, full_err)) {
            ::close(fd);
            fail_msg("Full-file SHA-256 failed: " + full_err);
        }
        std::fprintf(stderr, "[GossLoader] full-file sha256=%s\n", hex32(full_digest.data()).c_str());
        lst.hash_ms += std::chrono::duration<double, std::milli>(clock::now() - t_full0).count();
    }

    const GossHeader & hdr = info.header;
    const std::vector<GossTensorDesc> & descs = info.descs;
    out.token_remap = info.remap;
    out.header = hdr;

    struct CopyPlan {
        size_t   desc_idx      = 0;
        uint64_t gpu_data_off  = 0;
        uint64_t gpu_scale_off = 0;
    };
    std::vector<CopyPlan> gpu_plans;
    gpu_plans.reserve(descs.size());

    size_t tok_embd_idx = SIZE_MAX;
    uint64_t total_gpu_bytes = 0;

    for (size_t i = 0; i < descs.size(); ++i) {
        const auto & d = descs[i];
        const auto tier = static_cast<GossTier>(d.tier);
        const uint64_t exp_d = expected_data_bytes(tier, d.rows, d.cols);
        const uint64_t exp_s = expected_scale_bytes(tier, d.rows, d.cols);
        if (d.data_bytes != exp_d || d.scale_bytes != exp_s) {
            ::close(fd);
            fail_msg(std::string("Payload byte mismatch for ") + d.name);
        }
        if ((d.data_offset % GOSS_PAYLOAD_ALIGN) != 0 || d.data_offset + d.data_bytes > hdr.file_bytes) {
            ::close(fd);
            fail_msg(std::string("Invalid data offset/bounds for ") + d.name);
        }
        if (d.scale_bytes > 0 &&
            ((d.scale_offset % GOSS_PAYLOAD_ALIGN) != 0 || d.scale_offset + d.scale_bytes > hdr.file_bytes)) {
            ::close(fd);
            fail_msg(std::string("Invalid scale offset/bounds for ") + d.name);
        }

        if (std::strcmp(d.name, "token_embd.weight") == 0) {
            tok_embd_idx = i;
        } else {
            CopyPlan cp;
            cp.desc_idx = i;
            cp.gpu_data_off = total_gpu_bytes;
            total_gpu_bytes = align_up(total_gpu_bytes + d.data_bytes, GOSS_PAYLOAD_ALIGN);
            if (d.scale_bytes > 0) {
                cp.gpu_scale_off = total_gpu_bytes;
                total_gpu_bytes = align_up(total_gpu_bytes + d.scale_bytes, GOSS_PAYLOAD_ALIGN);
            }
            gpu_plans.push_back(cp);
        }
    }

    if (tok_embd_idx == SIZE_MAX) {
        ::close(fd);
        fail_msg("Missing token_embd.weight in model file");
    }

    // Load token_embd.weight (F16) into Host RAM once
    {
        const auto & te = descs[tok_embd_idx];
        if (te.tier != static_cast<uint32_t>(GossTier::F16) ||
            te.rows != hdr.vocab_size || te.cols != hdr.d_model) {
            ::close(fd);
            fail_msg("Invalid token_embd.weight shape or tier");
        }
        out.token_embd_f16.resize(static_cast<size_t>(te.rows) * te.cols);
        const auto t_read0 = clock::now();
        pread_all(fd, out.token_embd_f16.data(), te.data_bytes, te.data_offset);
        lst.read_s += std::chrono::duration<double>(clock::now() - t_read0).count();
        lst.bytes_read += te.data_bytes;
    }

    // Allocate single static GPU weight arena + reusable ~64 MiB pinned host staging buffer
    out.weight_arena_bytes = total_gpu_bytes;
    if (total_gpu_bytes > 0) {
        HIP_CHECK(hipMalloc(&out.d_weight_arena, total_gpu_bytes));
    }

    constexpr size_t kStageBytes = 64ull << 20;
    void * h_stage = nullptr;
    HIP_CHECK(hipHostMalloc(&h_stage, kStageBytes, hipHostMallocDefault));

    auto stream_region = [&](uint64_t file_off, uint64_t nbytes, uint64_t gpu_off) {
        uint64_t done = 0;
        while (done < nbytes) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(kStageBytes, nbytes - done));
            const auto t_read0 = clock::now();
            pread_all(fd, h_stage, chunk, file_off + done);
            lst.read_s += std::chrono::duration<double>(clock::now() - t_read0).count();
            const auto t_h2d0 = clock::now();
            HIP_CHECK(hipMemcpy(static_cast<uint8_t *>(out.d_weight_arena) + gpu_off + done,
                                h_stage, chunk, hipMemcpyHostToDevice));
            lst.h2d_s += std::chrono::duration<double>(clock::now() - t_h2d0).count();
            lst.bytes_read += chunk;
            done += chunk;
        }
    };

    std::unordered_map<std::string, GossTensorView> views;
    views.reserve(descs.size());

    for (const auto & cp : gpu_plans) {
        const auto & d = descs[cp.desc_idx];
        stream_region(d.data_offset, d.data_bytes, cp.gpu_data_off);
        void * d_data = static_cast<uint8_t *>(out.d_weight_arena) + cp.gpu_data_off;
        void * d_scale = nullptr;
        if (d.scale_bytes > 0) {
            stream_region(d.scale_offset, d.scale_bytes, cp.gpu_scale_off);
            d_scale = static_cast<uint8_t *>(out.d_weight_arena) + cp.gpu_scale_off;
        }
        views.emplace(std::string(d.name), GossTensorView{d_data, d_scale, d});
    }

    HIP_CHECK(hipHostFree(h_stage));
    ::close(fd);

    // Map layer views
    const uint32_t d_model   = hdr.d_model;
    const uint32_t d_ff      = hdr.d_ff;
    const uint32_t q_dim_gdn = hdr.ssm_n_group * hdr.ssm_d_state;
    const uint32_t v_dim_gdn = hdr.ssm_dt_rank * hdr.ssm_d_state;
    const uint32_t conv_dim  = 2u * q_dim_gdn + v_dim_gdn;
    const uint32_t qkvz_rows = conv_dim + v_dim_gdn;

    out.layers.resize(hdr.n_layers);
    for (uint32_t il = 0; il < hdr.n_layers; ++il) {
        auto & lw = out.layers[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        lw.is_full_attn = ((il + 1u) % hdr.full_attn_interval) == 0u;

        lw.attn_norm = require_tensor(views, p + "attn_norm.weight", GossTier::F32, d_model, 1);
        lw.post_attention_norm = require_tensor(views, p + "post_attention_norm.weight", GossTier::F32, d_model, 1);
        lw.ffn_gate = require_tensor(views, p + "ffn_gate.weight", GossTier::W4_G256, d_ff, d_model);
        lw.ffn_up   = require_tensor(views, p + "ffn_up.weight",   GossTier::W4_G256, d_ff, d_model);
        lw.ffn_down = require_tensor(views, p + "ffn_down.weight", GossTier::W4_G256, d_model, d_ff);

        if (lw.is_full_attn) {
            lw.attn_q      = require_tensor(views, p + "attn_q.weight",      GossTier::W4_G256, hdr.n_heads * hdr.head_dim * 2u, d_model);
            lw.attn_k      = require_tensor(views, p + "attn_k.weight",      GossTier::W4_G256, hdr.n_kv_heads * hdr.head_dim, d_model);
            lw.attn_v      = require_tensor(views, p + "attn_v.weight",      GossTier::W4_G256, hdr.n_kv_heads * hdr.head_dim, d_model);
            lw.attn_output = require_tensor(views, p + "attn_output.weight", GossTier::W4_G256, d_model, hdr.n_heads * hdr.head_dim);
            lw.attn_q_norm = require_tensor(views, p + "attn_q_norm.weight", GossTier::F32, hdr.head_dim, 1);
            lw.attn_k_norm = require_tensor(views, p + "attn_k_norm.weight", GossTier::F32, hdr.head_dim, 1);
        } else {
            lw.attn_qkv_gate  = require_tensor(views, p + "attn_qkv_gate.weight",  GossTier::W4_G256, qkvz_rows, d_model);
            lw.ssm_beta_alpha = require_tensor(views, p + "ssm_beta_alpha.weight", GossTier::W4_G256, 2u * hdr.ssm_dt_rank, d_model);
            lw.ssm_conv1d     = require_tensor(views, p + "ssm_conv1d.weight",     GossTier::F32, conv_dim, hdr.ssm_d_conv);
            lw.ssm_a          = require_tensor(views, p + "ssm_a",                 GossTier::F32, hdr.ssm_dt_rank, 1);
            lw.ssm_dt_bias    = require_tensor(views, p + "ssm_dt.bias",           GossTier::F32, hdr.ssm_dt_rank, 1);
            lw.ssm_norm       = require_tensor(views, p + "ssm_norm.weight",       GossTier::F32, hdr.ssm_d_state, 1);
            lw.ssm_out        = require_tensor(views, p + "ssm_out.weight",        GossTier::W4_G256, d_model, v_dim_gdn);
        }
    }

    out.output_norm = require_tensor(views, "output_norm.weight", GossTier::F32, d_model, 1);
    auto it_out = views.find("output.weight");
    if (it_out == views.end()) {
        fail_msg("Missing output.weight");
    }
    out.output = it_out->second;
    if (out.output.desc.rows != hdr.vocab_size || out.output.desc.cols != d_model) {
        fail_msg("Invalid output.weight shape");
    }
    if (out.output.desc.tier != static_cast<uint32_t>(GossTier::W8_ROW) &&
        out.output.desc.tier != static_cast<uint32_t>(GossTier::W4_G256)) {
        fail_msg("Unsupported output.weight tier: " + std::to_string(out.output.desc.tier));
    }

    lst.total_s = std::chrono::duration<double>(clock::now() - t_start).count();
}

} // namespace goss
