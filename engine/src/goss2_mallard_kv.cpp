// SPDX-License-Identifier: MIT
#include "goss2_mallard_kv.hpp"
#include "goss2_hw.hpp"
#include "goss2_kernels.hpp"
#include "goss_validate.h"
#include "kernels_linear.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace goss2 {
namespace {

#ifndef HIP_CHECK
#define HIP_CHECK(expr)                                                                     \
    do {                                                                                    \
        hipError_t err__ = (expr);                                                          \
        if (err__ != hipSuccess) {                                                          \
            std::fprintf(stderr, "HIP error %d (%s) at %s:%d\n", static_cast<int>(err__),   \
                         hipGetErrorString(err__), __FILE__, __LINE__);                     \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)
#endif

inline goss::GossTier g2ml_kind_to_tier(uint32_t kind) {
    switch (kind) {
        case kG2mlKindW4G256: return goss::GossTier::W4_G256;
        case kG2mlKindW8Row:  return goss::GossTier::W8_ROW;
        case kG2mlKindF16:    return goss::GossTier::F16;
        case kG2mlKindF32:    return goss::GossTier::F32;
        default:
            throw std::runtime_error("Unsupported G2mlTensorKind");
    }
}

void launch_mallard_linear(const goss::GossTensorView & wv,
                           const int32_t * d_ahi, const int32_t * d_alo,
                           const int32_t * d_a8_in, const float * d_da,
                           float * d_out, int M, int N, int K,
                           bool force_exact_gemm_w4, hipStream_t stream) {
    const auto tier = static_cast<goss::GossTier>(wv.desc.tier);
    if (tier == goss::GossTier::W8_ROW) {
        goss2_launch_linear_w8_row(
            static_cast<const int32_t *>(wv.data), static_cast<const float *>(wv.scale),
            d_a8_in, d_da, d_out, M, N, K, stream);
    } else if (tier == goss::GossTier::W4_G256) {
        if (force_exact_gemm_w4) {
            goss2_launch_linear_w4_g256_exact_gemm(
                static_cast<const int32_t *>(wv.data), static_cast<const __half *>(wv.scale),
                d_ahi, d_alo, d_da, d_out, M, N, K, stream);
        } else {
            goss2_launch_linear_w4_g256(
                static_cast<const int32_t *>(wv.data), static_cast<const __half *>(wv.scale),
                d_ahi, d_alo, d_da, d_out, M, N, K, stream);
        }
    } else {
        std::fprintf(stderr, "[Goss2MallardKv] unsupported linear weight tier %u\n", wv.desc.tier);
        std::exit(1);
    }
}

} // namespace

void Goss2MallardWeights::load(const std::string & path, bool verify_sha256) {
    release();

    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Goss2MallardWeights::load cannot open " + path);
    const size_t fsize = static_cast<size_t>(f.tellg());
    if (fsize < sizeof(G2mlHeader)) {
        throw std::runtime_error("Goss2MallardWeights::load truncated header in " + path);
    }
    f.seekg(0);
    if (!f.read(reinterpret_cast<char *>(&header_), sizeof(header_))) {
        throw std::runtime_error("Goss2MallardWeights::load failed reading header");
    }
    if (!validate_g2ml_header(header_) || header_.file_bytes != fsize) {
        throw std::runtime_error("Goss2MallardWeights::load invalid G2ML header in " + path);
    }
    if ((header_.payload_offset % 256ull) != 0ull || header_.payload_offset >= fsize) {
        throw std::runtime_error("Goss2MallardWeights::load invalid payload_offset in " + path);
    }

    const size_t dir_bytes = static_cast<size_t>(header_.tensor_count) * sizeof(G2mlDirEntry);
    entries_.resize(header_.tensor_count);
    f.seekg(static_cast<std::streamoff>(header_.dir_offset));
    if (!f.read(reinterpret_cast<char *>(entries_.data()), static_cast<std::streamsize>(dir_bytes))) {
        throw std::runtime_error("Goss2MallardWeights::load failed reading directory");
    }

    if (verify_sha256) {
        goss::Sha256 sha;
        sha.update(entries_.data(), dir_bytes);
        const auto digest = sha.finalize();
        if (std::memcmp(digest.data(), header_.dir_sha256, 32u) != 0) {
            throw std::runtime_error("Goss2MallardWeights::load dir_sha256 mismatch in " + path);
        }
    }

    std::vector<std::pair<uint64_t, uint64_t>> spans;
    spans.reserve(entries_.size() * 2u);
    for (const auto & e : entries_) {
        if (e.layer_idx >= header_.n_gqa_layers) {
            throw std::runtime_error("Goss2MallardWeights::load invalid layer_idx in " + path);
        }
        if (e.data_offset < header_.payload_offset || (e.data_offset % 256ull) != 0ull ||
            e.data_offset > fsize || e.data_bytes == 0ull || e.data_bytes > fsize - e.data_offset) {
            throw std::runtime_error("Goss2MallardWeights::load bad data span in " + path);
        }
        spans.emplace_back(e.data_offset, e.data_offset + e.data_bytes);
        if (e.scale_bytes > 0ull) {
            if (e.scale_offset < header_.payload_offset || (e.scale_offset % 256ull) != 0ull ||
                e.scale_offset > fsize || e.scale_bytes > fsize - e.scale_offset) {
                throw std::runtime_error("Goss2MallardWeights::load bad scale span in " + path);
            }
            spans.emplace_back(e.scale_offset, e.scale_offset + e.scale_bytes);
        }
    }
    std::sort(spans.begin(), spans.end());
    for (size_t i = 1u; i < spans.size(); ++i) {
        if (spans[i - 1u].second > spans[i].first) {
            throw std::runtime_error("Goss2MallardWeights::load overlapping spans in " + path);
        }
    }

    weight_arena_bytes_ = fsize - static_cast<size_t>(header_.payload_offset);
    std::vector<uint8_t> payload(weight_arena_bytes_);
    f.seekg(static_cast<std::streamoff>(header_.payload_offset));
    if (!f.read(reinterpret_cast<char *>(payload.data()), static_cast<std::streamsize>(weight_arena_bytes_))) {
        throw std::runtime_error("Goss2MallardWeights::load failed reading payload");
    }

    HIP_CHECK(hipMalloc(&d_weight_arena_, weight_arena_bytes_));
    HIP_CHECK(hipMemcpy(d_weight_arena_, payload.data(), weight_arena_bytes_, hipMemcpyHostToDevice));

    uint8_t * base = static_cast<uint8_t *>(d_weight_arena_);
    auto ptr_at = [&](uint64_t off) -> void * {
        return base + static_cast<size_t>(off - header_.payload_offset);
    };

    std::array<uint32_t, kMallardMaxGqaLayers> seen_mask{};
    for (uint32_t i = 0u; i < header_.n_gqa_layers; ++i) {
        layers_[i]      = {};
        layers_[i].rank = header_.mla_kv_ranks[i];
    }

    for (const auto & e : entries_) {
        auto & lw = layers_[e.layer_idx];
        const uint32_t r = lw.rank;
        const auto tier = g2ml_kind_to_tier(e.kind);

        goss::GossTensorView view{};
        view.data       = ptr_at(e.data_offset);
        view.scale      = (e.scale_bytes > 0ull) ? ptr_at(e.scale_offset) : nullptr;
        view.desc.tier  = static_cast<uint32_t>(tier);
        view.desc.flags = e.flags;
        view.desc.rows        = e.rows;
        view.desc.cols        = e.cols;
        view.desc.data_bytes  = e.data_bytes;
        view.desc.scale_bytes = e.scale_bytes;

        switch (e.role) {
            case kG2mlRoleKvA:
                if (e.rows != r || e.cols != header_.d_model) {
                    throw std::runtime_error("Goss2MallardWeights: bad kv_a shape");
                }
                lw.kv_a = view;
                seen_mask[e.layer_idx] |= (1u << 0);
                break;
            case kG2mlRoleKB:
                if (e.kind != kG2mlKindF16 || e.rows != header_.n_kv_heads * r || e.cols != header_.nope_dim) {
                    throw std::runtime_error("Goss2MallardWeights: bad k_b shape");
                }
                lw.d_k_b = static_cast<const __half *>(view.data);
                seen_mask[e.layer_idx] |= (1u << 1);
                break;
            case kG2mlRoleVB:
                if (e.kind != kG2mlKindF16 || e.rows != header_.n_kv_heads * header_.head_dim || e.cols != r) {
                    throw std::runtime_error("Goss2MallardWeights: bad v_b shape");
                }
                lw.d_v_b = static_cast<const __half *>(view.data);
                seen_mask[e.layer_idx] |= (1u << 2);
                break;
            case kG2mlRoleKRope:
                if (e.rows != header_.n_kv_heads * header_.rope_dim || e.cols != header_.d_model) {
                    throw std::runtime_error("Goss2MallardWeights: bad k_rope shape");
                }
                lw.k_rope = view;
                seen_mask[e.layer_idx] |= (1u << 3);
                break;
            case kG2mlRoleIdxQ:
                if (e.rows != header_.index_n_heads * header_.index_head_dim || e.cols != header_.d_model) {
                    throw std::runtime_error("Goss2MallardWeights: bad idx_q shape");
                }
                lw.idx_q = view;
                seen_mask[e.layer_idx] |= (1u << 4);
                break;
            case kG2mlRoleIdxK:
                if (e.rows != header_.index_head_dim || e.cols != header_.d_model) {
                    throw std::runtime_error("Goss2MallardWeights: bad idx_k shape");
                }
                lw.idx_k = view;
                seen_mask[e.layer_idx] |= (1u << 5);
                break;
            case kG2mlRoleKScale:
                if (e.rows != header_.n_kv_heads * header_.head_dim || e.cols != header_.d_model) {
                    throw std::runtime_error("Goss2MallardWeights: bad k_scale shape");
                }
                lw.k_scale     = view;
                lw.has_k_scale = true;
                seen_mask[e.layer_idx] |= (1u << 6);
                break;
            default:
                throw std::runtime_error("Goss2MallardWeights: unknown tensor role");
        }
    }

    for (uint32_t i = 0u; i < header_.n_gqa_layers; ++i) {
        if ((seen_mask[i] & 0x3Fu) != 0x3Fu) {
            throw std::runtime_error("Goss2MallardWeights: incomplete layer tensors");
        }
    }
}

void Goss2MallardWeights::release() noexcept {
    if (d_weight_arena_ != nullptr) {
        (void)hipFree(d_weight_arena_);
        d_weight_arena_ = nullptr;
    }
    weight_arena_bytes_ = 0u;
    entries_.clear();
    for (auto & lw : layers_) lw = {};
    header_ = {};
}

size_t Goss2MallardKv::compute_workspace_bytes(const G2mlHeader & h, uint32_t ctx_len,
                                               uint32_t max_ub, uint32_t max_verify_n) noexcept {
    const uint32_t cap   = (ctx_len > 131072u) ? 16u : 64u;
    const uint32_t q_sub = std::min<uint32_t>(cap, std::max<uint32_t>(1u, max_ub));
    uint32_t max_r = 512u;
    for (uint32_t i = 0u; i < h.n_gqa_layers; ++i) {
        if (h.mla_kv_ranks[i] > max_r) max_r = h.mla_kv_ranks[i];
    }
    const size_t k_pre_b   = align256(size_t(max_ub) * h.n_kv_heads * h.head_dim * sizeof(float));
    const size_t c_b       = align256(size_t(max_ub) * max_r * sizeof(float));
    const size_t kr_b      = align256(size_t(max_ub) * h.n_kv_heads * h.rope_dim * sizeof(float));
    const size_t ki_b      = align256(size_t(max_ub) * h.index_head_dim * sizeof(float));
    const size_t qi_b      = align256(size_t(max_ub) * h.index_n_heads * h.index_head_dim * sizeof(float));
    const size_t q_abs_b      = align256(size_t(q_sub) * h.n_heads * max_r * sizeof(float));
    const size_t o_abs_b      = align256(size_t(q_sub) * h.n_heads * max_r * sizeof(float));
    const size_t blk_scores_b = align256(size_t((q_sub + 7u) / 8u) * h.n_heads * 8u * (h.index_topk + 8u) * sizeof(float));
    const size_t scores_b     = std::max(align256(size_t(q_sub) * ctx_len * sizeof(float)), blk_scores_b);
    const size_t sel_idx_b = align256(size_t(q_sub) * h.index_topk * sizeof(int32_t));
    const size_t sel_cnt_b = align256(size_t(q_sub) * sizeof(int32_t));
    const size_t tk_hist_b    = align256(size_t(std::max<uint32_t>(1u, max_verify_n)) * 32u * 256u * sizeof(uint32_t));
    const size_t tk_meta_b    = align256(size_t(std::max<uint32_t>(1u, max_verify_n)) * 128u * sizeof(uint32_t));
    const size_t splitk_b     = align256(size_t(std::max<uint32_t>(1u, max_verify_n)) * h.n_heads * 32u * (2u + max_r) * sizeof(float));
    return k_pre_b + c_b + kr_b + ki_b + qi_b + q_abs_b + o_abs_b + scores_b + sel_idx_b + sel_cnt_b
         + tk_hist_b + tk_meta_b + splitk_b;
}

void Goss2MallardKv::init(const Goss2MallardWeights & weights,
                          uint32_t ctx_len, uint32_t max_ub, uint32_t max_verify_n) {
    release();
    if (!weights.loaded() || ctx_len == 0u || max_ub == 0u) {
        std::fprintf(stderr, "[Goss2MallardKv] invalid init args\n");
        std::exit(2);
    }
    weights_      = &weights;
    ctx_len_      = ctx_len;
    max_ub_       = max_ub;
    max_verify_n_ = std::max<uint32_t>(1u, max_verify_n);
    const uint32_t cap = (ctx_len_ > 131072u) ? 16u : 64u;
    q_sub_max_    = std::min<uint32_t>(cap, max_ub_);

    const auto & h = weights_->header();
    idx_int8_     = (h.flags & kG2mlFlagIdxInt8) != 0u;
    block_topk_   = ((h.flags & kG2mlFlagBlockTopk) != 0u) ? 8u : 1u;
    max_rank_ = 512u;
    for (uint32_t i = 0u; i < h.n_gqa_layers; ++i) {
        if (h.mla_kv_ranks[i] > max_rank_) max_rank_ = h.mla_kv_ranks[i];
    }

    size_t pool_bytes = 0u;
    for (uint32_t i = 0u; i < h.n_gqa_layers; ++i) {
        const size_t r     = h.mla_kv_ranks[i];
        const size_t n_blk = r / kMallardQ4Group;
        pool_bytes += align256(size_t(ctx_len_) * n_blk * sizeof(__half2));
        pool_bytes += align256(size_t(ctx_len_) * (r / 2u));
        pool_bytes += align256(size_t(ctx_len_) * h.n_kv_heads * 2u * sizeof(__half2));
        pool_bytes += align256(size_t(ctx_len_) * h.n_kv_heads * 32u);
        pool_bytes += align256(size_t(ctx_len_) * h.n_kv_heads * sizeof(float));
        pool_bytes += align256(size_t(ctx_len_) * h.index_head_dim);
        pool_bytes += align256(size_t(ctx_len_) * sizeof(__half));
    }
    const size_t ws_bytes    = compute_workspace_bytes(h, ctx_len_, max_ub_, max_verify_n_);
    const size_t total_bytes = pool_bytes + ws_bytes;

    HIP_CHECK(hipMalloc(&d_arena_, total_bytes));
    uint8_t * p = static_cast<uint8_t *>(d_arena_);

    for (uint32_t i = 0u; i < h.n_gqa_layers; ++i) {
        const size_t r     = h.mla_kv_ranks[i];
        const size_t n_blk = r / kMallardQ4Group;
        auto & lc = caches_[i];

        const size_t b_ldm = align256(size_t(ctx_len_) * n_blk * sizeof(__half2));
        const size_t b_lqs = align256(size_t(ctx_len_) * (r / 2u));
        const size_t b_kdm = align256(size_t(ctx_len_) * h.n_kv_heads * 2u * sizeof(__half2));
        const size_t b_kqs = align256(size_t(ctx_len_) * h.n_kv_heads * 32u);
        const size_t b_ssc = align256(size_t(ctx_len_) * h.n_kv_heads * sizeof(float));
        const size_t b_ifp = align256(size_t(ctx_len_) * h.index_head_dim);
        const size_t b_isc = align256(size_t(ctx_len_) * sizeof(__half));

        lc.d_latent_dm   = reinterpret_cast<__half2 *>(p); p += b_ldm;
        lc.d_latent_qs   = p;                              p += b_lqs;
        lc.d_krope_dm    = reinterpret_cast<__half2 *>(p); p += b_kdm;
        lc.d_krope_qs    = p;                              p += b_kqs;
        lc.d_s_scale     = reinterpret_cast<float *>(p);   p += b_ssc;
        lc.d_idx_k_fp8   = p;                              p += b_ifp;
        lc.d_idx_k_scale = reinterpret_cast<__half *>(p);  p += b_isc;
    }

    const size_t k_pre_b   = align256(size_t(max_ub_) * h.n_kv_heads * h.head_dim * sizeof(float));
    const size_t c_b       = align256(size_t(max_ub_) * max_rank_ * sizeof(float));
    const size_t kr_b      = align256(size_t(max_ub_) * h.n_kv_heads * h.rope_dim * sizeof(float));
    const size_t ki_b      = align256(size_t(max_ub_) * h.index_head_dim * sizeof(float));
    const size_t qi_b      = align256(size_t(max_ub_) * h.index_n_heads * h.index_head_dim * sizeof(float));
    const size_t q_abs_b      = align256(size_t(q_sub_max_) * h.n_heads * max_rank_ * sizeof(float));
    const size_t o_abs_b      = align256(size_t(q_sub_max_) * h.n_heads * max_rank_ * sizeof(float));
    const size_t blk_scores_b = align256(size_t((q_sub_max_ + 7u) / 8u) * h.n_heads * 8u * (h.index_topk + 8u) * sizeof(float));
    const size_t scores_b     = std::max(align256(size_t(q_sub_max_) * ctx_len_ * sizeof(float)), blk_scores_b);
    const size_t sel_idx_b = align256(size_t(q_sub_max_) * h.index_topk * sizeof(int32_t));
    const size_t sel_cnt_b = align256(size_t(q_sub_max_) * sizeof(int32_t));
    const size_t tk_hist_b = align256(size_t(max_verify_n_) * 32u * 256u * sizeof(uint32_t));
    const size_t tk_meta_b = align256(size_t(max_verify_n_) * 128u * sizeof(uint32_t));
    const size_t splitk_b  = align256(size_t(max_verify_n_) * h.n_heads * 32u * (2u + max_rank_) * sizeof(float));

    d_k_pre_     = reinterpret_cast<float *>(p);    p += k_pre_b;
    d_c_         = reinterpret_cast<float *>(p);    p += c_b;
    d_kr_raw_    = reinterpret_cast<float *>(p);    p += kr_b;
    d_ki_raw_    = reinterpret_cast<float *>(p);    p += ki_b;
    d_qi_        = reinterpret_cast<float *>(p);    p += qi_b;
    d_q_abs_     = reinterpret_cast<float *>(p);    p += q_abs_b;
    d_o_abs_     = reinterpret_cast<float *>(p);    p += o_abs_b;
    d_scores_    = reinterpret_cast<float *>(p);    p += scores_b;
    d_sel_idx_   = reinterpret_cast<int32_t *>(p);  p += sel_idx_b;
    d_sel_cnt_   = reinterpret_cast<int32_t *>(p);  p += sel_cnt_b;
    d_topk_hist_ = reinterpret_cast<uint32_t *>(p); p += tk_hist_b;
    d_topk_meta_ = reinterpret_cast<uint32_t *>(p); p += tk_meta_b;
    d_splitk_    = reinterpret_cast<float *>(p);    p += splitk_b;

    stats_ = {};
    stats_.device_arena_bytes = total_bytes;
    stats_.kv_pool_bytes      = pool_bytes;
    stats_.workspace_bytes    = ws_bytes;
    initialized_ = true;
}

void Goss2MallardKv::release() noexcept {
    if (d_arena_ != nullptr) {
        (void)hipFree(d_arena_);
        d_arena_ = nullptr;
    }
    for (auto & lc : caches_) lc = {};
    d_k_pre_   = nullptr;
    d_c_       = nullptr;
    d_kr_raw_  = nullptr;
    d_ki_raw_  = nullptr;
    d_qi_      = nullptr;
    d_q_abs_   = nullptr;
    d_o_abs_   = nullptr;
    d_scores_  = nullptr;
    d_sel_idx_   = nullptr;
    d_sel_cnt_   = nullptr;
    d_topk_hist_ = nullptr;
    d_topk_meta_ = nullptr;
    d_splitk_    = nullptr;
    node_seq_len_.clear();
    node_frozen_.clear();
    owner_node_   = kInvalidNode;
    next_node_id_ = 1u;
    initialized_  = false;
    weights_      = nullptr;
    stats_        = {};
}

NodeId Goss2MallardKv::create_root() {
    const NodeId id = next_node_id_++;
    node_seq_len_[id] = 0u;
    node_frozen_[id]  = 0u;
    owner_node_       = id;
    return id;
}

NodeId Goss2MallardKv::fork(NodeId src) {
    const auto it = node_seq_len_.find(src);
    if (it == node_seq_len_.end()) return kInvalidNode;
    const NodeId id = next_node_id_++;
    node_seq_len_[id] = it->second;
    node_frozen_[id]  = 0u;
    return id;
}

uint32_t Goss2MallardKv::seq_len(NodeId id) const noexcept {
    const auto it = node_seq_len_.find(id);
    return (it != node_seq_len_.end()) ? it->second : 0u;
}

void Goss2MallardKv::prepare_append(NodeId id, uint32_t n_tokens) {
    auto it = node_seq_len_.find(id);
    if (it == node_seq_len_.end()) {
        std::fprintf(stderr, "[Goss2MallardKv] prepare_append unknown node %u\n", id);
        std::exit(2);
    }
    if (node_frozen_[id] != 0u) {
        std::fprintf(stderr, "[Goss2MallardKv] cannot append to frozen parent node %u after child fork diverged\n", id);
        std::exit(2);
    }
    if (owner_node_ != kInvalidNode && owner_node_ != id) {
        // Freeze the previous owner if it still exists so forked children can overwrite tail cleanly.
        if (node_seq_len_.count(owner_node_) != 0u) {
            node_frozen_[owner_node_] = 1u;
        }
    }
    if (it->second + n_tokens > ctx_len_) {
        std::fprintf(stderr, "[Goss2MallardKv] context overflow %u + %u > %u\n",
                     it->second, n_tokens, ctx_len_);
        std::exit(2);
    }
    owner_node_ = id;
    it->second += n_tokens;
}

void Goss2MallardKv::rollback(NodeId id, uint32_t new_seq_len) {
    auto it = node_seq_len_.find(id);
    if (it == node_seq_len_.end() || new_seq_len > it->second) {
        std::fprintf(stderr, "[Goss2MallardKv] invalid rollback node=%u target=%u\n", id, new_seq_len);
        std::exit(2);
    }
    it->second = new_seq_len;
}

void Goss2MallardKv::release_node(NodeId id) {
    node_seq_len_.erase(id);
    node_frozen_.erase(id);
    if (owner_node_ == id) owner_node_ = kInvalidNode;
}

bool Goss2MallardKv::all_linears_w8() const noexcept {
    if (weights_ == nullptr || !weights_->loaded()) return false;
    const auto & h = weights_->header();
    constexpr uint32_t w8 = static_cast<uint32_t>(goss::GossTier::W8_ROW);
    for (uint32_t i = 0u; i < h.n_gqa_layers; ++i) {
        const auto & lw = weights_->layer(i);
        if (!lw.has_k_scale) return false;
        if (lw.kv_a.desc.tier != w8 || lw.k_rope.desc.tier != w8 ||
            lw.idx_k.desc.tier != w8 || lw.idx_q.desc.tier != w8 ||
            lw.k_scale.desc.tier != w8) {
            return false;
        }
    }
    return true;
}

void Goss2MallardKv::store_and_attend(
        uint32_t gqa_idx, NodeId id,
        const float * d_q_rope, const float * d_k_norm_eff,
        const goss::GossTensorView * fallback_k_scale,
        const int32_t * d_ahi, const int32_t * d_alo,
        const int32_t * d_a8_trunk, int32_t * d_a8_tmp, const float * d_da,
        float * d_attn_out,
        uint32_t n, uint32_t pos_start,
        bool is_nl4_trunk, bool force_exact_gemm_w4,
        hipStream_t stream,
        bool a8_pre_unpacked) {
    (void)id;
    const auto & h  = weights_->header();
    const auto & lw = weights_->layer(gqa_idx);
    auto & lc       = caches_[gqa_idx];

    const int ni       = static_cast<int>(n);
    const int d_model  = static_cast<int>(h.d_model);
    const int n_heads  = static_cast<int>(h.n_heads);
    const int n_kv     = static_cast<int>(h.n_kv_heads);
    const int hd       = static_cast<int>(h.head_dim);
    const int rank     = static_cast<int>(lw.rank);
    const int kr_dim   = static_cast<int>(h.n_kv_heads * h.rope_dim);
    const int iq_dim   = static_cast<int>(h.index_n_heads * h.index_head_dim);
    const int ik_dim   = static_cast<int>(h.index_head_dim);
    const int ks_dim   = static_cast<int>(h.n_kv_heads * h.head_dim);
    const int S_cur    = static_cast<int>(pos_start + n);

    const goss::GossTensorView & kscale_view = lw.has_k_scale ? lw.k_scale : *fallback_k_scale;

    const bool need_a8 =
        (lw.kv_a.desc.tier == static_cast<uint32_t>(goss::GossTier::W8_ROW)) ||
        (lw.k_rope.desc.tier == static_cast<uint32_t>(goss::GossTier::W8_ROW)) ||
        (lw.idx_k.desc.tier == static_cast<uint32_t>(goss::GossTier::W8_ROW)) ||
        (lw.idx_q.desc.tier == static_cast<uint32_t>(goss::GossTier::W8_ROW)) ||
        (kscale_view.desc.tier == static_cast<uint32_t>(goss::GossTier::W8_ROW));

    const int32_t * a8_in = d_a8_trunk;
    if (need_a8 && !is_nl4_trunk) {
        if (!a8_pre_unpacked) {
            goss2_launch_unpack_a8split_to_i8(d_ahi, d_alo, d_a8_tmp, ni, d_model, stream);
        }
        a8_in = d_a8_tmp;
    }

    // 1. Write-side projections + q4_1 / (FP8 or INT8) cache appends
    launch_mallard_linear(kscale_view, d_ahi, d_alo, a8_in, d_da, d_k_pre_, ks_dim, ni, d_model, force_exact_gemm_w4, stream);
    launch_mallard_linear(lw.kv_a,     d_ahi, d_alo, a8_in, d_da, d_c_,     rank,   ni, d_model, force_exact_gemm_w4, stream);
    launch_mallard_linear(lw.k_rope,   d_ahi, d_alo, a8_in, d_da, d_kr_raw_, kr_dim, ni, d_model, force_exact_gemm_w4, stream);
    launch_mallard_linear(lw.idx_k,    d_ahi, d_alo, a8_in, d_da, d_ki_raw_, ik_dim, ni, d_model, force_exact_gemm_w4, stream);

    goss2_launch_mallard_rms_scale_s(d_k_pre_, lc.d_s_scale, ni, n_kv, hd, static_cast<int>(pos_start), h.rms_norm_eps, stream);
    goss2_launch_mallard_q4_pack_latent(d_c_, lc.d_latent_dm, lc.d_latent_qs, ni, rank, static_cast<int>(pos_start), stream);
    goss2_launch_mallard_krope_scale_rope_q4_pack(d_kr_raw_, lc.d_s_scale, d_k_norm_eff, lc.d_krope_dm, lc.d_krope_qs,
                                                  ni, n_kv, static_cast<int>(pos_start), h.rope_theta, stream);
    if (idx_int8_) {
        goss2_launch_mallard_idx_k_rope_i8_pack(
            d_ki_raw_, reinterpret_cast<int8_t *>(lc.d_idx_k_fp8), lc.d_idx_k_scale,
            ni, static_cast<int>(pos_start), h.rope_theta, stream);
    } else {
        goss2_launch_mallard_idx_k_rope_fp8_pack(d_ki_raw_, lc.d_idx_k_fp8, lc.d_idx_k_scale, ni, static_cast<int>(pos_start), h.rope_theta, stream);
    }

    // 2. Indexer queries (only if any token in this chunk crosses k_topk)
    const bool any_sparse = dsa_enabled_ && (pos_start + n > h.index_topk);
    if (any_sparse) {
        launch_mallard_linear(lw.idx_q, d_ahi, d_alo, a8_in, d_da, d_qi_, iq_dim, ni, d_model, force_exact_gemm_w4, stream);
        goss2_launch_mallard_idx_q_rope(d_qi_, ni, static_cast<int>(h.index_n_heads), static_cast<int>(pos_start), h.rope_theta, stream);
    }

    // 3. Read side: sub-blocked absorbed attention (q_sub <= 16 or 64)
    const bool is_prefill = (n > max_verify_n_);
    const bool use_splitk = !is_prefill;
    if (is_prefill) {
        ++stats_.prefill_calls;
        if (any_sparse) ++stats_.prefill_sparse_calls;
    } else {
        if (any_sparse) ++stats_.decode_sparse_calls;
        else            ++stats_.decode_dense_calls;
    }

    for (uint32_t lo = 0u; lo < n; lo += q_sub_max_) {
        const uint32_t hi       = std::min(n, lo + q_sub_max_);
        const int      tq       = static_cast<int>(hi - lo);
        const int      pos_q0   = static_cast<int>(pos_start + lo);
        const bool     use_sel  = dsa_enabled_ && (pos_start + hi > h.index_topk);
        const bool     use_blk8 = is_prefill && use_sel && (block_topk_ == 8u);

        const float * q_rope_sub   = d_q_rope   + static_cast<size_t>(lo) * n_heads * hd;
        float *       attn_out_sub = d_attn_out + static_cast<size_t>(lo) * n_heads * hd;

        if (use_sel) {
            const float * qi_sub = d_qi_ + static_cast<size_t>(lo) * iq_dim;
            const int blk_pool   = use_blk8 ? 8 : 1;
            const int sel_rows   = use_blk8 ? ((tq + 7) / 8) : tq;
            if (idx_int8_) {
                goss2_launch_mallard_indexer_score_i8(
                    qi_sub, reinterpret_cast<const int8_t *>(lc.d_idx_k_fp8), lc.d_idx_k_scale, d_scores_,
                    tq, S_cur, pos_q0, h.index_head_weight, blk_pool, stream);
            } else {
                goss2_launch_mallard_indexer_score(
                    qi_sub, lc.d_idx_k_fp8, lc.d_idx_k_scale, d_scores_,
                    tq, S_cur, pos_q0, h.index_head_weight, stream, blk_pool);
            }
            goss2_launch_mallard_topk_select(
                d_scores_, d_sel_idx_, d_sel_cnt_,
                sel_rows, S_cur, pos_q0, static_cast<int>(h.index_topk), static_cast<int>(h.index_topk), stream,
                d_topk_hist_, d_topk_meta_, blk_pool);
        }

        goss2_launch_mallard_absorb_q(
            q_rope_sub, d_k_norm_eff, lw.d_k_b, d_q_abs_,
            tq, n_heads, n_kv, rank, stream);

        if (is_prefill && tq >= 4 && (use_blk8 || (!use_sel && S_cur <= static_cast<int>(h.index_topk)))) {
            goss2_launch_mallard_attn_absorbed_tiled(
                d_q_abs_, q_rope_sub,
                lc.d_latent_dm, lc.d_latent_qs,
                lc.d_krope_dm, lc.d_krope_qs,
                lc.d_s_scale,
                d_sel_idx_, d_sel_cnt_,
                d_scores_, d_o_abs_,
                tq, n_heads, n_kv, rank, S_cur, pos_q0, static_cast<int>(h.index_topk),
                use_blk8 ? 8 : 0, stream);
        } else {
            goss2_launch_mallard_attn_absorbed(
                d_q_abs_, q_rope_sub,
                lc.d_latent_dm, lc.d_latent_qs,
                lc.d_krope_dm, lc.d_krope_qs,
                lc.d_s_scale,
                d_sel_idx_, d_sel_cnt_,
                d_splitk_, d_o_abs_,
                tq, n_heads, n_kv, rank, S_cur, pos_q0, static_cast<int>(h.index_topk),
                use_sel, use_splitk, stream);
        }

        goss2_launch_mallard_unabsorb_o(
            d_o_abs_, lw.d_v_b, attn_out_sub,
            tq, n_heads, n_kv, rank, stream);
    }
}

} // namespace goss2
