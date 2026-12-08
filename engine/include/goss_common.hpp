#pragma once

#include "goss_format.h"

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define HIP_CHECK(call)                                                                        \
    do {                                                                                       \
        hipError_t _e = (call);                                                                \
        if (_e != hipSuccess) {                                                                \
            std::fprintf(stderr, "HIP error %d (%s) at %s:%d\n",                               \
                         static_cast<int>(_e), hipGetErrorString(_e), __FILE__, __LINE__);     \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

namespace goss {

enum class GossKvType {
    Q8Q4,
    Q8Q8,
    F16,
    Mixed,
    PagedQ8Q8,
};

// Empirically verified Top-4 sensitive GQA layers (L11, L19, L35, L63):
// recovers 97.4% of q8q4->q8q8 mean3 KLD gain at 28,672 B/tok (2,800 MiB @ 100K,
// saving 600 MiB @ 100K vs uniform q8q8).
inline constexpr uint64_t kGossDefaultMixedQ8Mask =
    (1ull << 11) | (1ull << 19) | (1ull << 35) | (1ull << 63);

inline const char * goss_kv_type_name(GossKvType kv) noexcept {
    switch (kv) {
        case GossKvType::Q8Q4:      return "q8q4";
        case GossKvType::Q8Q8:      return "q8q8";
        case GossKvType::F16:       return "f16";
        case GossKvType::Mixed:     return "mixed";
        case GossKvType::PagedQ8Q8: return "paged";
    }
    return "q8q4";
}

struct GossConfig {
    std::string model_path;
    int         ctx_len       = 8192;   // -1 => auto (resolved from live VRAM at init)
    int         max_ctx       = 262144; // model max_position_embeddings
    int         ub            = 512;
    GossKvType  kv_type       = GossKvType::Q8Q4;
    uint64_t    kv_q8_layer_mask = kGossDefaultMixedQ8Mask;
    // Path B1: GDN-shadowed Mean-Key sparse paged Q8Q8 KV cache knobs.
    int         kv_pool_tokens      = 32768; // VRAM hot pool per GQA layer (multiple of 64)
    int         kv_active_tokens    = 16384; // Active Mean-Key Top-K per GQA layer (multiple of 64)
    bool        kv_sparse_all_pages = false; // Parity self-test: attend to 100% of pages in paged mode
    bool        verify_sha256 = true;   // header+directory+remap digest (~3-4 ms)
    bool        verify_full   = false;  // opt-in whole-file SHA-256 (~34 s)
    bool        use_hip_graph = true;
    // P2 F3: refuse an allocation that would leave less than this free, and
    // reserve room for the drafter when --draft is present.
    size_t      vram_reserve_bytes    = 384ull << 20;   // hard safety margin
    size_t      drafter_reserve_bytes = 0;              // ~1062 MiB when --draft
    // Opt-in W4A4_G256 prefill (graduated from goss/mooss/prefill_max).
    // Default false: the W4A8 path is bit-exact unchanged when this is off.
    // When true, prompt token slabs of >= 16 tokens run through W4A4_G256 and
    // the final prompt token always runs through the exact W4A8 n=1 path.
    bool        prefill_a4    = false;
};

struct GossVramStats {
    size_t weights_bytes     = 0;
    size_t gdn_state_bytes   = 0;
    size_t kv_cache_bytes    = 0;
    size_t scratch_bytes     = 0;
    size_t total_alloc_bytes = 0;
    size_t hip_free_bytes    = 0;
    size_t hip_total_bytes   = 0;
    size_t host_embd_bytes   = 0;
    // P2: how ctx_len was chosen and what the budget guaranteed.
    bool   ctx_auto                 = false;
    size_t ctx_plan_free_bytes      = 0;  // hipMemGetInfo free before KV+scratch
    size_t ctx_plan_reserve_bytes   = 0;  // 384 MiB + drafter reserve
    size_t ctx_plan_max_safe        = 0;  // planner result for this device
};

struct GossTensorView {
    void *         data  = nullptr;
    void *         scale = nullptr;
    GossTensorDesc desc{};
};

struct GossLayerWeights {
    bool is_full_attn = false;

    // Shared norms & FFN
    GossTensorView attn_norm;
    GossTensorView post_attention_norm;
    GossTensorView ffn_gate;
    GossTensorView ffn_up;
    GossTensorView ffn_down;

    // Gated DeltaNet (48 layers)
    GossTensorView attn_qkv_gate;
    GossTensorView ssm_beta_alpha;
    GossTensorView ssm_conv1d;
    GossTensorView ssm_a;
    GossTensorView ssm_dt_bias;
    GossTensorView ssm_norm;
    GossTensorView ssm_out;

    // Full GQA Attention (16 layers)
    GossTensorView attn_q;
    GossTensorView attn_k;
    GossTensorView attn_v;
    GossTensorView attn_output;
    GossTensorView attn_q_norm;
    GossTensorView attn_k_norm;
};

struct GossModelWeights {
    GossHeader                    header{};
    std::vector<uint32_t>         token_remap;
    std::vector<uint16_t>         token_embd_f16;
    void *                        d_weight_arena     = nullptr;
    size_t                        weight_arena_bytes = 0;
    std::vector<GossLayerWeights> layers;
    GossTensorView                output_norm;
    GossTensorView                output;

    GossModelWeights() = default;
    GossModelWeights(const GossModelWeights &) = delete;
    GossModelWeights & operator=(const GossModelWeights &) = delete;

    GossModelWeights(GossModelWeights && other) noexcept { *this = std::move(other); }
    GossModelWeights & operator=(GossModelWeights && other) noexcept {
        if (this != &other) {
            release();
            header             = other.header;
            token_remap        = std::move(other.token_remap);
            token_embd_f16     = std::move(other.token_embd_f16);
            d_weight_arena     = other.d_weight_arena;
            weight_arena_bytes = other.weight_arena_bytes;
            layers             = std::move(other.layers);
            output_norm        = other.output_norm;
            output             = other.output;
            other.d_weight_arena     = nullptr;
            other.weight_arena_bytes = 0;
        }
        return *this;
    }

    ~GossModelWeights() { release(); }

    void release() noexcept {
        if (d_weight_arena != nullptr) {
            (void)hipFree(d_weight_arena);
            d_weight_arena = nullptr;
        }
        weight_arena_bytes = 0;
    }
};

} // namespace goss
