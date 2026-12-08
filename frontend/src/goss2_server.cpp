// SPDX-License-Identifier: MIT
#include "goss2_dmtp.hpp"
#include "goss2_native_mtp.hpp"
#include "goss2_spec_compat.hpp"
#include "goss2_spine.hpp"
#include "goss2_trunk_probe.hpp"
#include "goss_request.hpp"
#include "goss_sam.hpp"
#include "goss_tokenizer.hpp"
#include "goss_validate.h"

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <pthread.h>
#include <random>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>

namespace {
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
using Pieces = goss::GossReasoningSplitter::Pieces;
using Emit = std::function<bool(const Pieces &)>;

struct Config {
    goss2::SpineConfig spine;
    std::string tokenizer;
    std::string mtp_path;
    std::string dmtp_path;
    std::string w8_gqa_path;
    goss2::W8GqaMode w8_gqa_mode = goss2::W8GqaMode::Disabled;
    bool w8_gqa_mode_explicit = false;
    std::string host = "127.0.0.1";
    int port = 8080;
    uint32_t mtp_steps = 2;
    bool use_sam = false;
    bool sam_explicit = false;
    bool gpu_topk = true;
    bool adaptive_draft = true;
    bool auto_pool = false;
    bool dry_run = false;
    uint32_t max_draft = 0u;
    int sam_min_match = 4;
    goss::GossReasoningEffort effort = goss::GossReasoningEffort::Medium;
    int thinking_budget = 1024;
    int default_max_tokens = 2048;
    bool trunk_auto = true;
    bool split_reasoning = true;
};

struct Request {
    bool chat = true;
    bool stream = false;
    goss::GossRequestPolicy policy;
    goss::GossToolsParams tools;
    goss::GossSamplingParams sampling;
    goss::GossThinkingParams thinking;
    std::vector<int32_t> tokens;
};

struct Result {
    size_t prompt = 0;
    size_t cached = 0;
    size_t generated = 0;
    size_t thinking = 0;
    size_t spec_steps = 0;
    size_t sam_hits = 0;
    size_t adapt_g1_steps = 0;
    size_t adapt_g2_steps = 0;
    bool budget_hit = false;
    double prefill_ms = 0;
    double decode_ms = 0;
    const char * finish = "stop";

    Json usage() const {
        return {{"prompt_tokens", prompt}, {"completion_tokens", generated},
                {"total_tokens", prompt + generated}, {"prompt_tokens_details", {{"cached_tokens", cached}}}};
    }

    Json timings() const {
        const auto rate = [](size_t count, double ms) {
            return ms > 0 ? double(count) * 1000 / ms : 0;
        };
        const double tau = spec_steps > 0 ? double(generated) / double(spec_steps) : (generated > 0 ? 1.0 : 0.0);
        return {{"prompt_n", prompt - cached}, {"prompt_ms", prefill_ms}, {"cache_n", cached},
                {"prompt_per_second", rate(prompt - cached, prefill_ms)},
                {"predicted_n", generated}, {"predicted_ms", decode_ms},
                {"predicted_per_second", rate(generated, decode_ms)},
                {"decode_tok_s", rate(generated, decode_ms)}, {"thinking_tokens", thinking},
                {"thinking_budget_hit", budget_hit},
                {"spec_steps", spec_steps}, {"spec_tau", tau}, {"sam_hits", sam_hits},
                {"adapt_g1_steps", adapt_g1_steps}, {"adapt_g2_steps", adapt_g2_steps}};
    }
};

inline double tranche_ratio_R(bool is_mallard, int32_t pos) noexcept {
    if (!is_mallard) {
        if (pos < 12000) return 1.138;
        if (pos < 28000) return 1.186;
        if (pos < 49000) return 1.213;
        return 1.376;
    }
    if (pos < 12000) return 1.198;
    if (pos < 28000) return 1.218;
    if (pos < 49000) return 1.242;
    return 1.280;
}

double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

bool prefix_of(const std::vector<int32_t> & prefix, const std::vector<int32_t> & tokens) {
    return prefix.size() <= tokens.size() && std::equal(prefix.begin(), prefix.end(), tokens.begin());
}

void reply(httplib::Response & out, const Json & body) {
    out.set_content(body.dump(), "application/json");
}

void error(httplib::Response & out, int status, const std::string & message,
           const char * type = "invalid_request_error") {
    out.status = status;
    reply(out, {{"error", {{"message", message}, {"type", type}, {"code", status}}}});
}

bool extract_content(const Json & value, std::string & out) {
    if (value.is_null()) return true;
    if (value.is_string()) {
        out = value.get<std::string>();
        return true;
    }
    if (!value.is_array()) return false;
    for (const auto & part : value) {
        if (!part.is_object() || !part.contains("text") || !part["text"].is_string()) return false;
        if (part.contains("type") && part["type"] != "text") return false;
        out += part["text"].get_ref<const std::string &>();
    }
    return true;
}

bool read_request(const Json & body, const Config & cfg, const goss::GossTokenizer & tok,
                  Request & req, httplib::Response & out) {
    if (!body.is_object()) {
        error(out, 400, "Invalid JSON request body");
        return false;
    }
    std::string problem;
    if (!goss::reject_unsupported_options(body, problem, &req.policy)) {
        error(out, 400, problem, "unsupported_parameter");
        return false;
    }
    const int ctx = cfg.spine.ledger.ctx_len;
    if (!req.chat) {
        for (const auto * field : {"reasoning_effort", "tools", "tool_choice", "parallel_tool_calls",
                                   "chat_template_kwargs", "thinking_budget", "max_thinking_tokens"}) {
            if (body.contains(field) && !body[field].is_null()) {
                error(out, 400, std::string(field) + " applies to chat completions only", "unsupported_parameter");
                return false;
            }
        }
    }
    if (!goss::parse_stream_flag(body, req.stream, problem) ||
        !goss::parse_sampling_params(body, req.chat ? cfg.default_max_tokens : 256, ctx, req.sampling, problem) ||
        !goss::parse_thinking_params(body, req.chat ? cfg.effort : goss::GossReasoningEffort::None,
                                     ctx, req.thinking, problem)) {
        error(out, 400, problem);
        return false;
    }
    if (req.chat) {
        req.thinking.split_reasoning = cfg.split_reasoning;
        if (!req.thinking.budget_explicit) {
            req.thinking.thinking_budget = req.thinking.thinking_enabled ? cfg.thinking_budget : 0;
        }
    }
    std::string prompt;
    if (req.chat) {
        if (!goss::parse_tools_params(body, req.tools, problem)) {
            error(out, 400, problem);
            return false;
        }
        if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
            error(out, 400, "'messages' must be a non-empty array");
            return false;
        }
        std::vector<goss::GossChatMessage> messages;
        for (const auto & item : body["messages"]) {
            if (!item.is_object() || !item.contains("role") || !item["role"].is_string()) {
                error(out, 400, "Each message must have a string role");
                return false;
            }
            goss::GossChatMessage message;
            message.role = item["role"].get<std::string>();
            if (!goss::validate_role(message.role, problem) || !goss::validate_message_shape(item, problem)) {
                error(out, 400, problem);
                return false;
            }
            if (item.contains("content") && !extract_content(item["content"], message.content)) {
                error(out, 400, "Message content must contain text");
                return false;
            }
            if (message.role == "assistant") {
                if (item.contains("reasoning_content") && item["reasoning_content"].is_string()) {
                    message.reasoning = item["reasoning_content"].get<std::string>();
                }
                if (!goss::parse_message_tool_calls(item, message.tool_calls, problem)) {
                    error(out, 400, problem);
                    return false;
                }
            }
            messages.push_back(std::move(message));
        }
        goss::GossChatTemplateOptions opts;
        opts.reasoning_effort = req.thinking.effort;
        opts.tools = req.tools;
        prompt = tok.format_chatml(messages, opts);
    } else {
        if (!body.contains("prompt") || !body["prompt"].is_string()) {
            error(out, 400, "'prompt' must be a string");
            return false;
        }
        req.thinking.split_reasoning = false;
        req.thinking.thinking_enabled = false;
        req.thinking.thinking_budget = 0;
        prompt = body["prompt"].get<std::string>();
    }

    req.tokens = tok.encode(prompt);
    if (req.tokens.empty() || req.tokens.size() >= size_t(ctx)) {
        error(out, 400, "Prompt must contain at least one token and fit within the context limit");
        return false;
    }
    if (req.policy.has_ignored()) out.set_header("X-Goss-Ignored-Params", req.policy.ignored_header());
    return true;
}

[[maybe_unused]] const char * prefill_a4_mode_name(goss2::PrefillA4Mode m) noexcept {
    switch (m) {
        case goss2::PrefillA4Mode::Off:     return "off";
        case goss2::PrefillA4Mode::All:     return "all";
        case goss2::PrefillA4Mode::FfnOnly: return "ffn";
        default:                            return "off";
    }
}

const char * prefill_pv_mode_name(goss2::PrefillPvMode m) noexcept {
    switch (m) {
        case goss2::PrefillPvMode::Auto:      return "auto";
        case goss2::PrefillPvMode::Fp32Opt:   return "fp32";
        case goss2::PrefillPvMode::F16Pscale: return "f16_pscale";
        default:                              return "auto";
    }
}

const char * prefill_flush_mode_name(goss2::PrefillFlushMode m) noexcept {
    switch (m) {
        case goss2::PrefillFlushMode::StockSync: return "sync";
        case goss2::PrefillFlushMode::AsyncSdma: return "async";
        case goss2::PrefillFlushMode::LazyEvict: return "lazy";
        default:                                 return "lazy";
    }
}

void populate_trunk_and_verify_ledger(const goss2::SpineConfig & spine_cfg,
                                      uint32_t dmtp_n_taps,
                                      goss2::LedgerConfig & ledger,
                                      goss2::GossFileProbeInfo * out_info = nullptr) {
    goss2::GossFileProbeInfo info{};
    std::string probe_err;
    const bool probed = goss2::probe_goss_file_info(spine_cfg.model_path, info, &probe_err);
    const goss2::DetectedTrunk got = probed ? info.trunk : goss2::DetectedTrunk::Unknown;
    const goss2::DetectedTrunk want = (spine_cfg.trunk_format == goss2::TrunkFormat::Nl4I8G256)
                                    ? goss2::DetectedTrunk::Nl4I8G256
                                    : goss2::DetectedTrunk::SymW4G256;
    if (got != want) {
        throw std::runtime_error(
            std::string("Trunk mismatch on '") + spine_cfg.model_path + "': expected " +
            goss2::detected_trunk_name(want) + ", container encodes " +
            goss2::detected_trunk_name(got) + (probe_err.empty() ? "" : (" (" + probe_err + ")")) +
            " — pass --trunk " + goss2::detected_trunk_name(got));
    }
    if (info.vram_weight_bytes > 0ull) {
        ledger.geom.trunk_weight_bytes = info.vram_weight_bytes;
    }
    if (out_info != nullptr) *out_info = info;

    const auto & geom = ledger.geom;
    const bool need_verify_tape = spine_cfg.enable_verify_tape || spine_cfg.enable_dmtp_taps || spine_cfg.enable_eagle_taps;
    if (need_verify_tape) {
        const auto plan = goss2::build_macro_block_plan(geom, spine_cfg.loop);
        const uint32_t n_gdn_spaces = plan.total_kv_spaces * 3u;
        const size_t tape_conv_width = (2ull * geom.gdn_k_heads + geom.gdn_v_heads) * geom.gdn_head_dim;
        const auto tape_layout = goss::goss_gdn_tape_layout(
            ledger.max_verify_n, geom.gdn_k_heads, geom.gdn_v_heads, geom.gdn_head_dim, tape_conv_width);
        ledger.verify_workspace_bytes += uint64_t(n_gdn_spaces) * tape_layout.layer_bytes;
        if (spine_cfg.enable_eagle_taps) {
            ledger.verify_workspace_bytes += 3ull * goss2::align256(uint64_t(ledger.ub) * geom.d_model * sizeof(float));
        }
        if (spine_cfg.enable_dmtp_taps && dmtp_n_taps > 0u) {
            ledger.verify_workspace_bytes += uint64_t(dmtp_n_taps)
                                           * goss2::align256(uint64_t(ledger.max_verify_n) * geom.d_model * sizeof(float));
        }
    }
}

void resolve_trunk_format(Config & cfg) {
    if (!cfg.trunk_auto) return;
    goss2::GossFileProbeInfo info{};
    std::string probe_err;
    if (!goss2::probe_goss_file_info(cfg.spine.model_path, info, &probe_err) ||
        info.trunk == goss2::DetectedTrunk::Unknown) {
        throw std::runtime_error(
            std::string("Unable to auto-detect trunk format on '") + cfg.spine.model_path + "'" +
            (probe_err.empty() ? "" : (" (" + probe_err + ")")) + " — pass --trunk w4|nl4");
    }
    cfg.spine.trunk_format = (info.trunk == goss2::DetectedTrunk::Nl4I8G256)
                           ? goss2::TrunkFormat::Nl4I8G256
                           : goss2::TrunkFormat::SymW4G256;
}

goss2::SpecPlanResult build_spec_plan(const Config & cfg, uint32_t vocab_size) {
    goss2::SpecPlanRequest sreq{};
    sreq.geom              = cfg.spine.ledger.geom;
    sreq.target_vocab_size = vocab_size;
    sreq.max_verify_n      = cfg.spine.ledger.max_verify_n;
    sreq.ub                = cfg.spine.ledger.ub;
    sreq.mallard_active    = !cfg.spine.mallard_path.empty();
    sreq.mtp_path          = cfg.mtp_path;
    sreq.mtp_steps         = cfg.mtp_steps;
    sreq.dmtp_path         = cfg.dmtp_path;
    sreq.use_sam           = cfg.use_sam;
    sreq.sam_explicit      = cfg.sam_explicit;
    sreq.adaptive_draft    = cfg.adaptive_draft;
    sreq.max_draft         = cfg.max_draft;
    return goss2::resolve_speculative_plan(sreq);
}

int run_dry_run(const Config & cfg) {
    const auto remap = goss::GossTokenizer::read_goss_remap(cfg.spine.model_path);
    goss::GossTokenizer tokenizer;
    tokenizer.load(cfg.tokenizer, remap);
    const uint32_t vocab_size = static_cast<uint32_t>(tokenizer.vocab_size());

    const auto spec_plan = build_spec_plan(cfg, vocab_size);
    for (const auto & w : spec_plan.warnings) {
        std::printf("[goss2-server] %s\n", w.c_str());
    }
    if (!spec_plan.ok) {
        std::string joined;
        for (size_t i = 0; i < spec_plan.errors.size(); ++i) {
            if (i > 0u) joined += "; ";
            joined += spec_plan.errors[i];
        }
        throw std::runtime_error(joined);
    }

    goss2::SpineConfig spine_cfg = cfg.spine;
    spine_cfg.ledger.drafter_expects_mall    = spec_plan.drafter_expects_mall;
    spine_cfg.ledger.mall_drafter_vram_bytes = spec_plan.mall_drafter_vram_bytes;
    spine_cfg.ledger.drafter_vram_bytes      = spec_plan.total_drafter_vram_bytes;
    spine_cfg.enable_dmtp_taps               = spec_plan.dmtp_active;
    spine_cfg.enable_verify_tape             = spec_plan.spec_enabled;

    goss2::W8GqaMode eff_w8_mode = cfg.w8_gqa_mode;
    if (!cfg.w8_gqa_path.empty() && eff_w8_mode != goss2::W8GqaMode::Disabled) {
        goss2::G2w8Header whdr{};
        std::string w8_err;
        if (!goss2::probe_w8_gqa_header(cfg.w8_gqa_path, whdr, &w8_err)) {
            throw std::runtime_error(w8_err);
        }
        if (!spine_cfg.mallard_path.empty() &&
            (eff_w8_mode == goss2::W8GqaMode::KvOnly || eff_w8_mode == goss2::W8GqaMode::KvAndOut)) {
            eff_w8_mode = goss2::W8GqaMode::OutOnly;
        }
        spine_cfg.sdma_ring_slots = 3u;
        spine_cfg.ledger.sdma_ring_bytes = 3ull * goss2::w8_gqa_slot_bytes(whdr, eff_w8_mode);
    }

    goss2::GossFileProbeInfo info{};
    populate_trunk_and_verify_ledger(spine_cfg, spec_plan.dmtp_n_taps, spine_cfg.ledger, &info);

    if (!spine_cfg.mallard_path.empty()) {
        std::ifstream mf(spine_cfg.mallard_path, std::ios::binary);
        goss2::G2mlHeader mh{};
        if (!mf || !mf.read(reinterpret_cast<char *>(&mh), sizeof(mh)) || !goss2::validate_g2ml_header(mh)) {
            throw std::runtime_error("Invalid Mallard G2ML header: " + spine_cfg.mallard_path);
        }
        const auto & geom = spine_cfg.ledger.geom;
        if (mh.d_model != geom.d_model || mh.n_heads != geom.n_heads ||
            mh.n_kv_heads != geom.n_kv_heads || mh.head_dim != geom.head_dim ||
            mh.n_gqa_layers != geom.n_gqa_layers()) {
            throw std::runtime_error("Mallard G2ML geometry disagrees with ModelGeometry");
        }
        uint64_t max_rec = 0ull;
        for (uint32_t i = 0u; i < mh.n_gqa_layers; ++i) {
            max_rec = std::max(max_rec, goss2::mallard_mla_record_bytes(mh.mla_kv_ranks[i], mh.n_kv_heads, mh.rope_dim));
        }
        spine_cfg.ledger.mallard_kv = true;
        spine_cfg.ledger.mallard_kv_bytes_per_token = goss2::mallard_kv_bytes_per_token(
            mh.mla_kv_ranks, mh.n_gqa_layers, mh.n_kv_heads, mh.rope_dim, mh.index_head_dim);
        spine_cfg.ledger.mallard_max_layer_record_bytes = max_rec;
        spine_cfg.ledger.mallard_weight_bytes = mh.file_bytes - mh.payload_offset;
        spine_cfg.ledger.mallard_workspace_bytes = goss2::Goss2MallardKv::compute_workspace_bytes(
            mh, spine_cfg.ledger.ctx_len, spine_cfg.ledger.ub, spine_cfg.ledger.max_verify_n);
        spine_cfg.ledger.mallard_topk = mh.index_topk;
    }

    uint32_t resolved_pool = spine_cfg.ledger.pool_tokens;
    goss2::LedgerReport rep;
    if (cfg.auto_pool && spine_cfg.mallard_path.empty()) {
        const auto sized = goss2::auto_size_pool_tokens(spine_cfg.ledger);
        resolved_pool = sized.pool_tokens;
        rep = sized.report;
    } else {
        rep = goss2::evaluate_ledger(spine_cfg.ledger);
    }

    std::printf("[goss2-server --dry-run] ok=%s model=%s trunk=%s(head=%s) ctx=%u pool=%u(%s) active=%u "
                "mallard=%s w8_gqa=%s spec_mode=%s mtp=%s dmtp=%s(narrow=%s) mtp_steps=%u max_draft=%u sam=%s "
                "gpu_topk=%s gpu_prefill_topk=%s prefill_pv=%s prefill_flush=%s free_after_alloc_mib=%.2f\n",
                rep.ok ? "true" : "false",
                std::filesystem::path(cfg.spine.model_path).filename().c_str(),
                goss2::detected_trunk_name(info.trunk),
                goss::tier_name(info.output_tier),
                spine_cfg.ledger.ctx_len,
                resolved_pool,
                cfg.auto_pool ? "auto" : "fixed",
                spine_cfg.ledger.active_tokens,
                spine_cfg.mallard_path.empty() ? "off" : "on",
                goss2::w8_gqa_mode_name(eff_w8_mode),
                spec_plan.mode_name.c_str(),
                spec_plan.mtp_active ? "on" : "off",
                spec_plan.dmtp_active ? "on" : "off",
                spec_plan.dmtp_narrow ? "yes" : "no",
                spec_plan.eff_mtp_steps,
                spec_plan.eff_max_draft,
                spec_plan.sam_active ? "on" : "off",
                cfg.gpu_topk ? "on" : "off",
                cfg.spine.gpu_prefill_topk ? "on" : "off",
                prefill_pv_mode_name(cfg.spine.prefill_pv_mode),
                prefill_flush_mode_name(cfg.spine.prefill_flush_mode),
                double(rep.vram_free_after_alloc) / goss2::kMiB);
    std::printf("%s", rep.format().c_str());
    return rep.ok ? 0 : 2;
}

class Model {
public:
    explicit Model(const Config & cfg)
        : name(std::filesystem::path(cfg.spine.model_path).filename().string()),
          ctx_(cfg.spine.ledger.ctx_len), ub_(cfg.spine.ledger.ub),
          page_tokens_(cfg.spine.ledger.geom.page_tokens),
          sam_min_match_(cfg.sam_min_match) {
        auto remap = goss::GossTokenizer::read_goss_remap(cfg.spine.model_path);
        tokenizer.load(cfg.tokenizer, remap);
        {
            goss::GossHeader hdr{};
            std::ifstream mf(cfg.spine.model_path, std::ios::binary);
            if (mf.read(reinterpret_cast<char *>(&hdr), sizeof(hdr)) &&
                std::memcmp(hdr.magic, goss::GOSS_MAGIC, 4) == 0) {
                model_header_sha256_ = goss::hex32(hdr.header_dir_sha256);
                bool has_payload_sha = false;
                for (uint8_t b : hdr.payload_sha256) {
                    if (b != 0u) {
                        has_payload_sha = true;
                        break;
                    }
                }
                if (has_payload_sha) {
                    model_payload_sha256_ = goss::hex32(hdr.payload_sha256);
                }
                model_file_bytes_ = hdr.file_bytes;
            }
        }
        const uint32_t vocab_size = static_cast<uint32_t>(tokenizer.vocab_size());
        const auto spec_plan = build_spec_plan(cfg, vocab_size);
        for (const auto & w : spec_plan.warnings) {
            std::printf("[goss2-server] %s\n", w.c_str());
        }
        if (!spec_plan.ok) {
            std::string joined;
            for (size_t i = 0; i < spec_plan.errors.size(); ++i) {
                if (i > 0u) joined += "; ";
                joined += spec_plan.errors[i];
            }
            throw std::runtime_error(joined);
        }

        mtp_steps_      = spec_plan.eff_mtp_steps;
        use_sam_        = spec_plan.sam_active;
        adaptive_draft_ = spec_plan.adaptive_active;
        eff_max_draft_  = spec_plan.eff_max_draft;
        spec_mode_      = spec_plan.mode_name;
        spec_enabled_   = spec_plan.spec_enabled;

        goss2::SpineConfig spine_cfg = cfg.spine;
        if (spec_plan.dmtp_active) {
            dmtp_.init(cfg.dmtp_path, cfg.spine.ledger.ub);
            spine_cfg.enable_dmtp_taps = true;
            spine_.set_dmtp_tap_layers(dmtp_.header().target_layers, dmtp_.header().n_taps);
        }
        if (spec_plan.mtp_active) {
            mtp_.init(cfg.mtp_path, vocab_size, 4096u);
        }
        spine_cfg.ledger.drafter_expects_mall    = spec_plan.drafter_expects_mall;
        spine_cfg.ledger.mall_drafter_vram_bytes = spec_plan.mall_drafter_vram_bytes;
        spine_cfg.ledger.drafter_vram_bytes      = spec_plan.total_drafter_vram_bytes;
        if (spec_enabled_) {
            spine_cfg.enable_verify_tape = true;
            const size_t D = goss2::Goss2NativeMtp::kDModel;
            if (mtp_.initialized()) {
                HIP_CHECK(hipMalloc(&d_h_cur_, D * sizeof(float)));
                HIP_CHECK(hipMalloc(&d_h_tail_, static_cast<size_t>(ub_) * D * sizeof(float)));
                HIP_CHECK(hipMalloc(&d_h_checkpoint_, D * sizeof(float)));
                mtp_logits_.resize(tokenizer.vocab_size());
            }
            verify_logits_.resize(static_cast<size_t>(goss2::Goss2NativeMtp::kMaxBatch) * tokenizer.vocab_size());
        }
        goss2::W8GqaMode eff_w8_mode = cfg.w8_gqa_mode;
        if (!cfg.w8_gqa_path.empty() && eff_w8_mode != goss2::W8GqaMode::Disabled) {
            std::string w8_err;
            if (!w8_sidecar_.load(cfg.w8_gqa_path, &w8_err)) {
                throw std::runtime_error(w8_err);
            }
            if (!spine_cfg.mallard_path.empty() &&
                (eff_w8_mode == goss2::W8GqaMode::KvOnly || eff_w8_mode == goss2::W8GqaMode::KvAndOut)) {
                eff_w8_mode = goss2::W8GqaMode::OutOnly;
            }
            spine_cfg.sdma_ring_slots = 3u;
            spine_cfg.ledger.sdma_ring_bytes = w8_sidecar_.required_ring_bytes(eff_w8_mode, 3u);
        }
        if (cfg.auto_pool && spine_cfg.mallard_path.empty()) {
            goss2::LedgerConfig probe_ledger = spine_cfg.ledger;
            const uint32_t dmtp_n_taps = dmtp_.initialized() ? dmtp_.header().n_taps : 0u;
            populate_trunk_and_verify_ledger(spine_cfg, dmtp_n_taps, probe_ledger);
            const auto sized = goss2::auto_size_pool_tokens(probe_ledger);
            if (!sized.ok) {
                throw std::runtime_error("--pool auto could not find a feasible pool size:\n" + sized.report.format());
            }
            spine_cfg.ledger.pool_tokens = sized.pool_tokens;
        }
        pool_tokens_ = spine_cfg.ledger.pool_tokens;
        w8_gqa_mode_ = w8_sidecar_.loaded() ? eff_w8_mode : goss2::W8GqaMode::Disabled;
        spine_.init(spine_cfg);
        if (w8_sidecar_.loaded() && w8_gqa_mode_ != goss2::W8GqaMode::Disabled) {
            spine_.bind_w8_gqa(w8_sidecar_.binding(w8_gqa_mode_));
        }
        spine_.set_gpu_topk(cfg.gpu_topk);
        if (dmtp_.initialized()) {
            spine_.set_dmtp_tap_capture(true);
        }
        if (tokenizer.vocab_size() != spine_.vocab_size()) {
            throw std::runtime_error("The tokenizer mapping does not match the target vocabulary");
        }
        logits_.resize(spine_.vocab_size());
        checkpoint_logits_.resize(spine_.vocab_size());
    }

    ~Model() {
        if (d_h_cur_ != nullptr) (void)hipFree(d_h_cur_);
        if (d_h_tail_ != nullptr) (void)hipFree(d_h_tail_);
        if (d_h_checkpoint_ != nullptr) (void)hipFree(d_h_checkpoint_);
    }

    bool spec_active() const noexcept { return spec_enabled_; }
    bool mtp_active() const noexcept { return mtp_.initialized() && mtp_steps_ > 0u; }
    bool dmtp_active() const noexcept { return dmtp_.initialized(); }
    bool dmtp_narrow() const noexcept { return dmtp_.initialized() && dmtp_.is_narrow(); }
    double dmtp_vram_mib() const noexcept {
        return dmtp_.initialized() ? double(dmtp_.vram_bytes()) / goss2::kMiB : 0.0;
    }
    bool sam_active() const noexcept { return use_sam_; }
    bool adaptive_draft_active() const noexcept {
        return adaptive_draft_ && dmtp_.initialized() && dmtp_.has_selector();
    }
    const std::string & spec_mode() const noexcept { return spec_mode_; }
    uint32_t max_draft() const noexcept { return eff_max_draft_; }
    bool mallard_active() const noexcept { return spine_.mallard_active(); }
    bool mallard_idx_int8() const noexcept { return spine_.mallard_active() && spine_.mallard_idx_int8(); }
    uint32_t mallard_block_topk() const noexcept { return spine_.mallard_active() ? spine_.mallard_block_topk() : 0u; }
    goss2::W8GqaMode w8_gqa_mode() const noexcept { return w8_gqa_mode_; }
    uint32_t mtp_steps() const noexcept { return mtp_steps_; }
    uint32_t pool_tokens() const noexcept { return pool_tokens_; }
    const std::string & model_header_sha256() const noexcept { return model_header_sha256_; }
    const std::string & model_payload_sha256() const noexcept { return model_payload_sha256_; }
    uint64_t model_file_bytes() const noexcept { return model_file_bytes_; }

    Result generate(const Request & req, const Emit & emit, const std::function<bool()> & writable) {
        std::lock_guard lock(mutex_);
        struct ProcessingGuard {
            std::atomic<bool> & flag;
            explicit ProcessingGuard(std::atomic<bool> & f) : flag(f) {
                flag.store(true, std::memory_order_release);
            }
            ~ProcessingGuard() { flag.store(false, std::memory_order_release); }
        } busy_guard(processing);
        Result result;
        result.prompt = req.tokens.size();
        const auto available = [&] { return !stopping.load() && writable(); };
        if (!available()) return result;
        const size_t limit = std::min<size_t>(req.sampling.max_tokens, ctx_ - req.tokens.size());
        live_tokens_.reserve(req.tokens.size() + limit);
        const auto prefill = Clock::now();
        if (!prepare(req.tokens, available, result.cached)) {
            result.prefill_ms = milliseconds(prefill);
            return result;
        }
        result.prefill_ms = milliseconds(prefill);
        const auto decode = Clock::now();
        goss::GossSampler sampler(req.sampling);
        goss::GossSamplingParams draft_sampling = req.sampling;
        if (draft_sampling.seed >= 0) {
            draft_sampling.seed = static_cast<int64_t>(
                (static_cast<uint64_t>(draft_sampling.seed) + 0x9e3779b97f4a7c15ull) & 0x7fffffffffffffffull);
        }
        goss::GossSampler draft_sampler(draft_sampling);
        goss::GossPenaltyState penalty;
        if (req.sampling.has_penalties()) penalty.reset(logits_.size(), req.sampling.penalties);
        goss::GossUtf8StreamDecoder utf8;
        goss::GossStopFilter stop(req.sampling.stop);
        goss::GossReasoningSplitter splitter;
        splitter.reset(req.thinking.thinking_enabled);
        goss::GossThinkingBudget budget{req.thinking.thinking_budget, 0, splitter.in_reasoning(), false};
        bool connected = true;

        const bool sam_ok = use_sam_ && !penalty.active();
        if (sam_ok) {
            sam_.reset(req.tokens.size() + limit);
            for (int32_t t : req.tokens) sam_.append(t);
        }

        auto text = [&](const std::string & bytes) {
            if (bytes.empty()) return true;
            const Pieces piece = splitter.push(bytes);
            return req.thinking.split_reasoning ? emit(piece) : emit(Pieces{"", bytes});
        };
        auto accept = [&](int32_t token) {
            ++result.generated;
            if (penalty.active()) penalty.add(token);
            const bool ok = text(stop.push(utf8.push_token(tokenizer, token, true)));
            budget.in_thinking = splitter.in_reasoning();
            return ok;
        };

        auto inject_think_close = [&]() -> bool {
            const auto close = tokenizer.encode(goss::kGossThinkCloseInjection);
            if (close.empty() || result.generated + close.size() >= limit) {
                result.finish = "length";
                return false;
            }
            const Pieces held = splitter.force_close();
            if (req.thinking.split_reasoning && !emit(held)) {
                connected = false;
                return false;
            }
            budget.hit = true;
            budget.in_thinking = false;
            size_t delivered = 0;
            for (int32_t token : close) {
                if (!accept(token)) {
                    connected = false;
                    break;
                }
                if (stop.stopped()) break;
                ++delivered;
            }
            if (delivered != 0) {
                feed(close.data(), delivered);
                if (sam_ok) {
                    for (size_t i = 0; i < delivered; ++i) sam_.append(close[i]);
                }
            }
            return connected && !stop.stopped();
        };

        if (!spec_enabled_) {
            for (; result.generated < limit && available(); ) {
                if (budget.exhausted() && !inject_think_close()) break;
                const int32_t token = req.sampling.is_greedy()
                    ? sampler.argmax_penalized(logits_.data(), logits_.size(), &penalty)
                    : sampler.sample_penalized(logits_.data(), logits_.size(), &penalty);
                const auto & eos = tokenizer.eos_token_ids();
                if (token < 0 || std::find(eos.begin(), eos.end(), token) != eos.end()) break;
                if (budget.in_thinking) ++budget.spent;
                if (!accept(token)) {
                    connected = false;
                    break;
                }
                if (stop.stopped()) break;
                if (result.generated < limit) feed(&token, 1);
            }
        } else {
            const int V = static_cast<int>(logits_.size());
            const size_t D = goss2::Goss2NativeMtp::kDModel;
            const auto & eos = tokenizer.eos_token_ids();
            const auto is_eos = [&](int32_t t) {
                return t < 0 || std::find(eos.begin(), eos.end(), t) != eos.end();
            };

            bool have_cur = false;
            int32_t cur_tok = 0;
            float adapt_calib = 0.90f;
            float adapt_pt1   = 0.78f;
            while (result.generated < limit && available()) {
                if (!have_cur) {
                    if (budget.exhausted() && !inject_think_close()) break;
                    const int32_t token = req.sampling.is_greedy()
                        ? sampler.argmax_penalized(logits_.data(), V, &penalty)
                        : sampler.sample_penalized(logits_.data(), V, &penalty);
                    if (is_eos(token)) break;
                    if (budget.in_thinking) ++budget.spent;
                    if (!accept(token)) {
                        connected = false;
                        break;
                    }
                    ++result.spec_steps;
                    if (stop.stopped() || result.generated >= limit) break;
                    cur_tok = token;
                    have_cur = true;
                }

                if (budget.exhausted()) {
                    feed(&cur_tok, 1);
                    if (sam_ok) sam_.append(cur_tok);
                    have_cur = false;
                    continue;
                }

                const size_t rem = limit - result.generated;
                uint32_t max_d = static_cast<uint32_t>(std::min<size_t>(eff_max_draft_, rem - 1u));
                if (budget.active()) {
                    const int rem_b = budget.room(static_cast<int>(max_d + 1u));
                    max_d = std::min<uint32_t>(max_d, rem_b > 0 ? static_cast<uint32_t>(rem_b - 1) : 0u);
                }
                const int32_t cur_pos = static_cast<int32_t>(live_tokens_.size());
                int32_t verify_toks[goss2::Goss2NativeMtp::kMaxBatch]{};
                verify_toks[0] = cur_tok;

                std::vector<int32_t> draft_vec;
                std::vector<std::vector<std::pair<int32_t, float>>> draft_q;
                const bool greedy = req.sampling.is_greedy();
                float p_surv[8]{};
                uint32_t used_cont_n = 0u;
                uint32_t used_df_n   = 0u;
                bool used_dmtp_cont  = false;
                bool used_dflash2    = false;

                if (max_d > 0u && sam_ok) {
                    const auto m = sam_.lookup_next(cur_tok, sam_min_match_, static_cast<int>(max_d));
                    if (m.draft_len > 0) {
                        draft_vec.assign(m.draft_tokens, m.draft_tokens + m.draft_len);
                        for (int i = 0; i < m.draft_len; ++i) verify_toks[1 + i] = m.draft_tokens[i];
                        if (!greedy) {
                            draft_q.resize(static_cast<size_t>(m.draft_len));
                            for (int i = 0; i < m.draft_len; ++i) {
                                draft_q[static_cast<size_t>(i)].emplace_back(m.draft_tokens[i], 1.0f);
                            }
                        }
                        ++result.sam_hits;
                        ++result.adapt_g2_steps;
                    }
                }
                if (max_d > 0u && draft_vec.empty() && dmtp_active()) {
                    if (dmtp_.has_t1_residual() && mtp_.initialized()) {
                        int32_t t1 = 0;
                        if (greedy) {
                            mtp_.propose_one_for_dmtp(spine_, cur_tok, d_h_cur_, cur_pos, t1);
                        } else {
                            mtp_.propose_step_logits(spine_, cur_tok, d_h_cur_, cur_pos, false, mtp_logits_.data());
                            draft_q.emplace_back();
                            t1 = draft_sampler.sample_with_dist(mtp_logits_.data(), V, draft_q.back());
                        }
                        verify_toks[1] = t1;
                        draft_vec.push_back(t1);
                        const uint32_t max_cont = dmtp_.header().block_size > 2u ? (dmtp_.header().block_size - 2u) : 0u;
                        const uint32_t n_cont   = std::min<uint32_t>(max_cont, max_d - 1u);
                        if (n_cont > 0u) {
                            int32_t tmp_cont[8]{};
                            dmtp_.propose_greedy_dmtp(spine_, cur_tok, t1, mtp_.last_h_mtp_normed(),
                                                      static_cast<uint32_t>(cur_pos), n_cont, tmp_cont,
                                                      true, p_surv);
                            uint32_t use_cont = n_cont;
                            if (adaptive_draft_active() && n_cont > 2u) {
                                double e4 = 1.0 + double(adapt_pt1)
                                          * (1.0 + std::clamp(double(adapt_calib) * double(p_surv[0]), 0.0, 1.0)
                                                 + std::clamp(double(adapt_calib) * double(p_surv[1]), 0.0, 1.0));
                                double e8 = e4;
                                for (uint32_t j = 2u; j < n_cont; ++j) {
                                    e8 += double(adapt_pt1) * std::clamp(double(adapt_calib) * double(p_surv[j]), 0.0, 1.0);
                                }
                                if ((e8 / e4) > tranche_ratio_R(mallard_active(), cur_pos)) {
                                    use_cont = n_cont;
                                    ++result.adapt_g2_steps;
                                } else {
                                    use_cont = 2u;
                                    ++result.adapt_g1_steps;
                                }
                            }
                            used_cont_n    = use_cont;
                            used_dmtp_cont = true;
                            for (uint32_t i = 0u; i < use_cont; ++i) {
                                verify_toks[2u + i] = tmp_cont[i];
                                draft_vec.push_back(tmp_cont[i]);
                                if (!greedy) {
                                    draft_q.emplace_back();
                                    draft_q.back().emplace_back(tmp_cont[i], 1.0f);
                                }
                            }
                        }
                    } else {
                        const uint32_t max_df = dmtp_.header().block_size > 1u ? (dmtp_.header().block_size - 1u) : 0u;
                        const uint32_t n_df   = std::min<uint32_t>(max_df, max_d);
                        if (n_df > 0u) {
                            int32_t tmp_df[8]{};
                            dmtp_.propose_greedy_dflash2(spine_, cur_tok, static_cast<uint32_t>(cur_pos),
                                                         n_df, tmp_df, p_surv);
                            uint32_t use_df = n_df;
                            if (adaptive_draft_active() && n_df > 3u) {
                                double e4 = 1.0;
                                for (uint32_t j = 0u; j < 3u; ++j) {
                                    e4 += std::clamp(double(adapt_calib) * double(p_surv[j]), 0.0, 1.0);
                                }
                                double e8 = e4;
                                for (uint32_t j = 3u; j < n_df; ++j) {
                                    e8 += std::clamp(double(adapt_calib) * double(p_surv[j]), 0.0, 1.0);
                                }
                                if ((e8 / e4) > tranche_ratio_R(mallard_active(), cur_pos)) {
                                    use_df = n_df;
                                    ++result.adapt_g2_steps;
                                } else {
                                    use_df = 3u;
                                    ++result.adapt_g1_steps;
                                }
                            }
                            used_df_n    = use_df;
                            used_dflash2 = true;
                            draft_vec.resize(use_df);
                            if (!greedy) draft_q.resize(use_df);
                            for (uint32_t i = 0u; i < use_df; ++i) {
                                verify_toks[1u + i] = tmp_df[i];
                                draft_vec[i]        = tmp_df[i];
                                if (!greedy) {
                                    draft_q[i].emplace_back(tmp_df[i], 1.0f);
                                }
                            }
                        }
                    }
                } else if (max_d > 0u && draft_vec.empty() && mtp_active()) {
                    const uint32_t ks = std::min(mtp_steps_, max_d);
                    draft_vec.resize(ks);
                    if (greedy) {
                        mtp_.propose_greedy(spine_, cur_tok, d_h_cur_, cur_pos, ks, verify_toks + 1);
                        for (uint32_t i = 0u; i < ks; ++i) draft_vec[i] = verify_toks[1u + i];
                    } else {
                        draft_q.resize(ks);
                        int32_t step_tok = cur_tok;
                        for (uint32_t s = 0u; s < ks; ++s) {
                            mtp_.propose_step_logits(spine_, step_tok, d_h_cur_, cur_pos + static_cast<int32_t>(s),
                                                     s > 0u, mtp_logits_.data());
                            step_tok = draft_sampler.sample_with_dist(mtp_logits_.data(), V, draft_q[s]);
                            draft_vec[s] = step_tok;
                            verify_toks[1u + s] = step_tok;
                        }
                    }
                }

                const uint32_t N = 1u + static_cast<uint32_t>(draft_vec.size());
                spine_.forward_verify_readonly(live_, verify_toks, N, verify_logits_.data());

                const std::vector<int32_t> accepted = greedy
                    ? sampler.greedy_verify_rejection(verify_logits_.data(), V, draft_vec, &penalty)
                    : sampler.verify_rejection(verify_logits_.data(), V, draft_vec, draft_q, &penalty);
                ++result.spec_steps;

                if (used_dflash2 && used_df_n > 0u) {
                    double pred_d = 0.0;
                    for (uint32_t j = 0u; j < used_df_n; ++j) pred_d += double(p_surv[j]);
                    const uint32_t k_draft_acc = (accepted.size() > 1u) ? static_cast<uint32_t>(accepted.size() - 1u) : 0u;
                    const float obs = std::clamp(float(double(k_draft_acc) / std::max(0.25, pred_d)), 0.15f, 1.35f);
                    adapt_calib = std::clamp(0.85f * adapt_calib + 0.15f * obs, 0.45f, 1.15f);
                } else if (used_dmtp_cont && used_cont_n > 0u) {
                    const float t1_hit = (accepted.size() >= 2u) ? 1.0f : 0.0f;
                    adapt_pt1 = std::clamp(0.85f * adapt_pt1 + 0.15f * t1_hit, 0.30f, 0.98f);
                    if (accepted.size() >= 2u) {
                        double pred_c = 0.0;
                        for (uint32_t j = 0u; j < used_cont_n; ++j) pred_c += double(p_surv[j]);
                        const uint32_t k_cont_acc = static_cast<uint32_t>(accepted.size() - 2u);
                        const float obs = std::clamp(float(double(k_cont_acc) / std::max(0.25, pred_c)), 0.15f, 1.35f);
                        adapt_calib = std::clamp(0.85f * adapt_calib + 0.15f * obs, 0.45f, 1.15f);
                    }
                }

                uint32_t k_commit = 0u;
                bool keep_going = false;
                bool exhausted_mid = false;
                for (size_t i = 0; i < accepted.size(); ++i) {
                    if (budget.exhausted()) {
                        k_commit = static_cast<uint32_t>(i + 1u);
                        have_cur = false;
                        exhausted_mid = true;
                        break;
                    }
                    const int32_t tok = accepted[i];
                    if (is_eos(tok)) {
                        k_commit = static_cast<uint32_t>(i + 1u);
                        have_cur = false;
                        break;
                    }
                    if (budget.in_thinking) ++budget.spent;
                    if (!accept(tok)) {
                        connected = false;
                        k_commit = static_cast<uint32_t>(i + 1u);
                        have_cur = false;
                        break;
                    }
                    if (stop.stopped() || result.generated >= limit) {
                        k_commit = static_cast<uint32_t>(i + 1u);
                        have_cur = false;
                        break;
                    }
                    if (i + 1u == accepted.size()) {
                        k_commit = static_cast<uint32_t>(accepted.size());
                        cur_tok = tok;
                        have_cur = true;
                        keep_going = true;
                    }
                }

                if (k_commit == 0u) k_commit = 1u;
                const bool sync_draft = keep_going || exhausted_mid;
                if (sync_draft) {
                    if (mtp_.initialized()) {
                        const float * spine_h = spine_.last_hidden_device();
                        if (mtp_.kv_end_pos() + 1 <= cur_pos) {
                            mtp_.advance_kv(spine_, &verify_toks[0], d_h_cur_, 1u, cur_pos);
                        }
                        const int32_t start_j = std::max(1, mtp_.kv_end_pos() + 1 - cur_pos);
                        if (static_cast<uint32_t>(start_j) < k_commit) {
                            mtp_.advance_kv(spine_, verify_toks + start_j,
                                            spine_h + static_cast<size_t>(start_j - 1) * D,
                                            k_commit - static_cast<uint32_t>(start_j),
                                            cur_pos + start_j);
                        }
                        HIP_CHECK(hipMemcpyAsync(d_h_cur_, spine_h + static_cast<size_t>(k_commit - 1u) * D,
                                                 D * sizeof(float), hipMemcpyDeviceToDevice, spine_.compute_stream()));
                    }
                    if (sam_ok) {
                        for (uint32_t j = 0u; j < k_commit; ++j) sam_.append(verify_toks[j]);
                    }
                } else if (mtp_.initialized()) {
                    const float * spine_h = spine_.last_hidden_device();
                    HIP_CHECK(hipMemcpyAsync(d_h_cur_, spine_h + static_cast<size_t>(k_commit - 1u) * D,
                                             D * sizeof(float), hipMemcpyDeviceToDevice, spine_.compute_stream()));
                }
                spine_.commit_verify(live_, k_commit);
                if (dmtp_.initialized()) {
                    dmtp_.inject_verify_taps(spine_, k_commit, static_cast<uint32_t>(cur_pos));
                }
                live_tokens_.insert(live_tokens_.end(), verify_toks, verify_toks + k_commit);
                if (mtp_.initialized()) h_cur_valid_len_ = live_tokens_.size();
                if (!keep_going) {
                    std::copy_n(verify_logits_.data() + static_cast<size_t>(k_commit - 1u) * static_cast<size_t>(V),
                                static_cast<size_t>(V), logits_.data());
                    if (!sync_draft) break;
                }
            }
        }
        if (result.generated >= limit && !stop.stopped()) result.finish = "length";
        if (connected && writable()) {
            connected = text(stop.push(utf8.flush()));
            if (connected) connected = text(stop.flush());
            if (connected && req.thinking.split_reasoning) (void)emit(splitter.flush());
        }
        result.decode_ms = milliseconds(decode);
        result.thinking = budget.spent;
        result.budget_hit = budget.hit;
        return result;
    }

    const std::string name;
    const int64_t created = std::time(nullptr);
    goss::GossTokenizer tokenizer;
    std::atomic<bool> stopping{false};
    std::atomic<bool> processing{false};
    std::atomic<uint64_t> request_count{0};
    double free_mib() const { return double(spine_.hip_free_bytes_after_init()) / goss2::kMiB; }

private:
    void feed(const int32_t * tokens, size_t count) {
        if (count == 0u) return;
        const size_t D = goss2::Goss2NativeMtp::kDModel;
        if (dmtp_.initialized()) {
            spine_.set_dmtp_prefill_hook(dmtp_.make_prefill_hook(static_cast<uint32_t>(live_tokens_.size() + count)));
        }
        if (mtp_.initialized() && h_cur_valid_len_ == live_tokens_.size() && count <= ub_) {
            const int32_t pos0 = static_cast<int32_t>(live_tokens_.size());
            spine_.forward(live_, tokens, count, true, logits_.data());
            spine_.clear_dmtp_prefill_hook();
            spine_.export_post_l63_hidden(d_h_tail_, static_cast<uint32_t>(count), /*last_already_added=*/true);
            HIP_CHECK(hipStreamSynchronize(spine_.compute_stream()));
            if (mtp_.kv_end_pos() + 1 <= pos0) {
                mtp_.advance_kv(spine_, tokens, d_h_cur_, 1u, pos0);
            }
            if (count > 1u) {
                mtp_.advance_kv(spine_, tokens + 1u, d_h_tail_, static_cast<uint32_t>(count - 1u), pos0 + 1);
            }
            HIP_CHECK(hipMemcpyAsync(d_h_cur_, d_h_tail_ + (count - 1u) * D,
                                     D * sizeof(float), hipMemcpyDeviceToDevice, spine_.compute_stream()));
            HIP_CHECK(hipStreamSynchronize(spine_.compute_stream()));
            live_tokens_.insert(live_tokens_.end(), tokens, tokens + count);
            h_cur_valid_len_ = live_tokens_.size();
            return;
        }
        spine_.forward(live_, tokens, count, true, logits_.data());
        spine_.clear_dmtp_prefill_hook();
        live_tokens_.insert(live_tokens_.end(), tokens, tokens + count);
    }

    bool prepare(const std::vector<int32_t> & tokens, const std::function<bool()> & available,
                 size_t & cached) {
        if (live_ == goss2::kInvalidNode || !prefix_of(live_tokens_, tokens)) {
            if (live_ != goss2::kInvalidNode) spine_.release_node(live_);
            live_ = goss2::kInvalidNode;
            live_tokens_.clear();
            h_cur_valid_len_ = 0;
            if (checkpoint_ != goss2::kInvalidNode && prefix_of(checkpoint_tokens_, tokens)) {
                live_tokens_ = checkpoint_tokens_;
                logits_ = checkpoint_logits_;
                live_ = spine_.fork(checkpoint_);
                if (mtp_.initialized() && h_ckpt_valid_len_ == live_tokens_.size()) {
                    HIP_CHECK(hipMemcpyAsync(d_h_cur_, d_h_checkpoint_,
                                             goss2::Goss2NativeMtp::kDModel * sizeof(float),
                                             hipMemcpyDeviceToDevice, spine_.compute_stream()));
                    HIP_CHECK(hipStreamSynchronize(spine_.compute_stream()));
                    h_cur_valid_len_ = live_tokens_.size();
                }
                if (dmtp_.initialized() && dmtp_ckpt_valid_len_ == live_tokens_.size()) {
                    dmtp_.restore_kv(dmtp_ckpt_kv_, dmtp_ckpt_kv_len_, dmtp_ckpt_kv_start_, spine_.compute_stream());
                } else if (dmtp_.initialized()) {
                    dmtp_.reset();
                }
            } else {
                if (checkpoint_ != goss2::kInvalidNode) spine_.release_node(checkpoint_);
                checkpoint_ = goss2::kInvalidNode;
                checkpoint_tokens_.clear();
                h_ckpt_valid_len_ = 0;
                dmtp_ckpt_valid_len_ = 0;
                live_ = spine_.create_root();
                if (dmtp_.initialized()) dmtp_.reset();
            }
        }
        cached = live_tokens_.size();
        if (dmtp_.initialized() && dmtp_.kv_len() != static_cast<int32_t>(cached)) {
            dmtp_.reset();
        }
        const size_t boundary = tokens.size() / page_tokens_ * page_tokens_;
        if (cached == boundary && boundary != 0 && available()) remember_checkpoint(0u);
        if (dmtp_.initialized() && cached < tokens.size()) {
            spine_.set_dmtp_prefill_hook(dmtp_.make_prefill_hook(static_cast<uint32_t>(tokens.size())));
        }
        size_t last_tail_n = 0u;
        for (size_t first = cached; first < tokens.size();) {
            if (!available()) {
                spine_.clear_dmtp_prefill_hook();
                if (dmtp_.initialized()) dmtp_.reset();
                spine_.release_node(live_);
                live_ = goss2::kInvalidNode;
                live_tokens_.clear();
                h_cur_valid_len_ = 0;
                return false;
            }
            // An inactive CoW checkpoint must contain only complete KV pages;
            // only those pages have a durable copy in the host store.
            const size_t end = std::min(first + ub_, first < boundary ? boundary : tokens.size());
            const size_t chunk_n = end - first;
            const bool need_logits = end == tokens.size() || end == boundary;
            spine_.forward(live_, tokens.data() + first, chunk_n, need_logits,
                           need_logits ? logits_.data() : nullptr);
            live_tokens_.insert(live_tokens_.end(), tokens.data() + first, tokens.data() + end);
            if (end == boundary && available()) remember_checkpoint(chunk_n);
            if (end == tokens.size() && mtp_.initialized()) {
                last_tail_n = chunk_n;
                spine_.export_post_l63_hidden(d_h_tail_, static_cast<uint32_t>(chunk_n), /*last_already_added=*/true);
                HIP_CHECK(hipMemcpyAsync(d_h_cur_, d_h_tail_ + (chunk_n - 1u) * goss2::Goss2NativeMtp::kDModel,
                                         goss2::Goss2NativeMtp::kDModel * sizeof(float),
                                         hipMemcpyDeviceToDevice, spine_.compute_stream()));
                HIP_CHECK(hipStreamSynchronize(spine_.compute_stream()));
                h_cur_valid_len_ = live_tokens_.size();
            }
            first = end;
        }
        spine_.clear_dmtp_prefill_hook();
        if (mtp_.initialized() && available()) {
            const size_t L = tokens.size();
            if (last_tail_n > 0u) {
                const int32_t min_p = static_cast<int32_t>(L - last_tail_n) + 1;
                mtp_.reset(min_p);
                if (last_tail_n > 1u) {
                    mtp_.advance_kv(spine_, tokens.data() + (L - last_tail_n) + 1u,
                                    d_h_tail_, static_cast<uint32_t>(last_tail_n - 1u), min_p);
                }
            } else if (mtp_.kv_end_pos() != static_cast<int32_t>(L) - 1) {
                mtp_.reset(static_cast<int32_t>(L));
            }
        }
        return available();
    }

    void remember_checkpoint(size_t chunk_n) {
        if (checkpoint_ != goss2::kInvalidNode) {
            if (checkpoint_tokens_ == live_tokens_) return;
            spine_.release_node(checkpoint_);
            checkpoint_ = goss2::kInvalidNode;
            h_ckpt_valid_len_ = 0;
        }
        checkpoint_tokens_ = live_tokens_;
        checkpoint_logits_ = logits_;
        checkpoint_ = spine_.fork(live_);
        if (mtp_.initialized()) {
            const size_t D = goss2::Goss2NativeMtp::kDModel;
            if (chunk_n > 0u) {
                HIP_CHECK(hipMemcpyAsync(d_h_checkpoint_,
                                         spine_.last_hidden_device() + (chunk_n - 1u) * D,
                                         D * sizeof(float), hipMemcpyDeviceToDevice, spine_.compute_stream()));
                HIP_CHECK(hipStreamSynchronize(spine_.compute_stream()));
                h_ckpt_valid_len_ = checkpoint_tokens_.size();
            } else if (h_cur_valid_len_ == checkpoint_tokens_.size()) {
                HIP_CHECK(hipMemcpyAsync(d_h_checkpoint_, d_h_cur_, D * sizeof(float),
                                         hipMemcpyDeviceToDevice, spine_.compute_stream()));
                HIP_CHECK(hipStreamSynchronize(spine_.compute_stream()));
                h_ckpt_valid_len_ = checkpoint_tokens_.size();
            }
        }
        if (dmtp_.initialized()) {
            dmtp_.snapshot_kv(dmtp_ckpt_kv_, dmtp_ckpt_kv_len_, dmtp_ckpt_kv_start_, spine_.compute_stream());
            dmtp_ckpt_valid_len_ = checkpoint_tokens_.size();
        }
    }

    const size_t ctx_;
    const size_t ub_;
    const size_t page_tokens_;
    uint32_t pool_tokens_ = 0;
    uint32_t mtp_steps_ = 0;
    bool use_sam_ = false;
    bool adaptive_draft_ = false;
    uint32_t eff_max_draft_ = 7u;
    std::string spec_mode_ = "none";
    std::string model_header_sha256_;
    std::string model_payload_sha256_;
    uint64_t model_file_bytes_ = 0u;
    const int sam_min_match_;
    bool spec_enabled_ = false;
    std::mutex mutex_;
    goss2::Goss2Spine spine_;
    goss2::Goss2NativeMtp mtp_;
    goss2::Goss2DmtpDrafter dmtp_;
    goss2::Goss2W8GqaSidecar w8_sidecar_;
    goss2::W8GqaMode w8_gqa_mode_ = goss2::W8GqaMode::Disabled;
    goss::GossSuffixDrafter sam_;
    float * d_h_cur_ = nullptr;
    float * d_h_tail_ = nullptr;
    float * d_h_checkpoint_ = nullptr;
    size_t h_cur_valid_len_ = 0;
    size_t h_ckpt_valid_len_ = 0;
    std::vector<uint8_t> dmtp_ckpt_kv_;
    int32_t dmtp_ckpt_kv_len_ = 0;
    int32_t dmtp_ckpt_kv_start_ = 0;
    size_t dmtp_ckpt_valid_len_ = 0;
    goss2::NodeId live_ = goss2::kInvalidNode;
    goss2::NodeId checkpoint_ = goss2::kInvalidNode;
    std::vector<int32_t> live_tokens_, checkpoint_tokens_;
    std::vector<float> logits_, checkpoint_logits_, verify_logits_, mtp_logits_;
};

Json call_json(const goss::GossToolCall & call) {
    return {{"id", call.id}, {"type", "function"}, {"function", {{"name", call.name}, {"arguments", call.arguments}}}};
}

// Use one tool parser and generation path for buffered JSON and streaming SSE.
bool complete(Model & model, const Request & req, Json base, httplib::Response * response,
              httplib::DataSink * sink, const std::function<bool()> & connected_to_client) {
    const auto writable = [&] { return sink != nullptr ? sink->is_writable() : connected_to_client(); };
    const auto sse = [&](const Json & value) {
        const std::string line = "data: " + value.dump() + "\n\n";
        return writable() && sink->write(line.data(), line.size());
    };
    const char * delta_field = req.chat ? "delta" : "text";
    const auto chunk = [&](Json delta, Json finish = nullptr) {
        Json part = base;
        part["choices"] = {{{"index", 0}, {delta_field, std::move(delta)}, {"finish_reason", std::move(finish)}}};
        return sse(part);
    };
    if (sink != nullptr) {
        const char ping[] = ": ping\n\n";
        if (!writable() || !sink->write(ping, sizeof(ping) - 1) ||
            (req.chat && !chunk({{"role", "assistant"}}))) return false;
    }

    goss::GossToolCallParser parser;
    parser.reset(req.tools.active(), req.tools.effective_tools(),
                 "call_" + base.at("id").get<std::string>() + "_", req.tools.parallel_tool_calls);
    std::string content, reasoning;
    Json calls = Json::array();
    size_t call_index = 0;
    bool connected = true;
    const auto emit_tools = [&](const goss::GossToolCallParser::Pieces & parsed) {
        if (!parsed.content.empty()) {
            if (sink == nullptr) content += parsed.content;
            else if (!chunk(req.chat ? Json{{"content", parsed.content}} : Json(parsed.content))) return false;
        }
        for (const auto & call : parsed.tool_calls) {
            auto data = call_json(call);
            if (sink == nullptr) {
                calls.push_back(std::move(data));
            } else {
                data["index"] = call_index++;
                if (!chunk({{"tool_calls", {std::move(data)}}})) return false;
            }
        }
        return true;
    };
    const Result result = model.generate(req, [&](const Pieces & piece) {
        if (!piece.reasoning.empty()) {
            if (sink == nullptr) reasoning += piece.reasoning;
            else if (!chunk({{"reasoning_content", piece.reasoning}})) return connected = false;
        }
        if (!piece.content.empty() && !emit_tools(parser.push(piece.content))) return connected = false;
        return true;
    }, writable);
    if (!connected || !writable() || !emit_tools(parser.flush())) return false;

    const std::string finish = parser.total_calls() > 0 && std::string_view(result.finish) == "stop"
        ? "tool_calls" : result.finish;
    if (sink != nullptr) {
        Json tail = base;
        tail["choices"] = {{{"index", 0}, {delta_field, req.chat ? Json::object() : Json("")},
                            {"finish_reason", finish}}};
        if (!req.policy.include_usage) tail["timings"] = result.timings();
        if (!sse(tail)) return false;
        if (req.policy.include_usage) {
            base["choices"] = Json::array();
            base["usage"] = result.usage();
            base["timings"] = result.timings();
            if (!sse(base)) return false;
        }
        const char end[] = "data: [DONE]\n\n";
        return writable() && sink->write(end, sizeof(end) - 1);
    }

    Json choice{{"index", 0}, {"finish_reason", finish}};
    if (req.chat) {
        Json message{{"role", "assistant"}, {"reasoning_content", reasoning}, {"content", content}};
        if (!calls.empty()) {
            message["tool_calls"] = std::move(calls);
            if (goss::detail::trim_ascii_sv(content).empty()) message["content"] = nullptr;
        }
        choice["message"] = std::move(message);
    } else {
        choice["text"] = content;
    }
    base["choices"] = {std::move(choice)};
    base["usage"] = result.usage();
    base["timings"] = result.timings();
    reply(*response, base);
    return true;
}

void setup_routes(httplib::Server & server, Model & model, const Config & cfg) {
    server.set_payload_max_length(16 * 1024 * 1024);
    server.set_default_headers({{"Access-Control-Allow-Origin", "*"},
                                {"Access-Control-Allow-Methods", "GET, POST, OPTIONS"},
                                {"Access-Control-Allow-Headers", "Content-Type, Authorization"}});
    server.set_error_handler([](const auto & req, auto & out) {
        if (req.path.starts_with("/v1/") && out.status >= 400 && out.body.empty()) {
            error(out, out.status, "Request failed");
        }
    });
    server.Get("/health", [&](const auto &, auto & out) {
        reply(out, {{"status", "ok"}, {"model", model.name},
                    {"model_header_sha256", model.model_header_sha256()},
                    {"model_payload_sha256", model.model_payload_sha256()},
                    {"model_file_bytes", model.model_file_bytes()},
                    {"ctx", cfg.spine.ledger.ctx_len},
                    {"pool_tokens", model.pool_tokens()},
                    {"active_tokens", cfg.spine.ledger.active_tokens},
                    {"ub", cfg.spine.ledger.ub},
                    {"trunk", cfg.spine.trunk_format == goss2::TrunkFormat::Nl4I8G256 ? "nl4" : "w4"},
                    {"mallard", model.mallard_active()},
                    {"mallard_idx_int8", model.mallard_idx_int8()},
                    {"mallard_block_topk", model.mallard_block_topk()},
                    {"w8_gqa", goss2::w8_gqa_mode_name(model.w8_gqa_mode())},
                    {"prefill_a4", prefill_a4_mode_name(cfg.spine.prefill_a4)},
                    {"prefill_pv", prefill_pv_mode_name(cfg.spine.prefill_pv_mode)},
                    {"prefill_flush", prefill_flush_mode_name(cfg.spine.prefill_flush_mode)},
                    {"gpu_topk", cfg.gpu_topk},
                    {"gpu_prefill_topk", cfg.spine.gpu_prefill_topk},
                    {"draft", model.spec_active()}, {"spec_draft", model.spec_active()},
                    {"spec_mode", model.spec_mode()},
                    {"max_draft", model.max_draft()},
                    {"mtp", model.mtp_active()}, {"dmtp", model.dmtp_active()},
                    {"dmtp_narrow", model.dmtp_narrow()}, {"dmtp_vram_mib", model.dmtp_vram_mib()},
                    {"mtp_steps", model.mtp_steps()},
                    {"sam", model.sam_active()}, {"adaptive_draft", model.adaptive_draft_active()},
                    {"reasoning_format", cfg.split_reasoning ? "split" : "raw"},
                    {"default_reasoning_effort", goss::goss_reasoning_effort_name(cfg.effort)},
                    {"default_thinking_budget", cfg.thinking_budget},
                    {"default_max_tokens", cfg.default_max_tokens},
                    {"loading", false},
                    {"vram_free_mib", model.free_mib()}});
    });
    server.Get("/slots", [&](const auto &, auto & out) {
        reply(out, Json::array({{{"id", 0}, {"is_processing", model.processing.load(std::memory_order_acquire)}}}));
    });
    server.Get("/v1/models", [&](const auto &, auto & out) {
        reply(out, {{"object", "list"}, {"data", {{{"id", model.name}, {"object", "model"},
                                                   {"created", model.created}, {"owned_by", "goss"}}}}});
    });
    server.Options("/v1/.*", [](const auto &, auto & out) { out.status = 204; });

    const auto route = [&](bool chat) {
        return [&, chat](const httplib::Request & http, httplib::Response & out) {
            Request req;
            req.chat = chat;
            if (!read_request(Json::parse(http.body, nullptr, false), cfg, model.tokenizer, req, out)) return;
            Json base{{"id", (chat ? "chatcmpl-goss2-" : "cmpl-goss2-") + std::to_string(++model.request_count)},
                      {"model", model.name}, {"created", std::time(nullptr)},
                      {"object", chat ? (req.stream ? "chat.completion.chunk" : "chat.completion") : "text_completion"}};
            if (!req.stream) {
                (void)complete(model, req, std::move(base), &out, nullptr,
                               [&http] { return !http.is_connection_closed(); });
                return;
            }
            out.set_header("Cache-Control", "no-cache");
            out.set_header("X-Accel-Buffering", "no");
            out.set_chunked_content_provider("text/event-stream",
                [&model, req = std::move(req), base = std::move(base)](size_t, httplib::DataSink & sink) {
                    const bool ok = complete(model, req, base, nullptr, &sink, {});
                    sink.done();
                    return ok;
                });
        };
    };
    server.Post("/v1/chat/completions", route(true));
    server.Post("/v1/completions", route(false));
}

int numeric(std::string_view value, int low, int high, std::string_view name) {
    int n = 0;
    const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), n);
    if (ec != std::errc{} || end != value.data() + value.size() || n < low || n > high) {
        throw std::runtime_error("Invalid " + std::string(name));
    }
    return n;
}

Config args(int argc, char ** argv) {
    Config cfg;
    cfg.spine.trunk_format = goss2::TrunkFormat::Nl4I8G256;
    cfg.spine.ledger.sdma_ring_bytes = 0;
    cfg.spine.ledger.ub = 512;
    cfg.spine.sparse_prefill_tokens = 16384;
    for (int i = 1; i < argc; ++i) {
        const std::string_view name = argv[i];
        if (name == "--no-sha256") {
            cfg.spine.verify_sha256 = false;
            continue;
        }
        if (name == "--dry-run") {
            cfg.dry_run = true;
            continue;
        }
        if (name == "--sam") {
            cfg.use_sam = true;
            cfg.sam_explicit = true;
            continue;
        }
        if (name == "--no-sam") {
            cfg.use_sam = false;
            cfg.sam_explicit = true;
            continue;
        }
        if (name == "--gpu-topk") {
            cfg.gpu_topk = true;
            continue;
        }
        if (name == "--no-gpu-topk") {
            cfg.gpu_topk = false;
            continue;
        }
        if (name == "--gpu-prefill-topk") {
            cfg.spine.gpu_prefill_topk = true;
            continue;
        }
        if (name == "--no-gpu-prefill-topk") {
            cfg.spine.gpu_prefill_topk = false;
            continue;
        }
        if (name == "--adaptive-draft") {
            cfg.adaptive_draft = true;
            continue;
        }
        if (name == "--no-adaptive-draft") {
            cfg.adaptive_draft = false;
            continue;
        }
        if (name == "--mallard-idx-int8") {
            cfg.spine.mallard_idx_int8 = 1;
            continue;
        }
        if (name == "--no-mallard-idx-int8") {
            cfg.spine.mallard_idx_int8 = 0;
            continue;
        }
        if (++i == argc) throw std::runtime_error("Missing value for " + std::string(name));
        const std::string_view value = argv[i];
        if (name == "--model") cfg.spine.model_path = value;
        else if (name == "--mallard") cfg.spine.mallard_path = value;
        else if (name == "--mallard-block-topk") {
            const uint32_t blk = static_cast<uint32_t>(numeric(value, 1, 8, name));
            if (blk != 1u && blk != 8u) throw std::runtime_error("Invalid --mallard-block-topk (expected 1 or 8)");
            cfg.spine.mallard_block_topk = blk;
        }
        else if (name == "--tokenizer") cfg.tokenizer = value;
        else if (name == "--mtp") cfg.mtp_path = value;
        else if (name == "--dmtp") cfg.dmtp_path = value;
        else if (name == "--w8-gqa") cfg.w8_gqa_path = value;
        else if (name == "--w8-gqa-mode") {
            if (!goss2::w8_gqa_parse_mode(value, cfg.w8_gqa_mode)) {
                throw std::runtime_error("Invalid --w8-gqa-mode (expected off, kv, o, or kvo)");
            }
            cfg.w8_gqa_mode_explicit = true;
        }
        else if (name == "--mtp-steps") cfg.mtp_steps = static_cast<uint32_t>(numeric(value, 0, 4, name));
        else if (name == "--max-draft") cfg.max_draft = static_cast<uint32_t>(numeric(value, 0, 7, name));
        else if (name == "--sam-min-match") cfg.sam_min_match = numeric(value, 1, 16, name);
        else if (name == "--host") cfg.host = value;
        else if (name == "--port") cfg.port = numeric(value, 1, 65535, name);
        else if (name == "--ctx") cfg.spine.ledger.ctx_len = numeric(value, 64, 262144, name);
        else if (name == "--pool") {
            if (value == "auto") {
                cfg.auto_pool = true;
            } else {
                cfg.auto_pool = false;
                const int p = numeric(value, 64, 262144, name);
                if (p % 64 != 0) throw std::runtime_error("Invalid --pool (must be a multiple of 64)");
                cfg.spine.ledger.pool_tokens = static_cast<uint32_t>(p);
            }
        } else if (name == "--active") {
            const int a = numeric(value, 64, 65536, name);
            if (a % 64 != 0) throw std::runtime_error("Invalid --active (must be a multiple of 64)");
            cfg.spine.ledger.active_tokens = static_cast<uint32_t>(a);
        } else if (name == "--sparse-prefill") {
            cfg.spine.sparse_prefill_tokens = static_cast<uint32_t>(numeric(value, 0, 262144, name));
        } else if (name == "--trunk") {
            if (value == "auto") {
                cfg.trunk_auto = true;
            } else if (value == "nl4") {
                cfg.trunk_auto = false;
                cfg.spine.trunk_format = goss2::TrunkFormat::Nl4I8G256;
            } else if (value == "w4") {
                cfg.trunk_auto = false;
                cfg.spine.trunk_format = goss2::TrunkFormat::SymW4G256;
            } else {
                throw std::runtime_error("Invalid --trunk (expected auto, nl4, or w4)");
            }
        } else if (name == "--prefill-a4") {
            if (value == "off") cfg.spine.prefill_a4 = goss2::PrefillA4Mode::Off;
            else if (value == "all") cfg.spine.prefill_a4 = goss2::PrefillA4Mode::All;
            else if (value == "ffn") cfg.spine.prefill_a4 = goss2::PrefillA4Mode::FfnOnly;
            else throw std::runtime_error("Invalid --prefill-a4 (expected off, all, or ffn)");
        } else if (name == "--prefill-pv") {
            if (value == "auto") cfg.spine.prefill_pv_mode = goss2::PrefillPvMode::Auto;
            else if (value == "fp32") cfg.spine.prefill_pv_mode = goss2::PrefillPvMode::Fp32Opt;
            else if (value == "f16_pscale") cfg.spine.prefill_pv_mode = goss2::PrefillPvMode::F16Pscale;
            else throw std::runtime_error("Invalid --prefill-pv (expected auto, fp32, or f16_pscale)");
        } else if (name == "--prefill-flush") {
            if (value == "lazy") cfg.spine.prefill_flush_mode = goss2::PrefillFlushMode::LazyEvict;
            else if (value == "async") cfg.spine.prefill_flush_mode = goss2::PrefillFlushMode::AsyncSdma;
            else if (value == "sync") cfg.spine.prefill_flush_mode = goss2::PrefillFlushMode::StockSync;
            else throw std::runtime_error("Invalid --prefill-flush (expected lazy, async, or sync)");
        } else if (name == "--ub") cfg.spine.ledger.ub = numeric(value, 8, 512, name);
        else if (name == "--default-max-tokens") cfg.default_max_tokens = numeric(value, 1, 262144, name);
        else if (name == "--default-thinking-budget") cfg.thinking_budget = numeric(value, 0, 262144, name);
        else if (name == "--default-reasoning-effort") {
            if (!goss::goss_parse_reasoning_effort(value, cfg.effort)) {
                throw std::runtime_error("Invalid default reasoning effort");
            }
        } else if (name == "--reasoning-format") {
            if (value == "split") cfg.split_reasoning = true;
            else if (value == "raw") cfg.split_reasoning = false;
            else throw std::runtime_error("Invalid --reasoning-format (expected split or raw)");
        } else {
            throw std::runtime_error("Unknown option " + std::string(name));
        }
    }
    if ((!cfg.mtp_path.empty() || !cfg.dmtp_path.empty()) && !cfg.sam_explicit) cfg.use_sam = true;
    if (cfg.mtp_path.empty()) cfg.mtp_steps = 0u;
    if (!cfg.w8_gqa_path.empty() && !cfg.w8_gqa_mode_explicit) {
        cfg.w8_gqa_mode = cfg.spine.mallard_path.empty() ? goss2::W8GqaMode::KvAndOut : goss2::W8GqaMode::OutOnly;
    }
    if (cfg.spine.model_path.empty() || cfg.tokenizer.empty()) {
        throw std::runtime_error("--model and --tokenizer are required");
    }
    return cfg;
}
} // namespace

int main(int argc, char ** argv) {
    if (argc == 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
        std::puts("bin/goss-server --model TARGET.goss --tokenizer tokenizer.json [--mallard MALLARD.g2ml] [--mtp MTP.g2mt] [--dmtp DMTP.g2dm] [--mtp-steps 0|1|2|3|4]"
                  " [--w8-gqa SIDECAR.bin] [--w8-gqa-mode off|kv|o|kvo] [--[no-]mallard-idx-int8] [--mallard-block-topk 1|8]"
                  " [--sam|--no-sam] [--sam-min-match 4] [--host 127.0.0.1] [--port 8080]"
                  " [--ctx 163840] [--pool 40960|auto] [--active 16384] [--sparse-prefill 16384] [--trunk auto|nl4|w4]"
                  " [--prefill-a4 off|all|ffn] [--prefill-pv auto|fp32|f16_pscale] [--prefill-flush lazy|async|sync]"
                  " [--[no-]gpu-topk] [--[no-]gpu-prefill-topk] [--[no-]adaptive-draft] [--max-draft 0..7]"
                  " [--ub 512] [--default-max-tokens 2048] [--default-thinking-budget 1024] [--default-reasoning-effort medium]"
                  " [--reasoning-format split|raw] [--no-sha256] [--dry-run]");
        return 0;
    }
    try {
        auto cfg = args(argc, argv);
        resolve_trunk_format(cfg);
        if (cfg.dry_run) {
            return run_dry_run(cfg);
        }
        httplib::Server server;
        if (!server.bind_to_port(cfg.host, cfg.port)) throw std::runtime_error("Unable to bind the HTTP listener");
        sigset_t signals;
        sigemptyset(&signals);
        sigaddset(&signals, SIGINT);
        sigaddset(&signals, SIGTERM);
        if (pthread_sigmask(SIG_BLOCK, &signals, nullptr) != 0) {
            throw std::runtime_error("Unable to install shutdown signal mask");
        }
        Model model(cfg);
        setup_routes(server, model, cfg);
        std::printf("[goss2-server] ready model=%s ctx=%u pool=%u active=%u trunk=%s mallard=%s w8_gqa=%s spec_mode=%s mtp=%s dmtp=%s(narrow=%s) mtp_steps=%u max_draft=%u sam=%s adaptive=%s gpu_topk=%s prefill_pv=%s prefill_flush=%s port=%d free_vram_mib=%.2f\n",
                    model.name.c_str(), cfg.spine.ledger.ctx_len, model.pool_tokens(),
                    cfg.spine.ledger.active_tokens,
                    cfg.spine.trunk_format == goss2::TrunkFormat::Nl4I8G256 ? "nl4" : "w4",
                    model.mallard_active() ? "on" : "off",
                    goss2::w8_gqa_mode_name(model.w8_gqa_mode()),
                    model.spec_mode().c_str(),
                    model.mtp_active() ? "on" : "off",
                    model.dmtp_active() ? "on" : "off",
                    model.dmtp_narrow() ? "yes" : "no",
                    model.mtp_steps(),
                    model.max_draft(),
                    model.sam_active() ? "on" : "off",
                    model.adaptive_draft_active() ? "on" : "off",
                    cfg.gpu_topk ? "on" : "off",
                    prefill_pv_mode_name(cfg.spine.prefill_pv_mode),
                    prefill_flush_mode_name(cfg.spine.prefill_flush_mode),
                    cfg.port, model.free_mib());
        std::fflush(stdout);
        std::thread stopper([&] {
            int sig = 0;
            (void)sigwait(&signals, &sig);
            model.stopping.store(true);
            server.stop();
        });
        const bool served = server.listen_after_bind();
        (void)pthread_kill(stopper.native_handle(), SIGTERM);
        stopper.join();
        return served ? 0 : 1;
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "[goss2-server] %s\n", ex.what());
        return 1;
    }
}
