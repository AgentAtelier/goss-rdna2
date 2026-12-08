// SPDX-License-Identifier: MIT

#pragma once

// =============================================================================
// goss_request.hpp — OpenAI-compatible request policy for Goss v1.0
//
// Three tiers (P1 §2.7), so nothing is ever dropped silently:
//
//   1. HTTP 400 — the field changes output and is not implemented:
//      n>1, best_of>1, logprobs:true, top_logprobs>0,
//      logit_bias non-empty, grammar, guided_json, stop_token_ids, ignore_eos,
//      min_tokens>0, echo:true, non-empty suffix, legacy function_call, role
//      "function", unknown response_format.type, malformed tools/tool_choice.
//   2. Accept cleanly — stream_options.include_usage, `tools`, `tool_choice`,
//      `parallel_tool_calls`, `reasoning_effort`,
//      `chat_template_kwargs.enable_thinking`, and `thinking_budget` /
//      `max_thinking_tokens` are implemented.
//   3. Warn-and-accept — output-neutral intent fields (response_format text/
//      json_object/json_schema, user, metadata, store, service_tier, verbosity).
//      They are reported through X-Goss-Ignored-Params, never silently dropped.
//
// Kept independent of HIP so it is unit-testable on a CPU runner.
// =============================================================================

#include "goss_reasoning.hpp"
#include "goss_sampler.hpp"
#include "goss_tools.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace goss {

inline constexpr double kMaxTemperature = 100.0;
inline constexpr int64_t kMaxTopK       = 1'000'000;
inline constexpr int64_t kMaxTokens     = 1'000'000;
inline constexpr double kMaxRepetitionPenalty = 10.0;
inline constexpr double kMaxAdditivePenalty   = 2.0;

struct GossRequestPolicy {
    std::vector<std::string> ignored;       // warn-and-accept fields
    bool include_usage = false;             // stream_options.include_usage
    bool stream_options_seen = false;

    void note(const char * field) {
        if (std::find(ignored.begin(), ignored.end(), field) == ignored.end()) {
            ignored.push_back(field);
        }
    }
    bool has_ignored() const noexcept { return !ignored.empty(); }
    std::string ignored_header() const {
        std::string out;
        for (const auto & f : ignored) {
            if (!out.empty()) out += ", ";
            out += f;
        }
        return out;
    }
};

inline bool read_double(const nlohmann::json & body, const char * key, double & out,
                        std::string & err) {
    const auto & v = body[key];
    if (!v.is_number()) {
        err = std::string("'") + key + "' must be a number";
        return false;
    }
    try {
        out = v.get<double>();
    } catch (const std::exception &) {
        err = std::string("'") + key + "' is out of range";
        return false;
    }
    if (!std::isfinite(out)) {
        err = std::string("'") + key + "' must be finite";
        return false;
    }
    return true;
}

inline bool read_int64(const nlohmann::json & body, const char * key, int64_t & out,
                       std::string & err) {
    const auto & v = body[key];
    if (!v.is_number_integer()) {
        err = std::string("'") + key + "' must be an integer";
        return false;
    }
    if (v.is_number_unsigned()) {
        const uint64_t u = v.get<uint64_t>();
        if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            err = std::string("'") + key + "' overflows a 64-bit signed integer";
            return false;
        }
        out = static_cast<int64_t>(u);
        return true;
    }
    try {
        out = v.get<int64_t>();
    } catch (const std::exception &) {
        err = std::string("'") + key + "' overflows a 64-bit signed integer";
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Tier 1/2/3 policy for top-level options.
// -----------------------------------------------------------------------------
inline bool reject_unsupported_options(const nlohmann::json & body, std::string & err,
                                       GossRequestPolicy * policy = nullptr) {
    GossRequestPolicy local;
    GossRequestPolicy & pol = (policy != nullptr) ? *policy : local;

    if (body.contains("n") && !body["n"].is_null()) {
        int64_t n = 0;
        if (!read_int64(body, "n", n, err)) return false;
        if (n != 1) {
            err = "'n' must be 1; Goss returns a single choice";
            return false;
        }
    }
    if (body.contains("best_of") && !body["best_of"].is_null()) {
        int64_t v = 0;
        if (!read_int64(body, "best_of", v, err)) return false;
        if (v != 1) {
            err = "'best_of' must be 1; Goss does not sample multiple candidates";
            return false;
        }
    }
    if (body.contains("logprobs") && !body["logprobs"].is_null()) {
        if (!body["logprobs"].is_boolean() || body["logprobs"].get<bool>()) {
            err = "'logprobs' is not supported in goss v1.0";
            return false;
        }
    }
    if (body.contains("top_logprobs") && !body["top_logprobs"].is_null()) {
        int64_t v = 0;
        if (!read_int64(body, "top_logprobs", v, err)) return false;
        if (v != 0) {
            err = "'top_logprobs' is not supported in goss v1.0";
            return false;
        }
    }
    if (body.contains("echo") && !body["echo"].is_null()) {
        if (!body["echo"].is_boolean() || body["echo"].get<bool>()) {
            err = "'echo' is not supported";
            return false;
        }
    }
    if (body.contains("tools") || body.contains("tool_choice") ||
        body.contains("parallel_tool_calls")) {
        GossToolsParams tmp_tools;
        if (!parse_tools_params(body, tmp_tools, err)) {
            return false;
        }
    }
    if (body.contains("logit_bias") && !body["logit_bias"].is_null()) {
        if (!body["logit_bias"].is_object() || !body["logit_bias"].empty()) {
            err = "'logit_bias' is not supported in goss v1.0";
            return false;
        }
    }
    for (const char * f : {"grammar", "guided_json", "guided_regex", "guided_choice"}) {
        if (body.contains(f) && !body[f].is_null()) {
            err = std::string("'") + f + "' is not supported in goss v1.0";
            return false;
        }
    }
    if (body.contains("stop_token_ids") && !body["stop_token_ids"].is_null()) {
        if (!body["stop_token_ids"].is_array() || !body["stop_token_ids"].empty()) {
            err = "'stop_token_ids' is not supported in goss v1.0";
            return false;
        }
    }
    if (body.contains("ignore_eos") && !body["ignore_eos"].is_null()) {
        if (!body["ignore_eos"].is_boolean() || body["ignore_eos"].get<bool>()) {
            err = "'ignore_eos' is not supported in goss v1.0";
            return false;
        }
    }
    if (body.contains("min_tokens") && !body["min_tokens"].is_null()) {
        int64_t v = 0;
        if (!read_int64(body, "min_tokens", v, err)) return false;
        if (v != 0) {
            err = "'min_tokens' is not supported in goss v1.0";
            return false;
        }
    }
    if (body.contains("suffix") && !body["suffix"].is_null()) {
        if (!body["suffix"].is_string() || !body["suffix"].get<std::string>().empty()) {
            err = "'suffix' is not supported";
            return false;
        }
    }

    // --- Tier 2: stream_options.include_usage is implemented exactly -------
    if (body.contains("stream_options") && !body["stream_options"].is_null()) {
        const auto & so = body["stream_options"];
        if (!so.is_object()) {
            err = "'stream_options' must be an object";
            return false;
        }
        for (auto it = so.begin(); it != so.end(); ++it) {
            if (it.key() != "include_usage") {
                err = "'stream_options." + it.key() + "' is not supported";
                return false;
            }
        }
        pol.stream_options_seen = true;
        if (so.contains("include_usage") && !so["include_usage"].is_null()) {
            if (!so["include_usage"].is_boolean()) {
                err = "'stream_options.include_usage' must be a boolean";
                return false;
            }
            pol.include_usage = so["include_usage"].get<bool>();
        }
    }

    // --- Tier 3: warn-and-accept intent-only fields ------------------------
    if (body.contains("response_format") && !body["response_format"].is_null()) {
        const auto & rf = body["response_format"];
        if (!rf.is_object() || !rf.contains("type") || !rf["type"].is_string()) {
            err = "'response_format' must be an object with a string 'type'";
            return false;
        }
        const std::string type = rf["type"].get<std::string>();
        if (type != "text" && type != "json_object" && type != "json_schema") {
            err = "'response_format.type' = '" + type + "' is not supported";
            return false;
        }
        pol.note("response_format");
    }
    for (const char * f : {"user", "metadata", "store", "service_tier",
                           "verbosity"}) {
        if (body.contains(f) && !body[f].is_null()) pol.note(f);
    }
    return true;
}

inline bool parse_stream_flag(const nlohmann::json & body, bool & stream, std::string & err) {
    stream = false;
    if (!body.contains("stream") || body["stream"].is_null()) return true;
    if (!body["stream"].is_boolean()) {
        err = "'stream' must be a boolean";
        return false;
    }
    stream = body["stream"].get<bool>();
    return true;
}

// -----------------------------------------------------------------------------
// Sampling parameters, including the three v1.0 penalties.
// -----------------------------------------------------------------------------
inline bool parse_penalties(const nlohmann::json & body, GossPenaltyParams & pen,
                            std::string & err) {
    if (body.contains("repetition_penalty") && !body["repetition_penalty"].is_null()) {
        double v = 1.0;
        if (!read_double(body, "repetition_penalty", v, err)) return false;
        if (!(v > 0.0) || v > kMaxRepetitionPenalty) {
            err = "'repetition_penalty' must be in (0, 10]";
            return false;
        }
        pen.repetition = static_cast<float>(v);
    }
    if (body.contains("presence_penalty") && !body["presence_penalty"].is_null()) {
        double v = 0.0;
        if (!read_double(body, "presence_penalty", v, err)) return false;
        if (v < -kMaxAdditivePenalty || v > kMaxAdditivePenalty) {
            err = "'presence_penalty' must be in [-2, 2]";
            return false;
        }
        pen.presence = static_cast<float>(v);
    }
    if (body.contains("frequency_penalty") && !body["frequency_penalty"].is_null()) {
        double v = 0.0;
        if (!read_double(body, "frequency_penalty", v, err)) return false;
        if (v < -kMaxAdditivePenalty || v > kMaxAdditivePenalty) {
            err = "'frequency_penalty' must be in [-2, 2]";
            return false;
        }
        pen.frequency = static_cast<float>(v);
    }
    if (body.contains("penalty_last_n") && !body["penalty_last_n"].is_null()) {
        int64_t v = 0;
        if (!read_int64(body, "penalty_last_n", v, err)) return false;
        if (v < -1 || v > std::numeric_limits<int>::max()) {
            err = "'penalty_last_n' must be -1 or a non-negative integer";
            return false;
        }
        pen.last_n = static_cast<int>(v);
    }
    return true;
}

inline bool parse_sampling_params(const nlohmann::json & body, int default_max_tokens,
                                  int ctx_len, GossSamplingParams & params,
                                  std::string & err) {
    params = GossSamplingParams{};
    params.max_tokens = default_max_tokens;

    if (body.contains("temperature") && !body["temperature"].is_null()) {
        double v = 0.0;
        if (!read_double(body, "temperature", v, err)) return false;
        if (v < 0.0 || v > kMaxTemperature) {
            err = "'temperature' must be in [0, " + std::to_string(kMaxTemperature) + "]";
            return false;
        }
        params.temperature = static_cast<float>(v);
    }
    if (body.contains("top_k") && !body["top_k"].is_null()) {
        int64_t v = 0;
        if (!read_int64(body, "top_k", v, err)) return false;
        if (v < 0 || v > kMaxTopK || v > std::numeric_limits<int>::max()) {
            err = "'top_k' must be in [0, " + std::to_string(kMaxTopK) + "]";
            return false;
        }
        params.top_k = static_cast<int>(v);
    }
    if (body.contains("top_p") && !body["top_p"].is_null()) {
        double v = 1.0;
        if (!read_double(body, "top_p", v, err)) return false;
        if (v < 0.0 || v > 1.0) {
            err = "'top_p' must be in [0, 1]";
            return false;
        }
        params.top_p = static_cast<float>(v);
    }
    if (body.contains("min_p") && !body["min_p"].is_null()) {
        double v = 0.0;
        if (!read_double(body, "min_p", v, err)) return false;
        if (v < 0.0 || v >= 1.0) {
            err = "'min_p' must be in [0, 1)";
            return false;
        }
        params.min_p = static_cast<float>(v);
    }
    if (body.contains("seed") && !body["seed"].is_null()) {
        int64_t v = -1;
        if (!read_int64(body, "seed", v, err)) return false;
        if (v < -1) {
            err = "'seed' must be -1 (random) or a non-negative integer";
            return false;
        }
        params.seed = v;
    }

    bool have_max_tokens = false;
    if (body.contains("max_tokens") && !body["max_tokens"].is_null()) {
        int64_t v = 0;
        if (!read_int64(body, "max_tokens", v, err)) return false;
        if (v < 0 || v > kMaxTokens) {
            err = "'max_tokens' must be in [0, " + std::to_string(kMaxTokens) + "]";
            return false;
        }
        params.max_tokens = static_cast<int>(v);
        have_max_tokens = true;
    }
    if (body.contains("max_completion_tokens") && !body["max_completion_tokens"].is_null()) {
        int64_t v = 0;
        if (!read_int64(body, "max_completion_tokens", v, err)) return false;
        if (v < 0 || v > kMaxTokens) {
            err = "'max_completion_tokens' must be in [0, " + std::to_string(kMaxTokens) + "]";
            return false;
        }
        if (have_max_tokens && static_cast<int64_t>(params.max_tokens) != v) {
            err = "'max_tokens' and 'max_completion_tokens' disagree";
            return false;
        }
        params.max_tokens = static_cast<int>(v);
    }
    if (ctx_len > 0 && params.max_tokens > ctx_len) {
        // Keep the explicit limit rather than clamping: silently accepting a
        // huge value makes client-side accounting wrong.
        err = "'max_tokens' (" + std::to_string(params.max_tokens) +
              ") exceeds the configured context (" + std::to_string(ctx_len) + ")";
        return false;
    }

    if (body.contains("stop") && !body["stop"].is_null()) {
        if (body["stop"].is_string()) {
            const std::string s = body["stop"].get<std::string>();
            if (s.empty()) {
                err = "'stop' strings must be non-empty";
                return false;
            }
            params.stop.push_back(s);
        } else if (body["stop"].is_array()) {
            if (body["stop"].size() > 64) {
                err = "'stop' may contain at most 64 strings";
                return false;
            }
            for (const auto & s : body["stop"]) {
                if (!s.is_string()) {
                    err = "'stop' array elements must be strings";
                    return false;
                }
                const std::string v = s.get<std::string>();
                if (v.empty()) {
                    err = "'stop' strings must be non-empty";
                    return false;
                }
                params.stop.push_back(v);
            }
        } else {
            err = "'stop' must be a string or array of strings";
            return false;
        }
    }

    if (!parse_penalties(body, params.penalties, err)) return false;
    return true;
}

// Roles Goss can render faithfully in ChatML. `developer` maps to `system` in
// the tokenizer, `tool` is a verbatim <|im_start|>tool block, `function` is the
// legacy shape Goss cannot represent.
inline bool validate_role(const std::string & role, std::string & err) {
    if (role == "system" || role == "user" || role == "assistant" ||
        role == "developer" || role == "tool") {
        return true;
    }
    if (role == "function") {
        err = "role 'function' is not supported; use role 'tool'";
        return false;
    }
    err = "Unsupported message role '" + role +
          "'; expected system, developer, user, assistant or tool";
    return false;
}

// Validate per-message shape: assistant tool_calls history is supported and
// validated against OpenAI/HF schema; legacy function_call remains HTTP 400.
inline bool validate_message_shape(const nlohmann::json & msg, std::string & err) {
    const std::string role = msg.value("role", "");
    const bool has_tool_calls = msg.contains("tool_calls") && !msg["tool_calls"].is_null();
    const bool has_function_call = msg.contains("function_call") && !msg["function_call"].is_null();
    if (has_function_call) {
        err = "legacy 'function_call' is not supported; use 'tool_calls'";
        return false;
    }
    if (has_tool_calls) {
        if (role != "assistant") {
            err = "'tool_calls' is only allowed on assistant messages";
            return false;
        }
        std::vector<GossToolCall> parsed_calls;
        if (!parse_message_tool_calls(msg, parsed_calls, err)) {
            return false;
        }
    }
    if (role == "assistant" && msg.contains("reasoning_content") &&
        !msg["reasoning_content"].is_null() && !msg["reasoning_content"].is_string()) {
        err = "'reasoning_content' must be a string";
        return false;
    }
    if (role == "tool" && msg.contains("tool_call_id") && !msg["tool_call_id"].is_null() &&
        !msg["tool_call_id"].is_string()) {
        err = "'tool_call_id' must be a string";
        return false;
    }
    if (role == "tool" && msg.contains("name") && !msg["name"].is_null() &&
        !msg["name"].is_string()) {
        err = "'name' must be a string";
        return false;
    }
    return true;
}

inline bool parse_disable_thinking(const nlohmann::json & body, bool & disable_thinking,
                                   std::string & err) {
    disable_thinking = false;
    if (!body.contains("chat_template_kwargs") || body["chat_template_kwargs"].is_null()) {
        return true;
    }
    if (!body["chat_template_kwargs"].is_object()) {
        err = "'chat_template_kwargs' must be an object";
        return false;
    }
    const auto & kw = body["chat_template_kwargs"];
    if (kw.contains("enable_thinking") && !kw["enable_thinking"].is_null()) {
        if (!kw["enable_thinking"].is_boolean()) {
            err = "'chat_template_kwargs.enable_thinking' must be a boolean";
            return false;
        }
        disable_thinking = !kw["enable_thinking"].get<bool>();
    }
    return true;
}

// -----------------------------------------------------------------------------
// v1.1 thinking contract: reasoning_effort, enable_thinking, thinking_budget.
//
// reasoning_effort is no longer warn-and-ignored — it changes the rendered
// prompt through the HF chat_template.jinja parity path, so an unknown value is
// an explicit 400 instead of silent template drift. The default follows the
// template: `xhigh` while thinking is enabled; `none` when
// chat_template_kwargs.enable_thinking is false.
// -----------------------------------------------------------------------------

struct GossThinkingParams {
    GossReasoningEffort effort           = GossReasoningEffort::Xhigh;
    bool                thinking_enabled = true;
    bool                effort_explicit  = false;
    int                 thinking_budget  = 0;     // 0 = unlimited
    bool                budget_explicit  = false;
    // --reasoning-format: true = split reasoning_content/content, false = raw
    // (exact v1.0 message.content). Server-wide, set by main().
    bool                split_reasoning  = true;
};

inline bool parse_thinking_params(const nlohmann::json & body,
                                  GossReasoningEffort default_effort,
                                  int ctx_len,
                                  GossThinkingParams & out,
                                  std::string & err) {
    out = GossThinkingParams{};

    // --- top-level reasoning_effort ----------------------------------------
    bool have_effort = false;
    GossReasoningEffort effort = default_effort;
    if (body.contains("reasoning_effort") && !body["reasoning_effort"].is_null()) {
        const auto & v = body["reasoning_effort"];
        if (!v.is_string()) {
            err = "'reasoning_effort' must be a string (xhigh, high, medium, low or none)";
            return false;
        }
        const std::string s = v.get<std::string>();
        if (!goss_parse_reasoning_effort(s, effort)) {
            err = "Unsupported 'reasoning_effort' value '" + s +
                  "'; expected xhigh, high, medium, low or none";
            return false;
        }
        have_effort = true;
    }

    // --- chat_template_kwargs.enable_thinking ------------------------------
    bool have_enable_thinking = false;
    bool enable_thinking = true;
    if (body.contains("chat_template_kwargs") && !body["chat_template_kwargs"].is_null()) {
        const auto & kw = body["chat_template_kwargs"];
        if (!kw.is_object()) {
            err = "'chat_template_kwargs' must be an object";
            return false;
        }
        if (kw.contains("enable_thinking") && !kw["enable_thinking"].is_null()) {
            if (!kw["enable_thinking"].is_boolean()) {
                err = "'chat_template_kwargs.enable_thinking' must be a boolean";
                return false;
            }
            enable_thinking = kw["enable_thinking"].get<bool>();
            have_enable_thinking = true;
        }
    }

    if (have_enable_thinking && !enable_thinking) {
        if (have_effort && effort != GossReasoningEffort::None) {
            err = std::string("'chat_template_kwargs.enable_thinking' = false conflicts with "
                              "'reasoning_effort' = '") +
                  goss_reasoning_effort_name(effort) + "'";
            return false;
        }
        effort = GossReasoningEffort::None;
    } else if (have_enable_thinking && enable_thinking && have_effort &&
               effort == GossReasoningEffort::None) {
        err = "'reasoning_effort' = 'none' conflicts with "
              "'chat_template_kwargs.enable_thinking' = true";
        return false;
    }

    out.effort = effort;
    out.thinking_enabled = goss_reasoning_enabled(effort);
    out.effort_explicit = have_effort;

    // --- thinking_budget / max_thinking_tokens ------------------------------
    bool have_budget = false;
    int64_t budget = 0;
    if (body.contains("thinking_budget") && !body["thinking_budget"].is_null()) {
        if (!read_int64(body, "thinking_budget", budget, err)) return false;
        have_budget = true;
    }
    if (body.contains("max_thinking_tokens") && !body["max_thinking_tokens"].is_null()) {
        int64_t v = 0;
        if (!read_int64(body, "max_thinking_tokens", v, err)) return false;
        if (have_budget && v != budget) {
            err = "'thinking_budget' and 'max_thinking_tokens' disagree";
            return false;
        }
        budget = v;
        have_budget = true;
    }
    if (have_budget) {
        if (budget < 0) {
            err = "'thinking_budget'/'max_thinking_tokens' must be 0 (unlimited) or positive";
            return false;
        }
        if (ctx_len > 0 && budget > static_cast<int64_t>(ctx_len)) {
            err = "'thinking_budget'/'max_thinking_tokens' (" + std::to_string(budget) +
                  ") exceeds the configured context (" + std::to_string(ctx_len) + ")";
            return false;
        }
        out.thinking_budget = static_cast<int>(budget);
    }
    out.budget_explicit = have_budget;
    return true;
}

// -----------------------------------------------------------------------------
// Mid-stream cancellation contract (P1 M11). A ClientGone token never reached
// the client, so it must not be committed; EOS/length tokens are part of the
// turn and stay in the prefix so the next ChatML prompt matches.
// -----------------------------------------------------------------------------
enum class EmitWhy { Ok, Eos, Length, CtxFull, ClientGone };

inline int goss_commit_count_after_emit(EmitWhy why, int j) noexcept {
    return (why == EmitWhy::ClientGone) ? j : (j + 1);
}

// Prefix retained after a mid-SSE ClientGone: the prompt plus every token that
// actually reached the client. Keeping this (instead of dropping to 0) is what
// lets the recovery request report cache_n > 0.
inline size_t goss_retained_prefix(size_t prompt_len, int k_commit) noexcept {
    return prompt_len + static_cast<size_t>(k_commit > 0 ? k_commit : 0);
}

// F1 hard invariant: cached_tokens_ and the engine position are the same fact
// written twice. The server cold-resets when this fails.
inline bool goss_prefix_invariant(size_t cached_tokens, int cur_pos) noexcept {
    return cur_pos >= 0 && static_cast<size_t>(cur_pos) == cached_tokens;
}

} // namespace goss
