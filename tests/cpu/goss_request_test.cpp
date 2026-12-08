// SPDX-License-Identifier: MIT

// Zero-GPU tests for the OpenAI-compatible request boundary (P1 M8–M11) and
// the v1.1 thinking contract (reasoning_effort / enable_thinking /
// thinking_budget).
//
// Three tiers, no silent drops:
//   400  shape-changing unsupported fields, unknown or conflicting effort,
//        out-of-range budget
//   accept  stream_options.include_usage, reasoning_effort, enable_thinking,
//        thinking_budget / max_thinking_tokens (all implemented exactly)
//   warn-and-accept  output-neutral intent fields -> X-Goss-Ignored-Params

#include "goss_request.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

namespace {

int failures = 0;
int checks = 0;

void check(bool condition, const std::string & what) {
    ++checks;
    if (!condition) {
        std::fprintf(stderr, "  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

nlohmann::json parse(const char * text) {
    return nlohmann::json::parse(text, nullptr, true);
}

bool sampling_rejects(const char * text, const std::string & expected_substring = {},
                      int ctx_len = 8192) {
    nlohmann::json body;
    try {
        body = nlohmann::json::parse(text);
    } catch (const std::exception &) {
        return true;
    }
    goss::GossSamplingParams params;
    std::string err;
    if (goss::parse_sampling_params(body, 64, ctx_len, params, err)) return false;
    return expected_substring.empty() || err.find(expected_substring) != std::string::npos;
}

// Tier 1 helper: returns true when the body is rejected with the substring.
bool rejected(const char * text, const std::string & expected_substring = {}) {
    nlohmann::json body;
    try {
        body = nlohmann::json::parse(text);
    } catch (const std::exception &) {
        return true;
    }
    std::string err;
    goss::GossRequestPolicy pol;
    if (goss::reject_unsupported_options(body, err, &pol)) return false;
    return expected_substring.empty() || err.find(expected_substring) != std::string::npos;
}

goss::GossRequestPolicy accepted(const char * text) {
    const auto body = parse(text);
    std::string err;
    goss::GossRequestPolicy pol;
    const bool ok = goss::reject_unsupported_options(body, err, &pol);
    check(ok, std::string("accepted: ") + text + (ok ? "" : " (" + err + ")"));
    return pol;
}

bool has_ignored(const goss::GossRequestPolicy & pol, const char * field) {
    for (const auto & f : pol.ignored) {
        if (f == field) return true;
    }
    return false;
}

// v1.1 thinking: returns true when the body is rejected with the substring.
bool thinking_rejects(const char * text, const std::string & expected_substring = {},
                      int ctx_len = 8192,
                      goss::GossReasoningEffort def = goss::GossReasoningEffort::Xhigh) {
    nlohmann::json body;
    try {
        body = nlohmann::json::parse(text);
    } catch (const std::exception &) {
        return true;
    }
    goss::GossThinkingParams think;
    std::string err;
    if (goss::parse_thinking_params(body, def, ctx_len, think, err)) return false;
    return expected_substring.empty() || err.find(expected_substring) != std::string::npos;
}

goss::GossThinkingParams thinking_accepts(
        const char * text, int ctx_len = 8192,
        goss::GossReasoningEffort def = goss::GossReasoningEffort::Xhigh) {
    const auto body = parse(text);
    goss::GossThinkingParams think;
    std::string err;
    const bool ok = goss::parse_thinking_params(body, def, ctx_len, think, err);
    check(ok, std::string("thinking accepted: ") + text + (ok ? "" : " (" + err + ")"));
    return think;
}

} // namespace

int main() {
    // --- stream flag -------------------------------------------------------
    {
        bool stream = false;
        std::string err;
        check(!goss::parse_stream_flag(parse(R"({"stream":"true"})"), stream, err),
              "stream as a string is rejected");
        check(goss::parse_stream_flag(parse(R"({"stream":true})"), stream, err) && stream,
              "stream boolean true accepted");
        check(goss::parse_stream_flag(parse(R"({})"), stream, err) && !stream,
              "absent stream defaults to false");
        check(!goss::parse_stream_flag(parse(R"({"stream":1})"), stream, err),
              "stream as a number is rejected");
    }

    // --- numeric bounds ----------------------------------------------------
    check(sampling_rejects(R"({"temperature":-0.1})", "temperature"), "negative temperature");
    check(sampling_rejects(R"({"temperature":101})", "temperature"), "excessive temperature");
    check(sampling_rejects(R"({"temperature":"0.7"})", "temperature"), "string temperature");
    check(sampling_rejects(R"({"temperature":1e400})"), "overflowing temperature");
    check(sampling_rejects(R"({"top_k":-1})", "top_k"), "negative top_k");
    check(sampling_rejects(R"({"top_k":1000001})", "top_k"), "excessive top_k");
    check(sampling_rejects(R"({"top_k":1.5})", "top_k"), "fractional top_k");
    check(sampling_rejects(R"({"top_p":1.5})", "top_p"), "top_p above one");
    check(sampling_rejects(R"({"min_p":1.0})", "min_p"), "min_p must be below one");
    check(sampling_rejects(R"({"seed":-2})", "seed"), "seed below -1");
    check(sampling_rejects(R"({"max_tokens":-1})", "max_tokens"), "negative max_tokens");
    check(sampling_rejects(R"({"max_tokens":1000001})", "max_tokens"), "excessive max_tokens");
    check(sampling_rejects(R"({"max_tokens":9000})", "context"), "max_tokens above context");
    check(sampling_rejects(R"({"max_tokens":8,"max_completion_tokens":9})", "disagree"),
          "conflicting max_tokens fields");
    {
        nlohmann::json body;
        body["max_tokens"] = std::numeric_limits<uint64_t>::max();
        goss::GossSamplingParams params;
        std::string err;
        check(!goss::parse_sampling_params(body, 64, 8192, params, err), "u64 max_tokens rejected");
        check(err.find("overflow") != std::string::npos, "overflow error mentions overflow");
    }
    {
        nlohmann::json body;
        body["temperature"] = std::nan("");
        goss::GossSamplingParams params;
        std::string err;
        check(!goss::parse_sampling_params(body, 64, 8192, params, err), "NaN temperature rejected");
    }

    // --- valid values are preserved ---------------------------------------
    {
        goss::GossSamplingParams params;
        std::string err;
        const auto body = parse(R"({"temperature":0.6,"top_k":20,"top_p":0.9,"min_p":0.02,
                                     "seed":42,"max_tokens":128,"stop":["\n\n","END"]})");
        check(goss::parse_sampling_params(body, 64, 8192, params, err), "valid params accepted");
        check(params.temperature == 0.6f && params.top_k == 20 && params.seed == 42,
              "valid scalar values preserved");
        check(params.max_tokens == 128 && params.stop.size() == 2, "valid list values preserved");
        check(!params.is_greedy(), "non-greedy classification");
        check(!params.has_penalties(), "default penalties inactive");
    }
    {
        goss::GossSamplingParams params;
        std::string err;
        check(goss::parse_sampling_params(parse(R"({"temperature":0})"), 64, 8192, params, err) &&
              params.is_greedy(), "temperature 0 is greedy");
    }
    check(sampling_rejects(R"({"stop":42})", "stop"), "numeric stop rejected");
    check(sampling_rejects(R"({"stop":[1]})", "stop"), "non-string stop element rejected");
    check(sampling_rejects(R"({"stop":""})", "stop"), "empty stop string rejected");
    {
        goss::GossSamplingParams params;
        std::string err;
        check(goss::parse_sampling_params(parse(R"({"stop":[]})"), 64, 8192, params, err) &&
              params.stop.empty(), "empty stop array accepted");
    }

    // --- penalties: ranges and defaults (P1 M1) ---------------------------
    {
        goss::GossSamplingParams params;
        std::string err;
        check(goss::parse_sampling_params(
                  parse(R"({"repetition_penalty":1.1,"presence_penalty":0.5,
                            "frequency_penalty":-0.25,"penalty_last_n":32})"),
                  64, 8192, params, err),
              "penalties accepted");
        check(params.penalties.repetition == 1.1f && params.penalties.presence == 0.5f,
              "penalty values preserved");
        check(params.penalties.frequency == -0.25f && params.penalties.last_n == 32,
              "frequency and window preserved");
        check(params.has_penalties(), "penalties detected");
    }
    check(sampling_rejects(R"({"repetition_penalty":0})", "repetition_penalty"),
          "repetition_penalty 0 rejected");
    check(sampling_rejects(R"({"repetition_penalty":10.5})", "repetition_penalty"),
          "repetition_penalty above 10 rejected");
    check(sampling_rejects(R"({"presence_penalty":2.5})", "presence_penalty"),
          "presence_penalty above 2 rejected");
    check(sampling_rejects(R"({"frequency_penalty":-2.5})", "frequency_penalty"),
          "frequency_penalty below -2 rejected");
    check(sampling_rejects(R"({"penalty_last_n":-2})", "penalty_last_n"),
          "penalty_last_n below -1 rejected");
    {
        goss::GossSamplingParams params;
        std::string err;
        check(goss::parse_sampling_params(parse(R"({"repetition_penalty":1.0,
                                                   "penalty_last_n":-1})"),
                                          64, 8192, params, err),
              "neutral penalties with full window accepted");
        check(!params.has_penalties(), "neutral values still inactive");
    }

    // --- Tier 1: HTTP 400 --------------------------------------------------
    check(rejected(R"({"n":2})", "n"), "n>1 rejected");
    check(!rejected(R"({"n":1})"), "n=1 accepted");
    check(rejected(R"({"best_of":2})", "best_of"), "best_of>1 rejected");
    check(rejected(R"({"logprobs":true})", "logprobs"), "logprobs rejected");
    check(!rejected(R"({"logprobs":false})"), "logprobs=false accepted");
    check(rejected(R"({"top_logprobs":2})", "top_logprobs"), "top_logprobs rejected");
    check(rejected(R"({"tools":[{"type":"function"}]})", "function"), "malformed tools rejected");
    check(!rejected(R"({"tools":[{"type":"function","function":{"name":"read_file"}}]})"),
          "valid tools accepted");
    check(!rejected(R"({"tools":[]})"), "empty tools accepted");
    check(!rejected(R"({"tool_choice":"auto"})"), "tool_choice auto accepted");
    check(rejected(R"({"tool_choice":"required"})", "tools"), "tool_choice required without tools rejected");
    check(!rejected(R"({"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"required"})"),
          "tool_choice required with tools accepted");
    check(!rejected(R"({"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":{"type":"function","function":{"name":"f"}}})"),
          "tool_choice named function accepted");
    check(rejected(R"({"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":{"type":"function","function":{"name":"missing"}}})", "missing"),
          "tool_choice unknown function rejected");
    check(!rejected(R"({"tool_choice":"none"})"), "tool_choice none accepted");
    check(rejected(R"({"logit_bias":{"1":2}})", "logit_bias"), "non-empty logit_bias rejected");
    check(!rejected(R"({"logit_bias":{}})"), "empty logit_bias accepted");
    check(rejected(R"({"grammar":"root ::= x"})", "grammar"), "grammar rejected");
    check(rejected(R"({"guided_json":{"type":"object"}})", "guided_json"), "guided_json rejected");
    check(rejected(R"({"stop_token_ids":[1]})", "stop_token_ids"), "stop_token_ids rejected");
    check(rejected(R"({"ignore_eos":true})", "ignore_eos"), "ignore_eos rejected");
    check(rejected(R"({"min_tokens":1})", "min_tokens"), "min_tokens rejected");
    check(rejected(R"({"echo":true})", "echo"), "echo rejected");
    check(rejected(R"({"suffix":"x"})", "suffix"), "non-empty suffix rejected");
    check(!rejected(R"({"suffix":""})"), "empty suffix accepted");
    check(rejected(R"({"response_format":{"type":"yaml"}})", "response_format"),
          "unknown response_format.type rejected");
    check(!rejected(R"({"parallel_tool_calls":true})"),
          "parallel_tool_calls=true accepted");
    check(rejected(R"({"parallel_tool_calls":"yes"})", "parallel_tool_calls"),
          "non-boolean parallel_tool_calls rejected");

    // --- message shapes ----------------------------------------------------
    {
        std::string err;
        check(goss::validate_message_shape(
                  parse(R"({"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"read","arguments":"{\"path\":\"a.py\"}"}}]})"), err),
              "valid assistant tool_calls history accepted");
        check(!goss::validate_message_shape(
                  parse(R"({"role":"assistant","tool_calls":[{"id":"x"}]})"), err),
              "malformed assistant tool_calls history rejected");
        check(!goss::validate_message_shape(
                  parse(R"({"role":"user","tool_calls":[{"id":"call_1","type":"function","function":{"name":"read","arguments":"{}"}}]})"), err),
              "user tool_calls rejected");
        check(!goss::validate_message_shape(
                  parse(R"({"role":"assistant","function_call":{"name":"f"}})"), err),
              "legacy function_call history rejected");
        check(goss::validate_message_shape(
                  parse(R"({"role":"tool","content":"x","tool_call_id":"abc"})"), err),
              "role tool with string tool_call_id accepted");
        check(!goss::validate_message_shape(
                  parse(R"({"role":"tool","content":"x","tool_call_id":5})"), err),
              "non-string tool_call_id rejected");
        check(!goss::validate_message_shape(
                  parse(R"({"role":"assistant","reasoning_content":5})"), err),
              "non-string reasoning_content rejected");
    }

    // --- roles -------------------------------------------------------------
    {
        std::string err;
        check(goss::validate_role("system", err) && goss::validate_role("user", err) &&
              goss::validate_role("assistant", err), "supported roles accepted");
        check(goss::validate_role("developer", err), "developer role accepted");
        check(goss::validate_role("tool", err), "tool role accepted");
        check(!goss::validate_role("function", err), "function role rejected");
        check(!goss::validate_role("", err), "empty role rejected");
    }
    {
        bool disable = false;
        std::string err;
        check(goss::parse_disable_thinking(
                  parse(R"({"chat_template_kwargs":{"enable_thinking":false}})"), disable, err) &&
              disable, "enable_thinking=false disables thinking");
        check(!goss::parse_disable_thinking(
                  parse(R"({"chat_template_kwargs":{"enable_thinking":"no"}})"), disable, err),
              "non-boolean enable_thinking rejected");
        check(!goss::parse_disable_thinking(parse(R"({"chat_template_kwargs":[]})"), disable, err),
              "non-object chat_template_kwargs rejected");
    }

    // --- Tier 2: stream_options.include_usage -----------------------------
    {
        const auto pol = accepted(R"({"stream_options":{"include_usage":true}})");
        check(pol.include_usage, "include_usage accepted and enabled");
        check(pol.stream_options_seen, "stream_options presence recorded");
        check(!pol.has_ignored(), "include_usage is implemented, not ignored");
    }
    {
        const auto pol = accepted(R"({"stream_options":{"include_usage":false}})");
        check(!pol.include_usage && pol.stream_options_seen, "include_usage=false accepted");
    }
    check(rejected(R"({"stream_options":{"include_usage":"yes"}})", "include_usage"),
          "non-boolean include_usage rejected");
    check(rejected(R"({"stream_options":{"foo":true}})", "stream_options.foo"),
          "unknown stream_options key rejected");
    check(rejected(R"({"stream_options":[]})", "stream_options"),
          "stream_options array rejected");

    // --- Tier 3: warn-and-accept ------------------------------------------
    {
        const auto pol = accepted(R"({"response_format":{"type":"json_object"}})");
        check(has_ignored(pol, "response_format"), "json_object is ignored, not dropped");
        check(pol.ignored_header().find("response_format") != std::string::npos,
              "ignored header lists response_format");
    }
    {
        const auto pol = accepted(
            R"({"response_format":{"type":"json_schema","json_schema":{"name":"x"}}})");
        check(has_ignored(pol, "response_format"), "json_schema accepted with warning");
    }
    {
        const auto pol = accepted(R"({"response_format":{"type":"text"}})");
        check(has_ignored(pol, "response_format"), "text response_format accepted");
    }
    {
        const auto pol = accepted(
            R"({"user":"u1","metadata":{"k":1},"store":true,"service_tier":"auto",
                "verbosity":"low","parallel_tool_calls":false})");
        for (const char * f : {"user", "metadata", "store", "service_tier",
                               "verbosity"}) {
            check(has_ignored(pol, f), std::string("warn-and-accept: ") + f);
        }
        check(!has_ignored(pol, "parallel_tool_calls"),
              "parallel_tool_calls is implemented, not ignored");
        check(pol.ignored.size() == 5, "no duplicate ignored entries");
    }
    {
        // v1.1: reasoning_effort is implemented, so it must NOT be reported as
        // ignored any more (that would be a lie about the rendered prompt).
        const auto pol = accepted(R"({"reasoning_effort":"xhigh"})");
        check(!has_ignored(pol, "reasoning_effort"),
              "reasoning_effort is implemented, not warn-and-ignored");
    }
    {
        const auto pol = accepted("{}");
        check(!pol.has_ignored(), "empty body has no ignored fields");
        check(pol.ignored_header().empty(), "empty ignored header");
    }

    // --- v1.1: reasoning_effort / enable_thinking --------------------------
    {
        const auto t = thinking_accepts("{}");
        check(t.effort == goss::GossReasoningEffort::Xhigh && t.thinking_enabled,
              "omitted effort defaults to xhigh with thinking enabled");
        check(!t.effort_explicit && !t.budget_explicit,
              "nothing is reported explicit when omitted");
    }
    {
        const auto t = thinking_accepts(R"({"reasoning_effort":"xhigh"})");
        check(t.effort == goss::GossReasoningEffort::Xhigh && t.thinking_enabled && t.effort_explicit,
              "xhigh accepted");
    }
    {
        const auto t = thinking_accepts(R"({"reasoning_effort":"high"})");
        check(t.effort == goss::GossReasoningEffort::High && t.thinking_enabled, "high accepted");
    }
    {
        const auto t = thinking_accepts(R"({"reasoning_effort":"medium"})", 8192,
                                        goss::GossReasoningEffort::Xhigh);
        check(t.effort == goss::GossReasoningEffort::Medium && t.thinking_enabled,
              "medium accepted and overrides the CLI default");
    }
    {
        const auto t = thinking_accepts(R"({"reasoning_effort":"low"})");
        check(t.effort == goss::GossReasoningEffort::Low && t.thinking_enabled, "low accepted");
    }
    {
        const auto t = thinking_accepts(R"({"reasoning_effort":"none"})");
        check(t.effort == goss::GossReasoningEffort::None && !t.thinking_enabled,
              "none disables thinking");
    }
    {
        const auto t = thinking_accepts(R"({})", 8192, goss::GossReasoningEffort::Medium);
        check(t.effort == goss::GossReasoningEffort::Medium,
              "omitted effort follows the CLI default (medium)");
    }
    {
        const auto t = thinking_accepts(
            R"({"chat_template_kwargs":{"enable_thinking":false}})");
        check(t.effort == goss::GossReasoningEffort::None && !t.thinking_enabled,
              "enable_thinking=false is effort none");
    }
    {
        const auto t = thinking_accepts(
            R"({"chat_template_kwargs":{"enable_thinking":false},"reasoning_effort":"none"})");
        check(!t.thinking_enabled, "enable_thinking=false with effort none is consistent");
    }
    {
        const auto t = thinking_accepts(R"({"chat_template_kwargs":{"enable_thinking":true}})");
        check(t.effort == goss::GossReasoningEffort::Xhigh && t.thinking_enabled,
              "enable_thinking=true keeps the default effort");
    }
    check(thinking_rejects(R"({"reasoning_effort":"minimal"})", "reasoning_effort"),
          "unknown effort 'minimal' rejected");
    check(thinking_rejects(R"({"reasoning_effort":"max"})", "reasoning_effort"),
          "unknown effort 'max' rejected");
    check(thinking_rejects(R"({"reasoning_effort":""})", "reasoning_effort"),
          "empty effort rejected");
    check(thinking_rejects(R"({"reasoning_effort":5})", "reasoning_effort"),
          "non-string effort rejected");
    check(thinking_rejects(R"({"reasoning_effort":true})", "reasoning_effort"),
          "boolean effort rejected");
    check(thinking_rejects(
              R"({"chat_template_kwargs":{"enable_thinking":false},"reasoning_effort":"xhigh"})",
              "conflicts"),
          "enable_thinking=false + xhigh is a conflict");
    check(thinking_rejects(
              R"({"chat_template_kwargs":{"enable_thinking":true},"reasoning_effort":"none"})",
              "conflicts"),
          "enable_thinking=true + none is a conflict");
    check(thinking_rejects(R"({"chat_template_kwargs":[]})", "chat_template_kwargs"),
          "non-object chat_template_kwargs rejected");
    check(thinking_rejects(R"({"chat_template_kwargs":{"enable_thinking":"no"}})",
                           "enable_thinking"),
          "non-boolean enable_thinking rejected");

    // --- v1.1: thinking_budget / max_thinking_tokens -----------------------
    {
        const auto t = thinking_accepts("{}");
        check(t.thinking_budget == 0 && !t.budget_explicit,
              "omitted thinking_budget is 0 (unlimited), not explicit");
    }
    {
        const auto t = thinking_accepts(R"({"thinking_budget":0})");
        check(t.thinking_budget == 0 && t.budget_explicit, "explicit 0 is unlimited");
    }
    {
        const auto t = thinking_accepts(R"({"thinking_budget":512})");
        check(t.thinking_budget == 512 && t.budget_explicit, "thinking_budget accepted");
    }
    {
        const auto t = thinking_accepts(R"({"max_thinking_tokens":256})");
        check(t.thinking_budget == 256 && t.budget_explicit, "max_thinking_tokens alias accepted");
    }
    {
        const auto t = thinking_accepts(
            R"({"thinking_budget":64,"max_thinking_tokens":64})");
        check(t.thinking_budget == 64, "agreeing aliases accepted");
    }
    check(thinking_rejects(R"({"thinking_budget":64,"max_thinking_tokens":65})", "disagree"),
          "conflicting aliases rejected");
    check(thinking_rejects(R"({"thinking_budget":-1})", "thinking_budget"),
          "negative thinking_budget rejected");
    check(thinking_rejects(R"({"max_thinking_tokens":-5})", "max_thinking_tokens"),
          "negative max_thinking_tokens rejected");
    check(thinking_rejects(R"({"thinking_budget":9000})", "context"),
          "thinking_budget above ctx_len rejected");
    check(thinking_rejects(R"({"thinking_budget":100.5})", "integer"),
          "fractional thinking_budget rejected");
    check(thinking_rejects(R"({"thinking_budget":"64"})", "integer"),
          "string thinking_budget rejected");
    {
        const auto t = thinking_accepts(R"({"thinking_budget":8192})", 8192);
        check(t.thinking_budget == 8192, "thinking_budget == ctx_len accepted");
    }

    // --- commit arithmetic (shared with the cancellation test) -------------
    check(goss::goss_commit_count_after_emit(goss::EmitWhy::ClientGone, 3) == 3,
          "ClientGone commits j, not j+1");
    check(goss::goss_commit_count_after_emit(goss::EmitWhy::Ok, 3) == 4,
          "delivered token commits j+1");

    // --- v1.1: GossReasoningSplitter ---------------------------------------
    {
        // Leading <think> pushed byte-by-byte, split </think>, repeated close & whitespace stripped
        goss::GossReasoningSplitter sp;
        sp.reset(true);
        check(sp.in_reasoning() && !sp.closed(), "splitter starts in reasoning when expected");
        const std::string raw = std::string(goss::kGossThinkOpenTag) +
            "\nStep 1: check.\n" + std::string(goss::kGossThinkCloseTag) +
            "\n\n" + std::string(goss::kGossThinkCloseTag) + "\n\nFinal answer.";
        std::string r_out, c_out;
        for (char ch : raw) {
            const auto p = sp.push(std::string(1, ch));
            r_out += p.reasoning;
            c_out += p.content;
        }
        const auto tail = sp.flush();
        r_out += tail.reasoning;
        c_out += tail.content;
        check(sp.closed() && !sp.in_reasoning(), "splitter closed after </think>");
        check(r_out == "\nStep 1: check.\n", "reasoning_content excludes <think> and </think>");
        check(c_out == "Final answer.", "content strips leading whitespace and repeated close tag");
        check(r_out.find(goss::kGossThinkOpenTag) == std::string::npos &&
              r_out.find(goss::kGossThinkCloseTag) == std::string::npos &&
              c_out.find(goss::kGossThinkCloseTag) == std::string::npos,
              "no think tags leaked into reasoning or content");
    }
    {
        // Direct reasoning without <think> open tag
        goss::GossReasoningSplitter sp;
        sp.reset(true);
        const auto p1 = sp.push("Direct thought");
        const auto p2 = sp.push(std::string(goss::kGossThinkCloseTag) + "\n\nOk");
        const auto p3 = sp.flush();
        check(p1.reasoning + p2.reasoning + p3.reasoning == "Direct thought",
              "direct reasoning without <think> collected cleanly");
        check(p1.content + p2.content + p3.content == "Ok",
              "direct reasoning transitions to content on </think>");
    }
    {
        // force_close() + injected kGossThinkCloseInjection
        goss::GossReasoningSplitter sp;
        sp.reset(true);
        std::string r_out = sp.push("Thinking step 1.</").reasoning;
        const auto held = sp.force_close();
        r_out += held.reasoning;
        check(sp.closed(), "force_close() transitions to Answer");
        const auto inj = sp.push(goss::kGossThinkCloseInjection);
        const auto ans = sp.push("Forced answer.");
        const auto fl = sp.flush();
        check(r_out == "Thinking step 1.", "force_close holds back partial </ and drops it on force_close");
        check((held.content + inj.content + ans.content + fl.content) == "Forced answer.",
              "injected close delimiter stripped before answer content");
        check((inj.reasoning + ans.reasoning + fl.reasoning).empty(),
              "no reasoning emitted after force_close");
    }
    {
        // Truncated CoT without </think>: stays in reasoning, content remains empty
        goss::GossReasoningSplitter sp;
        sp.reset(true);
        auto p = sp.push("Incomplete chain of thought");
        auto f = sp.flush();
        check((p.reasoning + f.reasoning) == "Incomplete chain of thought",
              "truncated CoT stays in reasoning_content");
        check((p.content + f.content).empty(),
              "truncated CoT never leaks into content");
    }
    {
        // reasoning_expected=false (enable_thinking=false): leading whitespace stripped, straight to content
        goss::GossReasoningSplitter sp;
        sp.reset(false);
        check(!sp.in_reasoning() && sp.closed(), "reasoning_expected=false starts in Answer");
        auto p = sp.push("\n\nHello!");
        auto f = sp.flush();
        check((p.reasoning + f.reasoning).empty(), "no reasoning when disabled");
        check((p.content + f.content) == "Hello!", "leading whitespace stripped when disabled");
    }

    // --- v1.1: GossThinkingBudget ------------------------------------------
    {
        goss::GossThinkingBudget b0{0, 0, true, false};
        check(!b0.active() && !b0.exhausted(), "budget=0 is unlimited/inactive");
        check(b0.room(8) == 8, "budget=0 does not clamp step room");

        goss::GossThinkingBudget b{16, 10, true, false};
        check(b.active() && !b.exhausted(), "budget=16 spent=10 is active and not exhausted");
        check(b.room(8) == 6, "room(8) clamps to remaining 6 tokens");
        b.spent = 16;
        check(b.exhausted() && b.room(8) == 0, "spent==budget is exhausted with room 0");
        b.in_thinking = false;
        check(!b.active() && !b.exhausted() && b.room(8) == 8,
              "in_thinking=false deactivates budget");
    }

    std::printf("[%s] %d check(s), %d failure(s)\n", failures == 0 ? "PASS" : "FAIL",
                checks, failures);
    return failures == 0 ? 0 : 1;
}
