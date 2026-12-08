// SPDX-License-Identifier: MIT

#pragma once

// =============================================================================
// goss_tools.hpp — OpenAI tool-calling support for Goss (HIP-free, pure C++20)
//
// Implements the DaisyRose-27B / Qwen3.5 tool-calling contract:
//   1. Request parsing & validation: `tools`, `tool_choice` (auto|none|required|
//      {"type":"function","function":{"name":...}}), `parallel_tool_calls`, and
//      assistant `tool_calls` history.
//   2. Jinja2-compatible `tojson` formatter (`goss_py_tojson`) so `<tools>` and
//      non-string parameter values match `DaisyRose-27B-BF16/chat_template.jinja`
//      byte-for-byte.
//   3. Incremental XML/JSON `<tool_call>` parser (`GossToolCallParser`) for
//      both SSE streaming and non-streaming responses, with schema-aware
//      parameter type coercion and malformed-block fallback to plain content.
//
// Nothing here includes HIP, the tokenizer, or the engine, so `make check` and
// `make asan` exercise every path with zero GPU.
// =============================================================================

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace goss {

// -----------------------------------------------------------------------------
// Data types
// -----------------------------------------------------------------------------

struct GossToolCall {
    std::string id;         // OpenAI tool call id, e.g. "call_goss_1_0"
    std::string name;       // function name
    std::string arguments;  // JSON-encoded object string, e.g. {"path":"a.py"}
};

struct GossToolDef {
    std::string    name;
    nlohmann::json raw_json;     // full OpenAI tool object (rendered in <tools>)
    nlohmann::json param_props;  // function.parameters.properties (object or empty)
};

enum class GossToolChoiceMode { Auto, None, Required, Function };

struct GossToolChoice {
    GossToolChoiceMode mode = GossToolChoiceMode::Auto;
    std::string        function_name;
};

struct GossToolsParams {
    std::vector<GossToolDef> tools;
    GossToolChoice           choice;
    bool                     parallel_tool_calls = true;
    bool                     has_tools           = false;

    /// True when tool definitions should be rendered into the prompt and the
    /// output parser should extract `<tool_call>` blocks.
    bool active() const noexcept {
        return !tools.empty() && choice.mode != GossToolChoiceMode::None;
    }

    /// Tools actually exposed in the system prompt (filtered to the forced
    /// function when `tool_choice` names a specific function).
    std::vector<GossToolDef> effective_tools() const {
        if (!active()) return {};
        if (choice.mode == GossToolChoiceMode::Function) {
            for (const auto & t : tools) {
                if (t.name == choice.function_name) return {t};
            }
            return {};
        }
        return tools;
    }
};

// -----------------------------------------------------------------------------
// Jinja2 `| tojson` compatible serializer
//
// Matches Python's `json.dumps(x, ensure_ascii=False, sort_keys=True)` spacing
// (`": "` and `", "`) — `nlohmann::json` already stores object keys sorted.
// -----------------------------------------------------------------------------

inline std::string goss_py_tojson(const nlohmann::json & j) {
    if (j.is_object()) {
        std::string out = "{";
        bool first = true;
        for (auto it = j.begin(); it != j.end(); ++it) {
            if (!first) out += ", ";
            first = false;
            out += nlohmann::json(it.key()).dump();
            out += ": ";
            out += goss_py_tojson(it.value());
        }
        out.push_back('}');
        return out;
    }
    if (j.is_array()) {
        std::string out = "[";
        bool first = true;
        for (const auto & el : j) {
            if (!first) out += ", ";
            first = false;
            out += goss_py_tojson(el);
        }
        out.push_back(']');
        return out;
    }
    return j.dump();
}

// -----------------------------------------------------------------------------
// Verbatim tool-system template fragments from DaisyRose-27B-BF16/chat_template.jinja
// -----------------------------------------------------------------------------

inline constexpr char kGossToolsHeader[] =
    "# Tools\n\nYou have access to the following functions:\n\n<tools>";

inline constexpr char kGossToolsFooter[] =
    "\n</tools>"
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n"
    "<function=example_function_name>\n"
    "<parameter=example_parameter_1>\n"
    "value_1\n"
    "</parameter>\n"
    "<parameter=example_parameter_2>\n"
    "This is the value for the second parameter\n"
    "that can span\n"
    "multiple lines\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>\n\n"
    "<IMPORTANT>\n"
    "Reminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>";

inline constexpr char kGossToolCallOpenTag[]     = "<tool_call>";
inline constexpr char kGossToolCallCloseTag[]    = "</tool_call>";
inline constexpr char kGossToolRespOpenTag[]     = "<tool_response>";
inline constexpr char kGossToolRespCloseTag[]    = "</tool_response>";

// -----------------------------------------------------------------------------
// Request parsing: tools, tool_choice, parallel_tool_calls, assistant tool_calls
// -----------------------------------------------------------------------------

inline bool parse_tools_params(const nlohmann::json & body, GossToolsParams & out,
                               std::string & err) {
    out = GossToolsParams{};

    if (body.contains("tools") && !body["tools"].is_null()) {
        const auto & arr = body["tools"];
        if (!arr.is_array()) {
            err = "'tools' must be an array";
            return false;
        }
        out.tools.reserve(arr.size());
        for (size_t i = 0; i < arr.size(); ++i) {
            const auto & item = arr[i];
            if (!item.is_object()) {
                err = "'tools[" + std::to_string(i) + "]' must be an object";
                return false;
            }
            const std::string tp = item.value("type", "");
            if (tp != "function") {
                err = "'tools[" + std::to_string(i) + "].type' must be 'function'";
                return false;
            }
            if (!item.contains("function") || !item["function"].is_object()) {
                err = "'tools[" + std::to_string(i) + "].function' must be an object";
                return false;
            }
            const auto & fn = item["function"];
            if (!fn.contains("name") || !fn["name"].is_string() || fn["name"].get<std::string>().empty()) {
                err = "'tools[" + std::to_string(i) + "].function.name' must be a non-empty string";
                return false;
            }
            GossToolDef def;
            def.name = fn["name"].get<std::string>();
            def.raw_json = item;
            if (fn.contains("parameters") && fn["parameters"].is_object() &&
                fn["parameters"].contains("properties") && fn["parameters"]["properties"].is_object()) {
                def.param_props = fn["parameters"]["properties"];
            }
            out.tools.push_back(std::move(def));
        }
        out.has_tools = !out.tools.empty();
    }

    if (body.contains("parallel_tool_calls") && !body["parallel_tool_calls"].is_null()) {
        if (!body["parallel_tool_calls"].is_boolean()) {
            err = "'parallel_tool_calls' must be a boolean";
            return false;
        }
        out.parallel_tool_calls = body["parallel_tool_calls"].get<bool>();
    }

    if (body.contains("tool_choice") && !body["tool_choice"].is_null()) {
        const auto & tc = body["tool_choice"];
        if (tc.is_string()) {
            const std::string s = tc.get<std::string>();
            if (s == "auto") {
                out.choice.mode = GossToolChoiceMode::Auto;
            } else if (s == "none") {
                out.choice.mode = GossToolChoiceMode::None;
            } else if (s == "required") {
                if (out.tools.empty()) {
                    err = "'tool_choice' = 'required' requires a non-empty 'tools' array";
                    return false;
                }
                out.choice.mode = GossToolChoiceMode::Required;
            } else {
                err = "Unsupported 'tool_choice' value '" + s +
                      "'; expected 'auto', 'none', 'required', or {\"type\":\"function\",\"function\":{\"name\":...}}";
                return false;
            }
        } else if (tc.is_object()) {
            const std::string tp = tc.value("type", "");
            if (tp != "function" || !tc.contains("function") || !tc["function"].is_object() ||
                !tc["function"].contains("name") || !tc["function"]["name"].is_string() ||
                tc["function"]["name"].get<std::string>().empty()) {
                err = "'tool_choice' object must be {\"type\":\"function\",\"function\":{\"name\":\"...\"}}";
                return false;
            }
            const std::string fname = tc["function"]["name"].get<std::string>();
            bool found = false;
            for (const auto & t : out.tools) {
                if (t.name == fname) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                err = "'tool_choice' function '" + fname + "' is not defined in 'tools'";
                return false;
            }
            out.choice.mode = GossToolChoiceMode::Function;
            out.choice.function_name = fname;
        } else {
            err = "'tool_choice' must be a string or function selector object";
            return false;
        }
    }

    return true;
}

inline bool parse_message_tool_calls(const nlohmann::json & msg,
                                     std::vector<GossToolCall> & out,
                                     std::string & err) {
    out.clear();
    if (!msg.contains("tool_calls") || msg["tool_calls"].is_null()) return true;
    const auto & arr = msg["tool_calls"];
    if (!arr.is_array()) {
        err = "'tool_calls' must be an array";
        return false;
    }
    out.reserve(arr.size());
    for (size_t i = 0; i < arr.size(); ++i) {
        const auto & item = arr[i];
        if (!item.is_object()) {
            err = "'tool_calls[" + std::to_string(i) + "]' must be an object";
            return false;
        }
        if (item.contains("type") && !item["type"].is_null()) {
            if (!item["type"].is_string() || item["type"].get<std::string>() != "function") {
                err = "'tool_calls[" + std::to_string(i) + "].type' must be 'function'";
                return false;
            }
        }
        if (item.contains("id") && !item["id"].is_null() && !item["id"].is_string()) {
            err = "'tool_calls[" + std::to_string(i) + "].id' must be a string";
            return false;
        }
        // Accept both OpenAI shape ({id, type, function:{name, arguments}}) and
        // flat HF shape ({name, arguments}) as chat_template.jinja does.
        const nlohmann::json & fn = item.contains("function") ? item["function"] : item;
        if (!fn.is_object() || !fn.contains("name") || !fn["name"].is_string() ||
            fn["name"].get<std::string>().empty()) {
            err = "'tool_calls[" + std::to_string(i) + "].function.name' must be a non-empty string";
            return false;
        }
        GossToolCall tc;
        if (item.contains("id") && item["id"].is_string()) {
            tc.id = item["id"].get<std::string>();
        }
        tc.name = fn["name"].get<std::string>();
        if (fn.contains("arguments") && !fn["arguments"].is_null()) {
            if (fn["arguments"].is_string()) {
                const std::string raw = fn["arguments"].get<std::string>();
                if (!raw.empty()) {
                    const auto parsed = nlohmann::ordered_json::parse(raw, nullptr, false);
                    if (parsed.is_discarded() || !parsed.is_object()) {
                        err = "'tool_calls[" + std::to_string(i) + "].function.arguments' must be a JSON object string";
                        return false;
                    }
                    tc.arguments = parsed.dump();
                }
            } else if (fn["arguments"].is_object()) {
                tc.arguments = fn["arguments"].dump();
            } else {
                err = "'tool_calls[" + std::to_string(i) + "].function.arguments' must be a JSON object or JSON string";
                return false;
            }
        }
        out.push_back(std::move(tc));
    }
    return true;
}

// -----------------------------------------------------------------------------
// Schema-aware value coercion for `<parameter=k>v</parameter>`
// -----------------------------------------------------------------------------

namespace detail {

inline std::string_view trim_ascii_sv(std::string_view sv) noexcept {
    size_t a = 0;
    while (a < sv.size() && (sv[a] == ' ' || sv[a] == '\t' || sv[a] == '\r' || sv[a] == '\n')) ++a;
    size_t b = sv.size();
    while (b > a && (sv[b - 1] == ' ' || sv[b - 1] == '\t' || sv[b - 1] == '\r' || sv[b - 1] == '\n')) --b;
    return sv.substr(a, b - a);
}

inline bool schema_allows_type(const nlohmann::json & prop, const char * want) {
    if (!prop.is_object() || !prop.contains("type")) return false;
    const auto & tp = prop["type"];
    if (tp.is_string()) return tp.get<std::string>() == want;
    if (tp.is_array()) {
        for (const auto & e : tp) {
            if (e.is_string() && e.get<std::string>() == want) return true;
        }
    }
    return false;
}

inline bool schema_is_string_only(const nlohmann::json & prop) {
    if (!prop.is_object() || !prop.contains("type")) return false;
    const auto & tp = prop["type"];
    if (tp.is_string()) return tp.get<std::string>() == "string";
    if (tp.is_array()) {
        bool has_string = false;
        for (const auto & e : tp) {
            if (!e.is_string()) return false;
            const std::string s = e.get<std::string>();
            if (s == "string") has_string = true;
            else if (s != "null") return false;
        }
        return has_string;
    }
    return false;
}

inline nlohmann::json coerce_param_value(const std::string & raw,
                                         const nlohmann::json * prop) {
    // Strip at most one leading newline and one trailing newline added by the
    // `<parameter=k>\n...\n</parameter>` framing, preserving internal whitespace.
    std::string val = raw;
    if (!val.empty() && val.front() == '\r' && val.size() >= 2 && val[1] == '\n') {
        val.erase(0, 2);
    } else if (!val.empty() && val.front() == '\n') {
        val.erase(0, 1);
    }
    if (val.size() >= 2 && val[val.size() - 2] == '\r' && val.back() == '\n') {
        val.erase(val.size() - 2, 2);
    } else if (!val.empty() && val.back() == '\n') {
        val.pop_back();
    }

    if (prop != nullptr && schema_is_string_only(*prop)) {
        // Explicit string schema: if it also allows null and text is literal "null", allow null.
        if (schema_allows_type(*prop, "null") && trim_ascii_sv(val) == "null") {
            return nullptr;
        }
        return nlohmann::json(val);
    }

    const std::string_view trimmed = trim_ascii_sv(val);
    if (!trimmed.empty()) {
        const auto parsed = nlohmann::json::parse(trimmed.begin(), trimmed.end(), nullptr, false);
        if (!parsed.is_discarded()) {
            if (prop != nullptr && prop->is_object() && prop->contains("type")) {
                if ((parsed.is_number_integer() && (schema_allows_type(*prop, "integer") || schema_allows_type(*prop, "number"))) ||
                    (parsed.is_number() && schema_allows_type(*prop, "number")) ||
                    (parsed.is_boolean() && schema_allows_type(*prop, "boolean")) ||
                    (parsed.is_array() && schema_allows_type(*prop, "array")) ||
                    (parsed.is_object() && schema_allows_type(*prop, "object")) ||
                    (parsed.is_null() && schema_allows_type(*prop, "null"))) {
                    return parsed;
                }
            } else {
                // No schema entry: parse structured JSON values, booleans, null, numbers.
                if (parsed.is_object() || parsed.is_array() || parsed.is_boolean() ||
                    parsed.is_null() || parsed.is_number()) {
                    return parsed;
                }
            }
        }
    }
    return nlohmann::json(val);
}

inline size_t find_closing_param_tag(const std::string & body, size_t from) {
    static constexpr std::string_view kClose = "</parameter>";
    static constexpr std::string_view kNextP = "<parameter=";
    size_t pos = from;
    while ((pos = body.find(kClose, pos)) != std::string::npos) {
        size_t after = pos + kClose.size();
        while (after < body.size() &&
               (body[after] == ' ' || body[after] == '\t' || body[after] == '\r' || body[after] == '\n')) {
            ++after;
        }
        if (after >= body.size() || body.compare(after, kNextP.size(), kNextP) == 0) {
            return pos;
        }
        pos += kClose.size();
    }
    // Fallback to first closing tag if the model emitted extra text after </parameter>.
    return body.find(kClose, from);
}

} // namespace detail

// -----------------------------------------------------------------------------
// Single `<tool_call>` body parser (Qwen3.5 XML + JSON fallback)
// -----------------------------------------------------------------------------

inline bool parse_tool_call_inner(const std::string & inner,
                                  const std::vector<GossToolDef> & tools,
                                  std::string & out_name,
                                  std::string & out_arguments) {
    out_name.clear();
    out_arguments.clear();

    const std::string_view trimmed = detail::trim_ascii_sv(inner);
    if (trimmed.empty()) return false;

    // 1. Primary format: Qwen3.5 / DaisyRose XML
    //    <function=NAME>
    //    <parameter=KEY>
    //    VALUE
    //    </parameter>
    //    </function>
    static constexpr std::string_view kFnOpen  = "<function=";
    static constexpr std::string_view kFnClose = "</function>";
    static constexpr std::string_view kPmOpen  = "<parameter=";
    static constexpr std::string_view kPmClose = "</parameter>";

    const size_t fn_pos = inner.find(kFnOpen);
    if (fn_pos != std::string::npos) {
        const size_t name_start = fn_pos + kFnOpen.size();
        const size_t name_end = inner.find('>', name_start);
        if (name_end == std::string::npos) return false;
        const std::string_view name_sv = detail::trim_ascii_sv(
            std::string_view(inner).substr(name_start, name_end - name_start));
        if (name_sv.empty()) return false;

        const size_t fn_body_start = name_end + 1;
        size_t fn_body_end = inner.rfind(kFnClose);
        if (fn_body_end == std::string::npos || fn_body_end < fn_body_start) {
            fn_body_end = inner.size();
        }
        const std::string fn_body = inner.substr(fn_body_start, fn_body_end - fn_body_start);

        // Enforce declared/allowed function membership whenever tools are provided
        // (covers both undeclared hallucinations under auto/required and disallowed
        // functions under forced tool_choice={"type":"function","function":{"name":...}}).
        bool declared = tools.empty();
        const nlohmann::json * param_props = nullptr;
        for (const auto & t : tools) {
            if (t.name == name_sv) {
                declared = true;
                if (t.param_props.is_object()) param_props = &t.param_props;
                break;
            }
        }
        if (!declared) return false;

        nlohmann::ordered_json args = nlohmann::ordered_json::object();
        size_t p = 0;
        while (p < fn_body.size()) {
            const size_t pm = fn_body.find(kPmOpen, p);
            if (pm == std::string::npos) break;
            const size_t k_start = pm + kPmOpen.size();
            const size_t k_end = fn_body.find('>', k_start);
            if (k_end == std::string::npos) break;
            const std::string key(detail::trim_ascii_sv(
                std::string_view(fn_body).substr(k_start, k_end - k_start)));
            const size_t v_start = k_end + 1;
            const size_t v_end = detail::find_closing_param_tag(fn_body, v_start);
            if (v_end == std::string::npos) break;
            if (!key.empty()) {
                const nlohmann::json * prop = nullptr;
                if (param_props != nullptr && param_props->contains(key)) {
                    prop = &(*param_props)[key];
                }
                args[key] = detail::coerce_param_value(
                    fn_body.substr(v_start, v_end - v_start), prop);
            }
            p = v_end + kPmClose.size();
        }

        out_name = std::string(name_sv);
        out_arguments = args.dump();
        return true;
    }

    // 2. Fallback format: JSON object {"name": "...", "arguments": {...}}
    if (trimmed.front() == '{') {
        const auto j = nlohmann::json::parse(trimmed.begin(), trimmed.end(), nullptr, false);
        if (!j.is_discarded() && j.is_object() &&
            j.contains("name") && j["name"].is_string() && !j["name"].get<std::string>().empty()) {
            const std::string cand_name = j["name"].get<std::string>();
            bool declared = tools.empty();
            for (const auto & t : tools) {
                if (t.name == cand_name) {
                    declared = true;
                    break;
                }
            }
            if (!declared) return false;
            out_name = cand_name;
            if (!j.contains("arguments") || j["arguments"].is_null()) {
                out_arguments = "{}";
            } else if (j["arguments"].is_object()) {
                out_arguments = j["arguments"].dump();
            } else if (j["arguments"].is_string()) {
                const std::string s = j["arguments"].get<std::string>();
                const auto parsed = nlohmann::json::parse(s, nullptr, false);
                out_arguments = (!parsed.is_discarded() && parsed.is_object()) ? parsed.dump() : s;
            } else {
                return false;
            }
            return true;
        }
    }

    return false;
}

// -----------------------------------------------------------------------------
// GossToolCallParser — incremental streaming + non-streaming parser
// -----------------------------------------------------------------------------

class GossToolCallParser {
public:
    struct Pieces {
        std::string               content;
        std::vector<GossToolCall> tool_calls;
        bool empty() const noexcept { return content.empty() && tool_calls.empty(); }
    };

    void reset(bool active, std::vector<GossToolDef> tools = {},
               std::string id_prefix = "call_goss_",
               bool allow_parallel = true) {
        active_ = active;
        tools_ = std::move(tools);
        id_prefix_ = std::move(id_prefix);
        allow_parallel_ = allow_parallel;
        state_ = State::Text;
        pending_.clear();
        call_buf_.clear();
        total_calls_ = 0;
    }

    bool active() const noexcept { return active_; }
    size_t total_calls() const noexcept { return total_calls_; }

    Pieces push(const std::string & text) {
        Pieces out;
        if (!active_) {
            out.content = text;
            return out;
        }
        if (!text.empty()) {
            if (state_ == State::InToolCall) call_buf_ += text;
            else pending_ += text;
        }
        drain(false, out);
        return out;
    }

    Pieces flush() {
        Pieces out;
        if (!active_) return out;
        drain(true, out);
        return out;
    }

private:
    enum class State { Text, InToolCall, AfterToolCall };

    static size_t delimiter_holdback(const std::string & s, const std::string & tag) noexcept {
        const size_t lim = std::min(s.size(), tag.size() - 1);
        for (size_t k = lim; k > 0; --k) {
            if (s.compare(s.size() - k, k, tag, 0, k) == 0) return k;
        }
        return 0;
    }

    void emit_parsed_call(const std::string & inner, Pieces & out) {
        std::string name, args;
        if (parse_tool_call_inner(inner, tools_, name, args)) {
            if (allow_parallel_ || total_calls_ == 0) {
                GossToolCall tc;
                tc.id = id_prefix_ + std::to_string(total_calls_);
                tc.name = std::move(name);
                tc.arguments = std::move(args);
                out.tool_calls.push_back(std::move(tc));
                ++total_calls_;
            }
        } else {
            // Malformed tool_call: never silently drop model output.
            out.content += kGossToolCallOpenTag;
            out.content += inner;
            out.content += kGossToolCallCloseTag;
        }
    }

    void drain(bool final, Pieces & out) {
        const std::string open  = kGossToolCallOpenTag;
        const std::string close = kGossToolCallCloseTag;

        for (;;) {
            if (state_ == State::Text || state_ == State::AfterToolCall) {
                if (state_ == State::AfterToolCall) {
                    // Swallow inter-call whitespace (e.g. "\n" between parallel
                    // <tool_call> blocks) without emitting spurious content deltas.
                    size_t ws = 0;
                    while (ws < pending_.size() &&
                           (pending_[ws] == ' ' || pending_[ws] == '\t' ||
                            pending_[ws] == '\r' || pending_[ws] == '\n')) {
                        ++ws;
                    }
                    if (ws > 0) pending_.erase(0, ws);
                    if (pending_.empty()) return;
                }

                const size_t pos = pending_.find(open);
                if (pos != std::string::npos) {
                    if (pos > 0) {
                        out.content += pending_.substr(0, pos);
                    }
                    call_buf_ = pending_.substr(pos + open.size());
                    pending_.clear();
                    state_ = State::InToolCall;
                    continue;
                }

                if (final) {
                    if (!pending_.empty()) {
                        out.content += pending_;
                        pending_.clear();
                    }
                    return;
                }

                const size_t hold = delimiter_holdback(pending_, open);
                const size_t emit = pending_.size() - hold;
                if (emit > 0) {
                    out.content += pending_.substr(0, emit);
                    pending_.erase(0, emit);
                    state_ = State::Text;
                }
                return;
            }

            // State::InToolCall
            const size_t end_pos = call_buf_.find(close);
            if (end_pos != std::string::npos) {
                const std::string inner = call_buf_.substr(0, end_pos);
                pending_ = call_buf_.substr(end_pos + close.size());
                call_buf_.clear();
                emit_parsed_call(inner, out);
                state_ = State::AfterToolCall;
                continue;
            }

            if (final) {
                if (!call_buf_.empty()) {
                    // If the model finished </function> right before EOS/limit,
                    // still recover the tool call; else emit raw text.
                    std::string name, args;
                    if (call_buf_.find("</function>") != std::string::npos &&
                        parse_tool_call_inner(call_buf_, tools_, name, args)) {
                        emit_parsed_call(call_buf_, out);
                    } else {
                        out.content += open;
                        out.content += call_buf_;
                    }
                    call_buf_.clear();
                }
                state_ = State::Text;
                return;
            }

            return;
        }
    }

    bool                     active_ = false;
    std::vector<GossToolDef> tools_;
    std::string              id_prefix_ = "call_goss_";
    bool                     allow_parallel_ = true;
    State                    state_ = State::Text;
    std::string              pending_;
    std::string              call_buf_;
    size_t                   total_calls_ = 0;
};

} // namespace goss
