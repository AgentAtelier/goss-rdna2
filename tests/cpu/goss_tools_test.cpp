// SPDX-License-Identifier: MIT

// Zero-GPU tests for OpenAI tool calling (goss_tools.hpp + format_chatml).
//
// Exercises:
//   1. goss_py_tojson() parity with Jinja2 `| tojson`
//   2. parse_tools_params() & parse_message_tool_calls() validation
//   3. format_chatml() byte-exact parity with DaisyRose-27B-BF16/chat_template.jinja
//      (system + tools, no-system + tools, tool_choice auto/none/required/function,
//       multi-turn assistant tool_calls + consecutive role=="tool" grouping)
//   4. GossToolCallParser streaming & non-streaming XML/JSON extraction,
//      schema-aware type coercion, parallel calls, split tags, malformed fallback,
//      and parallel_tool_calls=false cap.
//   5. Optional `--render-json` mode used by test_tools_jinja_parity.py to compare
//      format_chatml() byte-for-byte against live Jinja2 on chat_template.jinja.

#include "goss_request.hpp"
#include "goss_tokenizer.hpp"
#include "goss_tools.hpp"

#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

namespace {

int failures = 0;
int checks = 0;

void check(bool ok, const std::string & what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "  [FAIL] %s\n", what.c_str());
        ++failures;
    }
}

nlohmann::json parse_j(const char * s) {
    return nlohmann::json::parse(s, nullptr, true);
}

std::vector<goss::GossToolDef> sample_tools() {
    goss::GossToolsParams tp;
    std::string err;
    const auto body = parse_j(R"({
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file from disk",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "limit": {"type": "integer"},
                            "include_hidden": {"type": "boolean"},
                            "tags": {"type": "array", "items": {"type": "string"}},
                            "opts": {"type": "object"}
                        },
                        "required": ["path"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "run_bash",
                    "description": "Execute a shell command",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "cmd": {"type": "string"},
                            "timeout": {"type": "number"}
                        },
                        "required": ["cmd"]
                    }
                }
            }
        ]
    })");
    check(goss::parse_tools_params(body, tp, err), "sample_tools parses cleanly");
    return tp.tools;
}

int run_render_json_cli() {
    std::string input((std::istreambuf_iterator<char>(std::cin)),
                      std::istreambuf_iterator<char>());
    const auto req = nlohmann::json::parse(input);
    goss::GossToolsParams tp;
    std::string err;
    if (!goss::parse_tools_params(req, tp, err)) {
        std::fprintf(stderr, "parse_tools_params error: %s\n", err.c_str());
        return 2;
    }
    goss::GossThinkingParams think;
    if (!goss::parse_thinking_params(req, goss::GossReasoningEffort::Xhigh, 8192, think, err)) {
        std::fprintf(stderr, "parse_thinking_params error: %s\n", err.c_str());
        return 2;
    }
    std::vector<goss::GossChatMessage> msgs;
    for (const auto & m : req.at("messages")) {
        goss::GossChatMessage cm;
        cm.role = m.at("role").get<std::string>();
        if (m.contains("content") && m["content"].is_string()) {
            cm.content = m["content"].get<std::string>();
        }
        if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
            cm.reasoning = m["reasoning_content"].get<std::string>();
        }
        if (cm.role == "assistant" && m.contains("tool_calls") && !m["tool_calls"].is_null()) {
            if (!goss::parse_message_tool_calls(m, cm.tool_calls, err)) {
                std::fprintf(stderr, "parse_message_tool_calls error: %s\n", err.c_str());
                return 2;
            }
        }
        msgs.push_back(std::move(cm));
    }
    goss::GossTokenizer tok;
    goss::GossChatTemplateOptions opts;
    opts.add_generation_prompt = req.value("add_generation_prompt", true);
    opts.reasoning_effort = think.effort;
    opts.tools = std::move(tp);
    const std::string rendered = tok.format_chatml(msgs, opts);
    std::fwrite(rendered.data(), 1, rendered.size(), stdout);
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--render-json") {
        return run_render_json_cli();
    }

    // 1. goss_py_tojson matches Python json.dumps(..., sort_keys=True)
    {
        const auto j = parse_j(R"({"b":[1,true,"x"],"a":{"d":null,"c":2}})");
        check(goss::goss_py_tojson(j) == R"({"a": {"c": 2, "d": null}, "b": [1, true, "x"]})",
              "goss_py_tojson matches jinja2 tojson spacing and key order");
    }

    // 2. format_chatml with tools, multi-turn tool_calls, and consecutive tool responses
    {
        goss::GossTokenizer tok;
        goss::GossChatTemplateOptions opts;
        opts.reasoning_effort = goss::GossReasoningEffort::Xhigh;
        opts.tools.tools = sample_tools();
        opts.tools.has_tools = true;

        goss::GossChatMessage m_sys{"system", "Be precise.", "", {}};
        goss::GossChatMessage m_usr{"user", "Inspect a.py and run tests.", "", {}};
        goss::GossChatMessage m_asst{
            "assistant", "", "Let me read a.py and run pytest.",
            {
                {"call_1", "read_file", R"({"limit":50,"path":"a.py"})"},
                {"call_2", "run_bash", R"({"cmd":"pytest -q"})"},
            }
        };
        goss::GossChatMessage m_t1{"tool", "def f(): return 1", "", {}};
        goss::GossChatMessage m_t2{"tool", "1 passed", "", {}};

        const std::string prompt = tok.format_chatml({m_sys, m_usr, m_asst, m_t1, m_t2}, opts);

        check(prompt.find("<|im_start|>system\n" + std::string(goss::kGossXhighInstruction) +
                          "\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n") == 0,
              "system turn opens with xhigh instruction + # Tools block");
        check(prompt.find("</IMPORTANT>\n\nBe precise.<|im_end|>\n") != std::string::npos,
              "system content joins after </IMPORTANT> with blank line");
        check(prompt.find("<|im_start|>assistant\n<think>\nLet me read a.py and run pytest.\n</think>\n\n"
                          "<tool_call>\n<function=read_file>\n<parameter=limit>\n50\n</parameter>\n"
                          "<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>\n"
                          "<tool_call>\n<function=run_bash>\n<parameter=cmd>\npytest -q\n</parameter>\n"
                          "</function>\n</tool_call><|im_end|>\n") != std::string::npos,
              "assistant reasoning + parallel tool_calls render in exact Qwen3.5 XML");
        check(prompt.find("<|im_start|>user\n<tool_response>\ndef f(): return 1\n</tool_response>\n"
                          "<tool_response>\n1 passed\n</tool_response><|im_end|>\n") != std::string::npos,
              "consecutive role=tool messages group inside one user turn");

        // tool_choice == none omits tools block completely
        opts.tools.choice.mode = goss::GossToolChoiceMode::None;
        const std::string no_tools_prompt = tok.format_chatml({m_sys, m_usr}, opts);
        check(no_tools_prompt.find("# Tools") == std::string::npos,
              "tool_choice=none omits # Tools block");

        // tool_choice == Function filters tools to only that function
        opts.tools.choice.mode = goss::GossToolChoiceMode::Function;
        opts.tools.choice.function_name = "run_bash";
        const std::string forced_prompt = tok.format_chatml({m_usr}, opts);
        check(forced_prompt.find("run_bash") != std::string::npos &&
              forced_prompt.find("read_file") == std::string::npos,
              "tool_choice=function filters rendered tools to the selected function");
    }

    // 3. GossToolCallParser: single call + schema coercion + byte-by-byte streaming
    {
        const auto tools = sample_tools();
        const std::string raw =
            "Checking the file now.\n\n"
            "<tool_call>\n"
            "<function=read_file>\n"
            "<parameter=path>\n"
            "src/main.cpp\n"
            "</parameter>\n"
            "<parameter=limit>\n"
            "120\n"
            "</parameter>\n"
            "<parameter=include_hidden>\n"
            "true\n"
            "</parameter>\n"
            "<parameter=tags>\n"
            "[\"a\", \"b\"]\n"
            "</parameter>\n"
            "<parameter=opts>\n"
            "{\"raw\": 1}\n"
            "</parameter>\n"
            "</function>\n"
            "</tool_call>";

        goss::GossToolCallParser parser;
        parser.reset(true, tools, "call_t1_", true);
        std::string content;
        std::vector<goss::GossToolCall> calls;
        // Push 1 byte at a time to stress tag boundary holdback.
        for (char c : raw) {
            auto p = parser.push(std::string(1, c));
            content += p.content;
            for (auto & tc : p.tool_calls) calls.push_back(std::move(tc));
        }
        {
            auto p = parser.flush();
            content += p.content;
            for (auto & tc : p.tool_calls) calls.push_back(std::move(tc));
        }
        check(content == "Checking the file now.\n\n", "preamble content preserved cleanly");
        check(calls.size() == 1, "single tool call extracted");
        if (calls.size() == 1) {
            check(calls[0].id == "call_t1_0", "tool call id assigned");
            check(calls[0].name == "read_file", "tool call name extracted");
            // Verify parameter emission order is preserved for multi-turn prefix cache reuse.
            check(calls[0].arguments.find("\"path\"") < calls[0].arguments.find("\"limit\""),
                  "parameter order preserved in arguments JSON");
            const auto args = nlohmann::json::parse(calls[0].arguments);
            check(args.at("path").is_string() && args.at("path") == "src/main.cpp", "string param preserved");
            check(args.at("limit").is_number_integer() && args.at("limit") == 120, "integer param coerced");
            check(args.at("include_hidden").is_boolean() && args.at("include_hidden") == true, "bool param coerced");
            check(args.at("tags").is_array() && args.at("tags").size() == 2, "array param coerced");
            check(args.at("opts").is_object() && args.at("opts").at("raw") == 1, "object param coerced");
        }
    }

    // 4. String-schema param holding numeric text must STAY string (no over-coercion)
    {
        const auto tools = sample_tools();
        goss::GossToolCallParser parser;
        parser.reset(true, tools, "call_str_", true);
        const std::string raw =
            "<tool_call>\n<function=read_file>\n<parameter=path>\n12345\n</parameter>\n</function>\n</tool_call>";
        auto p = parser.push(raw);
        auto pf = parser.flush();
        for (auto & tc : pf.tool_calls) p.tool_calls.push_back(std::move(tc));
        check(p.tool_calls.size() == 1, "numeric string tool call extracted");
        if (p.tool_calls.size() == 1) {
            const auto args = nlohmann::json::parse(p.tool_calls[0].arguments);
            check(args.at("path").is_string() && args.at("path") == "12345",
                  "string-typed schema field stays string even when numeric");
        }
    }

    // 5. Parallel tool calls + no spurious inter-call whitespace + parallel=false cap
    {
        const auto tools = sample_tools();
        const std::string raw =
            "<tool_call>\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n</tool_call>\n"
            "<tool_call>\n<function=run_bash>\n<parameter=cmd>\nls -la\n</parameter>\n</function>\n</tool_call>";

        goss::GossToolCallParser p_par;
        p_par.reset(true, tools, "call_p_", true);
        auto r1 = p_par.push(raw);
        auto r2 = p_par.flush();
        r1.content += r2.content;
        for (auto & tc : r2.tool_calls) r1.tool_calls.push_back(std::move(tc));
        check(r1.content.empty(), "no spurious whitespace content between parallel tool calls");
        check(r1.tool_calls.size() == 2 && r1.tool_calls[0].name == "read_file" &&
              r1.tool_calls[1].name == "run_bash", "both parallel tool calls parsed");

        goss::GossToolCallParser p_single;
        p_single.reset(true, tools, "call_s_", false);
        auto s1 = p_single.push(raw);
        auto s2 = p_single.flush();
        for (auto & tc : s2.tool_calls) s1.tool_calls.push_back(std::move(tc));
        check(s1.tool_calls.size() == 1 && s1.tool_calls[0].name == "read_file",
              "parallel_tool_calls=false caps emitted tool calls to 1");
    }

    // 6. Multiline code with literal </parameter> inside value + indentation preserved
    {
        const auto tools = sample_tools();
        const std::string raw =
            "<tool_call>\n<function=run_bash>\n<parameter=cmd>\n"
            "  echo '</parameter>'\n  echo ok\n"
            "</parameter>\n</function>\n</tool_call>";
        goss::GossToolCallParser parser;
        parser.reset(true, tools, "call_ml_", true);
        auto p = parser.push(raw);
        check(p.tool_calls.size() == 1, "multiline param with embedded </parameter> parsed");
        if (p.tool_calls.size() == 1) {
            const auto args = nlohmann::json::parse(p.tool_calls[0].arguments);
            check(args.at("cmd") == "  echo '</parameter>'\n  echo ok",
                  "leading indentation and embedded </parameter> preserved");
        }
    }

    // 7. JSON fallback + malformed fallback (never silently drops text)
    {
        const auto tools = sample_tools();
        goss::GossToolCallParser parser;
        parser.reset(true, tools, "call_fb_", true);
        auto p1 = parser.push(R"(<tool_call>{"name":"run_bash","arguments":{"cmd":"pwd"}}</tool_call>)");
        check(p1.tool_calls.size() == 1 && p1.tool_calls[0].name == "run_bash",
              "JSON fallback inside <tool_call> parsed");

        goss::GossToolCallParser p_bad;
        p_bad.reset(true, tools, "call_bad_", true);
        auto b1 = p_bad.push("<tool_call>not valid xml or json</tool_call>");
        auto b2 = p_bad.flush();
        check(b1.tool_calls.empty() &&
              (b1.content + b2.content) == "<tool_call>not valid xml or json</tool_call>",
              "malformed <tool_call> falls back to raw content without data loss");
    }

    // 8. Round-trip prefix-cache identity: reasoning_content emitted by GossReasoningSplitter
    //    (which carries leading/trailing '\n') must NOT get doubled newlines when re-rendered!
    {
        goss::GossTokenizer tok;
        goss::GossChatTemplateOptions opts;
        opts.reasoning_effort = goss::GossReasoningEffort::Low;
        opts.tools.tools = sample_tools();
        opts.tools.has_tools = true;

        goss::GossChatMessage m_usr{"user", "Check a.py", "", {}};
        goss::GossChatMessage m_asst{"assistant", "", "\nInspecting a.py.\n",
                                     {{"call_1", "read_file", R"({"path":"a.py","limit":10})"}}};
        const std::string rendered = tok.format_chatml({m_usr, m_asst}, opts);
        check(rendered.find("<think>\nInspecting a.py.\n</think>\n\n<tool_call>\n"
                            "<function=read_file>\n<parameter=path>\na.py\n</parameter>\n"
                            "<parameter=limit>\n10\n</parameter>\n</function>\n</tool_call><|im_end|>\n")
                  != std::string::npos,
              "echoed reasoning_content and ordered tool_calls round-trip without doubled newlines");

        // 9. Mixed assistant text (with trailing \n\n left by streaming tool parser) + tool_calls
        //    must match chat_template.jinja (`content|trim` + `\n\n<tool_call>`), never `\n\n\n\n`.
        goss::GossChatMessage m_mixed{"assistant", "Checking docs.\n\n", "",
                                      {{"call_2", "read_file", R"({"path":"b.py"})"}}};
        const std::string r_mixed = tok.format_chatml({m_usr, m_mixed}, opts);
        check(r_mixed.find("Checking docs.\n\n<tool_call>\n") != std::string::npos &&
              r_mixed.find("Checking docs.\n\n\n") == std::string::npos,
              "mixed assistant content ending in \\n\\n + tool_calls does not quadruple newlines");

        goss::GossChatMessage m_ws{"assistant", "\n\n", "",
                                   {{"call_3", "read_file", R"({"path":"c.py"})"}}};
        const std::string r_ws = tok.format_chatml({m_usr, m_ws}, opts);
        check(r_ws.find("<|im_start|>assistant\n<tool_call>\n") != std::string::npos,
              "whitespace-only assistant content + tool_calls emits no leading blank lines");
    }

    // 10. Undeclared / disallowed function rejection across ALL chunk splits
    //     (forced tool_choice={"type":"function","function":{"name":"read_file"}})
    {
        goss::GossToolsParams tp;
        tp.tools = sample_tools();
        tp.has_tools = true;
        tp.choice.mode = goss::GossToolChoiceMode::Function;
        tp.choice.function_name = "read_file";
        const auto allowed = tp.effective_tools();
        check(allowed.size() == 1 && allowed[0].name == "read_file",
              "effective_tools filters to forced function");

        const std::string undeclared_xml =
            "<tool_call><function=list><parameter=path>.</parameter></function></tool_call>";
        int emitted_undeclared = 0;
        int lost_bytes = 0;
        for (size_t split = 0; split <= undeclared_xml.size(); ++split) {
            goss::GossToolCallParser parser;
            parser.reset(true, allowed, "call_u_", true);
            auto p1 = parser.push(undeclared_xml.substr(0, split));
            auto p2 = parser.push(undeclared_xml.substr(split));
            auto pf = parser.flush();
            const size_t n_calls = p1.tool_calls.size() + p2.tool_calls.size() + pf.tool_calls.size();
            if (n_calls > 0) ++emitted_undeclared;
            if ((p1.content + p2.content + pf.content) != undeclared_xml) ++lost_bytes;
        }
        check(emitted_undeclared == 0,
              "undeclared function 'list' rejected on all chunk splits under forced 'read_file'");
        check(lost_bytes == 0,
              "rejected undeclared tool_call falls back verbatim to content on all splits");

        // Also test JSON fallback rejects undeclared function
        goss::GossToolCallParser p_json;
        p_json.reset(true, allowed, "call_uj_", true);
        auto pj = p_json.push(R"(<tool_call>{"name":"list","arguments":{"path":"."}}</tool_call>)");
        auto pf = p_json.flush();
        check(pj.tool_calls.empty() && pf.tool_calls.empty(),
              "JSON fallback rejects undeclared function 'list'");

        // Allowed forced function 'read_file' still parses cleanly
        goss::GossToolCallParser p_ok;
        p_ok.reset(true, allowed, "call_ok_", true);
        auto pok = p_ok.push("<tool_call><function=read_file><parameter=path>a.py</parameter></function></tool_call>");
        auto pokf = p_ok.flush();
        for (auto & tc : pokf.tool_calls) pok.tool_calls.push_back(std::move(tc));
        check(pok.tool_calls.size() == 1 && pok.tool_calls[0].name == "read_file",
              "allowed forced function 'read_file' emitted cleanly");
    }

    std::printf("[%s] %d check(s), %d failure(s)\n", failures == 0 ? "PASS" : "FAIL",
                checks, failures);
    return failures == 0 ? 0 : 1;
}
