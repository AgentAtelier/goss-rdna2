#!/usr/bin/env python3
"""Branch 5 HTTP contract tests: three-tier OpenAI API, <think>/max_tokens guards, and GossSampler fast-path."""

import argparse
import json
import urllib.error
import urllib.request


def post_raw(base, path, raw_bytes):
    req = urllib.request.Request(
        base + path,
        data=raw_bytes,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return urllib.request.urlopen(req, timeout=180)


def request_json(base, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        base + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if body is None else "POST",
    )
    with urllib.request.urlopen(req, timeout=180) as handle:
        headers = {k.lower(): v for k, v in handle.headers.items()}
        return handle.status, headers, json.load(handle)


def assert_400(base, path, body, label, expected_type=None):
    data = body if isinstance(body, (bytes, bytearray)) else json.dumps(body).encode()
    try:
        with post_raw(base, path, data) as handle:
            raise AssertionError(f"[{label}] expected 400, got {handle.status}")
    except urllib.error.HTTPError as err:
        assert err.code == 400, f"[{label}] expected 400, got {err.code}"
        payload = json.load(err)
        if expected_type is not None:
            got_type = payload.get("error", {}).get("type")
            assert got_type == expected_type, f"[{label}] expected error.type={expected_type}, got {got_type}"


def stream_events(base, path, body):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    events = []
    with urllib.request.urlopen(req, timeout=180) as handle:
        headers = {k.lower(): v for k, v in handle.headers.items()}
        assert handle.headers.get_content_type() == "text/event-stream"
        for line in handle:
            if line.startswith(b"data: "):
                data = line[6:].strip()
                if data == b"[DONE]":
                    return headers, events
                events.append(json.loads(data))
    raise AssertionError("SSE stream terminated without [DONE]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="Base URL, e.g. http://127.0.0.1:18085")
    parser.add_argument("--ctx", type=int, default=163840)
    args = parser.parse_args()
    url = args.base.rstrip("/")

    # 1. /health, /v1/models, /slots observability
    st, _, health = request_json(url, "/health")
    assert st == 200 and health["status"] == "ok", health
    for key in (
        "ub", "prefill_a4", "prefill_pv", "prefill_flush",
        "gpu_topk", "gpu_prefill_topk", "spec_mode", "max_draft",
        "reasoning_format", "default_reasoning_effort",
        "default_thinking_budget", "default_max_tokens",
    ):
        assert key in health, f"missing /health field '{key}': {health}"
    assert health["ctx"] == args.ctx, health
    assert health["reasoning_format"] in ("split", "raw"), health

    _, _, models = request_json(url, "/v1/models")
    assert models["data"][0]["id"] == health["model"], models
    _, _, slots = request_json(url, "/slots")
    assert len(slots) == 1 and slots[0]["id"] == 0 and slots[0]["is_processing"] is False, slots
    print("[PASS] 1. /health, /v1/models, /slots schema & Branch 5 fields")

    # 2. Tier 1: HTTP 400 rejections
    base_chat = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}
    tier1_cases = [
        ("n=2", dict(base_chat, n=2), "unsupported_parameter"),
        ("best_of=2", dict(base_chat, best_of=2), "unsupported_parameter"),
        ("logprobs=true", dict(base_chat, logprobs=True), "unsupported_parameter"),
        ("top_logprobs=1", dict(base_chat, top_logprobs=1), "unsupported_parameter"),
        ("echo=true", dict(base_chat, echo=True), "unsupported_parameter"),
        ("logit_bias", dict(base_chat, logit_bias={"1": 1}), "unsupported_parameter"),
        ("grammar", dict(base_chat, grammar="root ::= 'a'"), "unsupported_parameter"),
        ("guided_json", dict(base_chat, guided_json={"type": "object"}), "unsupported_parameter"),
        ("stop_token_ids", dict(base_chat, stop_token_ids=[1]), "unsupported_parameter"),
        ("ignore_eos", dict(base_chat, ignore_eos=True), "unsupported_parameter"),
        ("min_tokens=1", dict(base_chat, min_tokens=1), "unsupported_parameter"),
        ("suffix", dict(base_chat, suffix="end"), "unsupported_parameter"),
        ("response_format yaml", dict(base_chat, response_format={"type": "yaml"}), "unsupported_parameter"),
        ("unknown reasoning_effort", dict(base_chat, reasoning_effort="minimal"), None),
        (
            "conflicting enable_thinking+effort",
            dict(base_chat, chat_template_kwargs={"enable_thinking": False}, reasoning_effort="xhigh"),
            None,
        ),
        (
            "conflicting max_tokens",
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "max_completion_tokens": 9},
            None,
        ),
        ("max_tokens > ctx", dict(base_chat, max_tokens=args.ctx + 1), None),
        ("thinking_budget > ctx", dict(base_chat, thinking_budget=args.ctx + 1), None),
        ("role function", {"messages": [{"role": "function", "content": "x"}], "max_tokens": 8}, None),
    ]
    for label, payload, err_type in tier1_cases:
        assert_400(url, "/v1/chat/completions", payload, label, err_type)
    assert_400(url, "/v1/chat/completions", b"{invalid json", "invalid JSON")

    for field, val in (
        ("thinking_budget", 16),
        ("max_thinking_tokens", 16),
        ("reasoning_effort", "none"),
        ("tools", []),
    ):
        assert_400(
            url,
            "/v1/completions",
            {"prompt": "hello", "max_tokens": 8, field: val},
            f"/v1/completions rejects {field}",
            "unsupported_parameter",
        )
    print(f"[PASS] 2. Tier 1 HTTP 400 rejections ({len(tier1_cases) + 5} checks)")

    # 3. Tier 2: Clean accept (no X-Goss-Ignored-Params) + GossSampler Q-5 & pure top-p determinism/speed
    _, hdr_none, r_none = request_json(
        url,
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": "Reply with OK only."}],
            "reasoning_effort": "none",
            "temperature": 0,
            "max_tokens": 16,
        },
    )
    assert "x-goss-ignored-params" not in hdr_none, hdr_none
    assert r_none["timings"]["thinking_tokens"] == 0, r_none

    _, hdr_et, _ = request_json(
        url,
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": "Reply with OK only."}],
            "chat_template_kwargs": {"enable_thinking": False},
            "temperature": 0,
            "max_tokens": 16,
        },
    )
    assert "x-goss-ignored-params" not in hdr_et, hdr_et

    q5_body = {
        "messages": [{"role": "user", "content": "Count from 1 to 10."}],
        "reasoning_effort": "none",
        "temperature": 1.0,
        "top_k": 20,
        "min_p": 0.0,
        "top_p": 0.95,
        "presence_penalty": 1.5,
        "seed": 42,
        "max_tokens": 32,
    }
    _, _, q5_a = request_json(url, "/v1/chat/completions", q5_body)
    _, _, q5_b = request_json(url, "/v1/chat/completions", q5_body)
    assert q5_a["choices"][0]["message"]["content"] == q5_b["choices"][0]["message"]["content"], (q5_a, q5_b)

    pure_topp_body = {
        "messages": [{"role": "user", "content": "List five European cities."}],
        "reasoning_effort": "none",
        "temperature": 1.0,
        "top_k": 0,
        "min_p": 0.0,
        "top_p": 0.95,
        "seed": 42,
        "max_tokens": 32,
    }
    _, _, tp_a = request_json(url, "/v1/chat/completions", pure_topp_body)
    _, _, tp_b = request_json(url, "/v1/chat/completions", pure_topp_body)
    assert tp_a["choices"][0]["message"]["content"] == tp_b["choices"][0]["message"]["content"], (tp_a, tp_b)
    assert tp_b["timings"]["predicted_per_second"] > 15.0, tp_b["timings"]
    print(
        f"[PASS] 3. Tier 2 clean accept + stochastic Q-5 ({q5_b['timings']['predicted_per_second']:.1f} tok/s) "
        f"& pure top-p ({tp_b['timings']['predicted_per_second']:.1f} tok/s) parity"
    )

    # 4. Tier 3: Warn-and-accept (X-Goss-Ignored-Params on JSON and SSE)
    tier3_fields = {
        "user": "u1",
        "metadata": {"k": 1},
        "store": True,
        "service_tier": "auto",
        "verbosity": "low",
        "response_format": {"type": "json_object"},
    }
    tier3_body = dict(
        {"messages": [{"role": "user", "content": "Return {\"ok\":true}"}],
         "reasoning_effort": "none", "temperature": 0, "max_tokens": 16},
        **tier3_fields,
    )
    _, hdr_t3_json, _ = request_json(url, "/v1/chat/completions", tier3_body)
    ignored_j = hdr_t3_json.get("x-goss-ignored-params", "")
    for k in tier3_fields:
        assert k in ignored_j, f"missing '{k}' in JSON X-Goss-Ignored-Params: '{ignored_j}'"

    hdr_t3_sse, ev_t3 = stream_events(url, "/v1/chat/completions", dict(tier3_body, stream=True))
    ignored_s = hdr_t3_sse.get("x-goss-ignored-params", "")
    for k in tier3_fields:
        assert k in ignored_s, f"missing '{k}' in SSE X-Goss-Ignored-Params: '{ignored_s}'"
    assert len(ev_t3) >= 2
    print(f"[PASS] 4. Tier 3 warn-and-accept header verified on JSON & SSE ({ignored_j})")

    # 5. <think> and max_tokens guards
    # 5a. max_tokens = 0
    _, _, r_zero = request_json(
        url,
        "/v1/chat/completions",
        {"messages": [{"role": "user", "content": "hello"}], "temperature": 0, "max_tokens": 0},
    )
    assert r_zero["usage"]["completion_tokens"] == 0, r_zero
    assert r_zero["choices"][0]["finish_reason"] == "length", r_zero
    assert r_zero["timings"]["thinking_budget_hit"] is False, r_zero

    # 5b. thinking_budget=16, max_tokens=64, xhigh -> buffered JSON
    budget_body = {
        "messages": [{
            "role": "user",
            "content": "Carefully factor 391 into primes and verify each division step by step.",
        }],
        "reasoning_effort": "xhigh",
        "thinking_budget": 16,
        "temperature": 0,
        "max_tokens": 64,
    }
    _, _, r_bud = request_json(url, "/v1/chat/completions", budget_body)
    msg_b = r_bud["choices"][0]["message"]
    assert r_bud["timings"]["thinking_budget_hit"] is True, r_bud["timings"]
    assert 1 <= r_bud["timings"]["thinking_tokens"] <= 16, r_bud["timings"]
    assert msg_b["reasoning_content"] and msg_b["content"], msg_b
    assert "</think>" not in msg_b["reasoning_content"] and "</think>" not in msg_b["content"], msg_b

    # 5c. thinking_budget=16, max_tokens=64, xhigh -> SSE streaming
    _, ev_bud = stream_events(
        url,
        "/v1/chat/completions",
        dict(budget_body, stream=True, stream_options={"include_usage": True}),
    )
    sse_r = "".join(
        c["delta"].get("reasoning_content", "")
        for pkt in ev_bud for c in pkt.get("choices", [])
    )
    sse_c = "".join(
        c["delta"].get("content", "")
        for pkt in ev_bud for c in pkt.get("choices", [])
    )
    assert sse_r and sse_c, (sse_r, sse_c)
    assert "</think>" not in sse_r and "</think>" not in sse_c, (sse_r, sse_c)
    assert ev_bud[-1]["timings"]["thinking_budget_hit"] is True, ev_bud[-1]

    # 5d. Tight cap: thinking_budget=16, max_tokens=16 -> truncated CoT in reasoning_content, content == ""
    # Followed by a clean completion turn to verify zero stale-logits corruption.
    _, _, r_tight = request_json(
        url,
        "/v1/chat/completions",
        dict(budget_body, max_tokens=16),
    )
    msg_t = r_tight["choices"][0]["message"]
    assert r_tight["choices"][0]["finish_reason"] == "length", r_tight
    assert msg_t["reasoning_content"] and msg_t["content"] == "", msg_t

    _, _, r_rec = request_json(
        url,
        "/v1/completions",
        {"prompt": "The capital of Luxembourg is", "temperature": 0, "max_tokens": 24},
    )
    assert r_rec["choices"][0]["text"], r_rec
    assert r_rec["timings"]["thinking_tokens"] == 0, r_rec["timings"]
    assert r_rec["timings"]["thinking_budget_hit"] is False, r_rec["timings"]
    assert "</think>" not in r_rec["choices"][0]["text"], r_rec
    print("[PASS] 5. <think> / max_tokens / /v1/completions isolation & tight-cap recovery")
    print("ALL Branch 5 HTTP API contract checks PASS.")


if __name__ == "__main__":
    main()
