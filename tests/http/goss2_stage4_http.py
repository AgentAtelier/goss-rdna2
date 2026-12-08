#!/usr/bin/env python3
"""Exercise the Stage 4 server against the loaded NL4 target."""

import argparse
import json
import socket
import time
import urllib.error
import urllib.request
from urllib.parse import urlsplit


TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a path and return its contents.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
    },
}


def request(base, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=180)


def response(base, path, body=None):
    with request(base, path, body) as handle:
        return json.load(handle)


def events(base, body):
    with request(base, "/v1/chat/completions", body) as handle:
        assert handle.headers.get_content_type() == "text/event-stream"
        for line in handle:
            if line.startswith(b"data: "):
                data = line[6:].strip()
                if data == b"[DONE]":
                    return
                yield json.loads(data)
    raise AssertionError("stream did not terminate with [DONE]")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("--ctx", default=163840, type=int)
    parser.add_argument("--short", action="store_true", help="Only test completion at the one-page context limit")
    parser.add_argument("--expect-draft", action="store_true", help="Expect speculative drafting enabled in /health")
    args = parser.parse_args()
    url = args.base.rstrip("/")
    health = response(url, "/health")
    assert health["status"] == "ok" and health["ctx"] == args.ctx and health["draft"] is args.expect_draft, health
    assert response(url, "/v1/models")["data"][0]["id"] == health["model"]
    slots = response(url, "/slots")
    assert isinstance(slots, list) and len(slots) == 1 and slots[0]["id"] == 0 and slots[0]["is_processing"] is False, slots
    try:
        response(url, "/v1/chat/completions", {"n": 2, "messages": [{"role": "user", "content": "hello"}]})
    except urllib.error.HTTPError as error:
        assert error.code == 400
        assert json.load(error)["error"]["type"] == "unsupported_parameter"
    else:
        raise AssertionError("unsupported n=2 request was accepted")

    plain_body = {"prompt": "The capital of Luxembourg is", "temperature": 0, "max_tokens": 8}
    plain = response(url, "/v1/completions", plain_body)
    assert plain["choices"][0]["text"] and plain["usage"]["completion_tokens"] > 0
    if args.short:
        again = response(url, "/v1/completions", plain_body)
        assert again["choices"][0]["text"] == plain["choices"][0]["text"]
        print("One-page context decode and cold replay PASS.")
        return

    tool_body = {
        "messages": [{"role": "user", "content": "Use read_file to read README.md. Call it now with path README.md."}],
        "tools": [TOOL],
        "tool_choice": {"type": "function", "function": {"name": "read_file"}},
        "temperature": 0,
        "reasoning_effort": "none",
        "max_tokens": 128,
    }
    reply = response(url, "/v1/chat/completions", tool_body)
    choice = reply["choices"][0]
    assert choice["finish_reason"] == "tool_calls", reply
    call = choice["message"]["tool_calls"][0]
    assert call["function"]["name"] == "read_file", reply
    assert json.loads(call["function"]["arguments"])["path"] == "README.md", reply

    stream = list(events(url, dict(tool_body, stream=True, stream_options={"include_usage": True})))
    assert stream[0]["choices"][0]["delta"]["role"] == "assistant"
    assert stream[-2]["choices"][0]["finish_reason"] == "tool_calls", stream[-2]
    assert stream[-1]["choices"] == []
    n_prompt = reply["usage"]["prompt_tokens"]
    expected_cached = n_prompt - n_prompt % 64
    assert expected_cached > 0
    assert stream[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == expected_cached
    chunks = [call for packet in stream for choice in packet["choices"]
              for call in choice["delta"].get("tool_calls", [])]
    assert len({part["index"] for part in chunks}) == 1
    assert "".join(part["function"].get("name", "") for part in chunks) == "read_file"
    assert json.loads("".join(part["function"].get("arguments", "") for part in chunks))["path"] == "README.md"

    continued = dict(tool_body, tool_choice="none")
    continued["messages"] = tool_body["messages"] + [
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": "SECRET_MARKER_521"},
        {"role": "user", "content": "Now repeat exactly the file contents."},
    ]
    reply = response(url, "/v1/chat/completions", continued)
    assert "SECRET_MARKER_521" in reply["choices"][0]["message"]["content"], reply

    # Abort a buffered request while prefill is running. A new short turn must
    # get its original output without waiting for the full abandoned prompt.
    address = urlsplit(url)
    abandoned = json.dumps(dict(plain_body, prompt=" cobalt" * 6000)).encode()
    header = ("POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
              f"Content-Length: {len(abandoned)}\r\n\r\n").encode()
    with socket.create_connection((address.hostname, address.port), timeout=3) as conn:
        conn.sendall(header + abandoned)
        time.sleep(0.5)
        conn.shutdown(socket.SHUT_RDWR)
    start = time.monotonic()
    recovered = response(url, "/v1/completions", plain_body)
    recovery_s = time.monotonic() - start
    assert recovered["choices"][0]["text"] == plain["choices"][0]["text"]
    assert recovery_s < 5, f"abandoned prefill blocked the next request for {recovery_s:.2f}s"
    print(f"Buffered prefill cancellation and clean recovery PASS ({recovery_s:.2f}s).")
    print("Stage 4 HTTP contract PASS: health/models, JSON errors, completions, tools in JSON/SSE, prompt replay, tool history.")


if __name__ == "__main__":
    main()
