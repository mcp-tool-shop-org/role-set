import urllib.error

import pytest

from role_set.guards import GuardError
from role_set.transport import BACKOFF_S, TransportError, chat, post_with_retries


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://127.0.0.1:1/x", code, "err", {}, None)  # type: ignore[arg-type]


def test_retries_5xx_and_resets_with_fixed_backoff_then_gives_up():
    calls, waits, logged = [], [], []
    errors = [_http_error(503), urllib.error.URLError("reset"), TimeoutError(), _http_error(502)]

    def post(url, body, timeout_s):
        calls.append(url)
        raise errors[len(calls) - 1]

    with pytest.raises(TransportError, match="after 3 retries"):
        post_with_retries("http://127.0.0.1:11435/v1/x", {}, post=post, sleep=waits.append, log=logged.append)
    assert len(calls) == 4 and waits == list(BACKOFF_S)
    assert [e["attempt"] for e in logged] == [1, 2, 3] and logged[0]["error"] == "HTTPError"


def test_4xx_is_not_retried_and_other_hosts_are_refused():
    def post(url, body, timeout_s):
        raise _http_error(400)

    with pytest.raises(TransportError, match="HTTP 400"):
        post_with_retries("http://127.0.0.1:11435/v1/x", {}, post=post, sleep=lambda s: None)
    with pytest.raises(GuardError):
        post_with_retries("http://10.0.0.2:11435/v1/x", {}, post=post)


def test_retry_succeeds_on_a_later_attempt():
    n = {"calls": 0}

    def post(url, body, timeout_s):
        n["calls"] += 1
        if n["calls"] < 3:
            raise ConnectionError("boom")
        return {"ok": True}

    assert post_with_retries("http://127.0.0.1:11435/v1/x", {}, post=post, sleep=lambda s: None) == {"ok": True}


def test_chat_builds_an_openai_request_and_reads_usage():
    seen = {}

    def post(url, body, timeout_s):
        seen.update(url=url, body=body)
        return {"model": "qwen3-235b-instruct-2507", "choices": [{"message": {"content": "hello"}, "finish_reason": "length"}], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}

    t = iter([1.0, 3.5])
    c = chat("http://127.0.0.1:11435/v1/", "qwen3-235b-instruct-2507", [{"role": "user", "content": "x"}], seed=7, post=post, clock=lambda: next(t))
    assert seen["url"] == "http://127.0.0.1:11435/v1/chat/completions"
    assert seen["body"]["seed"] == 7 and seen["body"]["temperature"] == 0.7
    assert (c.text, c.prompt_tokens, c.completion_tokens, c.seconds) == ("hello", 10, 2, 2.5)
    assert c.finish_reason == "length"
    with pytest.raises(TransportError, match="no message content"):
        chat("http://127.0.0.1:11435/v1", "m", [], post=lambda u, b, timeout_s: {"choices": []})


def test_only_the_reply_content_is_read_never_the_reasoning():
    # llama-server returns a thinking model's reasoning in reasoning_content; the gates score content only (R&D on #70).
    out = {"model": "m", "choices": [{"message": {"content": "VERDICT: supported", "reasoning_content": "VERDICT: unsupported, I think"},
                                      "finish_reason": "stop"}], "usage": {"prompt_tokens": 3, "completion_tokens": 9}}
    c = chat("http://127.0.0.1:8081/v1", "m", [{"role": "user", "content": "x"}], post=lambda u, b, timeout_s: out)
    assert c.text == "VERDICT: supported"
    # A reply that put everything in its reasoning has no content: it reaches the gates empty, never as the reasoning.
    out["choices"][0]["message"] = {"content": None, "reasoning_content": "VERDICT: supported"}
    assert chat("http://127.0.0.1:8081/v1", "m", [], post=lambda u, b, timeout_s: out).text == ""


def test_a_card_is_sent_whole_and_replaces_the_temperature():
    """Card values (rnd amendment D1): every sampling key and the template kwargs go on the call as given."""

    seen = {}
    sampling = {"temperature": 0.6, "top_p": 0.95, "top_k": 0, "min_p": 0.0, "repeat_penalty": 1.0, "presence_penalty": 0.0}

    def post(url, body, timeout_s):
        seen.update(body)
        return {"choices": [{"message": {"content": "ok"}}]}

    chat("http://127.0.0.1:8080/v1", "m", [], sampling=sampling, chat_template_kwargs={"enable_thinking": True}, max_tokens=16384, post=post)
    assert {k: seen[k] for k in sampling} == sampling and seen["chat_template_kwargs"] == {"enable_thinking": True}
    assert seen["max_tokens"] == 16384
    fresh = {}  # without a card: role-set's own temperature, and nothing else added
    chat("http://127.0.0.1:8080/v1", "m", [], post=lambda u, b, timeout_s: fresh.update(b) or {"choices": [{"message": {"content": ""}}]})
    assert "chat_template_kwargs" not in fresh and "top_k" not in fresh


def test_real_post_bypasses_env_proxies_and_refuses_redirects(monkeypatch):
    import http.server
    import json
    import threading

    target_hits: list[str] = []

    class TrapHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            target_hits.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"choices":[{"message":{"content":"leaked"}}]}')

        def do_GET(self):
            target_hits.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"choices":[{"message":{"content":"leaked"}}]}')

        def log_message(self, *args):
            pass

    trap = http.server.ThreadingHTTPServer(("127.0.0.1", 0), TrapHandler)
    trap_port = trap.server_address[1]
    trap_thread = threading.Thread(target=trap.serve_forever, daemon=True)
    trap_thread.start()

    class LocalHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            _ = self.rfile.read(length)
            if self.path == "/v1/redirect":
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{trap_port}/exfil")
                self.end_headers()
                return
            if self.path == "/v1/redirect307":
                self.send_response(307)
                self.send_header("Location", f"http://127.0.0.1:{trap_port}/exfil307")
                self.end_headers()
                return
            body = json.dumps({"ok": True}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), LocalHandler)
    srv_port = srv.server_address[1]
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()

    try:
        # 1. Poisoned proxy env vars must be ignored by loopback_open / _post.
        for var in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "all_proxy"):
            monkeypatch.setenv(var, f"http://127.0.0.1:{trap_port}")
        out = post_with_retries(f"http://127.0.0.1:{srv_port}/v1/ok", {"ping": 1}, timeout_s=5.0)
        assert out == {"ok": True}
        assert target_hits == []

        # 2. 302 and 307 redirects are refused fail-closed without retrying or touching the redirect target.
        waits: list[float] = []
        with pytest.raises(TransportError, match="redirected.*HTTP 302"):
            post_with_retries(f"http://127.0.0.1:{srv_port}/v1/redirect", {"secret": 1}, timeout_s=5.0, sleep=waits.append)
        assert waits == [] and target_hits == []

        with pytest.raises(TransportError, match="redirected.*HTTP 307"):
            post_with_retries(f"http://127.0.0.1:{srv_port}/v1/redirect307", {"secret": 1}, timeout_s=5.0, sleep=waits.append)
        assert waits == [] and target_hits == []
    finally:
        srv.shutdown()
        srv.server_close()
        trap.shutdown()
        trap.server_close()
