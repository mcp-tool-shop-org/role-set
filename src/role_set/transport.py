"""The only way out of this machine: an OpenAI-compatible chat endpoint on the loopback.

The writer and the critic are each a llama-server on 127.0.0.1 with an explicit
port: local, or behind offrig's or Colab's tunnel. Both are reached through this
module, which refuses any other host before a byte is sent. Only the reply's
`content` is read; a thinking model's `reasoning_content` never reaches a gate. Transport errors are
retried three times with 2 s, 8 s and 32 s waits, as the design's table says;
anything else is raised to the runner, which stops.
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from role_set.guards import loopback_open, require_local_endpoint

BACKOFF_S = (2.0, 8.0, 32.0)
# A 16,384-token thinking reply at about 20-33 tokens a second takes up to about 820 s; the wait must outlast it, so a long
# reply ends as a truncation, not a transport failure (R&D, 2026-10-17).
DEFAULT_TIMEOUT_S = 1800.0


class TransportError(RuntimeError):
    """The endpoint failed after the retries. The runner records it and stops the slot."""


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int | None
    completion_tokens: int | None
    model: str
    seconds: float
    # "length" when the reply hit max_tokens: the runner then reads a parse failure as a truncated draft, not a
    # broken endpoint (pilot 2's five parse failures were kind B drafts cut off at the cap).
    finish_reason: str | None = None
    thinking_tokens: int | None = None
    messages_sha256: str | None = None


def _post(url: str, body: dict, timeout_s: float) -> dict:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with loopback_open(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_with_retries(url: str, body: dict, *, timeout_s: float = DEFAULT_TIMEOUT_S, sleep=time.sleep, post=_post, log=None) -> dict:
    """POST, retrying a 5xx, a reset or a timeout three times with fixed backoff. A 3xx or 4xx is not retried."""

    require_local_endpoint(url)
    last: Exception | None = None
    for attempt in range(len(BACKOFF_S) + 1):
        try:
            return post(url, body, timeout_s)
        except urllib.error.HTTPError as e:
            code = e.code
            e.close()
            if 300 <= code < 400:
                raise TransportError(f"endpoint redirected the request (refused): HTTP {code}") from e
            if code < 500:
                raise TransportError(f"endpoint refused the request: HTTP {code}") from e
            last = e
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            last = e
        if attempt < len(BACKOFF_S):
            wait = BACKOFF_S[attempt]
            if log:
                log({"action": "retry_transport", "attempt": attempt + 1, "wait_s": wait, "error": type(last).__name__})
            sleep(wait)
    raise TransportError(f"endpoint failed after {len(BACKOFF_S)} retries: {type(last).__name__}: {last}")


def _extract_thinking_tokens(out: dict) -> int | None:
    usage = out.get("usage") if isinstance(out.get("usage"), dict) else {}
    details = usage.get("completion_tokens_details") if isinstance(usage.get("completion_tokens_details"), dict) else {}
    if details.get("reasoning_tokens") is not None:
        return int(details["reasoning_tokens"])
    if usage.get("reasoning_tokens") is not None:
        return int(usage["reasoning_tokens"])
    if usage.get("thinking_tokens") is not None:
        return int(usage["thinking_tokens"])
    timings = out.get("timings") if isinstance(out.get("timings"), dict) else {}
    if timings.get("reasoning_n") is not None:
        return int(timings["reasoning_n"])
    if out.get("thinking_tokens") is not None:
        return int(out["thinking_tokens"])
    return None


def chat(
    endpoint: str,
    model: str,
    messages: list[dict],
    *,
    temperature: float = 0.7,
    seed: int | None = None,
    max_tokens: int = 3500,
    sampling: dict | None = None,
    chat_template_kwargs: dict | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    post=post_with_retries,
    clock=time.monotonic,
) -> Completion:
    """One chat completion against an OpenAI-compatible /v1 endpoint (llama-server). `sampling`, a card's values,
    replaces `temperature` and is sent whole; `chat_template_kwargs` goes to the server's template."""

    url = require_local_endpoint(endpoint).rstrip("/") + "/chat/completions"
    body: dict = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    if sampling:
        body.update(sampling)
    if chat_template_kwargs:
        body["chat_template_kwargs"] = dict(chat_template_kwargs)
    if seed is not None:
        body["seed"] = seed
    t0 = clock()
    out = post(url, body, timeout_s=timeout_s)
    try:
        text = out["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise TransportError("endpoint returned no message content") from e
    usage = out.get("usage") or {}
    msg_blob = json.dumps(messages, sort_keys=True, ensure_ascii=False, default=str)
    msg_sha = hashlib.sha256(msg_blob.encode("utf-8")).hexdigest()
    return Completion(
        text=text or "",
        prompt_tokens=usage.get("prompt_tokens"),
        completion_tokens=usage.get("completion_tokens"),
        model=str(out.get("model") or model),
        seconds=clock() - t0,
        finish_reason=(out.get("choices") or [{}])[0].get("finish_reason"),
        thinking_tokens=_extract_thinking_tokens(out),
        messages_sha256=msg_sha,
    )
