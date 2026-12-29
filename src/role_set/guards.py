"""Guards that stop a run before it sends a prompt or touches the card.

role-set never plans, launches or shuts down a pod. It takes an endpoint on the
loopback and a model id, and refuses everything else. The heartbeat check reads
the file's modified time and never opens it.
"""

from __future__ import annotations

import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import unquote, urlparse

LOOPBACK = "127.0.0.1"
HEARTBEAT_MAX_AGE_S = 60
CLOUD_MARKERS = ("cloud",)


class GuardError(Exception):
    """A run is refused. Nothing is sent."""


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse all 3xx redirects fail-closed so a local endpoint cannot redirect traffic off loopback."""

    def http_error_302(self, req, fp, code, msg, headers):
        if fp is not None:
            fp.close()
        err = urllib.error.HTTPError(
            req.full_url,
            code,
            f"REFUSED: HTTP {code} redirect blocked on loopback transport",
            headers,
            None,
        )
        err.close()
        raise err

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def loopback_opener() -> urllib.request.OpenerDirector:
    """An HTTP opener that bypasses all environment proxies and blocks all 3xx redirects."""

    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirectHandler())


def loopback_open(req_or_url: str | urllib.request.Request, *, timeout: float):
    """Open a validated loopback HTTP URL without environment proxies or redirects."""

    url = req_or_url.full_url if isinstance(req_or_url, urllib.request.Request) else req_or_url
    require_local_endpoint(url)
    return loopback_opener().open(req_or_url, timeout=timeout)


def _has_control_or_space(text: str) -> bool:
    return any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in text)


def require_local_endpoint(url: str) -> str:
    """Only http://127.0.0.1:<port>/... is accepted: a local llama-server, or one behind offrig's or Colab's tunnel."""

    if not isinstance(url, str) or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
        raise GuardError(f"REFUSED: invalid endpoint URL {url!r}")
    raw = url.strip(" ")
    if not raw or " " in raw or "\\" in raw:
        raise GuardError(f"REFUSED: invalid endpoint URL {url!r}")
    try:
        parsed = urlparse(raw)
        port = parsed.port
    except ValueError as e:
        raise GuardError(f"REFUSED: invalid endpoint URL {url!r}: {e}") from e
    if parsed.scheme != "http":
        raise GuardError(f"REFUSED: endpoint must be plain http on the loopback, got {url!r}")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise GuardError(f"REFUSED: endpoint URL must not contain userinfo, got {url!r}")
    if parsed.hostname != LOOPBACK:
        raise GuardError(f"REFUSED: endpoint host must be {LOOPBACK}, got {parsed.hostname!r}")
    if port is None or not (1 <= port <= 65535):
        raise GuardError("REFUSED: endpoint needs an explicit port 1-65535 (the lane's tunnel port)")
    if parsed.netloc != f"{LOOPBACK}:{port}":
        raise GuardError(f"REFUSED: invalid loopback authority {parsed.netloc!r}")
    if parsed.params or parsed.query or parsed.fragment:
        raise GuardError(f"REFUSED: endpoint URL must not contain params, query or fragment, got {url!r}")
    decoded_path = unquote(parsed.path)
    if _has_control_or_space(decoded_path) or "\\" in decoded_path:
        raise GuardError(f"REFUSED: invalid endpoint path in {url!r}")
    if ".." in parsed.path.split("/") or ".." in decoded_path.split("/"):
        raise GuardError(f"REFUSED: endpoint path must not traverse directories, got {url!r}")
    return raw


def require_model_allowed(model: str, allowed: list[str]) -> str:
    """The writer must be on the licence-checked list, and never a cloud tag."""

    name = model.strip() if isinstance(model, str) else ""
    if not name:
        raise GuardError("REFUSED: a model id is required")
    lowered = name.lower()
    for marker in CLOUD_MARKERS:
        if marker in lowered:
            raise GuardError(f"REFUSED: cloud model tags are never used ({name})")
    if name not in allowed:
        raise GuardError(f"REFUSED: {name} is not on the licence-checked writer list")
    return name


def require_grant(grant: str | None, *, uses_card: bool) -> str | None:
    """The critic on the 5090 runs only inside a Publisher grant."""

    if not uses_card:
        return grant.strip() if isinstance(grant, str) and grant.strip() else None
    if not isinstance(grant, str) or not grant.strip():
        raise GuardError("REFUSED: a 5090 step requires --grant")
    return grant.strip()


def heartbeat_age_s(path: Path, now: float) -> float:
    """Age of the watchdog heartbeat from its modified time. The file is not opened."""

    try:
        modified = path.stat().st_mtime
    except OSError:
        return float("inf")
    return now - modified


def require_heartbeat(path: Path, now: float, *, max_age_s: float = HEARTBEAT_MAX_AGE_S) -> float:
    age = heartbeat_age_s(path, now)
    if age > max_age_s:
        shown = "missing" if age == float("inf") else f"{age:.0f}s"
        raise GuardError(f"REFUSED: watchdog heartbeat is {shown} old")
    return age
