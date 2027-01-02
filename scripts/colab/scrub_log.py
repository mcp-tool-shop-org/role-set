"""Scrub OAuth, proxy, Bearer, JWT, Hugging Face, and GitHub tokens from Colab logs and downloaded text files.

Shared by `scripts/colab/smoke_window.sh` as a post-download Python scrub pass so tokens that arrive inside
downloaded files (`job.log`, `pin-result.json`, `generations.jsonl`, copyback journals) are redacted with the
same rules as the shell stream scrubber and `reasoning-dataset-lab`'s scrubber.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

PROXY_TOKEN_RE = re.compile(
    r'((?:x-)?colab-runtime-proxy-token"?\s*[:=]\s*"?)(?!\[REDACTED\])[^\s"\'&;,)\]}]+',
    re.IGNORECASE,
)
BEARER_TOKEN_RE = re.compile(
    r"([Bb]earer\s+)(?!\[REDACTED\])[A-Za-z0-9._~+/=-]+",
)
OAUTH_YA29_RE = re.compile(r"\bya29\.[A-Za-z0-9._-]+")
OAUTH_REFRESH_RE = re.compile(r"\b1//[A-Za-z0-9._-]+")
OAUTH_KV_RE = re.compile(
    r'("?(?:access_token|refresh_token|id_token|client_secret|oauth_token)"?\s*[:=]\s*"?)(?!\[REDACTED\])[^\s"\'&;,)\]}]+',
    re.IGNORECASE,
)
JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{5,}\b")
HF_TOKEN_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_])|(?<=%[0-9A-Fa-f]{2}))hf(?:_|%5[Ff])"
    r"(?!\[REDACTED\]|(?:home|cache|low|match|deactivate_async_load|xet|hub|transfer|calls|download)(?![A-Za-z0-9]))"
    r"[A-Za-z0-9]+(?![A-Za-z0-9])",
)
HF_ENV_RE = re.compile(
    r"\b(HF_TOKEN(?:_[A-Za-z0-9_]+)?|HUGGING_FACE_HUB_TOKEN)=(?!\[REDACTED\])[^\s\"';]+",
)
GITHUB_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(gh[pousr]_|github_pat_)(?!\[REDACTED\])[A-Za-z0-9_]{16,}",
)
GITHUB_ENV_RE = re.compile(
    r"\b((?:GITHUB|GH)_TOKEN|GH_ENTERPRISE_TOKEN|GITHUB_PAT)=(?!\[REDACTED\])[^\s\"';]+",
)

TEXT_SUFFIXES = frozenset({".log", ".txt", ".json", ".jsonl", ".out", ".err"})


def scrub_log_text(text: str) -> str:
    """Scrub proxy tokens, Bearer/OAuth tokens, JWTs, HF tokens, and GitHub tokens from log text."""

    out = PROXY_TOKEN_RE.sub(r"\1[REDACTED]", text)
    out = OAUTH_KV_RE.sub(r"\1[REDACTED]", out)
    out = BEARER_TOKEN_RE.sub(r"\1[REDACTED]", out)
    out = OAUTH_YA29_RE.sub("[REDACTED_OAUTH_TOKEN]", out)
    out = OAUTH_REFRESH_RE.sub("[REDACTED_OAUTH_TOKEN]", out)
    out = JWT_RE.sub("[REDACTED_JWT]", out)
    out = HF_TOKEN_RE.sub("hf_[REDACTED]", out)
    out = HF_ENV_RE.sub(r"\1=[REDACTED]", out)
    out = GITHUB_TOKEN_RE.sub(r"\1[REDACTED]", out)
    out = GITHUB_ENV_RE.sub(r"\1=[REDACTED]", out)
    return out


def scrub_log_file_in_place(path: Path) -> bool:
    """Scrub all token patterns in an existing UTF-8 text/log file. Returns True if modified."""

    if not path.is_file():
        return False
    raw = path.read_text(encoding="utf-8", errors="replace")
    scrubbed = scrub_log_text(raw)
    if scrubbed != raw:
        path.write_text(scrubbed, encoding="utf-8", newline="\n")
        return True
    return False


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    for raw_path in args:
        scrub_log_file_in_place(Path(raw_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
