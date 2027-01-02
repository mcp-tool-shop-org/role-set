"""Offline unit tests for Colab log scrubbing (Python post-download scrubber + shell parity)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "colab"))

from scrub_log import main as scrub_main  # noqa: E402
from scrub_log import scrub_log_file_in_place, scrub_log_text  # noqa: E402


def _synthetic_credentials() -> list[tuple[str, str, str]]:
    """Return (label, sample_line, secret_substring) for all 7 synthetic credential classes.

    Pieces are joined at runtime so no literal token pattern sits in the test source.
    """
    jwt_val = ".".join([
        "eyJhbGciOiJSUzI1NiIsImtpZCI6IjEifQ",
        "eyJzdWIiOiJ3aW5kb3cxOGEiLCJpYXQiOjE3MDAwMDAwMDB9",
        "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c",
    ])
    ya29_val = "ya29." + "a0AfH6SMB_SYNTH_OAUTH_ACCESS_998877"
    refresh_val = "1//" + "0eSYNTH_REFRESH_TOKEN_AABBCCDD"
    bearer_val = "tok+base64/with=chars~123456"
    hf_val = "hf_" + "SyntheticHubTokenAbCdEf1234567890"
    gh_pat = "ghp_" + "SyntheticGitHubToken0123456789ABCDEF"
    gh_fine = "github_pat_" + "11SYNTHETIC_0123456789ABCDEF"
    return [
        ("proxy_query", f"url https://x.colab.dev/?colab-runtime-proxy-token={jwt_val}&ok=1", jwt_val),
        ("proxy_json", f'{{"x-colab-runtime-proxy-token": "{jwt_val}"}}', jwt_val),
        ("bearer", f"Authorization: Bearer {bearer_val}", bearer_val),
        ("oauth_ya29", f"google token {ya29_val} leaked", ya29_val),
        ("oauth_refresh", f"refresh {refresh_val} leaked", refresh_val),
        ("oauth_json_kv", f'{{"access_token": "{ya29_val}", "refresh_token": "{refresh_val}"}}', refresh_val),
        ("jwt_standalone", f"jwt={jwt_val} end", jwt_val),
        ("hf_token", f"token={hf_val} HF_TOKEN_GGUF_READ={hf_val}", hf_val),
        ("github_classic", f"gh={gh_pat} GITHUB_TOKEN={gh_pat}", gh_pat),
        ("github_fine", f"fine={gh_fine} GH_TOKEN={gh_fine}", gh_fine),
    ]


def test_python_scrubber_redacts_all_credential_classes_and_preserves_safe_identifiers(tmp_path: Path):
    for label, line, secret in _synthetic_credentials():
        scrubbed = scrub_log_text(line)
        assert secret not in scrubbed, (label, scrubbed)

    # Closing quotes after JSON keys are preserved so JSON remains valid.
    json_sample = '{"access_token": "sec_val_1", "refresh_token": "sec_val_2", "ok": true}'
    scrubbed_json = scrub_log_text(json_sample)
    assert scrubbed_json == '{"access_token": "[REDACTED]", "refresh_token": "[REDACTED]", "ok": true}'

    # Safe hf_* identifiers are preserved while real hf_ tokens are redacted.
    safe_line = "hf_home=/tmp/cache hf_cache=1 hf_hub=ok hf_transfer=1 hf_xet=0"
    assert scrub_log_text(safe_line) == safe_line

    # In-place file scrubbing returns True when modified, False when already clean or missing.
    log_file = tmp_path / "job.log"
    combined = "\n".join(line for _, line, _ in _synthetic_credentials()) + "\n"
    log_file.write_text(combined, encoding="utf-8")
    assert scrub_log_file_in_place(log_file) is True
    after = log_file.read_text(encoding="utf-8")
    for label, _, secret in _synthetic_credentials():
        assert secret not in after, (label, after)
    assert scrub_log_file_in_place(log_file) is False
    assert scrub_log_file_in_place(tmp_path / "missing.log") is False

    # CLI entrypoint scrubs files in place.
    log2 = tmp_path / "downloaded.jsonl"
    log2.write_text(combined, encoding="utf-8")
    assert scrub_main([str(log2)]) == 0
    after2 = log2.read_text(encoding="utf-8")
    for label, _, secret in _synthetic_credentials():
        assert secret not in after2, (label, after2)


@pytest.mark.skipif(os.name == "nt" or not shutil.which("bash"), reason="needs bash (Linux)")
def test_shell_scrub_log_redacts_all_credential_classes():
    smoke = ROOT / "scripts" / "colab" / "smoke_window.sh"
    payload = "\n".join(line for _, line, _ in _synthetic_credentials()) + "\n"
    script = (
        f'eval "$(sed -n "/^scrub_log()/,/^}}/p" "{smoke}")"\n'
        "scrub_log\n"
    )
    proc = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", script],
        input=payload,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    for label, _, secret in _synthetic_credentials():
        assert secret not in proc.stdout, (label, proc.stdout)
    assert "colab-runtime-proxy-token=[REDACTED]" in proc.stdout
    assert '"access_token": "[REDACTED]"' in proc.stdout
    assert '"refresh_token": "[REDACTED]"' in proc.stdout
