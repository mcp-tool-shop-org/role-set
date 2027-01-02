"""Wave G24 [be51735d] — Structured JSON stderr errors for CLI argument parsing failures."""

from __future__ import annotations

import json

import pytest

from role_set.cli import main


def test_argparse_error_emits_json_when_flag_precedes_subcommand(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["--error-format", "json", "plan", "--nonexistent-flag"])
    assert exc_info.value.code == 2
    payload = json.loads(capsys.readouterr().err)
    assert payload["code"] == "INVALID_ARGS"
    assert "unrecognized arguments" in payload["message"]
    assert "role-set --help" in payload["hint"]


def test_argparse_error_emits_json_when_flag_follows_subcommand(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["cost", "--error-format=json"])
    assert exc_info.value.code == 2
    payload = json.loads(capsys.readouterr().err)
    assert payload["code"] == "INVALID_ARGS"
    assert "--plan" in payload["message"]


def test_argparse_error_stays_text_by_default(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["plan", "--nonexistent-flag"])
    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "usage: role-set" in err
