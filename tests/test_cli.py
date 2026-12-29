import json
from pathlib import Path

import pytest

from role_set.cli import main


def test_plan_writes_slots_and_figures(tmp_path: Path, capsys):
    out = tmp_path / "plan.json"
    assert main(["plan", "--lessons", "T02,T03", "--seed", "4", "--out", str(out)]) == 0
    plan = json.loads(out.read_text(encoding="utf-8"))
    assert len(plan["slots"]) == 80 and len(plan["figures"]) == 2
    assert "wrote 80 slots" in capsys.readouterr().out


def test_plan_refuses_an_unknown_lesson(tmp_path: Path, capsys):
    assert main(["plan", "--lessons", "T99", "--out", str(tmp_path / "p.json")]) == 2
    assert "REFUSED" in capsys.readouterr().err


def test_plan_refuses_when_the_menu_is_too_small(tmp_path: Path, capsys):
    assert main(["plan", "--lessons", "T02,T03,T06", "--out", str(tmp_path / "p.json")]) == 2
    assert "menu" in capsys.readouterr().err


def test_cost_reads_a_plan(tmp_path: Path, capsys):
    out = tmp_path / "plan.json"
    main(["plan", "--lessons", "T02", "--out", str(out)])
    assert main(["cost", "--plan", str(out), "--profile", "two-card"]) == 0
    figures = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert figures["slots"] == 40 and figures["dollars"] > 0
    assert main(["cost", "--plan", str(out), "--profile", "frontier", "--attempts", "0"]) == 2


def test_write_refuses_without_what_it_needs(tmp_path: Path, capsys):
    out = tmp_path / "plan.json"
    main(["plan", "--lessons", "T02", "--out", str(out)])
    # no pack on disk: refused before anything else
    assert main(["write", "--plan", str(out), "--pack", str(tmp_path / "nopack"), "--out", str(tmp_path / "o"), "--mock"]) == 2
    assert "pack sync first" in capsys.readouterr().err


def test_version_flag():
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0


def test_pack_sync_and_verify_through_the_cli(tmp_path: Path, capsys, monkeypatch):
    from role_set import cli
    from role_set.pack import PackError, PackManifest

    m = PackManifest(role="verifier", commit="abc1234", files={"a": "1"}, pack_sha256="deadbeef")
    monkeypatch.setattr(cli, "sync", lambda *a, **k: m)
    monkeypatch.setattr(cli, "verify", lambda *a, **k: m)
    assert main(["pack", "sync", "--repo", str(tmp_path), "--commit", "abc1234", "--out", str(tmp_path / "p")]) == 0
    assert "deadbeef" in capsys.readouterr().out
    assert main(["pack", "verify", "--pack", str(tmp_path / "p")]) == 0

    def boom(*a, **k):
        raise PackError("REFUSED: test")

    monkeypatch.setattr(cli, "sync", boom)
    monkeypatch.setattr(cli, "verify", boom)
    assert main(["pack", "sync", "--repo", str(tmp_path), "--commit", "main"]) == 2
    assert main(["pack", "verify"]) == 2


def test_ingest_and_store_through_the_cli(tmp_path: Path, capsys, monkeypatch):
    from role_set import cli
    from role_set.ingest import IngestError, IngestResult
    from role_set.store import open_store

    db = tmp_path / "s.db"
    monkeypatch.setattr(cli, "interview_questions", lambda *a, **k: ["q"] * 12)
    monkeypatch.setattr(cli, "ingest", lambda *a, **k: IngestResult(ingest_id=1, files=1, accepted=3, duplicates=0))
    args = ["ingest", "--receipts", str(tmp_path), "--store", str(db), "--repo", str(tmp_path), "--commit", "abc1234"]
    assert main(args) == 0
    assert '"accepted": 3' in capsys.readouterr().out

    def boom(*a, **k):
        raise IngestError("REFUSED: test")

    monkeypatch.setattr(cli, "ingest", boom)
    assert main(args) == 2
    assert "INGEST_ERROR" in capsys.readouterr().err
    open_store(db).close()
    assert main(["store", "status", "--store", str(db)]) == 0
    assert main(["store", "void", "--store", str(db), "--round", "1", "--reason", "test"]) == 0
    assert '"voided_rounds": [1]' in capsys.readouterr().out


def test_critic_control_through_the_cli(tmp_path: Path, capsys, monkeypatch):
    import types

    from role_set import cli
    from role_set import write as w
    from role_set.critic_control import ControlReport
    from test_proven import SHA_C, SHA_S, proven_file

    items = tmp_path / "items.jsonl"
    items.write_text("", encoding="utf-8")
    hb = tmp_path / "hb"
    hb.write_text("x")
    writers = proven_file(tmp_path)
    machine = tmp_path / "machine.json"
    machine.write_text(json.dumps({"driver": "580", "compat": False, "runtime": "13.4", "card": "NVIDIA GeForce RTX 5090", "rig": "robot"}), encoding="utf-8")
    from role_set.mock import mock_gates

    monkeypatch.setattr(cli, "load_gates", mock_gates)
    from test_cards import cards_file

    args = ["critic-control", "--items", str(items), "--writers", str(writers), "--cards", str(cards_file(tmp_path)), "--machine", str(machine), "--critic-endpoint", "http://127.0.0.1:8081/v1",
            "--critic-model", "other-critic", "--critic-gguf-sha256", SHA_C, "--llama-server-sha256", SHA_S, "--out", str(tmp_path / "c.json")]
    # The machine line names the 5090, so the grant and heartbeat are required.
    assert main(args) == 2 and "--grant" in capsys.readouterr().err
    assert main([*args, "--grant", "G-1"]) == 2 and "--heartbeat" in capsys.readouterr().err
    monkeypatch.setattr(w, "chat", lambda *a, **k: types.SimpleNamespace(text="VERDICT: cannot_tell\nDECIDING: NONE\nESCALATE: no", prompt_tokens=1, completion_tokens=1, model="m", seconds=0))
    good = ControlReport(items=1, verdict_asks=1, agree=1)
    monkeypatch.setattr(cli, "run_control", lambda *a, **k: good)
    assert main([*args, "--grant", "G-1", "--heartbeat", str(hb)]) == 0
    out = json.loads((tmp_path / "c.json").read_text(encoding="utf-8"))
    assert out["grant"] == "G-1" and out["critic_pins"]["gguf_sha256"] == SHA_C and out["llama_server"]["sha256"] == SHA_S
    assert out["critic_card"]["card_candidate"] == "other-critic" and len(out["critic_card"]["cards_sha256"]) == 64
    # A same-family critic is fine for the control (no writer is involved); a cloud tag and a drifted GGUF are not.
    def changed(flag: str, value: str) -> list[str]:
        out = list(args)
        out[out.index(flag) + 1] = value
        return [*out, "--grant", "G-1", "--heartbeat", str(hb)]

    capsys.readouterr()
    assert main(changed("--critic-model", "nemotron:cloud")) == 2 and "cloud" in capsys.readouterr().err
    assert main(changed("--critic-gguf-sha256", "b" * 64)) == 2 and "differs from the pinned" in capsys.readouterr().err
    assert main(changed("--critic-model", "same-critic")) == 0


def test_harvest_through_the_cli(tmp_path: Path, capsys, monkeypatch):
    from role_set import cli
    from role_set.harvest import HarvestReport

    allow = tmp_path / "allow.json"
    allow.write_text(json.dumps({"repos": [{"name": "x", "commit": "a" * 40}]}), encoding="utf-8")
    monkeypatch.setattr(cli, "harvest", lambda repos, clones, out: HarvestReport(repos=1, excerpts=5, by_kind={"code": 5}))
    assert main(["harvest", "--allow-list", str(allow), "--clones", str(tmp_path), "--out", str(tmp_path / "pool.jsonl")]) == 0
    assert '"excerpts": 5' in capsys.readouterr().out
    monkeypatch.setattr(cli, "harvest", lambda repos, clones, out: HarvestReport())
    assert main(["harvest", "--allow-list", str(allow), "--clones", str(tmp_path)]) == 2


def test_the_pilot_trait_t18_plans(tmp_path: Path, capsys):
    out = tmp_path / "plan.json"
    assert main(["plan", "--lessons", "T18", "--seed", "7", "--out", str(out)]) == 0
    plan = json.loads(out.read_text(encoding="utf-8"))
    sides = {s["side"] for s in plan["slots"]}
    assert len(plan["slots"]) == 40 and sides == {"doesn't rewrite the statement", "still quotes the deciding line"}


def test_every_trait_with_sides_plans_on_its_own(tmp_path: Path):
    from role_set.cli import VERIFIER_SIDES

    for lesson in sorted(VERIFIER_SIDES):
        out = tmp_path / f"{lesson}.json"
        assert main(["plan", "--lessons", lesson, "--seed", "7", "--out", str(out)]) == 0, lesson
        assert len(json.loads(out.read_text(encoding="utf-8"))["slots"]) == 40


def test_plan_lesson_t10_buffers_writes_slots_and_sha256(tmp_path: Path, capsys):
    import hashlib

    from role_set import domains, frames
    from role_set.plan import Slot

    out = tmp_path / "t10-buffered.json"
    assert main(["plan", "--lesson", "T10", "--buffers", "--out", str(out)]) == 0
    sha_file = Path(f"{out}.sha256")
    assert out.exists() and sha_file.exists()
    expected_sha = hashlib.sha256(out.read_bytes()).hexdigest()
    assert sha_file.read_text(encoding="utf-8").strip().split()[0] == expected_sha
    plan = json.loads(out.read_text(encoding="utf-8"))
    slots = [Slot(**s) for s in plan["slots"]]
    assert len(slots) == 60
    assert sum(1 for s in slots if s.buffer) == 10
    for s in slots:
        if domains.bears_domain(s):
            assert s.domain, s.id
        if frames.framed(s.kind, s.e_type):
            assert s.frame, s.id
        if s.kind == "B":
            assert s.pack and s.b_seed is not None and s.b_path, s.id
        if s.kind == "B" and s.b_path == "solve_first":
            assert s.b_skeleton, s.id


def test_plan_writes_lf_bytes_with_matching_sha256_and_no_cr(tmp_path: Path):
    import hashlib

    out = tmp_path / "plan-lf.json"
    assert main(["plan", "--lesson", "T10", "--buffers", "--out", str(out)]) == 0
    raw = out.read_bytes()
    assert b"\r" not in raw
    lf_bytes = raw.replace(b"\r\n", b"\n")
    assert raw == lf_bytes
    lf_sha = hashlib.sha256(lf_bytes).hexdigest()
    sidecar = Path(f"{out}.sha256")
    assert b"\r" not in sidecar.read_bytes()
    assert sidecar.read_text(encoding="utf-8").strip().split()[0] == lf_sha


def test_store_status_and_void_fail_closed_without_creating_files(tmp_path: Path, capsys):
    missing_root = tmp_path / "nonexistent"
    missing_db = missing_root / "nested" / "store.db"

    assert main(["store", "status", "--store", str(missing_db)]) == 2
    err = capsys.readouterr().err
    assert "REFUSED" in err and "code: STORE_NOT_FOUND" in err and "hint:" in err
    assert "Traceback" not in err
    assert not missing_db.exists() and not missing_root.exists()

    assert main(["--error-format", "json", "store", "status", "--store", str(missing_db)]) == 2
    payload = json.loads(capsys.readouterr().err)
    assert payload["code"] == "STORE_NOT_FOUND" and payload["message"] and payload["hint"]
    assert "traceback" not in payload
    assert not missing_db.exists() and not missing_root.exists()

    assert main(["store", "void", "--store", str(missing_db), "--round", "1", "--reason", "test", "--error-format", "json"]) == 2
    payload_void = json.loads(capsys.readouterr().err)
    assert payload_void["code"] == "STORE_NOT_FOUND"
    assert not missing_db.exists() and not missing_root.exists()


def test_open_store_create_false_refuses_missing_dir_empty_and_corrupt(tmp_path: Path):
    import sqlite3

    from role_set.store import StoreError, StoreNotFoundError, counts, open_store

    missing = tmp_path / "absent" / "role.db"
    with pytest.raises(StoreNotFoundError, match="does not exist"):
        open_store(missing, create=False)
    assert not missing.parent.exists()

    folder = tmp_path / "a_dir"
    folder.mkdir()
    with pytest.raises(StoreError, match="directory"):
        open_store(folder, create=False)

    empty = tmp_path / "empty.db"
    empty.write_bytes(b"")
    with pytest.raises(StoreError, match="not an initialized"):
        open_store(empty, create=False)

    corrupt = tmp_path / "corrupt.db"
    corrupt.write_text("not a sqlite file at all", encoding="utf-8")
    with pytest.raises(sqlite3.DatabaseError):
        open_store(corrupt, create=False)

    real_db = tmp_path / "real.db"
    conn = open_store(real_db)
    conn.close()
    ro_conn = open_store(real_db, create=False)
    try:
        assert counts(ro_conn) == {"quiz_rows": 0, "diagnostics_rows": 0, "voided_rounds": [], "ingests": 0}
    finally:
        ro_conn.close()


def test_all_16_leaf_commands_emit_structured_errors_without_tracebacks(tmp_path: Path, capsys):
    missing = str(tmp_path / "missing.json")
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    list_json = tmp_path / "list.json"
    list_json.write_text("[]", encoding="utf-8")
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    bad_report_dir = tmp_path / "bad_report"
    bad_report_dir.mkdir()
    (bad_report_dir / "batch-report.json").write_text("{broken", encoding="utf-8")

    plan_ok = tmp_path / "plan_ok.json"
    assert main(["plan", "--lessons", "T02", "--out", str(plan_ok)]) == 0
    capsys.readouterr()

    cases: list[tuple[str, list[str], str]] = [
        ("plan (missing lessons)", ["plan", "--out", str(tmp_path / "p.json")], "PLAN_ARGS_INVALID"),
        ("plan (unknown lesson)", ["plan", "--lessons", "T99", "--out", str(tmp_path / "p.json")], "UNKNOWN_LESSON"),
        ("cost (missing plan)", ["cost", "--plan", missing, "--profile", "two-card"], "FILE_NOT_FOUND"),
        ("cost (bad json)", ["cost", "--plan", str(bad_json), "--profile", "two-card"], "INVALID_JSON"),
        ("cost (bad shape)", ["cost", "--plan", str(list_json), "--profile", "two-card"], "INVALID_PLAN"),
        ("pack sync", ["pack", "sync", "--repo", str(tmp_path / "norepo"), "--commit", "abc1234"], "PACK_ERROR"),
        ("pack verify", ["pack", "verify", "--pack", str(tmp_path / "nopack")], "PACK_ERROR"),
        ("ingest", ["ingest", "--receipts", str(tmp_path / "norec"), "--store", str(tmp_path / "s.db"), "--repo", str(tmp_path / "norepo"), "--commit", "abc1234"], "INGEST_ERROR"),
        ("store status", ["store", "status", "--store", str(tmp_path / "nostore" / "s.db")], "STORE_NOT_FOUND"),
        ("store void", ["store", "void", "--store", str(tmp_path / "nostore" / "s.db"), "--round", "1", "--reason", "r"], "STORE_NOT_FOUND"),
        ("critic-control", ["critic-control", "--items", missing, "--writers", missing, "--cards", missing, "--machine", missing,
                            "--critic-endpoint", "http://127.0.0.1:8081/v1", "--critic-model", "m", "--critic-gguf-sha256", "a" * 64,
                            "--llama-server-sha256", "b" * 64], "GUARD_REFUSED"),
        ("harvest (missing)", ["harvest", "--allow-list", missing, "--clones", str(empty_dir)], "FILE_NOT_FOUND"),
        ("harvest (bad shape)", ["harvest", "--allow-list", str(list_json), "--clones", str(empty_dir)], "INVALID_ALLOW_LIST"),
        ("write (missing plan)", ["write", "--plan", missing, "--pack", str(tmp_path / "nopack"), "--out", str(tmp_path / "o"), "--mock"], "FILE_NOT_FOUND"),
        ("write (missing pack)", ["write", "--plan", str(plan_ok), "--pack", str(tmp_path / "nopack"), "--out", str(tmp_path / "o"), "--mock"], "WRITE_REFUSED"),
        ("readout (missing)", ["readout", "--run", str(empty_dir)], "BATCH_REPORT_MISSING"),
        ("readout (corrupt)", ["readout", "--run", str(bad_report_dir)], "INVALID_JSON"),
        ("pilot-auto", ["pilot-auto", "8080", "G-1", "bad-deadline", str(tmp_path / "nowork")], "INVALID_VALUE"),
        ("puzzle-check", ["puzzle-check", missing], "FILE_NOT_FOUND"),
        ("rescore", ["rescore", "--pack", str(tmp_path / "nopack"), "--mock"], "RESCORE_ERROR"),
        ("critic-eval", ["critic-eval", "--items", missing, "--mock"], "CRITIC_EVAL_ERROR"),
        ("critic-rescore-offline", ["critic-rescore-offline", "--eval", missing, "--mock"], "CRITIC_EVAL_ERROR"),
    ]
    for label, argv, expected_code in cases:
        # Text mode: structured REFUSED + code + hint, zero raw tracebacks.
        assert main(argv) == 2, label
        err_text = capsys.readouterr().err
        assert "Traceback" not in err_text, (label, err_text)
        assert f"code: {expected_code}" in err_text and "hint:" in err_text, (label, err_text)

        # JSON mode: valid single JSON object with code, message, hint.
        assert main(["--error-format", "json", *argv]) == 2, label
        err_json = capsys.readouterr().err
        assert "Traceback" not in err_json, (label, err_json)
        data = json.loads(err_json)
        assert data["code"] == expected_code and data["message"] and data["hint"], (label, data)


def test_error_format_json_and_debug_flag_behavior(tmp_path: Path, capsys, monkeypatch):
    from role_set import cli

    missing = str(tmp_path / "missing.json")
    # Global flags work both before and after the subcommand.
    assert main(["cost", "--plan", missing, "--profile", "two-card", "--error-format", "json"]) == 2
    assert json.loads(capsys.readouterr().err)["code"] == "FILE_NOT_FOUND"

    # --debug appends the Python traceback in text mode and embeds it in JSON mode.
    assert main(["--debug", "cost", "--plan", missing, "--profile", "two-card"]) == 2
    err_dbg_text = capsys.readouterr().err
    assert "code: FILE_NOT_FOUND" in err_dbg_text and "Traceback (most recent call last):" in err_dbg_text

    assert main(["cost", "--plan", missing, "--profile", "two-card", "--error-format", "json", "--debug"]) == 2
    dbg_payload = json.loads(capsys.readouterr().err)
    assert dbg_payload["code"] == "FILE_NOT_FOUND" and "Traceback (most recent call last):" in dbg_payload["traceback"]

    # Unexpected internal error maps to INTERNAL_ERROR, and KeyError maps to MISSING_FIELD.
    monkeypatch.setattr(cli, "estimate", lambda *a, **k: (_ for _ in ()).throw(ZeroDivisionError("boom")))
    plan_file = tmp_path / "p.json"
    plan_file.write_text(json.dumps({"slots": []}), encoding="utf-8")
    assert main(["--error-format", "json", "cost", "--plan", str(plan_file), "--profile", "two-card"]) == 2
    internal = json.loads(capsys.readouterr().err)
    assert internal["code"] == "INTERNAL_ERROR" and "ZeroDivisionError: boom" in internal["message"]

    monkeypatch.setattr(cli, "estimate", lambda *a, **k: (_ for _ in ()).throw(KeyError("required_key")))
    assert main(["--error-format", "json", "cost", "--plan", str(plan_file), "--profile", "two-card"]) == 2
    missing_field = json.loads(capsys.readouterr().err)
    assert missing_field["code"] == "MISSING_FIELD" and "required_key" in missing_field["message"]


def test_critic_control_trait_leg_requires_pack_structured_error(tmp_path: Path, capsys, monkeypatch):
    from role_set import cli
    from role_set.mock import mock_gates
    from test_cards import cards_file
    from test_proven import SHA_C, SHA_S, proven_file

    items = tmp_path / "items.jsonl"
    items.write_text("", encoding="utf-8")
    writers = proven_file(tmp_path)
    machine = tmp_path / "machine.json"
    machine.write_text(json.dumps({"driver": "580", "compat": False, "runtime": "13.4", "card": "A100", "pod_id": "p-1"}), encoding="utf-8")
    monkeypatch.setattr(cli, "load_gates", mock_gates)
    rc = main([
        "--error-format", "json", "critic-control", "--items", str(items), "--writers", str(writers),
        "--cards", str(cards_file(tmp_path)), "--machine", str(machine),
        "--critic-endpoint", "http://127.0.0.1:8081/v1", "--critic-model", "other-critic",
        "--critic-gguf-sha256", SHA_C, "--llama-server-sha256", SHA_S, "--trait-leg",
    ])
    assert rc == 2
    payload = json.loads(capsys.readouterr().err)
    assert payload["code"] == "PACK_REQUIRED" and "--pack" in payload["message"]


def test_all_domain_exceptions_map_to_distinct_codes_and_hints():
    from role_set.assemble import AssemblyError
    from role_set.cli import _map_exception
    from role_set.critic_eval import CriticEvalError
    from role_set.defects import DefectError
    from role_set.domains import DomainTableError
    from role_set.exclusion import ExclusionError
    from role_set.exemplars import ExemplarError
    from role_set.gates import GatesUnavailable, ModelsMissing
    from role_set.generate.build import BuildError
    from role_set.generate.select import SelectError
    from role_set.guards import GuardError
    from role_set.harvest import HarvestError
    from role_set.ingest import IngestError
    from role_set.pack import PackError
    from role_set.plan import PlanError
    from role_set.puzzle import PuzzleError
    from role_set.rescore import RescoreError
    from role_set.runner import RunHalted
    from role_set.solvefirst import SolveFirstError
    from role_set.span import SpanError
    from role_set.store import StoreError, StoreNotFoundError
    from role_set.stuckrule import StuckRuleError
    from role_set.transport import TransportError
    from role_set.waves import WaveError
    from role_set.write import WriteRefused

    domain_classes = [
        AssemblyError, BuildError, CriticEvalError, DefectError, DomainTableError, ExclusionError,
        ExemplarError, GatesUnavailable, GuardError, HarvestError, IngestError, ModelsMissing,
        PackError, PlanError, PuzzleError, RescoreError, RunHalted, SelectError, SolveFirstError,
        SpanError, StoreError, StoreNotFoundError, StuckRuleError, TransportError, WaveError, WriteRefused,
    ]
    seen_codes: set[str] = set()
    for cls in domain_classes:
        code, message, hint, exit_code = _map_exception(cls("example failure"))
        assert code != "INTERNAL_ERROR" and code not in seen_codes, (cls, code)
        assert message == "example failure" and hint and exit_code == 2
        seen_codes.add(code)


def test_cli_subprocess_store_status_missing_path(tmp_path: Path):
    import subprocess
    import sys

    missing_root = tmp_path / "subproc_missing"
    missing_db = missing_root / "store.db"
    proc = subprocess.run(
        [sys.executable, "-m", "role_set.cli", "--error-format", "json", "store", "status", "--store", str(missing_db)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 2, (proc.returncode, proc.stdout, proc.stderr)
    payload = json.loads(proc.stderr)
    assert payload["code"] == "STORE_NOT_FOUND" and payload["hint"]
    assert not missing_db.exists() and not missing_root.exists()


def test_cli_parser_help_completeness_env_vars_and_docs_parity():
    import argparse
    import re

    from role_set.cli import build_parser

    parser = build_parser()
    missing_help: list[str] = []
    top_commands: set[str] = set()

    def walk(p: argparse.ArgumentParser, prefix: str = "") -> None:
        for action in p._actions:
            if isinstance(action, argparse._SubParsersAction):
                if not prefix:
                    top_commands.update(action.choices.keys())
                # Verify every subparser entry in _choices_actions carries help text.
                for choice_action in action._choices_actions:
                    if not choice_action.help:
                        missing_help.append(f"subcommand:{prefix} {choice_action.dest}".strip())
                for name, sp in action.choices.items():
                    walk(sp, f"{prefix} {name}".strip())
            elif action.option_strings and action.help is None:
                missing_help.append(f"{prefix}: {'/'.join(action.option_strings)}")

    walk(parser)
    assert not missing_help, f"CLI flags/subcommands missing help text: {missing_help}"
    assert len(top_commands) == 14

    root_help = parser.format_help()
    for cmd in sorted(top_commands):
        assert cmd in root_help, f"root help omits command {cmd!r}"

    # critic-eval --help documents both env overrides.
    ce_parser = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction)).choices["critic-eval"]
    ce_help = ce_parser.format_help()
    assert "PIN_CRITIC_VERDICT_PROMPT" in ce_help and "PIN_CRITIC_CHECKS" in ce_help

    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    for cmd in sorted(top_commands):
        assert cmd in readme, f"README.md omits command {cmd!r}"
    assert "T11 is not." not in readme
    assert "`scripts/verify`" not in readme
    assert "scripts/verify.sh" in readme and "scripts/verify.ps1" in readme
    assert "PIN_CRITIC_VERDICT_PROMPT" in readme and "PIN_CRITIC_CHECKS" in readme

    design_doc = (root / "docs" / "role-set-design.md").read_text(encoding="utf-8")
    for cmd in sorted(top_commands):
        assert cmd in design_doc, f"docs/role-set-design.md omits command {cmd!r}"
    assert "--cards" in design_doc and "PIN_CRITIC_VERDICT_PROMPT" in design_doc and "PIN_CRITIC_CHECKS" in design_doc

    # Verify zero broken relative markdown links in README.md and docs/**/*.md.
    link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
    broken: list[str] = []
    md_files = [root / "README.md", *sorted((root / "docs").rglob("*.md"))]
    for md in md_files:
        text = md.read_text(encoding="utf-8")
        for target in link_re.findall(text):
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel_path = target.split("#", 1)[0]
            if not rel_path:
                continue
            resolved = (md.parent / rel_path).resolve()
            if not resolved.exists():
                broken.append(f"{md.relative_to(root)} -> {target}")
    assert not broken, f"Broken relative markdown links: {broken}"


def test_colab_shell_scripts_safety_invariants_cross_platform():
    root = Path(__file__).resolve().parents[1]
    for rel in (
        "scripts/colab/pin_window.sh",
        "scripts/colab/pin_window_split.sh",
        "scripts/colab/smoke_window.sh",
        "scripts/colab/lock_common.sh",
        "scripts/verify.sh",
    ):
        raw = (root / rel).read_bytes()
        assert b"\r" not in raw, f"{rel} has CR bytes"

    for name in ("pin_window.sh", "pin_window_split.sh"):
        text = (root / "scripts" / "colab" / name).read_text(encoding="utf-8")
        assert "smoke_window.sh" in text, name
        assert "colab sessions" not in text, f"{name} must never loop over colab sessions"
        assert "stop_all" not in text, f"{name} must not define legacy stop_all"
        assert "colab new" not in text, f"{name} must delegate session creation to smoke_window.sh"

    lock_common = (root / "scripts" / "colab" / "lock_common.sh").read_text(encoding="utf-8")
    assert 'PINNED_UV_VERSION="0.13.5"' in lock_common
    assert "PINNED_UV_WHEEL_SHA256=" in lock_common
    assert "--require-hashes" in lock_common
    assert "colab_open_lock_acquire" in lock_common

    for rel in ("scripts/verify.sh", "scripts/verify.ps1"):
        vtext = (root / rel).read_text(encoding="utf-8")
        assert "ruff" in vtext and "src tests scripts fuzz" in vtext, rel
        assert "@dogfood-lab/atlas@1.28.0 check" in vtext, rel
        assert "npm audit --audit-level=high" in vtext, rel

