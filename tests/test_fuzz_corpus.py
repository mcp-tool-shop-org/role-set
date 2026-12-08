"""Deterministic corpus and regression tests for the Atheris fuzzer (`fuzz/fuzz_role_set.py`).

Runs under `pytest -W error` on every platform without requiring a native `atheris` wheel,
and locks in parser crash fixes discovered across role-set's file and input boundaries.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import pytest

from fuzz.fuzz_role_set import TestOneInput
from role_set import cards, defects, domains, exclusion, guards, ingest, pack, proven

ROOT = Path(__file__).resolve().parents[1]


def _signed_exclusion(body: dict) -> bytes:
    sha = hashlib.sha256(
        json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return json.dumps({**body, "sha256": sha}).encode("utf-8")


MALFORMED_CORPUS: list[bytes] = [
    b"",
    b"\x00\xff\xfe\xfd",
    b"null",
    b"[]",
    b"123",
    b"{}",
    b"{\"candidates\": null}",
    b"{\"candidates\": [123]}",
    b"{\"candidates\": [{\"candidate\": [], \"sampling\": 42}]}",
    b"{\"candidates\": [{\"candidate\": \"m1\", \"sampling\": {\"temperature\": 0.1, \"top_p\": 0.9, \"top_k\": 0, \"min_p\": 0.0, \"repeat_penalty\": 1.0, \"presence_penalty\": 0.0}, \"transforms\": 123}]}",
    b"{\"writers\": null, \"critics\": 42}",
    b"{\"writers\": [\"not-a-dict\"]}",
    b"{\"source\": 123, \"subsectors\": 456, \"escalate\": []}",
    b"{\"source\": {\"registry_id\": \"census-naics-2022\", \"url\": \"https://www.census.gov/x\", \"sha256\": \""
    + b"a" * 64
    + b"\"}, \"subsectors\": [123], \"escalate\": {\"medical\": [1], \"legal\": [1], \"safety\": [1], \"money\": [1]}}",
    b"{\"id\": [], \"name\": 123, \"description\": \"d\", \"first_source\": \"s\", \"handled\": \"gate\", \"anchor\": \"a\"}\n",
    b"{\"role\": \"verifier\", \"commit\": \"abcdef0\", \"files\": {\"../secret.txt\": \""
    + hashlib.sha256(b"CANARY-SECRET\n").hexdigest().encode("ascii")
    + b"\"}, \"pack_sha256\": \"0\"}",
    b"http://127.0.0.1:999999/v1",
    b"http://127.0.0.1:abc/v1",
    b"http://[invalid",
    b"http://127.0.0.1:8080/v1",
    b"QUESTIONS = [1 + 2\n]",
    b"QUESTIONS = [foo()]\n",
    b"{\"schema\": \"stage1-receipt-v1\", \"source\": [], \"arm\": {}, \"round\": 1, \"seed\": 0}",
    b"[{\"role\": \"system\", \"content\": \"sys\"}, {\"role\": \"user\", \"content\": \"hi\"}]",
    b"{\"slots\": 10, \"profile\": \"two-card\"}",
    b"{\"slots\": -5, \"profile\": \"unknown\"}",
    b"{\"entities\": [\"a\", \"b\"], \"attributes\": {\"x\": {\"values\": [\"1\", \"2\"]}}, \"facts\": [{\"line\": 1, \"rule\": [\"and\", 123]}]}",
    _signed_exclusion(
        {
            "format": exclusion.FORMAT,
            "batches": None,
            "rows": 123,
            "models": [],
            "skeletons": {"a": 1},
            "domains": None,
            "frames": None,
            "packs": 99,
        }
    ),
]


def test_fuzz_harness_handles_malformed_and_boundary_corpus() -> None:
    for sample in MALFORMED_CORPUS:
        TestOneInput(sample)


def test_fuzz_harness_handles_real_repo_files() -> None:
    repo_files = [
        ROOT / "writers.json",
        ROOT / "roles" / "verifier" / "defects.jsonl",
        ROOT / "tests" / "fixtures" / "card-values.json",
        ROOT / "tests" / "fixtures" / "puzzle-check" / "sample.jsonl",
        ROOT / "tests" / "fixtures" / "puzzle-check" / "sample.models.jsonl",
    ]
    for path in repo_files:
        if path.exists():
            TestOneInput(path.read_bytes())


def test_fuzz_harness_handles_deterministic_random_bytes() -> None:
    rng = random.Random(20261208)
    for _ in range(150):
        size = rng.randint(0, 512)
        TestOneInput(rng.randbytes(size))
    # Oversized inputs are short-circuited cleanly
    TestOneInput(b"A" * 70_000)


def test_parser_regression_guards_invalid_port_and_ipv6() -> None:
    for bad in ("http://127.0.0.1:999999/v1", "http://127.0.0.1:abc/v1", "http://[invalid"):
        with pytest.raises(guards.GuardError):
            guards.require_local_endpoint(bad)


def test_parser_regression_cards_malformed_shapes(tmp_path: Path) -> None:
    for payload in (
        b"\xff\xfe",
        b"{bad json",
        b"[]",
        b'{"candidates": null}',
        b'{"candidates": [123]}',
        b'{"candidates": [{"candidate": []}]}',
        b'{"candidates": [{"candidate": "m1", "sampling": 42}]}',
        b'{"candidates": [{"candidate": "m1", "sampling": {"temperature": 0.1, "top_p": 0.9, "top_k": 0, "min_p": 0.0, "repeat_penalty": 1.0, "presence_penalty": 0.0}, "transforms": 123}]}',
    ):
        p = tmp_path / "cards.json"
        p.write_bytes(payload)
        with pytest.raises(guards.GuardError):
            cards.load(p)


def test_parser_regression_proven_malformed_shapes(tmp_path: Path) -> None:
    for payload in (
        b"\xff\xfe",
        b"{bad",
        b"[]",
        b'{"writers": "not-a-list"}',
        b'{"writers": [123]}',
        b'{"writers": [], "critics": [], "llama_server": []}',
        b'{"writers": [], "critics": [], "llama_server_builds": "bad"}',
    ):
        p = tmp_path / "writers.json"
        p.write_bytes(payload)
        with pytest.raises(guards.GuardError):
            proven.load(p)
    with pytest.raises(guards.GuardError):
        proven.require_partition(123)  # type: ignore[arg-type]


def test_parser_regression_defects_malformed_shapes(tmp_path: Path) -> None:
    for payload in (
        b"\xff\xfe",
        b"[]\n",
        b'{"id": [], "name": "ok_name", "description": "d", "first_source": "s", "handled": "gate", "anchor": "a"}\n',
        b'{"id": "D1", "name": 123, "description": "d", "first_source": "s", "handled": "gate", "anchor": "a"}\n',
    ):
        p = tmp_path / "defects.jsonl"
        p.write_bytes(payload)
        with pytest.raises(defects.DefectError):
            defects.load(p)


def test_parser_regression_domains_malformed_shapes(tmp_path: Path) -> None:
    valid_src = {"registry_id": domains.REGISTRY_ID, "url": "https://www.census.gov/x", "sha256": "a" * 64}
    for payload in (
        b"\xff\xfe",
        b"{bad",
        b"[]",
        json.dumps({"source": []}).encode(),
        json.dumps({"source": valid_src, "subsectors": "bad"}).encode(),
        json.dumps({"source": valid_src, "subsectors": [123]}).encode(),
        json.dumps({"source": valid_src, "subsectors": [{"code": "111", "title": "A"}], "escalate": []}).encode(),
    ):
        p = tmp_path / "domains.json"
        p.write_bytes(payload)
        with pytest.raises(domains.DomainTableError):
            domains.load(p)


def test_parser_regression_exclusion_malformed_shapes(tmp_path: Path) -> None:
    p = tmp_path / "exclusion.json"
    p.write_bytes(b"[]")
    with pytest.raises(exclusion.ExclusionError):
        exclusion.load(p)

    p.write_bytes(
        _signed_exclusion(
            {
                "format": exclusion.FORMAT,
                "batches": None,
                "rows": [],
                "models": {},
                "skeletons": {},
                "domains": {},
                "frames": {},
                "packs": {},
            }
        )
    )
    with pytest.raises(exclusion.ExclusionError):
        exclusion.load(p)

    p.write_bytes(
        _signed_exclusion(
            {
                "format": exclusion.FORMAT,
                "batches": [],
                "rows": [],
                "models": {},
                "skeletons": {"constraint_grid": "not-a-dict"},
                "domains": {},
                "frames": {},
                "packs": {},
            }
        )
    )
    with pytest.raises(exclusion.ExclusionError):
        exclusion.load(p)


def test_parser_regression_pack_traversal_and_malformed_manifest(tmp_path: Path) -> None:
    (tmp_path / "outside.txt").write_text("secret\n", encoding="utf-8")
    pack_dir = tmp_path / "pack"
    pack_dir.mkdir()
    for payload in (
        b"\xff\xfe",
        b"{bad",
        b"[]",
        b'{"role": "verifier"}',
        b'{"role": "verifier", "commit": "abc1234", "files": ["bad"], "pack_sha256": "0"}',
    ):
        (pack_dir / "pack.json").write_bytes(payload)
        with pytest.raises(pack.PackError):
            pack.load_manifest(pack_dir)

    # Path traversal in manifest.files must be refused before reading outside pack_dir
    shas, whole = pack.pack_hash({"../outside.txt": "secret\n"})
    (pack_dir / "pack.json").write_text(
        json.dumps({"role": "verifier", "commit": "abc1234", "files": shas, "pack_sha256": whole}),
        encoding="utf-8",
    )
    with pytest.raises(pack.PackError, match="outside|invalid|path"):
        pack.verify(pack_dir)

    # Missing file referenced by manifest raises PackError, not FileNotFoundError
    shas2, whole2 = pack.pack_hash({"missing.md": "hello\n"})
    (pack_dir / "pack.json").write_text(
        json.dumps({"role": "verifier", "commit": "abc1234", "files": shas2, "pack_sha256": whole2}),
        encoding="utf-8",
    )
    with pytest.raises(pack.PackError):
        pack.verify(pack_dir)


def test_parser_regression_ingest_malformed_questions_and_unhashable_fields() -> None:
    with pytest.raises(ingest.IngestError):
        ingest.parse_questions("QUESTIONS = [1 + 2\n]")
    with pytest.raises(ingest.IngestError):
        ingest.parse_questions("QUESTIONS = [foo()]\n")

    res = ingest.check_row(
        {"schema": ingest.SCHEMA, "source": ["train_quiz"], "arm": {"a": 1}, "round": 1, "seed": 0},
        path_round=1,
        path_arm="ROLE",
        path_seed=0,
        question_shingles=set(),
        allow_dev=False,
    )
    assert res is not None and res[0] == "SOURCE"

    res2 = ingest.check_row(
        {"schema": ingest.SCHEMA, "source": "train_quiz", "arm": ["ROLE"], "round": 1, "seed": 0},
        path_round=1,
        path_arm="ROLE",
        path_seed=0,
        question_shingles=set(),
        allow_dev=False,
    )
    assert res2 is not None and res2[0] == "ARM"
