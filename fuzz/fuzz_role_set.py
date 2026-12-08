"""Atheris fuzzing harness for role-set parsers, validators, and security guards.

Exercises:
- Loopback endpoint, cloud-model denial, and grant guards (`role_set.guards`)
- Card-values JSON loader and `fold_system` transform (`role_set.cards`)
- Proven writer/critic terms registry and machine-line loader (`role_set.proven`)
- Defect catalog JSONL parser (`role_set.defects`)
- NAICS domain table JSON loader (`role_set.domains`)
- Cumulative exclusion-state SHA-256 loader (`role_set.exclusion`)
- Role-pack manifest loader, traversal-safe verifier, and markdown splitters (`role_set.pack`)
- Receipt firewall (`check_row`), shingle extractor, and interview-question parser (`role_set.ingest`)
- Kind B puzzle model parser (`role_set.puzzle.parse_model`)
- Cost estimator (`role_set.cost.estimate`)
- CLI argument parser (`role_set.cli.build_parser`)
"""

from __future__ import annotations

import contextlib
import io
import json
import shlex
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

try:
    import atheris
except ImportError:  # pragma: no cover - native atheris wheel runs on Linux fuzzers
    atheris = None  # type: ignore[assignment]

if atheris is not None:  # pragma: no cover
    with atheris.instrument_imports():
        from role_set import cards, cli, cost, defects, domains, exclusion, guards, ingest, pack, proven, puzzle
else:
    from role_set import cards, cli, cost, defects, domains, exclusion, guards, ingest, pack, proven, puzzle

_MAX_INPUT_BYTES = 65_536
_ALLOWED_MODELS = ["nemotron-3.5-bolt-74b", "muse-glimmer-30b"]
_SAMPLE_QUESTIONS = [
    f"Sample interview question number {i} with enough words to form an eight word shingle span."
    for i in range(1, 13)
]
_SAMPLE_SHINGLES = set().union(*(ingest.shingles(q) for q in _SAMPLE_QUESTIONS))
_CLI_PARSER = cli.build_parser()


def _exercise_guards(text: str) -> None:
    line = text.splitlines()[0][:256] if text else ""
    try:
        accepted = guards.require_local_endpoint(line)
    except guards.GuardError:
        accepted = None
    if accepted is not None and not accepted.startswith("http://127.0.0.1:"):
        raise RuntimeError(f"require_local_endpoint accepted non-loopback URL: {accepted!r}")

    try:
        model = guards.require_model_allowed(line, _ALLOWED_MODELS)
    except guards.GuardError:
        model = None
    if model is not None and "cloud" in model.lower():
        raise RuntimeError(f"require_model_allowed accepted cloud model: {model!r}")

    try:
        guards.require_grant(line, uses_card=True)
    except guards.GuardError:
        pass

    try:
        proven.require_partition(line)
    except guards.GuardError:
        pass


def _exercise_disk_loaders(data: bytes) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)

        card_path = base / "card-values.json"
        card_path.write_bytes(data)
        try:
            loaded_cards, digest = cards.load(card_path)
        except guards.GuardError:
            loaded_cards, digest = None, ""
        if loaded_cards is not None and len(digest) != 64:
            raise RuntimeError(f"Unexpected cards digest length: {len(digest)}")

        writers_path = base / "writers.json"
        writers_path.write_bytes(data)
        try:
            proven.load(writers_path)
        except guards.GuardError:
            pass

        machine_path = base / "machine.json"
        machine_path.write_bytes(data)
        try:
            proven.load_machine(machine_path)
        except guards.GuardError:
            pass

        defects_path = base / "defects.jsonl"
        defects_path.write_bytes(data)
        try:
            defects.load(defects_path)
        except defects.DefectError:
            pass

        domains_path = base / "domains.json"
        domains_path.write_bytes(data)
        try:
            domains.load(domains_path)
        except domains.DomainTableError:
            pass

        excl_path = base / "exclusion-state.json"
        excl_path.write_bytes(data)
        try:
            exclusion.load(excl_path)
        except exclusion.ExclusionError:
            pass

        # Pack manifest & traversal-safe verify: place a canary outside pack_dir
        (base / "secret.txt").write_text("CANARY-SECRET\n", encoding="utf-8")
        pack_dir = base / "pack"
        pack_dir.mkdir()
        (pack_dir / "pack.json").write_bytes(data)
        try:
            manifest = pack.verify(pack_dir)
        except pack.PackError:
            manifest = None
        if manifest is not None:
            for name in manifest.files:
                if ".." in Path(name).parts or Path(name).is_absolute():
                    raise RuntimeError(f"pack.verify accepted traversal path: {name!r}")


def _exercise_text_parsers(text: str) -> None:
    try:
        pack.split_traits(text)
    except pack.PackError:
        pass
    try:
        pack.amendments(text)
    except pack.PackError:
        pass
    try:
        ingest.parse_questions(text)
    except ingest.IngestError:
        pass
    _ = ingest.shingles(text[:2048])

    # Exercise CLI argument parsing safely (capture argparse stdout/stderr, never dispatch)
    try:
        tokens = shlex.split(text[:256])[:12]
    except ValueError:
        tokens = []
    if tokens and not any(tok in ("-h", "--help", "--version") for tok in tokens):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                _CLI_PARSER.parse_args(tokens)
            except SystemExit:
                pass


def _exercise_decoded_json(decoded: Any) -> None:
    # Ingest firewall check_row invariants
    res = ingest.check_row(
        decoded,
        path_round=1,
        path_arm="ROLE",
        path_seed=0,
        question_shingles=_SAMPLE_SHINGLES,
        allow_dev=False,
    )
    if res is None and isinstance(decoded, dict):
        if "q" in decoded or "sitting" in decoded:
            raise RuntimeError("check_row accepted interview fields")
        for key, val in decoded.items():
            if isinstance(key, str) and key.endswith("_id") and isinstance(val, str):
                if val.startswith(("sx-", "pl-", "rv-")):
                    raise RuntimeError(f"check_row accepted held-out id {key}={val!r}")

    # Card fold_system invariant: output never retains a system-role message
    if isinstance(decoded, list) and all(
        isinstance(m, dict) and isinstance(m.get("content"), str) for m in decoded[:16]
    ):
        try:
            folded = cards.fold_system(decoded[:16])
        except guards.GuardError:
            folded = []
        if any(m.get("role") == "system" for m in folded):
            raise RuntimeError("fold_system retained a system message")

    # Cost estimator bounds
    if isinstance(decoded, dict):
        slots = decoded.get("slots")
        profile = decoded.get("profile")
        if isinstance(slots, int) and not isinstance(slots, bool) and isinstance(profile, str):
            try:
                est = cost.estimate(slots, profile)
            except ValueError:
                est = None
            if est is not None and (est.dollars < 0 or est.pod_hours < 0):
                raise RuntimeError(f"Negative cost estimate: {est!r}")

    # Kind B puzzle model parser (structured shape/rule checks)
    try:
        puzzle.parse_model(decoded)
    except (puzzle.PuzzleError, TypeError, IndexError, RecursionError):
        pass


def TestOneInput(data: bytes) -> None:
    if len(data) > _MAX_INPUT_BYTES:
        return

    text = data.decode("utf-8", errors="ignore")
    _exercise_guards(text)
    _exercise_disk_loaders(data)
    _exercise_text_parsers(text)

    try:
        decoded = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        return

    _exercise_decoded_json(decoded)


def main() -> int:  # pragma: no cover
    if atheris is None:
        print(
            "atheris is not installed in this environment; run corpus tests via pytest.",
            file=sys.stderr,
        )
        return 2
    atheris.Setup(sys.argv, TestOneInput)
    atheris.Fuzz()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
