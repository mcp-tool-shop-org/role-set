"""role-set: plan, cost, pack, harvest, write, readout, critic-control, ingest, store, pilot-auto, puzzle-check, rescore, critic-eval, and critic-rescore-offline."""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import sqlite3
import sys
import traceback
from pathlib import Path

from role_set import __version__, autostart, cards, defects, domains, exclusion, proven, puzzle_check, solvefirst
from role_set.cost import PROFILES, estimate
from role_set.critic_control import (
    FALSE_REFUSAL_CAP,
    answer_leg,
    cases_from_rows,
    load_rows,
    plant_errors,
    run_agreement,
    run_control,
    trait_leg,
)
from role_set.critic_eval import (
    CriticEvalConfig,
    CriticEvalError,
    CriticRescoreOfflineConfig,
    run_critic_eval,
    run_critic_rescore_offline,
)
from role_set.gates import GatesUnavailable, load_gates
from role_set.guards import (
    GuardError,
    require_grant,
    require_heartbeat,
)
from role_set.harvest import harvest
from role_set.ingest import IngestError, ingest, interview_questions
from role_set.pack import PackError, sync, verify
from role_set.plan import (
    PILOT_LESSON,
    PILOT_TWIN_LESSON,
    PlanError,
    check_plan,
    plan_apply_batch,
    plan_batch,
    plan_pilot,
    plan_pilot_twins,
)
from role_set.prompts import load_pack
from role_set.readout import readout
from role_set.rescore import RescoreConfig, RescoreError, run_rescore
from role_set.store import StoreError, StoreNotFoundError, counts, open_store, void_round
from role_set.trait_steps import TRAIT_STEPS
from role_set.write import (
    WriteConfig,
    WriteRefused,
    critic_caller,
    resolve_critic,
    trait_names_from_pack,
)
from role_set.write import run as run_write


class _CliError(Exception):
    """Structured CLI refusal carrying machine-readable code, message, hint, and exit code."""

    def __init__(self, code: str, message: str, hint: str, *, exit_code: int = 2) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.exit_code = exit_code


@functools.lru_cache(maxsize=1)
def _error_map() -> dict[type[BaseException], tuple[str, str]]:
    """Map every domain and input exception type to (error_code, recovery_hint)."""

    from role_set.assemble import AssemblyError
    from role_set.defects import DefectError
    from role_set.domains import DomainTableError
    from role_set.exclusion import ExclusionError
    from role_set.exemplars import ExemplarError
    from role_set.gates import ModelsMissing
    from role_set.generate.build import BuildError
    from role_set.generate.select import SelectError
    from role_set.harvest import HarvestError
    from role_set.puzzle import PuzzleError
    from role_set.runner import RunHalted
    from role_set.solvefirst import SolveFirstError
    from role_set.span import SpanError
    from role_set.stuckrule import StuckRuleError
    from role_set.transport import TransportError
    from role_set.waves import WaveError

    return {
        AssemblyError: ("ASSEMBLY_ERROR", "Inspect the item fields and schema required for this slot kind."),
        BuildError: ("GENERATOR_BUILD_ERROR", "Check generator recipe parameters, pack data, and seed bounds."),
        CriticEvalError: ("CRITIC_EVAL_ERROR", "Verify sealed items, critic pins, cards, and evaluation flags."),
        DefectError: ("DEFECT_CATALOG_ERROR", "Check the defect catalog JSONL file syntax and required fields."),
        DomainTableError: ("DOMAIN_TABLE_ERROR", "Pass a valid NAICS domain table JSON file via --domains."),
        ExclusionError: ("EXCLUSION_ERROR", "Verify --exclusion-state points to a valid exclusion-state.json file."),
        ExemplarError: ("EXEMPLAR_ERROR", "Check --exemplar-repo, --exemplar-commit, --exemplar-files, and --exemplar-exclude."),
        GatesUnavailable: ("GATES_UNAVAILABLE", "Install the pinned aspire-si-gates dependency (uv sync --frozen)."),
        GuardError: ("GUARD_REFUSED", "Check loopback endpoint, writers.json pins, --cards, --grant, and --heartbeat."),
        HarvestError: ("HARVEST_ERROR", "Check --allow-list commits, licences, and clone directories under --clones."),
        IngestError: ("INGEST_ERROR", "Verify receipts path layout, aspire-si commit, --questions-sha, and firewall rules."),
        ModelsMissing: ("MODELS_MISSING", "Provide the required model sidecar or pack inputs before running."),
        PackError: ("PACK_ERROR", "Run `role-set pack sync` or check the pack directory and manifest hashes."),
        PlanError: ("PLAN_ERROR", "Check --lessons, --seed, --domains, and --exclusion-state arguments."),
        PuzzleError: ("PUZZLE_ERROR", "Inspect the kind B puzzle model rules, entities, attributes, and sidecar."),
        RescoreError: ("RESCORE_ERROR", "Check --runs / --drafts, --pack, --writers, --cards, and critic pins."),
        RunHalted: ("RUN_HALTED", "Inspect batch-report.json and log.jsonl in the run directory for the halt reason."),
        SelectError: ("GENERATOR_SELECT_ERROR", "Adjust selector floors or supply more distinct candidate builds."),
        SolveFirstError: ("SOLVE_FIRST_ERROR", "Check solve-first pack files, domain table, and exclusion state."),
        SpanError: ("SPAN_ERROR", "Verify dated span definitions, day ordinals, and boundary owner rules."),
        StoreNotFoundError: ("STORE_NOT_FOUND", "Check --store path; run `role-set ingest` first to create the store."),
        StoreError: ("STORE_ERROR", "Verify --store points to an initialized role-set SQLite store file."),
        StuckRuleError: ("STUCK_RULE_ERROR", "Check --stuck-repo and --stuck-commit for the frozen stuck rule."),
        TransportError: ("TRANSPORT_ERROR", "Check that the loopback llama-server endpoint is reachable and healthy."),
        WaveError: ("WAVE_ERROR", "Verify --wave, --drafts, --prior-drafts, and matching wave-drafts.jsonl.sha256 seals."),
        WriteRefused: ("WRITE_REFUSED", "Check plan, pack, writers.json, --cards, pins, and grant/heartbeat flags."),
        FileNotFoundError: ("FILE_NOT_FOUND", "Check that the file or directory path exists and is spelled correctly."),
        IsADirectoryError: ("IS_A_DIRECTORY", "Pass a file path rather than a directory."),
        PermissionError: ("PERMISSION_DENIED", "Check filesystem permissions for the target path."),
        json.JSONDecodeError: ("INVALID_JSON", "Verify the input file contains valid UTF-8 JSON."),
        UnicodeDecodeError: ("INVALID_ENCODING", "Verify the input file is valid UTF-8 text."),
        sqlite3.Error: ("STORE_DB_ERROR", "Verify --store points to a readable, uncorrupted SQLite database."),
        KeyError: ("MISSING_FIELD", "Verify the input JSON object includes all required keys."),
        ValueError: ("INVALID_VALUE", "Check the command arguments and input file contents; run with --help for usage."),
        OSError: ("IO_ERROR", "Check that paths exist, disk space is available, and permissions are valid."),
    }


def _map_exception(exc: BaseException) -> tuple[str, str, str, int]:
    """Translate any exception caught at the CLI boundary into (code, message, hint, exit_code)."""

    if isinstance(exc, _CliError):
        return exc.code, exc.message, exc.hint, exc.exit_code
    table = _error_map()
    for cls in type(exc).__mro__:
        if cls in table:
            code, hint = table[cls]
            if isinstance(exc, KeyError):
                message = f"missing required field {exc}"
            else:
                message = str(exc) or cls.__name__
            return code, message, hint, 2
    detail = str(exc)
    message = f"{type(exc).__name__}: {detail}" if detail else type(exc).__name__
    return "INTERNAL_ERROR", message, "Re-run with --debug to inspect the full traceback.", 2


def _emit_error(code: str, message: str, hint: str, *, error_format: str = "text", debug: bool = False) -> None:
    clean_msg = message.strip() or code
    if error_format == "json":
        payload: dict[str, str] = {"code": code, "message": clean_msg, "hint": hint}
        if debug:
            payload["traceback"] = traceback.format_exc()
        print(json.dumps(payload), file=sys.stderr)
        return
    headline = clean_msg if clean_msg.startswith("REFUSED") else f"REFUSED: {clean_msg}"
    print(f"{headline}\ncode: {code}\nhint: {hint}", file=sys.stderr)
    if debug:
        traceback.print_exc(file=sys.stderr)

# The verifier role's lessons and their two sides. The full pack arrives with `pack sync`;
# until then the sides are the ones the hand-written batches used.
VERIFIER_SIDES = {
    "T02": ("quotes the source", "stops at the source"),
    "T03": ("exact", "equivalent is fine"),
    "T06": ("breaks it down", "knows when one step is enough"),
    # The paid pilot's trait: no injection items, where the critic is weakest (control 2026-10-11).
    "T18": ("doesn't rewrite the statement", "still quotes the deciding line"),
    # Each trait and its counterweight, as the lessons state them (pack at aspire-si 0801513).
    "T07": ("quick on the obvious", "careful on the hard"),
    "T08": ("flags advice for a person", "still gives the verdict"),
    "T09": ("same facts, same verdict", "a real difference changes the verdict"),
    "T10": ("judges the exact size", "an equivalent wording still matches"),
    "T11": ("makes acceptances earn their place", "doesn't reject by default"),
    "T12": ("checks the version and the date", "a matching version speaks to the statement"),
    "T15": ("gives the answer and stops", "takes the steps a hard case needs"),
    # The pilot's apply-twin lesson. Provenance (B9): R&D ruling 2026-10-17, Claude-written prompt text, never a target.
    # The trait is lesson 4's own opening (trait lessons draft §4, aspire-si 0801513); the counterweight is R&D-ruled,
    # not quoted from the pack, which states none: its converse, consistent with T11 and T14.
    "T04": ("says cannot_tell when the material doesn't settle it", "still commits when the material does"),
}


def _check_slot_list_fields(slots: list) -> None:
    from role_set import frames

    for s in slots:
        if domains.bears_domain(s) and not s.domain:
            raise PlanError(f"REFUSED: {s.id} is missing domain")
        if frames.framed(s.kind, s.e_type) and not s.frame:
            raise PlanError(f"REFUSED: {s.id} is missing frame")
        if s.kind == "B":
            if not s.pack or s.b_seed is None or not s.b_path:
                raise PlanError(f"REFUSED: {s.id} is missing pack, b_seed or b_path")
            if s.b_path == "solve_first" and not s.b_skeleton:
                raise PlanError(f"REFUSED: {s.id} is missing b_skeleton")


DEFAULT_DOMAINS = Path(__file__).resolve().parents[2] / "roles" / "domains" / "naics-2022.json"


def _plan(args: argparse.Namespace) -> int:
    lessons = {}
    if args.pilot or args.pilot_twins:
        # The wave pilot (R&D, 2026-10-17): its own composition, so it takes no --lessons and no --apply, and it needs
        # the domain table (a real write refuses a plan without domains). Its T04 apply twins are a second batch.
        if args.apply or args.lessons or not args.domains or (args.pilot and args.pilot_twins):
            raise _CliError(
                "PLAN_ARGS_INVALID",
                "--pilot (T02) and --pilot-twins (T04 apply) plan themselves: give --domains, one of the two, "
                "and no --lessons or --apply",
                "Pass --domains <naics-table.json> with either --pilot or --pilot-twins alone.",
            )
        args.lessons = PILOT_LESSON if args.pilot else PILOT_TWIN_LESSON
    if not args.lessons:
        raise _CliError(
            "PLAN_ARGS_INVALID",
            "--lessons is required (or --pilot)",
            "Pass comma-separated lesson ids with --lessons (e.g. --lessons T02,T03) or use --pilot.",
        )
    for name in args.lessons.split(","):
        name = name.strip()
        if name not in VERIFIER_SIDES:
            raise _CliError(
                "UNKNOWN_LESSON",
                f"no sides known for lesson {name!r}; known: {sorted(VERIFIER_SIDES)}",
                f"Choose lesson ids from: {', '.join(sorted(VERIFIER_SIDES))}.",
            )
        lessons[name] = VERIFIER_SIDES[name]
    if args.pilot:
        slots = plan_pilot(lessons, seed=args.seed, solve_first=solvefirst.SOLVE_FIRST, side_pairing=args.side_pairing)
    elif args.pilot_twins:
        slots = plan_pilot_twins(lessons, seed=args.seed, side_pairing=args.side_pairing)
    else:
        if args.apply:
            slots = plan_apply_batch(lessons, seed=args.seed, buffers=args.buffers, side_pairing=args.side_pairing)
        elif args.buffers:
            slots = (plan_batch(lessons, seed=args.seed, buffers=True, side_pairing=args.side_pairing)
                     + plan_apply_batch(lessons, seed=args.seed, buffers=True, side_pairing=args.side_pairing))
        else:
            slots = plan_batch(lessons, seed=args.seed, side_pairing=args.side_pairing)
    table = None
    domains_path = Path(args.domains) if args.domains else (DEFAULT_DOMAINS if args.buffers else None)
    if domains_path is not None:
        table = domains.load(domains_path)
        domains.assign(slots, table, seed=args.seed)
        # Kind B: a pack and a seed per slot, and the solve-first path for the structures with a generator (B3).
        packs = solvefirst.load_packs()
        prior = exclusion.load(Path(args.exclusion_state) if args.exclusion_state else None)
        solvefirst.assign(slots, packs, seed=args.seed, table=table, prior=prior.packs)
        solvefirst.lock_skeletons(slots, packs, prior=prior.skeletons)
        domains.check(slots)
        _check_slot_list_fields(slots)
    if args.pilot:
        # Reported, not enforced: twenty slots can't hold a forty-slot lesson's floors.
        figures = [_pilot_figures([s for s in slots if s.lesson == PILOT_LESSON], side_pairing=args.side_pairing)]
    elif args.pilot_twins:
        figures = []
    else:
        figures = [] if args.apply else [check_plan([s for s in slots if s.lesson == name], side_pairing=args.side_pairing) for name in lessons]
    out = {"role": args.role, "seed": args.seed, "figures": figures, "slots": [s.as_dict() for s in slots]}
    if args.side_pairing != "default":
        out["side_pairing"] = args.side_pairing
    if args.pilot or args.pilot_twins:
        out["pilot"] = True
    if table is not None:
        out["domain_table"] = table.pin()
        out["exclusion_state_sha256"] = prior.sha256
    out_path = Path(args.out)
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    if args.buffers:
        sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
        out_path.with_name(out_path.name + ".sha256").write_text(
            f"{sha}  {out_path.name}\n", encoding="utf-8", newline="\n"
        )
    for f in figures:
        print(json.dumps(f))
    print(f"wrote {len(slots)} slots to {args.out}")
    return 0


def _pilot_figures(slots: list, *, side_pairing: str = "default") -> dict:
    try:
        return {"lesson": PILOT_LESSON, "pilot": True, **check_plan(slots, side_pairing=side_pairing)}
    except PlanError as e:
        return {"lesson": PILOT_LESSON, "pilot": True, "floors_not_met": str(e)}


def _cost(args: argparse.Namespace) -> int:
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    if not isinstance(plan, dict) or not isinstance(plan.get("slots"), list):
        raise _CliError(
            "INVALID_PLAN",
            f"plan file {args.plan} must be a JSON object with a 'slots' list",
            "Generate a valid plan first with `role-set plan`.",
        )
    est = estimate(len(plan["slots"]), args.profile, attempts=args.attempts, critic_on_pod=args.critic_on_pod)
    print(json.dumps(est.as_dict()))
    return 0


def _readout(args: argparse.Namespace) -> int:
    run_dir = Path(args.run)
    if not (run_dir / "batch-report.json").exists():
        raise _CliError(
            "BATCH_REPORT_MISSING",
            f"no batch-report.json in {run_dir.name}",
            "Pass a completed run directory containing batch-report.json (for mock runs, <out>/mock).",
        )
    path = Path(args.catalog) if args.catalog else defects.find()
    catalog = defects.load(path) if path else None
    data, md = readout(run_dir, [Path(p) for p in (args.compare or [])], catalog)
    out = Path(args.out) if args.out else run_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "readout.json").write_text(json.dumps(data, indent=1), encoding="utf-8", newline="\n")
    (out / "readout.md").write_text(md, encoding="utf-8", newline="\n")
    print(md)
    return 0


def _closed_form_arg(text: str | None) -> dict | None:
    """--closed-form: a JSON object of the gates' closed-form settings (carry, share, distractor_max,
    distractor_margin, span, exempt_keyed_key_points). The gates check the values; this only parses the object."""

    if not text:
        return None
    try:
        value = json.loads(text)
    except json.JSONDecodeError as e:
        raise argparse.ArgumentTypeError(f"--closed-form is not JSON: {e}") from None
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("--closed-form must be a JSON object, e.g. '{\"carry\": \"either\"}'")
    return value


def _bool_flag_arg(text: str | bool) -> bool:
    if isinstance(text, bool):
        return text
    v = str(text).strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"must be true/false (or 1/0), got {text!r}")


def _write(args: argparse.Namespace) -> int:
    cfg = WriteConfig(
        plan=Path(args.plan), pack=Path(args.pack), out=Path(args.out), endpoint=args.endpoint, model=args.model,
        writers_file=Path(args.writers), cards=Path(args.cards) if args.cards else None, critic_endpoint=args.critic_endpoint, critic_model=args.critic_model,
        grant=args.grant, heartbeat=Path(args.heartbeat) if args.heartbeat else None, concurrency=args.concurrency,
        mock=args.mock, no_critic=args.no_critic,
        pool=Path(args.pool) if args.pool else None,
        exemplar_repo=Path(args.exemplar_repo) if args.exemplar_repo else None,
        exemplar_commit=args.exemplar_commit, exemplar_files=tuple(args.exemplar_files or ()),
        exemplar_exclude=Path(args.exemplar_exclude) if args.exemplar_exclude else None,
        stuck_repo=Path(args.stuck_repo) if args.stuck_repo else None, stuck_commit=args.stuck_commit,
        stop_after_minutes=args.stop_after_minutes, closed_form=args.closed_form,
        training=tuple(Path(t) for t in args.training),
        partition=args.partition, machine=Path(args.machine) if args.machine else None,
        writer_gguf_sha256=args.writer_gguf_sha256, critic_gguf_sha256=args.critic_gguf_sha256,
        server_sha256=args.llama_server_sha256, wave=args.wave, drafts=Path(args.drafts) if args.drafts else None,
        prior_drafts=Path(args.prior_drafts) if args.prior_drafts else None,
        call_journal=Path(args.call_journal) if args.call_journal else None,
        reuse_calls=Path(args.reuse_calls) if args.reuse_calls else None,
        exclusion_state=Path(args.exclusion_state) if args.exclusion_state else None,
        critique_scope=args.critique_scope,
        cannot_tell_construction=args.cannot_tell_construction,
        domain_scope=args.domain_scope,
        side_pairing=args.side_pairing,
        post_refusal_span=args.post_refusal_span,
        verdict_prompt=args.verdict_prompt,
    )
    result = run_write(cfg)
    print(json.dumps(result))
    return 2 if result["halted"] else 0


def _pack_sync(args: argparse.Namespace) -> int:
    m = sync(Path(args.repo), args.commit, Path(args.out), role=args.role)
    print(json.dumps({"role": m.role, "commit": m.commit, "files": len(m.files), "pack_sha256": m.pack_sha256}))
    return 0


def _pack_verify(args: argparse.Namespace) -> int:
    m = verify(Path(args.pack))
    print(json.dumps({"role": m.role, "commit": m.commit, "pack_sha256": m.pack_sha256}))
    return 0


def _ingest(args: argparse.Namespace) -> int:
    questions = interview_questions(Path(args.repo), args.commit, expected_sha_prefix=args.questions_sha)
    result = ingest(Path(args.receipts), Path(args.store), questions=questions, allow_dev=args.dev_between_stages, amendment=args.amendment)
    print(json.dumps(result.as_dict(), indent=1))
    return 2 if result.refusals else 0


def _store_status(args: argparse.Namespace) -> int:
    conn = open_store(Path(args.store), create=False)
    try:
        print(json.dumps(counts(conn)))
    finally:
        conn.close()
    return 0


def _store_void(args: argparse.Namespace) -> int:
    conn = open_store(Path(args.store), create=False)
    try:
        void_round(conn, args.round, args.reason)
        print(json.dumps(counts(conn)))
    finally:
        conn.close()
    return 0


def _critic_control(args: argparse.Namespace) -> int:
    import time

    gates = load_gates()
    listed = proven.load(Path(args.writers))
    machine = proven.load_machine(Path(args.machine) if args.machine else None)
    server = proven.require_server(listed, args.llama_server_sha256)
    if proven.needs_grant(machine):
        require_grant(args.grant, uses_card=True)
        if not args.heartbeat:
            raise GuardError("REFUSED: a step on the rig needs --heartbeat <watchdog heartbeat file>")
        require_heartbeat(Path(args.heartbeat), time.time())
    endpoint, model, c_pins = resolve_critic(listed, args.critic_model, args.critic_endpoint, args.critic_gguf_sha256,
                                             allow_comparison=True)
    card_set, card_sha = cards.load(Path(args.cards))
    c_card = cards.select(card_set, listed.critics[model], model)
    rows = load_rows([Path(p) for p in args.items])
    log: list = []
    critic = critic_caller(endpoint, model, c_card)
    who = {"critic_model": model, "critic_pins": c_pins, "critic_card": cards.pins(c_card, card_sha), "llama_server": server,
           "machine": machine, "grant": args.grant}

    if args.trait_leg or args.answer_leg:
        # The legs R&D set bars for (2026-10-11), in one grant: the trait each reviewed item teaches, three calls
        # each; and the kind-B answers, closed and compared closed.
        if args.trait_leg and not args.pack:
            raise _CliError(
                "PACK_REQUIRED",
                "--trait-leg needs --pack (the trait names come from the pack)",
                "Pass --pack <synced-pack-dir> (e.g. --pack roles/verifier) when running --trait-leg.",
            )
        out = dict(who)
        if args.trait_leg:
            trait_names = trait_names_from_pack(load_pack(Path(args.pack)))
            out["trait_leg"] = trait_leg(critic, rows, trait_names, TRAIT_STEPS, concurrency=args.concurrency, log=log.append)
            out["trait_misses"] = log
        if args.answer_leg:
            out["answer_leg"] = answer_leg(critic, rows)
        Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
        legs = [out[k] for k in ("trait_leg", "answer_leg") if k in out]
        if "trait_leg" in out:
            leg = out["trait_leg"]
            print(json.dumps({k: v for k, v in leg.items() if k not in ("confusion", "per_trait")}))
            for t, cell in leg["per_trait"].items():
                print(f"{t}: {cell['agree']}/{cell['items']} = {cell['rate']}" + (" (thin)" if cell["thin"] else ""))
        if "answer_leg" in out:
            print(json.dumps({k: v for k, v in out["answer_leg"].items() if k != "disagreements"}))
            if out["answer_leg"]["as_written_below_bar"]:
                print("NOTE: the keys closed as written fall below the bar on their own, though the combined figure is what gates")
        return 0 if all(leg["passes"] for leg in legs) else 2
    cases = cases_from_rows(rows)
    planted = plant_errors(cases, args.planted, seed=args.seed)

    report = run_control(gates, critic, cases, planted=planted, log=log.append, seed=args.critic_seed, concurrency=args.concurrency)
    out = {**who, "gates": {"version": gates.version, "sha256": gates.sha256},
           "cap": FALSE_REFUSAL_CAP, "report": report.as_dict(), "missed_plants": log}
    if args.agreement_with:
        earlier = json.loads(Path(args.agreement_with).read_text(encoding="utf-8"))
        out["agreement"] = run_agreement(earlier["report"], out["report"])
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in out["report"].items() if k not in ("false_refusal_detail", "flaw_misses")}))
    return 0 if out["report"]["usable_as_critic"] else 2


def _harvest(args: argparse.Namespace) -> int:
    allow = json.loads(Path(args.allow_list).read_text(encoding="utf-8"))
    if not isinstance(allow, dict) or not isinstance(allow.get("repos"), list):
        raise _CliError(
            "INVALID_ALLOW_LIST",
            f"allow-list {args.allow_list} must be a JSON object with a 'repos' list",
            'Pass a JSON file shaped {"repos": [{"name": "...", "commit": "..."}]}.',
        )
    report = harvest(allow["repos"], Path(args.clones), Path(args.out))
    print(json.dumps(report.as_dict(), indent=1))
    return 0 if report.excerpts else 2


def _requested_error_format(argv: list[str] | None) -> str:
    tokens = sys.argv[1:] if argv is None else list(argv)
    fmt = "text"
    for idx, tok in enumerate(tokens):
        if tok == "--":
            break
        if tok == "--error-format" and idx + 1 < len(tokens):
            if tokens[idx + 1] in ("text", "json"):
                fmt = tokens[idx + 1]
        elif tok.startswith("--error-format="):
            val = tok.split("=", 1)[1]
            if val in ("text", "json"):
                fmt = val
    return fmt


class _StructuredArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that emits structured JSON errors when --error-format=json is requested."""

    def __init__(self, *args, error_format: str = "text", **kwargs) -> None:
        self._error_format = error_format
        super().__init__(*args, **kwargs)

    def error(self, message: str):
        if self._error_format == "json":
            _emit_error(
                "INVALID_ARGS",
                message,
                "Run `role-set --help` to see valid commands and flags.",
                error_format="json",
            )
            self.exit(2)
        super().error(message)


def _global_flags_parent() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--error-format",
        choices=("text", "json"),
        default=argparse.SUPPRESS,
        help="format for CLI errors on stderr: 'text' (default) or 'json'",
    )
    common.add_argument(
        "--debug",
        action="store_true",
        default=argparse.SUPPRESS,
        help="include the full Python traceback on stderr when a command fails",
    )
    return common


def build_parser(*, error_format: str = "text") -> argparse.ArgumentParser:
    common = _global_flags_parent()

    class _BoundParser(_StructuredArgumentParser):
        def __init__(self, *args, **kwargs) -> None:
            kwargs.setdefault("error_format", error_format)
            super().__init__(*args, **kwargs)

    p = _BoundParser(prog="role-set", description=__doc__)
    p.add_argument("--version", action="version", version=f"role-set {__version__}")
    p.add_argument(
        "--error-format",
        choices=("text", "json"),
        default="text",
        help="format for CLI errors on stderr: 'text' (default) or 'json'",
    )
    p.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="include the full Python traceback on stderr when a command fails",
    )
    sub = p.add_subparsers(dest="command", required=True, parser_class=_BoundParser)

    a = sub.add_parser("plan", parents=[common], help="fix every slot for a batch; no model call")
    a.add_argument("--role", default="verifier", help="role pack name to plan for (default: verifier)")
    a.add_argument("--lessons", "--lesson", dest="lessons", default=None, help="comma-separated lesson ids, e.g. T02,T03,T06")
    a.add_argument("--buffers", action="store_true", help="add buffer slots and deal verdicts under the buffered rule")
    a.add_argument("--pilot", action="store_true", help="the 20-slot wave pilot (T02: A4 B5 C4 D4 E3); its T04 apply twins are "
                                                        "--pilot-twins; floors reported, not enforced; write needs a trial: partition")
    a.add_argument("--pilot-twins", action="store_true", help="the pilot's 2 C and 2 D T04 apply twins, a batch of their own, "
                                                              "written after the pilot with its accepted rows as --training")
    a.add_argument("--seed", type=int, default=0, help="random seed for deterministic slot, domain, and puzzle assignment (default: 0)")
    a.add_argument("--out", default="plan.json", help="output path for the generated plan JSON (default: plan.json)")
    a.add_argument("--apply", action="store_true", help="the apply items (aspire-si#127): five C and five D per lesson, never trained")
    a.add_argument("--exclusion-state", default=None, help="earlier batches' exclusion-state.json: the skeleton floor counts them (BUILD-SPEC B4)")
    a.add_argument("--domains", default=None, help="the NAICS 2022 domain table (roles/domains/naics-2022.json): a domain per "
                                                    "slot with material and a frame per framing, by seed (BUILD-SPEC B2); a real write refuses a plan without them")
    a.add_argument("--side-pairing", choices=("default", "verdict_safe"), default="default",
                   help="side pairing for verdict-bearing slots: default or verdict_safe (item 20)")
    a.set_defaults(func=_plan)

    c = sub.add_parser("cost", parents=[common], help="pod hours and dollars for a plan; no model call")
    c.add_argument("--plan", required=True, help="plan JSON file produced by `role-set plan`")
    c.add_argument("--profile", choices=sorted(PROFILES), required=True, help="offrig hardware pricing profile to estimate against")
    c.add_argument("--attempts", type=float, default=1.5, help="expected average attempts per slot (default: 1.5)")
    c.add_argument("--critic-on-pod", action="store_true", help="include critic model cost on the pod instead of a local card")
    c.set_defaults(func=_cost)

    k = sub.add_parser("pack", help="the role pack: the humans' text at a pinned commit")
    ksub = k.add_subparsers(dest="pack_command", required=True)
    ks = ksub.add_parser("sync", parents=[common], help="fetch and split the pack from a local aspire-si clone at a commit")
    ks.add_argument("--repo", required=True, help="path to the aspire-si clone (never recorded)")
    ks.add_argument("--commit", required=True, help="the commit sha to pin")
    ks.add_argument("--role", default="verifier", help="role name to sync (default: verifier)")
    ks.add_argument("--out", default="roles/verifier", help="output directory for the synced role pack (default: roles/verifier)")
    ks.set_defaults(func=_pack_sync)
    kv = ksub.add_parser("verify", parents=[common], help="the pack on disk still hashes to its manifest")
    kv.add_argument("--pack", default="roles/verifier", help="synced role pack directory to verify (default: roles/verifier)")
    kv.set_defaults(func=_pack_verify)

    i = sub.add_parser("ingest", parents=[common], help="the trainer's receipts into the store; firewall at the door")
    i.add_argument("--receipts", required=True, help=".../stage1-train/<round>/<arm>/<seed>/receipts")
    i.add_argument("--store", required=True, help="the SQLite file (outside both repos)")
    i.add_argument("--repo", required=True, help="aspire-si clone, read only for the public interview questions")
    i.add_argument("--commit", required=True, help="the aspire-si commit the questions are read at")
    i.add_argument("--questions-sha", default="b59927e1", help="expected prefix of the questions' sha256")
    i.add_argument("--dev-between-stages", action="store_true", help="admit DEV aggregates between stages (requires --amendment)")
    i.add_argument("--amendment", default=None, help="the dated amendment that admits DEV aggregates between stages")
    i.set_defaults(func=_ingest)

    st = sub.add_parser("store", help="the store: status and voids")
    stsub = st.add_subparsers(dest="store_command", required=True)
    ss = stsub.add_parser("status", parents=[common], help="report row and ingest counts for an existing store without modifying it")
    ss.add_argument("--store", required=True, help="path to an existing SQLite store file")
    ss.set_defaults(func=_store_status)
    sv = stsub.add_parser("void", parents=[common], help="append a void for a round; readers skip it")
    sv.add_argument("--store", required=True, help="path to an existing SQLite store file")
    sv.add_argument("--round", type=int, required=True, help="round number to mark as void")
    sv.add_argument("--reason", required=True, help="short explanation recorded on the void entry")
    sv.set_defaults(func=_store_void)

    cc = sub.add_parser("critic-control", parents=[common], help="the critic's known-answer control on reviewed items plus planted errors; needs a grant")
    cc.add_argument("--items", nargs="+", required=True, help="reviewed aspire-si data files (jsonl)")
    cc.add_argument("--planted", type=int, default=20, help="number of planted-error cases to draw for the control (default: 20)")
    cc.add_argument("--seed", type=int, default=0, help="the planted-error draw")
    cc.add_argument("--critic-seed", type=int, default=0, help="the critic's sampling seed; a second run at another seed "
                                                                "measures run-to-run agreement")
    cc.add_argument("--agreement-with", default=None, help="an earlier run's output: report how often the verdicts differ, item by item")
    cc.add_argument("--critic-endpoint", required=True, help="the critic's llama-server, http://127.0.0.1:<port>/v1")
    cc.add_argument("--critic-model", required=True, help="a served name from writers.json's critics")
    cc.add_argument("--critic-gguf-sha256", required=True, help="the critic GGUF's sha256, measured by the wave script")
    cc.add_argument("--llama-server-sha256", required=True, help="the llama-server binary's sha256, measured by the wave script")
    cc.add_argument("--machine", required=True, help="the wave script's CUDA machine line (JSON)")
    cc.add_argument("--writers", default="writers.json", help="writers and critics registry file (default: writers.json)")
    cc.add_argument("--cards", required=True, help="rnd's card-values.json: the critic runs at its card's settings, as in a run")
    cc.add_argument("--grant", default=None, help="the Publisher's grant, required unless the machine line names a Colab VM or a pod")
    cc.add_argument("--heartbeat", default=None, help="the watchdog heartbeat file, required on the rig (mtime only)")
    cc.add_argument("--out", default="critic-control.json", help="output JSON path for the control report (default: critic-control.json)")
    cc.add_argument("--trait-leg", action="store_true", help="run only the trait leg: three calls per reviewed item against R&D's bar")
    cc.add_argument("--answer-leg", action="store_true", help="run the kind-B answer leg: closed answers against the reviewed keys, bar 90%%")
    cc.add_argument("--pack", help="the synced role pack (for --trait-leg's trait names)")
    cc.add_argument("--concurrency", type=int, default=1, help="parallel critic calls (match llama-server's --parallel slots)")
    cc.set_defaults(func=_critic_control)

    h = sub.add_parser("harvest", parents=[common], help="real excerpts from pinned, licence-checked repos into a local pool")
    h.add_argument("--allow-list", required=True, help='JSON: {"repos": [{"name", "commit"}]}')
    h.add_argument("--clones", required=True, help="directory holding the clones, by name (never recorded)")
    h.add_argument("--out", default="out/pool.jsonl", help="output JSONL path for harvested excerpts (default: out/pool.jsonl)")
    h.set_defaults(func=_harvest)

    w = sub.add_parser("write", parents=[common], help="the runner; paid unless --mock")
    w.add_argument("--plan", required=True, help="plan JSON file produced by `role-set plan`")
    w.add_argument("--pack", default="roles/verifier", help="synced role pack directory (default: roles/verifier)")
    w.add_argument("--out", default="out", help="base output directory; mock writes to <out>/mock, rehearsal to <out>/rehearsal (default: out)")
    w.add_argument("--endpoint", default=None, help="the writer's llama-server, http://127.0.0.1:<port>/v1 (local, or offrig's or Colab's tunnel)")
    w.add_argument("--model", default=None, help="a served name from writers.json's writers")
    w.add_argument("--writers", default="writers.json", help="writers and critics registry file (default: writers.json)")
    w.add_argument("--cards", default=None, help="rnd's experiments/local-builders/card-values.json: every writer runs at its card's "
                                                 "sampling and chat-template settings, sent whole on every call")
    w.add_argument("--writer-gguf-sha256", default=None, help="the writer GGUF's sha256, measured by the wave script")
    w.add_argument("--critic-endpoint", default=None, help="the critic's llama-server, http://127.0.0.1:<port>/v1")
    w.add_argument("--critic-model", default=None, help="a served name from writers.json's critics, of another family")
    w.add_argument("--critic-gguf-sha256", default=None, help="the critic GGUF's sha256, measured by the wave script")
    w.add_argument("--llama-server-sha256", default=None, help="the llama-server binary's sha256, measured by the wave script")
    w.add_argument("--machine", default=None, help="the wave script's CUDA machine line (JSON)")
    w.add_argument("--partition", default=None, help="production or trial:<name>; on every receipt")
    w.add_argument("--wave", choices=("inline", "write", "critique", "rewrite"), default="inline",
                   help="inline runs writer and critic together; write, critique and rewrite run one model each, with "
                        "wave-drafts.jsonl between them (BUILD-SPEC B1)")
    w.add_argument("--exclusion-state", default=None, help="earlier batches' exclusion-state.json; the run checks against their rows and "
                                                           "writes the state it leaves beside its own (BUILD-SPEC B4)")
    w.add_argument("--drafts", default=None, help="a critique or rewrite wave's input: the previous wave's wave-drafts.jsonl")
    w.add_argument("--prior-drafts", default=None, help="a rewrite only: the write wave's wave-drafts.jsonl that the critique read, "
                                                         "for drafts whose header lost the writer's card pins (one hop, checked)")
    w.add_argument("--grant", default=None, help="the Publisher's grant id, required unless the machine line names a Colab VM or a pod")
    w.add_argument("--heartbeat", default=None, help="the watchdog heartbeat file (mtime only)")
    w.add_argument("--concurrency", type=int, default=1, help="maximum concurrent in-flight model calls (default: 1)")
    w.add_argument("--mock", action="store_true", help="no model, no money; output is marked and never data")
    w.add_argument("--no-critic", action="store_true", help="dry runs only; items pass without the second reader")
    w.add_argument("--pool", default=None, help="the harvested excerpt pool (jsonl)")
    w.add_argument("--training", nargs="*", action="extend", default=[], help="for an apply plan: the whole training set's data files, each with its .models.jsonl sidecar")
    w.add_argument("--exemplar-repo", default=None, help="aspire-si clone, for approved items read at a pinned commit")
    w.add_argument("--exemplar-commit", default=None, help="commit sha in --exemplar-repo to read approved exemplars from")
    w.add_argument("--exemplar-files", nargs="*", default=None, help="merged data files, e.g. pilot-t04.jsonl batch2-t01.jsonl")
    w.add_argument("--exemplar-exclude", default=None, help="roles/<role>/exemplar-exclude.json: reviewed ids never shown as exemplars")
    w.add_argument("--stuck-repo", default=None, help="aspire-si checkout for the frozen stuck rule (default: --exemplar-repo)")
    w.add_argument("--stuck-commit", default=None, help="commit for the frozen stuck rule (default: --exemplar-commit)")
    w.add_argument("--call-journal", default=None, help="where each finished writer and critic call is journaled "
                                                         "(default: <run dir>/calls-journal.jsonl)")
    w.add_argument("--reuse-calls", default=None, help="an earlier run's call journal: a resume replays its finished calls "
                                                        "and asks the model only for the rest")
    w.add_argument("--stop-after-minutes", type=float, default=None, help="no new slot starts after this many minutes")
    w.add_argument("--closed-form", type=_closed_form_arg, default=None,
                   help="the gates' closed-form settings as JSON, e.g. '{\"carry\": \"either\"}'; unset takes the pinned gates' "
                        "defaults. Every receipt records the settings used")
    w.add_argument("--critique-scope", choices=("all", "verdict"), default="all",
                   help="all checks every slot; verdict skips A, B and written E in _critic_pass (design §11 F2)")
    w.add_argument("--cannot-tell-construction", choices=("default", "coarse_vs_sharp"), default="default",
                   help="writer-brief setting for cannot_tell construction: default or coarse_vs_sharp (item 22)")
    w.add_argument("--domain-scope", choices=("default", "framing_only"), default="default",
                   help="writer-brief setting for C/D domain scope: default or framing_only (item 23)")
    w.add_argument("--side-pairing", choices=("default", "verdict_safe"), default=None,
                   help="override the plan's side pairing for verdict-bearing slots: default or verdict_safe (item 20)")
    w.add_argument("--post-refusal-span", nargs="?", const=True, default=False, type=_bool_flag_arg,
                   help="ask the critic for the verbatim statement span and reason after a confirmed VERDICT_MISMATCH (item 24)")
    w.add_argument("--verdict-prompt", choices=("old", "defined", "exclusive"), default="old",
                   help="critic verdict-check prompt wording ('old', 'defined' or 'exclusive'; default 'old') (item 25)")
    w.set_defaults(func=_write)

    ro = sub.add_parser("readout", parents=[common], help="one run's results per lesson and kind, beside earlier runs; passing or failing")
    ro.add_argument("--run", required=True, help="the run's output directory (holding batch-report.json)")
    ro.add_argument("--compare", nargs="*", default=None, help="earlier run directories to compare with")
    ro.add_argument("--out", default=None, help="write readout.json and readout.md here (default: the run directory)")
    ro.add_argument("--catalog", default=None, help="the defect catalog whose open classes the readout lists "
                                                    "(default: roles/verifier/defects.jsonl)")
    ro.set_defaults(func=_readout)

    pa = sub.add_parser("pilot-auto", parents=[common], help="one paste for a paid pilot: wait for the lane, write, relaunch after a lost-call stop")
    pa.add_argument("port", type=int, help="the lane's port on the loopback")
    pa.add_argument("grant", help="the critic's 5090 grant")
    pa.add_argument("deadline", help="the pod's hard deadline, HH:MM UTC")
    pa.add_argument("work", help="work dir holding plan.json, pack/ and pool.jsonl; attempts go in attempt-N/")
    pa.add_argument("--serve-by", default=None, help="HH:MM UTC: give up if the lane hasn't served by then (the pod's no-serve shutdown)")
    pa.set_defaults(func=_pilot_auto)

    pc = sub.add_parser("puzzle-check", parents=[common], help="the kind B solver over reviewed data files and their .models.jsonl sidecars; "
                                             "no fact skeleton may repeat across the files given together")
    pc.add_argument("data", nargs="+", help="data files (<name>.jsonl); each sidecar is <name>.models.jsonl beside it. "
                                            "Give every file in the directory, so repeats across files are caught")
    pc.add_argument("--json", action="store_true", help="print the full report as JSON")
    pc.add_argument("--stamp", action="store_true", help="first write each sidecar line's row_sha256 from the rows as they stand")
    pc.set_defaults(func=_puzzle_check)

    rs = sub.add_parser("rescore", parents=[common], help="blind second-critic rescore of a sample of each writer arm's w0 drafts")
    rs.add_argument("--runs", nargs="+", action="extend", default=[], help="pilot-out.tar files holding arm w0 and w1 wave dirs")
    rs.add_argument("--drafts", nargs="+", action="extend", default=[], help="<arm>=<w0 wave-drafts.jsonl>,<w1 wave-drafts.jsonl>, repeatable")
    rs.add_argument("--pack", default="roles/verifier", help="synced role pack directory (default: roles/verifier)")
    rs.add_argument("--writers", default="writers.json", help="writers and critics registry file (default: writers.json)")
    rs.add_argument("--cards", default=None, help="rnd's card-values.json: the second critic runs at its card's settings")
    rs.add_argument("--critic-endpoint", default=None, help="the second critic's llama-server, http://127.0.0.1:<port>/v1")
    rs.add_argument("--critic-model", default=None, help="a served name from writers.json's critics")
    rs.add_argument("--critic-gguf-sha256", default=None, help="the second critic GGUF's sha256")
    rs.add_argument("--seed", type=int, default=0, help="seed for the within-group sample draw and the blind queue shuffle")
    rs.add_argument("--out", default="rescore", help="directory for sample-manifest.json, rescore.json and rescore-report.json")
    rs.add_argument("--mock", action="store_true", help="run with MockCritic instead of a served critic")
    rs.set_defaults(func=_rescore)

    ce = sub.add_parser("critic-eval", parents=[common], help="score every item of a sealed set with the critic's verdict and flaw checks only")
    ce.add_argument("--items", required=True, help="sealed items file (waves.read checks its .sha256 seal)")
    ce.add_argument("--pack", default=None, help="the synced role pack (optional)")
    ce.add_argument("--writers", default="writers.json", help="writers and critics registry file (default: writers.json)")
    ce.add_argument("--cards", default=None, help="rnd's card-values.json: the critic runs at its card's settings")
    ce.add_argument("--critic-endpoint", default=None, help="the critic's llama-server, http://127.0.0.1:<port>/v1")
    ce.add_argument("--critic-model", default=None, help="a served name from writers.json's critics")
    ce.add_argument("--critic-gguf-sha256", default=None, help="the critic GGUF's sha256")
    ce.add_argument("--critic-seed", type=int, default=0, help="the critic's sampling seed")
    ce.add_argument("--call-journal", default=None, help="where each finished critic call is journaled")
    ce.add_argument("--reuse-calls", default=None, help="an earlier run's call journal to replay finished calls from")
    ce.add_argument("--flaw-prompt", choices=("old", "new", "trackb"), default="old",
                    help="critic flaw-check prompt wording ('old', 'new' or 'trackb'; default 'old')")
    ce.add_argument("--verdict-prompt", choices=("old", "defined", "exclusive"), default=None,
                    help="critic verdict-check prompt wording ('old', 'defined' or 'exclusive'; default 'old', "
                         "overridden by env PIN_CRITIC_VERDICT_PROMPT when omitted)")
    ce.add_argument("--checks", choices=("all", "verdict"), default=None,
                    help="which critic checks to run ('all' or 'verdict' only; default 'all', "
                         "overridden by env PIN_CRITIC_CHECKS when omitted)")
    ce.add_argument("--flaw-votes", type=int, choices=(1, 3), default=1,
                    help="flaw check votes per kind-C item at seeds base_seed..base_seed+N-1 (1 or 3; default 1)")
    ce.add_argument("--verdict-from", default=None,
                    help="an earlier critic-eval.jsonl to reuse verdict replies from (0 verdict calls)")
    ce.add_argument("--out", default="critic-eval", help="directory for critic-eval.jsonl and critic-eval-report.json")
    ce.add_argument("--mock", action="store_true", help="run with MockCritic instead of a served critic")
    ce.set_defaults(func=_critic_eval)

    cro = sub.add_parser("critic-rescore-offline", parents=[common], help="re-score recorded critic-eval replies against any key under P0, Pc, P2 and P3")
    cro.add_argument("--eval", nargs="+", action="extend", default=[], required=True, help="one or two critic-eval.jsonl files")
    cro.add_argument("--items", default=None, help="the sealed items file")
    cro.add_argument("--keys", nargs="+", action="extend", default=[], help="alternate key file(s)")
    cro.add_argument("--out", default="critic-rescore-offline", help="directory (or .jsonl path) for offline rescore outputs")
    cro.add_argument("--mock", action="store_true", help="allow mock gates fallback when aspire-si-gates is unavailable")
    cro.set_defaults(func=_critic_rescore_offline)
    return p


def _critic_eval(args: argparse.Namespace) -> int:
    extra: dict[str, str] = {}
    if args.verdict_prompt is not None:
        extra["verdict_prompt"] = args.verdict_prompt
    if args.checks is not None:
        extra["checks"] = args.checks
    cfg = CriticEvalConfig(
        items=Path(args.items),
        pack=Path(args.pack) if args.pack else None,
        writers_file=Path(args.writers),
        cards=Path(args.cards) if args.cards else None,
        critic_endpoint=args.critic_endpoint,
        critic_model=args.critic_model,
        critic_gguf_sha256=args.critic_gguf_sha256,
        critic_seed=args.critic_seed,
        call_journal=Path(args.call_journal) if args.call_journal else None,
        reuse_calls=Path(args.reuse_calls) if args.reuse_calls else None,
        out=Path(args.out),
        mock=args.mock,
        flaw_prompt=args.flaw_prompt,
        flaw_votes=args.flaw_votes,
        verdict_from=Path(args.verdict_from) if args.verdict_from else None,
        **extra,
    )
    report = run_critic_eval(cfg)
    print(json.dumps(report))
    return 0


def _critic_rescore_offline(args: argparse.Namespace) -> int:
    cfg = CriticRescoreOfflineConfig(
        eval_files=tuple(Path(p) for p in (args.eval or ())),
        items=Path(args.items) if args.items else None,
        keys=tuple(Path(p) for p in (args.keys or ())),
        out=Path(args.out),
        mock=args.mock,
    )
    report = run_critic_rescore_offline(cfg)
    print(report["table"])
    return 0


def _rescore(args: argparse.Namespace) -> int:
    cfg = RescoreConfig(
        runs=tuple(Path(r) for r in (args.runs or ())),
        drafts=tuple(args.drafts or ()),
        pack=Path(args.pack),
        writers_file=Path(args.writers),
        cards=Path(args.cards) if args.cards else None,
        critic_endpoint=args.critic_endpoint,
        critic_model=args.critic_model,
        critic_gguf_sha256=args.critic_gguf_sha256,
        seed=args.seed,
        out=Path(args.out),
        mock=args.mock,
    )
    report = run_rescore(cfg)
    print(report["table"])
    return 0


def _puzzle_check(args) -> int:
    if args.stamp:
        for d in args.data:
            print(f"stamped {puzzle_check.stamp(Path(d))} sidecar line(s) for {Path(d).name}")
    reports = puzzle_check.refuse_repeats([puzzle_check.check_file(Path(d)) for d in args.data])
    if args.json:
        print(json.dumps(reports, indent=1, ensure_ascii=False))
    else:
        print("\n".join(puzzle_check.render(r) for r in reports))
    return 0 if all(r["ok"] for r in reports) else 1


def _pilot_auto(args) -> int:
    state = autostart.run(args.port, args.grant, args.deadline, Path(args.work), serve_by=args.serve_by)
    print(json.dumps({k: v for k, v in state.items() if k != "attempts"}))
    for a in state["attempts"]:
        print(f"{a['dir']}: {a['ended_by']}; accepted {a['accepted']} of {a['attempted']}; {a['halted'] or ''}")
    return 0 if state["attempts"] else 3


def main(argv: list[str] | None = None) -> int:
    err_fmt = _requested_error_format(argv)
    args = build_parser(error_format=err_fmt).parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:
        code, message, hint, exit_code = _map_exception(exc)
        _emit_error(code, message, hint, error_format=args.error_format, debug=args.debug)
        return exit_code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
