"""Wave G35 regression tests for short-circuit/parallel _critic_pass and incremental _spent_spans."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from role_set import runner as runner_mod
from role_set.plan import plan_apply, plan_lesson
from role_set.runner import Runner
from role_set.transport import Completion
from test_runner import PACK, SIDES, _gates, _runner


def _verdict_row_and_fields() -> tuple[dict, dict]:
    mat = "The archive vault opens on Mondays from 09:00 to 17:00."
    stmt = "The archive vault opens on Mondays and Tuesdays."
    row = {
        "id": "T02-C-01",
        "lesson": "T02",
        "kind": "C",
        "split": "train",
        "material": mat,
        "verdict": "supported",
        "deciding": [mat],
        "checker_verdict": "unsupported",
        "planted_flaw": "missed_line",
        "r10_twin": {"statement": "The archive vault opens on Mondays.", "verdict": "supported"},
        "turns": [{"user": f"Check.\n{mat}\n{stmt}", "thinking": "t", "reply": "r"}],
    }
    fields = {"statement": stmt, "checker_trace": "The checker missed line 1."}
    return row, fields


def test_critic_pass_short_circuits_on_primary_verdict_failure(tmp_path: Path) -> None:
    gates = _gates()
    slot_c = next(s for s in plan_lesson("T02", SIDES, seed=0) if s.kind == "C")
    slot_d = next(s for s in plan_lesson("T02", SIDES, seed=0) if s.kind == "D" and not s.two_turn)
    row_c, fields = _verdict_row_and_fields()
    calls_c: list[str] = []

    def spy_critic_c(messages, *, check=None, slot=None, attempt=None, **kw):
        calls_c.append(str(check))
        if check == "verdict":
            return Completion(
                text="VERDICT: cannot_tell\nDECIDING: NONE\nESCALATE: no",
                prompt_tokens=10,
                completion_tokens=6,
                model="c",
                seconds=0.01,
            )
        if check == "flaw":
            return Completion(text="FLAW: missed_line", prompt_tokens=10, completion_tokens=4, model="c", seconds=0.01)
        if check == "refusal_span":
            return Completion(
                text="SPAN: and Tuesdays\nWHY: ABSENT_FROM_MATERIAL",
                prompt_tokens=10,
                completion_tokens=6,
                model="c",
                seconds=0.01,
            )
        raise AssertionError(f"short-circuit failed on Kind C: unexpected call {check!r}")

    spy_critic_c.takes_check = True
    r_c = Runner(
        gates=gates,
        pack=PACK,
        trait_names={"T02": "goes to the source"},
        writer=None,
        critic=spy_critic_c,
        out_dir=tmp_path / "sc_c",
        post_refusal_span=True,
    )
    ref_c = r_c._critic_pass(slot_c, row_c, fields)
    assert ref_c is not None and ref_c["code"] == "VERDICT_MISMATCH"
    # Kind C keeps the single flaw check (required by rescore on refused C items) while skipping twin + 3 traits.
    assert calls_c == ["verdict", "flaw", "refusal_span"]
    assert "and Tuesdays" in ref_c["suggestion"]

    # Kind D skips ALL post-primary checks (twin_verdict + 3 trait votes) on primary verdict failure.
    row_d = {**row_c, "id": slot_d.id, "kind": "D"}
    calls_d: list[str] = []

    def spy_critic_d(messages, *, check=None, slot=None, attempt=None, **kw):
        calls_d.append(str(check))
        if check == "verdict":
            return Completion(
                text="VERDICT: cannot_tell\nDECIDING: NONE\nESCALATE: no",
                prompt_tokens=10,
                completion_tokens=6,
                model="c",
                seconds=0.01,
            )
        if check == "refusal_span":
            return Completion(
                text="SPAN: and Tuesdays\nWHY: ABSENT_FROM_MATERIAL",
                prompt_tokens=10,
                completion_tokens=6,
                model="c",
                seconds=0.01,
            )
        raise AssertionError(f"short-circuit failed on Kind D: unexpected call {check!r}")

    spy_critic_d.takes_check = True
    r_d = Runner(
        gates=gates,
        pack=PACK,
        trait_names={"T02": "goes to the source"},
        writer=None,
        critic=spy_critic_d,
        out_dir=tmp_path / "sc_d",
        post_refusal_span=True,
    )
    ref_d = r_d._critic_pass(slot_d, row_d, fields)
    assert ref_d is not None and ref_d["code"] == "VERDICT_MISMATCH"
    assert calls_d == ["verdict", "refusal_span"]


def test_critic_pass_short_circuits_on_gated_kind_b_answer_failure(tmp_path: Path) -> None:
    gates = _gates()
    slot = next(s for s in plan_lesson("T02", SIDES, seed=0) if s.kind == "B")
    row = {
        "id": slot.id,
        "lesson": slot.lesson,
        "kind": "B",
        "split": "train",
        "answer": "alpha",
        "turns": [{"user": "Solve this puzzle.", "thinking": "t", "reply": "r"}],
    }
    calls: list[str] = []

    def spy_critic(messages, *, check=None, slot=None, attempt=None, **kw):
        calls.append(str(check))
        if check == "answer":
            return Completion(text="ANSWER: beta", prompt_tokens=10, completion_tokens=4, model="c", seconds=0.01)
        raise AssertionError(f"short-circuit failed: unexpected call {check!r}")

    spy_critic.takes_check = True
    r = Runner(
        gates=gates,
        pack=PACK,
        trait_names={"T02": "goes to the source"},
        writer=None,
        critic=spy_critic,
        out_dir=tmp_path / "sc_b",
        answer_gate=True,
    )
    ref = r._critic_pass(slot, row, {})
    assert ref is not None and ref["code"] == "ANSWER_MISMATCH"
    assert calls == ["answer"]


def test_critic_pass_runs_post_primary_checks_concurrently_in_canonical_order(tmp_path: Path) -> None:
    gates = _gates()
    slot = next(s for s in plan_lesson("T02", SIDES, seed=0) if s.kind == "C")
    row, fields = _verdict_row_and_fields()
    mat = row["material"]

    barrier = threading.Barrier(5, timeout=3.0)
    active = {"now": 0, "peak": 0}
    guard = threading.Lock()

    def parallel_critic(messages, *, check=None, slot=None, attempt=None, **kw):
        if check == "verdict":
            return Completion(
                text=f"VERDICT: supported\nDECIDING: {mat}\nESCALATE: no",
                prompt_tokens=10,
                completion_tokens=6,
                model="c",
                seconds=0.01,
            )
        with guard:
            active["now"] += 1
            active["peak"] = max(active["peak"], active["now"])
        try:
            # All 5 post-primary checks (twin + flaw + 3 traits) must reach the barrier together.
            barrier.wait()
            time.sleep(0.01)
        finally:
            with guard:
                active["now"] -= 1
        if check == "twin_verdict":
            return Completion(
                text=f"VERDICT: supported\nDECIDING: {mat}\nESCALATE: no",
                prompt_tokens=10,
                completion_tokens=6,
                model="c",
                seconds=0.01,
            )
        if check == "flaw":
            return Completion(text="FLAW: missed_line", prompt_tokens=10, completion_tokens=4, model="c", seconds=0.01)
        if check == "trait":
            return Completion(
                text=f"TRAIT: T02\nCONTRASTED: none\nSEED: {attempt}",
                prompt_tokens=10,
                completion_tokens=4,
                model="c",
                seconds=0.01,
            )
        raise AssertionError(f"unexpected check {check!r}")

    parallel_critic.takes_check = True
    r = Runner(
        gates=gates,
        pack=PACK,
        trait_names={"T02": "goes to the source"},
        writer=None,
        critic=parallel_critic,
        out_dir=tmp_path / "par",
    )
    assert r._critic_pass(slot, row, fields) is None
    assert active["peak"] == 5
    recorded_checks = [entry["check"] for entry in r._critic_notes[slot.id]]
    assert recorded_checks == ["verdict", "twin_verdict", "flaw", "trait"]


def test_spent_spans_updates_incrementally_without_rescanning_accepted_rows(tmp_path: Path, monkeypatch) -> None:
    r, _, _ = _runner(tmp_path / "inc")
    slot = next(s for s in plan_lesson("T02", SIDES, seed=0) if s.kind == "D" and not s.two_turn)
    apply_slot = plan_apply("T10", SIDES, seed=0)[0]

    call_count = {"n": 0}
    orig_user_spans = runner_mod._user_spans

    def counting_user_spans(row: dict) -> set[str]:
        call_count["n"] += 1
        return orig_user_spans(row)

    monkeypatch.setattr(runner_mod, "_user_spans", counting_user_spans)

    comp = Completion(text="{}", prompt_tokens=1, completion_tokens=1, model="m", seconds=0.01)
    for i in range(5):
        row = {
            "id": f"T02-D-{i:02d}",
            "lesson": "T02",
            "kind": "D",
            "split": "train",
            "turns": [
                {
                    "user": f"Check item {i}.\nMaterial:\nThe unique harbor ledger token{i} confirms the morning tally today.",
                    "thinking": "t",
                    "reply": "r",
                }
            ],
        }
        r._accept(slot, row, comp, attempt=1)

    first_view = r._spent_spans()
    assert "unique harbor ledger token0 confirms the morning tally" in first_view
    assert "unique harbor ledger token4 confirms the morning tally" in first_view

    calls_before = call_count["n"]
    # Repeated apply checks must reuse the cached immutable view without re-shingling accepted rows.
    for _ in range(20):
        assert r._spent_spans() is first_view
    assert call_count["n"] == calls_before

    # Accepting an apply row must not invalidate or re-shingle prior training rows.
    apply_row = {
        "id": apply_slot.id,
        "lesson": apply_slot.lesson,
        "kind": "D",
        "split": "apply",
        "turns": [{"user": "Apply check.\nDistinct wording that never repeats prior spans.", "thinking": "t", "reply": "r"}],
    }
    r._accept(apply_slot, apply_row, comp, attempt=1)
    assert r._spent_spans() is first_view
    assert call_count["n"] == calls_before

    # Accepting one new training row shingles ONLY that single row.
    new_row = {
        "id": "T02-D-05",
        "lesson": "T02",
        "kind": "D",
        "split": "train",
        "turns": [
            {
                "user": "Check item 5.\nMaterial:\nThe unique harbor ledger token5 confirms the morning tally today.",
                "thinking": "t",
                "reply": "r",
            }
        ],
    }
    r._accept(slot, new_row, comp, attempt=1)
    second_view = r._spent_spans()
    assert "unique harbor ledger token5 confirms the morning tally" in second_view
    assert call_count["n"] == calls_before + 1
