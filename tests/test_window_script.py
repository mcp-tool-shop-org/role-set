"""scripts/colab/smoke_window.sh against a fake colab CLI (tests/fake_colab/colab), with the real mock_job.py as the
job. Linux only (bash, flock, setsid); on the rig run it in WSL: `python3 tests/test_window_script.py`.

Cases (R&D, 2026-10-17): the first exec lost and the retry runs the job; the first exec late, so two arrive and only
one job runs; an exec that never starts, twice, stalls; and the plain cases the watcher already handled."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import pytest
except ImportError:  # run as a plain script in WSL
    pytest = None

ROOT = Path(__file__).resolve().parents[1]
FAKE = ROOT / "tests" / "fake_colab"
pytestmark = pytest and pytest.mark.skipif(os.name == "nt" or not shutil.which("bash") or not shutil.which("setsid"),
                                reason="needs bash, flock and setsid (Linux)")


def _window(
    mode: str, *, extra: dict | None = None, out_name: str = "out", args: tuple = (), timeout: float = 180
) -> tuple[str, str, Path]:
    tmp = Path(tempfile.mkdtemp(prefix=f"fakewin-{mode}-"))
    binfile = tmp / "bin.dat"
    binfile.write_bytes(b"x" * 1000)
    env = {**os.environ, "PATH": f"{FAKE}:{os.environ['PATH']}", "FAKE_ST": str(tmp / "st"), "FAKE_MODE": mode,
           "PIN_OPEN_LOCK": str(tmp / "open.lock"), "PIN_GATE_MIN_DISK_GB": "0",
           "PIN_WATCH_S": "1", "PIN_STALL_FIRST_S": "6", "PIN_STALL_S": "8", "PIN_WALL_S": "120", "PIN_SESSION": "fake",
           "PIN_CAP_UNITS": "99", "PIN_CAP_MARGIN": "0.02", "PIN_DOWNLOADS": "pin-result.json", "PIN_SKIP_BINARY": "1",
           "PIN_JOB_SCRIPT": "mock_job.py", "PIN_MOCK_S": "8", "PIN_MOCK_EVERY_S": "1", "PIN_MOCK_SILENT": "1",
           # The fake card is an A100 at a live 5.30/hr, under a max rate of 6: grace 2 s + fetch 2 s + stop 5 s
           # (1 s lock + 2 x (1+1)) = 9 s at 6/hr is 0.015 units, so a margin of 0.02 fits it.
           "PIN_HIGH_MEM": "0", "PIN_MAX_RATE": "6", "PIN_RATE_POLL_S": "0",
           "PIN_GATE_SETTLE_S": "0", "PIN_STOP_SETTLE_S": "0",
           "PIN_UPLOAD_RETRY_SLEEP_S": "0", "PIN_TOKEN_UPLOAD_RETRY_SLEEP_S": "0",
           "PIN_DEADLINE_GRACE_S": "2", "PIN_FETCH_ALLOW_S": "2",
           "PIN_STOP_LOCK_TIMEOUT_S": "1", "PIN_STOP_TIMEOUT_S": "1", "PIN_KILL_GRACE_S": "1", **(extra or {})}
    out = tmp / out_name
    env.setdefault("PIN_OPEN_LOCK", str(tmp / "open.lock"))  # each case its own lock: no case waits on another's
    if env.get("PIN_GPU") == "CPU" and "PIN_MAX_RATE" not in (extra or {}):
        env.pop("PIN_MAX_RATE")  # a CPU stub needs no max rate; its margin runs at its configured rate, as before
    if env.get("PIN_GPU") == "CPU" and "PIN_HIGH_MEM" not in (extra or {}):
        env.pop("PIN_HIGH_MEM", None)
    env = {k: v for k, v in env.items() if v is not None}  # extra may drop a base setting with None
    stdout, stderr = _run_window(["bash", str(ROOT / "scripts/colab/smoke_window.sh"), *args, str(binfile), str(out)], env, timeout)
    job = (out / "job.log").read_text(encoding="utf-8") if (out / "job.log").exists() else ""
    return stdout + stderr, job, out


def _run_window(cmd: list, env: dict, timeout: float) -> tuple[str, str]:
    """The window under test in its own session. On timeout the whole process group goes, so a watcher subshell left
    holding the capture pipe can't hang the read (CI run on 96da7d6 hung 11 minutes at 97%)."""

    import signal

    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        return proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            out, err = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            out, err = "", ""
        raise AssertionError(f"the window under test ran past {timeout}s:\n{out[-3000:]}\n{err[-2000:]}") from None


def test_a_lost_first_exec_is_retried_once_and_the_job_runs():
    rig, job, out = _window("lostfirst")
    assert rig.count("EXEC NEVER STARTED") == 1, rig
    assert "STALL" not in rig and job.count("PIN_RESULT") == 1, (rig, job)
    assert (out / "pin-result.json").exists()
    assert (out.parent / "st" / "stopped_under_lock").exists()


def test_a_late_first_exec_and_its_retry_run_one_job():
    rig, job, _ = _window("late", extra={"FAKE_LATE_S": "4"})
    assert rig.count("EXEC NEVER STARTED") == 1, rig
    assert job.count("JOB ALREADY RUNNING") == 1, job  # the late one found the lock taken
    assert job.count("mock step 1\n") == 1 and job.count("PIN_RESULT") == 1, job


def test_an_exec_that_never_starts_twice_stalls():
    rig, job, _ = _window("neverstarts")
    assert rig.count("EXEC NEVER STARTED") == 1, rig  # one retry, no more
    assert "STALL (fake): job.log empty" in rig, rig


def test_a_normal_exec_is_not_retried():
    rig, job, out = _window("normal")
    assert "EXEC NEVER STARTED" not in rig and "STALL" not in rig, rig
    assert job.count("PIN_RESULT") == 1 and (out / "pin-result.json").exists()
    assert (out.parent / "st" / "stopped_under_lock").exists()


def test_a_neighbour_closing_between_rate_reads_leaves_a_gpu_rate_unread_and_refuses():
    # No fallback to a constant on a GPU card (R&D, 2026-11-06): the own rate is unread, so the window refuses and stops.
    rig, job, out = _window("neighbourclose", extra={"PIN_MOCK_S": "2"})
    assert "account rate 15.90/hr" in rig, rig
    assert "REFUSED RATE_UNREAD: own rate not stable at or above 1.0/hr after 5 polls" in rig and "own rate" not in rig.split("REFUSED")[0], rig
    assert not job and not (out.parent / "st" / "execs").exists(), rig
    assert (out.parent / "st" / "stopped_under_lock").exists() and not (out.parent / "st" / "open").exists()


def test_a_window_whose_pin_check_fails_stops_before_any_download():
    import json

    rig, job, out = _window("normal", extra={"PIN_PILOT_WRITERS": "granite-4.2-30b", "PIN_PILOT_QUANT": "granite-4.2-30b=q6k"})
    res = json.loads((out / "pin-result.json").read_text(encoding="utf-8"))
    assert res["ok"] is False and res["steps"] == 0, res
    assert "pins don't agree, nothing downloaded" in res["error"], res
    assert "mock step 1" not in job, job


def test_a_resume_tar_upload_reaches_resume_from():
    import json
    import tarfile

    tmp = Path(tempfile.mkdtemp(prefix="fakewin-resume-in-"))
    w0 = tmp / "pilot-w0"
    w0.mkdir()
    (w0 / "granite-4.2-30b.jsonl").write_text('{"type": "header"}\n', encoding="utf-8")
    (w0 / "granite-4.2-30b.jsonl.sha256").write_text("x  granite-4.2-30b.jsonl\n", encoding="utf-8")
    tar = tmp / "resume.tar"
    with tarfile.open(tar, "w") as tf:
        tf.add(w0, arcname="pilot-w0")
    rig, job, out = _window("normal", extra={"PIN_UPLOADS": str(tar), "PIN_RESUME_WAVE": "0",
                                             "PIN_RESUME_DIR": "/content/resume/pilot-w0", "PIN_MOCK_S": "2"})
    assert "uploaded resume.tar" in rig, rig
    res = json.loads((out / "pin-result.json").read_text(encoding="utf-8"))
    assert res["ok"] is True, res
    assert res["resumed_from"] == {"start_wave": 1, "arms": ["granite-4.2-30b"]}, res


def test_smoke_window_refuses_pin_stub_on_any_gpu_runtime():
    tmp = Path(tempfile.mkdtemp(prefix="fakewin-stubgpu-"))
    binfile = tmp / "bin.dat"
    binfile.write_bytes(b"x" * 100)
    for gpu in ("A100", "L4", "G4"):
        out = tmp / f"out-{gpu}"
        env = {**os.environ, "PATH": f"{FAKE}:{os.environ['PATH']}", "FAKE_ST": str(tmp / f"st-{gpu}"),
               "FAKE_MODE": "normal", "PIN_STUB": "1", "PIN_GPU": gpu}
        r = subprocess.run(["bash", str(ROOT / "scripts/colab/smoke_window.sh"), str(binfile), str(out)],
                           env=env, capture_output=True, text=True, timeout=30)
        assert r.returncode == 2, (gpu, r.returncode, r.stdout, r.stderr)
        assert "REFUSED: PIN_STUB=1 may only run on PIN_GPU=CPU" in r.stderr, r.stderr
        assert not (tmp / f"st-{gpu}" / "open").exists()
    # Unknown PIN_GPU value is refused before colab new can silently fall back to A100.
    out_bad = tmp / "out-badgpu"
    env_bad = {**os.environ, "PATH": f"{FAKE}:{os.environ['PATH']}", "FAKE_ST": str(tmp / "st-badgpu"),
               "FAKE_MODE": "normal", "PIN_GPU": "RTX_PRO_6000"}
    r_bad = subprocess.run(["bash", str(ROOT / "scripts/colab/smoke_window.sh"), str(binfile), str(out_bad)],
                           env=env_bad, capture_output=True, text=True, timeout=30)
    assert r_bad.returncode == 2
    assert "REFUSED: PIN_GPU=RTX_PRO_6000 must be A100, H100, G4, L4, T4 or CPU" in r_bad.stderr
    assert not (tmp / "st-badgpu" / "open").exists()


def test_a_late_first_exec_that_takes_the_lock_first_runs_the_only_job():
    # Argon's race: exec #1 arrives after the IDLE read and before the retry's job; the retry must wait, not stop the VM.
    rig, job, out = _window("latefirstwins", extra={"FAKE_LATE_S": "1.5", "FAKE_SECOND_DELAY_S": "2"})
    assert rig.count("EXEC NEVER STARTED") == 1, rig
    assert job.count("mock step 1\n") == 1 and job.count("PIN_RESULT") == 1, job
    assert "JOB ALREADY RUNNING: this exec waits" in job, job
    assert (out / "pin-result.json").exists() and "STALL" not in rig, rig


# ---- the VM health gate (Mike and R&D, 2026-10-18): before any upload, a bad VM is stopped and a fresh one asked for

def _gate_rows(out: Path) -> list[dict]:
    import json

    p = out / "gate.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def test_a_healthy_vm_passes_the_gate_once_and_the_job_runs():
    rig, job, out = _window("normal", extra={"FAKE_GATE": "good"})
    assert "VM gate passed (try 1)" in rig and job.count("PIN_RESULT") == 1, rig
    rows = _gate_rows(out)
    assert [r["try"] for r in rows] == [1] and rows[0]["gate"]["ok"] is True, rows


def test_a_bad_vm_and_a_dead_one_are_stopped_and_the_third_runs_the_job():
    rig, job, out = _window("normal", extra={"FAKE_GATE": "bad,dead,good", "PIN_GATE_TIMEOUT_S": "3"})
    assert "VM gate rejected try 1" in rig and "card in use" in rig, rig
    assert "VM gate rejected try 2" in rig and "died or timed out" in rig, rig
    assert "VM gate passed (try 3)" in rig and job.count("PIN_RESULT") == 1, rig
    assert [r["gate"]["ok"] for r in _gate_rows(out)] == [False, False, True]
    assert rig.count("Session terminated") >= 3  # each rejected VM stopped, then the window's own stop


def test_no_healthy_vm_in_three_tries_ends_the_window_before_any_upload_or_job():
    rig, job, out = _window("normal", extra={"FAKE_GATE": "bad,bad,bad", "PIN_UPLOADS": str(Path(__file__))})
    assert "VM GATE: no healthy A100 in 3 tries" in rig, rig
    st = out.parent / "st"
    assert not (st / "execs").exists() and not job, rig  # no job exec ever ran
    assert not (st / "vm" / "content" / Path(__file__).name).exists()  # and nothing was uploaded
    assert not (st / "open").exists()  # the last VM was stopped too
    assert len(_gate_rows(out)) == 3


def test_the_gate_gets_its_settings_and_a_cpu_window_skips_the_card_check():
    rig, job, out = _window("normal", extra={"PIN_GPU": "CPU", "PIN_GATE_MIN_DISK_GB": "224", "PIN_GATE_TRIES": "2"})
    env = (out.parent / "st" / "gate-env-1").read_text(encoding="utf-8").split()
    assert "PIN_GATE_GPU=0" in env and "PIN_GATE_MIN_DISK_GB=224" in env, env
    assert not any(e.startswith(("PIN_GATE_TRIES=", "PIN_GATE_TIMEOUT_S=")) for e in env), env  # the rig's own settings
    assert _gate_rows(out)[0]["gpu"] == "CPU"


def test_pin_gate_0_skips_the_gate():
    rig, job, out = _window("normal", extra={"PIN_GATE": "0"})
    assert not _gate_rows(out) and "VM gate" not in rig and job.count("PIN_RESULT") == 1, rig


# ---- the private GGUF repo's token (R&D, 2026-10-18): a file, read once on the VM, in nothing the window keeps

SENTINEL = "hf_" + "SENTINELneverPERSIST9f3c2a71abcdEFGHijk"  # a real token's shape, split so the source never holds it
TOKEN_SHAPE = rb"hf_[A-Za-z0-9]{30,}"  # the identity scan's pattern too (R&D, from Argon)


def test_the_token_reaches_the_job_as_a_file_and_appears_in_nothing_the_window_keeps():
    rig, job, out = _window("normal", extra={"PIN_ROLE": "pilot", "PIN_HF_TOKEN_FROM": "HF_TOKEN_GGUF_READ",
                                             "HF_TOKEN_GGUF_READ": SENTINEL})
    assert f"TOKEN FILE READ ({len(SENTINEL)} chars) and deleted" in job, job
    assert "uploaded the token file" in rig and job.count("PIN_RESULT") == 1, rig
    st = out.parent / "st"
    assert not (st / "vm" / "dev" / "shm" / "hf.token").exists()  # deleted on the VM by the job
    # Every file the window keeps or sends back: job.log, pin-result.json, gate.jsonl, smoke-window.log, and the fake
    # CLI's record of each exec's command line and env (job-<n>.sh, gate-env-<n>).
    import re

    leaks = [str(p) for p in out.parent.rglob("*") if p.is_file()
             and (SENTINEL.encode() in p.read_bytes() or re.search(TOKEN_SHAPE, p.read_bytes()))]
    assert not leaks, leaks
    assert SENTINEL not in rig


def test_a_window_naming_an_empty_token_variable_stops_before_the_job():
    rig, job, out = _window("normal", extra={"PIN_ROLE": "pilot", "PIN_HF_TOKEN_FROM": "HF_TOKEN_GGUF_READ",
                                             "HF_TOKEN_GGUF_READ": ""})
    assert "names HF_TOKEN_GGUF_READ, which is empty on the rig" in rig and not job, rig
    assert not (out.parent / "st" / "news").exists()  # before any VM was asked for


def test_each_role_sends_only_its_own_scoped_token_and_never_hf_token():
    for role, var in (("pilot", "HF_TOKEN_GGUF_WRITE"), ("prebuild", "HF_TOKEN_GGUF_READ"), ("pilot", "HF_TOKEN"),
                      ("smoke", "HF_TOKEN_GGUF_READ"), ("offrig-bench", "HF_TOKEN_GGUF_READ"),
                      ("offrig-bench", "HF_TOKEN_GGUF_WRITE"), ("offrig-bench", "HF_TOKEN"),
                      ("pilot", "HF_TOKEN_OLLAMA_PINS_READ"), ("critic-eval", "HF_TOKEN_OLLAMA_PINS_READ"),
                      ("prebuild", "HF_TOKEN_OLLAMA_PINS_READ"), ("smoke", "HF_TOKEN_OLLAMA_PINS_READ")):
        rig, job, out = _window("normal", extra={"PIN_ROLE": role, "PIN_HF_TOKEN_FROM": var, var: SENTINEL})
        assert f"may not send {var}" in rig and not job, (role, var, rig)
        assert not (out.parent / "st" / "news").exists()  # refused before any VM was asked for
    rig_ok, job_ok, out_ok = _window(
        "normal",
        extra={
            "PIN_ROLE": "offrig-bench",
            "PIN_HF_TOKEN_FROM": "HF_TOKEN_OLLAMA_PINS_READ",
            "HF_TOKEN_OLLAMA_PINS_READ": SENTINEL,
            "PIN_MOCK_S": "1",
        },
    )
    assert "uploaded the token file" in rig_ok and job_ok.count("PIN_RESULT") == 1, rig_ok
    assert not (out_ok.parent / "st" / "vm" / "dev" / "shm" / "hf.token").exists()
    assert not [str(p) for p in out_ok.parent.rglob("*") if p.is_file() and SENTINEL.encode() in p.read_bytes()]


def test_the_token_goes_only_to_the_vm_that_passed_the_gate():
    rig, job, out = _window("normal", extra={"FAKE_GATE": "bad,good", "PIN_ROLE": "pilot",
                                             "PIN_HF_TOKEN_FROM": "HF_TOKEN_GGUF_READ", "HF_TOKEN_GGUF_READ": SENTINEL})
    uploads = (out.parent / "st" / "uploads.log").read_text(encoding="utf-8").splitlines()
    assert [u for u in uploads if u.endswith("/dev/shm/hf.token")] == ["vm2 /dev/shm/hf.token"], uploads
    assert "VM gate rejected try 1" in rig and "VM gate passed (try 2)" in rig, rig
    assert not [str(p) for p in out.parent.rglob("*") if p.is_file() and SENTINEL.encode() in p.read_bytes()]


def test_a_gpu_window_with_the_gate_on_must_name_its_disk_floor():
    rig, job, out = _window("normal", extra={"PIN_GATE_MIN_DISK_GB": ""})
    assert "needs PIN_GATE_MIN_DISK_GB" in rig and not job and not (out.parent / "st" / "news").exists(), rig


def test_pin_high_mem_asks_for_the_high_memory_shape_and_stays_off_the_vm():
    rig, job, out = _window("normal", extra={"PIN_GPU": "CPU", "PIN_HIGH_MEM": "1"})
    st = out.parent / "st"
    assert "--high-mem" in (st / "new-args.log").read_text(encoding="utf-8") and job.count("PIN_RESULT") == 1, rig
    assert not any("PIN_HIGH_MEM" in p.read_text(encoding="utf-8") for p in st.glob("job-*.sh"))
    rig, job, out = _window("normal", extra={"PIN_GPU": "CPU"})
    assert "--high-mem" not in (out.parent / "st" / "new-args.log").read_text(encoding="utf-8")


# ---- the deadline and the outcome draft (R&D, 2026-10-18, after Argon's golden-path and W-A replies) ----
# The fake account rate is 5.30/hr: a cap of 0.03 with 0.0256 kept back puts the deadline ~3 s after the session opens,
# and the cap's ceiling ~20 s after it.
DEADLINE = {"PIN_CAP_UNITS": "0.03", "PIN_CAP_MARGIN": "0.0256", "PIN_MOCK_S": "30"}


def test_a_job_that_stops_at_its_deadline_returns_its_results_before_the_cap():
    import json

    rig, job, out = _window("normal", extra={**DEADLINE, "PIN_MOCK_DEADLINE": "1"})
    # The job's own result ends it: the watcher's PIN_RESULT read, or the exec returning first.
    assert "deadline " in rig and ("JOB DONE" in rig or "end=exec" in rig), rig
    assert "CAP REACHED" not in rig and "CAP CEILING" not in rig, rig
    r = json.loads((out / "pin-result.json").read_text(encoding="utf-8"))
    assert r["ok"] is False and "cut_at_deadline" in r and "DeadlineReached" in r["error"], r
    assert any(e.startswith("PIN_DEADLINE=") for e in (out.parent / "st" / "job-1.sh").read_text(encoding="utf-8")
               .replace("export ", "").split()), "PIN_DEADLINE never reached the job"


def test_a_job_that_ignores_its_deadline_is_stopped_after_the_grace():
    import re
    from datetime import datetime

    rig, job, out = _window("normal", extra={**DEADLINE, "PIN_DEADLINE_GRACE_S": "3"})  # 3 + 2 fit 17 s
    assert "CAP REACHED" in rig and "CAP CEILING" not in rig and "end=cap" in rig, rig
    # The kill waited out the grace. (The DEADLINE note is printed only if a watcher check falls inside the grace; under
    # a loaded suite the first check can come after it.)
    t = lambda pat: datetime.strptime(re.search(pat, rig).group(1), "%H:%M:%S")  # noqa: E731
    assert (t(r"CAP REACHED .* (\d\d:\d\d:\d\d)") - t(r"deadline (\d\d:\d\d:\d\d)")).total_seconds() >= 3, rig
    assert job.count("PIN_RESULT") == 0, job
    assert "PIN_DEADLINE_GRACE_S" not in (out.parent / "st" / "job-1.sh").read_text(encoding="utf-8")


def test_every_window_writes_an_outcome_draft_with_its_date_and_commit():
    import json
    import time

    rig, job, out = _window("normal", extra={"PIN_ROLESET_COMMIT": "c" * 40, "PIN_MOCK_S": "2"})
    d = json.loads((out / "outcome.draft.json").read_text(encoding="utf-8"))
    assert d["date"] == time.strftime("%Y-%m-%d", time.gmtime()) and d["commit"] == "c" * 40, d
    assert d["window"] == "out" and d["basis"] == "rate_x_runtime" and d["end"] in ("done", "exec"), d
    assert d["outcome"] is None and d["why"] is None  # the class and its why stay a person's call


def test_a_margin_that_cant_hold_the_grace_and_the_fetch_refuses_before_any_vm():
    # The defaults (an empty value takes them): grace 60 s + fetch 120 s + stop 200 s (60 s lock + 2 x 70 s) = 380 s.
    defaults = {
        "PIN_DEADLINE_GRACE_S": "",
        "PIN_FETCH_ALLOW_S": "",
        "PIN_STOP_LOCK_TIMEOUT_S": "",
        "PIN_STOP_TIMEOUT_S": "",
        "PIN_KILL_GRACE_S": "",
    }
    # A GPU window's margin is derived at its max rate, the worst case: 380 s at 5.3/hr is 0.5594, so 0.56.
    rig, job, out = _window("normal", extra={**defaults, "PIN_CAP_MARGIN": "0.3", "PIN_MAX_RATE": "5.3"})
    assert "REFUSED MARGIN_TOO_SMALL: PIN_CAP_MARGIN=0.3 is below the derived margin 0.56" in rig, rig
    assert not (out.parent / "st" / "news").exists() and not job  # no VM asked for
    rig, job, out = _window("normal", extra={**defaults, "PIN_CAP_MARGIN": "0.6", "PIN_MAX_RATE": "5.3", "PIN_MOCK_S": "2"})
    assert "REFUSED" not in rig and job.count("PIN_RESULT") == 1, rig  # 0.6 at 5.3/hr is 408 s >= 380 s
    rig, job, out = _window("normal", extra={**defaults, "PIN_CAP_MARGIN": "0.6", "PIN_MAX_RATE": "8.88"})
    assert "REFUSED MARGIN_TOO_SMALL: PIN_CAP_MARGIN=0.6 is below the derived margin 0.94" in rig, rig
    assert not (out.parent / "st" / "news").exists() and not job


def test_card_rates_refusals_and_g4_margin_check():
    tmp = Path(tempfile.mkdtemp(prefix="fakewin-cardrates-"))
    binfile = tmp / "bin.dat"
    binfile.write_bytes(b"x" * 100)
    script = str(ROOT / "scripts/colab/smoke_window.sh")

    # 1. The margin check runs at the max rate on a GPU card and at the configured stub rate on a CPU one; a neighbour
    #    closing between the rate reads refuses RATE_UNREAD on a GPU card, and a CPU stub takes its labelled configured rate.
    for gpu, high_mem, rate_str, bad_margin, bad_budget_s in (
        ("G4", "0", "8.90", "0.3", "0.94"),
        ("G4", "1", "8.90", "0.3", "0.94"),
        ("A100", "1", "8.88", "0.3", "0.94"),
        ("A100", "0", "6.73", "0.3", "0.72"),
        ("CPU", "1", "0.26", "0.01", "138"),
        ("CPU", "0", "0.08", "0.003", "135"),
    ):
        out_m = tmp / f"out-m-{gpu}-{high_mem}"
        env_m = {
            **os.environ,
            "PATH": f"{FAKE}:{os.environ['PATH']}",
            "FAKE_ST": str(tmp / f"st-m-{gpu}-{high_mem}"),
            "FAKE_MODE": "normal",
            "PIN_OPEN_LOCK": str(tmp / f"lock-m-{gpu}-{high_mem}"),
            "PIN_GATE_MIN_DISK_GB": "0",
            "PIN_GPU": gpu,
            "PIN_HIGH_MEM": high_mem,
            "PIN_CAP_MARGIN": bad_margin,
            **({} if gpu == "CPU" else {"PIN_MAX_RATE": rate_str}),
            "PIN_SKIP_BINARY": "1",  # the binary's sha check comes first and isn't what this case measures
        }
        r_m = subprocess.run(["bash", script, str(binfile), str(out_m)], env=env_m, capture_output=True, text=True, timeout=30, check=False)
        assert r_m.returncode == 2, (gpu, high_mem, r_m.returncode, r_m.stdout, r_m.stderr)
        want = (f"REFUSED: grace 60s + fetch 120s + stop 200s don't fit the margin: {bad_margin} units at {rate_str}/hr is {bad_budget_s}s"
                if gpu == "CPU" else f"REFUSED MARGIN_TOO_SMALL: PIN_CAP_MARGIN={bad_margin} is below the derived margin {bad_budget_s}")
        assert want in r_m.stderr, (
            gpu,
            high_mem,
            r_m.stderr,
        )
        assert not (tmp / f"st-m-{gpu}-{high_mem}" / "news").exists()

        rig_fb, _job_fb, out_fb = _window(
            "neighbourclose",
            extra={"PIN_GPU": gpu, "PIN_HIGH_MEM": high_mem, "PIN_MOCK_S": "1", "PIN_GATE": "0",
                   "PIN_MAX_RATE": None if gpu == "CPU" else "9.5", "PIN_CAP_MARGIN": "0.03"},
        )
        if gpu == "CPU":
            assert f"own rate {rate_str}/hr (configured_cpu" in rig_fb, (gpu, high_mem, rig_fb)
            assert (out_fb / "pin-result.json").exists()
        else:
            assert "REFUSED RATE_UNREAD" in rig_fb and not (out_fb / "pin-result.json").exists(), (gpu, high_mem, rig_fb)

    # 2. G4 margin check refuses at 0.3 (0.3 / 8.9 h = 121 s < 380 s) above and passes at 1.00 (1.00 / 8.9 h = 404 s >= 380 s)
    rig_g4_pass, job_g4_pass, out_g4_pass = _window(
        "normal",
        extra={
            "PIN_DEADLINE_GRACE_S": "",
            "PIN_FETCH_ALLOW_S": "",
            "PIN_STOP_LOCK_TIMEOUT_S": "",
            "PIN_STOP_TIMEOUT_S": "",
            "PIN_KILL_GRACE_S": "",
            "PIN_GPU": "G4",
            "PIN_MAX_RATE": "8.90",
            "PIN_CAP_MARGIN": "1.00",
            "PIN_MOCK_S": "1",
            "PIN_GATE": "0",
        },
    )
    assert "REFUSED" not in rig_g4_pass and job_g4_pass.count("PIN_RESULT") == 1, rig_g4_pass
    assert (out_g4_pass / "pin-result.json").exists()

    # 3. Cards accepted on line 12 with no measured rate (H100, L4, T4) are refused at start before asking for any VM
    for unmeasured, u_hm in (("H100", "0"), ("L4", "1"), ("T4", "0")):
        out_u = tmp / f"out-u-{unmeasured}"
        env_u = {
            **os.environ,
            "PATH": f"{FAKE}:{os.environ['PATH']}",
            "FAKE_ST": str(tmp / f"st-u-{unmeasured}"),
            "FAKE_MODE": "normal",
            "PIN_OPEN_LOCK": str(tmp / f"lock-u-{unmeasured}"),
            "PIN_GATE_MIN_DISK_GB": "0",
            "PIN_GPU": unmeasured,
            "PIN_HIGH_MEM": u_hm,
        }
        r_u = subprocess.run(["bash", script, str(binfile), str(out_u)], env=env_u, capture_output=True, text=True, timeout=30, check=False)
        assert r_u.returncode == 2, (unmeasured, r_u.returncode, r_u.stdout, r_u.stderr)
        assert f"REFUSED: PIN_GPU={unmeasured} (PIN_HIGH_MEM={u_hm}) has no measured rate yet; refuse until one is measured" in r_u.stderr, (
            unmeasured,
            r_u.stderr,
        )
        assert not (tmp / f"st-u-{unmeasured}" / "news").exists()


def test_the_stub_call_knob_never_runs_on_a_gpu_window():
    rig, job, out = _window("normal", extra={"PIN_STUB_CALL_S": "30"})  # the fake's default card: A100
    assert "REFUSED: PIN_STUB_CALL_S is a stub rung's setting; never on A100" in rig, rig
    assert not (out.parent / "st" / "news").exists() and not job


def test_smoke_window_checks_pin_server_sha256_and_binary_sha_before_spend():
    import hashlib

    tmp = Path(tempfile.mkdtemp(prefix="fakewin-bincheck-"))
    binfile = tmp / "bin.dat"
    bin_bytes = b"fake-llama-server-binary-bytes"
    binfile.write_bytes(bin_bytes)
    bin_sha = hashlib.sha256(bin_bytes).hexdigest()
    default_sha = "b4659b3fc74037deb96b2148c455753121fa21dde174d7124547e2bf9ffd37c3"
    g4_sha = "39742d8a0354d4577da8dcc9cb3a5b9f03f02593d106eff41297e952d6ebfc95"
    script = str(ROOT / "scripts/colab/smoke_window.sh")

    # 1. Refusal: malformed PIN_SERVER_SHA256 is refused before `colab new` (even when PIN_SKIP_BINARY=1)
    for idx, bad in enumerate(("", "a" * 63, "a" * 65, g4_sha.upper(), "g" + "a" * 63)):
        out_bad = tmp / f"out-bad-{idx}"
        env_bad = {
            **os.environ,
            "PATH": f"{FAKE}:{os.environ['PATH']}",
            "FAKE_ST": str(tmp / f"st-bad-{idx}"),
            "FAKE_MODE": "normal",
            "PIN_OPEN_LOCK": str(tmp / f"lock-bad-{idx}"),
            "PIN_GATE_MIN_DISK_GB": "0",
            "PIN_HIGH_MEM": "0",
            "PIN_SKIP_BINARY": "1",
            "PIN_SERVER_SHA256": bad,
        }
        r_bad = subprocess.run(["bash", script, str(binfile), str(out_bad)], env=env_bad, capture_output=True, text=True, timeout=30, check=False)
        assert r_bad.returncode == 2, (bad, r_bad.returncode, r_bad.stdout, r_bad.stderr)
        assert f"REFUSED: PIN_SERVER_SHA256={bad} must be 64 lowercase hex characters" in r_bad.stderr, r_bad.stderr
        assert not (tmp / f"st-bad-{idx}" / "news").exists()

    # 2. Refusal: when PIN_SKIP_BINARY is not 1, binary sha256 mismatch is refused before `colab new` (both default and overridden)
    for tag, env_sha, want_sha in (("default", {}, default_sha), ("override", {"PIN_SERVER_SHA256": g4_sha}, g4_sha)):
        out_mism = tmp / f"out-mism-{tag}"
        env_mism = {
            **os.environ,
            "PATH": f"{FAKE}:{os.environ['PATH']}",
            "FAKE_ST": str(tmp / f"st-mism-{tag}"),
            "FAKE_MODE": "normal",
            "PIN_OPEN_LOCK": str(tmp / f"lock-mism-{tag}"),
            "PIN_GATE_MIN_DISK_GB": "0",
            "PIN_HIGH_MEM": "0",
            "PIN_SKIP_BINARY": "0",
            **env_sha,
        }
        r_mism = subprocess.run(["bash", script, str(binfile), str(out_mism)], env=env_mism, capture_output=True, text=True, timeout=30, check=False)
        assert r_mism.returncode == 2, (tag, r_mism.returncode, r_mism.stdout, r_mism.stderr)
        assert f"REFUSED: llama-server {binfile} sha256 {bin_sha} != expected {want_sha}" in r_mism.stderr, r_mism.stderr
        assert not (tmp / f"st-mism-{tag}" / "news").exists()
        assert not (out_mism / "upload").exists()

    # 3. Pass: when sha256sum "$BIN" equals PIN_SERVER_SHA256 (with PIN_SKIP_BINARY=0), the window opens, uploads the binary, and runs the job
    default_window_bin_sha = hashlib.sha256(b"x" * 1000).hexdigest()
    rig_pass, job_pass, out_pass = _window(
        "normal",
        extra={
            "PIN_SKIP_BINARY": "0",
            "PIN_SERVER_SHA256": default_window_bin_sha,
            "PIN_MOCK_S": "1",
            "PIN_GATE": "0",
        },
    )
    assert "REFUSED" not in rig_pass and "uploaded llama-server.gz.part00" in rig_pass, rig_pass
    assert job_pass.count("PIN_RESULT") == 1 and (out_pass / "pin-result.json").exists(), job_pass


def test_offrig_bench_stub_window_uploads_binary_and_gold_and_downloads_out_tar_and_ps():
    import hashlib
    import json
    import socket
    import tarfile

    for p in (ROOT / "src", ROOT / "tests"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    from stub_llama import FAKE_OFFRIG_PY

    tmp = Path(tempfile.mkdtemp(prefix="fakewin-offrig-bench-"))
    offrig_bin = tmp / "offrig"
    offrig_bin.write_text(FAKE_OFFRIG_PY, encoding="utf-8", newline="\n")
    offrig_bin.chmod(0o755)
    bin_sha = hashlib.sha256(offrig_bin.read_bytes()).hexdigest()

    gold = tmp / "bench30.jsonl"
    gold.write_text(
        '{"id": "c-01", "claim": "West pier opens at 06:00.", "label": "unsupported", "split": "tune"}\n',
        encoding="utf-8",
        newline="\n",
    )
    gold_sha = hashlib.sha256(gold.read_bytes()).hexdigest()

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    out = tmp / "out"
    env = {
        **os.environ,
        "PATH": f"{FAKE}:{os.environ['PATH']}",
        "FAKE_ST": str(tmp / "st"),
        "FAKE_MODE": "normal",
        "PIN_OPEN_LOCK": str(tmp / "open.lock"),
        "PIN_GPU": "CPU",
        "PIN_STUB": "1",
        "PIN_ROLE": "offrig-bench",
        "PIN_JOB_SCRIPT": "pin_window.py",
        "PIN_UPLOADS": str(gold),
        "PIN_OFFRIG_SHA256": bin_sha,
        "PIN_OFFRIG_GOLD_SHA256": gold_sha,
        "PIN_OLLAMA_PORT": str(port),
        "PIN_WATCH_S": "1",
        "PIN_STALL_FIRST_S": "15",
        "PIN_STALL_S": "30",
        "PIN_WALL_S": "120",
        "PIN_SESSION": "fake",
        "PIN_CAP_UNITS": "99",
        "PIN_CAP_MARGIN": "0.01",
        "PIN_GATE_SETTLE_S": "0",
        "PIN_STOP_SETTLE_S": "0",
        "PIN_UPLOAD_RETRY_SLEEP_S": "0",
        "PIN_DEADLINE_GRACE_S": "2",
        "PIN_FETCH_ALLOW_S": "2",
        "PIN_STOP_LOCK_TIMEOUT_S": "1",
        "PIN_STOP_TIMEOUT_S": "1",
        "PIN_KILL_GRACE_S": "1",
    }
    stdout, stderr = _run_window(["bash", str(ROOT / "scripts/colab/smoke_window.sh"), str(offrig_bin), str(out)], env, 120)
    rig = stdout + stderr
    assert "uploaded offrig" in rig and "uploaded bench30.jsonl" in rig, rig
    assert not list((out / "upload").glob("llama-server.gz*"))
    assert (out / "pin-result.json").is_file(), rig
    assert (out / "offrig-bench-out.tar").is_file(), rig
    assert (out / "ps.json").is_file(), rig

    res = json.loads((out / "pin-result.json").read_text(encoding="utf-8"))
    assert res["ok"] is True and res["stub"] is True and res["role"] == "offrig-bench", res
    assert res["offrig_bench"]["verdicts_count"] == 1
    ps = json.loads((out / "ps.json").read_text(encoding="utf-8"))
    assert len(ps["models"]) == 1 and ps["models"][0]["name"] == "gemma4:31b"
    with tarfile.open(out / "offrig-bench-out.tar") as tf:
        names = set(tf.getnames())
    assert "offrig-bench/out/verdicts.jsonl" in names and "offrig-bench/smi.csv" in names


def test_update_banner_is_silenced_and_stripped_so_idle_retry_fires():
    import json

    tmp = Path(tempfile.mkdtemp(prefix="fakewin-banner-"))
    settings_path = tmp / "colab-cli" / "settings.json"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text('{"default_gpu": "A100", "enable_update_check": true}\n', encoding="utf-8")

    # Even when a banner is printed on status (`FAKE_BANNER=always`), the banner lines are stripped before `cut -c1-300`
    # so `Status: IDLE` is kept in status.log and the `EXEC NEVER STARTED` retry fires and completes the job.
    rig, job, out = _window(
        "lostfirst",
        extra={
            "COLAB_SETTINGS_FILE": str(settings_path),
            "FAKE_BANNER": "always",
            "PIN_MOCK_S": "3",
        },
    )
    saved_settings = json.loads(settings_path.read_text(encoding="utf-8"))
    assert saved_settings["enable_update_check"] is False and saved_settings["default_gpu"] == "A100", saved_settings
    status_lines = [ln for ln in (out / "status.log").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert status_lines and all("Status:" in ln for ln in status_lines), status_lines
    assert all("[colab] A new version" not in ln for ln in status_lines), status_lines
    assert rig.count("EXEC NEVER STARTED") == 1, rig
    assert "STALL" not in rig and job.count("PIN_RESULT") == 1, (rig, job)


def test_timed_out_or_nonzero_upload_and_new_fail_under_pipefail():
    tmp = Path(tempfile.mkdtemp(prefix="fakewin-pipefail-"))
    binfile = tmp / "bin.dat"
    binfile.write_bytes(b"x" * 1000)
    upload_in = tmp / "input.txt"
    upload_in.write_text("payload\n", encoding="utf-8")

    # 1. A timed-out upload (exit 124) whose last line holds neither "fail" nor "error" must fail, never run the job.
    rig, job, out = _window(
        "normal",
        extra={
            "PIN_UPLOADS": str(upload_in),
            "FAKE_UPLOAD_MODE": "timeout_silent",
            "PIN_UPLOAD_RETRY_SLEEP_S": "1",
            "PIN_GATE": "0",
        },
    )
    assert "UPLOAD FAILED: input.txt" in rig, rig
    assert not (out.parent / "st" / "execs").exists() and not job, (rig, job)

    # 2. A failing `colab new` whose output is piped to `tail -2` must exit 2 with `no A100 assigned`.
    rig_new, job_new, out_new = _window(
        "normal",
        extra={"FAKE_NEW_FAIL": "1"},
    )
    assert "no A100 assigned" in rig_new, rig_new
    assert not (out_new.parent / "st" / "execs").exists() and not job_new, (rig_new, job_new)


def test_scrub_log_redacts_proxy_tokens_access_tokens_and_jwts_across_all_logs():
    # Split token pieces so no literal token pattern sits in the test source.
    jwt_hdr = "eyJhbGciOiJSUzI1NiIsImtpZCI6IjEifQ"
    jwt_pay = "eyJzdWIiOiJ3aW5kb3cxOGEiLCJpYXQiOjE3MDAwMDAwMDB9"
    jwt_sig = "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    fake_jwt = f"{jwt_hdr}.{jwt_pay}.{jwt_sig}"
    fake_access = "ya29.a0AfH6SMB_SECRET_ACCESS_TOKEN_998877"
    leak_line = (
        "Server error '500 Internal Server Error' for url "
        "'https://8080-gpu-a100-s-kkb-usc1b2-1a2b.prod.colab.dev/api/contents/content/input.txt"
        f"?colab-runtime-proxy-token={fake_jwt}&access_token={fake_access}'"
    )
    tmp = Path(tempfile.mkdtemp(prefix="fakewin-scrub-"))
    upload_in = tmp / "input.txt"
    upload_in.write_text("hello\n", encoding="utf-8")

    rig, job, out = _window(
        "normal",
        extra={
            "PIN_UPLOADS": str(upload_in),
            "FAKE_LEAK_URL": leak_line,
            "FAKE_UPLOAD_FAIL_ONCE": "1",
            "FAKE_DOWNLOAD_LEAK_ONCE": "1",
            "PIN_UPLOAD_RETRY_SLEEP_S": "1",
            "PIN_MOCK_S": "3",
        },
    )
    assert job.count("PIN_RESULT") == 1, (rig, job)
    assert "colab-runtime-proxy-token=[REDACTED]" in rig, rig
    assert "access_token=[REDACTED]" in rig, rig
    status_text = (out / "status.log").read_text(encoding="utf-8")
    exec_text = (out / "smoke-window.log").read_text(encoding="utf-8")
    assert "colab-runtime-proxy-token=[REDACTED]" in status_text, status_text
    assert "colab-runtime-proxy-token=[REDACTED]" in exec_text, exec_text
    for secret in (fake_jwt, jwt_pay, jwt_sig, fake_access):
        assert secret not in rig, (secret, rig)
        for p in out.rglob("*"):
            if p.is_file():
                assert secret.encode("utf-8") not in p.read_bytes(), (secret, p)


def test_rejected_gate_vms_are_counted_in_running_spend_and_deadline():
    import json
    import re

    # 1 rejected gate VM (try 1 = bad, try 2 = good): try 1 runs `sleep 15` + `vm_gate` + `colab stop` + `sleep 5` (>= 20 s).
    # Without counting rejected gate VMs, `spent` only counts the ~2 s after try 2 passed (~0.01 units at 5.30/hr).
    # With rejected gate VMs counted, the ~20 s from try 1 are booked into T_OPEN, PIN_DEADLINE, and `spent` (>= 0.03 units).
    rig, job, out = _window(
        "normal",
        extra={
            "FAKE_GATE": "bad,good",
            "PIN_GATE_SETTLE_S": "15",
            "PIN_STOP_SETTLE_S": "5",
            "PIN_MOCK_S": "2",
        },
    )
    assert "VM gate rejected try 1" in rig and "VM gate passed (try 2)" in rig, rig
    m_rej = re.search(r"rejected gate VMs: (\d+)s", rig)
    assert m_rej is not None and int(m_rej.group(1)) >= 20, rig
    rejected_s = int(m_rej.group(1))
    draft = json.loads((out / "outcome.draft.json").read_text(encoding="utf-8"))
    # 20 s of rejected VM #1 + >= 2 s of accepted VM #2 at 5.30/hr is >= 22 * 5.30 / 3600 = 0.032 units -> >= 0.03 in draft.
    assert draft["spent"] >= round(5.30 * rejected_s / 3600, 2), (draft, rejected_s)


def test_open_lock_is_released_before_vm_gate_runs_and_preserves_neighbour_rate():
    # A CPU stub: a neighbour closing between the reads leaves it its labelled configured rate (a GPU card refuses).
    rig, job, out = _window(
        "neighbourclose",
        extra={
            "PIN_GPU": "CPU",
            "FAKE_GATE": "bad,good",
            "PIN_MOCK_S": "2",
        },
    )
    st = out.parent / "st"
    new_locks = (st / "new-lock.log").read_text(encoding="utf-8").splitlines()
    gate_locks = (st / "gate-lock.log").read_text(encoding="utf-8").splitlines()
    stop_locks = (st / "stop-lock.log").read_text(encoding="utf-8").splitlines()
    assert new_locks == ["locked", "locked"], new_locks
    assert gate_locks == ["unlocked", "unlocked"], gate_locks
    assert stop_locks == ["locked", "locked"], stop_locks
    assert "own rate 0.08/hr (configured_cpu" in rig and job.count("PIN_RESULT") == 1, rig


def test_gate_jsonl_records_vm_name_zone_and_pool_from_colab_sessions_for_every_try():
    rig, job, out = _window(
        "normal",
        extra={
            "FAKE_GATE": "bad,dead,good",
            "FAKE_VM": "gpu-a100-s-kkb-usc1b2-1111,gpu-a100-s-kkb-usc1b2-2222,gpu-a100-s-kkb-usw1a1-3333",
            "PIN_GATE_TIMEOUT_S": "3",
            "PIN_MOCK_S": "2",
        },
    )
    rows = _gate_rows(out)
    assert [(r["try"], r.get("vm"), r.get("zone"), r.get("pool"), r["gate"]["ok"]) for r in rows] == [
        (1, "gpu-a100-s-kkb-usc1b2-1111", "usc1b2", "kkb", False),
        (2, "gpu-a100-s-kkb-usc1b2-2222", "usc1b2", "kkb", False),
        (3, "gpu-a100-s-kkb-usw1a1-3333", "usw1a1", "kkb", True),
    ], rows


def test_toolcount_role_uploads_toolcount_pkg_tar_and_forwards_its_sha256():
    import json

    rig, job, out = _window(
        "normal",
        extra={
            "PIN_ROLE": "toolcount",
            "PIN_STUB": "1",
            "PIN_GPU": "CPU",
            "PIN_MOCK_S": "1",
            "PIN_GATE": "0",
        },
    )
    st = out.parent / "st"
    uploads = (st / "uploads.log").read_text(encoding="utf-8").splitlines()
    assert "vm1 /content/toolcount-pkg.tar" in uploads, uploads
    assert "uploaded toolcount-pkg.tar" in rig, rig
    assert (st / "vm" / "content" / "toolcount-pkg.tar").is_file()
    job_sh = (st / "job-1.sh").read_text(encoding="utf-8")
    assert "PIN_TOOLCOUNT_PKG_SHA256=" in job_sh, job_sh
    res = json.loads((out / "pin-result.json").read_text(encoding="utf-8"))
    assert res["ok"] is True, res


def test_journal_copyback_grows_lands_whole_scrubs_tokens_and_rejects_corrupt_or_truncated_pulls():
    import json

    jwt_hdr = "eyJhbGciOiJSUzI1NiIsImtpZCI6IjEifQ"
    jwt_pay = "eyJzdWIiOiJjb3B5YmFjayIsImlhdCI6MTcwMDAwMDAwMH0"
    jwt_sig = "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    fake_jwt = f"{jwt_hdr}.{jwt_pay}.{jwt_sig}"
    fake_access = "ya29.a0AfH6SMB_COPYBACK_SECRET_TOKEN_112233"
    fake_bearer = "ya29.BEARER_SECRET_99887766"
    fake_short_hf = "hf_" + "short98765"
    leak_line = (
        "https://8080-m-s-kkb-usc1b2-1a2b.prod.colab.dev/api/contents/content/pin/toolcount/granite-4.2-8b/calls.jsonl"
        f"?colab-runtime-proxy-token={fake_jwt}&access_token={fake_access} "
        f"Authorization: Bearer {fake_bearer} token={fake_short_hf}"
    )
    hb_leak_line = (
        f"[00:00:01] HEARTBEAT toolcount model=granite-4.2-8b call=1/7 elapsed=1s "
        f"auth=Bearer {fake_bearer} hf={fake_short_hf}"
    )

    # Refuses PIN_STUB_DROP_AFTER_CALLS on any GPU window or when PIN_STUB != 1, and PIN_STUB_CALL_S when PIN_STUB != 1
    rig_refused, job_refused, out_refused = _window(
        "normal",
        extra={"PIN_GPU": "A100", "PIN_STUB_DROP_AFTER_CALLS": "3"},
    )
    assert "REFUSED: PIN_STUB_DROP_AFTER_CALLS is a stub rung's setting" in rig_refused, rig_refused
    assert not (out_refused.parent / "st" / "open").exists() and not job_refused

    rig_call_refused, job_call_refused, out_call_refused = _window(
        "normal",
        extra={"PIN_GPU": "CPU", "PIN_STUB": "0", "PIN_STUB_CALL_S": "1"},
    )
    assert "REFUSED: PIN_STUB_CALL_S is a stub rung's setting" in rig_call_refused, rig_call_refused
    assert not (out_call_refused.parent / "st" / "open").exists() and not job_call_refused

    # Run in an output directory whose name contains "fail" and "error" to verify 0.7.4's
    # `[colab] Downloaded '<remote>' to '<local>'` output does not trigger false-positive error rejection.
    rig, job, out = _window(
        "normal",
        out_name="test-fail-error-out",
        extra={
            "PIN_ROLE": "toolcount",
            "PIN_STUB": "1",
            "PIN_GPU": "CPU",
            "PIN_JOB_SCRIPT": "pin_window.py",
            "PIN_MODELS": "granite-4.2-8b",
            "PIN_HEARTBEAT_S": "0",
            "PIN_COPYBACK_S": "1",
            "PIN_WATCH_S": "1",
            "PIN_STUB_CALL_S": "1.2",
            "PIN_GATE": "0",
            "FAKE_PARTIAL_LAST_LINE_ON": "2",
            "FAKE_UNASSIGN_MID_DOWNLOAD_ON": "3",
            "FAKE_CORRUPT_COPYBACK_ON": "4",
            "FAKE_TRUNCATE_COPYBACK_ON": "5",
            "FAKE_COPYBACK_LEAK_URL": leak_line,
            "FAKE_HB_LINE": hb_leak_line,
        },
    )
    assert job.count("PIN_RESULT") == 1, (rig, job)

    cb_dir = out / "copyback" / "granite-4.2-8b"
    calls_cb = cb_dir / "calls.jsonl"
    gens_cb = cb_dir / "generations.jsonl"
    hb_cb = cb_dir / "heartbeat.txt"
    hb_top = out / "copyback" / "heartbeat.txt"
    state_cb = out / "copyback" / ".copyback.state.json"
    assert calls_cb.is_file() and gens_cb.is_file() and hb_cb.is_file() and hb_top.is_file() and state_cb.is_file()
    assert "HEARTBEAT toolcount model=granite-4.2-8b" in hb_cb.read_text(encoding="utf-8")
    assert hb_cb.read_text(encoding="utf-8") == hb_top.read_text(encoding="utf-8")
    # No leftover .part files
    assert not list((out / "copyback").rglob("*.part*"))

    # Every line in copied calls.jsonl and generations.jsonl parses as JSON with call_id (partial tail was stripped)
    copied_calls = [json.loads(ln) for ln in calls_cb.read_text(encoding="utf-8").splitlines() if ln.strip()]
    copied_gens = [json.loads(ln) for ln in gens_cb.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(copied_calls) == 7 and len(copied_gens) == 7, (len(copied_calls), len(copied_gens))
    assert all(r["call_id"] != "partial_mid_append" for r in copied_calls)

    # Verify copyback.jsonl logs every pull with time, file, bytes, lines, rc
    cb_log_1 = out / "copyback" / "copyback.jsonl"
    cb_log_2 = out / "copyback.jsonl"
    assert cb_log_1.is_file() and cb_log_2.is_file()
    assert cb_log_1.read_text(encoding="utf-8") == cb_log_2.read_text(encoding="utf-8")
    log_rows = [json.loads(ln) for ln in cb_log_1.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for r in log_rows:
        assert set(r.keys()) == {"time", "file", "bytes", "lines", "rc"}, r

    call_pulls = [r for r in log_rows if r["file"] == "granite-4.2-8b/calls.jsonl"]
    assert len(call_pulls) >= 6, call_pulls
    # Pull #1 is valid (rc == 0, lines >= 1)
    assert call_pulls[0]["rc"] == 0 and call_pulls[0]["lines"] >= 1, call_pulls
    # Pull #2 had a partial trailing line after new complete lines -> salvaged (rc == 0, lines > Pull #1)
    assert call_pulls[1]["rc"] == 0 and call_pulls[1]["lines"] > call_pulls[0]["lines"], call_pulls
    # Pull #3 (mid-download unassign, rc == 1), Pull #4 (corrupt JSON line, rc == 2), Pull #5 (truncated 1-line pull, rc == 2)
    # are all rejected and preserve Pull #2's line count and bytes
    assert call_pulls[2]["rc"] == 1 and call_pulls[2]["lines"] == call_pulls[1]["lines"], call_pulls
    assert call_pulls[3]["rc"] == 2 and call_pulls[3]["lines"] == call_pulls[1]["lines"], call_pulls
    assert call_pulls[4]["rc"] == 2 and call_pulls[4]["lines"] == call_pulls[1]["lines"], call_pulls
    # Final pull reaches all 7 lines
    assert call_pulls[-1]["rc"] == 0 and call_pulls[-1]["lines"] == 7, call_pulls

    # Proxy tokens, Bearer tokens, and short hf_ tokens are scrubbed from all kept CLI output and .copyback.state.json
    fetch_out = (out / "copyback" / ".copyback.fetch.out").read_text(encoding="utf-8")
    assert "colab-runtime-proxy-token=[REDACTED]" in fetch_out, fetch_out
    assert "access_token=[REDACTED]" in fetch_out, fetch_out
    assert "Bearer REDACTED" in fetch_out, fetch_out
    for secret in (fake_jwt, jwt_pay, jwt_sig, fake_access, fake_bearer, fake_short_hf):
        assert secret not in rig, (secret, rig)
        for p in out.rglob("*"):
            if p.is_file() and p.name != "job.log":
                assert secret.encode("utf-8") not in p.read_bytes(), (secret, p)


def test_copyback_synchronization_under_fast_writer_and_mid_call_watcher_interleaving():
    """Deterministic regression test for the copy-back synchronization races in Run 40850724572 / e4d2057 (c2dbcf4c):
    Force the bad interleavings deterministically (no real sleeps in the test):
    1. In `scripts/toolcount/runner.py`, verify `generations.jsonl` is flushed BEFORE `calls.jsonl` on every call
       (fresh and reused). At c2dbcf4c, `calls_f.flush()` ran before `gen_f.write()` / `gen_f.flush()`, so a
       `copyback_journals` pull (or `PIN_STUB_DROP_AFTER_CALLS` / `FAKE_DROP_SESSION_AT_CALLS` trigger) immediately
       after `calls_f.flush()` saw `N` lines in `calls.jsonl` and `N - 1` lines in `generations.jsonl`.
       Here we intercept `calls.jsonl` flushes in `run_model_window` with a controlled wrapper and assert that at the
       exact moment each line of `calls.jsonl` is flushed, `generations.jsonl` on disk already has the matching line count.
    2. In `scripts/colab/smoke_window.sh` and `tests/fake_colab/colab`:
       a. When `copyback_journals` runs after `=== granite-4.2-8b ===` appears in `job.log` but before `calls.jsonl`
          exists on the VM (`[colab] Download failed: /content/pin/toolcount/granite-4.2-8b/calls.jsonl`), `copyback_journals`
          must skip the not-yet-created file rather than logging `bytes: 0, lines: 0, rc: 1` as Pull #1.
       b. When all 7 VM call lines finish before the watcher's first `copyback_journals` pull (`PIN_STUB_CALL_S=0`),
          Pull #2 (`FAKE_PARTIAL_LAST_LINE_ON=2`) must still have new complete lines after Pull #1 (`rc=0, lines > call_pulls[0]['lines']`)
          rather than failing with `rc=2` because Pull #1 already consumed all 7 lines.
    """
    import json
    import tempfile

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    if str(ROOT / "scripts" / "toolcount") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts" / "toolcount"))
    if str(ROOT / "scripts" / "colab") not in sys.path:
        sys.path.insert(0, str(ROOT / "scripts" / "colab"))
    import gen_registry
    import compass_lists
    import runner as tc_runner

    with tempfile.TemporaryDirectory(prefix="tc-order-") as td:
        td_p = Path(td)
        r0_dir = td_p / "r0"
        out_tc = td_p / "out"
        gen_registry.generate_all(out_dir=r0_dir, seed=20261028)
        compass_lists.write_compass_artifacts(r0_dir=r0_dir, out_dir=r0_dir, seed=20261028, embedder_mode="fake")
        items_data = json.loads((r0_dir / "items.json").read_text(encoding="utf-8"))
        stub_sched = tc_runner.build_r1_stub_schedule(items_data)[:3]

        calls_path = out_tc / "calls.jsonl"
        gens_path = out_tc / "generations.jsonl"
        observed_counts: list[tuple[int, int]] = []
        orig_open = Path.open

        def wrapped_open(self_path: Path, mode: str = "r", *args, **kwargs):
            fh = orig_open(self_path, mode, *args, **kwargs)
            if self_path == calls_path and "w" in mode:
                orig_flush = fh.flush

                class _FlushObserver:
                    def __init__(self, inner):
                        self._inner = inner

                    def write(self, s):
                        return self._inner.write(s)

                    def flush(self):
                        res = orig_flush()
                        c_lines = (
                            len([ln for ln in calls_path.read_text(encoding="utf-8").splitlines() if ln.strip()])
                            if calls_path.is_file()
                            else 0
                        )
                        g_lines = (
                            len([ln for ln in gens_path.read_text(encoding="utf-8").splitlines() if ln.strip()])
                            if gens_path.is_file()
                            else 0
                        )
                        if c_lines > 0:
                            observed_counts.append((c_lines, g_lines))
                        return res

                    def __enter__(self):
                        self._inner.__enter__()
                        return self

                    def __exit__(self, *exc):
                        return self._inner.__exit__(*exc)

                    def __getattr__(self, name):
                        return getattr(self._inner, name)

                return _FlushObserver(fh)
            return fh

        Path.open = wrapped_open  # type: ignore[method-assign]
        try:
            with tc_runner.StubToolCountServer() as srv:
                tc_runner.run_model_window(
                    endpoint_url=srv.base_url,
                    model_name="granite-4.2-8b",
                    r0_dir=r0_dir,
                    out_dir=out_tc,
                    half="H1",
                    seed=20261028,
                    schedule_override=stub_sched,
                    machine_line="stub",
                )
        finally:
            Path.open = orig_open  # type: ignore[method-assign]

        assert observed_counts == [(1, 1), (2, 2), (3, 3)], (
            f"generations.jsonl lagged behind calls.jsonl at calls_f.flush(): {observed_counts}"
        )

        # Also verify the reuse path (`call_id in reused_map`) flushes generations.jsonl before calls.jsonl
        out_reused = td_p / "out-reused"
        calls_reused_path = out_reused / "calls.jsonl"
        gens_reused_path = out_reused / "generations.jsonl"
        observed_reused_counts: list[tuple[int, int]] = []

        def wrapped_open_reused(self_path: Path, mode: str = "r", *args, **kwargs):
            fh = orig_open(self_path, mode, *args, **kwargs)
            if self_path == calls_reused_path and "w" in mode:
                orig_flush = fh.flush

                class _ReusedFlushObserver:
                    def __init__(self, inner):
                        self._inner = inner

                    def write(self, s):
                        return self._inner.write(s)

                    def flush(self):
                        res = orig_flush()
                        c_lines = (
                            len([ln for ln in calls_reused_path.read_text(encoding="utf-8").splitlines() if ln.strip()])
                            if calls_reused_path.is_file()
                            else 0
                        )
                        g_lines = (
                            len([ln for ln in gens_reused_path.read_text(encoding="utf-8").splitlines() if ln.strip()])
                            if gens_reused_path.is_file()
                            else 0
                        )
                        if c_lines > 0:
                            observed_reused_counts.append((c_lines, g_lines))
                        return res

                    def __enter__(self):
                        self._inner.__enter__()
                        return self

                    def __exit__(self, *exc):
                        return self._inner.__exit__(*exc)

                    def __getattr__(self, name):
                        return getattr(self._inner, name)

                return _ReusedFlushObserver(fh)
            return fh

        Path.open = wrapped_open_reused  # type: ignore[method-assign]
        try:
            with tc_runner.StubToolCountServer() as srv:
                tc_runner.run_model_window(
                    endpoint_url=srv.base_url,
                    model_name="granite-4.2-8b",
                    r0_dir=r0_dir,
                    out_dir=out_reused,
                    half="H1",
                    seed=20261028,
                    resume_calls_dir=out_tc,
                    schedule_override=stub_sched,
                    machine_line="stub",
                )
        finally:
            Path.open = orig_open  # type: ignore[method-assign]

        assert observed_reused_counts == [(1, 1), (2, 2), (3, 3)], (
            f"reused generations.jsonl lagged behind calls.jsonl at calls_f.flush(): {observed_reused_counts}"
        )

    rig, job, out = _window(
        "normal",
        extra={
            "PIN_ROLE": "toolcount",
            "PIN_STUB": "1",
            "PIN_GPU": "CPU",
            "PIN_JOB_SCRIPT": "pin_window.py",
            "PIN_MODELS": "granite-4.2-8b",
            "PIN_HEARTBEAT_S": "0",
            "PIN_COPYBACK_S": "1",
            "PIN_WATCH_S": "1",
            "PIN_GATE": "0",
            "FAKE_EXEC_HANG_AFTER_DONE_S": "10",
            "FAKE_PARTIAL_LAST_LINE_ON": "2",
            "FAKE_UNASSIGN_MID_DOWNLOAD_ON": "3",
            "FAKE_CORRUPT_COPYBACK_ON": "4",
            "FAKE_TRUNCATE_COPYBACK_ON": "5",
        },
    )
    assert job.count("PIN_RESULT") == 1, (rig, job)
    cb_log = out / "copyback" / "copyback.jsonl"
    assert cb_log.is_file(), rig
    log_rows = [json.loads(ln) for ln in cb_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    call_pulls = [r for r in log_rows if r["file"] == "granite-4.2-8b/calls.jsonl"]
    gen_pulls = [r for r in log_rows if r["file"] == "granite-4.2-8b/generations.jsonl"]
    assert len(call_pulls) >= 6, call_pulls
    assert call_pulls[0]["rc"] == 0 and call_pulls[0]["lines"] >= 1, call_pulls
    assert call_pulls[1]["rc"] == 0 and call_pulls[1]["lines"] > call_pulls[0]["lines"], call_pulls
    assert call_pulls[2]["rc"] == 1 and call_pulls[2]["lines"] == call_pulls[1]["lines"], call_pulls
    assert call_pulls[3]["rc"] == 2 and call_pulls[3]["lines"] == call_pulls[1]["lines"], call_pulls
    assert call_pulls[4]["rc"] == 2 and call_pulls[4]["lines"] == call_pulls[1]["lines"], call_pulls
    assert call_pulls[-1]["rc"] == 0 and call_pulls[-1]["lines"] == 7, call_pulls
    assert gen_pulls[-1]["rc"] == 0 and gen_pulls[-1]["lines"] == 7, gen_pulls

    # 3. In tests/fake_colab/colab, FAKE_DROP_AFTER_COPYBACKS=1 must not drop the session when generations.jsonl
    #    has already been flushed while calls.jsonl is still empty or not yet committed in <out>/copyback/<model>/.
    with tempfile.TemporaryDirectory(prefix="cb-drop-sync-") as td_drop:
        td_dp = Path(td_drop)
        st_dir = td_dp / "st"
        vm_model = st_dir / "vm" / "content" / "pin" / "toolcount" / "granite-4.2-8b"
        cb_model = td_dp / "copyback" / "granite-4.2-8b"
        st_dir.mkdir(parents=True)
        vm_model.mkdir(parents=True)
        cb_model.mkdir(parents=True)
        (st_dir / "open").write_text("", encoding="utf-8")
        (vm_model / "calls.jsonl").write_text("", encoding="utf-8")
        (vm_model / "generations.jsonl").write_text('{"call_id": "c1"}\n', encoding="utf-8")

        drop_env = {**os.environ, "FAKE_ST": str(st_dir), "FAKE_DROP_AFTER_COPYBACKS": "1"}
        r_c1 = subprocess.run(
            [str(FAKE / "colab"), "download", "-s", "fake", "/content/pin/toolcount/granite-4.2-8b/calls.jsonl", str(cb_model / "calls.jsonl.part.1")],
            env=drop_env, capture_output=True, text=True, timeout=10,
        )
        assert r_c1.returncode == 1, r_c1.stdout + r_c1.stderr
        r_g1 = subprocess.run(
            [str(FAKE / "colab"), "download", "-s", "fake", "/content/pin/toolcount/granite-4.2-8b/generations.jsonl", str(cb_model / "generations.jsonl.part.1")],
            env=drop_env, capture_output=True, text=True, timeout=10,
        )
        assert r_g1.returncode == 0, r_g1.stdout + r_g1.stderr
        assert (st_dir / "open").is_file() and not (st_dir / "unassigned").exists()

        # Once calls.jsonl is flushed, downloaded, and committed locally, the next generations.jsonl pull drops.
        (vm_model / "calls.jsonl").write_text('{"call_id": "c1"}\n', encoding="utf-8")
        r_c2 = subprocess.run(
            [str(FAKE / "colab"), "download", "-s", "fake", "/content/pin/toolcount/granite-4.2-8b/calls.jsonl", str(cb_model / "calls.jsonl.part.2")],
            env=drop_env, capture_output=True, text=True, timeout=10,
        )
        assert r_c2.returncode == 0, r_c2.stdout + r_c2.stderr
        (cb_model / "calls.jsonl.part.2").replace(cb_model / "calls.jsonl")
        r_g2 = subprocess.run(
            [str(FAKE / "colab"), "download", "-s", "fake", "/content/pin/toolcount/granite-4.2-8b/generations.jsonl", str(cb_model / "generations.jsonl.part.2")],
            env=drop_env, capture_output=True, text=True, timeout=10,
        )
        assert r_g2.returncode == 0, r_g2.stdout + r_g2.stderr
        assert not (st_dir / "open").exists() and (st_dir / "unassigned").is_file()



def test_journal_copyback_survives_midrun_session_drop_and_resumes_byte_identically():
    import json

    seed = "20261028"
    # 1. Uninterrupted reference run (all 7 R1 stub calls for seed 20261028)
    rig_ref, job_ref, out_ref = _window(
        "normal",
        extra={
            "PIN_ROLE": "toolcount",
            "PIN_STUB": "1",
            "PIN_GPU": "CPU",
            "PIN_JOB_SCRIPT": "pin_window.py",
            "PIN_MODELS": "granite-4.2-8b",
            "PIN_TOOLCOUNT_SEED": seed,
            "PIN_COPYBACK_S": "0",
            "PIN_WATCH_S": "1",
            "PIN_GATE": "0",
            "PIN_DOWNLOADS": "pin-result.json calls.jsonl generations.jsonl",
        },
    )
    assert job_ref.count("PIN_RESULT") == 1, (rig_ref, job_ref)
    ref_pin = json.loads((out_ref / "pin-result.json").read_text(encoding="utf-8"))
    assert ref_pin["machine"]["cores"] == 2 and ref_pin["machine"]["disk_free_gb"] == 100.0, ref_pin["machine"]
    ref_calls_bytes = (out_ref / "calls.jsonl").read_bytes()
    ref_gens_bytes = (out_ref / "generations.jsonl").read_bytes()
    ref_calls_lines = ref_calls_bytes.decode("utf-8").splitlines()
    assert len(ref_calls_lines) == 7

    # 2. Dropped session mid-run after N=3 calls are copied back
    rig_drop, job_drop, out_drop = _window(
        "normal",
        extra={
            "PIN_ROLE": "toolcount",
            "PIN_STUB": "1",
            "PIN_GPU": "CPU",
            "PIN_JOB_SCRIPT": "pin_window.py",
            "PIN_MODELS": "granite-4.2-8b",
            "PIN_TOOLCOUNT_SEED": seed,
            "PIN_HEARTBEAT_S": "0",
            "PIN_COPYBACK_S": "1",
            "PIN_WATCH_S": "1",
            "PIN_STUB_CALL_S": "0.35",
            "PIN_STUB_DROP_AFTER_CALLS": "3",
            "PIN_GATE": "0",
        },
    )
    assert "SESSION GONE" in rig_drop, rig_drop
    assert (out_drop / ".end").read_text(encoding="utf-8").strip() == "gone"
    draft_drop = json.loads((out_drop / "outcome.draft.json").read_text(encoding="utf-8"))
    assert draft_drop["end"] == "gone", draft_drop

    cb_calls = out_drop / "copyback" / "granite-4.2-8b" / "calls.jsonl"
    cb_gens = out_drop / "copyback" / "granite-4.2-8b" / "generations.jsonl"
    assert cb_calls.is_file() and cb_gens.is_file()
    copied_lines = cb_calls.read_text(encoding="utf-8").splitlines()
    assert len(copied_lines) == 3, copied_lines
    assert copied_lines == ref_calls_lines[:3]

    # Also verify a mid-run drop triggered directly by fake_colab (FAKE_DROP_AFTER_COPYBACKS=1) closes as "gone" with copy intact
    rig_fakedrop, _, out_fakedrop = _window(
        "normal",
        extra={
            "PIN_ROLE": "toolcount",
            "PIN_STUB": "1",
            "PIN_GPU": "CPU",
            "PIN_JOB_SCRIPT": "pin_window.py",
            "PIN_MODELS": "granite-4.2-8b",
            "PIN_TOOLCOUNT_SEED": seed,
            "PIN_HEARTBEAT_S": "0",
            "PIN_COPYBACK_S": "1",
            "PIN_WATCH_S": "1",
            "PIN_STUB_CALL_S": "1.2",
            "FAKE_DROP_AFTER_COPYBACKS": "1",
            "PIN_GATE": "0",
        },
    )
    assert "SESSION GONE" in rig_fakedrop, rig_fakedrop
    assert json.loads((out_fakedrop / "outcome.draft.json").read_text(encoding="utf-8"))["end"] == "gone"
    fakedrop_calls = out_fakedrop / "copyback" / "granite-4.2-8b" / "calls.jsonl"
    fakedrop_gens = out_fakedrop / "copyback" / "granite-4.2-8b" / "generations.jsonl"
    assert fakedrop_calls.is_file() and fakedrop_gens.is_file()
    fakedrop_lines = fakedrop_calls.read_text(encoding="utf-8").splitlines()
    assert len(fakedrop_lines) >= 1 and fakedrop_lines == ref_calls_lines[: len(fakedrop_lines)]

    # 3. Resume from PIN_RESUME_CALLS_DIR=<out_drop>/copyback
    rig_res, job_res, out_res = _window(
        "normal",
        extra={
            "PIN_ROLE": "toolcount",
            "PIN_STUB": "1",
            "PIN_GPU": "CPU",
            "PIN_JOB_SCRIPT": "pin_window.py",
            "PIN_MODELS": "granite-4.2-8b",
            "PIN_TOOLCOUNT_SEED": seed,
            "PIN_RESUME_CALLS_DIR": str(out_drop / "copyback"),
            "PIN_COPYBACK_S": "1",
            "PIN_WATCH_S": "1",
            "PIN_GATE": "0",
            "PIN_DOWNLOADS": "pin-result.json calls.jsonl generations.jsonl",
        },
    )
    assert "uploaded resume.tar" in rig_res, rig_res
    assert job_res.count("PIN_RESULT") == 1, (rig_res, job_res)
    pin_res = json.loads((out_res / "pin-result.json").read_text(encoding="utf-8"))
    assert pin_res["ok"] is True, pin_res
    summary = pin_res["models"][0]["window_summary"]
    assert summary["total_calls"] == 7, summary
    assert summary["reused_calls"] == 3, summary
    assert summary["fresh_calls"] == 4, summary  # total (7) - N (3) == 4 fresh calls

    resumed_calls_bytes = (out_res / "calls.jsonl").read_bytes()
    resumed_gens_bytes = (out_res / "generations.jsonl").read_bytes()
    resumed_rows = [json.loads(ln) for ln in resumed_calls_bytes.decode("utf-8").splitlines()]
    call_ids = [r["call_id"] for r in resumed_rows]
    assert len(call_ids) == 7 and len(set(call_ids)) == 7, call_ids  # no call_id repeated
    # Final journal equals what an uninterrupted run produces for the same seed (byte-for-byte)
    assert resumed_calls_bytes == ref_calls_bytes
    assert resumed_gens_bytes == ref_gens_bytes


def test_session_drop_after_new_journal_lines_runs_final_copyback_freezes_spend_and_closes_gone():
    import json
    import time

    # Periodic PIN_COPYBACK_S=60 means after the initial watcher pull at t=1s (when only 1-2 calls exist),
    # no further periodic copyback fires before call #3 lands. Once 3 calls land on the VM,
    # FAKE_DROP_SESSION_AT_CALLS=3 removes [$S] from `colab sessions` while the exec hangs ignoring SIGTERM.
    # The SESSION GONE handler must:
    #   1. Run one final copy-back (`fetch_log gone` + `copyback_journals`) so all 3 calls land in <out>/copyback/,
    #   2. Record .end.ts and freeze spend at that timestamp (not charging the 5s SIGKILL escalation + 5s stop sleep),
    #   3. Escalate from SIGTERM to SIGKILL to terminate the wedged exec and close as "gone".
    t_start = time.time()
    rig, _job, out = _window(
        "normal",
        extra={
            "PIN_ROLE": "toolcount",
            "PIN_STUB": "1",
            "PIN_GPU": "CPU",
            "PIN_JOB_SCRIPT": "pin_window.py",
            "PIN_MODELS": "granite-4.2-8b",
            "PIN_HEARTBEAT_S": "0",
            "PIN_COPYBACK_S": "60",
            "PIN_WATCH_S": "1",
            "PIN_WALL_S": "15",
            "PIN_STUB_CALL_S": "0.6",
            "PIN_STUB_DROP_AFTER_CALLS": "3",
            "FAKE_DROP_SESSION_AT_CALLS": "3",
            "FAKE_EXEC_IGNORE_TERM": "1",
            "PIN_KILL_ESCALATE_S": "5",
            "PIN_STOP_SETTLE_S": "5",
            "PIN_GATE": "0",
        },
    )
    t_done = time.time()
    assert "SESSION GONE (fake)" in rig, rig
    assert (out / ".end").read_text(encoding="utf-8").strip() == "gone"
    assert (out / ".end.ts").is_file(), "missing .end.ts timestamp for spend freeze"
    end_ts = int((out / ".end.ts").read_text(encoding="utf-8").strip())
    # The script ran ~10s past .end.ts (5s SIGKILL escalation + 5s stop sleep), so end_ts must precede t_done by >= 7s
    assert t_done - end_ts >= 7, (end_ts, t_done)

    draft = json.loads((out / "outcome.draft.json").read_text(encoding="utf-8"))
    assert draft["end"] == "gone", draft
    # Fake account rate is 5.30/hr when open; frozen runtime (end_ts - T_OPEN) is ~3-5s (<= 0.01 units),
    # whereas un-frozen runtime up to outcome.draft.json (~9-11s) would be >= 0.01-0.02 units.
    frozen_elapsed = max(0, end_ts - int(t_start))
    expected_max_spent = round(5.30 * (frozen_elapsed + 2) / 3600, 2)
    assert draft["spent"] <= expected_max_spent, (draft, frozen_elapsed, t_done - t_start)

    # Final copy-back on SESSION GONE pulled all 3 calls that landed before the drop
    cb_calls = out / "copyback" / "granite-4.2-8b" / "calls.jsonl"
    cb_gens = out / "copyback" / "granite-4.2-8b" / "generations.jsonl"
    assert cb_calls.is_file() and cb_gens.is_file()
    copied_calls = [json.loads(ln) for ln in cb_calls.read_text(encoding="utf-8").splitlines() if ln.strip()]
    copied_gens = [json.loads(ln) for ln in cb_gens.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(copied_calls) == 3 and len(copied_gens) == 3, (len(copied_calls), len(copied_gens))

    # Also verify Fix 3: when CAP CEILING fires in the watcher, it calls `end_window cap` (not `stop_all`),
    # so the main shell runs the final `copyback_journals` BEFORE `colab stop` tears down the VM.
    rig_cap, _job_cap, out_cap = _window(
        "normal",
        extra={
            "PIN_ROLE": "toolcount",
            "PIN_STUB": "1",
            "PIN_GPU": "CPU",
            "PIN_JOB_SCRIPT": "pin_window.py",
            "PIN_MODELS": "granite-4.2-8b",
            "PIN_HEARTBEAT_S": "0",
            "PIN_COPYBACK_S": "60",
            "PIN_WATCH_S": "1",
            "PIN_WALL_S": "25",
            "PIN_STUB_CALL_S": "0.4",
            "PIN_STUB_DROP_AFTER_CALLS": "4",
            "FAKE_EXEC_HANG_AFTER_DONE_S": "15",
            "FAKE_EXEC_IGNORE_TERM": "1",
            "PIN_KILL_ESCALATE_S": "2",
            # At 5.30/hr with PIN_GATE_SETTLE_S=0: PIN_DEADLINE = int(T_OPEN + (0.012 - 0.0002)/5.30*3600) = T_OPEN + 8s,
            # and spent at t=8s rounds to 0.012 >= 0.012 so CAP CEILING fires at t=8s (checked before job_done_in_log)
            # after all 4 stub calls finish (~2-3.5s) and before PIN_RESULT can ever win `.end`.
            "PIN_CAP_UNITS": "0.012",
            "PIN_CAP_MARGIN": "0.0002",
            "PIN_DEADLINE_GRACE_S": "2",
            "PIN_FETCH_ALLOW_S": "1",
            "PIN_GATE": "0",
        },
    )
    assert "CAP CEILING" in rig_cap, rig_cap
    assert json.loads((out_cap / "outcome.draft.json").read_text(encoding="utf-8"))["end"] == "cap"
    cap_calls = [
        json.loads(ln)
        for ln in (out_cap / "copyback" / "granite-4.2-8b" / "calls.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(cap_calls) == 4, len(cap_calls)


def test_hung_exec_after_pin_result_takes_exit_sequence_within_one_watch_interval_and_kills_exec():
    import json
    import re

    # Fix 4 (C2:82 finish detection): `colab exec` hangs after `PIN_RESULT` is written to job.log and ignores SIGTERM
    # (simulating a >1 h exec with a dead websocket). Within one watcher interval (PIN_WATCH_S=7s, giving stub startup
    # and all 7 calls headroom under Py3.15 coverage + xdist load), the watcher must see `^PIN_RESULT` with this
    # window's job_token BEFORE running periodic copyback, call `end_window done`, escalate to SIGKILL after
    # PIN_KILL_ESCALATE_S=5s, run the single exit-sequence fetch/copyback, and close as "done".
    rig, job, out = _window(
        "normal",
        extra={
            "PIN_ROLE": "toolcount",
            "PIN_STUB": "1",
            "PIN_GPU": "CPU",
            "PIN_JOB_SCRIPT": "pin_window.py",
            "PIN_MODELS": "granite-4.2-8b",
            "PIN_HEARTBEAT_S": "0",
            "PIN_COPYBACK_S": "7",
            "PIN_WATCH_S": "7",
            "PIN_WALL_S": "25",
            "PIN_KILL_ESCALATE_S": "5",
            "FAKE_EXEC_IGNORE_TERM": "1",
            "FAKE_EXEC_HANG_AFTER_DONE_S": "25",
            "PIN_GATE": "0",
            "PIN_DOWNLOADS": "pin-result.json calls.jsonl generations.jsonl",
        },
    )
    assert "JOB DONE (PIN_RESULT in job.log)" in rig, rig
    assert job.count("PIN_RESULT") == 1, (rig, job)
    m_wall = re.search(r"exec exit=\d+ wall=(\d+)s end=(\w+)", rig)
    assert m_wall is not None, rig
    exec_wall_s = int(m_wall.group(1))
    end_reason = m_wall.group(2)
    # Exec was hung for 60s ignoring SIGTERM, but watcher detected PIN_RESULT within 1s and SIGKILLed it after 5s (< 20s total)
    assert exec_wall_s < 20 and end_reason == "done", (exec_wall_s, end_reason, rig)
    draft = json.loads((out / "outcome.draft.json").read_text(encoding="utf-8"))
    assert draft["end"] == "done", draft
    res = json.loads((out / "pin-result.json").read_text(encoding="utf-8"))
    assert res["ok"] is True, res
    # Because PIN_RESULT was checked before periodic copyback in the watcher, copyback_journals only ran once (in the exit sequence)
    cb_rows = [
        json.loads(ln)
        for ln in (out / "copyback" / "copyback.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip() and "calls.jsonl" in ln
    ]
    assert len(cb_rows) == 1 and cb_rows[0]["lines"] == 7, cb_rows


# ---- the live-rate cap guard (R&D, 2026-11-06): Colab's balance moves only after a session ends, so the cap runs on the
# session's own live rate, read after the open; unread or above the max refuses, and there is no fallback to a constant.

def _rate(out: Path) -> dict:
    import json

    return json.loads((out / "rate.json").read_text(encoding="utf-8"))


def _refused_and_stopped(rig: str, job: str, out: Path, code: str) -> None:
    import json

    st = out.parent / "st"
    assert f"REFUSED {code}:" in rig, rig
    assert not job and not (st / "execs").exists() and not (st / "gates").exists(), rig  # no gate, upload or job
    assert not (st / "open").exists() and "Session terminated" in rig, rig  # the trap stopped the session
    d = json.loads((out / "outcome.draft.json").read_text(encoding="utf-8"))
    assert d["end"] == code and d["spent"] is None and d["deadline"] is None, d
    assert _rate(out)["verdict"] == code and _rate(out)["why"], _rate(out)


def test_an_unread_live_rate_refuses_rate_unread_after_its_polls_and_stops_the_session():
    for how in ("missing", "zero"):
        rig, job, out = _window("normal", extra={"FAKE_RATE_UNREAD": how, "PIN_RATE_POLLS": "3"})
        _refused_and_stopped(rig, job, out, "RATE_UNREAD")
        r = _rate(out)
        # 3 polls and the one extra read stability needs
        assert r["polls"] == 4 and (out.parent / "st" / "usage-reads").read_text().strip() == "4", (how, r)
        assert r["rate_live"] is None and r["rate_used"] is None and r["rate_scope"] == "unread", (how, r)
        assert r["max_rate"] == 6 and r["cap"] == 99 and r["margin"] == 0.02, (how, r)


def test_a_rate_read_on_a_later_poll_proceeds_on_that_rate():
    rig, job, out = _window("normal", extra={"FAKE_RATE_UNREAD": "missing", "FAKE_RATE_UNREAD_READS": "2",
                                             "PIN_RATE_POLLS": "3", "PIN_MOCK_S": "1", "PIN_GATE": "0"})
    r = _rate(out)
    assert r["verdict"] == "ok" and r["polls"] == 4 and r["rate_live"] == 5.3 and r["rate_scope"] == "own_delta", r
    assert job.count("PIN_RESULT") == 1, rig


def test_a_live_rate_above_the_max_refuses_rate_above_max_right_after_the_open():
    rig, job, out = _window("normal", extra={"FAKE_RATE": "8.88", "PIN_MAX_RATE": "8"})
    _refused_and_stopped(rig, job, out, "RATE_ABOVE_MAX")
    assert "own rate 8.88/hr is above the max rate 8/hr" in rig, rig
    r = _rate(out)
    assert r["rate_live"] == 8.88 and r["max_rate"] == 8 and r["polls"] == 2, r
    # The --max-rate flag reaches the same check.
    rig, job, out = _window("normal", extra={"FAKE_RATE": "8.88", "PIN_MAX_RATE": None}, args=("--max-rate", "8"))
    _refused_and_stopped(rig, job, out, "RATE_ABOVE_MAX")


def test_a_live_rate_under_the_max_proceeds_and_the_deadline_runs_on_the_live_rate():
    import json

    rig, job, out = _window("normal", extra={"FAKE_RATE": "8.88", "PIN_MAX_RATE": "9.5", "PIN_CAP_MARGIN": "0.03",
                                             "PIN_MOCK_S": "1", "PIN_GATE": "0"})
    assert "REFUSED" not in rig and job.count("PIN_RESULT") == 1, rig
    assert "own rate 8.88/hr (own_delta; max 9.5" in rig, rig
    r = _rate(out)
    assert r["verdict"] == "ok" and r["rate_live"] == 8.88 and r["rate_used"] == 9.5, r
    assert r["rate_scope"] == "own_delta" and r["max_rate"] == 9.5 and r["cap"] == 99 and r["margin"] == 0.03, r
    # Priced on max(max rate, highest stable rate seen): 98.97 / 9.5 h past the open.
    assert r["deadline"] - r["t_open"] == int((99 - 0.03) / 9.5 * 3600), r
    d = json.loads((out / "outcome.draft.json").read_text(encoding="utf-8"))
    assert d["rate_live"] == 8.88 and d["rate_scope"] == "own_delta" and d["max_rate"] == 9.5, d
    assert d["deadline"] == r["deadline"] and d["margin"] == 0.03 and d["cap"] == 99, d
    assert "5.3" not in (out / "rate.json").read_text() + (out / "outcome.draft.json").read_text()


def test_a_gpu_window_without_a_max_rate_refuses_before_any_vm():
    for gpu in ("A100", "G4"):
        rig, job, out = _window("normal", extra={"PIN_GPU": gpu, "PIN_MAX_RATE": None})
        assert f"REFUSED: a {gpu} window needs --max-rate or PIN_MAX_RATE" in rig, rig
        assert not (out.parent / "st" / "news").exists() and not job
    for bad in ("0", "-1", "abc", "8.8.8"):
        rig, job, out = _window("normal", extra={"PIN_MAX_RATE": bad})
        assert f"REFUSED: PIN_MAX_RATE={bad} must be a positive number" in rig, rig
        assert not (out.parent / "st" / "news").exists()


def test_a_cpu_stub_is_unchanged_live_rate_when_read_and_labelled_configured_rate_when_not():
    rig, job, out = _window("normal", extra={"PIN_GPU": "CPU", "PIN_MAX_RATE": None, "PIN_MOCK_S": "1"})
    assert "own rate 5.3/hr (own_delta" in rig and job.count("PIN_RESULT") == 1, rig
    assert _rate(out)["max_rate"] is None and _rate(out)["rate_scope"] == "own_delta"
    rig, job, out = _window("normal", extra={"PIN_GPU": "CPU", "PIN_MAX_RATE": None, "PIN_MOCK_S": "1",
                                             "FAKE_RATE_UNREAD": "missing"})
    assert "own rate 0.08/hr (configured_cpu" in rig and job.count("PIN_RESULT") == 1, rig
    r = _rate(out)
    assert r["rate_live"] is None and r["rate_used"] == 0.08 and r["rate_scope"] == "configured_cpu" and r["polls"] == 1, r


# ---- the derived margin (Publisher, 2026-11-06; extended with bounded stop): ceil((grace + fetch + stop_bound) x max_rate / 3600)
# to 0.01 on a GPU window; an explicit PIN_CAP_MARGIN may raise it, never lower it.

def test_a_gpu_window_without_a_margin_uses_the_derived_one_and_proceeds():
    rig, job, out = _window("normal", extra={"PIN_MAX_RATE": "9.5", "PIN_CAP_MARGIN": None, "PIN_MOCK_S": "1",
                                             "PIN_GATE": "0"})
    assert "REFUSED" not in rig and job.count("PIN_RESULT") == 1, rig
    r = _rate(out)  # (2 s + 2 s + 4 s) x 9.5/hr = 0.0211 units, rounded up to 0.03
    assert r["margin_derived"] == 0.03 and r["margin"] == 0.03, r
    assert r["deadline"] - r["t_open"] == int((99 - 0.03) / 9.5 * 3600), r
    import json
    d = json.loads((out / "outcome.draft.json").read_text(encoding="utf-8"))
    assert d["margin_derived"] == 0.03 and d["margin"] == 0.03, d


def test_an_explicit_higher_margin_is_used():
    rig, job, out = _window("normal", extra={"PIN_MAX_RATE": "9.5", "PIN_CAP_MARGIN": "0.05", "PIN_MOCK_S": "1",
                                             "PIN_GATE": "0"})
    assert "REFUSED" not in rig and job.count("PIN_RESULT") == 1, rig
    r = _rate(out)
    assert r["margin_derived"] == 0.03 and r["margin"] == 0.05, r
    assert r["deadline"] - r["t_open"] == int((99 - 0.05) / 9.5 * 3600), r


def test_an_explicit_lower_margin_refuses_margin_too_small_before_any_vm():
    rig, job, out = _window("normal", extra={"PIN_MAX_RATE": "9.5", "PIN_CAP_MARGIN": "0.01"})
    assert "REFUSED MARGIN_TOO_SMALL: PIN_CAP_MARGIN=0.01 is below the derived margin 0.03" in rig, rig
    assert not (out.parent / "st" / "news").exists() and not job and not (out / "rate.json").exists()



# ---- fix 2 (R&D review of #132 and the Publisher's ruling, 2026-11-06): `colab usage` is account-wide, so the own delta
# counts only when stable (two reads 5 s apart within 0.01) and at or above GPU_RATE_FLOOR (1.00/hr); the cap and the
# deadline are priced on max(max rate, the highest stable rate seen); the rate is re-read during the run; the cap's
# clock starts at the open; the budget check rounds.

FIX2 = {"PIN_MAX_RATE": "9.5", "PIN_CAP_UNITS": "8", "PIN_CAP_MARGIN": None, "PIN_MOCK_S": "1", "PIN_GATE": "0"}


def _priced_deadline_s(r: dict) -> int:
    return r["deadline"] - r["t_open"]


def test_an_under_read_rate_is_priced_at_the_max_rate_not_stretched():
    rig, job, out = _window("normal", extra={**FIX2, "FAKE_RATE": "2.15"})
    r = _rate(out)
    assert r["verdict"] == "ok" and r["rate_live"] == 2.15 and r["rate_used"] == 9.5, r
    # (8 - 0.03) / 9.5 h is about 50 min; at 2.15 it would be about 3.7 h.
    assert _priced_deadline_s(r) == int((8 - 0.03) / 9.5 * 3600) and _priced_deadline_s(r) < 3100, r
    assert job.count("PIN_RESULT") == 1, rig


def test_a_stepped_registration_waits_for_a_stable_rate_and_prices_on_the_max():
    rig, job, out = _window("normal", extra={**FIX2, "FAKE_RATE_SEQ": "4.00,8.88"})
    r = _rate(out)
    assert r["verdict"] == "ok" and r["rate_live"] == 8.88 and r["polls"] == 3, r  # 4.00, 8.88, 8.88
    assert [x["own"] for x in r["readings"] if x["phase"] == "open"] == [4, 8.88, 8.88], r
    assert r["rate_used"] == 9.5 and _priced_deadline_s(r) == int((8 - 0.03) / 9.5 * 3600), r
    assert r["rate_stable_s"] is not None and r["rate_stable_s"] >= 0, r


def test_a_neighbour_closing_gives_a_low_stable_delta_that_cannot_stretch_the_deadline():
    # The account read 6.73 before the open (a neighbour) and 8.88 after: the own delta reads 2.15, stable.
    rig, job, out = _window("normal", extra={**FIX2, "FAKE_RATE0": "6.73", "FAKE_RATE_SEQ": "8.88"})
    r = _rate(out)
    assert r["account_rate_before"] == 6.73 and r["rate_live"] == 2.15 and r["rate_used"] == 9.5, r
    assert _priced_deadline_s(r) == int((8 - 0.03) / 9.5 * 3600), r
    assert job.count("PIN_RESULT") == 1, rig


def test_a_mid_run_rise_above_the_max_refuses_rate_above_max_and_stops():
    import json

    rig, job, out = _window("normal", extra={**FIX2, "PIN_MOCK_S": "30", "FAKE_RATE_SEQ": "4.00,4.00,4.00,12.00"})
    assert "REFUSED RATE_ABOVE_MAX (mid-run): own rate 12/hr is above the max rate 9.5/hr" in rig, rig
    assert "end=RATE_ABOVE_MAX" in rig and job.count("PIN_RESULT") == 0, rig
    d = json.loads((out / "outcome.draft.json").read_text(encoding="utf-8"))
    assert d["end"] == "RATE_ABOVE_MAX" and d["rate_max_seen"] == 12, d
    r = _rate(out)
    assert r["verdict"] == "RATE_ABOVE_MAX" and "mid-run" in r["why"], r
    assert any(x["phase"] == "run" and x["own"] == 12 for x in r["readings"]), r
    assert (out / "job.log").exists() and not (out.parent / "st" / "open").exists(), rig  # fetched, then stopped


def test_a_parallel_cpu_neighbour_rate_refuses_rate_unread_by_the_floor():
    # A CPU session beside it reads 0.26/hr: a delta of 0 or of 0.26 is no GPU card's rate.
    for seq in ("0.26", "0.52"):
        rig, job, out = _window("normal", extra={**FIX2, "FAKE_RATE0": "0.26", "FAKE_RATE_SEQ": seq})
        _refused_and_stopped(rig, job, out, "RATE_UNREAD")
        assert _rate(out)["floor"] == 1.0, _rate(out)


def test_the_cap_clock_starts_when_the_session_opens():
    rig, job, out = _window("normal", extra={**FIX2, "PIN_GATE_SETTLE_S": "2"})  # settle comes after the open
    r = _rate(out)
    new_at = int((out.parent / "st" / "new-at").read_text().strip())
    assert r["t_new"] == r["t_open"] and r["t_open"] - new_at <= 1, (r, new_at)
    assert _priced_deadline_s(r) == int((8 - 0.03) / 9.5 * 3600), r


def test_the_budget_check_never_refuses_a_derived_margin_from_max_rate_1_to_15():
    import concurrent.futures
    import math

    tmp = Path(tempfile.mkdtemp(prefix="fakewin-sweep-"))
    binfile = tmp / "bin.dat"
    binfile.write_bytes(b"x")
    script = str(ROOT / "scripts/colab/smoke_window.sh")
    base = {**os.environ, "PATH": f"{FAKE}:{os.environ['PATH']}", "FAKE_ST": str(tmp / "st"), "PIN_SKIP_BINARY": "1",
            "PIN_GATE_MIN_DISK_GB": "0", "PIN_GPU": "A100", "PIN_HIGH_MEM": "0"}

    def one(cents: int) -> list:
        rate = f"{cents / 100:.2f}"
        derived = math.ceil(round(380 * cents / 100 / 36, 9)) / 100  # the default grace 60 s + fetch 120 s + stop 200 s (60 s lock + 2 x 70 s)
        bad = []
        # the derived margin, and the same value written by hand ("0.3" for "0.30"), which takes the rounded check
        for margin in (None, f"{derived:g}"):
            env = {**base, "PIN_MAX_RATE": rate, **({"PIN_CAP_MARGIN": margin} if margin else {})}
            r = subprocess.run(["bash", script, "--check-only", str(binfile), str(tmp / "out")], env=env,
                               capture_output=True, text=True, timeout=60)
            if r.returncode != 0 or "CHECK OK" not in r.stdout:
                bad.append((rate, margin, r.returncode, r.stderr.strip()[-200:]))
        return bad

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        bad = [b for res in ex.map(one, range(100, 1501)) for b in res]
    assert not bad, bad[:10]
    assert not (tmp / "st" / "news").exists()  # --check-only never reaches colab



# ---- fix 3 (confirming review of #132): a parallel window opening or closing moves the account rate; the assignment
# count shows it, so the watcher re-baselines on a count change and judges only reads at an unchanged count.

def test_a_neighbour_opening_mid_run_re_baselines_and_does_not_trip():
    rig, job, out = _window("normal", extra={**FIX2, "PIN_MOCK_S": "8", "FAKE_RATE_SEQ": "8.88,8.88,8.88,17.76",
                                             "FAKE_ASSIGN_SEQ": "1,1,1,2"})
    assert "REFUSED" not in rig and job.count("PIN_RESULT") == 1, rig
    assert "RE-BASELINE: assignments 1 -> 2, neighbour baseline 8.88/hr" in rig, rig
    r = _rate(out)
    assert r["verdict"] == "ok" and r["assign0"] == 1 and r["rate_max_seen"] == 8.88, r
    reb = [x for x in r["readings"] if x["phase"] == "rebaseline"]
    assert len(reb) == 1 and reb[0]["account_rate"] == 17.76 and reb[0]["baseline"] == 8.88 and reb[0]["assignments"] == 2, r
    after = [x for x in r["readings"] if x["phase"] == "run" and x["t"] >= reb[0]["t"]]
    assert after and all(x["own"] == 8.88 and x["baseline"] == 8.88 for x in after), r


def test_our_own_rate_rising_at_an_unchanged_count_trips_rate_above_max():
    rig, job, out = _window("normal", extra={**FIX2, "PIN_MOCK_S": "30", "FAKE_RATE_SEQ": "8.88,8.88,8.88,12.00",
                                             "FAKE_ASSIGN_SEQ": "1"})
    assert "REFUSED RATE_ABOVE_MAX (mid-run): own rate 12/hr" in rig and "RE-BASELINE" not in rig, rig
    r = _rate(out)
    assert r["verdict"] == "RATE_ABOVE_MAX" and r["assign0"] == 1, r
    assert any(x["phase"] == "run" and x["own"] == 12 and x["assignments"] == 1 for x in r["readings"]), r


def test_a_neighbour_closing_mid_run_re_baselines_and_does_not_trip():
    # A neighbour at 8.88 runs beside us at open (2 assignments), then closes (1): the account falls to our 8.88.
    rig, job, out = _window("normal", extra={**FIX2, "PIN_MOCK_S": "8", "FAKE_RATE0": "8.88",
                                             "FAKE_RATE_SEQ": "17.76,17.76,17.76,8.88", "FAKE_ASSIGN_SEQ": "2,2,2,1"})
    assert "REFUSED" not in rig and job.count("PIN_RESULT") == 1, rig
    assert "RE-BASELINE: assignments 2 -> 1, neighbour baseline 0/hr" in rig, rig
    r = _rate(out)
    assert r["assign0"] == 2 and r["rate_live"] == 8.88, r
    after = [x for x in r["readings"] if x["phase"] == "run" and x["baseline"] == 0]
    assert after and all(x["own"] == 8.88 for x in after), r



# ---- fix 4: the re-baseline waits for the new count to settle; a bad count fails closed

def test_a_count_that_leads_the_neighbours_rate_by_a_read_does_not_trip():
    # The count goes to 2 one read before the neighbour's 8.88 shows in the account rate.
    rig, job, out = _window("normal", extra={**FIX2, "PIN_MOCK_S": "8", "FAKE_RATE_SEQ": "8.88,8.88,8.88,8.88,17.76",
                                             "FAKE_ASSIGN_SEQ": "1,1,1,2"})
    assert "REFUSED" not in rig and job.count("PIN_RESULT") == 1, rig
    assert "RE-BASELINE: assignments 1 -> 2, neighbour baseline 8.88/hr" in rig, rig
    r = _rate(out)
    assert [x["phase"] for x in r["readings"]].count("rebaseline") == 1, r
    assert "rebaseline_pending" in [x["phase"] for x in r["readings"]], r


def _unreadable(extra: dict) -> None:
    import json

    rig, job, out = _window("normal", extra={**FIX2, "PIN_MOCK_S": "30", **extra})
    assert "REFUSED ASSIGNMENTS_UNREADABLE (mid-run)" in rig and "end=ASSIGNMENTS_UNREADABLE" in rig, rig
    assert job.count("PIN_RESULT") == 0 and (out / "job.log").exists() and not (out.parent / "st" / "open").exists(), rig
    r = _rate(out)
    assert r["verdict"] == "ASSIGNMENTS_UNREADABLE" and "3 consecutive" in r["why"], r
    assert [x["phase"] for x in r["readings"]].count("bad_count") == 3, r
    assert json.loads((out / "outcome.draft.json").read_text(encoding="utf-8"))["end"] == "ASSIGNMENTS_UNREADABLE"


def test_a_missing_assignment_count_for_three_reads_ends_the_window():
    _unreadable({"FAKE_ASSIGN_MISSING_READS": "4,5,6"})


def test_a_zero_assignment_count_while_open_for_three_reads_ends_the_window():
    _unreadable({"FAKE_ASSIGN_SEQ": "1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0"})


def test_a_single_missing_assignment_count_is_recorded_only():
    rig, job, out = _window("normal", extra={**FIX2, "PIN_MOCK_S": "8", "FAKE_ASSIGN_MISSING_READS": "4"})
    assert "REFUSED" not in rig and job.count("PIN_RESULT") == 1, rig
    r = _rate(out)
    bad = [x for x in r["readings"] if x["phase"] == "bad_count"]
    assert r["verdict"] == "ok" and len(bad) == 1 and bad[0]["assignments"] is None, r





# ---- Colab kit next (2026-11-08): explicit GPU shape, watcher orphan PID check, mid-run floor & highest-rate
# re-baseline, and time-bounded locks (--exclude-newer) ----

def test_gpu_window_requires_pin_high_mem_and_refuses_before_any_colab_call():
    for gpu in ("A100", "G4", "H100", "L4", "T4", "V5E1", "V6E1"):
        for val in (None, ""):
            rig, job, out = _window("normal", extra={"PIN_GPU": gpu, "PIN_HIGH_MEM": val})
            st = out.parent / "st"
            assert "REFUSED SHAPE_REQUIRED:" in rig and not job, (gpu, val, rig)
            assert not (st / "news").exists() and not (st / "usage-reads").exists(), (gpu, val, rig)
    for bad in ("2", "standard", "yes", "-1"):
        rig, job, out = _window("normal", extra={"PIN_GPU": "A100", "PIN_HIGH_MEM": bad})
        st = out.parent / "st"
        assert "REFUSED SHAPE_INVALID:" in rig and not job, (bad, rig)
        assert not (st / "news").exists() and not (st / "usage-reads").exists()
    rig_flag, job_flag, out_flag = _window("normal", extra={"PIN_GPU": "A100", "PIN_HIGH_MEM": None}, args=("--shape", "bogus"))
    assert "REFUSED SHAPE_INVALID:" in rig_flag and not job_flag and not (out_flag.parent / "st" / "news").exists(), rig_flag


def test_single_shape_cards_refuse_standard_shape_before_any_colab_call():
    for card in ("L4", "V5E1", "V6E1"):
        rig, job, out = _window("normal", extra={"PIN_GPU": card, "PIN_HIGH_MEM": "0"})
        st = out.parent / "st"
        assert "REFUSED SHAPE_STANDARD_UNAVAILABLE:" in rig and card in rig and not job, (card, rig)
        assert not (st / "news").exists() and not (st / "usage-reads").exists(), (card, rig)
        rig_flag, job_flag, out_flag = _window(
            "normal", extra={"PIN_GPU": card, "PIN_HIGH_MEM": None}, args=("--shape", "standard")
        )
        assert "REFUSED SHAPE_STANDARD_UNAVAILABLE:" in rig_flag and not job_flag, (card, rig_flag)
        assert not (out_flag.parent / "st" / "news").exists()


def test_shape_mismatch_after_open_refuses_shape_mismatch_and_stops_the_session():
    import json

    # 1. Requested Standard (PIN_HIGH_MEM=0), session row reports High-RAM -> SHAPE_MISMATCH, session stopped
    rig0, job0, out0 = _window("normal", extra={"PIN_GPU": "A100", "PIN_HIGH_MEM": "0", "FAKE_SESSION_SHAPE": "High-RAM"})
    _refused_and_stopped(rig0, job0, out0, "SHAPE_MISMATCH")
    r0 = _rate(out0)
    d0 = json.loads((out0 / "outcome.draft.json").read_text(encoding="utf-8"))
    assert r0["shape_expected"] == "Standard" and r0["shape_observed"] == "High-RAM", r0
    assert d0["shape_expected"] == "Standard" and d0["shape_observed"] == "High-RAM", d0

    # 2. Requested High-RAM (--shape high-mem), session row reports Standard -> SHAPE_MISMATCH, session stopped
    rig1, job1, out1 = _window(
        "normal",
        extra={"PIN_GPU": "A100", "PIN_HIGH_MEM": None, "PIN_MAX_RATE": "8", "FAKE_SESSION_SHAPE": "Standard"},
        args=("--shape", "high-mem"),
    )
    _refused_and_stopped(rig1, job1, out1, "SHAPE_MISMATCH")
    r1 = _rate(out1)
    assert r1["shape_expected"] == "High-RAM" and r1["shape_observed"] == "Standard", r1


def _pid_alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def test_watcher_orphan_reread_and_fetch_children_are_killed_by_pid_and_named_in_log():
    # 1. In-flight mid-run usage re-read child still alive when the job ends is killed by PID and named in the log.
    rig_u, job_u, out_u = _window(
        "normal",
        extra={
            **FIX2,
            "PIN_MOCK_S": "2",
            "PIN_WATCH_S": "1",
            "FAKE_USAGE_SLOW_FROM_READ": "4",
            "FAKE_USAGE_SLOW_S": "25",
        },
    )
    assert job_u.count("PIN_RESULT") == 1, (rig_u, job_u)
    slow_u_file = out_u.parent / "st" / "usage-slow-pids.log"
    assert slow_u_file.is_file(), f"slow usage re-read never started: {rig_u}"
    u_rows = [ln.split() for ln in slow_u_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert u_rows, rig_u
    for pid_s, ppid_s, _pcomm in u_rows:
        assert not _pid_alive(int(pid_s)), f"orphaned colab usage pid {pid_s} still alive"
        assert not _pid_alive(int(ppid_s)), f"orphaned timeout pid {ppid_s} still alive"
        assert "WATCHER ORPHAN KILLED:" in rig_u and "kind=reread" in rig_u, rig_u
        assert pid_s in rig_u or ppid_s in rig_u, (pid_s, ppid_s, rig_u)

    # 2. In-flight watcher fetch child (`fetch_log watcher`) still alive when the job ends is killed by PID and named.
    rig_f, job_f, out_f = _window(
        "normal",
        extra={
            "PIN_GPU": "CPU",
            "PIN_MOCK_S": "2",
            "PIN_WATCH_S": "1",
            "PIN_GATE": "0",
            "FAKE_FETCH_SLOW_FROM_CALL": "1",
            "FAKE_FETCH_SLOW_S": "25",
        },
    )
    assert job_f.count("PIN_RESULT") == 1, (rig_f, job_f)
    slow_f_file = out_f.parent / "st" / "fetch-slow-pids.log"
    assert slow_f_file.is_file(), f"slow watcher fetch never started: {rig_f}"
    f_rows = [ln.split() for ln in slow_f_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert f_rows, rig_f
    for pid_s, ppid_s, _pcomm in f_rows:
        assert not _pid_alive(int(pid_s)), f"orphaned colab download pid {pid_s} still alive"
        assert not _pid_alive(int(ppid_s)), f"orphaned timeout pid {ppid_s} still alive"
        assert "WATCHER ORPHAN KILLED:" in rig_f and "kind=fetch" in rig_f, rig_f
        assert pid_s in rig_f or ppid_s in rig_f, (pid_s, ppid_s, rig_f)


def test_mid_run_rising_rate_reprices_and_rebaseline_uses_highest_stable_rate_seen():
    import json

    # 1. Rising rate mid-run (5.30 at open -> 8.88, 8.88 mid-run under max 9.5) moves RATE_MAX_SEEN and logs RATE ROSE.
    rig_rise, job_rise, out_rise = _window(
        "normal",
        extra={
            **FIX2,
            "PIN_MOCK_S": "6",
            "FAKE_RATE_SEQ": "5.30,5.30,5.30,8.88,8.88",
            "FAKE_ASSIGN_SEQ": "1",
        },
    )
    assert "RATE ROSE: own rate 8.88/hr, priced at 9.5/hr" in rig_rise and job_rise.count("PIN_RESULT") == 1, rig_rise
    r_rise = _rate(out_rise)
    assert r_rise["rate_live"] == 5.3 and r_rise["rate_max_seen"] == 8.88 and r_rise["rate_used"] == 9.5, r_rise

    # 2. After rising to 8.88 and dipping to 5.30 at count 1, a neighbour opening (count 1 -> 2 at 14.18, 14.18)
    #    re-baselines on RATE_MAX_SEEN (8.88 -> base 5.30, not last_own 5.30 -> base 8.88), so our later rise to 15.30
    #    reads as 10.00 (> max 9.5) and trips RATE_ABOVE_MAX.
    rig_reb, job_reb, out_reb = _window(
        "normal",
        extra={
            **FIX2,
            "PIN_MOCK_S": "30",
            "FAKE_RATE_SEQ": "5.30,5.30,5.30,8.88,8.88,5.30,5.30,14.18,14.18,15.30,15.30",
            "FAKE_ASSIGN_SEQ": "1,1,1,1,1,1,1,2,2,2,2",
        },
    )
    assert "RE-BASELINE: assignments 1 -> 2, neighbour baseline 5.3/hr" in rig_reb, rig_reb
    assert "REFUSED RATE_ABOVE_MAX (mid-run): own rate 10/hr is above the max rate 9.5/hr" in rig_reb, rig_reb
    assert job_reb.count("PIN_RESULT") == 0, rig_reb
    r_reb = _rate(out_reb)
    assert r_reb["verdict"] == "RATE_ABOVE_MAX" and r_reb["rate_max_seen"] == 10, r_reb
    assert json.loads((out_reb / "outcome.draft.json").read_text(encoding="utf-8"))["end"] == "RATE_ABOVE_MAX"


def test_mid_run_sub_floor_or_zero_reading_is_rejected_and_cannot_hide_a_later_rise():
    import json

    # 1. A neighbour (8.88) closes and the account rate drops two reads before the count does: at count 2 our own rate
    #    reads 0.00 twice. That is below GPU_RATE_FLOOR (1.0), so both reads are recorded as below_floor (never accepted),
    #    the re-baseline at count 1 uses RATE_MAX_SEEN (8.88 -> base 0), and our rise to 12.00 trips RATE_ABOVE_MAX.
    rig_lead, job_lead, out_lead = _window(
        "normal",
        extra={
            **FIX2,
            "PIN_MOCK_S": "30",
            "FAKE_RATE0": "8.88",
            "FAKE_RATE_SEQ": "17.76,17.76,17.76,8.88,8.88,8.88,8.88,12.00,12.00",
            "FAKE_ASSIGN_SEQ": "2,2,2,2,2,1,1,1,1",
        },
    )
    assert "REFUSED RATE_ABOVE_MAX (mid-run): own rate 12/hr is above the max rate 9.5/hr" in rig_lead, rig_lead
    r_lead = _rate(out_lead)
    below_rows = [x for x in r_lead["readings"] if x["phase"] == "below_floor"]
    assert len(below_rows) == 2 and all(x["own"] == 0 for x in below_rows), r_lead
    reb_rows = [x for x in r_lead["readings"] if x["phase"] == "rebaseline"]
    assert len(reb_rows) == 1 and reb_rows[0]["baseline"] == 0, r_lead
    assert r_lead["verdict"] == "RATE_ABOVE_MAX", r_lead

    # 2. Three consecutive sub-floor own-rate reads (0.50 < 1.00) at the settled count trip ASSIGNMENTS_UNREADABLE.
    rig_sub, job_sub, out_sub = _window(
        "normal",
        extra={
            **FIX2,
            "PIN_MOCK_S": "30",
            "FAKE_RATE_SEQ": "8.88,8.88,8.88,0.50,0.50,0.50",
            "FAKE_ASSIGN_SEQ": "1",
        },
    )
    assert "REFUSED ASSIGNMENTS_UNREADABLE (mid-run)" in rig_sub and job_sub.count("PIN_RESULT") == 0, rig_sub
    r_sub = _rate(out_sub)
    assert r_sub["verdict"] == "ASSIGNMENTS_UNREADABLE", r_sub
    assert [x["phase"] for x in r_sub["readings"]].count("below_floor") == 3, r_sub
    assert json.loads((out_sub / "outcome.draft.json").read_text(encoding="utf-8"))["end"] == "ASSIGNMENTS_UNREADABLE"

    # 3. Three consecutive missing-rate reads (rate line absent while count is present) mid-run trip ASSIGNMENTS_UNREADABLE.
    rig_mr, job_mr, out_mr = _window(
        "normal",
        extra={
            **FIX2,
            "PIN_MOCK_S": "30",
            "FAKE_RATE_MISSING_READS": "4,5,6",
        },
    )
    assert "REFUSED ASSIGNMENTS_UNREADABLE (mid-run)" in rig_mr and job_mr.count("PIN_RESULT") == 0, rig_mr
    r_mr = _rate(out_mr)
    assert r_mr["verdict"] == "ASSIGNMENTS_UNREADABLE", r_mr


def test_time_bounded_lock_refuses_missing_or_malformed_timestamp_and_reproduces_uv_lock_byte_for_byte():
    import stat

    preflight_sh = ROOT / "scripts" / "colab" / "preflight_resolve.sh"
    relock_sh = ROOT / "scripts" / "colab" / "relock.sh"
    ts_committed = ROOT / "uv.lock.exclude-newer"
    lock_committed = ROOT / "uv.lock"
    assert preflight_sh.is_file() and relock_sh.is_file() and ts_committed.is_file(), (
        "missing preflight_resolve.sh, relock.sh, or uv.lock.exclude-newer"
    )

    tmp = Path(tempfile.mkdtemp(prefix="fakelock-"))
    argv_log = tmp / "fake_uv_argv.log"
    fake_uv = tmp / "fake_uv"
    fake_uv.write_text(
        "#!/usr/bin/env bash\n"
        'if [ "$1" = "--version" ]; then echo "uv 0.13.5 (fake)"; exit 0; fi\n'
        'printf "ARGV %s\\n" "$*" >> "$FAKE_UV_ARGV_LOG"\n'
        'cp "$FAKE_UV_COPY_FROM" uv.lock\n',
        encoding="utf-8",
        newline="\n",
    )
    fake_uv.chmod(fake_uv.stat().st_mode | stat.S_IEXEC)

    base_env = {
        **os.environ,
        "UV_BIN": str(fake_uv),
        "FAKE_UV_ARGV_LOG": str(argv_log),
        "FAKE_UV_COPY_FROM": str(lock_committed),
    }

    # 1. Missing timestamp file refuses LOCK_TIMESTAMP_MISSING before calling uv.
    r_miss = subprocess.run(
        ["bash", str(preflight_sh)],
        env={**base_env, "ROLESET_PREFLIGHT_EXCLUDE_NEWER_FILE": str(tmp / "missing.exclude-newer")},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r_miss.returncode == 1 and "REFUSED: LOCK_TIMESTAMP_MISSING:" in r_miss.stderr, r_miss.stderr
    assert not argv_log.exists()

    # 2. Malformed or future timestamp files refuse LOCK_TIMESTAMP_MALFORMED before calling uv.
    bad_cases = [
        ("empty", ""),
        ("comments_only", "# only comment\n\n"),
        ("two_lines", "2026-10-07T00:00:00Z\n2026-10-08T00:00:00Z\n"),
        ("date_only", "2026-10-07\n"),
        ("offset", "2026-10-07T00:00:00+00:00\n"),
        ("not_a_date", "2026-02-30T00:00:00Z\n"),
        ("subsecond", "2026-10-07T00:00:00.123Z\n"),
        ("future", "2999-01-01T00:00:00Z\n"),
    ]
    for name, content in bad_cases:
        ts_p = tmp / f"{name}.exclude-newer"
        ts_p.write_text(content, encoding="utf-8")
        res = subprocess.run(
            ["bash", str(preflight_sh)],
            env={**base_env, "ROLESET_PREFLIGHT_EXCLUDE_NEWER_FILE": str(ts_p)},
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode == 1 and "REFUSED: LOCK_TIMESTAMP_MALFORMED:" in res.stderr, (name, res.stderr)
    assert not argv_log.exists()

    # 3. relock.sh refuses missing/malformed timestamps without touching existing files, and writes lock + timestamp on success.
    out_dir = tmp / "locks_out"
    out_dir.mkdir()
    (out_dir / "uv.lock").write_bytes(b"old lock\n")
    (out_dir / "uv.lock.exclude-newer").write_bytes(b"2026-10-01T00:00:00Z\n")
    for args, code in (
        (("--locks-dir", str(out_dir)), "LOCK_TIMESTAMP_MISSING"),
        (("--exclude-newer", "2026-10-07", "--locks-dir", str(out_dir)), "LOCK_TIMESTAMP_MALFORMED"),
        (("--exclude-newer", "2999-01-01T00:00:00Z", "--locks-dir", str(out_dir)), "LOCK_TIMESTAMP_MALFORMED"),
    ):
        rr = subprocess.run(["bash", str(relock_sh), *args], env=base_env, capture_output=True, text=True, timeout=30)
        assert rr.returncode == 1 and f"REFUSED: {code}:" in rr.stderr, (args, rr.stderr)
    assert (out_dir / "uv.lock").read_bytes() == b"old lock\n"

    rr_ok = subprocess.run(
        ["bash", str(relock_sh), "--exclude-newer", "2026-10-07T00:00:00Z", "--locks-dir", str(out_dir)],
        env=base_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert rr_ok.returncode == 0 and "RELOCK_OK" in rr_ok.stdout, (rr_ok.stdout, rr_ok.stderr)
    assert (out_dir / "uv.lock").read_bytes() == lock_committed.read_bytes()
    assert (out_dir / "uv.lock.exclude-newer").read_text(encoding="utf-8").splitlines()[-1] == "2026-10-07T00:00:00Z"

    # 4. Real bounded compile with uv 0.13.5 reproduces committed uv.lock byte for byte.
    real_env = {k: v for k, v in os.environ.items() if not k.startswith("ROLESET_PREFLIGHT_") and k != "UV_BIN"}
    real_out = tmp / "real_relock"
    real_out.mkdir()
    bound_ts = [
        ln.strip()
        for ln in ts_committed.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ][0]
    r_real_relock = subprocess.run(
        ["bash", str(relock_sh), "--exclude-newer", bound_ts, "--locks-dir", str(real_out)],
        env=real_env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r_real_relock.returncode == 0, (r_real_relock.stdout, r_real_relock.stderr)
    assert (real_out / "uv.lock").read_bytes() == lock_committed.read_bytes(), "bounded compile did not reproduce uv.lock byte for byte"

    r_real_pre = subprocess.run(
        ["bash", str(preflight_sh)],
        env=real_env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r_real_pre.returncode == 0 and "PREFLIGHT_OK" in r_real_pre.stdout, (r_real_pre.stdout, r_real_pre.stderr)


# ---- Port of sdlab #66 (2026-11-11): every colab call under `timeout -k`, bounded open lock, stop with 1 retry
# counted in the derived margin, and every trip path ending in a bounded stop with `stop_path` recorded ----

def test_hanging_colab_stop_is_cut_at_its_bound_and_retried_once():
    import json
    import time

    # 1. First `colab stop` attempt hangs; bounded helper cuts it at PIN_STOP_TIMEOUT_S=2s and succeeds on retry #2.
    t0 = time.monotonic()
    rig, job, out = _window(
        "normal",
        timeout=18,
        extra={
            "PIN_MOCK_S": "1",
            "PIN_GATE": "0",
            "PIN_GATE_SETTLE_S": "0",
            "PIN_STOP_SETTLE_S": "0",
            "PIN_STOP_TIMEOUT_S": "2",
            "PIN_KILL_GRACE_S": "1",
            "FAKE_HANG_VERB": "stop",
            "FAKE_HANG_TRIES": "1",
            "FAKE_HANG_S": "30",
        },
    )
    elapsed = time.monotonic() - t0
    st = out.parent / "st"
    assert elapsed < 12, (elapsed, rig)
    assert job.count("PIN_RESULT") == 1, (rig, job)
    assert (st / "verb-stop-count").read_text(encoding="utf-8").strip() == "2", rig
    assert not (st / "open").exists(), rig
    hang_rows = [ln.split() for ln in (st / "hang-stop.pids").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(hang_rows) == 1 and not _pid_alive(int(hang_rows[0][0])), hang_rows
    stop_log = (out / "stop.log").read_text(encoding="utf-8")
    assert "STOP_TIMEOUT caller=trap attempt=1/2" in stop_log, stop_log
    assert "STOP_RETRY caller=trap attempt=2/2" in stop_log, stop_log
    assert "STOP_COMPLETED caller=trap attempt=2/2" in stop_log, stop_log
    d = json.loads((out / "outcome.draft.json").read_text(encoding="utf-8"))
    assert d["stop_path"] == "trap" and d["stop_attempts"] == 2 and d["stop_rc"] == 0, d

    # 2. Both `colab stop` attempts hang ignoring SIGTERM: SIGKILL cuts each within 1s + 1s, and stops after 1 retry (2 total).
    t1 = time.monotonic()
    rig2, _job2, out2 = _window(
        "normal",
        timeout=18,
        extra={
            "PIN_MOCK_S": "1",
            "PIN_GATE": "0",
            "PIN_GATE_SETTLE_S": "0",
            "PIN_STOP_SETTLE_S": "0",
            "PIN_STOP_TIMEOUT_S": "1",
            "PIN_KILL_GRACE_S": "1",
            "FAKE_HANG_VERB": "stop",
            "FAKE_HANG_TRIES": "1,2",
            "FAKE_HANG_IGNORE_TERM": "1",
            "FAKE_HANG_S": "30",
        },
    )
    elapsed2 = time.monotonic() - t1
    st2 = out2.parent / "st"
    assert elapsed2 < 12, (elapsed2, rig2)
    assert (st2 / "verb-stop-count").read_text(encoding="utf-8").strip() == "2", rig2
    hang_rows2 = [ln.split() for ln in (st2 / "hang-stop.pids").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(hang_rows2) == 2 and all(not _pid_alive(int(r[0])) for r in hang_rows2), hang_rows2
    d2 = json.loads((out2 / "outcome.draft.json").read_text(encoding="utf-8"))
    assert d2["stop_path"] == "trap" and d2["stop_attempts"] == 2 and d2["stop_rc"] in (124, 137), d2


def test_held_open_lock_refuses_open_lock_timeout_before_colab_new():
    import fcntl
    import json
    import time

    tmp = Path(tempfile.mkdtemp(prefix="fakewin-heldlock-"))
    lock_path = tmp / "held.lock"
    with lock_path.open("w", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        t0 = time.monotonic()
        rig, job, out = _window(
            "normal",
            timeout=15,
            extra={
                "PIN_OPEN_LOCK": str(lock_path),
                "PIN_OPEN_LOCK_TIMEOUT_S": "2",
            },
        )
        elapsed = time.monotonic() - t0
    st = out.parent / "st"
    assert 1.5 <= elapsed < 10, (elapsed, rig)
    assert "REFUSED OPEN_LOCK_TIMEOUT:" in rig and not job, rig
    assert (out / ".end").read_text(encoding="utf-8").strip() == "OPEN_LOCK_TIMEOUT"
    assert not (st / "news").exists() and not (st / "verb-new-count").exists(), rig
    d = json.loads((out / "outcome.draft.json").read_text(encoding="utf-8"))
    assert d["end"] == "OPEN_LOCK_TIMEOUT" and d["stop_path"] == "none" and d["stop_attempts"] == 0, d


def test_hanging_colab_new_ignoring_sigterm_is_killed_within_limit_plus_grace():
    import time

    t0 = time.monotonic()
    rig, job, out = _window(
        "normal",
        timeout=15,
        extra={
            "PIN_NEW_TIMEOUT_S": "2",
            "PIN_KILL_GRACE_S": "1",
            "PIN_STOP_SETTLE_S": "0",
            "FAKE_HANG_VERB": "new",
            "FAKE_HANG_IGNORE_TERM": "1",
            "FAKE_HANG_S": "60",
        },
    )
    elapsed = time.monotonic() - t0
    st = out.parent / "st"
    # Limit 2 s + kill grace 1 s = 3 s (plus brief startup/stop overhead), far short of FAKE_HANG_S=60 s.
    assert 2.5 <= elapsed < 8.5, (elapsed, rig)
    assert "REFUSED NEW_TIMEOUT:" in rig and "no A100 assigned" in rig and not job, rig
    assert (out / ".end").read_text(encoding="utf-8").strip() == "NEW_TIMEOUT"
    hang_new = st / "hang-new.pids"
    assert hang_new.is_file(), rig
    rows = [ln.split() for ln in hang_new.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 1 and not _pid_alive(int(rows[0][0])), rows
    assert not (st / "execs").exists()


def test_cap_too_small_to_hold_stop_in_margin_refuses_before_colab_new():
    # At 8.88/hr, grace 60 s + fetch 120 s + stop tries 140 s alone was 320 s -> 0.79 units (so PIN_CAP_UNITS=0.85 passed
    # and opened a VM before STOP_LOCK_S was counted), whereas including STOP_LOCK_S=60 s brings stop_bound_s to 200 s
    # and cleanup_bound_s to 380 s -> derived margin 0.94 units, refusing CAP_TOO_SMALL_FOR_CLEANUP before any colab call.
    defaults = {
        "PIN_DEADLINE_GRACE_S": "",
        "PIN_FETCH_ALLOW_S": "",
        "PIN_STOP_LOCK_TIMEOUT_S": "",
        "PIN_STOP_TIMEOUT_S": "",
        "PIN_KILL_GRACE_S": "",
    }
    rig, job, out = _window(
        "normal",
        timeout=30,
        extra={
            **defaults,
            "PIN_MAX_RATE": "8.88",
            "PIN_CAP_UNITS": "0.85",
            "PIN_CAP_MARGIN": None,
            "PIN_MOCK_S": "1",
            "PIN_GATE": "0",
            "PIN_GATE_SETTLE_S": "0",
            "PIN_STOP_SETTLE_S": "0",
        },
    )
    st = out.parent / "st"
    assert "REFUSED CAP_TOO_SMALL_FOR_CLEANUP: PIN_CAP_UNITS=0.85 cannot hold the margin 0.94" in rig and not job, rig
    assert not (st / "news").exists() and not (st / "verbs.log").exists(), rig

    # An explicit PIN_CAP_MARGIN=0.85 (above the old 0.79, below the lock-inclusive 0.94) refuses MARGIN_TOO_SMALL,
    # while PIN_CAP_MARGIN=1.00 raises the margin without lowering it.
    rig_low, job_low, out_low = _window(
        "normal",
        timeout=15,
        extra={**defaults, "PIN_MAX_RATE": "8.88", "PIN_CAP_UNITS": "8", "PIN_CAP_MARGIN": "0.85"},
    )
    assert "REFUSED MARGIN_TOO_SMALL: PIN_CAP_MARGIN=0.85 is below the derived margin 0.94" in rig_low and not job_low, rig_low
    assert not (out_low.parent / "st" / "news").exists()

    rig_raise, _job_raise, out_raise = _window(
        "normal",
        timeout=15,
        args=("--check-only",),
        extra={**defaults, "PIN_MAX_RATE": "8.88", "PIN_CAP_UNITS": "8", "PIN_CAP_MARGIN": "1.00"},
    )
    assert "CHECK OK: margin 1.00 (derived 0.94)" in rig_raise and "stop 200s (380s)" in rig_raise, rig_raise
    assert not (out_raise.parent / "st" / "news").exists()

    # CPU stub: margin 0.009 at 0.08/hr is 405 s (>= 380 s), but cap 0.005 <= 0.009 refuses CAP_TOO_SMALL_FOR_CLEANUP.
    rig_cpu, job_cpu, out_cpu = _window(
        "normal",
        timeout=15,
        extra={**defaults, "PIN_GPU": "CPU", "PIN_CAP_UNITS": "0.005", "PIN_CAP_MARGIN": "0.009"},
    )
    assert "REFUSED CAP_TOO_SMALL_FOR_CLEANUP:" in rig_cpu and not job_cpu, rig_cpu
    assert not (out_cpu.parent / "st" / "news").exists()


def test_every_trip_path_ends_in_a_bounded_stop_and_records_stop_path():
    import json
    import signal
    import time

    common_hang_stop = {
        "PIN_GATE": "0",
        "PIN_GATE_SETTLE_S": "0",
        "PIN_STOP_SETTLE_S": "0",
        "PIN_STOP_LOCK_TIMEOUT_S": "1",
        "PIN_STOP_TIMEOUT_S": "1",
        "PIN_KILL_GRACE_S": "1",
        "FAKE_HANG_VERB": "stop",
        "FAKE_HANG_TRIES": "1",
        "FAKE_HANG_S": "20",
    }

    # 1. Wall trip (`PIN_WALL_S` cuts exec -> end="wall", bounded stop retries once, stop_path="trap")
    rig_wall, _job_wall, out_wall = _window(
        "normal",
        timeout=18,
        extra={**common_hang_stop, "PIN_WALL_S": "2", "PIN_MOCK_S": "30"},
    )
    d_wall = json.loads((out_wall / "outcome.draft.json").read_text(encoding="utf-8"))
    assert d_wall["end"] == "wall" and d_wall["stop_path"] == "trap" and d_wall["stop_attempts"] == 2 and d_wall["stop_rc"] == 0, (
        d_wall,
        rig_wall,
    )
    assert not (out_wall.parent / "st" / "open").exists()

    # 2. Cap trip (`CAP REACHED` / `CAP CEILING` -> end="cap", bounded stop retries once, stop_path="trap")
    rig_cap, _job_cap, out_cap = _window(
        "normal",
        timeout=20,
        extra={
            **common_hang_stop,
            "PIN_CAP_UNITS": "0.03",
            "PIN_CAP_MARGIN": "0.0256",
            "PIN_DEADLINE_GRACE_S": "2",
            "PIN_MOCK_S": "30",
        },
    )
    d_cap = json.loads((out_cap / "outcome.draft.json").read_text(encoding="utf-8"))
    assert d_cap["end"] == "cap" and d_cap["stop_path"] == "trap" and d_cap["stop_attempts"] == 2 and d_cap["stop_rc"] == 0, (
        d_cap,
        rig_cap,
    )
    assert not (out_cap.parent / "st" / "open").exists()

    # 3. Post-open `RATE_ABOVE_MAX` trip -> end="RATE_ABOVE_MAX", bounded stop retries once, stop_path="trap"
    rig_ropen, _job_ropen, out_ropen = _window(
        "normal",
        timeout=18,
        extra={**common_hang_stop, "FAKE_RATE": "8.88", "PIN_MAX_RATE": "8"},
    )
    d_ropen = json.loads((out_ropen / "outcome.draft.json").read_text(encoding="utf-8"))
    assert (
        d_ropen["end"] == "RATE_ABOVE_MAX"
        and d_ropen["stop_path"] == "trap"
        and d_ropen["stop_attempts"] == 2
        and d_ropen["stop_rc"] == 0
    ), (d_ropen, rig_ropen)
    assert not (out_ropen.parent / "st" / "open").exists()

    # 4. Mid-run rate re-read `RATE_ABOVE_MAX` trip -> end="RATE_ABOVE_MAX", bounded stop retries once, stop_path="trap"
    rig_rmid, _job_rmid, out_rmid = _window(
        "normal",
        timeout=22,
        extra={
            **common_hang_stop,
            "PIN_MAX_RATE": "9.5",
            "PIN_CAP_MARGIN": None,
            "PIN_MOCK_S": "30",
            "FAKE_RATE_SEQ": "5.30,5.30,5.30,12.00",
        },
    )
    d_rmid = json.loads((out_rmid / "outcome.draft.json").read_text(encoding="utf-8"))
    assert (
        d_rmid["end"] == "RATE_ABOVE_MAX"
        and d_rmid["stop_path"] == "trap"
        and d_rmid["stop_attempts"] == 2
        and d_rmid["stop_rc"] == 0
    ), (d_rmid, rig_rmid)
    assert not (out_rmid.parent / "st" / "open").exists()

    # 5. Interrupt (`SIGTERM` while exec is running) -> end="term", exit 143, bounded stop retries once, stop_path="trap"
    tmp_int = Path(tempfile.mkdtemp(prefix="fakewin-term-"))
    bin_int = tmp_int / "bin.dat"
    bin_int.write_bytes(b"x" * 1000)
    out_int = tmp_int / "out"
    env_int = {
        **os.environ,
        "PATH": f"{FAKE}:{os.environ['PATH']}",
        "FAKE_ST": str(tmp_int / "st"),
        "FAKE_MODE": "normal",
        "PIN_OPEN_LOCK": str(tmp_int / "open.lock"),
        "PIN_GATE_MIN_DISK_GB": "0",
        "PIN_WATCH_S": "1",
        "PIN_WALL_S": "120",
        "PIN_SESSION": "fake",
        "PIN_CAP_UNITS": "99",
        "PIN_CAP_MARGIN": "0.02",
        "PIN_DOWNLOADS": "pin-result.json",
        "PIN_SKIP_BINARY": "1",
        "PIN_JOB_SCRIPT": "mock_job.py",
        "PIN_MOCK_S": "30",
        "PIN_MOCK_EVERY_S": "1",
        "PIN_HIGH_MEM": "0",
        "PIN_MAX_RATE": "6",
        "PIN_RATE_POLL_S": "0",
        "PIN_DEADLINE_GRACE_S": "2",
        "PIN_FETCH_ALLOW_S": "2",
        **common_hang_stop,
    }
    proc_int = subprocess.Popen(
        ["bash", str(ROOT / "scripts/colab/smoke_window.sh"), str(bin_int), str(out_int)],
        env=env_int,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        t_wait = time.monotonic() + 10
        while time.monotonic() < t_wait and not (out_int / ".exec.pid").is_file():
            time.sleep(0.05)
        assert (out_int / ".exec.pid").is_file(), "exec never started before SIGTERM"
        os.kill(proc_int.pid, signal.SIGTERM)
        out_s, err_s = proc_int.communicate(timeout=15)
    finally:
        try:
            os.killpg(proc_int.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    assert proc_int.returncode == 143, (proc_int.returncode, out_s, err_s)
    d_int = json.loads((out_int / "outcome.draft.json").read_text(encoding="utf-8"))
    assert d_int["end"] == "term" and d_int["stop_path"] == "trap" and d_int["stop_attempts"] == 2 and d_int["stop_rc"] == 0, d_int
    assert not (tmp_int / "st" / "open").exists()

    # 6. Watcher fallback (`SIGKILL` to launcher while session is open) -> watcher runs bounded stop, stop_path="watcher"
    tmp_w = Path(tempfile.mkdtemp(prefix="fakewin-watcher-stop-"))
    bin_w = tmp_w / "bin.dat"
    bin_w.write_bytes(b"x" * 1000)
    out_w = tmp_w / "out"
    env_w = {
        **env_int,
        "FAKE_ST": str(tmp_w / "st"),
        "PIN_OPEN_LOCK": str(tmp_w / "open.lock"),
    }
    with (tmp_w / "rig.log").open("w", encoding="utf-8") as log_f:
        proc_w = subprocess.Popen(
            ["bash", str(ROOT / "scripts/colab/smoke_window.sh"), str(bin_w), str(out_w)],
            env=env_w,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        t_wait_w = time.monotonic() + 10
        while time.monotonic() < t_wait_w and not (out_w / ".exec.pid").is_file():
            time.sleep(0.05)
        assert (out_w / ".exec.pid").is_file(), "exec never started before launcher SIGKILL"
        os.kill(proc_w.pid, signal.SIGKILL)
        proc_w.wait(timeout=5)
        t_done_w = time.monotonic() + 12
        while time.monotonic() < t_done_w:
            if (out_w / ".stop_completed").is_file() and (out_w / "outcome.draft.json").is_file():
                try:
                    if json.loads((out_w / "outcome.draft.json").read_text(encoding="utf-8")).get("stop_path") == "watcher":
                        break
                except (OSError, ValueError):
                    pass
            time.sleep(0.1)
        assert (out_w / ".stop_completed").is_file(), (tmp_w / "rig.log").read_text(encoding="utf-8")
        d_w = json.loads((out_w / "outcome.draft.json").read_text(encoding="utf-8"))
        assert d_w["stop_path"] == "watcher" and d_w["stop_attempts"] == 2 and d_w["stop_rc"] == 0, d_w
        assert not (tmp_w / "st" / "open").exists()
    finally:
        try:
            os.killpg(proc_w.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_existing_smoke_window_rehearsal_calls_colab_verbs_in_same_order():
    import stat

    tmp = Path(tempfile.mkdtemp(prefix="fakewin-rehearsal-"))
    shim_dir = tmp / "shim"
    shim_dir.mkdir()
    verb_log = tmp / "rehearsal-verbs.log"
    upload_in = tmp / "input.txt"
    upload_in.write_text("smoke rehearsal payload\n", encoding="utf-8")
    shim = shim_dir / "colab"
    shim.write_text(
        "#!/usr/bin/env bash\n"
        'args=("$@")\n'
        'while [ $# -gt 0 ]; do case "$1" in --config) shift 2;; *) break;; esac; done\n'
        'printf "%s\\n" "$1" >> "$REHEARSAL_VERB_LOG"\n'
        f'exec "{FAKE.as_posix()}/colab" "${{args[@]}}"\n',
        encoding="utf-8",
        newline="\n",
    )
    shim.chmod(shim.stat().st_mode | stat.S_IEXEC)

    rig, job, out = _window(
        "normal",
        timeout=45,
        extra={
            "PATH": f"{shim_dir}:{FAKE}:{os.environ['PATH']}",
            "REHEARSAL_VERB_LOG": str(verb_log),
            "FAKE_GATE": "good",
            "PIN_UPLOADS": str(upload_in),
            "PIN_MOCK_S": "1",
            "PIN_WATCH_S": "60",
            "PIN_COPYBACK_S": "0",
            "PIN_GATE_SETTLE_S": "0",
            "PIN_STOP_SETTLE_S": "0",
        },
    )
    assert job.count("PIN_RESULT") == 1 and (out / "pin-result.json").is_file(), (rig, job)
    expected_verbs = [
        "usage",
        "usage",
        "new",
        "sessions",
        "usage",
        "usage",
        "sessions",
        "exec",
        "usage",
        "upload",
        "exec",
        "download",
        "download",
        "usage",
        "stop",
        "sessions",
    ]
    observed_verbs = [ln.strip() for ln in verb_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert observed_verbs == expected_verbs, (observed_verbs, rig)
    st_verbs = out.parent / "st" / "verbs.log"
    if st_verbs.is_file():
        assert [ln.strip() for ln in st_verbs.read_text(encoding="utf-8").splitlines() if ln.strip()] == expected_verbs


def test_gate_reject_stop_failure_keeps_session_open_so_trap_retries_stop():
    import json

    # 1. When both `stop_session gate` attempts fail on a rejected gate VM, `smoke_window.sh` must NOT clear
    #    SESSION_OPEN or open another VM under the same `-s`; it must keep SESSION_OPEN=1 and exit through
    #    the EXIT trap so `stop_all` retries `stop_session trap` for the open session.
    rig, job, out = _window(
        "normal",
        timeout=25,
        extra={
            "FAKE_GATE": "bad,good",
            "PIN_GATE_TRIES": "2",
            "PIN_GATE_SETTLE_S": "0",
            "PIN_STOP_SETTLE_S": "0",
            "FAKE_FAIL_VERB": "stop",
            "FAKE_FAIL_TRIES": "1,2",
            "FAKE_NEW_FAIL_TRIES": "2",
            "PIN_MOCK_S": "2",
        },
    )
    st = out.parent / "st"
    assert not job and not (st / "execs").exists(), (rig, job)
    assert "REFUSED GATE_STOP_FAILED:" in rig, rig
    assert (out / ".end").read_text(encoding="utf-8").strip() == "GATE_STOP_FAILED"
    assert (st / "verb-new-count").read_text(encoding="utf-8").strip() == "1", rig
    assert (st / "verb-stop-count").read_text(encoding="utf-8").strip() == "3", rig
    assert not (st / "open").exists(), "first gate VM stayed open and kept billing"
    stop_log = (out / "stop.log").read_text(encoding="utf-8")
    assert "STOP_FAILED caller=gate attempt=2/2" in stop_log, stop_log
    assert "STOP_COMPLETED caller=trap attempt=1/2" in stop_log, stop_log
    d = json.loads((out / "outcome.draft.json").read_text(encoding="utf-8"))
    assert d["end"] == "GATE_STOP_FAILED" and d["stop_path"] == "trap" and d["stop_attempts"] == 1 and d["stop_rc"] == 0, d

    # 2. If the trap's bounded stop attempts also fail (all 4 stops fail), `.session_open` stays set on disk
    #    and `stop_all` still runs both trap stop attempts cleanly.
    rig_all, _job_all, out_all = _window(
        "normal",
        timeout=25,
        extra={
            "FAKE_GATE": "bad,good",
            "PIN_GATE_TRIES": "2",
            "PIN_GATE_SETTLE_S": "0",
            "PIN_STOP_SETTLE_S": "0",
            "FAKE_FAIL_VERB": "stop",
            "FAKE_FAIL_TRIES": "1,2,3,4",
        },
    )
    st_all = out_all.parent / "st"
    assert (st_all / "verb-stop-count").read_text(encoding="utf-8").strip() == "4", rig_all
    assert (out_all / ".session_open").is_file(), "failed stop must never clear .session_open"
    stop_log_all = (out_all / "stop.log").read_text(encoding="utf-8")
    assert "STOP_FAILED caller=trap attempt=2/2" in stop_log_all, stop_log_all
    d_all = json.loads((out_all / "outcome.draft.json").read_text(encoding="utf-8"))
    assert d_all["end"] == "GATE_STOP_FAILED" and d_all["stop_path"] == "trap" and d_all["stop_attempts"] == 2 and d_all["stop_rc"] == 1, d_all


def test_process_group_reap_kills_sigint_sigterm_ignoring_grandchild_across_paths():
    import json
    import signal

    paths = [
        (
            "wall",
            {
                "PIN_WALL_S": "2",
                "PIN_MOCK_S": "30",
                "FAKE_EXEC_IGNORE_TERM": "1",
                "PIN_KILL_GRACE_S": "1",
            },
            ("wall",),
        ),
        (
            "hung_after_pin_result",
            {
                "PIN_MOCK_S": "1",
                "PIN_WATCH_S": "1",
                "FAKE_EXEC_HANG_AFTER_DONE_S": "25",
                "PIN_KILL_ESCALATE_S": "2",
            },
            ("done",),
        ),
        (
            "hanging_stop",
            {
                "PIN_MOCK_S": "1",
                "FAKE_HANG_VERB": "stop",
                "FAKE_HANG_TRIES": "1",
                "PIN_STOP_TIMEOUT_S": "1",
                "PIN_KILL_GRACE_S": "1",
            },
            ("done", "exec"),
        ),
    ]
    survivors: list[tuple[str, int]] = []
    cleanup_pids: list[int] = []
    try:
        for label, path_extra, expected_ends in paths:
            rig, _job, out = _window(
                "normal",
                timeout=22,
                extra={
                    "PIN_GATE": "0",
                    "PIN_GATE_SETTLE_S": "0",
                    "PIN_STOP_SETTLE_S": "0",
                    "FAKE_EXEC_GRANDCHILD_IGNORE_SIGNALS": "1",
                    "FAKE_EXEC_GRANDCHILD_S": "120",
                    **path_extra,
                },
            )
            gc_file = out.parent / "st" / "exec-grandchild.pids"
            assert gc_file.is_file(), f"{label}: missing exec-grandchild.pids: {rig}"
            gc_pids = [int(ln.split()[0]) for ln in gc_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert gc_pids, f"{label}: empty exec-grandchild.pids"
            cleanup_pids.extend(gc_pids)
            for gpid in gc_pids:
                if _pid_alive(gpid):
                    survivors.append((label, gpid))
            d = json.loads((out / "outcome.draft.json").read_text(encoding="utf-8"))
            assert d["end"] in expected_ends, (label, d, rig)
            if label == "hanging_stop":
                assert d["stop_attempts"] == 2 and d["stop_rc"] == 0, d
        assert not survivors, f"SIGINT/SIGTERM-ignoring exec grandchild survived reap: {survivors}"
    finally:
        for gpid in cleanup_pids:
            try:
                os.kill(gpid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_pid_guard_rejects_zero_one_and_own_pgid_in_reap_and_end_window():
    import json
    import signal
    import time

    # 1. Intercept dangerous kills (`kill -- -0`, `kill -- -1`, `kill -- -$SELF_PGID`, `kill -TERM 0`, `kill -TERM 1`)
    #    via a safe BASH_ENV wrapper so a regression on `0` or `1` logs `DANGEROUS_KILL` without signaling the host,
    #    exercising both `end_window` (`CAP REACHED` + `PIN_KILL_ESCALATE_S`) and `watcher_handle_launcher_gone` (`reap_exec_group`).
    for case in ("0", "1", "SELF"):
        for mode in ("end_window", "watcher_reap"):
            tmp = Path(tempfile.mkdtemp(prefix=f"fakewin-pidguard-{case}-{mode}-"))
            binfile = tmp / "bin.dat"
            binfile.write_bytes(b"x" * 1000)
            out = tmp / "out"
            tap_log = tmp / "kill_tap.log"
            tap_sh = tmp / "kill_tap.sh"
            tap_sh.write_text(
                "if [ -z \"${_TAP_MAIN_PGID:-}\" ]; then\n"
                "  _TAP_MAIN_PGID=$(ps -o pgid= -p \"$$\" 2>/dev/null | tr -d ' ')\n"
                "  export _TAP_MAIN_PGID\n"
                "fi\n"
                "kill() {\n"
                "  local -a args=(\"$@\")\n"
                "  local i=0 len=${#args[@]} a\n"
                "  if [ \"$len\" -ge 1 ]; then\n"
                "    if [ \"${args[0]}\" = \"-s\" ] || [ \"${args[0]}\" = \"-n\" ]; then\n"
                "      i=2\n"
                "    elif [ \"${args[0]}\" = \"--\" ]; then\n"
                "      i=1\n"
                "    elif [[ \"${args[0]}\" == -* ]]; then\n"
                "      i=1\n"
                "    fi\n"
                "  fi\n"
                "  if [ \"$i\" -lt \"$len\" ] && [ \"${args[$i]}\" = \"--\" ]; then\n"
                "    i=$((i + 1))\n"
                "  fi\n"
                "  while [ \"$i\" -lt \"$len\" ]; do\n"
                "    a=\"${args[$i]}\"\n"
                "    case \"$a\" in\n"
                "      0|-0|1|-1|\"-$_TAP_MAIN_PGID\")\n"
                "        printf 'DANGEROUS_KILL %s\\n' \"$*\" >> \"$KILL_TAP_LOG\"\n"
                "        return 0\n"
                "        ;;\n"
                "    esac\n"
                "    i=$((i + 1))\n"
                "  done\n"
                "  builtin kill \"$@\"\n"
                "}\n",
                encoding="utf-8",
                newline="\n",
            )
            env = {
                **os.environ,
                "PATH": f"{FAKE}:{os.environ['PATH']}",
                "BASH_ENV": str(tap_sh),
                "KILL_TAP_LOG": str(tap_log),
                "FAKE_ST": str(tmp / "st"),
                "FAKE_MODE": "normal",
                "PIN_OPEN_LOCK": str(tmp / "open.lock"),
                "PIN_GATE": "0",
                "PIN_GATE_SETTLE_S": "0",
                "PIN_STOP_SETTLE_S": "0",
                "PIN_GATE_MIN_DISK_GB": "0",
                "PIN_WATCH_S": "1",
                "PIN_WALL_S": "60",
                "PIN_SESSION": "fake",
                "PIN_CAP_UNITS": "0.03" if mode == "end_window" else "99",
                "PIN_CAP_MARGIN": "0.0256" if mode == "end_window" else "0.02",
                "PIN_DEADLINE_GRACE_S": "1",
                "PIN_KILL_ESCALATE_S": "1",
                "PIN_DOWNLOADS": "pin-result.json",
                "PIN_SKIP_BINARY": "1",
                "PIN_JOB_SCRIPT": "mock_job.py",
                "PIN_MOCK_S": "30",
                "PIN_MOCK_EVERY_S": "1",
                "PIN_MOCK_SILENT": "1",
                "PIN_HIGH_MEM": "0",
                "PIN_MAX_RATE": "6",
                "PIN_RATE_POLL_S": "0",
                "PIN_FETCH_ALLOW_S": "2",
                "PIN_STOP_LOCK_TIMEOUT_S": "1",
                "PIN_STOP_TIMEOUT_S": "1",
                "PIN_KILL_GRACE_S": "1",
            }
            proc = subprocess.Popen(
                ["bash", str(ROOT / "scripts/colab/smoke_window.sh"), str(binfile), str(out)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            real_exec_pid = None
            try:
                t_wait = time.monotonic() + 10
                while time.monotonic() < t_wait and not (out / ".exec.pid").is_file():
                    time.sleep(0.05)
                assert (out / ".exec.pid").is_file(), (case, mode)
                real_exec_pid = int((out / ".exec.pid").read_text(encoding="utf-8").strip())
                bad_val = str(proc.pid) if case == "SELF" else case
                (out / ".exec.pid").write_text(f"{bad_val}\n", encoding="utf-8")
                if mode == "end_window":
                    t_end = time.monotonic() + 10
                    while time.monotonic() < t_end and not (out / ".end").is_file():
                        time.sleep(0.05)
                    assert (out / ".end").is_file(), (case, mode)
                    # Wait past PIN_KILL_ESCALATE_S=1s so the escalation subshell runs too.
                    time.sleep(1.5)
                    try:
                        os.killpg(real_exec_pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.communicate(timeout=15)
                else:
                    os.kill(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=5)
                    t_done = time.monotonic() + 10
                    while time.monotonic() < t_done and not (out / ".stop_completed").is_file():
                        time.sleep(0.05)
                    assert (out / ".stop_completed").is_file(), (case, mode)
            finally:
                if real_exec_pid is not None:
                    try:
                        os.killpg(real_exec_pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                for stream in (proc.stdout, proc.stderr):
                    if stream is not None and not stream.closed:
                        stream.close()
                if proc.poll() is None:
                    proc.wait(timeout=5)
            recorded = tap_log.read_text(encoding="utf-8") if tap_log.is_file() else ""
            assert not recorded, f"{case} ({mode}) attempted dangerous kill:\n{recorded}"

    # 2. Un-shimmed SELF_PGID survival check: overwriting .exec.pid with our own PGID during end_window must not
    #    cause the script to SIGKILL itself.
    tmp_s = Path(tempfile.mkdtemp(prefix="fakewin-selfpgid-real-"))
    bin_s = tmp_s / "bin.dat"
    bin_s.write_bytes(b"x" * 1000)
    out_s = tmp_s / "out"
    env_s = {
        **os.environ,
        "PATH": f"{FAKE}:{os.environ['PATH']}",
        "FAKE_ST": str(tmp_s / "st"),
        "FAKE_MODE": "normal",
        "PIN_OPEN_LOCK": str(tmp_s / "open.lock"),
        "PIN_GATE": "0",
        "PIN_GATE_SETTLE_S": "0",
        "PIN_STOP_SETTLE_S": "0",
        "PIN_GATE_MIN_DISK_GB": "0",
        "PIN_WATCH_S": "1",
        "PIN_WALL_S": "60",
        "PIN_SESSION": "fake",
        "PIN_CAP_UNITS": "0.03",
        "PIN_CAP_MARGIN": "0.0256",
        "PIN_DEADLINE_GRACE_S": "1",
        "PIN_KILL_ESCALATE_S": "1",
        "PIN_DOWNLOADS": "pin-result.json",
        "PIN_SKIP_BINARY": "1",
        "PIN_JOB_SCRIPT": "mock_job.py",
        "PIN_MOCK_S": "30",
        "PIN_MOCK_EVERY_S": "1",
        "PIN_MOCK_SILENT": "1",
        "PIN_HIGH_MEM": "0",
        "PIN_MAX_RATE": "6",
        "PIN_RATE_POLL_S": "0",
        "PIN_FETCH_ALLOW_S": "2",
        "PIN_STOP_LOCK_TIMEOUT_S": "1",
        "PIN_STOP_TIMEOUT_S": "1",
        "PIN_KILL_GRACE_S": "1",
    }
    proc_s = subprocess.Popen(
        ["bash", str(ROOT / "scripts/colab/smoke_window.sh"), str(bin_s), str(out_s)],
        env=env_s,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    real_exec_s = None
    try:
        t_wait_s = time.monotonic() + 10
        while time.monotonic() < t_wait_s and not (out_s / ".exec.pid").is_file():
            time.sleep(0.05)
        assert (out_s / ".exec.pid").is_file()
        real_exec_s = int((out_s / ".exec.pid").read_text(encoding="utf-8").strip())
        (out_s / ".exec.pid").write_text(f"{proc_s.pid}\n", encoding="utf-8")
        t_end_s = time.monotonic() + 10
        while time.monotonic() < t_end_s and not (out_s / ".end").is_file():
            time.sleep(0.05)
        assert (out_s / ".end").is_file()
        time.sleep(1.5)
        try:
            os.killpg(real_exec_s, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out_txt, err_txt = proc_s.communicate(timeout=15)
    finally:
        if real_exec_s is not None:
            try:
                os.killpg(real_exec_s, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            os.killpg(proc_s.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        for stream in (proc_s.stdout, proc_s.stderr):
            if stream is not None and not stream.closed:
                stream.close()
        if proc_s.poll() is None:
            proc_s.wait(timeout=5)
    assert proc_s.returncode == 0, (proc_s.returncode, out_txt, err_txt)
    d_s = json.loads((out_s / "outcome.draft.json").read_text(encoding="utf-8"))
    assert d_s["stop_path"] == "trap" and not (tmp_s / "st" / "open").exists(), d_s


def test_watcher_launcher_gone_skips_exec_reap_when_exec_already_finished():
    import json
    import signal
    import time

    tmp = Path(tempfile.mkdtemp(prefix="fakewin-watcher-reuse-"))
    binfile = tmp / "bin.dat"
    binfile.write_bytes(b"x" * 1000)
    out = tmp / "out"
    st = tmp / "st"
    env = {
        **os.environ,
        "PATH": f"{FAKE}:{os.environ['PATH']}",
        "FAKE_ST": str(st),
        "FAKE_MODE": "normal",
        "PIN_OPEN_LOCK": str(tmp / "open.lock"),
        "PIN_GATE": "0",
        "PIN_GATE_SETTLE_S": "0",
        "PIN_STOP_SETTLE_S": "0",
        "PIN_GATE_MIN_DISK_GB": "0",
        "PIN_WATCH_S": "60",
        "PIN_COPYBACK_S": "0",
        "PIN_WALL_S": "120",
        "PIN_SESSION": "fake",
        "PIN_CAP_UNITS": "99",
        "PIN_CAP_MARGIN": "0.02",
        "PIN_DOWNLOADS": "pin-result.json",
        "PIN_SKIP_BINARY": "1",
        "PIN_JOB_SCRIPT": "mock_job.py",
        "PIN_MOCK_S": "1",
        "PIN_MOCK_EVERY_S": "1",
        "PIN_MOCK_SILENT": "1",
        "PIN_HIGH_MEM": "0",
        "PIN_MAX_RATE": "6",
        "PIN_RATE_POLL_S": "0",
        "PIN_DEADLINE_GRACE_S": "2",
        "PIN_FETCH_ALLOW_S": "2",
        "PIN_STOP_LOCK_TIMEOUT_S": "1",
        "PIN_STOP_TIMEOUT_S": "1",
        "PIN_KILL_GRACE_S": "1",
        "FAKE_HANG_VERB": "download",
        "FAKE_HANG_TRIES": "2",
        "FAKE_HANG_S": "30",
    }
    dummy = None
    proc = subprocess.Popen(
        ["bash", str(ROOT / "scripts/colab/smoke_window.sh"), str(binfile), str(out)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        t_wait = time.monotonic() + 15
        while time.monotonic() < t_wait:
            if (out / ".exec.pid").is_file() and not (out / ".exec.running").exists() and (st / "verb-download-count").is_file():
                break
            time.sleep(0.05)
        assert (out / ".exec.pid").is_file() and not (out / ".exec.running").exists(), "exec did not finish cleanly before exit fetch"
        dummy = subprocess.Popen(["sleep", "30"], start_new_session=True)
        (out / ".exec.pid").write_text(f"{dummy.pid}\n", encoding="utf-8")
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=5)
        t_done = time.monotonic() + 10
        while time.monotonic() < t_done and not ((out / ".stop_completed").is_file() and (out / "outcome.draft.json").is_file()):
            time.sleep(0.05)
        assert (out / ".stop_completed").is_file() and (out / "outcome.draft.json").is_file()
        assert _pid_alive(dummy.pid), "watcher reaped reused PID even though .exec.running was absent"
        d = json.loads((out / "outcome.draft.json").read_text(encoding="utf-8"))
        assert d["stop_path"] == "watcher", d
        assert not (st / "open").exists()
    finally:
        if dummy is not None:
            try:
                os.killpg(dummy.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            if dummy.poll() is None:
                dummy.wait(timeout=5)
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        for stream in (proc.stdout, proc.stderr):
            if stream is not None and not stream.closed:
                stream.close()
        if proc.poll() is None:
            proc.wait(timeout=5)


# ---- RS04: legacy pin_window.sh, pin_window_split.sh, lock_common.sh, and smoke_window.sh safety hardening ----

def _make_multisession_colab(tmp: Path) -> tuple[Path, Path]:
    """Create a per-test multi-session fake `colab` CLI that preserves neighbor sessions across runs."""

    shim_dir = tmp / "multi_colab"
    shim_dir.mkdir(parents=True, exist_ok=True)
    st = tmp / "st"
    (st / "sessions").mkdir(parents=True, exist_ok=True)
    (st / "rates").mkdir(parents=True, exist_ok=True)
    colab = shim_dir / "colab"
    colab.write_text(
        "#!/usr/bin/env bash\n"
        "set -u\n"
        'ST="${FAKE_ST:?FAKE_ST}"\n'
        'mkdir -p "$ST/sessions" "$ST/rates"\n'
        'while [ $# -gt 0 ]; do case "$1" in --config) shift 2;; *) break;; esac; done\n'
        'cmd="$1"; shift\n'
        'case "$cmd" in\n'
        '  usage)\n'
        '    n_open=$(find "$ST/sessions" -maxdepth 1 -type f | wc -l | tr -d " ")\n'
        '    total_rate=$(awk \'BEGIN{s=0} {s+=$1} END{printf "%.2f", s}\' "$ST"/rates/* 2>/dev/null || echo "0.00")\n'
        '    echo "Current balance: 100.00 compute units"\n'
        '    echo "Usage rate: ${total_rate}/hr"\n'
        '    echo "Active assignments: ${n_open}"\n'
        '    ;;\n'
        '  new)\n'
        '    hw="CPU"; shape="Standard"; sess="default"; args_all="$*"\n'
        '    while [ $# -gt 0 ]; do\n'
        '      case "$1" in\n'
        '        --gpu) hw="$2"; shift 2;;\n'
        '        --high-mem) shape="High-RAM"; shift;;\n'
        '        -s) sess="$2"; shift 2;;\n'
        '        *) shift;;\n'
        '      esac\n'
        '    done\n'
        '    if [ "$hw" = L4 ] || [ "$hw" = V5E1 ] || [ "$hw" = V6E1 ]; then shape="High-RAM"; fi\n'
        '    variant="GPU"; [ "$hw" = CPU ] && variant="CPU"\n'
        '    echo "[$sess] $args_all" >> "$ST/new-args.log"\n'
        '    echo "[$sess] gpu-a100-s-kkb-usc1b2-$sess | Hardware: $hw | Shape: $shape | Variant: $variant" > "$ST/sessions/$sess"\n'
        '    if [ "$hw" = CPU ]; then\n'
        '      r="0.26"\n'
        '    else\n'
        '      r="${FAKE_GPU_RATE:-5.30}"\n'
        '    fi\n'
        '    echo "$r" > "$ST/rates/$sess"\n'
        '    mkdir -p "$ST/vm-$sess/content/pin"\n'
        '    echo "[colab] Session READY."\n'
        '    ;;\n'
        '  sessions)\n'
        '    if ls "$ST"/sessions/* >/dev/null 2>&1; then\n'
        '      cat "$ST"/sessions/*\n'
        '    else\n'
        '      echo "[colab] No active sessions found on server."\n'
        '    fi\n'
        '    ;;\n'
        '  stop)\n'
        '    sess=""\n'
        '    while [ $# -gt 0 ]; do case "$1" in -s) sess="$2"; shift 2;; *) shift;; esac; done\n'
        '    echo "$sess" >> "$ST/stopped.log"\n'
        '    rm -f "$ST/sessions/$sess" "$ST/rates/$sess"\n'
        '    echo "[colab] Session terminated."\n'
        '    ;;\n'
        '  status)\n'
        '    sess="default"\n'
        '    while [ $# -gt 0 ]; do case "$1" in -s) sess="$2"; shift 2;; *) shift;; esac; done\n'
        '    [ -n "${FAKE_LEAK_URL:-}" ] && echo "$FAKE_LEAK_URL"\n'
        '    if [ -f "$ST/busy-$sess" ]; then echo "[fake] Status: BUSY"; else echo "[fake] Status: IDLE"; fi\n'
        '    ;;\n'
        '  upload)\n'
        '    sess="default"\n'
        '    while [ $# -gt 0 ]; do case "$1" in -s) sess="$2"; shift 2;; *) break;; esac; done\n'
        '    mkdir -p "$ST/vm-$sess$(dirname "$2")"\n'
        '    cp "$1" "$ST/vm-$sess$2"\n'
        '    echo "[colab] Uploaded"\n'
        '    ;;\n'
        '  download)\n'
        '    sess="default"\n'
        '    while [ $# -gt 0 ]; do case "$1" in -s) sess="$2"; shift 2;; *) break;; esac; done\n'
        '    if [ ! -f "$ST/sessions/$sess" ]; then echo "[colab] Session not found."; exit 1; fi\n'
        '    if [ -f "$ST/vm-$sess$1" ]; then\n'
        '      cp "$ST/vm-$sess$1" "$2"\n'
        '      echo "[colab] Downloaded"\n'
        '    else\n'
        '      echo "[colab] Download failed: $1"\n'
        '      exit 1\n'
        '    fi\n'
        '    ;;\n'
        '  exec)\n'
        '    sess="default"; file=""; envs=()\n'
        '    while [ $# -gt 0 ]; do\n'
        '      case "$1" in\n'
        '        -s) sess="$2"; shift 2;;\n'
        '        -f) file="$2"; shift 2;;\n'
        '        --env) envs+=("$2"); shift 2;;\n'
        '        --timeout) shift 2;;\n'
        '        *) shift;;\n'
        '      esac\n'
        '    done\n'
        '    if [ "$(basename "$file")" = vm_gate.py ]; then\n'
        '      echo \'VM_GATE {"ok": true, "why": [], "gpu_name": "NVIDIA A100-SXM4-40GB", "disk_free_gb": 204.2}\'\n'
        '      exit 0\n'
        '    fi\n'
        '    [ -n "${FAKE_LEAK_URL:-}" ] && echo "$FAKE_LEAK_URL"\n'
        '    printf "%s\\n" "${envs[@]}" > "$ST/exec-env-$sess.log"\n'
        '    touch "$ST/busy-$sess"\n'
        '    trap "rm -f \'$ST/busy-$sess\'" EXIT\n'
        '    env "${envs[@]}" PIN_CONTENT="$ST/vm-$sess/content" PIN_WORK="$ST/vm-$sess/content/pin" python3 "$file"\n'
        '    ;;\n'
        'esac\n',
        encoding="utf-8",
        newline="\n",
    )
    colab.chmod(0o755)
    return shim_dir, st


def test_colab_shell_scripts_pass_bash_n_syntax_check():
    scripts = [
        ROOT / "scripts/colab/pin_window.sh",
        ROOT / "scripts/colab/pin_window_split.sh",
        ROOT / "scripts/colab/smoke_window.sh",
        ROOT / "scripts/colab/lock_common.sh",
        ROOT / "scripts/colab/preflight_resolve.sh",
        ROOT / "scripts/colab/relock.sh",
        ROOT / "scripts/verify.sh",
    ]
    for script in scripts:
        raw = script.read_bytes()
        assert b"\r" not in raw, f"{script.name} contains CR line endings"
        res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, timeout=15, check=False)
        assert res.returncode == 0, f"bash -n failed for {script.name}: {res.stderr}"


def test_pin_window_sh_stops_only_own_session_leaves_neighbour_running_and_refuses_missing_guards():
    import json

    tmp = Path(tempfile.mkdtemp(prefix="fakewin-pinsh-"))
    shim_dir, st = _make_multisession_colab(tmp)
    # Seed a live neighbour session that MUST NOT be stopped.
    (st / "sessions" / "neighbor").write_text(
        "[neighbor] gpu-a100-s-kkb-usc1b2-neighbor | Hardware: A100 | Shape: Standard | Variant: GPU\n",
        encoding="utf-8",
    )
    (st / "rates" / "neighbor").write_text("4.10\n", encoding="utf-8")

    base_env = {
        **os.environ,
        "PATH": f"{shim_dir}:{os.environ['PATH']}",
        "FAKE_ST": str(st),
        "PIN_OPEN_LOCK": str(tmp / "open.lock"),
        "PIN_GATE_MIN_DISK_GB": "0",
        "PIN_GATE": "0",
        "PIN_GATE_SETTLE_S": "0",
        "PIN_STOP_SETTLE_S": "0",
        "PIN_UPLOAD_RETRY_SLEEP_S": "0",
        "PIN_RATE_POLL_S": "0",
        "PIN_WATCH_S": "1",
        "PIN_WALL_S": "60",
        "PIN_CAP_UNITS": "99",
        "PIN_CAP_MARGIN": "0.02",
        "PIN_DEADLINE_GRACE_S": "2",
        "PIN_FETCH_ALLOW_S": "2",
        "PIN_STOP_LOCK_TIMEOUT_S": "1",
        "PIN_STOP_TIMEOUT_S": "1",
        "PIN_KILL_GRACE_S": "1",
        "PIN_JOB_SCRIPT": "mock_job.py",
        "PIN_MOCK_S": "1",
        "PIN_MOCK_EVERY_S": "0.5",
        "PIN_MOCK_SILENT": "1",
        "PIN_DOWNLOADS": "pin-result.json",
    }

    # 1. Missing --shape and --max-rate refuse before touching Colab.
    r_no_shape = subprocess.run(
        ["bash", str(ROOT / "scripts/colab/pin_window.sh"), str(tmp / "out-noshape")],
        env=base_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert r_no_shape.returncode == 2 and "REFUSED SHAPE_REQUIRED" in r_no_shape.stderr, r_no_shape.stderr
    assert not (st / "new-args.log").exists()

    r_no_rate = subprocess.run(
        ["bash", str(ROOT / "scripts/colab/pin_window.sh"), "--shape", "standard", str(tmp / "out-norate")],
        env=base_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert r_no_rate.returncode == 2 and "PIN_MAX_RATE" in r_no_rate.stderr, r_no_rate.stderr
    assert not (st / "new-args.log").exists()

    # 2. Normal run stops ONLY its own session `pin`, leaves `[neighbor]` active, sets PIN_ROLE=all, and scrubs tokens.
    secret = "colab-runtime-proxy-token=secret999"
    out_ok = tmp / "out-ok"
    r_ok = subprocess.run(
        ["bash", str(ROOT / "scripts/colab/pin_window.sh"), "--max-rate", "6", "--shape", "standard", str(out_ok)],
        env={**base_env, "FAKE_LEAK_URL": f"https://example.invalid/?{secret}"},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert r_ok.returncode == 0, (r_ok.returncode, r_ok.stdout, r_ok.stderr)
    assert (st / "sessions" / "neighbor").is_file(), "pin_window.sh killed neighbor session!"
    assert not (st / "sessions" / "pin").exists()
    stopped = (st / "stopped.log").read_text(encoding="utf-8").splitlines()
    assert stopped == ["pin"], stopped
    assert "PIN_ROLE=all" in (st / "exec-env-pin.log").read_text(encoding="utf-8").splitlines()
    assert json.loads((out_ok / "rate.json").read_text(encoding="utf-8"))["verdict"] == "ok"
    assert "secret999" not in r_ok.stdout + r_ok.stderr
    for p in out_ok.rglob("*"):
        if p.is_file():
            assert b"secret999" not in p.read_bytes(), p

    # 3. Rate-above-max refusal ALSO stops only `pin` and leaves `[neighbor]` untouched.
    out_ref = tmp / "out-refuse"
    r_ref = subprocess.run(
        ["bash", str(ROOT / "scripts/colab/pin_window.sh"), "--max-rate", "4", "--shape", "standard", str(out_ref)],
        env={**base_env, "FAKE_GPU_RATE": "8.88"},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert r_ref.returncode == 5 and "REFUSED RATE_ABOVE_MAX" in r_ref.stdout, (r_ref.returncode, r_ref.stdout, r_ref.stderr)
    assert (st / "sessions" / "neighbor").is_file(), "pin_window.sh killed neighbor session on refusal!"
    stopped2 = (st / "stopped.log").read_text(encoding="utf-8").splitlines()
    assert stopped2 == ["pin", "pin"], stopped2


def test_pin_window_split_sh_stops_only_own_sessions_leaves_neighbour_running():
    import json

    tmp = Path(tempfile.mkdtemp(prefix="fakewin-splitsh-"))
    shim_dir, st = _make_multisession_colab(tmp)
    (st / "sessions" / "neighbor").write_text(
        "[neighbor] gpu-a100-s-kkb-usc1b2-neighbor | Hardware: A100 | Shape: Standard | Variant: GPU\n",
        encoding="utf-8",
    )
    (st / "rates" / "neighbor").write_text("4.10\n", encoding="utf-8")

    base_env = {
        **os.environ,
        "PATH": f"{shim_dir}:{os.environ['PATH']}",
        "FAKE_ST": str(st),
        "PIN_OPEN_LOCK": str(tmp / "open.lock"),
        "PIN_GATE_MIN_DISK_GB": "0",
        "PIN_GATE": "0",
        "PIN_GATE_SETTLE_S": "0",
        "PIN_STOP_SETTLE_S": "0",
        "PIN_UPLOAD_RETRY_SLEEP_S": "0",
        "PIN_RATE_POLL_S": "0",
        "PIN_WATCH_S": "1",
        "PIN_WALL_S": "60",
        "PIN_CAP_UNITS": "99",
        "PIN_CAP_MARGIN": "0.02",
        "PIN_DEADLINE_GRACE_S": "2",
        "PIN_FETCH_ALLOW_S": "2",
        "PIN_STOP_LOCK_TIMEOUT_S": "1",
        "PIN_STOP_TIMEOUT_S": "1",
        "PIN_KILL_GRACE_S": "1",
        "PIN_JOB_SCRIPT": "mock_job.py",
        "PIN_MOCK_S": "1",
        "PIN_MOCK_EVERY_S": "0.5",
        "PIN_MOCK_SILENT": "1",
        "PIN_BUILD_DOWNLOADS": "pin-result.json",
        "PIN_CONVERT_DOWNLOADS": "pin-result.json",
    }

    # 1. Missing --max-rate or --shape fails preflight before opening any VM.
    r_bad = subprocess.run(
        ["bash", str(ROOT / "scripts/colab/pin_window_split.sh"), str(tmp / "out-bad")],
        env=base_env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert r_bad.returncode == 2 and not (st / "new-args.log").exists(), (r_bad.returncode, r_bad.stderr)

    # 2. Full split run launches pinb (A100, build) + pinc (CPU High-RAM, convert), stops only pinb & pinc, preserves neighbor.
    out = tmp / "out-split"
    r_ok = subprocess.run(
        ["bash", str(ROOT / "scripts/colab/pin_window_split.sh"), "--max-rate", "6", "--shape", "standard", str(out)],
        env=base_env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert r_ok.returncode == 0, (r_ok.returncode, r_ok.stdout, r_ok.stderr)
    assert (st / "sessions" / "neighbor").is_file(), "pin_window_split.sh killed neighbor session!"
    assert not (st / "sessions" / "pinb").exists() and not (st / "sessions" / "pinc").exists()
    stopped = set((st / "stopped.log").read_text(encoding="utf-8").splitlines())
    assert stopped == {"pinb", "pinc"}, stopped
    assert "PIN_ROLE=build" in (st / "exec-env-pinb.log").read_text(encoding="utf-8").splitlines()
    assert "PIN_ROLE=convert" in (st / "exec-env-pinc.log").read_text(encoding="utf-8").splitlines()
    assert json.loads((out / "build" / "rate.json").read_text(encoding="utf-8"))["verdict"] == "ok"
    assert json.loads((out / "convert" / "rate.json").read_text(encoding="utf-8"))["verdict"] == "ok"

    # 3. Single-shape L4 with --high-mem is never passed to `colab new` (smoke_window omits --high-mem for L4/V5E1/V6E1).
    smoke_src = (ROOT / "scripts/colab/smoke_window.sh").read_text(encoding="utf-8")
    assert "L4|V5E1|V6E1) ;;" in smoke_src


def test_lock_common_sh_uv_checksum_verification_and_open_lock():
    tmp = Path(tempfile.mkdtemp(prefix="fakewin-lockcommon-"))
    fake_py = tmp / "fake_python.sh"
    pip_log = tmp / "pip_args.log"
    req_copy = tmp / "captured_req.txt"
    fake_py.write_text(
        "#!/usr/bin/env bash\n"
        'if [ "${1:-}" = -m ] && [ "${2:-}" = pip ]; then\n'
        f'  printf "%s\\n" "$*" > "{pip_log}"\n'
        '  shift 2\n'
        '  while [ $# -gt 0 ]; do\n'
        f'    if [ "$1" = -r ]; then cp "$2" "{req_copy}"; fi\n'
        '    shift\n'
        '  done\n'
        '  exit 0\n'
        'fi\n'
        'if [ "${1:-}" = -m ] && [ "${2:-}" = uv ] && [ "${3:-}" = --version ]; then\n'
        '  echo "uv ${FAKE_UV_VER:-0.13.5} (pinned)"\n'
        '  exit 0\n'
        'fi\n'
        'exit 1\n',
        encoding="utf-8",
        newline="\n",
    )
    fake_py.chmod(0o755)

    lock_common = str(ROOT / "scripts/colab/lock_common.sh")
    r_ok = subprocess.run(
        ["bash", "-c", f'set -euo pipefail; refuse() {{ echo "REFUSED: $1: $2" >&2; exit 2; }}; source "{lock_common}"; lock_install_uv_verified "{fake_py}"'],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert r_ok.returncode == 0, (r_ok.returncode, r_ok.stdout, r_ok.stderr)
    pip_args = pip_log.read_text(encoding="utf-8")
    assert "--require-hashes" in pip_args and "--only-binary=:all:" in pip_args and "--no-deps" in pip_args, pip_args
    req_text = req_copy.read_text(encoding="utf-8").strip()
    assert req_text == "uv==0.13.5 --hash=sha256:fa8d26e08e34c29c0c4e820cf3181757086d547240b4f4d31ff1d8bd810ca946", req_text

    # Mismatched uv version after install refuses UV_VERSION_MISMATCH.
    r_bad_ver = subprocess.run(
        ["bash", "-c", f'set -euo pipefail; refuse() {{ echo "REFUSED: $1: $2" >&2; exit 2; }}; source "{lock_common}"; lock_install_uv_verified "{fake_py}"'],
        env={**os.environ, "FAKE_UV_VER": "0.9.5"},
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert r_bad_ver.returncode == 2 and "UV_VERSION_MISMATCH" in r_bad_ver.stderr, r_bad_ver.stderr

    # Shared open-lock helper acquires, releases, and refuses OPEN_LOCK_TIMEOUT under contention.
    lock_file = tmp / "shared.lock"
    holder = subprocess.Popen(["bash", "-c", f'exec 9>"{lock_file}"; flock 9; sleep 10'])
    try:
        import time

        time.sleep(0.2)
        r_busy = subprocess.run(
            ["bash", "-c", f'set -euo pipefail; refuse() {{ echo "REFUSED: $1: $2" >&2; exit 2; }}; source "{lock_common}"; colab_open_lock_acquire "{lock_file}" 1'],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert r_busy.returncode == 2 and "OPEN_LOCK_TIMEOUT" in r_busy.stderr, r_busy.stderr
    finally:
        holder.terminate()
        holder.wait(timeout=5)

    r_free = subprocess.run(
        ["bash", "-c", f'set -euo pipefail; refuse() {{ echo "REFUSED: $1: $2" >&2; exit 2; }}; source "{lock_common}"; colab_open_lock_acquire "{lock_file}" 2; colab_open_lock_release'],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert r_free.returncode == 0, r_free.stderr


if __name__ == "__main__":  # WSL on the rig: no pytest needed
    only = set(sys.argv[1:])
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (not only or name in only):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as e:
                failed += 1
                print(f"FAIL {name}: {str(e)[:1500]}")
    sys.exit(1 if failed else 0)
