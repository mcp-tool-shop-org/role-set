---
title: Usage
description: The runner, the paid launcher, and the readout you run afterward.
sidebar:
  order: 2
---

`write` is the runner. `pilot-auto` is the one-paste launcher around it for a paid sitting. `readout` is a separate command you run on the directory the runner left behind. None of the three is a training-set export.

## plan

`plan` fixes every slot from a seed, with no model call. `--domains roles/domains/naics-2022.json` adds two things a real batch needs (BUILD-SPEC B2):

- **A domain** for every slot that carries material or a passage: kind A, C, D, verdict-type E, and the C and D apply slots. Domains are NAICS 2022 subsectors, distinct within a lesson and dealt evenly across a batch. An ESCALATE slot takes a code mapped to its escalation domain: the trades that hold that qualification.
- **A frame** for every framing (C, D and verdict-type E): `ask`, `question`, `situation_then_ask` or `line_question`, balanced within a lesson. A frame shapes only the framing before `Material:`; the layout of the user turn never changes. The `FRAME` gate checks the structure, and a `line_question` may not point at the answer: no digits, and no four words in a row from the material.

The table is built by `scripts/naics_table.py` from the US Census Bureau's source file, pinned by sha256 and URL, with titles verbatim. A real `write` refuses a plan without domains. Additional planning flags: `--buffers` (add buffer slots and write a `.sha256` sidecar), `--apply` (apply-only C/D slots), `--pilot` (20-slot T02 wave pilot), `--pilot-twins` (T04 apply twins for the pilot), `--exclusion-state` (count earlier batches in the skeleton floor), and `--side-pairing default|verdict_safe`.

## write

A mock was the getting-started path. A run that calls a model names both models' `llama-server` endpoints, the pins the wave script measured, the partition and the machine line. An endpoint has to be plain `http` on `127.0.0.1` with a port. `https`, a name, or a missing port is refused before a request is built.

```text
uv run role-set write --plan plan.json --pack roles/verifier --out out \
  --cards card-values.json \
  --endpoint http://127.0.0.1:8080/v1 --model nemotron-3.5-super-vl-120b-a12b --writer-gguf-sha256 <sha256> \
  --critic-endpoint http://127.0.0.1:8081/v1 --critic-model muse-glimmer-30b --critic-gguf-sha256 <sha256> \
  --llama-server-sha256 <sha256> --machine machine.json --partition trial:j1-wave1
```

`--cards` (pointing at rnd's `card-values.json`) is required on every real `write` run so writer and critic run at their maker-documented sampling and chat-template settings. The grant and the heartbeat (`--grant`, `--heartbeat`) are required unless the machine line names a Colab VM or a pod, and always on the rig. `--no-critic` skips the second reader. That flag is a dry run. Items can pass it without the check a real batch is supposed to have.

The heartbeat file is judged by its modified time. It has to be under 60 seconds old. The file is not opened. `llama-server` has no unload: the wave script that started it stops it.

`--concurrency` defaults to 1. `--stop-after-minutes` starts no new slot after the budget. Slots already running finish. `--pool` points at a harvested excerpt file. `--training` passes training-set data files (each with its `.models.jsonl` sidecar) for an apply plan. Exemplar (`--exemplar-repo`, `--exemplar-commit`, `--exemplar-files`, `--exemplar-exclude`) and stuck-rule (`--stuck-repo`, `--stuck-commit`) flags are optional and are recorded on the receipts when you pass them. `--call-journal` and `--reuse-calls` record and replay finished model calls across resumes. `--prior-drafts` chains writer card pins across a rewrite wave when an earlier critique header omitted them. `--closed-form` takes the gates' closed-form settings for written kind-E variants as JSON, for example `'{"carry": "either"}'`: keyed carry (`verbatim`, `paraphrase` or `either`), the content-word share, the distractor margin and near-copy guard, and the span. Left unset, the pinned gates' defaults apply. The gates check the values, the writer's brief states the setting, and every receipt records the settings used. Additional study settings include `--critique-scope all|verdict`, `--cannot-tell-construction default|coarse_vs_sharp`, `--domain-scope default|framing_only`, `--side-pairing default|verdict_safe`, `--post-refusal-span`, and `--verdict-prompt old|defined|exclusive`. The full flag list is `role-set write --help`.

### Waves

`--wave` splits a batch into runs that each load one model, so the writer and the critic never have to share a card or a host:

| Wave | Loads | Does |
|---|---|---|
| `write` | the writer | Writes each slot's draft and runs every mechanical check, up to and including role words. A mechanical refusal is retried at once. A draft that passes waits for the critic. |
| `critique` | the critic | Runs the mechanical checks again on each waiting draft, then the critic and the acceptance checks against the batch's accepted rows. A pass is accepted, with its receipt. A refusal waits for a rewrite. |
| `rewrite` | the writer | Continues each refused draft's own conversation: the draft, then the refusal and its suggestion. |

```text
uv run role-set write --wave write --plan plan.json --pack roles/verifier --out w1 <writer flags>
uv run role-set write --wave critique --drafts w1/wave-drafts.jsonl --plan plan.json --pack roles/verifier --out c1 <critic flags>
uv run role-set write --wave rewrite --drafts c1/wave-drafts.jsonl --plan plan.json --pack roles/verifier --out r1 <writer flags>
```

Run `critique` and `rewrite` in turn until the result shows no draft `awaiting_critique` or `needs_rewrite`.

- **`wave-drafts.jsonl` is the only hand-off.** It holds every slot of the batch: its conversation, attempts, refusals and state, plus the batch's pins, the andon's counts and a record of every wave with its input file's sha256. Each wave seals it with `wave-drafts.jsonl.sha256` beside it, in `sha256sum`'s format; the next wave refuses a file that doesn't match its seal, so move both files together.
- **One attempt budget per slot runs across all waves:** three attempts, the first draft and two replacements. A slot that spends it is dropped, and the andon counts the drop in whichever wave it happens.
- **A wave refuses a drafts file written under other pins.** The plan, pack, partition, gates, exemplars, stuck rule and training set must match in every wave, and in a rewrite wave the writer's pins must match too.
- **The batch check runs in the wave that leaves nothing pending.** It's skipped when the andon stopped any cell, as inline.
- **`--mock` covers every wave.** CI checks that a mock batch split into waves accepts the same rows, with the same receipts apart from the wave fields, as one inline run.

### Across batches

`--exclusion-state` takes the `exclusion-state.json` the previous batch left. The run checks every draft against the rows earlier batches accepted, as well as its own, so no material, opening or framing comes back in a later batch. When it finishes, it writes the updated state beside its rows. A plan already in the state is refused, so a rerun starts from the state before it. `role-set plan --exclusion-state` makes the puzzle-skeleton floor count earlier batches too.

### Where the files go

| You passed | Directory |
|---|---|
| `--mock` | `<out>/mock/` |
| a rehearsal-only writer | `<out>/rehearsal/` |
| anything else | `<out>/` |

A rehearsal-only writer is refused if that directory is not named `rehearsal`. Mock output and rehearsal output are kept off the path a later step might treat as a real batch.

Inside the directory, a finished run has `batch-report.json`. Accepted rows, when there are any, are in `accepted.jsonl`, with one receipt per row in `receipts.jsonl` and a review copy in `review.jsonl`. Every writer call, accepted or refused, is appended to `drafts.jsonl`. Refusals are also in `refusals.jsonl`. A run that accepts nothing has no receipts. Pilot 3 is that case: the engine hung, and nothing was written.

Exit 2 means the run was refused before it started, or it halted. Exit 0 means it finished without a halt. A halt is still a finished directory: the batch report is written on the way out.

## readout

`readout` needs `batch-report.json` in the directory you name. It writes `readout.json` and `readout.md` there, or to `--out` if you pass one. `--compare` takes earlier run directories. It ends by listing the defect classes no check covers yet, from `roles/verifier/defects.jsonl` (or the file `--catalog` names), so the open gaps are in front of every run.

```text
uv run role-set readout --run out/mock
uv run role-set readout --run out --compare out/earlier
```

The report is per lesson and kind, for a run that passed and for a run that failed. It does not decide that a row is training data. That decision is R&D's key-check and a second read.

## pilot-auto

This was the 2026-10-11 pilots' paid path. Its script still names the pilots' Qwen writer and Gemma critic, which aren't on `writers.json`, so `write` refuses it until the wave scripts replace it. The tests do not call it against a live endpoint. CI uses `write --mock`.

```text
uv run role-set pilot-auto <port> <grant> <HH:MM UTC> <work directory>
```

The four arguments are the lane's port on the loopback, the critic's grant, the pod's hard deadline as `HH:MM` UTC, and a work directory that already holds `plan.json`, `pack/`, and `pool.jsonl`. Attempts are written under `attempt-N/`. `--serve-by`, also `HH:MM` UTC, gives up if the lane has not started serving by then.

The command waits for the lane, writes, and can relaunch after a lost-call stop. It does not rent the pod and it does not shut the pod down. If the engine hangs, the pod is still offrig's to stop. Pilot 3 was the first run of this command. It cost $2.80 and wrote nothing.

Exit 0 means the attempts list is non-empty. Exit 3 means it is empty.

## harvest

`harvest` builds the local excerpt pool `write --pool` reads. You pass an allow-list JSON file (`{"repos": [{"name", "commit"}]}`) and a directory of clones named by those repos. The clone directory is not recorded in the pool.

```text
uv run role-set harvest --allow-list allow.json --clones <clone directory> --out out/pool.jsonl
```

Exit 0 means the pool has excerpts. Exit 2 means it does not.

## puzzle-check

```text
uv run role-set puzzle-check tests/fixtures/puzzle-check/sample.jsonl
uv run role-set puzzle-check --json path/to/batch.jsonl
```

Each data file `<name>.jsonl` is read beside `<name>.models.jsonl`. `--stamp` writes `row_sha256` onto sidecar lines from the rows as they stand. Use that once, on purpose, when you are creating the sidecar. After that, a changed row no longer matches, which is the point. Give every data file in the directory in one run: a puzzle whose fact skeleton repeats an earlier one in any file given is refused, naming the first. Exit 1 means some check failed. The limits are on the [kinds page](./kinds/).

## rescore

`rescore` runs a blind second-critic rescore over a sampled set of each writer arm's `w0` drafts and writes `sample-manifest.json`, `rescore.json`, and `rescore-report.json` under `--out` (default `rescore`).

```text
uv run role-set rescore --runs pilot-out.tar --pack roles/verifier --cards card-values.json \
  --critic-endpoint http://127.0.0.1:8081/v1 --critic-model muse-glimmer-30b \
  --critic-gguf-sha256 <sha256> --seed 0 --out rescore
```

Pass `--runs` (one or more `pilot-out.tar` archives) or repeatable `--drafts <arm>=<w0 wave-drafts.jsonl>,<w1 wave-drafts.jsonl>` pairs. Add `--writers` to override `writers.json`, or `--mock` to run with `MockCritic` without a served model. Exit 2 means an input, pin, family, or blinding check failed.

## critic-eval

`critic-eval` scores every item of a sealed set (`waves.read` verifies its `.sha256` seal) with the critic's verdict check and, for kind C, the flaw check only (no trait votes), writing `critic-eval.jsonl` and `critic-eval-report.json` under `--out` (default `critic-eval`).

```text
uv run role-set critic-eval --items sealed.jsonl --cards card-values.json \
  --critic-endpoint http://127.0.0.1:8081/v1 --critic-model muse-glimmer-30b \
  --critic-gguf-sha256 <sha256> --critic-seed 0 --out critic-eval
```

Optional flags: `--pack`, `--writers`, `--call-journal`, `--reuse-calls`, `--flaw-prompt old|new|trackb` (default `old`), `--verdict-prompt old|defined|exclusive`, `--checks all|verdict`, `--flaw-votes 1|3` (default `1`), `--verdict-from` (reuse verdict replies from an earlier `critic-eval.jsonl` with zero verdict calls), and `--mock`. When `--verdict-prompt` or `--checks` is omitted, environment variables `PIN_CRITIC_VERDICT_PROMPT` (default `old`) and `PIN_CRITIC_CHECKS` (default `all`) override those defaults.

## critic-rescore-offline

`critic-rescore-offline` re-scores recorded `critic-eval.jsonl` replies against any key under `P0`, `Pc`, `P2`, and (with two seeds) `P3`, with no model calls.

```text
uv run role-set critic-rescore-offline --eval critic-eval/critic-eval.jsonl --items sealed.jsonl --out critic-rescore-offline
```

Pass `--eval` (one or two `critic-eval.jsonl` files, required), optional `--items` (sealed items file), repeatable `--keys` (alternate key files), `--out` (directory or `.jsonl` path, default `critic-rescore-offline`), and `--mock` (allow mock gates fallback when `aspire-si-gates` is unavailable).

## The generator scripts

Puzzles the generator builds go through the same `puzzle-check`. The generator itself has no `role-set` command. Its T10 scripts (`scripts/t10_usable_cells.py`, `scripts/t10_cell_capacity.py`, and `scripts/t10_variety_record.py`) remake the committed tables and the record, and `scripts/t11_catalogue.py` and `scripts/t12_catalogue.py` build the T11 and T12 catalogues. When to run which, and in what order, is on [The T10 generator](./generator/) page.
