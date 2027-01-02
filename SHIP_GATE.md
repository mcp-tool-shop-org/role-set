# Ship Gate

> No repo is "done" until every applicable line is checked.
> Copy this into your repo root. Check items off per-release.

**Tags:** `[all]` every repo · `[npm]` `[pypi]` `[vsix]` `[desktop]` `[container]` published artifacts · `[mcp]` MCP servers · `[cli]` CLI tools

**This release:** 0.4.0 prototype (reconciled 2027-01-02 against `pyproject.toml` `0.4.0`). Lines re-checked carry 2027-01-02. A skipped line says why. Earlier lines keep the date they were checked.

---

## A. Security Baseline

- [x] `[all]` SECURITY.md exists (report email, supported versions, response timeline) — executed by `npx @mcptoolshop/shipcheck security-docs` (A1: present + reporting contact, not an empty stub) (2026-12-29; `SECURITY.md` supports `0.3.x`, reflects `llama-server` wave-script shutdown, CodeQL Default Setup active on GitHub, and weekly OpenSSF Scorecard SARIF runs via `.github/workflows/scorecard.yml`)
- [x] `[all]` README includes threat model paragraph (data touched, data NOT touched, permissions required) — executed by `npx @mcptoolshop/shipcheck security-docs` (A2: trust/threat-model section present + non-empty; *quality* is not machine-checkable) (2026-10-14, re-run: passed)
- [ ] `[all]` SKIP: `shipcheck secrets` exited 0 as a skip ("no publishable packages found"). It scans npm tarballs, and this repo is Python. Ticking the box would record a scan that did not run. The identity scan of a git archive is the scan this release runs before every push.
- [x] `[all]` No telemetry by default — state it explicitly even if obvious (2026-10-11, README and SECURITY.md)

### Default safety posture

- [ ] `[cli|mcp|desktop]` SKIP: no kill, delete, or restart command. `store void` appends a void and does not delete rows. Shutting a pod down is offrig's command, not this program's.
- [ ] `[cli|mcp|desktop]` SKIP: the operator names every path this program reads or writes. This release adds no sandbox.
- [ ] `[mcp]` SKIP: not an MCP server. There is no network server in this repo.
- [ ] `[mcp]` SKIP: not an MCP server.

## B. Error Handling

- [x] `[all]` Structured error contract (`--error-format json` emits `{"code", "message", "hint"}` JSON on stderr for both command exceptions and argparse usage errors; default `text` format preserves `REFUSED:` / `code:` / `hint:` output) (2027-01-02)
- [ ] `[cli]` SKIP: exit codes are per command, not 0 ok / 1 user error / 2 runtime / 3 partial. `plan`, `cost`, `pack`, `readout`, and `store` return 2 on a refusal and 0 otherwise. `ingest` returns 2 when the firewall refused any row. `write` returns 2 on a refusal or a halt. `critic-control` returns 2 when a leg misses its bar. `harvest` returns 2 when it wrote no excerpts. `puzzle-check` returns 1 when a check fails. `pilot-auto` returns 3 when `attempts` is empty.
- [x] `[cli]` `--debug` flag supported globally and on subcommands: appends the full Python traceback to stderr (or `"traceback"` field under `--error-format json`) when a command fails (2027-01-02)
- [ ] `[mcp]` SKIP: not an MCP server.
- [ ] `[mcp]` SKIP: not an MCP server.
- [ ] `[desktop]` SKIP: not a desktop app.
- [ ] `[vscode]` SKIP: not a VS Code extension.

## C. Operator Docs

- [x] `[all]` README is current: what it does, install, usage, supported platforms + runtime versions (2026-12-29; Python 3.13+ with 3.15 main target, `pip install role-set`, T10/T11/T12 generators, `rescore`, `critic-eval`, and `critic-rescore-offline` documented in handbook)
- [x] `[all]` CHANGELOG.md (Keep a Changelog format) (2026-12-08, `[0.3.1]` shipped, `[Unreleased]` heading preserved)
- [x] `[all]` LICENSE file present and repo states support status (2026-12-29, MIT; `SECURITY.md` and `site/src/content/docs/handbook/security.md` both list `0.3.x` as the supported prototype line)
- [x] `[cli]` `--help` output accurate for all commands and flags (2026-12-29, handbook examples updated with required `--cards` and `rescore` / `critic-eval` / `critic-rescore-offline` coverage)
- [ ] `[cli|mcp|desktop]` SKIP: no log-level flag. Run records go to `drafts.jsonl`, `refusals.jsonl`, and `batch-report.json`. There is no silent / normal / verbose / debug switch.
- [ ] `[mcp]` SKIP: not an MCP server.
- [ ] `[complex]` SKIP: the operator handbook is the Starlight handbook under `site/`, not a root `HANDBOOK.md`.

## D. Shipping Hygiene

- [x] `[all]` `verify` script exists (test + build + smoke in one command) (2026-12-29, `scripts/verify.ps1` and `scripts/verify.sh`: `uv sync --frozen`, `pytest` following `pyproject.toml` `addopts` `-m 'not sweep'`, `plan`, `puzzle-check`. No model.)
- [x] `[all]` Version in manifest matches git tag — executed by `npx @mcptoolshop/shipcheck manifest` (D2: manifest version not behind the newest released tag; `--expect <ver>` for a strict release-time match) (2026-12-29, `pyproject.toml` version `0.3.1` matches tag `v0.3.1`)
- [x] `[all]` Dependency scanning runs in CI (ecosystem-appropriate) — executed by `npx @mcptoolshop/shipcheck ci` (2026-12-29; `.github/workflows/ci.yml` `checks` job runs `pip-audit -s osv` against the frozen `uv.lock` export and network-resilient fail-closed `npm audit --audit-level=high` + `npm run build` on `site/`; `.github/workflows/pages.yml` also runs fail-closed `npm audit --audit-level=high` before deploy.)
- [x] `[all]` No known high/critical vulnerabilities in any dependency tree — executed by `npx @mcptoolshop/shipcheck deps` (2026-12-29; `site/` `npm audit --audit-level=moderate` and `--audit-level=high` both report `0 vulnerabilities`, and `pip-audit -s osv` reports `0` known vulnerabilities against `uv.lock`.)
- [ ] `[all]` SKIP: `.github/dependabot.yml` is committed for `github-actions`, `pip`, and `npm` (`/site`) with `open-pull-requests-limit: 0` per org OpenSSF Scorecard policy (Dependabot alerts stay enabled without unreviewed auto-PR spam; vulnerability enforcement is gated by CI `npm audit` and `pip-audit` above).
- [ ] `[npm]` SKIP: not an npm package.
- [ ] `[npm]` SKIP: not an npm package.
- [x] `[npm]` `engines.node` set · `[pypi]` `python_requires` set — executed by `npx @mcptoolshop/shipcheck manifest` (D6, checked per publishable package) (2026-10-29, `requires-python = ">=3.13"`)
- [x] `[npm]` Lockfile committed · `[pypi]` Clean wheel + sdist build — lockfile executed by `npx @mcptoolshop/shipcheck manifest` (D7); `.github/workflows/release.yml` builds wheel + sdist via `uv build`, attests SLSA build provenance (`actions/attest-build-provenance`), signs with keyless Cosign (`.sigstore.json`), publishes to PyPI via OIDC Trusted Publishing, and seals an immutable GitHub Release; `uv.lock` and `uv.lock.exclude-newer` are committed.
- [ ] `[vsix]` SKIP: not a VS Code extension.
- [ ] `[desktop]` SKIP: not a desktop app.

## E. Identity (soft gate — does not block ship)

- [x] `[all]` Logo in README header (2026-10-14, the brand URL returns 200; brand pull request 102 merged 2026-10-11)
- [x] `[all]` Translations (polyglot-mcp, 8 languages): the Publisher ran polyglot (TranslateGemma 27B, local) on the final 0.2.0 README and committed `README.*.md` to this branch (checked 2026-10-14)
- [x] `[org]` Landing page (@mcptoolshop/site-theme) (2026-10-14, `site` build wrote `dist/index.html`, `dist/handbook/index.html`, and `dist/pagefind/pagefind.js`; nine handbook pages, two new)
- [x] `[all]` GitHub repo metadata: description, homepage, topics (2026-10-14, `gh repo view` shows a description, the Pages homepage and three topics; refreshed strings for 0.2.0 are proposed to the Publisher, who runs `gh repo edit`)

---

## Gate Rules

**Hard gate (A–D):** Must pass before any version is tagged or published.
If a section doesn't apply, mark `SKIP:` with justification — don't leave it unchecked.

**Soft gate (E):** Should be done. Product ships without it, but isn't "whole."

**Executed vs attested.** `shipcheck audit` only *counts these checkboxes* — it does not read your repo, so a box can be green while the fact is false. The lines that say **"executed by `npx @mcptoolshop/shipcheck <gate>`"** are backed by a command that reads the real artifact and exits 1 on the real defect. Run those gates (they are wired into shipcheck's own `verify`); don't just tick their boxes. Executed today: **A1/A2** (`security-docs`), **A3** (`secrets`), **D2/D6/D7** (`manifest`), **D3-config + OIDC/provenance** (`ci`), **real vulnerabilities + alerting** (`deps`), **D5** (`pack`), plus front-door (`front-door`) and dogfood freshness (`dogfood`). Every other line is still an attestation you are vouching for. Note the two dependency layers: `ci` proves a scanner is *configured*; `deps` proves there are *no known vulnerabilities* — a repo can pass the first while failing the second.

**Checking off:**
```
- [x] `[all]` SECURITY.md exists (2026-02-27)
```

**Skipping:**
```
- [ ] `[pypi]` SKIP: not a Python project
```
