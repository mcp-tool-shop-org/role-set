# Contributing to role-set

Thank you for contributing to **role-set** (`mcp-tool-shop-org/role-set`).

## Development Setup

`role-set` supports Python 3.13+ (with 3.15 as the primary target) and uses
[uv](https://docs.astral.sh/uv/) with a time-bounded `uv.lock` (`uv.lock.exclude-newer`,
see `docs/colab-locks.md`):

```bash
git clone https://github.com/mcp-tool-shop-org/role-set.git
cd role-set
uv sync --frozen
```

For the Astro/Starlight landing and handbook site under `site/` (Node.js 22+):

```bash
cd site
npm ci
npm run build
```

## Running Tests

Run the CPU-only test suite with warnings treated as errors (excluding the slow
exhaustive `sweep` marker):

```bash
uv run pytest -W error -m "not sweep" -n auto
```

Line coverage has a 90% floor configured in `pyproject.toml` and `codecov.yml`.
`scripts/verify.sh` / `scripts/verify.ps1` run install, tests, and the offline
CLI checks (`role-set plan` and `role-set puzzle-check` on fixtures).

## Linting, Dependency Audits, and Repository Map

Run Ruff and OSV dependency audits before opening a pull request:

```bash
ruff check src tests scripts fuzz
pip-audit -s osv --skip-editable
cd site && npm audit --audit-level=high
```

Whenever tracked directories or top-level files are added, renamed, or removed,
update and verify the committed Atlas repository map:

```bash
npx --yes @dogfood-lab/atlas@1.28.0 map
npx --yes @dogfood-lab/atlas@1.28.0 check
```

## Fuzzing

An Atheris fuzz harness lives at `fuzz/fuzz_role_set.py`, exercising loopback
endpoint/model guards (`role_set.guards`), card-values loading and `fold_system`
(`role_set.cards`), proven model registry loading (`role_set.proven`), defect
catalog JSONL parsing (`role_set.defects`), NAICS domain table loading
(`role_set.domains`), exclusion-state SHA-256 verification (`role_set.exclusion`),
role-pack manifest verification (`role_set.pack`), receipt firewall and question
parsing (`role_set.ingest`), puzzle model parsing (`role_set.puzzle`), cost
estimation (`role_set.cost`), and CLI argument parsing (`role_set.cli`).

A deterministic seed, malformed-input, and random-byte corpus runs under `pytest`
on every platform without requiring a native `libFuzzer` wheel:

```bash
uv run pytest tests/test_fuzz_corpus.py --no-cov -W error
```

On Linux with `atheris` installed, run continuous coverage-guided fuzzing directly:

```bash
python fuzz/fuzz_role_set.py -max_total_time=60
```

## Pull Request Workflow

1. Create a focused branch from `main`.
2. Add or update tests alongside any parser, validator, generator, or CLI change.
3. Keep every GitHub Actions workflow step pinned to a 40-character commit SHA
   with a `# vX.Y.Z` version comment (enforced by `tests/test_python_support.py`).
4. Ensure `ruff check src tests scripts fuzz`, `pytest -W error -m "not sweep"`,
   and `npx --yes @dogfood-lab/atlas@1.28.0 check` all exit `0`.
5. Open a pull request against `main` with a clear summary of what changed and why.

For security vulnerabilities, do **not** open a public issue; follow the private
disclosure instructions in [SECURITY.md](SECURITY.md).
