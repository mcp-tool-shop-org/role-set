#!/usr/bin/env bash
# One local check matching CI: ruff lint, install, tests (-W error), atlas check, site npm audit,
# a plan, and the puzzle-check fixture. No model is loaded. A real write is not part of this script.
set -euo pipefail
cd "$(dirname "$0")/.."

if command -v ruff >/dev/null 2>&1; then
  ruff check src tests scripts fuzz
else
  uvx ruff==0.16.6 check src tests scripts fuzz
fi

uv sync --frozen
# pytest follows pyproject addopts, including -m "not sweep" and --cov-fail-under=90.
uv run pytest -W error

npx --yes @dogfood-lab/atlas@1.28.0 check

(
  cd site
  npm ci
  npm audit --audit-level=high
)

plan="$(mktemp)"
trap 'rm -f "$plan"' EXIT
uv run role-set plan --lessons T02,T03 --seed 0 --out "$plan"
uv run role-set puzzle-check tests/fixtures/puzzle-check/sample.jsonl
