# One local check matching CI: ruff lint, install, tests (-W error), atlas check, site npm audit,
# a plan, and the puzzle-check fixture. No model is loaded. A real write is not part of this script.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

if (Get-Command ruff -ErrorAction SilentlyContinue) {
    ruff check src tests scripts fuzz
} else {
    uvx ruff==0.16.6 check src tests scripts fuzz
}
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

uv sync --frozen
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# pytest follows pyproject addopts, including -m "not sweep" and --cov-fail-under=90.
uv run pytest -W error
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

npx --yes @dogfood-lab/atlas@1.28.0 check
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Push-Location site
try {
    npm ci
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    npm audit --audit-level=high
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}

$plan = Join-Path ([System.IO.Path]::GetTempPath()) "role-set-verify-plan.json"
try {
    uv run role-set plan --lessons T02,T03 --seed 0 --out $plan
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    uv run role-set puzzle-check tests/fixtures/puzzle-check/sample.jsonl
    exit $LASTEXITCODE
} finally {
    Remove-Item -Force -ErrorAction SilentlyContinue $plan
}
