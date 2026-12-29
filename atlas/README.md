# role-set: how it works

Mapped at 2026-12-29 from commit 6f701f9 by Atlas 1.28.0.

## What this is

role-set plans every slot of a role-shaping batch, has a loopback model write only the writer's parts, and passes each item through aspire-si's gates. It never rents a pod. (written by a person)

10 parts, mostly Python (129 files), shell (9), CSS (2), TypeScript (2), Astro (1), JavaScript (1) and PowerShell (1). Work enters through 5 doors; the busiest is CI, which reaches 5 parts. It publishes to PyPI. It deploys a site to GitHub Pages. People run role-set.

## What changed since 2026-12-08 (df16def)

- CI's push trigger now also names `site/**` and no longer names `site/package*.json`.
- CI now also runs site/astro.config.mjs and site/src/.
- roles/domains/naics-2022.json is now also read by docs/role-set-design.md.
- roles/verifier/ is now also read by docs/role-set-design.md.
- scripts/colab/lock_common.sh is now read by tests/test_cli.py.
- And 7 more new writers and readers of places.
- 60 files changed content, across 7 parts.

## What comes in

1. **CI.** On a pull request; on a push to main touching 13 paths; or by hand. Runs site/astro.config.mjs, site/src/ and tests/.
2. **Deploy site to GitHub Pages.** On a push to main touching 2 paths; or by hand. Runs site/astro.config.mjs and site/src/.
3. **Release.** When a tag matching `v*` is pushed. Checks src/role_set/.
4. **OpenSSF Scorecard.** On a `branch_protection_rule` event; on a schedule (`13 5 * * 5`), Friday at 05:13 UTC; or by hand. Runs no file this map can see.
5. **role-set** (a command people run). Runs src/role_set/cli.py.

## What happens through CI

1. The workflow runs site/astro.config.mjs and site/src/ in site and tests/ in tests.
2. That reaches fuzz (1 file), scripts (15 files) and src (43 files).
3. It uploads coverage to Codecov.

## Who reads the results

CI writes nothing this map can see.

## The other doors

**Deploy site to GitHub Pages** runs site/astro.config.mjs and site/src/, and deploys the site.

**Release** checks src/role_set/, publishes to PyPI, creates a GitHub release, and uploads release-assets/* and files named at run time to the release.

**OpenSSF Scorecard** runs no file this map can see and uploads a SARIF report to code scanning.

**role-set** (a command people run) runs src/role_set/cli.py.

## What breaks what

- **src** is imported by 2 parts (fuzz, scripts), and by 1 more only from tests; it sits on the path of 3 doors.
- **tests** is imported by 1 part (scripts) and sits on the path of 1 door.
- **site** is imported by no other part and sits on the path of 2 doors.
- **fuzz** is imported only from tests, by 1 part (tests), and sits on the path of 1 door.
- **scripts** is imported only from tests, by 1 part (tests), and sits on the path of 1 door.
- **roles/domains/naics-2022.json** is written by scripts and read by scripts and src; a hand edit reaches every reader.

## What tends to change together

- **src/role_set/generate/build.py** and **src/role_set/generate/recipes.py** changed together in 6 of 11 commits, inside the src part.
- **src/role_set/mock.py** and **tests/test_runner.py** changed together in 15 of 30 commits, and the tests part imports the src part.
- **src/role_set/readout.py** and **tests/test_paid_run_data.py** changed together in 7 of 14 commits, and the tests part imports the src part.
- **src/role_set/generate/recipes.py** and **tests/test_generate.py** changed together in 6 of 12 commits, and the tests part imports the src part.

7 files changed together with their own tests, as expected.

Confidence is low: fewer than 25 source files reach 10 revisions in the window.

Window: 180 days; a pair counts from 3 shared commits, since 24 source files reach 10 revisions and the floor had fallen; it rises back to 10 when 25 do.

## What no test touches

Every code part is imported by at least one test.

## Written but never read

Every written place has a reader.

## Helpers that look duplicated

No two parts export a helper that looks alike.

## Generated, never hand-edited

- **roles/domains/naics-2022.json** is written by scripts/naics_table.py when run from the repository root, and committed.
- **src/role_set/generate/t10_capacity.json** is written by scripts/t10_cell_capacity.py.
- **src/role_set/generate/t10_cells.json** has a block written by scripts/t10_usable_cells.py.
- **src/role_set/generate/t10_record.json** is written by scripts/t10_variety_record.py.
- **src/role_set/generate/t11_catalogue.json** has a block written by scripts/t11_catalogue.py.
- **src/role_set/generate/t12_catalogue.json** has a block written by scripts/t12_catalogue.py.

## Hand-authored

People write .github/, docs/, the repository root and site/. The data in assets/ is written by no code this map names; 9 writes with paths built at run time may land here.

## Where to start

src/role_set/cli.py → src/role_set/autostart.py → src/role_set/guards.py

Read those in order to follow one run of role-set end to end. This path follows role-set (a command people run) from its entry, since CI runs only tests and scripts that import no code here.

## What this map cannot see

- 8 imports could not be resolved: `scripts/batchdrift/replay.py` imports `pin_window`, which is no module on its import path and no declared dependency, twice; `scripts/colab/pin_window.py` imports `replay`, which is no module on its import path and no declared dependency; `tests/test_batchdrift.py` imports `build_requests60`, which is no module on its import path and no declared dependency; and 4 more.
- 9 writes and 33 reads use paths built at run time and are not named here.
- 73 writes and 162 reads go to a path their caller passes, not to this repository.
- 9 writes and 7 reads go to the directory the command is run in or a path their caller passes, not to this repository.
- 15 reads go to the directory the command is run in, not to this repository.
- Statistics confidence is low: fewer than 25 source files reach 10 revisions in the window.

Regenerate with `npx --yes @dogfood-lab/atlas map`.
