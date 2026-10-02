# Pull Request Quality Gate

The `PR Quality Gate` job is the stable required status check for pull requests into `main`. The workflow also runs for merge-queue checks and manual dispatch. All jobs use read-only repository permissions and run without secrets.

## Required checks

| Job | Runner | Purpose | Expected cold runtime |
| --- | --- | --- | --- |
| Repository Hygiene | `ubuntu-latest` | Compile the tracked Python application and CI suite | under 1 minute |
| Python Core | `ubuntu-latest` | Install the locked CI dependency group and run tracked regressions | 3–6 minutes |
| Frontend Build | `ubuntu-latest` | Install from the npm lockfile, type-check, and build the frontend | 3–6 minutes |
| Windows Compatibility | `windows-latest` | Run the same generated-fixture regressions on Windows | 3–7 minutes |
| PR Quality Gate | `ubuntu-latest` | Fail unless every required job completed successfully | under 1 minute |

The required job name is exactly `PR Quality Gate`. Keep every mandatory job in its `needs` list and check each result explicitly. Do not add workflow-level path filters or `continue-on-error` to required checks.

## Initial regression coverage

The tracked suite covers:

- Dataset index cache reuse and portable relative image paths.
- Windows separator normalization and split-aware export directory layout.
- Polygon serialization round trips, bounding-box normalization, and rejection of degenerate geometry.
- Annotation provenance round trips with machine-specific paths removed.
- Loading a generated image dataset through the dataset API without importing a model runtime.
- Preserving the loaded session when a replacement path is rejected before any state mutation.

All image and dataset fixtures are created under temporary directories and removed by the test framework.

## Python dependencies and tests

The Python suites are organized under `tests/ci/`, `tests/core/`, `tests/backend/`, `tests/integration/`, and `tests/models/`. Manual GUI and notebook checks live under `tests/manual/`. The required pull request gate runs the focused `tests/ci/` suite; broader automated suites remain optional until their runtime and environment requirements are assigned to a gate. Generated artifacts are ignored by their artifact/cache paths instead of a blanket `tests/*` rule. The Playwright specs remain frontend-local under `gui/web/frontend/e2e/`.

The profile in `.github/ci/requirements.in` is intentionally small and covers the dependencies used by the dataset API and core smoke tests. `.github/ci/check_requirements.py` checks that each declared package remains compatible with its project/backend constraints, and the lock file carries a digest of the profile so edits cannot silently leave the lock stale. Regenerate the universal hashed lock when the profile changes. The uv cache key includes both files. This avoids syncing the full application dependency graph, which includes model and CUDA packages unrelated to these checks. Do not add model packages, model weights, authentication, or training requirements to the CI profile.

From the repository root, local equivalents are:

```text
uv venv --python 3.12 .venv
uv pip sync --python .venv/Scripts/python.exe .github/ci/requirements.lock
.venv/Scripts/python.exe -m unittest discover -s tests/ci -v
python -m compileall -q core gui/web/backend collector tests/ci main.py
python .github/ci/check_requirements.py
```

The API smoke tests call only the dataset router functions with generated images in temporary directories. They do not import the full backend application entry point, which imports every AI router and model adapter. Add a lightweight full-application import check only after its model imports are separated from ordinary backend startup.

The failed-replacement test currently covers rejection before session mutation (a missing dataset path). Later failures during application/controller initialization are part of the open transactional-loading work in PR #2; keep that stronger regression in the CI suite when its implementation lands on `main`.

The Playwright suite stays outside this first required gate. It is tracked, but browser installation and the stability/runtime of the broader frontend/backend scenarios have not been established as a bounded CI check. The required frontend check is the existing `npm run build`, which runs TypeScript checking before Vite production output. `npm ci --no-audit` uses the checked-in lockfile without making an implicit advisory request on every PR; add a separate audit gate only after existing advisories are triaged. Electron packaging has no build script in the current package manifest.

## Protecting `main`

After this workflow has completed successfully at least once on `main`, configure repository branch protection or a ruleset for `main` to:

- require pull requests and the exact status check `PR Quality Gate`;
- require conversation resolution;
- block force pushes and branch deletion;
- disallow bypass for normal contributors;
- require one approval and dismiss stale approvals when the repository has another available reviewer;
- require the branch to be up to date only if the team accepts the extra CI reruns and queue delays it causes.

No GitHub repository settings are changed by this workflow implementation.

## Existing PR #2

After the CI workflow is merged into `main`, update PR #2 from the GitHub UI or synchronize its branch with `main` so GitHub emits a new `pull_request` event. Then check for the `PR Quality Gate` result on that PR. Re-running an older workflow run cannot load a workflow file that was absent from the original run's base revision. Do not add a source-only change solely to trigger CI.
