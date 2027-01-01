# Python tests

## Directory ownership

- `tests/ci/` contains the small required CI contract suite.
- `tests/core/` covers core I/O, geometry, and annotation behavior.
- `tests/backend/` covers API, dataset, annotation, export, and AI workflows.
- `tests/integration/` covers application-level lifecycle behavior.
- `tests/models/` contains deterministic model-runtime checks and opt-in inference tests.
- `tests/helpers/` holds shared test builders and fixtures.
- `tests/manual/` holds interactive checks and notebooks; unittest discovery does not run them.

The full-suite command sets the repository root as unittest's import top-level so application `core` and `models` imports resolve to the production packages.

## Default and required commands

With the project environment active, run from the repository root:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -t . -p "test_*.py" -v
```

Run the required CI subset:

```sh
python -m unittest discover -s tests/ci -p "test_*.py" -v
```

The required hosted workflow is defined in
[pr-quality-gate.yml](../.github/workflows/pr-quality-gate.yml). In addition
to the small contract suite, both Python jobs select immutable Trainer,
storage and native-supervision regressions. The scientific/continuation and
dataset/partition/recovery groups include class-map import isolation,
checkpoint-specific metrics, stateful and expanded continuation, recovery
contracts, live observations, reviewed approval, migration and partition
integrity.

The lightweight lock does not include model frameworks or psutil. The new
candidate-performance and local-CUDA modules are therefore selected by their
dependency-free test methods in required CI. Their full modules (including
parallel/memory policy checks requiring psutil) remain part of the complete
application-environment regression. Native cgroup and model-training cases
remain explicit qualification opt-ins. Do not treat a skip as a native pass.

The required Chromium job runs the following mocked Trainer and Model Lake
specifications using the existing CI Playwright configuration:

```sh
npm --prefix gui/frontend run test:e2e -- training-run-history.spec.ts model-lake.spec.ts trainer-bulk-approval.spec.ts trainer-partition-planner.spec.ts training-resume.spec.ts
```

The lightweight lock excludes model runtimes. Keep native Linux containment,
broker and writable-provider qualification steps mandatory.

Run the local annotation and export checks with the application environment:

```sh
python -m gui.golden.golden_export_proof
python -m gui.golden.golden_core_vs_web_export
```

## Model-heavy opt-in

The pretrained SAM inference checks may download weights, use available GPU resources, or access Hugging Face. They are skipped unless explicitly enabled. They are not enabled by CI.

```powershell
$env:CRACK_TO_LABEL_RUN_MODEL_TESTS = "1"
python -m unittest -v tests.models.segmentation.test_sam_runners
```

Provide the corresponding local weight environment variables to avoid pretrained weight acquisition.

## Manual checks

Files under `tests/manual/` do not use the `test_*.py` discovery pattern. They may require a local dataset, desktop GUI, visual review, or explicit model setup.

## Known regressions

Narrow `unittest.expectedFailure` markers document specific known contract violations. They must not hide unrelated failures. An unexpected success means the defect is fixed and the marker should be removed.

## Future-feature tests

Capability-gated tests skip only while their required API is unavailable. When the capability exists, imports and test failures are allowed to surface normally.
