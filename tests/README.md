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
