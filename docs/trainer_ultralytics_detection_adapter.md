# Ultralytics YOLO Detection Planning Adapter

## Scope

Stable adapter ID: `ultralytics-yolo-detection`.

Supported family/task: `yolo11-detection` / object detection. The adapter
plans Nano, Small, and Medium; Phase 1F executes only Nano and Small. It
validates a bounded model/configuration and current
candidate compatibility, recommends deterministic defaults, returns a bounded
resource placeholder, and constructs an in-memory draft specification.

It never launches a process, imports Ultralytics in FastAPI, evaluates a
checkpoint independently, or registers/activates a model. Execution data,
event normalization, and artifact validation remain separate from executor
process ownership.

## Compatibility and provenance

Direct boxes use `EXPLICIT_BOX`. Valid class-resolved instance polygons may
derive axis-aligned boxes and use `DERIVED_FROM_POLYGON`. Explicit boxes take
precedence over alternate export representations so totals are not stacked.
Confirmed-empty app approvals use `CONFIRMED_EMPTY` and contribute negative
images.

`DERIVED_FROM_INSTANCE_MASK` is defined for future versioning but unused.
Current source masks expose no authoritative target class or instance-splitting
policy, so they fail with `AMBIGUOUS_SEMANTIC_MASK`. Invalid geometry,
unresolved labels, stale/unapproved app output, unsupported types, and unknown
candidate IDs remain incompatible.

## Draft and parameters

Draft states are `empty`, `needs_model`, `needs_candidates`, `validating`,
`needs_review`, `valid`, `stale`, and `error`. A valid draft has one
planning-capable family, one source, at least one compatible candidate, no
selected incompatibilities, a resolved class map, and current analysis. It
still sets `can_start_training=false`.

The versioned schema exposes base family (`YOLO11`), model size
(`nano`/`small`/`medium`), image size (320–1536, multiple of 32), epochs
(1–1000), validation percentage (5–50), seed, and pretrained intent. Unknown
fields are rejected; shell commands, YAML, environment variables, and
arbitrary arguments cannot be supplied.

The class preview preserves active label-list IDs and order, rejects blank or
case-insensitive duplicate names, and writes no `data.yaml`.

## Phase 1D-A frozen planning inputs

The validated draft now has a semantic digest covering selected stable IDs,
compatibility/provenance, frozen class-map structure, normalized parameters,
adapter schema and conversion-policy versions. The snapshot specification
freezes those same validated parameters; validation percentage and seed are
shown in the split panel but remain the adapter's authoritative values.

Pretrained intent requires one compatible local registry entry for the exact
Nano/Small/Medium size. File-only validation checks the known catalog filename
below the trusted weights root, containment, size, availability and SHA-256.
It never calls `default_weights_path()`, so the Ultralytics automatic download
helper is unreachable. It never imports Ultralytics or deserializes the
checkpoint. From-scratch intent stores no checkpoint and emits a warning.

Split policy and conversion policy remain framework-neutral specification
inputs. The adapter still builds no command, framework-native dataset,
`data.yaml`, execution bundle, run, event, evaluation, or registration entry.

## Phase 1D-B snapshot boundary

The approved generic specification can now be materialized as a transactional
immutable snapshot. This remains adapter-independent, framework-neutral data
preparation: canonical detection JSON preserves explicit-box,
polygon-derived-box, and confirmed-empty provenance, while class-map and
validated parameter files freeze the Phase 1C/1D-A planning values.

The Phase 1E `local` executor is registered independently from this adapter and
supports only a framework-neutral structured dry run. Its sealed bundle records
the adapter identity and normalized parameters but emits no YOLO framework
files, imports no Ultralytics training code, loads/downloads no checkpoint,
and starts no training. The worker verifies only the generic immutable snapshot
and execution protocol. Details are in `docs/trainer_local_execution.md`.

## Phase 1F execution boundary

The real parameter schema adds batch (1–64), workers (0–8), CPU or `cuda:0`,
AMP, and patience (0–100), and bounds epochs at 1–500. It remains authoritative
for real local execution, while framework-data conversion and artifact
normalization remain adapter concerns and process supervision remains
executor-owned. The real worker uses a checksum-verified local checkpoint,
structured Ultralytics callbacks, attempt-contained output, and a strict
checkpoint/metric report. Medium is rejected as planning-only at execution
validation. Evaluation and model registration methods remain deferred. See
`docs/trainer_ultralytics_local_training.md`.
