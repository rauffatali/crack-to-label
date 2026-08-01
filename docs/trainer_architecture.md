# Trainer Architecture

## Purpose

Trainer is the framework-independent seam for future model training. Phase 1A
adds capability discovery and user-interface structure only. It cannot prepare
data, create runs, launch work, evaluate checkpoints, or register models.

## Existing Model Lake relationship

The existing Model Lake remains the inference catalog in
`core/models/config.py`. Its 34 active catalog descriptors and the runner
selection in `core/models/registry.py` are unchanged. Trainer adds a separate,
read-only family linkage in `core/trainer/families.py`:

- a family ID is a stable machine-readable identifier;
- the display name is independent and may evolve without changing the ID;
- one family may reference multiple catalog entries when the same architecture
  and inference path appears under multiple tasks;
- framework, inference adapter, tasks, and checkpoint kinds are descriptive;
- `training_adapter_id` is reserved for registered operational support;
- planned work uses a separate `planned_training_adapter_id`.

All 34 active catalog entries are represented exactly once by 32 family
descriptors. Mask2Former and OneFormer each have one family descriptor covering
their semantic- and instance-segmentation catalog entries. Families that use
different inference paths, such as native Roboflow and Transformers RF-DETR,
remain separate.

## Adapter and executor separation

Inference runners continue to load checkpoints and predict. They gain no
training methods.

`TrainingAdapter` describes what and how a family trains: compatibility,
validated parameters, framework-native snapshot materialization, structured
execution bundles, normalized events, and artifact validation. It cannot
launch processes, manage PIDs, connect remotely, store credentials, mutate live
annotations, or activate models.

`TrainingExecutor` describes where and how a validated execution bundle runs:
compute-profile validation, future staging and allowlisted launch, status,
events, cancellation, reconciliation, artifact retrieval, and executor-owned
cleanup. It cannot interpret annotations, choose class mappings or families,
generate hyperparameters or evaluation metrics, or register models.

The inert `ExecutionBundleDescriptor` uses an entrypoint ID, validated argument
items, required artifact IDs, and framework/environment identities. It contains
no raw command, secret, arbitrary environment, or client-visible dataset path.
Its complete schema is deferred until immutable snapshot and run contracts
exist.

## Registries

Family, adapter, and executor registries:

- use stable IDs;
- reject duplicate IDs;
- list deterministically by ID;
- validate adapter family references;
- perform no model loading, framework initialization, probing, filesystem
  access, process launch, network access, or credential access.

Phase 1C registers one planning-only adapter and no executor. Other planned
adapter IDs remain roadmap metadata, not registry entries.

## Capability API

`GET /api/trainer/capabilities` is read-only and dataset-independent. Schema
version 2 returns:

```text
schema_version
trainer_status
model_families[]
  capability_schema_version
  family_id
  display_name
  framework_id
  inference_supported
  training_status
  training_adapter_id
  supported_inference_tasks[]
  supported_training_tasks[]
  required_annotation_representations[]
  supported_base_checkpoint_kinds[]
  local_training_supported
  remote_training_supported
  experimental
  unavailable_reason_code
  unavailable_reason
registered_training_adapters[]
registered_executors[]
can_start_training
unavailable_reasons[]
```

The backend calculates effective availability. `planning_available` means a
registered adapter can validate and construct a draft; it does not mean an
executor exists. Local support still requires both an adapter and a local
executor. YOLO11 detection is planning-available, while local/remote support
and global `can_start_training` remain false.

Registry initialization failures return a bounded 503 message without paths,
imports, stack traces, checkpoint details, or environment values.

## Phase 1A model browsing

The Trainer toolbar uses the existing robot icon and preserves the accessible
name `Trainer`. The New Training panel reuses the AI model selector's
presentation terminology and ordering through shared frontend-only helpers:

- Backend options are derived from capability `framework_id` values, with the
  existing `All` Backend behavior retained.
- Category options are derived from structured training and inference task
  fields. Trainer adds a frontend-only `All Categories` sentinel because its
  capability-card browser can display several matching families; this does not
  change the backend schema or the AI Model Dialog.
- Initial Backend and Category values are chosen deterministically by effective
  training-status priority (`available`, `experimental`, `planned`,
  `unsupported`) and then established selector/catalog order.
- Capability cards remain the model presentation and are filtered locally by
  Backend and Category. There is no Model selector or selected-model state.
- Filter changes do not refetch capabilities, alter routes, or mutate global
  dataset, annotation, or inference state.

Filters are collapsed by default. In that state only the accessible Filters
disclosure is shown above the model results: Backend, Category, Reset, filter
chips, and active-filter summary text are absent. Expanding reveals a compact,
inline, extensible panel containing Backend and Category plus Reset. Collapse
preserves local values, while Reset recalculates the deterministic initial
Backend and Category from the current response and leaves the panel expanded.
Selecting `All Categories` removes task filtering and deduplicates families by
stable ID; combining it with the existing `All` Backend option displays every
registered capability family exactly once.

The interface remains foundation-only: planned and unsupported cards are
informational, and Start Training remains disabled until operational adapter
and executor support exists.

## Versioning

Registry IDs are stable once released. Additive optional response fields may be
compatible within schema version 1. Renamed fields, removed fields, changed
meaning, or changed required values require a schema-version increase. The
frontend accepts version 1 and fails closed with a bounded retryable error for
unsupported future versions.

## Phase 1B training-data readiness

Phase 1B adds explicit image-level approval without creating a training draft
or snapshot. A successful canonical app annotation save atomically promotes a
per-image record under the canonical output root:

```text
output[/split]/trainer/content/<sha256-normalized-relative-path>.json
```

The record contains a schema version, normalized relative image identity,
canonical annotation SHA-256, ordered class-map SHA-256, annotation count,
unresolved-review flag, and unresolved labels. Empty saves retain this record,
so “saved and empty” is durably distinct from “never saved.”

Explicit approval is stored atomically in the same canonical output domain:

```text
output[/split]/trainer/approvals.json
```

An approval binds `approved_for_training` or `confirmed_empty` to the current
annotation and class-map digests. A later canonical annotation save changes the
content digest; a class-list/order change changes the live class-map digest.
Either makes the prior approval ineligible without deleting its audit record.
Non-empty approval also requires resolved labels and completed per-annotation
review. Confirmed-empty approval requires a current saved count of zero.

`GET /api/trainer/readiness` schema version 2 requires an explicit
`annotation_source` domain (`app_output` or `source_dataset`) and returns a
bounded page of annotated candidates. It never merges the domains. The
candidate order is normalized relative-path ascending, ordering version 1;
stable image IDs are SHA-256 values derived from that normalized identity.
Dataset total remains separate from candidate count.

The app inventory contains meaningful canonical app records, confirmed-empty
records, and stale/invalid review metadata tied to prior app work. Untouched
dataset images and source-only images are absent. App candidates keep the
digest-bound approval policy: only current approved or confirmed-empty records
are selectable. Existing canonical outputs created before Phase 1B require one
app save to create the digest record. `PUT /api/trainer/images/{id}/approval`
explicitly approves the current digests; `DELETE` revokes approval. Both writes
use the existing per-dataset export lock and atomic same-directory replacement.

The source inventory uses only `find_source_annotation_files()`. It recognizes
the already-supported singular/plural masks, YOLO boxes and polygons, COCO, and
VOC layouts, including split-aware nested image paths. It validates image and
annotation readability, unambiguous association, class resolution, and bounded
geometry without returning full geometry. Valid source annotations are
selectable without app approval; safe multiple-format cases are
`selectable_with_warning`; invalid or ambiguous cases are ineligible. Multiple
representations appear once under the stable image identity. Source annotations
remain read-only and are never imported or copied into app output.

`GET /api/trainer/readiness/selection` calculates `all` or `first_n` over the
complete deterministic candidate inventory, not merely the current page.
Ineligible records are skipped and excessive N selects the available maximum
while returning an explicit message. The frontend retains separate
component-local selected-ID sets for app and source candidates. Selection is
not approval, approval is not selection, and neither operation creates a
snapshot, run, split, or persistent draft.

The New Training page shows independent candidate counts on the two source
choices, source-specific compact summaries, backend pagination, and an
internally scrolling responsive image-card grid. Auto-filled 13.75rem columns
produce four or five cards per wide row, three around medium widths, and one or
two on narrow screens. The grid has a responsive bounded maximum height rather
than rendering the full inventory. Empty sources omit metrics and selection
controls; zero-selectable sources retain diagnostics but omit controls that
cannot act. Headers, selection controls, pagination, and the visible scrollbar
remain outside or available around the scroll body.

Candidate cards use the existing active-session
`GET /api/images/{image_id}/thumbnail` API rather than filesystem URLs. A
bounded aspect-preserving preview dominates each card and is lazy-loaded only
for the bounded readiness page; unreadable previews fall back to an accessible
placeholder without changing readiness. Checkbox and readiness badge occupy
stable upper corners. Filename is the primary identity, with normalized
parent-folder/split context and the relative identity retained as a tooltip.
Absolute paths are not presented.

Selection feedback now belongs to the Training candidates section: available
count is right-aligned with its heading, and selected count appears there only
for a non-empty selection. The former combined Training data header count is
absent. One restrained toolbar aligns Select all/Clear selection on the left
and the primary Select-first Apply group on the right; the groups stack at
narrow widths and use a spinner-free validated number field.

New Training remains mounted while another Trainer sub-tab is active. This
keeps the annotation-source preference and independent source-local selected
IDs, pages, and Select-first values component-local without a readiness
refetch. Leaving/reloading Trainer (including loading another dataset through
Setup) unmounts this owner and restores deterministic defaults. Readiness
refreshes continue to prune newly ineligible visible selections. No preference
is written to dataset metadata, browser storage, backend state, or app output.

## Current limitations

There is no persistent draft, physical snapshot, run storage, process execution,
hardware probe, GPU lease, parameter recommendation, framework training,
evaluation, model registration, remote compute, credentials, or cost
estimation. The UI contains no enabled Start action and creates no fake runs.
Manual edits made directly to exported format files outside the app are outside
the digest lifecycle; re-saving in the app is required before approval.

Generic readiness remains distinct from Phase 1C model compatibility. A future
combined-domain mode is deferred until an explicit conflict policy exists.

## Phase 1C planning adapter and draft

`ultralytics-yolo-detection` is the first concrete `TrainingAdapter`. It
supports only the `yolo11-detection` family and object detection. It supplies a
stable descriptor, bounded parameter schema, defaults and validation, base
model metadata, data compatibility, a bounded resource placeholder, and an
in-memory draft specification. Snapshot materialization, execution bundles,
event parsing, artifacts, evaluation, and registration raise an explicitly
deferred operation. The adapter never imports Ultralytics.

Planning endpoints are non-executing:

- `GET /api/trainer/adapters/{adapter_id}/parameters`;
- `POST /api/trainer/compatibility`;
- `POST /api/trainer/draft/validate`.

POST bodies contain a family ID, one annotation source, stable candidate IDs,
bounded parameter values, and result pagination. The backend resolves the
current authoritative inventory and class configuration. It returns
per-candidate compatibility, reason/provenance codes, representation and
instance totals, deterministic class-map preview, draft state, and safe
warnings. It creates no files, snapshots, runs, or processes.

Explicit class-resolved boxes are direct inputs (`EXPLICIT_BOX`). Valid
instance polygons are planning-compatible with a warning and deterministic
bounding-box derivation (`DERIVED_FROM_POLYGON`). Confirmed-empty approvals are
compatible negatives (`CONFIRMED_EMPTY`). Alternate formats are not stacked
when explicit boxes are available. Source masks currently establish only
readability and dimensions; they do not establish target class or instance
semantics. They are therefore incompatible under
`AMBIGUOUS_SEMANTIC_MASK`. `DERIVED_FROM_INSTANCE_MASK` remains a reserved,
zero-count provenance until an explicit class and instance policy exists.

The class preview preserves authoritative label-list order and IDs after
trimming display names. Blank labels and case-insensitive duplicate names make
the draft invalid. No filename inference occurs and no `data.yaml` is written.

The mounted New Training panel owns one selected planning family, separate
source-local candidate selections, compatibility results, class preview, and
parameter values. Filter changes may hide but never replace the selected
family. Candidate/source/class changes mark an evaluated draft stale.
Incompatible selections remain visible until `Remove incompatible` changes
only the local selected-ID set. A valid draft is ready for future split and
snapshot planning, never “ready to train.”

The bounded parameter form exposes YOLO11 family, Nano/Small/Medium model size,
image size, epochs, validation percentage, seed, and pretrained intent. It has
no command, YAML, environment, or arbitrary argument field. Checkpoint
discovery is deliberately not performed; the draft reports that a local
YOLO11 checkpoint will be required before snapshot execution. An explicit
Trainer preparation action may acquire allowlisted Nano/Small catalog weights;
split planning itself never downloads one.

## Phase 1D-A split and snapshot specification

A current valid Phase 1C draft now produces a deterministic split plan and a
versioned immutable specification value. The full policy, hash, checkpoint,
storage, state, staleness, UI, and API contracts are documented in
`docs/trainer_snapshot_specification.md`.

The preserve policy uses only the repository split-aware path model, excludes
test candidates, and blocks mixed unsplit input. The generated policy is
seeded by stable SHA-256 ranking, improves rare-class validation coverage,
distributes confirmed-empty negatives conservatively, rejects duplicate IDs,
and reports duplicate image content. It never uses traversal order or process
RNG state.

The specification freezes the ordered application class map, adapter
parameters, conversion-policy version and candidate provenance, split
membership, storage estimate/root policy, local catalog checkpoint reference,
and current content/readiness hashes. Its semantic digest excludes display
time/ID and live free-space observations. Finalization stores only the value in
the mounted New Training owner; it creates no directory, copy, snapshot, run,
process, registry record, or framework-native export.

The base-checkpoint boundary accepts only catalog IDs for known YOLO11 files
directly below the trusted application weights root. It validates containment,
metadata, size and SHA-256 without importing/loading a framework or invoking a
download. The separate acquisition boundary accepts only a model-size enum,
not a URL or path; it streams allowlisted HTTPS assets to owned temporary
files, supports progress/cancellation/retry, refuses overwrite during atomic
promotion, and registers the resulting local SHA-256 identity. A
size/mtime-keyed checksum cache is explicitly invalidated by file
changes. Missing pretrained checkpoints and failed disk preflight block
finalization; from-scratch intent is explicit and warned.

## Phase 1D-B immutable snapshot materialization

A finalized Phase 1D-A specification can now be explicitly materialized through
the planning-only Trainer boundary. The service derives deterministic snapshot
identity from the semantic specification digest, persists bounded lifecycle
metadata in an app-managed registry, revalidates authoritative inputs, copies
images without links, writes framework-neutral detection annotations and
frozen metadata, verifies per-file SHA-256 values, and uses a same-volume
atomic rename to publish `READY`.

Cancellation, failure rollback, restart reconciliation, retry, idempotent
reuse, and post-promotion integrity verification are explicit. The frontend
requires in-app confirmation, reports bounded asynchronous progress, restores
durable state after reload, and exposes no filesystem path. Full details are
in `docs/trainer_snapshot_materialization.md`.

The architecture boundary remains strict: materialization invokes neither a
TrainingAdapter execution method nor a TrainingExecutor, creates no run,
copies/loads no checkpoint, imports no framework, and leaves
`can_start_training = false`.

## Phase 1E local execution dry run

A verified `READY` snapshot may now create a separate durable SQLite-backed run
and one or more immutable execution attempts. The registered `local` executor
supports only the allowlisted structured dry-run worker. It launches outside
FastAPI with an argv list and `shell=False`, emits versioned events and
token-bound heartbeats, supports bounded process-tree cancellation and restart
reconciliation, and requires report/artifact hash verification before
`COMPLETED`.

Environment and GPU-ownership preflight are observational: package versions
come from metadata, CUDA may remain unknown, active inference is never
unloaded, and no GPU lease is acquired. Run artifacts are outside the snapshot,
whose bytes remain read-only. The Training Runs tab restores durable progress
and history without fake training metrics. See
`docs/trainer_local_execution.md`.

The capability distinction is explicit: planning adapter available, local
execution dry run available, real local/remote training unavailable, and
`can_start_training = false`.

## Phase 1F real local Ultralytics detection training

The local executor now has a separate
`ultralytics-detection-training-v1` path for YOLO11 Nano/Small detection.
An attempt derives physically isolated YOLO data, acquires a durable exclusive
lease, explicitly transitions GPU inference ownership, and launches the only
Ultralytics-importing worker. Structured callbacks, independent heartbeat,
checkpoint/metric collection, snapshot re-verification, and allowlisted
artifact hashing gate completion. CPU and one validated CUDA device are
supported; package and policy-approved local checkpoint availability remain runtime
conditions. See `docs/trainer_ultralytics_local_training.md`.

Phase 1F-R2 separates catalog policy from authority trust. A local SHA-256
seals later byte identity but is not proof of upstream authenticity.
Acquisition records origin-specific trust plus path-free transfer provenance
and only uses `AUTHORITY_CHECKSUM_VERIFIED` when an approved pre-download
digest exists and matches. The current fixed v8.3.0 Nano/Small assets have no
such repository manifest, so successful downloads are
`DOWNLOADED_AND_LOCALLY_HASHED`; application-produced checkpoints are
`APPLICATION_GENERATED` and stay outside registration and activation.

Frontend acquisition polling is component-owned and stops on terminal state
or unmount. Windows Playwright server ownership is explicit: detached setup
records PID/start identity, confirms port ownership, and tears down only the
owned Vite/esbuild tree. This prevents the prior assertion-success/CLI-hang
lifecycle while preserving normal exit-code reporting.

Real checkpoint acquisition and CPU/GPU training remain gated operations.
Static compatibility evidence from installed Ultralytics 8.4.2 is not treated
as proof that the pinned v8.3.0 asset loads successfully; that proof requires
the approved Nano runtime smoke.

Evaluation, Model Lake registration, activation, and rollback remain deferred
to Phase 1G.
