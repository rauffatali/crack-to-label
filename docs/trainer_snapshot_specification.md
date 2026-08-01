# Trainer Snapshot Specification

## Phase boundary

Trainer Phase 1D-A turns a current valid Phase 1C draft into a deterministic
split plan and an immutable, inert snapshot specification. It does not create
the future snapshot directory, copy an image or annotation, emit `data.yaml`,
create a run/registry record, build a command, invoke an executor, load a
checkpoint/model, contact a network service, or start training.

The specification is a value distinct from both a future materialized snapshot
and a future training run. Its stable ID begins with `snapshot-spec-`; it is
never a process, job, run, or snapshot ID. A Phase 1D-B snapshot must reference
the approved semantic specification digest.

## Split policies

`respect_existing` uses only split membership recognized by
`dataset_path_context()`:

- `train/images/...` and `images/train/...` remain training;
- `val` and `validation` in either supported layout remain validation;
- `test` candidates are explicitly excluded with `TEST_SPLIT_EXCLUDED`;
- unrelated folders containing a substring such as `training` are unsplit;
- any selected unsplit candidate blocks this policy rather than creating an
  unexplained hybrid;
- both selected training and validation membership must remain non-empty.

`generated_deterministic` regenerates membership for train, validation, and
unsplit candidates. Test candidates remain excluded. The validation target is
the nearest bounded whole-image target from the validated adapter percentage,
with at least one image on both sides.

Generation sorts candidates by stable ID and never uses traversal order,
Python's randomized hash, or global RNG state. Classes are considered from
rarest image presence to most common. A seed- and policy-version-bound SHA-256
rank selects validation representatives while retaining a training image for
each class where possible. Confirmed-empty negatives receive a proportional
target, retain at least one training negative when two or more exist, and
cannot become a validation majority while non-empty candidates are available.
The remaining quota is filled by stable rank. The same identities, class
counts, seed, and policy version therefore produce the same result across
processes.

Exact duplicate candidate IDs are rejected. Image-content SHA-256 duplicates
are reported and excluded deterministically after the lowest stable identity
wins. Exact stable identity can never occur in both splits. No reliable
sequence/scene/capture grouping field exists in the current candidate model,
so the planner reports `GROUPING_METADATA_UNAVAILABLE`; it does not invent
filename grouping or claim near-duplicate detection.

Coverage rows report train/validation image and instance counts per frozen
class. Stable visible warnings cover single-image classes, classes missing
from validation, few validation instances/images, empty-dominant validation,
and class imbalance. A class with no training image is a blocker.

## Frozen semantics

The class map is ordered by authoritative application class ID. Every item
contains output training index, application class ID, trimmed name,
case-folded normalized name, and `application_class:<id>` source identity.
Blank or duplicate normalized names are rejected. The class-map digest covers
the complete ordered structure and ordering-policy version.

Conversion policy version 1 freezes:

- explicit boxes as canonical boxes (`EXPLICIT_BOX`);
- deterministic axis-aligned boxes derived from polygons
  (`DERIVED_FROM_POLYGON`);
- confirmed-empty negative examples (`CONFIRMED_EMPTY`);
- exclusion of semantic masks without a resolved class/instance policy.

Included candidate IDs are grouped by provenance in the policy value. A future
materializer must implement this exact version or reject the specification.

Adapter defaults are resolved and validated before freezing. The canonical
parameter value contains only the allowlisted YOLO11 family, model size, image
size, epochs, validation percentage, seed, and pretrained flag. Unknown
fields, YAML, shell strings, environment variables, and arbitrary arguments
are rejected. Parameter, class-map, split-manifest, and complete semantic
digests use UTF-8 compact JSON with sorted object keys.

## Offline base checkpoint

The frontend supplies a registry ID, never a filesystem path. The initial
registry exposes only the known YOLO11 detection filenames under the trusted
application weights root:

- `builtin:yolo11-detection:nano`;
- `builtin:yolo11-detection:small`;
- `builtin:yolo11-detection:medium`.

Validation resolves the catalog filename, proves direct containment below the
trusted root, checks file existence/readability/positive size, checks family,
task, framework, checkpoint kind and model-size compatibility, and computes
SHA-256 from bytes. The transparent process cache key is resolved path, size,
and nanosecond mtime; any change forces rehashing. Validation never imports
Ultralytics/PyTorch, deserializes the file, or triggers the existing automatic
download path. Arbitrary external and managed-upload references are not
accepted because the current upload record has no authoritative training
family/task metadata.

Pretrained intent requires an available compatible verified reference. A
missing reference blocks finalization and directs the user to the existing
Model Lake workflow; Trainer has no download action. From-scratch intent
records no checkpoint and emits a resource/behavior warning.

## Storage and path preflight

The future root policy is `app_managed_training_data_v1`, under the
application-managed training-data root rather than the source dataset. Phase
1D-A resolves and containment-checks a relative `spec-<draft-prefix>`
directory but never creates it. The nearest existing ancestor is inspected for
expected writability and free space without reserving bytes.

The conservative estimate reports image bytes, source annotation bytes,
canonical generic annotation allowance, manifest metadata, approximate
framework-native export allowance, a complete temporary staging copy, and the
larger of 10% or 64 MiB as safety margin. Insufficient/uninspectable storage or
an unwritable root blocks finalization. Estimates are explicitly approximate.

## Integrity, state, and staleness

Candidate integrity records stable image identity plus current image-content,
annotation, readiness, and approval digests where applicable. Source shared
annotation files are hashed once per request. Images are read as bytes without
decoding. The specification also records class-map, parameter,
split-manifest, checkpoint, and complete semantic digests.

`created_at`, display ID, live available-disk fields, validation state/messages,
and checksum-cache wording are excluded from the semantic digest. Equivalent
specifications therefore share a digest even when created at different times.

Planning states are `incomplete`, `planning`, `needs_review`, `valid`, `stale`,
and `error`. Only `valid` means “Ready for immutable snapshot
materialization.” It never means ready to train; `can_start_training` remains
false.

A finalized mounted-session value becomes stale when candidate selection or
compatibility changes; image, annotation, source annotation, readiness or
approval digests change; class map/model/adapter/conversion policy changes;
parameters, seed or validation percentage change; split policy changes; or the
checkpoint reference/checksum changes. The old value is retained and labelled
stale. It is never silently rewritten; the user must regenerate and finalize
the current preview.

## Planning-only API and UI

The planning boundary is:

- `GET /api/trainer/base-checkpoints`;
- `POST /api/trainer/base-checkpoint/validate`;
- `POST /api/trainer/split/plan`;
- `POST /api/trainer/snapshot-specification/validate`.

The last endpoint recomputes against the preview digest and returns a frozen
value for mounted-session ownership. It does not persist anything.

The Split and snapshot plan panel exposes policy, generated percentage, seed,
and compatible local checkpoint controls. It shows summary membership,
confirmed-empty allocation, per-class coverage, warnings/blockers, checkpoint
trust/availability/checksum state, and storage preflight. Membership details
are backend-paginated and the main UI never renders thousands of IDs. The
explicit action is **Finalize snapshot specification**, never Start Training.
New Training remains mounted across Trainer sub-tabs, preserving the current
preview/finalized value; leaving Trainer or loading another dataset resets the
owner safely.

## Phase 1D-B materialization

Phase 1D-B now transactionally materializes the approved value. It
authoritatively revalidates the live inputs, physically copies images, writes
canonical detection annotations and frozen metadata beneath an app-managed
attempt directory, verifies every declared file, and atomically promotes the
complete directory. Deterministic identity makes the operation idempotent.

The durable registry, lifecycle, recovery behavior, physical-copy boundary,
canonical contents, manifests, content digest, integrity verification, API,
UI, and measured disposable scale profile are documented in
`docs/trainer_snapshot_materialization.md`. The snapshot is still not a run:
no executor, process, model/checkpoint load, framework-native export, or
training action is introduced.
