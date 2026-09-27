# Trainer immutable snapshot materialization

Trainer Phase 1D-B converts one finalized Phase 1D-A specification into a
physically self-contained, framework-neutral training snapshot. It remains a
data-preparation transaction: no training run, executor, subprocess, model
load, checkpoint copy/download, or external service is involved.

## Identity and registry

Snapshot identity is deterministic:

```text
snapshot-<64 lowercase hexadecimal characters from specification SHA-256>
```

Equivalent finalized specification digests therefore reuse the same snapshot.
The app-managed snapshots root contains the durable, versioned
`snapshot_registry.json`. Registry records contain bounded display-safe
metadata and never expose absolute source, staging, or destination paths. A
duplicate request returns the existing active or `READY` record and cannot
start a second worker.

The backend root is `<CRACK_TO_LABEL_TRAINING_ROOT>/snapshots` when the
environment policy is configured, otherwise the application-managed
`.crack_to_label_training/snapshots` root is used. A request cannot choose a
filesystem path.

## Lifecycle and recovery

The versioned lifecycle is:

```text
QUEUED -> REVALIDATING -> STAGING -> COPYING_IMAGES
       -> WRITING_ANNOTATIONS -> WRITING_MANIFESTS
       -> VERIFYING -> PROMOTING -> READY
```

`CANCELLING`, `CANCELLED`, `FAILED`, `INTERRUPTED`, and `CORRUPT` make
interruption and recovery explicit. Startup reconciliation changes abandoned
active records to `INTERRUPTED`. Retry retains the deterministic snapshot
identity, creates a new attempt ID, and removes only that attempt's validated
staging directory. Cancellation is cooperative during chunked copy and never
publishes a partial snapshot.

Before staging, the service authoritatively recomputes readiness,
compatibility, class map, parameters, split membership, checkpoint reference,
source digests, and free-space eligibility. It repeats semantic revalidation
immediately before the integrity boundary. Any mismatch fails safely without
promotion.

## Transactional filesystem boundary

All writes begin beneath:

```text
snapshots/.staging/<snapshot-id>-<attempt-id>/
```

Containment is resolved against the approved root. Traversal, symlinks, and
Windows reparse points are rejected for roots, source files, and destination
paths. Images are copied in bounded chunks and SHA-256 checked against both
the finalized source digest and the destination bytes. Hard links and
symlinks are not used.

Promotion requires staging and final paths on the same volume. After all
declared files are hashed and verified, one atomic directory rename publishes:

```text
snapshots/<snapshot-id>/
```

`READY` registry records are immutable. The integrity verifier rejects missing,
changed, linked, or unexpected files, and can report an already published
snapshot as corrupt without rewriting its contents.

## Snapshot contents

The promoted directory contains:

- physically copied `data/train/images/` and `data/validation/images/`;
- one canonical detection JSON file per image beneath the corresponding
  `annotations/` directory;
- `manifest.json`;
- `integrity.json`;
- `class_map.json`;
- `split_manifest.json`;
- `conversion_policy.json`;
- `parameters.json`;
- `checkpoint_reference.json`;
- `provenance.json`;
- `source_manifest.json`.

Snapshot-local image names use deterministic split-position IDs, so duplicate
source basenames cannot collide. Canonical detection annotations record
training class index, application class ID/name, pixel `xyxy` geometry, and
provenance. Explicit boxes remain explicit, polygon-derived boxes are marked
`DERIVED_FROM_POLYGON`, and confirmed-empty images are preserved as explicit
negative examples. Unsupported or ambiguous conversion never enters a valid
finalized specification.

The snapshot does not contain `data.yaml` or another framework-native export.
The checkpoint file is not copied; `checkpoint_reference.json` records only
the already validated offline reference and whether the draft is from
scratch.

## Manifests and integrity

Every emitted content file has a relative path, type, byte size, and SHA-256
entry. `manifest.json` binds snapshot identity to the specification digest,
dataset identity, model family, adapter, source domain, split counts,
confirmed-empty count, schema versions, conversion policy, warnings, and
checkpoint reference.

The content digest is deterministic over sorted file identity, size, and
digest values; timestamps do not participate. `integrity.json` freezes the
complete allowed file inventory plus the manifest and content digests.
Verification recomputes bytes from disk and rejects undeclared files.

## API and UI

The non-executing API boundary is:

- `POST /api/trainer/snapshots/materialize`;
- `GET /api/trainer/snapshots`;
- `GET /api/trainer/snapshots/{snapshot_id}`;
- `POST /api/trainer/snapshots/{snapshot_id}/cancel`;
- `POST /api/trainer/snapshots/{snapshot_id}/retry`;
- `GET /api/trainer/snapshots/{snapshot_id}/verify`.

Materialization requires an explicit in-app confirmation bound to the current
finalized specification. The UI shows counts, storage estimate, stage,
file/byte progress, split, safe current candidate ID, elapsed/estimated time,
cancel/retry actions, and final identity/digest/integrity. It restores the
latest durable record after reload. It never renders a Start Training action
or raw path.

## Measured disposable profile

The Windows development profile used synthetic 320x192 PNG files with 64 KiB
of distinct trailing payload per image, valid YOLO boxes, physical copy, final
hash verification, and automatic temporary-directory cleanup.

| Complete selection | Planning | Materialization | Process RSS increase | Maximum registry read |
|---:|---:|---:|---:|---:|
| 100 | 0.647 s | 11.434 s | 2.578 MiB | 23.739 ms |
| 1,000 (all selectable) | 6.047 s | 143.501 s | 10.859 MiB | 44.167 ms |

The 1,000-candidate case copied 69,743,070 bytes, emitted 2,000 image/annotation
files before metadata, and passed final integrity verification. These are
development measurements, not a production throughput guarantee.

## Phase 1E consumption boundary

The Phase 1E local executor may consume only a registry-backed `READY` snapshot
whose complete integrity and content digest still verify. It records snapshot,
specification, and content identities in a separate durable run registry and
passes only the snapshot identity/digest through a sealed bundle. Worker and
run output remains under `runs/`; nothing is written inside this snapshot.

Phase 1E validates process launch, events, heartbeat, cancellation, restart
reconciliation, and dry-run artifacts only. It creates no framework-native
training export, checkpoint, metric, model, or training result. See
`docs/trainer_local_execution.md`.

## Phase 1F derived-dataset boundary

Real training still consumes the verified `READY` snapshot read-only. Each
attempt physically copies snapshot images into
`workspace/ultralytics_dataset`, converts canonical boxes to deterministic YOLO
labels, creates explicit empty negative labels, and writes a run-owned
`data.yaml`. It verifies membership, coordinates, counts, hashes, physical-copy
identity, and the snapshot digest before and after conversion. The generic
snapshot never receives framework files or training output.
