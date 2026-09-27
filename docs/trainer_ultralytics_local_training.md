# Trainer Phase 1F: local Ultralytics detection training

## Supported matrix

Phase 1F supports Ultralytics YOLO11 object detection through the local
executor. YOLO11 Nano and Small are executable; Medium remains planning-only.
CPU and one metadata-validated CUDA device (`cuda:0`) are accepted.
Segmentation, SAM training, remote execution, evaluation, Model Lake
registration, activation, resume, and hyperparameter search are excluded.

## Environment, acquisition, and offline worker policy

FastAPI reads Python, PyTorch, and Ultralytics package metadata but does not
import either framework. Ultralytics 8.3.x through 8.x is the bounded supported
range. Training uses the application's configured Python executable; no
environment is provisioned and no installer is invoked.

The base model is selected by a policy-approved catalog ID, resolved below the
application weights root, and checked against its recorded local SHA-256
immediately before worker load. Client paths and model aliases are rejected.
The worker sets `YOLO_OFFLINE` before importing Ultralytics, disables HUB,
analytics and installed logger integrations in process memory, and passes the
resolved absolute local checkpoint path to `YOLO`; it never invokes an
acquisition or download helper.

Trainer offers a separate, explicit **Download checkpoint** action for YOLO11
Nano and Small. It uses fixed application-owned HTTPS URLs for the Ultralytics
assets v8.3.0 release, follows redirects only to an allowlisted GitHub release
asset host, bounds response size to 1 GiB, rejects obvious text/error
responses, and streams into a unique hidden temporary file in `weights/`.
Cancellation and every transfer/promotion failure remove that partial file.
Promotion uses an atomic same-directory hard link and therefore never
overwrites a destination that already exists.

### Trust categories and acquisition provenance

Checkpoint origin and byte integrity are separate claims:

| Category | Meaning |
|---|---|
| `AUTHORITY_CHECKSUM_VERIFIED` | An approved, pinned expected SHA-256 existed before acquisition and matched before promotion. |
| `DOWNLOADED_AND_LOCALLY_HASHED` | Bytes came from the fixed allowlisted HTTPS asset identity and received a local SHA-256 after download; authenticity is not established by that hash. |
| `USER_PROVIDED_AND_LOCALLY_HASHED` | A pre-existing catalog filename was accepted by the local single-user policy and locally hashed; no download-origin claim is made. |
| `APPLICATION_GENERATED` | A completed training attempt generated the artifact and the application hashed it; it remains unregistered and inactive. |

No approved expected digest for the fixed Nano or Small asset is present in
this repository. Acquisitions therefore currently end as
`DOWNLOADED_AND_LOCALLY_HASHED`, never
`AUTHORITY_CHECKSUM_VERIFIED`. If a future approved pinned manifest supplies an
expected digest, both expected and actual hashes are stored and mismatch is
rejected before promotion.

Each acquired checkpoint has an app-owned schema-v1 provenance sidecar. It
stores registry ID, family, size, asset version, requested safe source
identity, final allowlisted host and query-free URL identity, redirect count,
content type and length, downloaded bytes, UTC completion time, actual and
optional expected SHA-256, verification method, and trust category. It contains
no local path. Missing, malformed, stale, or hash-disagreeing provenance
conflicts block acquisition availability. The checkpoint and provenance are
discovered idempotently after restart; neither is written by the worker.

### Asset-version compatibility policy

The acquisition URL is pinned to the Ultralytics **assets repository release**
`v8.3.0`; this is a model-asset release identity, not the installed Python
package version. The repository did not contain a recorded rationale or
authoritative checksum manifest for the original selection, so the URL was not
changed speculatively. Asset version is now durable registry provenance.

The installed package is Ultralytics `8.4.2`. Its local source still lists
`yolo11n.pt` and `yolo11s.pt` as official detection assets, includes the YOLO11
detection architecture, and exposes backward-compatibility mappings in the
checkpoint loader. Its own default asset release is `v8.4.0`, demonstrating
that package and asset tags are related release policy rather than identical
version dependencies. Static evidence makes the v8.3.0 format plausible for
8.4.2, but only the approved real load/training smoke can establish runtime
compatibility. A package change outside the bounded `>=8.3,<9` range blocks
preflight; any future supported-range change must re-audit the recorded asset
version and should warn or invalidate the reference until accepted.

A failed or cancelled acquisition is retryable, and only an available
locally-integrity-checked checkpoint becomes selectable. YOLO11 Medium remains
planning-only and has no acquisition action.

## Derived YOLO dataset

Each attempt owns:

```text
workspace/ultralytics_dataset/
  data.yaml
  images/train/
  images/val/
  labels/train/
  labels/val/
training_output/
artifacts/
```

Snapshot images are physically copied. Links, path escapes, hard-link identity,
unexpected members, size changes, and digest changes are rejected. Canonical
pixel `xyxy` boxes become deterministic normalized
`class cx cy width height` lines. Frozen training indices are authoritative.
Confirmed-empty negatives receive present, zero-byte label files. The
application writes deterministic JSON-compatible YAML containing only the
attempt root, split roots, class count, and ordered names. Conversion verifies
one image/label pair per member and re-verifies the immutable snapshot before
and after preparation.

## Parameters and resource preflight

Recommended controls are model size, image size, epochs, and device. Advanced
controls are batch (1–64), workers (0–8), AMP, patience (0–100), and seed.
Image size is 320–1536 in multiples of 32 and epochs are 1–500. CPU+AMP,
unknown keys, arbitrary optimizer/augmentation/callback/output options, and
unsupported devices are rejected.

Preflight reports package versions, Python/platform identity, run/snapshot
access, disk estimate, RAM from the Phase 1E preflight, metadata-only CUDA/VRAM
from `nvidia-smi`, active inference ownership, active runner locks, and
frontend-provided unsaved/save/preview signals. Results are `SUPPORTED`,
`SUPPORTED_WITH_WARNINGS`, `REQUIRES_INFERENCE_UNLOAD`, `UNSUPPORTED`, or
`UNKNOWN`; they are conservative and do not claim exact VRAM prediction.

## Exclusive ownership and inference

A durable SQLite singleton lease records run, attempt, device, acquisition,
release state, PID, and process-start identity. A second real attempt cannot
steal it. For GPU training the session first blocks new predictions, drains
the existing runner-scoped prediction lock, disposes the active runner only
after explicit user confirmation, then launches the worker. Terminal,
cancelled, failed, interrupted, and reconciled attempts release the lease and
prediction block. Previous model configuration is retained only for an
explicit reload action; automatic reload is forbidden.

## Worker, callbacks, and artifacts

`models.train.ultralytics.ultralytics_training_worker` is the sole framework-importing
entrypoint. It revalidates bundle, snapshot, derived data, package range, and
checkpoint checksum, then calls the Ultralytics Python API with fixed
attempt-owned output paths.

Callbacks emit `TRAINING_STARTED`, `EPOCH_STARTED`, `BATCH_PROGRESS`,
`EPOCH_COMPLETED`, `VALIDATION_STARTED`, `VALIDATION_COMPLETED`,
`CHECKPOINT_SAVED`, and `TRAINING_COMPLETED`. Batch events are emitted at most
once per second except the final batch; epoch events are never throttled.
Heartbeat remains independent. Available losses, precision, recall, mAP50,
and mAP50–95 are normalized without fabricating missing values.

Completion requires a versioned report, normalized final/per-epoch metrics,
and non-empty `last.pt`; `best.pt` and framework plots/tables are optional.
Every collected file is allowlisted, contained, regular, sized, and SHA-256
verified. Checkpoint metadata records framework/task/family/size/class and
snapshot/run/attempt lineage plus `APPLICATION_GENERATED` trust,
`not_registered` registration state, and `not_activated` activation state.
The backend never deserializes or automatically loads output checkpoints.

## Cancellation, OOM, and restart

Training cancellation uses the Phase 1E cooperative request and bounded process-tree
termination. Produced partial files remain attempt history but are non-final;
retry starts from the original policy-approved base checkpoint and never resumes.
CUDA OOM exits with `TRAINING_CUDA_OOM` and suggests explicit parameter/device
changes. It never silently changes or retries parameters.

Restart reconciliation authenticates PID/start identity and token heartbeat,
restores progress from durable events, preserves/rebuilds the matching lease
for a live worker, verifies artifacts from a worker that completed offline,
and releases stale ownership only after safe reconciliation. Desktop exit
offers keep-open or durable cancel-and-exit; detached continuation is excluded.

## Promotion boundary

A completed Phase 1F run records:

```text
model_training_performed = true
checkpoint_collected = true
metrics_collected = true
model_registered = false
model_activated = false
```

Framework validation metrics are training-run evidence, not independent model
evaluation. Evaluation, visual review, comparison, registration candidacy,
promotion, activation, and rollback belong to Phase 1G.

## Phase 1F-R2 pre-runtime acceptance status

The trust/provenance audit, acquisition failure/cancellation/idempotency tests,
worker import/offline boundaries, actual 8.4.2 metric-key mapping, artifact
optionality contract, snapshot immutability regressions, run retry/history,
lease failure release, and Playwright lifecycle regression are automated.

The Playwright hang was not a React polling timer. The first detached Windows
launcher also contained a startup defect: it joined `Start-Process` parameters
with semicolons, so PowerShell interpreted `-ArgumentList`,
`-WorkingDirectory`, and `-WindowStyle` as separate commands while returning a
misleading wrapper status. The repaired harness directly spawns the
application-owned Node executable plus the resolved local Vite entrypoint from
the frontend directory. It records PID, process-start identity, executable,
argv, working directory, and port only after successful process creation.

Windows listener ownership is read from `netstat` rather than
`Get-NetTCPConnection`, which returned no rows in the managed test session even
while HTTP and the kernel TCP table showed an active listener. Setup requires
bounded HTTP readiness and matching PID/listener ownership. Teardown validates
PID, start identity, executable, and port ownership, terminates the verified
Vite parent, waits for its esbuild service and listener to disappear, and
removes bounded logs and ownership state. Failure diagnostics include the
resolved command, child status, timeout, bounded output, listener state, and
ownership state. Repeated direct and Playwright-owned lifecycles now exit
normally without manual cleanup. Acquisition polling tests also assert that the
750 ms interval stops at terminal state and on component unmount.

No real checkpoint has been contacted or downloaded and no real CPU/GPU
training has been run under Phase 1F-R2 yet. Consequently real artifact
presence, real callback payloads, CPU/GPU metrics, cancellation after genuine
framework progress, CUDA lease/unload/reload, and controlled OOM retry remain
behind the explicit runtime approval gate. These are limitations, not passed
acceptance results.
