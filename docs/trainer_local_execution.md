# Trainer local execution dry run

Trainer Phase 1E validates durable local process supervision without training
a model. Its only accepted input is a registry-backed immutable snapshot whose
state is `READY` and whose manifest, declared file set, hashes, and content
digest pass current verification.

## Identities and registry

The following identities are deliberately independent:

- `snapshot-spec-*`: semantic Phase 1D-A specification;
- `snapshot-*`: physically materialized Phase 1D-B dataset;
- `train-run-<UUID>`: durable user-visible execution record;
- `attempt-<UUID>`: one retryable execution attempt;
- operating-system PID plus process-start identity and worker token;
- HTTP/backend request identity, which is never used as run identity.

The app-managed `run_registry.sqlite3` is separate from
`snapshot_registry.json`. SQLite uses foreign keys, WAL journalling,
`synchronous=FULL`, `BEGIN IMMEDIATE` mutations, schema version 1, and
transactional run/attempt/event updates. Completed, cancelled, interrupted,
or failed attempts remain retained. Retry adds an attempt; it does not rewrite
history.

The run state machine is:

```text
CREATED -> VALIDATING -> QUEUED -> STARTING -> RUNNING
RUNNING -> COLLECTING_ARTIFACTS -> VERIFYING -> COMPLETED
RUNNING -> CANCELLING -> CANCELLED
active state -> FAILED | INTERRUPTED | ORPHANED
```

Terminal records never return to `RUNNING` implicitly. An explicit retry
creates a fresh attempt after revalidating the snapshot and environment.
Only one created or active local run may occupy the local execution slot.

## Run storage and sealed bundle

Run-owned files are outside snapshots:

```text
runs/<run-id>/
├── run_manifest.json
└── attempts/<attempt-id>/
    ├── execution_bundle.json
    ├── preflight.json
    ├── events.jsonl
    ├── heartbeat.json
    ├── cancel.request             # present only after cancellation
    ├── logs/
    │   ├── stdout.log
    │   └── stderr.log
    └── artifacts/
        ├── dry_run_report.json
        └── artifact_manifest.json
```

`LocalExecutionBundle` schema 1 contains stable run/attempt/snapshot/model/
adapter/executor identities, expected snapshot digests, normalized adapter
parameters, safe checkpoint registry metadata, preflight states, allowlisted
artifact contract, and protocol versions. Canonical JSON produces its SHA-256
digest. It contains no frontend path, credential, command string, shell
fragment, executable selection, arbitrary environment value, or annotation
payload. Once staged it is application-read-only.

The only worker entrypoint is `trainer-local-dry-run-v1`, internally mapped to
`core.trainer.local_dry_run_worker`. The executor constructs a fixed argv list,
uses `shell=False`, an application working directory, a constrained
environment, redirected run-owned logs, and a separate process group. FastAPI
does not execute worker work on its event loop.

## Worker and artifact protocol

The worker imports no Ultralytics training code. It verifies the bundle
digest, identities, immutable snapshot/content digest, class map, split
manifest, canonical annotations, normalized parameters, metadata-only
checkpoint reference, and output containment.

JSON Lines event schema 1 provides monotonic per-attempt sequence numbers,
safe event type/stage/message, and bounded structured payload. Malformed or
future events are ignored without making raw logs authoritative. Heartbeat
schema 1 binds run, attempt, worker token, PID, timestamp, stage, and last
sequence. A heartbeat is written every 250 ms; two seconds is the current
overdue threshold, and one missed interval alone is not failure.

The allowlisted report explicitly records:

```text
model_training_performed = false
model_loaded = false
checkpoint_deserialized = false
gpu_training_performed = false
```

It contains counts and validation results, never loss, mAP, accuracy, epoch,
or checkpoint claims. Completion requires a valid report plus an allowlisted
artifact manifest with contained relative paths, byte sizes, schema versions,
and SHA-256. A zero exit code is insufficient. Missing, malformed, linked,
traversing, unexpected, identity-mismatched, digest-mismatched, or
training-claiming artifacts cause `FAILED`.

## Preflight and resource ownership

Environment preflight records executable identity, Python/platform/application
and protocol versions, process launch support, run-root writability, snapshot
readability, disk, memory, CPU count, and package versions obtained through
metadata inspection. CUDA/GPU values are reported as unknown when they cannot
be measured safely without framework initialization. No package is installed,
and neither PyTorch nor Ultralytics is imported for training.

Resource preflight reports the active inference model/request summary,
unsaved-work signal, future exclusive-GPU requirement, and whether real
training would require inference unload. Phase 1E never unloads inference,
acquires a GPU lease, allocates training tensors, or changes GPU ownership.
The future lease contract is limited to resource/device, exclusive/shared
mode, owner run, acquisition/release state, and conflicting owner. Phase 1F
may activate it.

## Cancellation and recovery

Cancellation first writes an attempt-owned cooperative request. If the worker
does not exit within the bounded grace period, the executor validates PID plus
process-start identity before terminating it. On Windows it then uses
`taskkill /PID <pid> /T /F` through an argv list with `shell=False` to terminate
descendants. Attempts, events, and bounded logs remain.

Startup opens the registry and reconciles nonterminal attempts. A live process
must match the recorded start identity and token-bearing heartbeat. A gone
worker with valid completion artifacts is collected and completed. A missing
worker without valid artifacts becomes `INTERRUPTED`; an identity mismatch
becomes `ORPHANED`. Completion is never fabricated.

The initial full-desktop-exit policy does not promise detached continuation:
an active dry run must be cancelled before deliberate shutdown, or the
application must remain open. Electron checks durable active-run state before
closing and presents **Keep the application open** or
**Cancel the dry run and exit**; the latter waits for durable cancellation.
The backend shutdown hook also cancels owned workers.

## API and UI

The bounded API exposes executor capability, local preflight, run
create/list/get, explicit dry-run start, cancellation, retry, reconciliation,
normalized events, and bounded log tails. Requests accept only snapshot,
family, adapter, `local`, and `structured_dry_run` identities—not paths,
commands, executables, environment variables, or raw annotations.

A verified snapshot exposes **Validate local execution**. In-app confirmation
shows snapshot/model/adapter/preflight details and states that no model,
checkpoint deserialization, GPU lease, or training is involved. Training Runs
restores durable records after navigation/reload and shows stage, heartbeat,
attempts, cancel/retry, safe failure, and bounded logs. It never presents fake
training metrics or enables Start Training.

## Phase 1F real execution extension

`local` now advertises both dry-run and training contracts. The public
operational capability remains false unless a compatible Ultralytics/PyTorch
environment and policy-approved, locally integrity-checked Nano/Small checkpoint exist. Real
execution uses a separate bundle and worker, a physical attempt-owned YOLO
dataset, the durable exclusive lease, explicit GPU inference disposal, and
verified checkpoints/metrics. Dry-run semantics and artifacts remain
unchanged. See `docs/trainer_ultralytics_local_training.md`.

Checkpoint metadata distinguishes authority digest verification from a
post-download local hash. Acquired v8.3.0 assets persist a path-free schema-v1
provenance sidecar; because no approved expected digest is currently pinned,
their honest category is `DOWNLOADED_AND_LOCALLY_HASHED`. Pre-existing local
catalog files are `USER_PROVIDED_AND_LOCALLY_HASHED`. These origin categories
do not change the worker rule: it receives only a sealed local registry ID and
expected local byte digest, and has no acquisition or alias-download path.

Phase 1F-R2 is pre-runtime hardened only. Automated runs have not contacted the
asset host or started real training. CPU, safe CUDA, genuine post-progress
cancellation, inference reload, and controlled OOM/retry still require the
separate explicit runtime approval described in the training document.

Desktop close checks both execution kinds. A real run offers **Keep the
application open** or **Cancel training and exit**, and waits for durable
cancellation. No worker is promised to survive backend/desktop shutdown.

## Disposable acceptance profile

On the Windows development environment, ten sequential isolated dry runs over
one six-image disposable verified snapshot all completed. One active worker
reconciled as `RUNNING` after a second supervisor opened the registry and later
as `COMPLETED`; a separate run cancelled as `CANCELLED`. Mean or observed
timings were:

| Operation | Time |
|---|---:|
| SQLite create / read / list | 63.808 / 2.224 / 13.550 ms |
| Bundle build and digest | 0.017 ms |
| Local preflight | 81.146 ms |
| Process start request | 487.835 ms |
| Complete dry-run lifecycle | 3,997.666 ms |
| Event ingestion / heartbeat read | 51.920 / 2.058 ms |
| Artifact verification | 9.664 ms |
| Active / completed restart reconciliation | 30.200 / 3.680 ms |
| Cooperative cancellation including grace period | 1,591.368 ms |

The report flags for all measured work remained false for model training,
model loading, checkpoint deserialization, and GPU training.
