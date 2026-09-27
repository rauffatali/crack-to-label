# Trainer YOLO11 Segmentation adapter

Status: **Step 2 accepted on `miirag-trainer-integration`; portable combined CI gate green.**

This document defines the standalone Trainer contract for the second operational Ultralytics training family: YOLO11 instance segmentation. It complements the existing Detection adapter documentation and records the boundaries that must remain true when the Trainer is later used by MIIRAG.

## Capability identity

- Model family: `yolo11-segmentation`
- Training adapter: `ultralytics-yolo-segmentation`
- Framework: Ultralytics
- Training task: `instance_segmentation`
- Local execution: supported through the shared durable Trainer execution lifecycle
- Remote execution: not implemented

The existing `yolo11-detection` family and `ultralytics-yolo-detection` adapter remain separate and backward-compatible. Task dispatch is selected from the family frozen into the training draft/snapshot; there is no separate Segmentation Trainer application.

## Accepted annotation geometry

The segmentation adapter accepts geometry that can represent a segmentation target without reducing it to a bounding box:

1. Explicit polygon annotations are preserved as polygon vertices.
2. Strict single-class binary masks are converted deterministically into polygon contours.
3. Multiple disconnected foreground regions may become multiple deterministic polygon instances.
4. Confirmed-empty images remain valid negative examples when the surrounding Trainer policy admits them.

The following inputs are rejected rather than guessed:

- box-only annotations for segmentation;
- masks with ambiguous multi-value or multi-color semantics;
- ambiguous multi-class raster masks that do not satisfy the binary-mask contract;
- degenerate polygon geometry that cannot produce a valid segmentation instance.

A segmentation candidate is never silently reduced to `[min_x, min_y, max_x, max_y]` for training.

## Deterministic mask conversion

`core/trainer/segmentation_geometry.py` owns the binary-mask-to-contour boundary. Conversion is deterministic for the same source bytes and conversion policy. The resulting geometry is canonicalized before snapshot materialization so split membership, source hashes, conversion policy and contour geometry can participate in immutable provenance.

This is especially important for EdmCrack600-style single-class crack masks: the source mask remains part of provenance, while the training representation becomes polygon geometry suitable for Ultralytics segmentation labels.

## Immutable segmentation snapshots

Segmentation snapshot specification is implemented separately from Detection and then dispatched through the shared Trainer snapshot lifecycle.

The frozen specification covers, at minimum:

- selected candidate identities;
- source image and annotation/mask hashes;
- deterministic train/validation membership;
- protected/test exclusion policy;
- class-map identity and coverage;
- segmentation instance/contour counts;
- mask-to-polygon conversion policy;
- model family and training adapter identity;
- base-checkpoint identity when pretrained training is requested.

Physical segmentation records use `polygon_xy_pixels`. Regression tests explicitly reject `bbox_xyxy_pixels` in segmentation objects.

The materialized Ultralytics view serializes each polygon as a YOLO segmentation row:

```text
<class_id> <x1> <y1> <x2> <y2> ...
```

Coordinates are normalized only when the immutable snapshot is exported into the task-specific Ultralytics dataset view. The frozen snapshot remains the provenance source of truth.

## Checkpoint trust and acquisition

Segmentation has an independent checkpoint catalog instead of reusing Detection weights. The trusted local catalog recognizes:

- `yolo11n-seg.pt`
- `yolo11s-seg.pt`
- `yolo11m-seg.pt`

Nano and Small have an explicit app-owned acquisition workflow for fresh workstations. Acquisition uses an HTTPS allowlist, bounded downloads, a temporary `.part` destination, cancellation, local SHA-256 calculation and atomic no-overwrite promotion. Unknown destination files are never overwritten.

The shared Trainer browser can start and cancel Segmentation checkpoint acquisition. Cancellation is family-aware; legacy callers that omit the family are accepted only when exactly one matching family has an active transfer, otherwise the request fails closed instead of cancelling an ambiguous download.

The training worker itself remains offline. It receives only an already-resolved and integrity-checked checkpoint reference.

## Local execution

Segmentation uses the same durable Trainer safety model as Detection rather than introducing a parallel supervisor:

- one exclusive training lease;
- inference-unload coordination before real training;
- authenticated isolated worker process;
- bounded structured events and logs;
- cooperative cancellation and process cleanup;
- restart/reconciliation support;
- artifact verification before a run can complete successfully;
- no automatic Model Lake registration or activation.

The segmentation worker loads Ultralytics with `task="segment"` and exports the frozen polygon snapshot into the expected YOLO segmentation dataset structure.

The legacy execution-mode identifier `ultralytics-detection-training-v1` is intentionally retained as an internal compatibility identifier while family/task dispatch determines the actual training implementation. Do not infer the training task from that historical string.

## Segmentation metrics

For segmentation runs, the Trainer's generic quality keys map to mask quality:

- `precision` -> mask precision
- `recall` -> mask recall
- `map50` -> mask mAP50
- `map50_95` -> mask mAP50-95

Training losses may include:

- `box_loss`
- `seg_loss`
- `cls_loss`
- `dfl_loss`

Box metrics produced by Ultralytics may be retained as auxiliary diagnostics, but mask metrics are the primary task-quality values presented for segmentation.

## Safety behavior on failure

A worker-side checkpoint/model-load failure must become a normal terminal Trainer failure. It must release the training lease, preserve safe diagnostics, avoid registering or activating a model, and leave partial checkpoints non-final.

The Step 2 CI execution regression intentionally exercises this path with an invalid local segmentation checkpoint. This verifies the control path and failure safety without pretending that CI performed a scientifically meaningful training experiment.

## What Step 2 does not prove

Step 2 establishes architecture, geometry preservation, immutable materialization, execution plumbing, checkpoint handling and UI/task contracts. It does **not** yet claim:

- a completed real EdmCrack600 Trainer training run;
- equivalence to the existing MIIRAG V0 baseline metrics;
- MIIRAG V0/V1 routing through the standalone Trainer;
- final Windows/CUDA workstation acceptance;
- scientific improvement from Human-in-the-Loop feedback.

Those are later acceptance stages. The next planned validation after Step 2 is a real standalone Trainer YOLO11 Segmentation run against the controlled EdmCrack600 workflow before any MIIRAG training path is redirected.