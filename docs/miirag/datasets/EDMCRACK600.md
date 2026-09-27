# EdmCrack600 integration notes

## Source

Upstream repository: `mqp2259/EdmCrack600`

The upstream project describes EdmCrack600 as 600 pavement-crack images captured in Edmonton, Canada, with pixel-level annotations. The downloadable dataset is linked from that repository through Google Drive.

The upstream license is Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0). The project README also states that commercial use is not allowed. MIIRAG uses the dataset only for the academic capstone/research workflow; the dataset itself must not be redistributed from this repository.

## Downloaded archive layout

The verified local dataset uses the following source structure:

```text
EdmCrack600/
├── images/
└── annotations/
```

For this dataset, the files under `annotations/` are pixel-level mask images paired with the source images. This folder name differs from Crack-to-Label's historical `masks/` or `mask/` convention.

## Compatibility decision

We do **not** rename the published source dataset in the MIIRAG codebase.

Crack-to-Label now treats the following directories as possible source pixel-mask roots, in priority order:

```text
masks/
mask/
annotations/
```

The `annotations/` directory remains valid for Pascal VOC XML and COCO JSON at the same time. Only files matching known image-mask filename patterns are considered masks, so XML/JSON discovery is unchanged.

This means an EdmCrack600 download can be loaded in its original `images/` + `annotations/` form without manually renaming `annotations` to `masks`.

## Dataset-index cache

The dataset index version is incremented when this compatibility is introduced. Existing `.crack_to_label_index.json` caches are therefore rebuilt automatically so image masks under `annotations/` are included in statistics and source annotation discovery.

## What is verified in CI

The regression suite covers:

- unsplit `images/` + `annotations/` layouts;
- split `train/images/` + `train/annotations/` layouts;
- simultaneous mask PNG and Pascal VOC XML files in the same `annotations/` folder;
- canonical priority of `masks/` and `mask/` before the `annotations/` fallback;
- the data loader using the shared source-mask directory policy.

## Local full-dataset audit

After extracting the dataset locally, run:

```bash
python scripts/miirag_audit_dataset.py /path/to/EdmCrack600
```

For a stronger integrity pass, add `--verify-files`. To make the command return a non-zero status whenever the dataset is not ready for a frozen split, add `--strict`:

```powershell
python scripts/miirag_audit_dataset.py "D:\datasets\EdmCrack600" --verify-files --strict
```

The audit does not rename, move or modify source images/masks. It records image/mask counts, pairing errors, dimensions, unreadable files, filename ambiguity and a reproducible inventory fingerprint.

## Verified audit - 7 August 2026

The full local audit completed successfully with file verification enabled. The private absolute dataset path is intentionally not committed; only the portable verification summary is stored in `EDMCRACK600_VERIFIED_AUDIT.json`.

Verified results:

- 600 source images;
- 600 mask images;
- 600 valid image-mask pairs;
- 0 missing masks;
- 0 orphan masks;
- 0 duplicate image stems;
- 0 dimension mismatches;
- 0 unreadable files;
- all images and masks are PNG;
- every image and mask is 1920 × 1080;
- source masks resolve from `annotations/`;
- audit inventory digest: `10d8cade50c2c767725f3038a627854a1b2c63ad17dff664af213aa74144ab1b`.

The dataset is therefore approved for the baseline split stage.

## Frozen baseline split v1

The baseline split is frozen in `edmcrack600_baseline_split_v1.json` using the existing MIIRAG split implementation with:

```text
training fraction:   0.70
validation fraction: 0.15
untouched test:       0.15
seed:                 42
```

For 600 audited images this produces:

```text
Training:       420 images
Validation:      90 images
Untouched test:  90 images
```

The split source digest is `10e2cae747d97d8d55fbce95f95951201c5eebd9a6041e4f62d73ac01e1e5e57`. This digest is calculated from the exact sorted relative image IDs and prevents the manifest from being reused against a changed image inventory.

The untouched test IDs must never be used for V0 training, V1 fine-tuning, feedback collection, threshold calibration or hyperparameter selection. V0 and all later candidates are evaluated against this same protected set.

To create another versioned split from a clean audit report, use:

```powershell
python scripts/miirag_freeze_baseline_split.py dataset_audit.json baseline_split_v2.json --seed 42
```

Existing split manifests are not overwritten by default. A changed dataset or intentional experimental split must use a new versioned manifest path.

## Mask semantics check before YOLO conversion

The upstream dataset description confirms pixel-level crack annotations but does not document the mask pixel encoding. The V0 preparation pipeline therefore does not assume that foreground is always `255` or that every mask is single-channel.

Before converting masks into YOLO segmentation polygons, run:

```powershell
python scripts/miirag_inspect_mask_semantics.py "D:\datasets\EdmCrack600"
```

The command reads the already-generated `output/miirag/dataset_audit.json` by default and writes:

```text
<dataset>/output/miirag/mask_semantics.json
```

It records:

- Pillow mode (`L`, `RGB`, etc.);
- number of discrete colors per mask;
- dominant/background color per mask;
- foreground pixel ratio per mask;
- aggregate foreground coverage statistics;
- masks with more than the configured discrete-color limit;
- unreadable masks.

The check is read-only. The later conversion stage will use this evidence to choose a safe normalization rule instead of hard-coding an undocumented mask value convention.
