# EdmCrack600 integration notes

## Source

Upstream repository: `mqp2259/EdmCrack600`

The upstream project describes EdmCrack600 as 600 pavement-crack images captured in Edmonton, Canada, with pixel-level annotations. The downloadable dataset is linked from that repository through Google Drive.

The upstream license is Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International (CC BY-NC-ND 4.0). The project README also states that commercial use is not allowed. MIIRAG uses the dataset only for the academic capstone/research workflow; the dataset itself must not be redistributed from this repository.

## Downloaded archive layout

The project copy of the archive has been observed with the following source structure:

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

The Google Drive archive is approximately 1.67 GiB. The connected Drive download interface available to this development session has a 100 MB raw-file limit, so the full archive cannot be byte-level audited here directly.

After extracting the dataset locally, run:

```bash
python scripts/miirag_audit_dataset.py /path/to/EdmCrack600
```

On Windows, for example:

```powershell
python scripts/miirag_audit_dataset.py "D:\datasets\EdmCrack600"
```

The default report is written to:

```text
<dataset>/output/miirag/dataset_audit.json
```

The audit does not rename, move or modify source images/masks. It records:

- image and mask counts;
- resolved image-mask pairs and which source folder was used;
- missing masks and orphan mask files;
- duplicate image stems that could create ambiguous pairings or leakage risk;
- image and mask dimensions and any pairwise mismatch;
- unreadable files;
- image/mask extension statistics;
- a SHA-256 inventory fingerprint based on relative paths and file sizes.

For a stronger integrity pass, add `--verify-files`. To make the command return a non-zero status whenever the dataset is not ready for a frozen split, add `--strict`:

```bash
python scripts/miirag_audit_dataset.py "D:\datasets\EdmCrack600" --verify-files --strict
```

The generated JSON report is the reviewable artifact for the next step. Once the report is clean, MIIRAG can freeze the real baseline train/validation/untouched-test manifest without committing the 1.7 GiB dataset itself.
