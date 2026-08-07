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

## Full dataset audit status

The Google Drive archive is approximately 1.67 GiB. The connected Drive download interface available to this development session has a 100 MB raw-file limit, so the full archive cannot be byte-level audited here directly.

The next implementation step is to add a local dataset-audit command that can be run where the archive is extracted. It will produce a small, shareable JSON report containing the image/mask inventory, pairing errors, dimensions, filename checks and source digest without committing the dataset itself.
