# EdmCrack600 V0 YOLO segmentation preparation

## Verified mask semantics

The 7 August 2026 full mask-semantics report covers all 600 EdmCrack600 masks.

Verified convention:

- 600/600 masks are RGB PNGs at 1920 x 1080;
- every mask contains exactly two colors;
- background is always black `[0, 0, 0]`;
- crack foreground is always white `[255, 255, 255]`;
- no mask is unreadable;
- no high-color mask was found;
- the profiler marked the dataset `ready_for_conversion: true`.

The portable summary is stored in `EDMCRACK600_VERIFIED_MASK_SEMANTICS.json`.
The stable per-mask semantics digest is:

```text
a3c3dd3600896676247c8220f316e0838f256d53256239e2d689dd4fa9ed0f24
```

This means the V0 converter can use a strict black/white rule. It does not use an
adaptive threshold or guess the foreground value.

## Frozen split used by V0

V0 preparation must use `edmcrack600_baseline_split_v1.json`:

```text
train:          420
validation:      90
untouched test:  90
seed:            42
```

The untouched test set is prepared so it can be evaluated later, but it must
never be used by `model.train()`.

## Prepare the local YOLO view

From the repository root:

```powershell
python scripts/miirag_prepare_yolo_v0_dataset.py "D:\datasets\EdmCrack600"
```

By default the command reads:

```text
<dataset>/output/miirag/mask_semantics.json
docs/miirag/datasets/edmcrack600_baseline_split_v1.json
```

and writes:

```text
<dataset>/output/miirag/v0_yolo_seg/
├── data.yaml
├── preparation_report.json
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

Images are hard-linked when the filesystem allows it so the 600 source PNGs are
not duplicated physically. If a hard link is unavailable, the script falls
back to a normal copy. Source images and source masks are never modified.

Each label line uses Ultralytics YOLO segmentation format:

```text
<class_id> x1 y1 x2 y2 x3 y3 ...
```

Coordinates are normalized to `[0, 1]`. EdmCrack600 is treated as one class:

```text
0 = crack
```

## Conversion QA

Pixel masks are converted into external polygons. Because pavement cracks can be
very thin, the preparation step also rasterizes the generated polygons and
compares them with the original binary mask.

`preparation_report.json` records:

- image counts for train, validation and untouched test;
- total generated polygon segments;
- contours that could not form a valid polygon;
- minimum and mean polygon reconstruction IoU;
- hard-link versus copy counts;
- frozen split digest;
- verified mask-semantics digest.

Do not start V0 training until the preparation report has been reviewed. A poor
minimum reconstruction IoU or a meaningful number of dropped contours indicates
that polygon conversion is losing crack detail and the representation must be
adjusted before training.
