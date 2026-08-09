# MIIRAG Dataset Profiles

Dataset profiles keep dataset assumptions out of training code. `/setup` chooses and loads the dataset path; the MIIRAG page chooses how that loaded dataset is interpreted.

Profiles live in:

```text
configs/miirag/datasets/
```

A **fresh clone defaults to `generic-binary-masks`**. Dataset-specific profiles remain optional choices.

Current profiles:

```text
generic-binary-masks
  Fresh-project default for paired single-class binary masks.

edmcrack600
  Team 3's current capstone dataset profile.
  Uses its authoritative committed 420/90/90 baseline split.
```

## Generic paired binary-mask datasets

Fresh default:

```text
generic-binary-masks
```

Expected turnkey layout:

```text
my-dataset/
  images/
    item_001.png
    item_002.jpg
    item_003.jpeg
  masks/
    item_001.png
    item_002.png
    item_003.png
```

Requirements:

- image directory: `images`;
- mask directory: `masks`;
- matching image/mask file stems;
- images may be `.png`, `.jpg` or `.jpeg`;
- masks are PNG;
- masks are binary RGB with `[0,0,0]` background and `[255,255,255]` foreground;
- one foreground class for the current configuration-driven YOLO adapter.

The generic profile deliberately uses the placeholder class name:

```text
target
```

For a real experiment, create/select a dedicated profile if the class name, folder layout, mask semantics, annotation format, or split requirements differ.

After loading the dataset in `/setup`, configure the profile in `/miirag` and use the guided **Prepare Dataset** action.

Preparation performs:

```text
audit
  ↓
freeze/reuse split
  ↓
inspect mask semantics
  ↓
prepare YOLO segmentation view
```

Recovery CLI:

```powershell
.\.venv\Scripts\python.exe -m miirag prepare
```

## Split behavior for a new dataset

For an unpinned generic dataset, first successful preparation stores:

```text
<dataset>/output/miirag/baseline_split.json
```

Fresh defaults:

```yaml
baseline_split:
  train_fraction: 0.70
  validation_fraction: 0.15
  test_fraction: 0.15
  seed: 42
```

Before model history exists these can be changed from MIIRAG. After model history exists, the experiment identity is protected:

- the frozen split is reused;
- incompatible split settings are not silently applied;
- split replacement is refused after a model registry exists;
- the train-only Human Loop guard uses the frozen split associated with the active model.

V0 may later be explicitly retrained, but retraining uses this same frozen split so baseline versions remain comparable.

## Creating another dataset profile

Copy:

```text
configs/miirag/datasets/_template.yaml
```

and update the dataset-specific fields. The template also uses the neutral placeholder class `target`.

Configuration-only onboarding currently covers datasets following the paired single-class binary-mask contract. Do not claim that changing YAML alone supports COCO, Pascal VOC, multiclass semantic masks, instance masks, arbitrary folder layouts, or another pairing rule. Those require a tested dataset adapter.

Extension pattern:

```text
new annotation/layout format
        ↓
add/test dataset adapter
        ↓
add dataset profile
        ↓
reuse MIIRAG training / Human Loop lifecycle
```

## Optional EdmCrack600 profile

Team 3's existing scientific experiment uses:

```text
edmcrack600
```

Verified source:

```text
600 images
600 paired binary masks
1920 x 1080
PNG images / PNG masks
background RGB [0,0,0]
foreground RGB [255,255,255]
```

It pins the authoritative split:

```text
docs/miirag/datasets/edmcrack600_baseline_split_v1.json

train:       420
validation:   90
test:         90
seed:          42
```

This is intentionally dataset-specific history, not a fresh MIIRAG default.

## Machine paths are local

Dataset paths are not shared through Git. Example for any generic compatible dataset:

```yaml
# .miirag/local.yaml

dataset:
  profile: generic-binary-masks
  path: D:\Datasets\MySegmentationDataset
```

Another teammate may use a different local path without creating a Git diff.

For Team 3's existing EdmCrack600 workspace, a local override such as this remains correct:

```yaml
dataset:
  profile: edmcrack600
  path: D:\Datasets\EdmCrack600
```

`.miirag/` is gitignored. Machine-sensitive device choices are local in the same way.
