# MIIRAG Dataset Profiles

Dataset profiles keep dataset assumptions out of the training code. A teammate selects a profile and a local dataset path; MIIRAG then prepares the experiment from configuration.

Profiles live in:

```text
configs/miirag/datasets/
```

Current ready-to-use profiles:

```text
edmcrack600
  Current capstone dataset.
  Uses the authoritative committed 420/90/90 baseline split.

generic-binary-masks
  Reusable paired single-class binary-mask dataset layout.
```

---

## EdmCrack600

Select:

```text
edmcrack600
```

Expected layout:

```text
<dataset>/
  images/
    1.png
    2.png
    ...
  masks/
    1.png
    2.png
    ...
```

The profile pins:

```text
docs/miirag/datasets/edmcrack600_baseline_split_v1.json
```

Frozen assignment:

```text
train:       420
validation:   90
test:         90
seed:          42
source digest:
10e2cae747d97d8d55fbce95f95951201c5eebd9a6041e4f62d73ac01e1e5e57
```

Changing the baseline split settings while this profile is selected is rejected instead of silently changing the scientific experiment.

---

## Generic paired binary-mask datasets

Select:

```text
generic-binary-masks
```

The current turnkey generic adapter supports **single-class paired binary segmentation masks** with this layout:

```text
my-dataset/
  images/
    road_001.png
    road_002.jpg
    road_003.jpeg
    ...
  masks/
    road_001.png
    road_002.png
    road_003.png
    ...
```

Requirements:

- image directory is named `images`;
- mask directory is named `masks`;
- each image and mask use the same file stem;
- image extensions may be `.png`, `.jpg` or `.jpeg`;
- masks are PNG;
- masks are binary RGB images with `[0,0,0]` background and `[255,255,255]` foreground;
- one foreground class is currently supported by the configuration-driven YOLO feedback adapter.

Example:

```text
images/road_027.jpg
masks/road_027.png
```

After choosing the profile and path, use **Prepare Dataset** in the MIIRAG Operations panel, or the recovery CLI:

```powershell
.\.venv\Scripts\python.exe -m miirag prepare
```

Preparation performs the audit, freezes a baseline split, inspects mask semantics and prepares the YOLO segmentation view.

---

## What happens to the split for a new dataset?

For an unpinned generic dataset, the first successful preparation stores:

```text
<dataset>/output/miirag/baseline_split.json
```

The default shared configuration is:

```yaml
baseline_split:
  train_fraction: 0.70
  validation_fraction: 0.15
  test_fraction: 0.15
  seed: 42
```

Those values can be changed from the MIIRAG page **before** the scientific baseline is established.

After the split is frozen:

- rerunning preparation with the same settings reuses it;
- different settings are rejected by default;
- split replacement is refused after a model registry exists;
- the train-only Human Loop guard automatically uses the dataset's own frozen split after V0 is registered.

This prevents validation/test images from silently entering adaptation data.

---

## Creating a new profile

Use:

```text
configs/miirag/datasets/_template.yaml
```

as the starting point.

At the moment, a new profile is configuration-only when it follows the same **paired `images/` + `masks/` single-class binary-mask contract** described above.

Do not claim that changing YAML alone supports COCO, Pascal VOC, multiclass semantic masks, instance masks, arbitrary folder layouts or a different annotation pairing rule. Those require a dedicated dataset adapter so the audit, preparation and Human Loop materialization all agree on the data semantics.

The intended extension pattern is:

```text
new annotation/layout format
        ↓
add/test dataset adapter
        ↓
add dataset profile
        ↓
keep training / Human Loop lifecycle unchanged
```

Do **not** modify V0/V1 training scripts just to accommodate a new dataset format.

---

## Machine paths are not shared through Git

The shared profile identifies the dataset **format**, not where a teammate stored it.

Example local file:

```yaml
# .miirag/local.yaml

dataset:
  profile: edmcrack600
  path: D:\Datasets\EdmCrack600
```

`.miirag/` is gitignored.

Another teammate can use:

```yaml
dataset:
  profile: edmcrack600
  path: C:\Users\Ahmed\Datasets\EdmCrack600
```

without creating a Git diff.

The same local override principle applies to machine-sensitive values such as CPU/GPU device selection.
