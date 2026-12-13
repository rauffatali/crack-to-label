# Crack-to-Label

Crack-to-Label is an image annotation app that converts segmentation masks into bounding boxes, lets you edit boxes and polygons, and exports labels for training detection or segmentation models. It is optimized for pavement crack datasets but works for any object classes.

The project now includes two user interfaces that share the same Python core logic:
- A CustomTkinter desktop app in `gui/ctk/`.
- A local-first web stack in `gui/web/` with a FastAPI backend and a React/Vite frontend.

## Core capabilities
- CustomTkinter desktop UI with zoom, pan, mask overlay, and keyboard shortcuts.
- Web UI with the same core annotation workflow, backed by a local Python API.
- Dataset indexing with caching (.crack_to_label_index.json) and split-aware paths (train/val/test).
- Load existing annotations from YOLO (bbox or seg), Pascal VOC, COCO, or image masks.
- Generate boxes from masks with connected-components options and polygon simplification.
- Manual editing of boxes and polygons with multi-select, undo/redo, and label assignment.
- Shared image filters and a read-only comparison gallery for Web/Electron, with class overlays, optional crops, pinned images, and exact-image return to the Annotator for correction.
- AI-assisted detection and segmentation with multiple backends (see below).
- Export to YOLO, COCO, Pascal VOC, plus multiple mask formats (binary, multiclass, instance, instance RGB).

## UI options

<table>
<tr>
<td valign="top" width="50%">

<h3>Desktop UI (outdated) </h3>

CustomTkinter desktop app.

<img src="assets/ctkui.png" alt="Desktop UI screenshot" width="100%" />

</td>
<td valign="top" width="50%">

<h3>Web UI</h3>

Local-first web stack.

<img src="assets/webui.png" alt="Web UI screenshot" width="100%" />

</td>
</tr>
</table>

## AI-assisted annotation
Models are selectable in the UI (AI Model button) and run locally with PyTorch.
The Web/Electron model selector provides **Pretrained**, **My Models** (registered
Model Lake checkpoints), and **Custom File** sources with a shared inference
device selector. Registration, candidate preview, session loading and scientific
promotion remain separate explicit actions. See the
[user guide](docs/user-guide.md#load-a-model) for device and checkpoint compatibility.

Object detection:
- YOLOv8, YOLO11, YOLO26 (Ultralytics)
- Faster R-CNN (Torchvision)
- RF-DETR

Instance segmentation:
- SAM, SAM 2.1, SAM 3 (default + 3.1 variants; supports text prompts)
- YOLOv8 Segmentation, YOLO11 Segmentation, YOLO26 Segmentation
- Mask R-CNN (Torchvision)
- RF-DETR Segmentation

Notes:
- SAM 3 is prompt-only: it supports boxes, points (positive/negative), and text prompts, but **not** automatic mask generation or mask-based refinement prompts. Use SAM / SAM 2.1 for those.
- On Apple Silicon macOS, SAM 3 runs through `sam3-mac` on CPU because its empty prompt tensors are not reliable on PyTorch MPS. RF-DETR and Ultralytics models can use MPS. Torchvision R-CNN and Detectron2 use CPU instead of MPS.
- A Detectron2 runner exists but is not listed by default in the model picker.

## Local Trainer

The Trainer uses request-bound supervision. Choose strict Linux CPU execution
or explicitly select `trusted-local-v1` for Windows CPU or Windows/WSL CUDA.
The catalogue pins 30 official Ultralytics release assets by name, byte count and
SHA-256. It covers YOLOv8, YOLO11 and YOLO26 in nano, small, medium, large and
extra-large variants for detection and segmentation. Representative platform
runs qualify specific combinations. Eligibility also depends on the selected
workload, installed dependencies and live resources.
CUDA requires an explicit device UUID and passes model- and batch-specific
memory checks. Profile selection does not fall back automatically.

Strict Linux CPU also requires the host to permit unprivileged user, mount
and PID namespaces, UID/GID mapping, and private tmpfs allocation and attachment.
A Landlock ABI probe alone cannot establish these prerequisites. The application
checks writable startup in a bounded disposable process and leaves the strict
profile unavailable if the check fails. Ubuntu AppArmor policy may allow
namespace creation but deny mapping or mounting. Use an administrator-approved
qualification environment with the required permissions; do not disable host
security controls or run the Trainer as root. The full native CI qualification
must still execute successfully; a failed prerequisite is not a passing test.

Hosted Linux CI uses a temporary exact-path AppArmor userns permission for
a disposable copy of the qualification interpreter, following Canonical's
application-specific policy guidance. The global restriction remains enabled.
This CI-only permission is removed at step exit; the Trainer's Landlock,
seccomp, namespace, quota and process ownership checks remain mandatory.

Trusted-local execution is not an operating-system sandbox: ordinary user
permissions remain in force. Native process ownership, resource admission,
sampled staging limits, cancellation, and independently verified artifact
publication do not guarantee isolation from hostile code, a hard disk quota,
a whole-device VRAM ceiling, or exclusive ownership of unrelated applications.
Interrupted scratch directories may require manual intervention.

### Application storage

Crack-to-Label uses one application data root, defaulting to
`~/.crack-to-label` (on Windows, `%USERPROFILE%\.crack-to-label`).
An absolute `CRACK_TO_LABEL_APP_ROOT` environment override selects a separate
owned store; set it before launch. Installation-independent native model weights
are stored in `weights/pretrained/`, Hugging Face hub files in
`weights/huggingface/hub/`, and managed custom/Trainer checkpoint uploads in
`weights/managed/`. The reconstructable mask orientation cache is under
`cache/mask_orientation/`. Existing project namespaces and their run, dataset,
and Model Lake stores remain unchanged. Worker-private temporary files remain
isolated. Application storage is supported on Windows, Linux and macOS;
native Trainer execution still requires an eligible Windows or Linux profile.
Ultralytics inference configuration is stored under
`config/Ultralytics/`; the locked Ultralytics 8.4.2 settings are prepared before
import, with shared pretrained weights and incidental dataset/run paths under
the owned application root. Existing non-path preferences are preserved;
incompatible settings or framework versions are reported rather than reset.
Managed checkpoint uploads and catalog acquisition use a shared quota lock,
including staged bytes, and native upload leases protect active staging from
stale cleanup. The Trainer retains per-run private framework configuration. Other
application-wide preferences and persistent logs are not migrated by this
change.

To reuse a previous installation's downloaded weights, stop all application
instances and run the following from the upgraded installation:

```sh
python -m core.storage.weight_migration --source-root "/absolute/path/to/old/installation"
```

The explicit offline migration preserves filenames and verifies copied bytes
using SHA-256. Conflicts and unsupported linked files remain untouched. Existing
project stores, research runs, checkpoint provenance and credentials are not
migrated by this command. Sources are retained by default; use
`--remove-source` only when the old installation no longer needs the files.
Older releases still look for their original installation-local caches.
Choose the same application root when reopening experiments; a new override
does not migrate project records. For multiple installations using the same
root, use the same managed-upload quota configuration. The shared quota lock
covers cooperating managed uploads and catalog acquisition; concurrent writes
to other caches are not generally qualified.

### Training workflow

Open a registered project and choose **Trainer** in the web or Electron
annotator. The **Models** view opens first. Select **Start new training**,
name the experiment, choose a model and initialization, and review the data
and effective settings. Official checkpoint acquisition reuses verified local
bytes or downloads the catalog-pinned asset; size and SHA-256 must match.
Registered checkpoints require the matching model, task and ordered classes.

Review annotations in the annotator, then use **Review dataset approvals** to
approve eligible outputs. Assign approved images to training and validation.
For an independent test population, use the partition planner to analyze and
freeze the split before training. Frozen test reservations persist, including
exact-image aliases; near duplicates and related scenes need study-level controls.

Select **Prepare training** to verify and publish the immutable inputs. Trainer
advances to **Train model** only after verified readiness. Select **Start training**
to authorize native execution. Preparation, native execution and publication
are distinct stages.

### Workload limits

The current trusted-local research recipe (v3) admits up to 10,000 selected
training and validation images, 500 cumulative epochs, batch size 64 and an
8 GiB dataset publication. Local workspace reservations are 10 GiB, with a
40 GiB project workspace capacity when the local policy applies. The native
training supervision window is bounded to 24 hours. These are separate
admission ceilings, not a promise that all maxima can be combined. The chosen
model, resolution, batch, device, available RAM/VRAM, disk and retained
resources can impose lower limits. The application rejects inadmissible
settings rather than silently reducing the workload.

Earlier recipes retain their original contracts: smoke up to 62 images,
16 MiB, three epochs and batch two; bounded research up to 96 images and
48 MiB. Strict Linux CPU research remains bounded to three epochs, batch two
and 240 seconds. Earlier trusted-local research allows 20 epochs, batch four
on CPU or two on CUDA, and 600 seconds; extended trusted-local CPU research
allows 112 images, 24 epochs, 448 image-epochs and 1,200 seconds, with additional
resolution and storage constraints.

### Results, continuation and storage

**Cancel run** records a request for the owning supervisor. Reopen **Training runs**
to inspect durable attempts, preparation and live observations. Verified
results distinguish best, last and, when retained, a separate native Resume
checkpoint. Use **Resume training** for eligible stateful continuation rather
than weights-only fine-tuning. Completed runs add epochs; interrupted runs
with verified recovery state complete their original remaining target. The
same device and effective settings are required. Optimizer, EMA and scaler
state are restored; the schedule is reconstructed, not a bitwise-exact
restart. Eligible expansion adds reviewed training members while keeping
original members and frozen validation/test inputs unchanged, and selects a
new phase-local best.

Evaluate verified checkpoints on frozen validation or an approved independent
test population. Compare compatible evidence, export JSON/CSV, and register
best or last in Model Lake without automatically promoting or loading it.
**Clear artifacts** removes verified redundant run inputs/caches, not the
experiment. Archive and permanent deletion are separate actions with explicit
review and retained-reference checks. See the [user guide](docs/user-guide.md#trainer-results-and-evaluation)
for the detailed workflow and upgrade/rollback boundary.

Native qualification covers representative Windows and Linux/WSL combinations,
not every catalog model and workload. Native macOS Trainer execution is not
supported; the application storage paths support macOS, but native Apple Silicon
acceptance of this change has not been established. Strict Windows sandboxing
is not supported; the trusted-local profile retains ordinary user permissions.

The YOLOv8n smoke tests exercise the production training and publication
pipeline on tiny fixtures. They measure execution and artifact integrity.
Use a representative dataset and a separate evaluation protocol to measure
model quality.

## Requirements

- Python 3.12.x is required for the desktop app and the Python backend. The
  currently pinned ONNX Runtime does not provide wheels for newer Python
  versions.
- Node.js and npm are required for the web frontend.
- Supported desktop targets are Windows and Apple Silicon macOS. The current SAM 3/PyTorch stack does not publish the required wheels for Intel macOS.
- The desktop app, shared AI backends, and web backend Python stack are included in `pyproject.toml` (`uv sync` installs all of these).
- The web backend also has `gui/web/backend/requirements.txt` for pip-only backend installs.
- The web frontend uses `gui/web/frontend/package.json`.

Tip: the desktop UI needs torch, torchvision, opencv, Pillow, numpy, and customtkinter. AI backends add extra dependencies such as SAM, Ultralytics, RF-DETR, and Detectron2. The web UI adds FastAPI on the Python side and React/Vite, Konva, Zustand, and Electron on the frontend side.

## Installation

### Recommended: uv

Use `uv` for the main installation path.

```
uv sync --python 3.12
```

This installs the desktop app, shared AI backends, and the web backend Python dependencies from `pyproject.toml`.

Ultralytics is pinned to 8.4.2 for the Annotator and Trainer. The owned
inference configuration and native training contracts require this version.
After upgrading an existing checkout, synchronize its Python environment with
`uv sync --python 3.12` or the manual requirements below. The launchers'
missing-module checks alone do not repair an existing incompatible framework
version. No automatic framework upgrade or downgrade occurs during import.

### Secondary: launcher-based setup

If you prefer the bundled launcher, `run.bat --ctk` or `run.bat --web` can prompt to install missing Python packages and create a local `.venv` when needed.
To fast-forward the configured upstream or default branch, run `run.bat --update` (or `./run.sh --update`).
To switch to a specific release, use `--upgrade TAG` or `--downgrade TAG`.
Checkouts at `v0.2.2` should first run the legacy `--update` command once to get a launcher that supports directional version switching.

### First upgrade from v0.2.15 to v0.2.15.1

The updater shipped in v0.2.15 rejects four-component tags. Once v0.2.15.1
has been published, close the application and open a terminal in the existing
Git checkout. Verify that `origin` points to the official repository and that
the tracked tree is clean. Continue only if both commands succeed and the
second command prints nothing.

```text
git remote get-url origin
git status --porcelain --untracked-files=no
```

Fetch the exact release and check out its commit. If either command fails,
stop and resolve the reported problem before launching. The checkout protects
ignored files and refuses conflicting untracked files.

```text
git fetch --no-tags origin refs/tags/v0.2.15.1:refs/tags/v0.2.15.1
git checkout --no-overwrite-ignore --detach "refs/tags/v0.2.15.1^{commit}"
git describe --tags --exact-match HEAD
```

The last command should print `v0.2.15.1`. Launch normally from the same
checkout using `run.bat` on Windows or `./run.sh` on Linux. Keep using the
same installation settings and data locations. Subsequent switches can use the
updated launcher's directional commands. Source ZIP installations have no Git
updater. Extract the new release separately and use the same external data and
settings locations.

### Fallback: manual pip installs

Use these only if you do not want to use `uv` or the launcher.

Desktop and shared dependencies:
```
pip install -r requirements.txt
```

Editable install from `pyproject.toml`:
```
pip install -e .
```

Web backend only:
```
pip install -r gui/web/backend/requirements.txt
```

### Web frontend

```
cd gui/web/frontend
npm ci
```

## Running

Preferred launchers:
```
./run.sh --update
./run.sh --update --ctk
./run.sh --update --web
./run.sh --upgrade vMAJOR.MINOR.PATCH --ctk
./run.sh --downgrade v0.2.2 --ctk
./run.sh --ctk
./run.sh --web
```

Windows:
```
run.bat --update
run.bat --update --ctk
run.bat --update --web
run.bat --upgrade vMAJOR.MINOR.PATCH --ctk
run.bat --downgrade v0.2.2 --ctk
run.bat --ctk
run.bat --web
```

Notes:
- prefer web ui to use the latest features
- `--update` requires `git` and a git checkout of this repo.
- `--update` follows the configured upstream or stable branch. Use `--upgrade` or `--downgrade` with an exact release tag to choose a version.
- `--update` refuses local tracked changes; commit or stash them first.
- `--upgrade` accepts a higher version and `--downgrade` accepts a lower version. The target must be a stable `vMAJOR.MINOR.PATCH` or `vMAJOR.MINOR.PATCH.REVISION` tag on `origin`.
- If the current commit has multiple stable release tags, version switching stops with an ambiguity error.
- In the upgrade examples, replace `vMAJOR.MINOR.PATCH` with an existing higher release tag on `origin`.
- Version switches leave the checkout detached at the selected tag. They refuse local tracked changes; untracked files are preserved unless they conflict with files in the target release.

### Desktop app

```
python main.py
```

If you prefer the launcher, use `./run.sh --ctk` or `run.bat --ctk`.

### Web app

Start the backend:
```
python -m uvicorn gui.web.backend.main:app --host 127.0.0.1 --port 7878 --reload
```

Start the frontend dev server in another terminal:
```
cd gui/web/frontend
npm run dev
```

Optional Electron desktop wrapper:
```
cd gui/web/frontend
npm run desktop
```

If you prefer the launcher, use `./run.sh --web` or `run.bat --web`.

The backend can also serve the compiled frontend bundle when `gui/web/frontend/dist/` exists.

## Environment variables

No environment variables are required for dataset-free or model-free startup.
Optional local configuration includes:

- `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, or `HUGGINGFACE_HUB_TOKEN`: access to
  gated Hugging Face models.
- `GOOGLE_MAPS_API_KEY` and `MAPILLARY_ACCESS_TOKEN`: collector integrations.

For optional upload limits, desktop/development overrides, and local-only
HTTP/WebSocket and desktop navigation policies, see
[Local configuration and security](docs/user-guide.md#local-configuration-and-upload-limits).

## Dataset structure
The app supports flat datasets or split datasets.

Flat:
```
dataset/
  images/
    image1.jpg
    image2.png
  masks/                (optional)
  labels/               (optional YOLO txt)
  annotations/          (optional VOC xml or COCO json)
```

Split-aware:
```
dataset/
  train/
    images/
    masks/
    labels/
    annotations/
  val/
    images/
    masks/
    labels/
    annotations/
  test/
    images/
    masks/
```

Mask filename matching is flexible. Common patterns include image.png, image_mask.png, image.mask.png, image_seg.png, and image_annotation.png.

## Workflow (UI)
1. Click Open to load a dataset. The loader validates structure, builds a cached index, and can auto-detect class labels from data.yaml, classes.txt, VOC, or COCO.
2. Choose a tool:
   - Generate from Mask: convert the current mask to boxes (with optional connected-components settings).
   - Auto-Detect (AI): run the selected AI model to create boxes and masks.
   - Manual Draw: draw boxes or polygons directly; SAM prompt points are available when a SAM model is selected.
3. Edit annotations on the canvas (move, resize, delete, relabel).
4. Select export formats; moving to the next image saves the selected outputs.

For the current end-user workflow, see the [Crack-to-Label User Guide](docs/user-guide.md).

## Export outputs
Exports are saved under an output folder next to your images. For split datasets, output is placed inside each split folder.

Examples:
- YOLO boxes: output/bbox/yolo/*.txt (plus classes.txt)
- YOLO segmentation: output/mask/yolo/*.txt
- COCO: output/bbox/coco/_annotations.coco.json
- Pascal VOC: output/bbox/voc/*.xml
- VOC masks: output/mask/voc/SegmentationClass/*.png
- Mask exports:
  - output/mask/binary_mask/*.png
  - output/mask/multiclass_mask/*.png
  - output/mask/instance_mask/*.png
  - output/mask/instance_rgb_mask/*.png

## Project layout
- main.py: entry point for the CustomTkinter desktop app
- gui/ctk/: desktop UI windows, dialogs, and annotation tooling
- gui/web/backend/: FastAPI API-entry point, routers, schemas, and session helpers
- gui/web/frontend/: React/Vite frontend, Electron wrapper, pages, components, and E2E tests
- core/: shared dataset loading, annotation state, exporters, geometry, and mask utilities
- models/: AI model runners (YOLO, SAM, Torchvision, RF-DETR, Detectron2)
- assets/: sample images and masks
- golden/: web-vs-desktop parity checks and golden dataset comparisons
