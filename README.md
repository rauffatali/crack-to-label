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

Open a registered project and choose **Trainer** in the web or Electron
annotator. The Models view opens first. Select **Start new training**, name the
experiment and choose an initialization. Select a pinned official checkpoint file or enter its managed
reference and select **Refresh**. The application verifies the checkpoint's
size and digest against the release pins. Review annotations in the annotator,
then use **Review dataset approvals** to adopt and approve the reviewed
outputs. Assign approved images to both
training and validation, set the workload options, and select **Prepare training**.
Trainer advances to **Train model** after verifying the provider publication.
Select **Start training** to authorize native execution.

Smoke admission allows at most 62 images and a 16 MiB publication, with up to
three epochs and batch size two. Research admission allows up to 96 images
and a 48 MiB publication, including metadata. The trusted-local research
preset allows up to 20 epochs, batch size four on CPU or two on CUDA, and a
600-second training deadline. Strict Linux CPU research retains its
240-second, three-epoch, batch-two envelope. Extended trusted-local CPU
research allows up to 112 images, 24 epochs and 448 combined image-epochs,
subject to the existing storage and execution bounds. Checkpoint provisioning is explicit.

**Cancel run** records a request for the owning supervisor. Reopen the same
project to read the durable terminal state. Use **View verified results** to
inspect checkpoint roles, metrics, epoch curves and artifact digests. Evaluate
best or last on the frozen validation split after a successful training run.
Results support JSON and CSV export, and comparable evaluations can be compared
in the Trainer. See [Trainer results and evaluation](docs/user-guide.md#trainer-results-and-evaluation).
Bounded, project-scoped submission receipts are stored durably. Open a named
experiment from Training runs to recover its receipt and inspect preparation.
Verified results remain readable on reopening. When native ownership remains
uncertain, follow the recovery instructions in run history.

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
