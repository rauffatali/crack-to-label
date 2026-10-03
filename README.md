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
To update to the latest stable version, run `run.bat --update` (or `./run.sh --update`).
To switch to a specific release, use `--upgrade vMAJOR.MINOR.PATCH` or `--downgrade vMAJOR.MINOR.PATCH`.
Checkouts at `v0.2.2` should first run the legacy `--update` command once to get a launcher that supports directional version switching.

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
- `--upgrade` only accepts a version higher than the current project version; `--downgrade` only accepts a lower one. The target must be a `vMAJOR.MINOR.PATCH` tag on `origin`.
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
- `CTL_CUSTOM_UPLOAD_MAX_FILE_BYTES`: managed custom-upload per-file limit;
  defaults to 2 GiB. Invalid or non-positive values fall back to the default.
- `CTL_CUSTOM_UPLOAD_MAX_MANAGED_BYTES`: total managed-upload quota; defaults
  to 8 GiB. Invalid or non-positive values fall back to the default, and a
  value below the per-file limit is raised to that limit.
- `CTL_BACKEND_HOST` and `CTL_BACKEND_PORT`: Electron-managed backend bind;
  default to `127.0.0.1:7878`. Non-loopback binding changes the trusted-local
  security assumptions described in this project.
- `CTL_PYTHON`: Python executable used by the Electron launcher.
- `CTL_DESKTOP_URL`, `CTL_API_BASE`, `CTL_SKIP_BACKEND`, and
  `CTL_SKIP_FRONTEND`: advanced Electron/development overrides.
- `VITE_API_BASE`: web frontend API-base override.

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
