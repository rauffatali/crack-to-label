# Crack-to-Label User Guide

This guide explains how to install, launch, and use Crack-to-Label for dataset preparation, pavement-damage annotation, review, export, analytics, and image collection.

The same local-first interface runs in a browser or in Electron.

## 1. Quick start

### Requirements

- Python 3.12.x.
- `uv` for the recommended Python environment setup.
- Node.js and npm when running the web frontend manually.
- Windows or Apple Silicon macOS for the supported desktop stack. The repository also includes a POSIX launcher for development and Linux-like environments.

### Install

```text
git clone https://github.com/rauffatali/crack-to-label.git
cd crack-to-label
uv sync --python 3.12
```

Ultralytics is pinned to 8.4.2. Synchronize an upgraded checkout before
launch; the launcher's missing-module checks do not repair an already installed
incompatible version. The development Python wheel does not contain a compiled
web frontend; use the source installation and frontend build for the web/Electron UI.

### Launch the application

Windows:

```text
run.bat
```

macOS or Linux:

```text
./run.sh
```

The launcher opens the Electron window. The Python backend runs locally and reads dataset paths directly from the machine where it is running.

When moving from v0.3.0, close the app and update before launching. In a clean checkout on `main`, run `git pull --ff-only`, then start the new launcher in a separate command. In a detached v0.3.0 checkout, run `python scripts/versioned_update.py --direction upgrade --target TAG` with Python 3.12 and the target published tag, then start the new launcher. Keep the existing Python environment, settings, and datasets in place. Node dependencies are installed under `gui/frontend` when missing.

### Manual web development launch

Start the backend in one terminal:

```text
python -m uvicorn gui.backend.main:app --host 127.0.0.1 --port 7878 --reload
```

Start the frontend in a second terminal:

```text
cd gui/frontend
npm ci
npm run dev
```

Open the frontend URL shown by Vite. An optional Electron wrapper is available with `npm run desktop` from `gui/frontend`.

### Local configuration and upload limits

Typical dataset-free or model-free startup needs no environment-variable entries,
including in an `.env` file. The options below are optional overrides; they do
not replace local-only service configuration. `CTL_*` options apply to the
desktop launcher or backend, while `VITE_API_BASE` configures the web frontend.

- `CTL_CUSTOM_UPLOAD_MAX_FILE_BYTES`: managed custom-upload per-file limit;
  defaults to 2 GiB. Invalid or non-positive values fall back to the default.
- `CTL_CUSTOM_UPLOAD_MAX_MANAGED_BYTES`: total managed-upload quota; defaults
  to 8 GiB. Invalid or non-positive values fall back to the default, and a
  value below the per-file limit is raised to that limit.
- `CRACK_TO_LABEL_APP_ROOT`: absolute owned application-data root, set before
  launch. Defaults to `~/.crack-to-label`. Native pretrained weights,
  Hugging Face cache, managed uploads and the mask orientation cache use this
  root. Ultralytics inference settings use `config/Ultralytics/`. Existing
  project scopes and Trainer stores remain separate from shared model caches.

For a previous installation's downloaded weights, stop all app instances
and run `python -m core.storage.weight_migration --source-root "/absolute/path/to/old/installation"`
from the upgraded environment. The command verifies copied bytes, leaves
conflicts and unsupported links untouched, and retains source files unless
`--remove-source` is explicitly supplied. It does not migrate research runs,
credentials or project provenance. Keep the same application root when reopening
experiments; changing the root is not a project migration.

### Advanced desktop and development overrides

- `CTL_BACKEND_HOST` and `CTL_BACKEND_PORT`: Electron-managed backend bind;
  default to `127.0.0.1:7878`. The host must be exactly `127.0.0.1` or `::1`,
  and the port must be a canonical decimal integer from 1 to 65535. Empty values,
  whitespace, `localhost`, wildcard/LAN/public addresses, other hostnames,
  numeric aliases and bracketed bind hosts are rejected before probing,
  spawning, connecting or loading the renderer. IPv6 uses plain `::1` for
  the bind argument and `[::1]` in URLs.
- `CTL_PYTHON`: Python executable used by the Electron launcher.
- `CTL_DESKTOP_URL`, `CTL_API_BASE`, `CTL_SKIP_BACKEND`, and
  `CTL_SKIP_FRONTEND`: advanced Electron/development overrides. Electron
  validates all effective connection options before startup, including when
  either skip flag is `1`. `CTL_DESKTOP_URL` defaults to
  `http://127.0.0.1:5173`; an explicit value uses an externally managed
  frontend and must be an `http` URL with literal host `127.0.0.1` or `[::1]`.
  `CTL_API_BASE` defaults independently to `http://127.0.0.1:7878/api` and
  accepts `http` or `https` URLs with those same literal hosts. URLs with
  credentials, whitespace, backslashes, remote hosts or numeric aliases are
  rejected without echoing their contents. URL ports must be canonical
  decimal integers from 1 to 65535. When changing the backend host or port,
  set `CTL_API_BASE` to its matching local URL, for example
  `http://[::1]:7890/api`. Desktop API injection takes precedence over
  `VITE_API_BASE`.
- `VITE_API_BASE`: web frontend API-base override.

`CTL_SKIP_BACKEND=1` skips the Electron-managed backend;
`CTL_SKIP_FRONTEND=1` skips the managed frontend. An explicit `CTL_DESKTOP_URL`
also selects an externally managed frontend. Effective endpoints are still
validated when either skip flag is `1`; the operator remains responsible for
the external services' listening interfaces.

### Local access and trust model

Electron's managed backend and frontend use loopback. With
`CTL_SKIP_BACKEND=1`, the launcher connects to the validated local backend
host/port but cannot prove that the externally managed server is not also
listening on other interfaces. The operator must restrict that server's
binding; the same trust assumption applies to externally managed frontends
and API targets. Remote and multi-user deployment is unsupported. Loopback
does not authenticate the operating-system user or exclude other local
processes. Manual/external services must listen only on loopback; wildcard
listeners, remote tunnels and remote reverse proxies are unsupported. A local
connection or accepted Host header cannot prove the listener's interfaces.

The backend admits HTTP and browser WebSocket requests only with a single
canonical Host authority: `127.0.0.1`, `[::1]` or exact `localhost`, optionally
with a decimal port from 1 to 65535. `localhost` preserves browser/Vite
compatibility; its DNS resolution is not attested and it remains disallowed
as an Electron-managed bind host. Forwarded headers do not authorize requests.
Present Origins must be single HTTP/HTTPS local origins with those same
authorities and optional canonical ports; paths, credentials, `null` and remote
origins are rejected before route/session/storage access. CORS supports local
custom ports and IPv6 and exposes `X-Crack-To-Label-Project-Scope`, an operational
locator, not a credential. HTTP requests without Origin remain supported for
health checks, same-origin requests and local clients. Browser WebSockets require
an allowed Origin. Explicit cross-site Fetch Metadata is rejected. These checks
block hostile Host/Origin inputs; they do not authenticate local applications.

These checks support a single-user, same-computer deployment. They do not
authenticate local users or applications, prove listener binding, or replace
CSRF or operating-system user protections. Allowed Origins have no query or
fragment, and their optional ports use canonical decimal notation.

### Desktop navigation and external links

Electron keeps top-level navigation and redirects within the exact selected
frontend origin, including its scheme and port. Local routes, fragments and
reloads are allowed; remote or different-origin navigation is cancelled without
opening a browser. Additional Electron windows are denied. Credential-free,
unambiguous HTTP/HTTPS documentation links can open in the system browser after
recent native mouse/touch/keyboard input, consumed once; automatic popups and
other schemes are denied. The local frontend remains trusted: this is not a
subresource/network sandbox or an OS-user authentication boundary. External
browser integration and listener interfaces require separate native validation.

Recent native input is a limited timing signal, not proof of intent to open a
particular URL. The policy does not establish end-to-end browser completion;
native OS/browser integration needs separate verification.

## 2. Prepare a dataset

Crack-to-Label accepts either a flat dataset or a split-aware dataset.

Flat layout:

```text
dataset/
  images/
    image-001.jpg
    image-002.png
  masks/                optional image masks
  labels/               optional YOLO text files
  annotations/          optional VOC XML or COCO JSON files
```

Split-aware layout:

```text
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

The loader can discover existing annotations in YOLO bounding-box or segmentation form, Pascal VOC, COCO, and image-mask files. It also looks for class information in sources such as `data.yaml`, `classes.txt`, VOC, and COCO files.

Mask names are matched flexibly. Common examples include:

```text
image.png
image_mask.png
image.mask.png
image_seg.png
image_annotation.png
```

Keep the source images and source annotations in their original locations. Application-generated files are written below `output/` next to the relevant dataset or split. The loader may also create `.crack_to_label_index.json` as a dataset index cache.

## 3. Setup page

1. Open the app and enter the absolute path to the dataset folder.
2. In the desktop wrapper, `Browse` opens a native folder picker. In a normal browser, type the path manually because the browser cannot browse the backend machine's filesystem.
3. Select `Validate Path` and wait for validation to finish. Large datasets show progress while the background validation job runs.
4. Review `Dataset Info` before loading. When application output already exists, the panel has two views:
   - `Source Dataset`: annotations found in the original dataset.
   - `App Progress`: files and progress produced by Crack-to-Label.
5. Configure labels as a comma-separated list. Use `Use Defaults` for the protocol's core labels, or validate the path and choose `Extract from Dataset` to read labels from existing annotation files.
6. Select `Load Dataset & Start Annotating`.

Validation is required before loading. If the path is changed, validate it again.

## 4. Annotator layout

The annotation screen is divided into a top toolbar, a left panel, the image canvas, a right panel, and a status bar.

The first toolbar row provides page navigation: `Setup` returns to dataset setup, `Collector` opens street-view collection, and `Analytics` opens saved-annotation analysis. The `?` button opens shortcut help. The numbered walkthrough below describes the annotation workspace controls.

<div align="center">
  <img src="../assets/annotator-layout.png" alt="Annotated workspace layout" width="1000" />
</div>

### A. Top panel

1. **Annotation tools:**
   - `Select` selects, moves, and edits existing annotations.
   - `Box` draws and edits bounding boxes.
   - `Polygon` draws and edits polygon masks.
   - `Points` places positive and negative AI prompt points when the loaded model supports them.
   - `Smart` interactively generates and refines a mask with prompt clicks when supported.
2. **View controls:** zoom out, zoom in, and `Fit` the image to the window. The current zoom percentage is shown between the zoom controls.
3. **Preview and overlays:** `Mask` and `Box` toggle available source mask and box overlays for the current image.
4. **History and actions:** `Undo`, `Redo`, `Delete`, and `Save` manage edits and persistence. Save requires at least one selected export format.
5. **Configuration:**
   - `Labels` manages assignment labels and source-to-assignment mappings.
   - `Filter` filters images by filename or relative path, class, review state, severity, and confidence.
   - `Settings` configures mask generation and model-specific inference parameters.
   - `AI Model` selects and loads an AI model.

### B. Left panel

6. **Dataset information:** shows the dataset folder, image totals, annotation progress, detected formats, and application-output status.
7. **Progress bar:** shows the proportion of images processed in the application. When output already exists, compare it with the `Source Dataset` and `App Progress` views on the Setup page.
8. **Labels and class counts:** shows available labels and opens live counts for saved annotations.
9. **Navigation:** use previous/next controls, `Jump to`, and nearby-image entries to move through the dataset. Moving to another image saves unsaved changes first when an export format is selected. The current-file card shows filename, relative path, dimensions, and mask availability.
10. **Annotations:** shows the number of boxes and polygons on the current image and provides:
    - `Load Boxes` to load available bounding-box annotations;
    - `Load Polygons` to load available polygon or mask annotations;
    - `Generate from Mask` to generate boxes from the current image mask; and
    - `Clear boxes` and `Clear polygons` to remove the corresponding geometry from the current image.

### C. Image canvas

11. **Image canvas:** displays the current image, source overlays, and editable annotations. The bottom status bar shows the relative image path, dimensions, cursor coordinates, zoom, and whether the current image is saved or has unsaved changes.

### D. Right panel

12. **Label box:** sets the default label for new shapes or applies a label to selected boxes and polygons. The help icon beside `Labels` opens the labeling protocol.
13. **Class attributes:** `Repair condition` applies to `repair.patch` and `repair.sealed`; `Crack type` applies to `repair.sealed` when the sealed crack type is identifiable.
14. **Quality attributes:** set severity, visibility, and confidence for selected shapes. Enable `Save severity annotations` when these metadata values should be included in exported products.
15. **Review workflow:** enable `Needs review`, record candidate classes, and use `Mark reviewed` after the uncertainty has been resolved.
16. **Instance ID assignment:** assign geometry to a shared physical instance, select a whole instance, start a new instance, or generate missing boxes from instance-grouped polygons. Multiple geometry parts can share one instance ID.
17. **AI model prompting:** leave the prompt empty to detect all supported objects, enter a text prompt when supported, or use selected boxes, polygons, positive points, and negative points to guide prediction. Select `Detect` to apply the model output.
18. **Export formats:** select one or more output formats, use `Select all` or `Clear selection`, and run `Convert dataset` for a dataset-wide export.

## 5. Annotate an image

### Choose an annotation source

Use the source that best matches the dataset:

- Load existing boxes when trustworthy bounding-box files already exist.
- Load existing polygons when segmentation annotations already exist.
- Generate from Mask when the image has a usable mask. Mask settings control contour simplification, minimum area, connected-component splitting, and gap closing.
- Use `Box` or `Polygon` for manual annotation.
- Use the AI `Detect` workflow when a compatible model is loaded.

Generated and AI-produced shapes are starting points. Inspect their geometry and labels before saving.

### Draw and edit boxes

1. Select the `Box` tool or press `B`.
2. Click-drag over the visible damage instance.
3. Switch to `Select` or press `V` to select an existing box.
4. Drag the box to move it; drag a handle to resize it.
5. Use the label selector in the right panel to assign or change its class.

Use one tight box per distinct instance. Avoid including large areas of clean pavement around the target.

### Draw and edit polygons

1. Select the `Polygon` tool or press `P`.
2. Click each vertex around the visible damage.
3. Press `Enter` to finish the polygon. Use the visible vertices and handles to refine it.
4. Select a polygon to move it or edit individual vertices.
5. Use `Shift` with a second vertex to split a selected polygon when the shape contains two objects that should be separate.
6. When the application presents a merge prompt, press `M` to confirm the merge.

Use one polygon per physical damage instance or connected distress region. Keep physically connected branching cracks together; split disconnected cracks and distinct potholes.

### Select multiple annotations

Hold `Ctrl` while clicking to add or remove shapes from the selection. Attributes and labels applied with a selection affect all selected boxes and polygons. Holding `Ctrl` temporarily switches to selection mode while another tool is active.

### Save while navigating

Choose at least one export format before saving. `Save` or `S` writes the current image using the selected formats. Moving to another image automatically saves unsaved changes first; if no format is selected, navigation is stopped with a warning.

## 6. Labels, attributes, and review

### Labels and class mapping

The label selector has two roles:

- With no shape selected, it sets the default label for newly drawn shapes and AI predictions.
- With one or more shapes selected, it applies the chosen label to those shapes.

Open `Labels` in the toolbar to manage assignment labels. You can add labels, remove labels, and map an existing source label to an assignment label. Removing an assignment label clears that label from existing annotations, so use it carefully.

### Class attributes

- `Repair condition` applies to `repair.patch` and `repair.sealed`: `unknown`, `intact`, `deteriorated`, or `failed`.
- `Crack type` applies to `repair.sealed` and can reference a `crack.*` label when the sealed crack type is identifiable.

Keep severity and other attributes in metadata; do not encode them into the class name.

### Quality attributes

For selected shapes, set:

- `Severity`: `unknown`, `low`, `medium`, or `high`.
- `Visibility`: `unknown`, `clear`, `partial`, or `occluded`.
- `Confidence`: `unknown`, `low`, `medium`, or `high`.

Enable `Save severity annotations` when these metadata values should be included in exported annotation products.

### Review workflow

Enable `Needs review` when the class, geometry, severity, or evidence is uncertain. Add one or more `Candidate classes`, then resolve the item later and choose `Mark reviewed`.

Use the image filter dialog to focus on:

- a particular class;
- images that need review;
- unresolved or reviewed items;
- a severity value; or
- a confidence value.

### Compare matching images

In the Annotator, choose **Filter**. Type part of a filename or relative path (case-insensitive) and select any additional criteria. Filters update the navigation sequence immediately. **Apply** closes the dialog. If the current image falls outside the filters, it stays open until you choose another image. **Go to first match** starts the filtered sequence.

Filters apply to images. For example, an image with a low-severity crack and a high-severity patch can match both **Crack** and **high**. Check the individual annotation in the editor before drawing a conclusion about its severity.

Choose **Compare matching images** for a read-only gallery in the same order. Finish or cancel polygon drafts and Smart prompts first. For unsaved edits, choose an export format and use **Save & Compare**, or close the dialog to keep editing.

- **All classes** shows the whole image. Choose a class in **Filter images** to filter by that class. Enable **Crop to class** explicitly to crop around its shapes, or show other labels dimmed. Returning to **All classes** clears the crop option. The crop affects only the display.
- Counts refer to shapes. A box and multiple polygon parts can belong to one instance. A class can appear in the index without drawable geometry in the editor.
- Browse 48 images per page. Pin up to four for a larger view. Thumbnails appear progressively while exact overlays load. Recent tiles are cached in memory for the current dataset session. Changing filters removes pins outside the matching set.
- **Open** loads the chosen image for correction. Return through **Filter** to see saved changes. Filters and pins last for the current dataset session. **Refresh index** rebuilds review summaries and reloads previews; **Retry** retries a failed tile.

The comparison workflow adapts [azaazaz’s Compare View contribution](https://github.com/rauffatali/crack-to-label/pull/46).

## 7. Labeling protocol

Open the help icon beside `Labels` to see the in-app protocol, class samples, severity reference, and review triggers.

### Core classes

- `crack.fatigue`: interconnected load-related or alligator cracking, commonly in wheel paths.
- `crack.block`: rectangular or block-like connected cracking.
- `crack.longitudinal`: cracks predominantly parallel to the road centerline or traffic direction.
- `crack.transverse`: cracks predominantly perpendicular to traffic direction.
- `crack.edge`: cracking near and interacting with the pavement edge or shoulder.
- `crack.reflective`: asphalt-overlay cracking that follows underlying concrete joints.
- `crack.diagonal`: clearly diagonal or oblique cracking; use only when another crack orientation is not a better explanation.
- `pothole`: a bowl-shaped hole or depression with surface loss.
- `repair.patch`: visible removed, replaced, or added pavement material.
- `repair.sealed`: visible sealant or crack-sealing material.
- `deformation.rutting`: a longitudinal wheel-path depression.
- `deformation.shoving`: localized displacement or wave-like deformation.
- `surface.raveling`: loss of binder, fines, or aggregate producing rough or pitted texture.
- `surface.bleeding`: excess bituminous binder, often shiny or dark; distinguish it from wetness and lighting.

### Conditional classes

- `edge.deterioration`: damage or a level difference at a lane or shoulder boundary.
- `joint.seal_damage`: concrete joint seal failure or seal loss.
- `joint.spalling`: concrete chipping or breaking along slab joint edges.
- `surface.scaling`: concrete surface scaling or map-like surface damage.

Use conditional classes only when the required evidence is visible. If the subtype or damage itself is uncertain, set severity to `unknown`, enable review, and record candidate classes.

Do not label lane markings, tar streaks, shadows, water, or other non-damage cues as pavement damage.

### Geometry rules

- Bounding boxes should be tight around the visible target.
- Polygons should follow the visible damage region without capturing large clean areas.
- Use one instance per distinct physical object or connected distress region.
- Keep a physically connected branching crack together unless the protocol requires a split.
- Use review rather than guessing when the image does not support a reliable decision.

### Severity reference

| Damage family | Low | Medium | High |
| --- | --- | --- | --- |
| Cracking | Thin or limited extent with little branching | Clear crack with moderate width, branching, or connected length | Wide, dense, heavily branched, or associated with breakup |
| Fatigue cracking | Small early interconnected region | Clear network pattern over a moderate area | Dense cracking with loose pieces, breakup, or severe failure |
| Pothole | Small or shallow cavity | Moderate cavity with clear edge and surface loss | Large or deep cavity with safety or maintenance concern |
| Patch or sealed repair | Repair mostly intact | Cracking, sealant deterioration, edge failure, or settlement | Breakup, failed sealant, pothole formation, or failed repair |
| Raveling or surface loss | Light aggregate loss or texture change | Noticeable material loss over a visible area | Severe loss, roughness, or widespread disintegration |
| Rutting or deformation | Slight depression | Clear wheel-path deformation | Severe deformation affecting ride or safety |

## 8. AI-assisted annotation

### Load a model

Open **AI Model** in Web/Electron and select a source:

- **Pretrained:** choose the available backend, category, model, and size or
  repository checkpoint.
- **My Models:** browse registered Model Lake versions, including compatible
  checkpoints owned by another project. Search or filter by source project and
  task, review the checkpoint and evaluation details, and acknowledge trust
  before loading. Use **Refresh** to read current catalog metadata.
- **Custom File:** choose the model and size and supply a trusted local or
  uploaded checkpoint file.

The catalog is fetched when the dialog opens. Switching sources does not load a
model or restart the catalog read. Discovery is bounded to 128 project entries,
512 model rows, 8 MiB of model-row metadata and a 2 GiB checkpoint-verification
budget; reported omissions and deferred verification are not successful
verification. Every registered load revalidates its exact checkpoint.

Use the shared **Inference device** control before selecting **Load model** or
**Preview model**. Auto follows the compatible provider's automatic device
policy; registered Auto selects among available CPU and CUDA devices.
Explicit CPU, GPU (CUDA), and supported Apple MPS choices require the selected
runner device to be confirmed rather than silently selecting another device.
Native RF-DETR is Auto-only. Unavailable or incompatible choices are disabled.
Device preference is retained without automatically loading a model. Changing
the device requires renewed checkpoint consent where applicable.

Availability depends on installed optional dependencies and the local
environment. Model load failures retain the previous usable runner where
possible. The loaded-model status reports the actual runtime device.

Supported families include:

- Object detection: YOLOv8, YOLO11, YOLO26, Faster R-CNN, and RF-DETR.
- Instance segmentation: SAM, SAM 2.1, SAM 3, YOLO segmentation models, Mask R-CNN, and RF-DETR segmentation.

Load only checkpoints from trusted sources: PyTorch `.pt` and `.pth`
checkpoint files may contain serialized objects that can execute code when
loaded. Registration and integrity verification do not establish trust in the
code contained in a checkpoint.

### Detect all or prompt a class

Leave the prompt field empty to ask the model to detect all supported objects. For models with text prompting, enter a short prompt such as `crack` or `pothole`, then select `Detect`.

For traditional detector models, text is used to filter returned labels. It is not a general natural-language instruction channel.

### Point prompts

1. Load a model that supports point prompts.
2. Select `Points` or press `I`.
3. Left-click positive points on the target.
4. Right-click negative points on background or unwanted regions.
5. Select `Detect` in the right panel.

### Smart prompts

1. Load a model that supports interactive prompts.
2. Select `Smart` or press `Shift+I`.
3. Add left-clicks to extend the target and right-clicks to refine or exclude areas.
4. Wait for the preview to update.
5. Press `Enter` to accept the preview, or `Esc` to cancel the preview and prompt points.

The Smart tool can also replace one selected polygon when the right panel's `Edit selected polygon with Smart` action is enabled.

### Model-specific limitations

- SAM v1 and SAM 2 use box and point prompts; text prompts are not supported.
- SAM 3 supports boxes, points, and text prompts, but not automatic mask generation or mask-based refinement prompts.
- Point, Smart, text, and mask-prompt controls are disabled when the loaded model does not support them.

Treat AI output as a draft. Check the geometry, label, attributes, instance assignment, and review status before saving.

## 9. Settings and overlays

### Mask settings

In `Settings > Mask`:

- `Polygon detail`: `0` keeps the contour exact; larger values simplify it more.
- `Polygon min area`: discard small polygons below the configured pixel area.
- `Connected components`: split separate mask regions when a mask file exists.
- `Connectivity`: choose the component-connectivity rule.
- `Min component area`: ignore small connected components.
- `Gap closing`: close small gaps before generating geometry.

### AI settings

In `Settings > AI`, configure common and model-specific fields such as minimum area, confidence, IoU threshold, mask threshold, point sampling, or model limits. The visible fields change with the selected model. Use advanced parameters only when you understand their effect.

### Overlays

Use `Mask` to show or hide a source mask or polygon-derived mask overlay. Use `Box` to show or hide available source box annotations. Overlays are visual aids and do not replace saving the current annotation state.

## 10. Export annotations

### Save one image

Select one or more formats in the `Export dataset` section, then use `Save` or press `S`. This writes the current image using the selected formats. Saving also updates the in-memory review index and the output files for that image.

### Convert the dataset

Use `Select all` or choose specific formats, then select `Convert dataset`. This starts a background dataset-wide export job and reports progress in the right panel.

The available formats are:

| UI label | Typical output |
| --- | --- |
| YOLO Bbox | `output/bbox/yolo/*.txt` |
| YOLO Seg | `output/mask/yolo/*.txt` |
| COCO | `output/bbox/coco/_annotations.coco.json` |
| VOC | `output/bbox/voc/*.xml` and segmentation output when applicable |
| Mask Binary | `output/mask/binary_mask/*.png` |
| Mask Multiclass | `output/mask/multiclass_mask/*.png` |
| Mask Instance | `output/mask/instance_mask/*.png` |
| Mask RGB | `output/mask/instance_rgb_mask/*.png` |
| Metadata JSON | metadata and review information for the exported dataset |

For split-aware datasets, outputs are placed inside the relevant split folder. The source image and source annotation files are not the export destination.

Dataset-wide export can stop when unresolved review items remain. Resolve or mark review items before running the final export. If no format is selected, the app blocks saving and image navigation until a format is selected.

**Known multiclass-mask export limitation:** the existing low-level exporter
omits polygons whose labels are absent from the supplied class mapping (including
`ignore` when it is not mapped), rather than rejecting them. A successful PNG
write does not prove that all annotated polygons were represented. Review
the class mapping and inspect exported masks before using them as scientific
ground truth. This pre-existing limitation is covered by three expected-failure
regression tests.

## 11. Dataset analytics

Open `Analytics` after loading a dataset. Analytics are generated from saved annotations, not unsaved canvas edits. Use `Regenerate` after saving new annotation work.

The page includes:

- summary cards and per-class counts;
- image dimensions and aspect-ratio insights;
- annotation heat maps with class filtering and optional box overlay;
- class balance and class co-occurrence views;
- object-count distributions per image;
- class-size statistics;
- an object-count histogram whose bars open the corresponding images;
- quality checks for missing annotations, null or unknown labels, tiny boxes, and invalid image sizes; and
- export-readiness warnings and recommended formats.

Analytics help identify dataset imbalance and annotation problems. They are not a model-accuracy evaluation.

## 12. Street-view collector

Open `Collector` from the top menu to add images to a dataset.

### Providers

- Google Street View synthesizes images from requested pitch, field of view, and heading. A Google Maps API key with the required Street View Static API access is required.
- Mapillary downloads community-captured imagery near sampled route points. A Mapillary read token is required.
- KartaView downloads openly licensed imagery. Public reads normally work without a token; a token is optional for user-scoped operations.

### Collection workflow

1. Select the provider and save its API key or token if required.
2. Set the dataset target folder where new images will be written.
3. Define the route with country and city, street names, or start and end coordinates. The map can be used to pick points.
4. Configure the provider-specific capture settings: sampling interval, image size, pitch/FOV/heading or provider resolution and date filters, and a maximum image count.
5. Run a test shot and inspect the preview.
6. Start collection and monitor progress. Use `Stop collection` to end a long run early.
7. Review collected images, remove unwanted captures if needed, and rescan the dataset before annotating the new images.

Keep API keys scoped to the minimum permissions required. Collection may create network costs or provider usage charges, especially for Google Street View.

## 13. Keyboard shortcuts

| Shortcut | Action |
| --- | --- |
| `Left Arrow` / `A` | Previous image |
| `Right Arrow` / `D` | Next image |
| `S` | Save annotations |
| `Ctrl+Z` | Undo |
| `Ctrl+Y` or `Ctrl+Shift+Z` | Redo |
| `Delete` | Delete selected annotations |
| `Backspace` | Delete selection; in prompt tools, remove the last prompt point |
| `Ctrl+A` | Select all annotations in the active tool |
| `Ctrl+M` | Toggle the mask overlay |
| `Ctrl` hold | Temporarily switch to Select |
| `V` / `Esc` | Select tool; `Esc` also cancels an active prompt preview |
| `B` | Box tool |
| `P` | Polygon tool |
| `I` | Points prompt tool |
| `Shift+I` | Smart prompt tool |
| `Enter` | Finish a polygon or accept a Smart preview |
| `M` | Confirm a pending polygon merge |
| `Ctrl+0` | Fit image to window |
| `Ctrl++` / `Ctrl+-` | Zoom in or out |
| `Ctrl+MouseWheel` | Zoom in or out |
| `?` | Open shortcut help |

## 14. Troubleshooting

### The app cannot connect to the backend

Start the app with `run.bat` or `./run.sh`, wait for the backend status to become ready, and refresh the page if necessary. When running manually, check that the backend is on port `7878` and that the frontend is using the URL printed by Vite.

### The dataset validates but no images appear

Check that the selected path is the dataset root containing an `images` folder, or a supported split layout. Use the exact absolute path visible to the backend. Re-run validation after correcting the folder.

### A mask or annotation action is disabled

The current image may not have the required source file. `Generate from Mask` requires an image mask; `Load Boxes` and `Load Polygons` require a matching source annotation. Check the current file card and the dataset tree.

### Save or navigation is blocked

Select at least one export format. If the selected image has a pending Smart preview, accept it with `Enter` or cancel it with `Esc`. Check the status bar for unsaved changes and any toast message.

### AI controls are disabled or model loading fails

Confirm that a model is selected and loaded. The selected model may not support the prompt type being used, or an optional dependency may be missing. For gated repositories, provide the required Hugging Face access token. For local checkpoints, verify the path and use only a trusted `.pt` or `.pth` file.

### Dataset-wide export reports review errors

Open `Filter`, select `Needs review` or `Unreviewed only`, resolve each item, and mark it reviewed. Then run `Convert dataset` again.

### Analytics are slow on a large dataset

Analytics are generated from the saved dataset. Keep the heat-map box overlay off while regenerating very large datasets, then enable it for inspection if needed.

## 15. Final annotation checklist

Before delivering an exported dataset:

1. Confirm the correct dataset path and split layout.
2. Confirm the label list and any source-to-assignment mappings.
3. Review geometry on each image; keep boxes tight and polygons meaningful.
4. Assign class, severity, visibility, and confidence where required.
5. Mark uncertain cases for review and resolve them before final export.
6. Check instance IDs when one physical object has multiple geometry parts.
7. Select the required export formats.
8. Save current edits, then run `Convert dataset`.
9. Review Analytics quality checks and export-readiness warnings.
10. Preserve the source dataset and keep a copy of the generated `output/` directory and metadata.

## Trainer: prepare and train

Open a registered project and choose **Trainer**. **Models** is the model-first
view; **Training runs** shows named experiments and attempts. The **Advanced**
menu contains **Manage storage**, **Compute information**, and **Model lifecycle settings**.

1. Select **Start new training** and name the experiment. Choose the model
   family, task and size. Official weights are reused or acquired by verified
   catalog identity. Registered Model Lake initialization is a separate choice.
2. Review annotation outputs and approve the intended population. Use the
   partition planner's **Analyze dataset** and **Freeze and use split** to
   establish the immutable train/validation population and a separate independent
   test snapshot. Frozen test reservations are permanent in the current
   partition format. Exact duplicate groups must not cross training and
   held-out roles; exact matching cannot detect every related scene.
3. Review workload, device and effective scientific settings in **Data & settings**.
   Use the backend admission details to resolve capacity failures rather than
   assuming a reduced workload. CPU/CUDA profiles do not fall back automatically.
4. Select **Prepare training**. Reopen the named attempt to inspect preparation
   progress or retry eligible failed preparation. Reuse requires verified
   identity and bytes. Verified readiness is not permission to train.
5. In **Train model**, select **Start training** explicitly. Live phase, batch
   and epoch observations do not themselves establish terminal success.
   Cancellation and interrupted ownership are separate from verified completion.

Native Trainer execution requires an eligible strict Linux CPU profile or
an explicitly selected trusted-local Windows CPU/Windows or WSL CUDA profile.
Trusted-local is not an OS sandbox. Native macOS Trainer execution and strict
Windows sandboxing are not supported. Representative Windows and Linux/WSL
qualification does not establish every model/device/workload combination.
Application storage supports macOS paths; native Apple Silicon acceptance
remains unverified.

## Trainer results and evaluation

Open **Training runs** in a registered project and choose **View verified results**
on a successful run. The same Trainer is available in the web and Electron apps.
The detailed results and exports are generated from the stored, verified run.

### Training evidence

Best and last are separate roles. The frozen Ultralytics 8.4.2 detector ranks
checkpoints by box mAP at IoU 0.50 through 0.95. Instance segmentation ranks by
the sum of box and mask mAP over the same IoUs. The framework replaces the
best file on a fitness tie. The Trainer observes which epochs wrote the files
before Ultralytics strips the epoch from the saved model. A missing role is shown
as unavailable. Equal file digests still represent two roles.

The final row is the last observed training epoch. The best row is the
observation for the recorded best-checkpoint epoch. Learning rates and loss
components retain the framework's units and names. Precision, recall and mAP
are fractions. Box and mask metrics are identified by (B) and (M).
Missing, malformed or non-finite scalar observations are unavailable. Duplicate
headers, duplicate or out-of-order epochs and malformed row structure invalidate
publication. The parser also rejects unknown columns, out-of-range fractions,
negative known losses or learning rates, and negative or decreasing cumulative
time. Epoch duration is the difference between adjacent cumulative times when
both are available. CSV missing values are empty fields, and plots leave gaps.
Successful training includes at least one independently verified checkpoint role.
Retained local-research results can also include an independently committed,
unstripped native **Resume** artifact. It is distinct from the best/last
inference weights. Class-level validation is bound to each retained checkpoint
role. Zero measured scores are distinct from unavailable metrics for classes
without targets; inspect the counts and provenance before interpreting results.

Historical records retain their original schema and opaque checkpoint role.
Compatible historical epoch rows are shown after digest and shape verification.
Evaluation requires an authenticated best or last role and a compatible
scientific execution record, which the historical single-checkpoint format lacks.

### Checkpoint evaluation

Choose a verified best or last checkpoint, a dataset role, and an available
device. **Frozen training validation** reuses the training plan's frozen
validation members. **Independent test dataset** materializes an explicitly
selected set of approved images in the same project and binds the separate
snapshot and exact class order. Any shared stable image identity or committed
raw or prepared PNG digest with either source split is rejected. Approved
JPEG and oriented PNG inputs use the EXIF-corrected annotation frame. Conversion
requires a single RGB or grayscale image up to 4,194,304 pixels. The original
stays intact and the preparation records both digests. Near duplicates, recropped images and related scenes require study-level
controls.

Evaluation uses the source run's execution profile, with an explicit eligible CPU
or CUDA device in that profile. The settings record the image size, batch size,
confidence prefilter, NMS IoU, maximum detections, seed and FP32 precision.
The validator computes box and mask metrics separately and exports aggregate and
per-class values where available. Its default confidence prefilter is 0.001,
NMS IoU is 0.7, and maximum detections is 300. Ultralytics reports precision and
recall from its interpolated operating point. mAP50 is average precision at
IoU 0.50 and mAP50-95 averages over IoU 0.50 through 0.95 in increments of
0.05. GPU execution can vary across runs.

The parent derives class target counts from sealed labels. Ultralytics 8.4.2
deduplicates float32 class-and-box rows, using polygon envelopes for segments.
The report records the source counts and evaluated target counts. The parent
verifies the population, artifact bytes and independently checkable statistics.
Each box or mask aggregate is the unweighted mean over classes with targets,
including classes with no predictions. A non-finite class observation makes the
corresponding mean unavailable. The parent checks these relationships with
an absolute tolerance of 10⁻¹² for the framework's float64 values.
The ten-threshold AP mean must be between AP50 divided by ten and
(AP50 plus nine) divided by ten. Training CSV validation allows 0.000006 for
framework rounding. Matching is performed separately at each IoU threshold.
The validator does not impose a monotonic AP sequence. Prediction-dependent
scores come from the admitted validator. Historical evaluation artifacts are
preserved and fail results readback with `evaluation_metrics_unverified` if
their scores fail validation.

The results include class-mean box and mask precision-recall and confidence
curves from the validator. Confusion matrices show counts and normalization by
true class. The pinned validator uses box matching at IoU 0.45 for this matrix.
With the default 0.001 validation prefilter, the matrix uses confidence 0.25.
Otherwise it uses the selected prefilter confidence. JSON records both matrix
thresholds. Matrices are available for up to 64 classes. Curves are unavailable
when the split has no targets. Training trends include available losses,
learning rates and observed epoch durations.

Segmentation includes a separate per-class pixel evaluation. Committed polygons
are rasterized at native PNG dimensions by flooring scaled vertices and filling
inclusive integer boundaries. Ultralytics native retina masks are used at their
original image dimensions, with a binary cutoff of 0.5 and the recorded
pixel confidence and NMS settings. Pixel and shape metrics use the AP prefilter
unless you set a separate operating threshold. Choose it on validation or
operational data before testing. Incomplete foreground distance summaries are
excluded from model ranking. Masks are unioned within each class. IoU is
intersection divided by union and Dice is twice the intersection divided by the
sum of predicted and truth pixels. Empty-empty images contribute 1 to both.
Precision and recall are unavailable when their respective denominator is zero.
Macro precision and recall average defined per-image fractions and report the
number of contributing images, including within the foreground-positive and
background-only subsets. Micro precision and recall divide the pooled
intersection by pooled predicted and truth pixels, respectively. If no image
contributes to a macro metric, its value is unavailable. The verified JSON and
CSV exports include both aggregations and preserve the per-image evidence.
Foreground-positive and background-only results are shown separately alongside
the mean, median, global overlap, and zero-prediction counts.

For segmentation, the optional **Compute crack-shape metrics** profile adds
native-resolution merged-class mask measurements. Select the boundary tolerance
(1-10 pixels) and the classes where tubular clDice is meaningful. Boundary
F-score also reports the doubled-tolerance sensitivity result. Undefined
surface distances are unavailable, not zero. Keep the same shape profile and
metric definitions when comparing runs.

The comparison reports strict agreement, disclosed environment differences,
or incompatible scientific provenance. Both results must share source lineage,
an identical evaluation population and class mapping, and the same algorithm,
settings and metric schema. JSON export includes charts, pixel evidence, the
plan, software and exact commitments. CSV exports scalar evidence with run and
output digests.

### Storage and execution

Per-role checkpoint limits remain 64 MiB for ordinary profiles, 96 MiB for
YOLOv8 large and 160 MiB for extra-large. Admission charges both retained roles
against the existing combined storage ceiling, in addition to the immutable
input copy and the existing staging budget. Strict Linux applies hard staging
quotas. Trusted-local staging is sampled during execution and checked after
process cessation. Earlier recipes retain their 16-workspace and 2 GiB project allocation
contracts. The local-research policy uses a 10 GiB per-run workspace charge
and a 40 GiB project workspace capacity, subject to retained allocations,
file/object limits and available disk. Admission reserves capacity before launch. Completed
training and evaluation evidence is retained until an explicit storage operation.
Evaluation GPU admission accounts for checkpoint bytes, batch and input size,
task, and bounded native segmentation masks. CUDA memory controls remain
allocator controls. Execution profiles require explicit selection.

The application handles checkpoints as opaque bytes. A native worker loads
the verified selected checkpoint after authentication and admission. The
parent confirms native exit, checks staged outputs, independently hashes
retained files, and publishes the terminal result only after sealing its
artifact commitment. Evaluation does not change the source run or the active
annotation model.

## Model Lake

In **Training runs**, open a successful scientific result and choose
**Register best** or **Register last**. Optional display details belong to the
version. The run, role, output commitment and checkpoint bytes identify it.
The two roles remain distinct when their SHA-256 values match. Model Lake
retains one verified copy of shared bytes in project-owned application storage.
Historical opaque checkpoints retain their original role in Trainer history.

Open **Trainer** from the annotator toolbar and select **Models**. A new
registration starts as a candidate. Attach a verified evaluation from Trainer,
or evaluate the registered bytes using the existing supervised evaluator.
A new evaluation still needs its approved dataset publication. The version,
checkpoint, attached evaluation evidence and decision history remain
inspectable when the originating training workspace is unavailable.

Establish a scientific baseline by selecting a version and one of its verified
evaluations. A baseline can be replaced explicitly. Select a baseline for
annotation separately. Comparing models checks the exact images and annotations,
class order, task, evaluation settings, measurement definitions and environment.
Comparisons with a training overlap or a different scientific contract are
ineligible. Environment differences are displayed and block promotion.
Matching image IDs and sealed PNG digests detect overlap. Near duplicates,
recropped images and related scenes require study-level controls. A comparison
of validation splits retains its validation designation.

A policy requires at least one required rule. Select the metric under verified
observations and enter an improvement threshold in fraction units.
Examples are `box.map50_95`, `mask.map50_95`, `pixel.micro.iou`,
`pixel.macro.image_mean_dice` and `pixel.class.0.foreground_positive.mean_iou`.
Required unavailable observations block promotion. Optional outcomes are
recorded for review. A passing assessment enables the explicit **Promote**
action. Changes to the registry expire that assessment.

The annotation panel shows the scientific baseline, persistent active version
and actual loaded version. Use **Load active model** or **Preview candidate**
with explicit checkpoint trust acknowledgement. Restore active loads the
persistent selection. **Open in Annotator** on an eligible registered version
opens the **My Models** selector with that version selected, without loading it.

A candidate is available for explicit preview. An active or previously approved
superseded version can be loaded for the annotation session without changing
the persistent selection or scientific baseline. Rejected, unregistered,
incompatible and invalid versions cannot be loaded. Cross-project loading
keeps custody and scientific history in the source project and requires
unambiguous destination labels containing every registered class by name.
The source dataset need not remain available when the registered checkpoint
and provenance are still valid.

Choose Auto, CPU or CUDA for registered inference. This release's registered
loader requires PyTorch 2.8.0+cu126 and Ultralytics 8.4.2 and checks the
registered YOLOv8, YOLO11 or YOLO26 detection/segmentation task, scale and class
mapping. The backend rechecks source/destination authority, registry revision,
checkpoint bytes and current session before installing the runner. Pending and
loaded registered versions are protected against rejection or unregistration
by cooperating updated application processes. **Unload** retires the loaded
registered model; a failed replacement retains the prior runner when it is
still available. Roll back the persistent selection to an eligible prior
version through the version details.

To fine-tune a registered version, choose **Registered Model Lake checkpoint**
under **Initialization** in the training form and select the exact version.
The new dataset must use the same ordered class labels, model family, scale,
and task. Trainer reads the selected bytes from Model Lake, so the originating
run workspace can be offline. Each attempt starts with a fresh optimizer.
Registering a child records its parent ID and leaves the child as a candidate.

### External weights in Trainer

Open **Trainer → Models → External weights** with the destination project selected.
The first successful store or copy upgrades that project's Model Lake registry to schema 2.
Earlier readers cannot open the upgraded registry. Stored copies are retained, consume capacity
and have no removal command. Use a disposable project for review.

#### Store and check a file

Choose a SafeTensors file and review the display name. **Store weights** computes SHA-256
in the browser, then the backend checks length, digest and tensor layout before publication.
The accepted subset uses contiguous data, keys starting with `model.`, F16, F32 or I64,
at most 8 dimensions per tensor, 8,192 tensors and a header up to 1 MiB.
These checks cannot establish the model architecture, ordered classes, training history or safety for execution.
Standard uncompressed little-endian PyTorch ZIP checkpoints (.pt, protocol 2) can be stored as inert objects.
Choose **Convert to numeric weights**, select the exact architecture and enter the ordered class labels.
The converter never executes pickle globals, imports serialized Python classes or runs the checkpoint's model configuration.
For a standard object checkpoint it selects EMA when present, otherwise the model; plain state dictionaries are also supported.
It retains the original byte identity, selected role and numeric conversion. Unsupported encodings, tensor layouts or class mappings are rejected.
Renaming a file does not convert it. Conversion alone does not establish behavioral equivalence to a custom graph.

Expand the stored entry and select **Verify stored bytes** to check size and digest again.
If a request stops, refresh before retrying. Publication can finish after the browser disconnects.
An exact retry reuses an existing entry. A different display name creates a separate entry
that can share the same bytes. Each file is limited to 160 MiB. Projects allow up to 2 GiB
of Model Lake artifacts, 128 combined version and intake entries, 512 events and a 16 MiB registry.

#### Copy a registered version or tensor file

Use **Browse other projects** and check the source project, checkpoint role and digest.
**Copy to this project** stores an independent copy with the source scope, revision, version and
retained registered ancestry. Refresh if the source changed. A file uploaded directly cannot
establish this provenance.

#### Prepare an imported model

In Trainer, choose the matching YOLOv8, YOLO11 or YOLO26 detection or segmentation architecture
and **Imported or converted tensor weights** under **Initialization**. The Windows CPU path admits
candidate graphs for the catalogued n, s, m, l and x scales, subject to native capacity and full state checks.
An expanded numeric file must contain exactly three metadata entries: `resource` (the exact model),
`blueprint` (the SHA-256 of its pinned installed YAML) and `class_map_digest` (ordered project classes).
F16 numeric state is promoted to F32 for execution. The legacy single-class YOLOv8n layout remains valid.
The resource name identifies the graph. The file itself must contain tensors only.
Ask the trusted producer for a complete state export including buffers. The supported blueprint
digest is `405a3c302eb6096103a99af4d82c1d2d8b2bbff469a228c55aac944b2c19672a`.
Keep the source file and its training records. Never load an unknown object checkpoint to convert it.
Confirm the displayed digest and class order against a trusted source. The worker checks the
complete tensor state. Storage and preparation alone cannot guarantee successful loading.

A copied SafeTensors entry follows the same checks as a direct import. Copies preserve their
source chain and remain independent of later source changes. Copied registered object
checkpoints can be converted to numeric weights using the source model and class-map identities.
Prepare the split and review the saved settings. When ready,
select the saved validation split or a frozen held-out test snapshot, then select
**Evaluate original weights** to run evaluation separately from training. Inspect the result
in run history. Outside a reservation the original-evaluation form defaults to
96 px, FP32, batch 2, confidence 0.001, NMS IoU 0.45, up to 32 detections and seed 19.
For a reserved campaign, the original and candidate must use the exact prospective
evaluation settings and target snapshot instead.
Large evaluation sets may exceed the evidence budget. Keep the approved split intact.
For a technical comparison of the imported model and its immediate adapted checkpoint,
evaluate both against the same frozen held-out snapshot with identical evaluation settings.
The backend binds the original weights and preparation, rejects overlapping populations,
and checks the recorded checkpoint lineage and ranking evidence. The comparison is not
proof of independent acquisition or original-domain retention and does not authorize
model adoption or scientific promotion.

To retain the original evaluation, choose **Attach in Model Lake** in its result view.
In **External weights**, open the matching entry and attach the completed evaluation.
This upgrades the project registry to schema 3 while preserving all checkpoint identities.
Earlier readers cannot open schema 3. Attached evidence is protected against deletion.

Attach the adapted checkpoint's evaluation in its registered model details. In **Compare
with imported parent**, select the original evaluation and request an assessment. The
backend verifies both retained results and checkpoint bytes, then checks the immediate
training and validation population. It reports direct exclusion separately from acquisition
independence and original-domain retention. Policy outcomes are diagnostic: missing
programme history, reservations, review completeness or statistical adequacy prevent
operational adoption. This assessment does not change the active checkpoint or baseline.

Start training separately. When available, the adaptation recipe uses fresh AdamW at 160 px,
learning rate 0.0001, weight decay 0.0005, FP32 and no warmup, flips or mosaic. Check the
displayed recipe before launch. The older 96 px SGD smoke recipe is for execution checks.
Neither resumes optimizer state. Synthetic qualification does not establish crack-detection quality.
A changed child does not demonstrate improvement. Registering it keeps it as a candidate.
A prospectively reserved operational campaign can authorize explicit adoption after the verified comparison and declared coverage/performance checks.
The first-cycle authority requires a fresh project history, exactly one ready preparation,
and the ordered original evaluation, adaptation and candidate evaluation. Extra, failed
or interrupted submissions can prevent adoption; consult the campaign preconditions.
Before the first adoption, candidate evaluation requires the registered child of
the reserved preparation, the reserved test snapshot and settings, and CPU.
A mismatched or premature candidate evaluation is refused before a submission
receipt is created. This restriction lasts while the campaign is active, including
after a failed or cancelled run, an unsuccessful assessment or a rejected candidate.
Adoption ends it. Otherwise, when the campaign can no longer succeed or you want to
abandon it, enter a reason and choose **Close campaign** under **Operational adoption
and rollback**. Finish or cancel pending work first. Closure is permanent: the campaign
cannot be assessed, adopted or reopened, and the project cannot reserve another one.
All evidence, receipts and reservations are kept. Ordinary exploratory evaluations are
then accepted again, but they never become evidence for the closed campaign.
The reservation binds the operator-selected 96-320 px image size (multiples of 32),
confidence, NMS IoU, maximum detections, CPU and FP32 for subsequent annotation.
The prospective `square_letterbox_v1` inference profile fixes the padded input
to the declared square, matches the annotation predictor's resize rounding and
uses single-label NMS in evaluation. Ordinary historical evaluations retain
their original rectangular behavior and are not comparable to this profile.
Segmentation AP uses the validator's mask metric representation; it does not
qualify every downstream raster-to-polygon conversion or editing operation.
Batch and seed are evaluation parameters. Loading a selected checkpoint uses this
configuration and later annotation settings cannot override it. Preview is exploratory.
Geometry editing and downstream annotation filtering are not qualified by the AP decision.
Transferred training and validation membership is checked wherever retained; known
overlap prevents adoption. New registered-model transfers follow recorded resumed
runs back to their originating weight parents, including earlier registered models.
If a resumed source run or its required historical publication cannot be verified,
the transfer is refused rather than silently losing exposure evidence.
Partial upstream records, unknown original-domain retention and unestablished
statistical adequacy are not scientific proof.
Rollback may restore the immutable original selection with the same reserved inference configuration;
it does not change scientific baseline eligibility.
Stored opaque objects cannot be used directly for annotation, promotion or activation.
Imported ancestry blocks automatic eligibility.
The original registered version stays in its source project. Existing evaluation comparisons
retain their historical meaning. A strict comparison alone cannot establish independence.
Acquisition history, upstream exposure, near duplicates and original-domain retention may be unknown.

### Research preparation and execution

Research recipes can customize image size, optimizer, learning rate and
augmentation. Eligible local CUDA also records explicit AMP/FP32 selection.
Trainer records requested settings in the immutable plan and verifies effective
settings before publishing results. Smoke uses fixed settings.

Current trusted-local research v3 admits at most 10,000 selected training
and validation images, 500 cumulative epochs, batch 64 and 8 GiB of dataset
publication, with a 24-hour native supervision limit. These are upper bounds,
not a jointly guaranteed workload. The application checks actual RAM and disk,
model-specific memory bounds, and explicit CUDA-device admission. It does not
silently reduce the requested images, epochs, resolution or batch. Review
capacity diagnostics if preparation fails. Earlier extended CPU research
retains 112 selected images, 24 epochs, 448 image-epochs and the 1,200-second
limit. The strict Linux CPU profile retains its smaller research envelope
and bounds the worker to at most two available logical CPUs, one framework
thread and an aggregate CPU-time limit.

Submission history shows the number of dataset files processed. Use
**Resume dataset preparation** after an interruption. Trainer verifies the
original preparation request and the previously written files before
reusing them. After preparation completes, use **Start prepared training**
to launch the run. A changed or unverifiable preparation requires attention
before Trainer can continue.
A newly submitted attempt can reuse verified files left by a cancelled
preparation when its immutable dataset and scientific settings match.

Choose **Snapshot library** as the dataset source to reopen a sealed snapshot
and assign its members to training and validation.

### Stateful continuation

Choose **Resume training** on an eligible source attempt in Training runs or
the model library. This is different from initializing a fresh optimizer
from a registered best/last checkpoint.

- For a completed run, enter the additional epochs; the new phase targets
  the previous cumulative epoch plus the additional epochs.
- For an interrupted run, the retained checkpoint and cessation evidence must
  be verified. Resume completes the original remaining epoch target.
- The source identity, original device, model, task, classes and effective
  settings must match. There is no silent device substitution.
- Eligible completed-run expansion adds reviewed training members via a new
  frozen partition. Original training members, validation and test members
  retain their sealed bytes and annotations. The new phase selects its own
  best checkpoint while preserving the source phase evidence.

Native optimizer, EMA and scaler state are restored and checked. The learning
rate schedule is reconstructed for the cumulative target; this is not a
bitwise-exact restart of an uninterrupted run. Prepare the new immutable
request and explicitly start training after it becomes ready. Inspect
cumulative history with the phase boundaries retained.

### Trainer storage

Open **Advanced > Manage storage** in Trainer to view the project's resources,
capacity, and blocking references. Logical file sizes, measured allocation
where available, reserved capacity, and retained bytes appear separately.

Choose **Preview cleanup** and review the exact resource before confirming.
Training runs also offers **Clear artifacts** for successful eligible attempts:
remove redundant inputs and caches while retaining checkpoint roles (including
available Resume state), results and provenance. Archiving is not deletion;
permanent deletion requires a separate current preview and explicit confirmation.
Retained model, lineage, dataset and other references may block removal.
Permanent deletion retains the necessary commitments and tombstones and does
not release permanent test reservations.

An unreferenced provider publication is eligible. A successful training
workspace becomes eligible once Model Lake holds a verified checkpoint from
that run. Reclaiming the workspace releases the input and checkpoint copies
while retaining the run identity, metrics, and publication evidence. Model
Lake keeps its registered checkpoints and attached evaluation evidence.
Evaluate reclaimed runs through Model Lake using an available registered
checkpoint.

If cleanup is interrupted, refresh the resource and request a new preview.
Active operations and unverified resources retain their storage until the
blocking reference or ownership issue is resolved.

Each project can retain up to 128 versions, 2 GiB of checkpoint bytes, eight
evaluations per version and 512 registry revisions, subject to a 16 MiB
registry limit. Individual checkpoints use the Trainer's model-specific limit
up to 160 MiB. Registration reserves one transfer at a time per project.
Interrupted staging files are recovered under the project lock. Any published
bytes left without a version count toward capacity and can be reused by an
identical retry. Automatic deletion and legacy MIIRAG migration are outside
this workflow.

### Trainer store upgrades and rollback

The current Trainer reads historical v0.2.16 run stores. The first accepted
durable submission upgrades that project's owned run store to SQLite schema
v2 in the same transaction. v0.2.16 cannot read a v2 run store. Before upgrading
a project you may need to reopen with v0.2.16, stop all Trainer processes and
retain a verified copy of the complete project, including its owned Trainer
store and any SQLite sidecars. Keep the copy separate from the live project.

To roll back, keep the upgraded project and use the verified pre-upgrade copy
in the prior application. Runs and submission receipts created since the copy
are available only in the upgraded project. Downgrading the application does
not rewrite the project's database. A pre-upgrade copy verified for the prior
app is the rollback boundary, including when a later build adds fields to v2
run commitments.

## Human Loop

Open **Human Loop** from Annotator or Trainer after registering an eligible
checkpoint and saving a comparison policy in Model Lake.

1. Choose the registered baseline, the datasets to annotate and an eligible
   image target. Start the cycle, then load its baseline in Annotator.
2. Use **Detect**, edit the results and **Save**. Approve the saved annotations
   for training and freeze reviewed partitions in Trainer. Human Loop shows
   eligible, unresolved and excluded feedback separately.
3. Choose the reviewed partitions and an optional replay count. **Prepare
   adaptation** freezes the composition. Open it in Trainer to configure,
   prepare and explicitly start the training run.
4. Register a completed checkpoint from Trainer results. Evaluate the
   baseline and candidate on each held-out set shown in Human Loop. The
   candidate handoff carries the baseline's retained evaluation settings.
5. Record a reason and choose **Adopt candidate**, **Retain candidate** or
   **Reject candidate**. Adoption requires passing matched comparisons and
   explicit authorization. Open Annotator with the operational selection to
   load it.

Use **Cycle history** to revisit decisions and their evidence. Failed,
cancelled and interrupted attempts remain in Trainer history. After an
adoption you can restore the previous cycle baseline while the adopted
checkpoint remains selected and the cycle is the latest one. Start another
cycle to adapt the selected checkpoint or choose an earlier baseline.

Annotation Review records the status of the annotation. Trainer approval
determines whether the exact saved output is eligible for training. Automatic
feedback describes what happened to the AI proposal. An unresolved or stale
proposal cannot replace current Trainer approval.

Record acquisition groups for images from the same capture or survey pass,
including copies and crops. A confirmed overlap or suspected copy prevents
the independent comparison. A verification failure means the application
could not establish the evidence needed for that comparison. A clean image
screen alone cannot prove independent acquisition: crops, resizes and
heavily transformed images can escape detection. Use separately sourced
held-out data and keep the final study set out of training and model selection.
