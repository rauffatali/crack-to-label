<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/logo-dark-background.png">
    <img src="assets/crack-to-label-logo.svg" alt="Crack-to-Label logo" width="104" height="104">
  </picture>
  <h1>Crack-to-Label</h1>
  <p><strong>Collect. Annotate. Train. Evaluate. Improve.</strong></p>
  <p>A local-first computer vision workbench for building datasets, training models and evaluating the next iteration.</p>
  <p>
    <a href="https://github.com/rauffatali/crack-to-label/releases/tag/v0.3.0"><img src="assets/readme/release-badge.svg" alt="Published release v0.3.0" height="22"></a>
    <a href="#installation-and-quick-start"><img src="assets/readme/python-badge.svg" alt="Requires Python 3.12" height="22"></a>
  </p>
  <p>
    <a href="#capabilities">Capabilities</a> ·
    <a href="#human-loop-workflow">Human Loop</a> ·
    <a href="#models-and-annotation-formats">Models &amp; formats</a> ·
    <a href="#installation-and-quick-start">Quick start</a> ·
    <a href="#documentation">Documentation</a>
  </p>
  <a href="assets/readme/annotator.webp"><img src="assets/readme/annotator.webp" alt="Annotator showing a bundled pavement crack image with a selected crack bounding box" width="100%"></a>
  <p><sub>Annotator with a labeled bounding box derived from a bundled sample mask. Select the screenshot for full resolution.</sub></p>
</div>

## Overview

Crack-to-Label began as a pavement-damage annotation tool and supports custom object classes. Its browser and Electron interfaces use a local Python backend. You can start with existing images, masks or labels, then take reviewed annotations through training, held-out evaluation and model selection.

**Version scope.** This README follows the `main` branch layout after the GUI and branding updates. The published v0.3.0 release uses the earlier launcher layout. [Published v0.3.0 instructions](https://github.com/rauffatali/crack-to-label/blob/v0.3.0/README.md)

## Capabilities

The screenshots show the running web app. Annotator uses the bundled sample, and Analytics includes crops and labels derived from its images and masks. Trainer, Model Lake and Human Loop show a separate synthetic demonstration. Select any screenshot to inspect it at full resolution.

### Collector

<a href="assets/readme/collector.webp"><img align="right" hspace="8" vspace="8" width="510" src="assets/readme/collector.webp" alt="Collector showing route endpoints on Unter den Linden in Berlin and three nearby KartaView street imagery previews"></a>

Build a dataset along a road route using **Google Street View**, **Mapillary** or **KartaView**. Configure sampling, preview a capture and review the collected images before annotation. Provider credentials and charges depend on the service.

Unter den Linden, Berlin. Imagery © Grab and KartaView Contributors, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Map © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).

[Street-view collector guide](docs/user-guide.md#12-street-view-collector)<br clear="all">

### Annotator

Draw and edit bounding boxes and polygons, convert masks into annotations, or use a local model to propose objects and masks. Review labels and export annotations for detection or segmentation.

[Annotation guide](docs/user-guide.md#5-annotate-an-image)

### Analytics

Inspect saved annotations for class imbalance, missing labels, geometry problems and export readiness. Use the class and object-count distributions to decide what to review or collect next.

<a href="assets/readme/analytics.webp"><img width="100%" src="assets/readme/analytics.webp" alt="Dataset Analytics displaying image and annotation counts, class counts, image dimensions and an annotation heat map for the bundled sample"></a>

[Dataset analytics guide](docs/user-guide.md#11-dataset-analytics)

### Trainer

Prepare immutable datasets from reviewed labels, train detection or instance segmentation models, and continue eligible runs. Evaluate verified checkpoints against frozen data and compare results produced under compatible settings.

<a href="assets/readme/trainer.webp"><img width="100%" src="assets/readme/trainer.webp" alt="Completed 32-epoch YOLO11n run with verified artifacts and validation scores on synthetic pavement images"></a>

The demonstration uses 64 training, 16 validation and 24 independent test images. Each synthetic surface was generated separately. The scores illustrate the workflow on synthetic data. [Independent test results](assets/readme/trainer-evaluation.webp)

Native execution depends on the platform, execution profile, device and workload. Supported profiles include strict Linux CPU and explicitly selected trusted-local Windows CPU or Windows/WSL CUDA. [Training guide](docs/user-guide.md#trainer-prepare-and-train) · [Native execution and limits](TECHNICAL-REFERENCE.md#local-trainer)

### Model Lake

<a href="assets/readme/model-lake.webp"><img align="left" hspace="8" vspace="8" width="510" src="assets/readme/model-lake.webp" alt="Model Lake showing a registered YOLO11n checkpoint and its independent test evidence from the synthetic demonstration"></a>

Register verified checkpoints and attach evaluation evidence when available. Inspect lineage and compare eligible checkpoints before deciding which model to adopt. Registration, adoption and loading a model for inference are separate actions.

[Registered checkpoint details](assets/readme/model-lake-detail.webp) · [Model Lake guide](docs/user-guide.md#model-lake)<br clear="all">

### Human Loop

<a href="assets/readme/human-loop.webp"><img align="right" hspace="8" vspace="8" width="510" src="assets/readme/human-loop.webp" alt="An open Human Loop cycle showing its registered baseline, feedback target, training data preparation and cycle history"></a>

Capture feedback from saved AI-assisted edits, prepare a reviewed dataset composition with optional replay, and adapt a candidate in Trainer. Compare it with the baseline and record an explicit decision.

[Human Loop guide](docs/user-guide.md#human-loop)<br clear="all">

## Human Loop workflow

<a href="assets/readme/human-loop-workflow.svg">
  <picture>
    <source media="(max-width: 600px)" srcset="assets/readme/human-loop-workflow-narrow.svg">
    <img width="100%" src="assets/readme/human-loop-workflow.svg" alt="Eight steps in Human Loop, starting from a registered baseline and returning after an explicit adoption, retention or rejection decision.">
  </picture>
</a>

Adoption requires passing matched comparisons and explicit authorization. A project can restore the previous cycle baseline while the adopted checkpoint remains selected and that cycle is the latest. Replay is optional. Assess each candidate on appropriate held-out data, including earlier domains when retention matters. [Human Loop decisions and evaluation limitations](docs/user-guide.md#human-loop)

## Models and annotation formats

| Use | Supported families or formats |
| --- | --- |
| AI-assisted detection | YOLOv8, YOLO11, YOLO26, Faster R-CNN and RF-DETR |
| AI-assisted segmentation | SAM, SAM 2.1, SAM 3 and 3.1, YOLO segmentation, Mask R-CNN and RF-DETR Segmentation |
| Native training | Ultralytics YOLOv8, YOLO11 and YOLO26 detection and instance segmentation |
| Annotation input | YOLO boxes and polygons, Pascal VOC, COCO and image masks |
| Annotation export | YOLO boxes and polygons, Pascal VOC, COCO, binary, multiclass, instance and RGB instance masks, and metadata JSON |

Inference supports eligible pretrained, registered and custom checkpoints. SAM 3 and 3.1 use prompts. Availability depends on the model, task and device. [Model compatibility](TECHNICAL-REFERENCE.md#ai-assisted-annotation) · [Export details and caveats](docs/user-guide.md#10-export-annotations)

## Installation and quick start

Install **Git**, **Python 3.12**, **Node.js with npm**, and **uv**. Clone the repository and set up its Python environment.

```sh
git clone https://github.com/rauffatali/crack-to-label.git
cd crack-to-label
uv sync --python 3.12
```

Launch Electron with the command for your shell. The launcher installs frontend dependencies if needed.

| Windows (PowerShell) | POSIX |
| --- | --- |
| `.\run.bat` | `./run.sh` |

In Setup, validate and load a **copy** of `assets/sample_dataset/`. Select an image, generate annotations from its mask or draw your own, then select an export format and save. Use the [dataset guide](docs/user-guide.md#2-prepare-a-dataset) to bring your own data.

[Browser launch](docs/user-guide.md#manual-web-development-launch) · [Alternative installs and version switching](TECHNICAL-REFERENCE.md#installation) · [First launch after v0.3.0](TECHNICAL-REFERENCE.md#first-launch-after-updating-from-v030)

## Documentation

- **[User Guide](docs/user-guide.md)** for collection, dataset setup, annotation, export, analytics, training, evaluation and Human Loop.
- **[Technical reference](TECHNICAL-REFERENCE.md)** for installation, model compatibility, Trainer admission, storage and migration, upgrades and downgrades.
- **[Local access and trust](docs/user-guide.md#local-access-and-trust-model)** for HTTP, WebSocket and checkpoint boundaries. See also [desktop navigation policies](docs/user-guide.md#desktop-navigation-and-external-links).
- **[Troubleshooting](docs/user-guide.md#14-troubleshooting)** for startup, dataset, model and export issues.
