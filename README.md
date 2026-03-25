# Crack-to-Label

Crack-to-Label is a desktop image annotation app that converts segmentation masks into bounding boxes, lets you edit boxes and polygons, and exports labels for training detection or segmentation models. It is optimized for pavement crack datasets but works for any object classes.

## Core capabilities
- CustomTkinter desktop UI with zoom, pan, mask overlay, and keyboard shortcuts.
- Dataset indexing with caching (.crack_to_label_index.json) and split-aware paths (train/val/test).
- Load existing annotations from YOLO (bbox or seg), Pascal VOC, COCO, or image masks.
- Generate boxes from masks with connected-components options and polygon simplification.
- Manual editing of boxes and polygons with multi-select, undo/redo, and label assignment.
- AI-assisted detection and segmentation with multiple backends (see below).
- Export to YOLO, COCO, Pascal VOC, plus multiple mask formats (binary, multiclass, instance, instance RGB).

## AI-assisted annotation
Models are selectable in the UI (AI Model button) and run locally with PyTorch.

Object detection:
- YOLOv8, YOLO11 (Ultralytics)
- Faster R-CNN (Torchvision)
- RF-DETR

Instance segmentation:
- SAM, SAM 2.1, SAM 3 (prompt-based; SAM 3 supports text prompts)
- YOLOv8 Segmentation, YOLO11 Segmentation
- Mask R-CNN (Torchvision)
- RF-DETR Segmentation

Notes:
- SAM 3 does not support auto-detect mode; use prompts (boxes, points, or text) instead.
- A Detectron2 runner exists but is not listed by default in the model picker.

## Installation
Python 3.10+ is required.

```
pip install -r requirements.txt
```

Or install from `pyproject.toml`:
```
pip install -e .
```

Optional (uv):
```
uv sync
```

Tip: The base UI needs torch, torchvision, opencv, Pillow, numpy, and customtkinter. AI backends add extra dependencies (SAM, Ultralytics, RF-DETR, Detectron2). See requirements.txt and pyproject.toml for the full list.

## Running
```
python main.py
```

Windows:
```
run.bat
```

Linux/macOS:
```
chmod +x run.sh
./run.sh
```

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
- main.py: entry point for the CustomTkinter app
- gui/ctk/: UI windows and dialogs
- core/: dataset loading, annotation state, exporters, geometry, mask utilities
- models/: AI model runners (YOLO, SAM, Torchvision, RF-DETR, Detectron2)
- assets/: sample images and masks
