"""
Command-line helper to run each SAM runner against a sample image without pytest.

Usage:
    python -m tests.manual.models.segmentation.run_sam_runners --model "SAM 2.1" --image assets/sample_dataset/images/1.jpg

The default pretrained mode may download weights. Set the matching custom-weight
environment variable to use a local checkpoint instead: SAM1_CUSTOM_WEIGHTS,
SAM2_CUSTOM_WEIGHTS, or SAM3_CUSTOM_WEIGHTS.
"""

from __future__ import annotations

import os
from argparse import ArgumentParser, Namespace
from dataclasses import replace
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from PIL import Image, ImageDraw

from core.models.config import AIModelDescriptor, find_model_descriptor
from core.models.registry import create_model_runner

WEIGHT_ENVVARS: Dict[str, str] = {
    "SAM": "SAM1_CUSTOM_WEIGHTS",
    "SAM 2.1": "SAM2_CUSTOM_WEIGHTS",
    "SAM 3": "SAM3_CUSTOM_WEIGHTS",
}
MODEL_CHOICES = list(WEIGHT_ENVVARS.keys())


def _resolve_weights(model_name: str) -> Tuple[str, str]:
    env_var = WEIGHT_ENVVARS.get(model_name)
    if env_var:
        checkpoint = os.environ.get(env_var, "").strip()
        if checkpoint:
            return "custom", checkpoint
    return "pretrained", ""


def _parse_args() -> Namespace:
    parser = ArgumentParser(description="Run SAM, SAM2, or SAM3 on a given image.")
    parser.add_argument(
        "--model",
        choices=MODEL_CHOICES,
        default="SAM",
        help="Select which SAM version to execute.",
    )
    parser.add_argument(
        "--size",
        type=str,
        help="Model size to run (e.g. vit_b, hiera_l). If unspecified it uses the default for the model.",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=Path("assets/sample_dataset/images/1.jpg"),
        help="Image path to run inference on.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="File path to write the visualization PNG.",
    )
    parser.add_argument(
        "--min-area",
        type=float,
        default=0,
        help="Minimum bounding box area (in pixels) to keep.",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0,
        help="Minimum prediction score to keep a box.",
    )
    parser.add_argument(
        "--hide-boxes",
        action="store_true",
        help="Hide bounding boxes on the output visualization.",
    )

    return parser.parse_args()


def run_single(
    model_name: str,
    image_path: Path,
    size: str | None,
    min_area: float,
    score_threshold: float,
    show_boxes: bool,
    output_path: Path,
) -> None:
    if not image_path.exists():
        raise FileNotFoundError(f"Sample image not found: {image_path}")

    descriptor = find_model_descriptor("Instance Segmentation", model_name)
    if descriptor is None:
        raise RuntimeError(f"Model descriptor '{model_name}' is missing from the registry.")

    request_size = size or descriptor.default_size
    if request_size not in descriptor.available_sizes:
        raise ValueError(
            f"Size '{request_size}' is not available for {model_name}. "
            f"Available sizes: {', '.join(descriptor.available_sizes)}"
        )
    if request_size != descriptor.default_size:
        descriptor = replace(descriptor, default_size=request_size)

    weights_source, custom_path = _resolve_weights(model_name)
    if weights_source == "custom" and not Path(custom_path).exists():
        raise FileNotFoundError(f"Custom weights not found: {custom_path}")

    runner = create_model_runner(descriptor)
    if runner is None:
        raise RuntimeError(f"No runner registered for {model_name}.")

    runner.load_weights(weights_source, custom_path)
    image = Image.open(image_path).convert("RGB")
    prediction = runner.predict(image)

    boxes = prediction.boxes or []
    scores = prediction.scores or []
    filtered_indices = []

    for idx, box in enumerate(list(boxes)):
        area = (box[2] - box[0]) * (box[3] - box[1])
        meets_area = area >= min_area
        meets_score = True
        if scores:
            meets_score = scores[idx] >= score_threshold
        if meets_area and meets_score:
            filtered_indices.append(idx)

    filtered_boxes = [boxes[i] for i in filtered_indices]
    if scores:
        filtered_scores = [scores[i] for i in filtered_indices]
    else:
        filtered_scores = []

    prediction.boxes = filtered_boxes
    if filtered_scores:
        prediction.scores = filtered_scores

    print(f"\n=== {model_name} Prediction ===")
    print(
        f" Boxes before filter: {len(boxes)}, after filters: {len(filtered_boxes)} "
        f"(area>={min_area}, score>={score_threshold})"
    )
    _save_visualization(image, prediction, model_name, output_path, show_boxes)


def _save_visualization(image: Image.Image, prediction, model_name: str, output_path: Path, show_boxes: bool) -> None:
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    if show_boxes:
        for box in prediction.boxes or []:
            draw.rectangle(box, outline="red", width=2)

    mask_data = prediction.mask
    if mask_data is not None:
        h, w = mask_data.shape
        overlay_array = np.zeros((h, w, 4), dtype=np.float32)
        ann_ids = np.unique(mask_data)
        ann_ids = ann_ids[ann_ids > 0]
        rng = np.random.default_rng(42)
        for ann_id in ann_ids:
            color = np.append(rng.random(3), 0.35)
            mask_bool = mask_data == ann_id
            overlay_array[mask_bool] = color

        overlay_img = Image.fromarray((overlay_array * 255).astype("uint8"), mode="RGBA")
        overlay = Image.alpha_composite(overlay, overlay_img)

    result = Image.alpha_composite(base, overlay)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(output_path)
    print(f" Saved visualization to {output_path}")
    if prediction.scores:
        top_score = max(prediction.scores)
        print(f" Best confidence: {top_score:.2f}")
    else:
        print(" Scores not available.")


def main() -> None:
    args = _parse_args()
    output = args.output or Path(
        Path("tests/manual/output/models")
        / f"{args.model.replace(' ', '_')}_{args.size or 'default'}_{args.score_threshold:.2f}.png"
    )
    run_single(
        args.model,
        args.image,
        args.size,
        args.min_area,
        args.score_threshold,
        not args.hide_boxes,
        output,
    )


if __name__ == "__main__":
    main()
