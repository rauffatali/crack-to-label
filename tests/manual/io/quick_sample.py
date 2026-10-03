"""Manually inspect mask loading and bounding-box extraction on dataset samples.

Run from the repository root with `python -m tests.manual.io.quick_sample <dataset-root>`.
The dataset root must contain `images/` and `annotations/`; plots require a desktop
Matplotlib backend and generated images go under `tests/manual/output/quick-sample/`.
"""

import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from core.services.mask import mask_to_boxes
from core.io.data_loader import load_image_and_mask_pil

DEFAULT_OUTPUT_DIR = Path("tests/manual/output/quick-sample")


def _sample_paths(dataset_path, image_name):
    dataset_path = Path(dataset_path)
    image_path = dataset_path / "images" / image_name
    mask_path = dataset_path / "annotations" / f"{Path(image_name).stem}.png"
    return image_path, mask_path


def _load_pair(image_path, mask_path, cache_dir):
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return load_image_and_mask_pil(
        str(image_path),
        str(mask_path),
        orientation_cache_dir=str(cache_dir),
    )


def _visualize_boxes(image, boxes, labels):
    pixels = np.asarray(image)
    figure, axis = plt.subplots(figsize=(10, 8))
    axis.imshow(pixels)
    for box, label in zip(boxes, labels):
        x1, y1, x2, y2 = box
        axis.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="red", linewidth=2))
        axis.text(x1, max(0, y1 - 3), label, color="white", backgroundcolor="red")
    axis.axis("off")
    figure.tight_layout()
    return figure


def quick_test_single_sample(dataset_path, image_name="1.jpg", output_dir=DEFAULT_OUTPUT_DIR):
    """Display one image/mask pair with boxes derived from its mask."""

    image_path, mask_path = _sample_paths(dataset_path, image_name)

    print(f"Testing with sample: {image_name}")
    print(f"Image path: {image_path}")
    print(f"Mask path: {mask_path}")

    # Check if files exist
    if not image_path.exists():
        print(f"❌ Image file not found: {image_path}")
        return

    if not mask_path.exists():
        print(f"❌ Mask file not found: {mask_path}")
        return

    # Load image and mask
    print("\n📁 Loading image and mask...")
    output_dir = Path(output_dir)
    image, mask = _load_pair(image_path, mask_path, output_dir / "orientation-cache")

    if image is None or mask is None:
        print("❌ Failed to load image or mask")
        return

    image = np.asarray(image)

    print(f"✅ Successfully loaded!")
    print(f"   Image shape: {image.shape}")
    print(f"   Mask shape: {mask.shape}")
    print(f"   Mask unique values: {np.unique(mask)}")

    # Generate bounding boxes
    print("\n📦 Generating bounding boxes...")
    boxes = mask_to_boxes(mask)
    print(f"✅ Generated {len(boxes)} bounding boxes")

    if len(boxes) > 0:
        print("   Sample boxes:")
        for i, box in enumerate(boxes[:5]):  # Show first 5 boxes
            print(f"     Box {i+1}: {box}")

    # Create visualization
    print("\n🎨 Creating visualization...")
    try:
        labels = [f"Object {i+1}" for i in range(len(boxes))]
        fig = _visualize_boxes(image, boxes, labels)

        # Save the result
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"quick_sample_{Path(image_name).stem}.png"
        fig.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.show()  # Display the result

        print(f"✅ Visualization saved as: {output_path}")

    except Exception as e:
        print(f"❌ Visualization failed: {e}")

def compare_multiple_samples(dataset_path, sample_names=None):
    """Print a compact comparison of mask and box counts across samples."""

    if sample_names is None:
        sample_names = ["1.jpg", "5.jpg", "10.jpg"]

    print("🔍 Comparing multiple samples...")
    print("=" * 50)

    results = []

    for sample_name in sample_names:
        print(f"\nTesting {sample_name}:")

        image_path, mask_path = _sample_paths(dataset_path, sample_name)

        # Check if files exist
        if not image_path.exists() or not mask_path.exists():
            print(f"  ❌ Files not found for {sample_name}")
            continue

        # Load and process
        image, mask = _load_pair(image_path, mask_path, DEFAULT_OUTPUT_DIR / "orientation-cache")
        if image is None or mask is None:
            print(f"  ❌ Failed to load {sample_name}")
            continue

        image = np.asarray(image)

        boxes = mask_to_boxes(mask)

        result = {
            'name': sample_name,
            'image_shape': image.shape,
            'mask_shape': mask.shape,
            'unique_values': len(np.unique(mask)),
            'num_boxes': len(boxes)
        }
        results.append(result)

        print(f"  ✅ {len(boxes)} boxes generated")

    # Print comparison table
    print("\n📊 Comparison Results:")
    print("-" * 70)
    print(f"{'Sample':<15} {'Image Shape':<15} {'Mask Values':<12} {'Boxes':<8}")
    print("-" * 70)

    for result in results:
        print(f"{result['name']:<15} {str(result['image_shape']):<15} {result['unique_values']:<12} {result['num_boxes']:<8}")

    return results

def compare_mask_boxes_with_opencv(dataset_path, image_name="1.jpg"):
    """Compare the current mask-to-box helper with OpenCV contours."""

    print("🔬 Comparing Torchvision vs OpenCV approach...")

    image_path, mask_path = _sample_paths(dataset_path, image_name)

    if not image_path.exists() or not mask_path.exists():
        print("❌ Test files not found")
        return

    # Load image and mask
    image, mask = _load_pair(image_path, mask_path, DEFAULT_OUTPUT_DIR / "orientation-cache")
    if image is None or mask is None:
        print("❌ Failed to load test files")
        return

    image = np.asarray(image)

    # Torchvision approach (our current implementation)
    print("\n🔥 Torchvision approach:")
    torchvision_boxes = mask_to_boxes(mask)
    print(f"   Generated {len(torchvision_boxes)} boxes")
    if torchvision_boxes:
        print(f"   Sample: {torchvision_boxes[0]}")

    # Simple OpenCV approach for comparison
    print("\n🔧 OpenCV approach (for comparison):")
    import cv2

    unique_values = np.unique(mask)
    unique_values = unique_values[unique_values > 0]

    opencv_boxes = []
    for value in unique_values:
        binary_mask = (mask == value).astype(np.uint8)
        contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            opencv_boxes.append([x, y, x + w, y + h])

    print(f"   Generated {len(opencv_boxes)} boxes")
    if opencv_boxes:
        print(f"   Sample: {opencv_boxes[0]}")

    # Compare results
    print(f"\n📈 Comparison:")
    print(f"   Torchvision: {len(torchvision_boxes)} boxes")
    print(f"   OpenCV: {len(opencv_boxes)} boxes")
    print(f"   Match: {'✅' if len(torchvision_boxes) == len(opencv_boxes) else '❌'}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path, help="Root containing images/ and annotations/.")
    parser.add_argument("--sample", default="1.jpg", help="Image filename to inspect.")
    parser.add_argument("--compare-samples", action="store_true", help="Print counts for three representative samples.")
    parser.add_argument("--compare-opencv", action="store_true", help="Compare box extraction with OpenCV contours.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    quick_test_single_sample(args.dataset_root, args.sample, args.output_dir)
    if args.compare_samples:
        compare_multiple_samples(args.dataset_root)
    if args.compare_opencv:
        compare_mask_boxes_with_opencv(args.dataset_root, args.sample)
