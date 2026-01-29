from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import colorsys
import numpy as np
from PIL import Image, ImageTk
from scipy.ndimage import label, find_objects

Point = Tuple[int, int]
Polygon = List[Point]

_BASE_COLORS: List[Tuple[int, int, int]] = [
    (255, 0, 0),       # Red (also used as binary/default)
    (31, 119, 180),
    (255, 127, 14),
    (44, 160, 44),
    (214, 39, 40),
    (148, 103, 189),
    (140, 86, 75),
    (227, 119, 194),
    (127, 127, 127),
    (188, 189, 34),
    (23, 190, 207),
]


def id_to_color(class_id: int, alpha: int = 100) -> Tuple[int, int, int, int]:
    """Deterministically map a 1-based class id to an RGBA color."""
    if class_id <= 0:
        return (0, 0, 0, 0)

    if class_id - 1 < len(_BASE_COLORS):
        base = _BASE_COLORS[class_id - 1]
    else:
        # Golden-ratio hue stepping for well-spaced colors
        phi = 0.61803398875
        h = (class_id * phi) % 1.0
        s, v = 0.65, 0.95
        r, g, b = colorsys.hsv_to_rgb(h, s, v)
        base = (int(r * 255), int(g * 255), int(b * 255))

    return (base[0], base[1], base[2], alpha)


def build_label_color_map(labels: Sequence[str], alpha: int = 100) -> Dict[int, Tuple[int, int, int, int]]:
    """
    Build a {class_id -> RGBA color} map using deterministic palette.
    Class ids are 1-based to match typical segmentation masks.
    """
    if len(labels) <= 1:
        # Binary/single-class: force red foreground
        return {1: (255, 0, 0, alpha)}
    return {idx: id_to_color(idx, alpha) for idx, _ in enumerate(labels, start=1)}


def collapse_mask_channels(mask: np.ndarray) -> np.ndarray:
    """
    Reduce a mask to a single channel while preserving label information when possible.
    - If RGBA and alpha has transparency, use the alpha channel.
    - If RGB with a small palette (<=256 colors), convert colors to label ids and
      remap the most frequent color to background id 0.
    - Otherwise, fall back to grayscale.
    """
    if mask is None:
        return mask

    if mask.ndim == 2:
        return mask

    if mask.ndim != 3:
        return mask

    # Handle RGBA first
    if mask.shape[2] == 4:
        alpha = mask[:, :, 3]
        if np.any(alpha < 255):
            return alpha
        rgb = mask[:, :, :3]
    else:
        rgb = mask[:, :, :3]

    try:
        flat = rgb.reshape(-1, 3)
        flat_view = flat.view(np.dtype((np.void, flat.dtype.itemsize * 3)))
        colors, inverse = np.unique(flat_view, return_inverse=True)
        color_count = len(colors)
    except Exception:
        color_count = None

    if color_count is not None and color_count <= 256:
        labels = inverse.reshape(rgb.shape[:2])
        counts = np.bincount(labels.flatten())
        bg_label = int(np.argmax(counts))
        output_dtype = np.uint16 if color_count > 255 else np.uint8
        remap = np.zeros(color_count, dtype=output_dtype)
        next_id = 1
        for cid in range(color_count):
            if cid == bg_label:
                remap[cid] = 0
            else:
                remap[cid] = next_id
                next_id += 1
        return remap[labels]

    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)


def normalize_mask_values(mask: np.ndarray, preserve_instances: bool = True) -> np.ndarray | None:
    """
    Normalize a raw mask into a single-channel array with background=0.
    - Keeps discrete label/instance ids when they are clearly separated.
    - For low-contrast grayscale masks, uses adaptive thresholding (Otsu) with a fallback.
    - Ensures a uint8/uint16 output suitable for box/polygon extraction.
    """
    if mask is None:
        return None

    a = np.asarray(mask)
    if a.size == 0 or a.ndim < 2:
        return None

    if np.any(np.isnan(a)):
        a = np.nan_to_num(a, nan=0.0)

    # Normalize floats in [0,1] to [0,255]
    if a.dtype.kind == "f" and a.max() <= 1.0 + 1e-6:
        a = (np.clip(a, 0.0, 1.0) * 255.0).astype(np.float32)
    else:
        a = a.astype(np.float32)

    values, counts = np.unique(a, return_counts=True)
    if values.size == 0:
        return None

    # Simple binary mask
    background_value = float(values[np.argmax(counts)])
    if values.size <= 2:
        return np.where(a != background_value, 255, 0).astype(np.uint8)

    # Discrete instance/label map: keep ids and remap background to 0
    if preserve_instances and np.allclose(values, np.round(values)) and values.size <= 256:
        output_dtype = np.uint16 if values.max() > 255 or values.size > 255 else np.uint8
        remapped = np.zeros(a.shape, dtype=output_dtype)
        next_id = 1
        for v in values:
            if v == background_value:
                continue
            remapped[a == v] = next_id
            next_id += 1
        return remapped

    # Continuous mask: adaptive binarization
    a_norm = cv2.normalize(a, None, 0, 255, cv2.NORM_MINMAX)
    a_u8 = a_norm.astype(np.uint8)
    _, bin_mask = cv2.threshold(a_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.count_nonzero(bin_mask) == 0:
        _, bin_mask = cv2.threshold(
            a_u8, max(int(background_value) + 1, 5), 255, cv2.THRESH_BINARY
        )
    return bin_mask.astype(np.uint8)


def load_and_binarize_mask(
        path: str, orientation: int = 1, target_size: Optional[Tuple[int, int]] = None,
        raw_size: Optional[Tuple[int, int]] = None) -> Image.Image | None:
    """
    Load a mask image and return a normalized single-channel PIL Image.
    - Preserves discrete instance/label ids when present.
    - For low-contrast grayscale masks, applies adaptive thresholding.
    - Applies EXIF orientation transformation if specified.
    Returns None on any load/processing failure.
    
    Args:
        path: Path to the mask file.
        orientation: EXIF orientation value (1-8) to apply, default 1 (no transformation).
        target_size: If provided and mask size already matches, skip orientation transform.
        raw_size: Original image size before EXIF transpose (used to infer mask alignment).
    """
    try:
        from core.io.image import apply_exif_orientation
        m = Image.open(path)
        mask_size = m.size

        apply_orientation = orientation > 1
        if apply_orientation and target_size and mask_size == target_size:
            apply_orientation = False

        if apply_orientation and raw_size and target_size and orientation in (5, 6, 7, 8):
            mask_ratio = mask_size[0] / mask_size[1]
            raw_ratio = raw_size[0] / raw_size[1]
            target_ratio = target_size[0] / target_size[1]
            if abs(mask_ratio - target_ratio) < abs(mask_ratio - raw_ratio):
                apply_orientation = False

        if apply_orientation:
            m = apply_exif_orientation(m, orientation)
    except Exception:
        return None

    try:
        arr = np.array(m)
        arr = collapse_mask_channels(arr)
        arr = normalize_mask_values(arr, preserve_instances=True)
        if arr is None:
            return None
        mode = "I;16" if arr.dtype == np.uint16 else "L"
        return Image.fromarray(arr, mode=mode)
    except Exception:
        return None


def mask_to_overlay_rgba(
    mask: Image.Image,
    size: Tuple[int, int],
    color_map: Optional[Dict[int, Tuple[int, int, int, int]]] = None,
) -> Image.Image | None:
    """
    Resize mask to `size` (w, h) with nearest-neighbor, then produce an RGBA overlay.
    - If color_map is provided, uses per-class colors; otherwise defaults to red for any >0.
    """
    try:
        w, h = size
        if w <= 0 or h <= 0:
            return None
        resized = mask.resize((w, h), Image.Resampling.NEAREST)
        a = np.array(resized)
        overlay = np.zeros((h, w, 4), dtype=np.uint8)

        unique_vals = np.unique(a)
        non_zero_vals = [int(v) for v in unique_vals if v != 0]

        for v in non_zero_vals:
            color = None
            if color_map:
                color = color_map.get(int(v))
            # If only one class present and no color_map, default to red
            if color is None and len(non_zero_vals) == 1:
                color = (255, 0, 0, 100)
            if color is None:
                color = id_to_color(int(v), alpha=100)
            if len(color) == 3:
                color = (*color, 100)
            overlay[a == v] = color

        return Image.fromarray(overlay, mode="RGBA")
    except Exception:
        return None


def prepare_mask_overlay(
    mask: Image.Image,
    display_size: Tuple[int, int],
    color_map: Optional[Dict[int, Tuple[int, int, int, int]]] = None,
) -> Optional[ImageTk.PhotoImage]:
    """
    Resize a mask to display_size and return an RGBA PhotoImage overlay.
    Supports per-class coloring via color_map.
    Returns None on failure.
    """
    overlay = mask_to_overlay_rgba(mask, display_size, color_map=color_map)
    return ImageTk.PhotoImage(overlay) if overlay else None


def polygons_from_mask(
    mask_array: np.ndarray,
    min_area: int = 0,
    simplify_factor: float = 0.0,
) -> List[Polygon]:
    """
    Convert a binary mask array to polygons using OpenCV contours.
    - min_area filters small regions.
    - simplify_factor applies approxPolyDP with epsilon = factor * perimeter.
    Returns integer-rounded polygons.
    """
    import cv2

    if mask_array is None or mask_array.ndim < 2:
        return []

    mask = np.asarray(mask_array, dtype=np.uint8)
    if mask.ndim == 3:
        if mask.shape[2] == 4:
            mask = mask[:, :, 3]
        else:
            mask = np.mean(mask, axis=2).astype(np.uint8)

    unique_values = np.unique(mask)
    if unique_values.size == 0 or (unique_values.size == 1 and unique_values[0] == 0):
        return []

    try:
        factor = float(simplify_factor)
    except (TypeError, ValueError):
        factor = 0.0
    factor = max(0.0, factor)

    polygons: List[Polygon] = []
    for value in unique_values:
        if value == 0:
            continue

        binary_mask = (mask == value).astype(np.uint8)
        if np.count_nonzero(binary_mask) == 0:
            continue

        contours_info = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contours = contours_info[0] if len(contours_info) == 2 else contours_info[1]

        for contour in contours:
            if contour is None or len(contour) < 3:
                continue
            area = cv2.contourArea(contour)
            if min_area > 0 and area < min_area:
                continue
            perimeter = cv2.arcLength(contour, True)
            epsilon = factor * perimeter
            approx = contour if epsilon <= 0 else cv2.approxPolyDP(contour, epsilon, True)
            pts = approx.reshape(-1, 2)
            poly = [(int(round(x)), int(round(y))) for x, y in pts]
            if len(poly) >= 3:
                polygons.append(poly)

    return polygons


def polygons_from_instance_mask(    
    mask_array: np.ndarray,
    labels: list[str],
    fallback_label: str,
    min_area: int,
    simplify_factor: float,
    ):
    """Return polygons + per-polygon labels using instance ids in the mask."""
    polygons = []
    polygon_labels = []
    polygon_instance_ids = []

    unique_values = np.unique(mask_array)
    for value in unique_values:
        if value == 0:
            continue

        binary = (mask_array == value).astype(np.uint8)
        if not np.any(binary):
            continue

        value_polys = polygons_from_mask(
            mask_array=binary,
            min_area=min_area,
            simplify_factor=simplify_factor,
        )
        if not value_polys:
            continue

        label = fallback_label
        idx = int(value) - 1
        if labels and 0 <= idx < len(labels):
            label = labels[idx]

        polygons.extend(value_polys)
        polygon_labels.extend([label] * len(value_polys))
        polygon_instance_ids.extend([int(value)] * len(value_polys))

    return polygons, polygon_labels, polygon_instance_ids


def mask_to_boxes(mask, split_connected_components=False, connectivity=8, min_component_area=0, gap_closing=0):
    """
    Convert a segmentation mask to bounding boxes.
    
    Args:
        mask (numpy.ndarray): Segmentation mask where different objects have different pixel values.
        split_connected_components (bool): If True, applies connected components analysis.
        connectivity (int): 4, 8, 12, 24, or 80 (custom kernel size). Only used if split_connected_components is True.
                            4: Standard 4-connected (cross)
                            8: Standard 8-connected (3x3 full)
                            12: 12-connected (4-connected + 3x3 dilation)
                            24: 24-connected (8-connected + 5x5 dilation)
                            80: 80-connected (8-connected + 9x9 dilation)
        min_component_area (int): Minimum pixel area for a connected component.
        gap_closing (int): Number of dilation iterations to merge nearby components.
        
    Returns:
        list: List of bounding boxes as [x1, y1, x2, y2]
    """
    if mask.ndim == 3 and mask.shape[-1] == 1:
        # (H, W, 1) -> (H, W)
        mask = mask[..., 0]
    elif mask.ndim == 3 and mask.shape[0] == 1:
        # (1, H, W) -> (H, W)
        mask = mask[0]
    elif mask.ndim != 2:
        raise ValueError(f"mask must be 2D or single-channel 3D, got shape {mask.shape}")

    unique_values = np.unique(mask)
    unique_values = unique_values[unique_values > 0]  # Remove 0 (background)
    
    if len(unique_values) == 0:
        return []
    
    boxes = []
    
    if split_connected_components:
        if connectivity in (4, 12):
            structure = np.array([[0, 1, 0],
                                  [1, 1, 1],
                                  [0, 1, 0]], dtype=np.uint8)
        elif connectivity in (8, 24, 80):
            structure = np.ones((3, 3), dtype=np.uint8)
        else:
            raise ValueError(f"Unsupported connectivity value: {connectivity}")
        
        radius_map = {12: 1, 24: 2, 80: 4}
        base_radius = radius_map.get(connectivity, 0)

        # kernel for gap closing
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)) if gap_closing > 0 else None

        # kernel for dilation
        if base_radius > 0:
            kernel_size = base_radius * 2 + 1
            dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
        else:
            dilate_kernel = None

        for value in unique_values:
            original_mask = (mask == value).astype(np.uint8)
            binary_mask = original_mask.copy()

            if gap_closing > 0:
                binary_mask = cv2.dilate(binary_mask, kernel, iterations=gap_closing)

            mask_for_label = binary_mask
            if base_radius > 0:
                mask_for_label = cv2.dilate(binary_mask, dilate_kernel, iterations=1)

            labeled_mask, _ = label(mask_for_label, structure=structure)
            
            # Find bounding boxes for each label
            slices = find_objects(labeled_mask)

            for i, sl in enumerate(slices):
                if sl is None: continue
                
                y_slice, x_slice = sl
                y, h = y_slice.start, y_slice.stop - y_slice.start
                x, w = x_slice.start, x_slice.stop - x_slice.start
                
                if min_component_area > 0:
                    # Restrict evaluation to the current bounding box slice
                    label_inside_bbox = (labeled_mask[sl] == (i + 1))
                    mask_inside_bbox = original_mask[sl] == 1
                    real_pixels = label_inside_bbox & mask_inside_bbox
                    area = int(np.count_nonzero(real_pixels))
                    if area < min_component_area:
                        continue
                        
                boxes.append([x, y, x + w, y + h])
                
    else:
        import torch
        from torchvision.ops import masks_to_boxes
        # Original behavior: One box per unique value (union of all regions)
        masks_list = []
        for value in unique_values:
            binary_mask = (mask == value).astype(bool)
            masks_list.append(binary_mask)
        
        masks_tensor = torch.tensor(np.stack(masks_list), dtype=torch.bool)
        boxes_tensor = masks_to_boxes(masks_tensor)
        boxes = boxes_tensor.numpy().astype(int).tolist()
    
    return boxes


def mask_to_list(masks) -> List:
    if masks is None:
        return []
    array = np.asarray(masks)
    if array.ndim == 2:
        return [array]
    if array.ndim == 3:
        return [array[i] for i in range(array.shape[0])]
    if array.ndim == 4:
        return [array[i, 0] if array.shape[1] == 1 else array[i] for i in range(array.shape[0])]
    return []


def filter_mask_by_indices(mask, indices):
    """Keep only instance ids that correspond to the filtered indices."""
    array = np.asarray(mask)
    if array.ndim != 2 or not indices:
        return None

    new_mask = np.zeros_like(array)
    next_id = 1
    for idx in indices:
        old_id = idx + 1  # instance ids start at 1 in our mask canvases
        new_mask[array == old_id] = next_id
        next_id += 1

    return new_mask if next_id > 1 else None