"""
Unified export utilities for handling both box and polygon annotations.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import os
import json
import numpy as np
from datetime import datetime

from core.state.app import ImageAnnotation
from core.services.polygon import normalize_polygon
from core.io.utils import (
    polygons_to_binary_mask, 
    polygons_to_multiclass_mask,
    polygons_to_instance_mask, 
    polygons_to_instance_rgb,
    polygon_to_bbox,
)


def extract_annotation_data(entry) -> Tuple[List[List[int]], List[str], List[List[Tuple[int, int]]], List[str]]:
    """
    Extract both boxes and polygons from an annotation entry.
    
    Args:
        entry: ImageAnnotation object or dict
        
    Returns:
        Tuple of (boxes, box_labels, polygons, polygon_labels)
    """
    if ImageAnnotation and isinstance(entry, ImageAnnotation):
        return (
            entry.boxes or [],
            entry.labels or [],
            entry.polygons or [],
            entry.polygon_labels or []
        )
    elif isinstance(entry, dict):
        return (
            entry.get("boxes", []),
            entry.get("labels", []),
            entry.get("polygons", []),
            entry.get("polygon_labels", [])
        )
    return [], [], [], []


def has_boxes(entry) -> bool:
    """Check if entry has any box annotations."""
    boxes, _, _, _ = extract_annotation_data(entry)
    return len(boxes) > 0


def has_polygons(entry) -> bool:
    """Check if entry has any polygon annotations."""
    _, _, polygons, _ = extract_annotation_data(entry)
    return len(polygons) > 0


def export_annotations_to_yolo(annotations: Dict, output_dir: str, image_width: int, 
                              image_height: int, class_labels: List[str],
                              dataset_root: str = None, include_segmentation: bool = True) -> bool:
    """
    Export annotations to YOLO format.
    
    YOLO Bounding Box format: class_id x_center y_center width height (normalized 0-1)
    YOLO Segmentation format: class_id x1 y1 x2 y2 ... xn yn (normalized 0-1)
    
    When both boxes and polygons exist:
    - Boxes are saved to 'labels/' folder (detection dataset)
    - Polygons are saved to 'labels_seg/' folder (segmentation dataset)
    
    Args:
        annotations (dict): Dictionary of annotations
        output_dir (str): Directory to save YOLO files (default/fallback)
        image_width (int): Width of images (for normalization)
        image_height (int): Height of images
        class_labels (list): List of class labels
        dataset_root (str): Optional. If provided, enables split-aware saving (e.g. train/labels)
        include_segmentation (bool): If True and polygons exist, export segmentation to separate folder
        
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        output_root = output_dir
        os.makedirs(output_root, exist_ok=True)
        
        written_dirs = set()

        for image_path, data in annotations.items():
            boxes, labels, polygons, polygon_labels = extract_annotation_data(data)
            
            base_output = output_root
            dataset_root_str = str(dataset_root) if dataset_root else None
            if dataset_root_str and image_path.startswith(dataset_root_str):
                rel_path = os.path.relpath(image_path, dataset_root_str)
                parts = rel_path.replace("\\", "/").split("/")
                
                # Check if it matches split structure: split_name/images/file.ext
                if len(parts) > 1 and parts[-2] == "images":
                    split_dir = os.path.dirname(os.path.dirname(rel_path))  # e.g. "train"
                    base_output = os.path.join(dataset_root_str, split_dir, "output")
                else:
                    base_output = os.path.join(dataset_root_str, "output")
            
            image_name = os.path.basename(image_path)
            base_name = os.path.splitext(image_name)[0]
            txt_filename = f"{base_name}.txt"
            
            # Export bounding boxes to 'labels/' folder if they exist
            if boxes and labels and len(boxes) > 0 and len(boxes) == len(labels):
                bbox_dir = os.path.join(base_output, "bbox", "yolo")
                bbox_path = os.path.join(bbox_dir, txt_filename)
                
                lines_to_write = []
                for box, label in zip(boxes, labels):
                    if not label or label not in class_labels:
                        continue
                    
                    class_id = class_labels.index(label)
                    
                    # Convert from [x1, y1, x2, y2] to YOLO bbox format
                    x1, y1, x2, y2 = box
                    
                    # Calculate center and dimensions
                    x_center = (x1 + x2) / 2.0
                    y_center = (y1 + y2) / 2.0
                    width = x2 - x1
                    height = y2 - y1
                    
                    # Normalize to 0-1 range
                    x_center_norm = x_center / image_width
                    y_center_norm = y_center / image_height
                    width_norm = width / image_width
                    height_norm = height / image_height
                    
                    # Write YOLO bbox format line
                    lines_to_write.append(f"{class_id} {x_center_norm:.6f} {y_center_norm:.6f} {width_norm:.6f} {height_norm:.6f}\n")

                if lines_to_write:
                    os.makedirs(bbox_dir, exist_ok=True)
                    written_dirs.add(bbox_dir)
                    with open(bbox_path, 'w') as f:
                        f.writelines(lines_to_write)

            # Export segmentation polygons to 'labels_seg/' folder if they exist
            if include_segmentation and polygons and polygon_labels and len(polygons) > 0 and len(polygons) == len(polygon_labels):
                seg_dir = os.path.join(base_output, "mask", "yolo")
                seg_path = os.path.join(seg_dir, txt_filename)
                
                lines_to_write = []
                for polygon, label in zip(polygons, polygon_labels):
                    if not label or label not in class_labels:
                        continue
                    
                    class_id = class_labels.index(label)
                    
                    # YOLO segmentation format: class_id x1 y1 x2 y2 x3 y3 ...
                    normalized_coords = normalize_polygon(polygon, image_width, image_height)
                    coords_str = " ".join([f"{coord:.6f}" for coord in normalized_coords])
                    lines_to_write.append(f"{class_id} {coords_str}\n")
                
                if lines_to_write:
                    os.makedirs(seg_dir, exist_ok=True)
                    written_dirs.add(seg_dir)
                    with open(seg_path, 'w') as f:
                        f.writelines(lines_to_write)
        
        # Create class names file in all used directories
        for d in written_dirs:
            classes_path = os.path.join(d, "classes.txt")
            with open(classes_path, 'w') as f:
                for label in class_labels:
                    f.write(f"{label}\n")
        
        return True
    except Exception as e:
        print(f"Error exporting to YOLO format: {e}")
        return False


def export_annotations_to_coco(annotations: Dict, output_dir: str, class_labels: List[str], 
                              image_files: List[str], dataset_path: str, include_segmentation: bool = True) -> bool:
    """
    Export annotations to COCO format.
    
    Args:
        annotations (dict): Dictionary of annotations
        output_dir (str): Directory to save COCO file
        class_labels (list): List of class labels
        image_files (list): List of image filenames
        dataset_path (str): Path to the dataset
        include_segmentation (bool): If True, include polygon segmentation data

    Returns:
        bool: True if successful, False otherwise
    """
    try:
        os.makedirs(output_dir, exist_ok=True)

        norm_annotations = {
            os.path.normpath(str(path)): entry
            for path, entry in annotations.items()
        }
        
        # Initialize COCO format structure
        coco_data = {
            "info": {
                "description": "Annotations generated from segmentation masks",
                "version": "1.0",
                "year": datetime.now().year,
                "contributor": "Image Annotation App",
                "date_created": datetime.now().isoformat()
            },
            "licenses": [
                {
                    "id": 1,
                    "name": "Unknown",
                    "url": ""
                }
            ],
            "images": [],
            "annotations": [],
            "categories": []
        }
        
        for i, label in enumerate(class_labels):
            coco_data["categories"].append({
                "id": i + 1,
                "name": label,
                "supercategory": "object"
            })
        
        annotation_id = 1
        for image_id, image_file in enumerate(image_files, 1):
            # image_file is relative path like "train/images/img.jpg" or "images/img.jpg"
            image_path = os.path.join(dataset_path, image_file)
            
            if not os.path.exists(image_path): continue

            from PIL import Image
            with Image.open(image_path) as img:
                width, height = img.size
            
            coco_data["images"].append({
                "id": image_id,
                "file_name": image_file,
                "width": width,
                "height": height,
                "license": 1,
                "date_captured": ""
            })
            
            image_path_norm = os.path.normpath(image_path)
            data = norm_annotations.get(image_path_norm)
            if data is not None:
                boxes, labels, polygons, polygon_labels = extract_annotation_data(data)
                
                # Process polygon annotations if available and segmentation is enabled
                if include_segmentation and polygons:
                    for polygon, label in zip(polygons, polygon_labels):
                        if not label or label not in class_labels:
                            continue
                        
                        category_id = class_labels.index(label) + 1
                        
                        # Get bounding box from polygon
                        bbox = polygon_to_bbox(polygon)
                        x1, y1, x2, y2 = bbox
                        bbox_width = x2 - x1
                        bbox_height = y2 - y1
                        area = bbox_width * bbox_height
                        
                        # Flatten polygon to COCO segmentation format [[x1, y1, x2, y2, ...]]
                        flat_polygon = []
                        for x, y in polygon:
                            flat_polygon.extend([float(x), float(y)])
                        
                        coco_data["annotations"].append({
                            "id": annotation_id,
                            "image_id": image_id,
                            "category_id": category_id,
                            "bbox": [x1, y1, bbox_width, bbox_height],
                            "area": area,
                            "iscrowd": 0,
                            "segmentation": [flat_polygon]
                        })
                        
                        annotation_id += 1
                
                # Process box annotations
                if boxes:
                    for box, label in zip(boxes, labels):
                        if not label or label not in class_labels:
                            continue
                        
                        category_id = class_labels.index(label) + 1
                        
                        # Convert from [x1, y1, x2, y2] to COCO format [x, y, width, height]
                        x1, y1, x2, y2 = box
                        bbox_width = x2 - x1
                        bbox_height = y2 - y1
                        area = bbox_width * bbox_height
                        
                        coco_data["annotations"].append({
                            "id": annotation_id,
                            "image_id": image_id,
                            "category_id": category_id,
                            "bbox": [x1, y1, bbox_width, bbox_height],
                            "area": area,
                            "iscrowd": 0,
                            "segmentation": []
                        })
                        
                        annotation_id += 1
        
        coco_path = os.path.join(output_dir, "annotations.json")
        with open(coco_path, 'w') as f:
            json.dump(coco_data, f, indent=4)
        
        return True
    except Exception as e:
        print(f"Error exporting to COCO format: {e}")
        return False


def export_annotations_to_voc(annotations: Dict, output_dir: str, class_labels: List[str],
                              dataset_path: str, include_segmentation: bool = True) -> bool:
    """
    Export annotations to Pascal VOC format.
    
    - Bounding boxes are saved to XML files in Annotations/ folder
    - Segmentation masks (from polygons) are saved as PNG images in SegmentationClass/ folder
    - The <segmented> tag indicates whether a mask exists
    
    Args:
        annotations (dict): Dictionary of annotations
        output_dir (str): Directory to save VOC XML files (default/fallback)
        class_labels (list): List of class labels
        dataset_path (str): Path to the dataset (enables split-aware saving)
        include_segmentation (bool): If True, export polygon masks as images
        
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        import xml.etree.ElementTree as ET
        from xml.dom import minidom
        import cv2
        
        os.makedirs(output_dir, exist_ok=True)
        output_root = os.path.dirname(os.path.dirname(output_dir))
        
        for image_path, data in annotations.items():
            base_output = output_root
            dataset_path_str = str(dataset_path) if dataset_path else None
            if dataset_path_str and image_path.startswith(dataset_path_str):
                rel_path = os.path.relpath(image_path, dataset_path_str)
                parts = rel_path.replace("\\", "/").split("/")
                
                if len(parts) > 1 and parts[-2] == "images":
                    split_dir = os.path.dirname(os.path.dirname(rel_path))
                    base_output = os.path.join(dataset_path_str, split_dir, "output")
                else:
                    base_output = os.path.join(dataset_path_str, "output")

            xml_target_dir = os.path.join(base_output, "bbox", "voc")
            seg_target_dir = os.path.join(base_output, "mask", "voc", "SegmentationClass")
            
            os.makedirs(xml_target_dir, exist_ok=True)

            if not os.path.exists(image_path):
                continue
            
            from PIL import Image
            with Image.open(image_path) as img:
                img_width, img_height = img.size
                img_depth = 3 if img.mode == 'RGB' else 1
            
            root = ET.Element('annotation')
            
            if dataset_path_str and image_path.startswith(dataset_path_str):
                rel_path = os.path.relpath(image_path, dataset_path_str)
                folder_name = os.path.dirname(rel_path).split(os.sep)[0] if os.sep in os.path.dirname(rel_path) else "images"
            else:
                folder_name = os.path.basename(os.path.dirname(image_path))
            ET.SubElement(root, 'folder').text = folder_name
            
            filename = os.path.basename(image_path)
            base_name = os.path.splitext(filename)[0]
            ET.SubElement(root, 'filename').text = filename
            
            ET.SubElement(root, 'path').text = image_path
            
            source = ET.SubElement(root, 'source')
            ET.SubElement(source, 'database').text = 'Unknown'
            
            size = ET.SubElement(root, 'size')
            ET.SubElement(size, 'width').text = str(img_width)
            ET.SubElement(size, 'height').text = str(img_height)
            ET.SubElement(size, 'depth').text = str(img_depth)
            
            boxes, labels, polygons, polygon_labels = extract_annotation_data(data)

            has_segmentation = include_segmentation and polygons and len(polygons) > 0
            has_boxes = boxes and len(boxes) > 0
            
            ET.SubElement(root, 'segmented').text = '1' if has_segmentation else '0'
            
            if has_boxes:
                xml_boxes = boxes
                xml_labels = labels
            elif has_segmentation:
                from core.io.export import polygon_to_bbox
                xml_boxes = [polygon_to_bbox(p) for p in polygons]
                xml_labels = polygon_labels
            else:
                xml_boxes = []
                xml_labels = []
            
            for box, label in zip(xml_boxes, xml_labels):
                if not label or label not in class_labels:
                    continue
                
                obj = ET.SubElement(root, 'object')
                ET.SubElement(obj, 'name').text = label
                ET.SubElement(obj, 'pose').text = 'Unspecified'
                ET.SubElement(obj, 'truncated').text = '0'
                ET.SubElement(obj, 'difficult').text = '0'
                
                bndbox = ET.SubElement(obj, 'bndbox')
                ET.SubElement(bndbox, 'xmin').text = str(box[0])
                ET.SubElement(bndbox, 'ymin').text = str(box[1])
                ET.SubElement(bndbox, 'xmax').text = str(box[2])
                ET.SubElement(bndbox, 'ymax').text = str(box[3])
            
            if has_segmentation:
                import cv2
                
                os.makedirs(seg_target_dir, exist_ok=True)
                
                mask = np.zeros((img_height, img_width), dtype=np.uint8)
                
                for polygon, label in zip(polygons, polygon_labels):
                    if not label or label not in class_labels:
                        continue
                    
                    class_idx = class_labels.index(label) + 1
                    pts = np.array(polygon, dtype=np.int32).reshape((-1, 1, 2))
                    cv2.fillPoly(mask, [pts], class_idx)
                
                mask_pil = Image.fromarray(mask, mode='P')
                palette = [0, 0, 0]
                colors = [
                    (128, 0, 0), (0, 128, 0), (128, 128, 0), (0, 0, 128),
                    (128, 0, 128), (0, 128, 128), (128, 128, 128), (64, 0, 0),
                ]
                for i in range(len(class_labels)):
                    color = colors[i % len(colors)]
                    palette.extend(color)
                palette.extend([0] * (256 * 3 - len(palette)))
                mask_pil.putpalette(palette)
                
                mask_path = os.path.join(seg_target_dir, f"{base_name}.png")
                mask_pil.save(mask_path)
            
            xml_str = ET.tostring(root, encoding='unicode')
            dom = minidom.parseString(xml_str)
            pretty_xml = dom.toprettyxml(indent='  ')
            
            pretty_xml = '\n'.join([line for line in pretty_xml.split('\n') if line.strip()])
            
            xml_path = os.path.join(xml_target_dir, f"{base_name}.xml")
            
            with open(xml_path, 'w', encoding='utf-8') as f:
                f.write(pretty_xml)
        
        return True
    except Exception as e:
        print(f"Error exporting to Pascal VOC format: {e}")
        import traceback
        traceback.print_exc()
        return False


def export_mask_from_polygons(
    polygons: List[List[Tuple[int, int]]],
    polygon_labels: List[str],
    class_labels: List[str],
    image_width: int,
    image_height: int,
    output_path: str,
    mask_type: str = "multiclass"
) -> bool:
    """
    Export a mask image from polygons.
    
    Args:
        polygons: List of polygons
        polygon_labels: Labels for each polygon
        class_labels: Master list of class names
        image_width: Width of output mask
        image_height: Height of output mask
        output_path: Path to save the mask PNG
        mask_type: One of "binary", "multiclass", "instance", "instance_rgb"
        
    Returns:
        bool: True if successful
    """
    from PIL import Image
    
    try:
        if mask_type == "binary":
            mask_array = polygons_to_binary_mask(polygons, image_width, image_height, output_value=255)
            mode = "L"
        elif mask_type == "multiclass":
            mask_array = polygons_to_multiclass_mask(
                polygons, polygon_labels, class_labels, image_width, image_height
            )
            mode = "I;16" if mask_array.dtype == np.uint16 else "L"
        elif mask_type == "instance":
            mask_array = polygons_to_instance_mask(polygons, image_width, image_height)
            mode = "I;16"
        elif mask_type == "instance_rgb":
            mask_array = polygons_to_instance_rgb(polygons, image_width, image_height)
            mode = "RGB"
        else:
            raise ValueError(f"Unknown mask_type: {mask_type}")
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        Image.fromarray(mask_array, mode=mode).save(output_path)
        return True
        
    except Exception as e:
        print(f"Error exporting mask: {e}")
        return False