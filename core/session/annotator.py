from __future__ import annotations

import os
import logging
import numpy as np
from PIL import Image, ImageOps
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import List, Tuple, Optional, Dict

from core.state import AppState, SessionDisplayState
from core.controllers import AnnotationController
from core.io.data_loader import load_image_and_mask_cached, find_image_mask_path
from core.io.export import (
    export_annotations_to_yolo,
    export_annotations_to_coco,
    export_annotations_to_voc,
    export_mask_from_polygons,
)
from core.io.utils import image_output_group, resolve_dataset_export_dir
from core.services.canvas_bounds import scale_boxes_to_display, scale_boxes_to_image
from core.services.mask import build_label_color_map
from core.trainer.readiness import dataset_lifecycle_lock as _dataset_lifecycle_lock

logger = logging.getLogger(__name__)


class AnnotationSession:
    """
    Reusable session-layer that owns dataset navigation, image/mask loading,
    annotation persistence, and export. UI layers should delegate to this.
    """

    def __init__(self, state: AppState, controller: AnnotationController):
        self.state = state
        self.controller = controller
        self.display_state = SessionDisplayState()

        self._prefetch_lock = threading.Lock()
        self._prefetch_executor = ThreadPoolExecutor(max_workers=1)
        self._prefetch_cache = {}
        self._prefetch_cache_max = 2
        self._prefetch_generation = 0

    # Dataset navigation -------------------------------------------------

    def set_dataset(self, dataset_path: str, images: List[str], class_labels: List[str]):
        with self._prefetch_lock:
            self._prefetch_generation += 1
            self._prefetch_cache.clear()
        self.state.reset(dataset_path, images, class_labels)
        if self.state.images and len(self.state.images) > 1:
            self._schedule_prefetch(self.state.images[1])


    def current_fname(self) -> Optional[str]:
        if not self.state.images or not (0 <= self.state.current_index < len(self.state.images)):
            return None
        return self.state.images[self.state.current_index]

    def change_index(self, delta: int):
        if not self.state.images:
            return
        new_idx = max(0, min(len(self.state.images), self.state.current_index + delta))
        self.state.current_index = new_idx
        next_idx = self.state.current_index + 1
        if 0 <= next_idx < len(self.state.images):
            self._schedule_prefetch(self.state.images[next_idx])


    # Image / mask loading -----------------------------------------------

    def _resolve_mask_path(self, fname: str) -> str:
        return find_image_mask_path(fname, self.state.dataset_path) or ""

    def _load_image_and_mask(self, fname: str) -> Tuple[Optional[Image.Image], Optional[Image.Image]]:
        img_path = os.path.join(self.state.dataset_path, fname)
        mask_path = self._resolve_mask_path(fname)
        return load_image_and_mask_cached(img_path, mask_path)

    def load_current_image_and_mask(self) -> Tuple[Optional[Image.Image], Optional[Image.Image]]:
        fname = self.current_fname()
        if not fname:
            return None, None
        prefetched = self._get_prefetched(fname)
        if prefetched is not None:
            return prefetched
        image, mask = self._load_image_and_mask(fname)
        return image, mask
    
    def _prefetch_key(self, fname: str) -> str:
        return fname.replace("\\", "/")

    def _prefetch_image_and_mask(
        self, fname: str, generation: int, dataset_path: str
    ):
        key = self._prefetch_key(fname)
        with self._prefetch_lock:
            if generation != self._prefetch_generation or key in self._prefetch_cache:
                return

        img_path = os.path.join(dataset_path, fname)
        mask_path = find_image_mask_path(fname, dataset_path) or ""
        image, mask = load_image_and_mask_cached(img_path, mask_path)
        with self._prefetch_lock:
            if generation != self._prefetch_generation:
                return
            self._prefetch_cache[key] = (image, mask)
            while len(self._prefetch_cache) > self._prefetch_cache_max:
                self._prefetch_cache.pop(next(iter(self._prefetch_cache)))

    def _schedule_prefetch(self, fname: str):
        if not fname:
            return
        with self._prefetch_lock:
            generation = self._prefetch_generation
            dataset_path = str(self.state.dataset_path)
        self._prefetch_executor.submit(
            self._prefetch_image_and_mask, fname, generation, dataset_path
        )

    def _get_prefetched(self, fname: str):
        key = self._prefetch_key(fname)
        with self._prefetch_lock:
            return self._prefetch_cache.pop(key, None)

    def set_display_geometry(
        self,
        canvas_image_bbox: Tuple[int, int, int, int],
        scale_factor: float,
        display_w: int,
        display_h: int,
    ):
        self.display_state.set_display_geometry(
            canvas_image_bbox,
            scale_factor,
            display_w,
            display_h,
        )

    def prepare_mask_overlay(self):
        color_map = build_label_color_map(self.state.class_labels, alpha=110)
        return self.display_state.prepare_mask_overlay(color_map)

    # Annotation IO ------------------------------------------------------

    def sync_editor_to_state(self, disp_boxes: List[List[int]], labels: List[str]):
        bbox = self.display_state.canvas_image_bbox
        if not bbox:
            return
        ix, iy = bbox[0], bbox[1]
        orig = scale_boxes_to_image(disp_boxes, (ix, iy), self.display_state.scale_factor)

        self.controller.set_boxes_for_current(orig, labels)

    def apply_boxes_from_state(self) -> Tuple[List[List[int]], List[str]]:
        boxes, labels = self.controller.get_boxes_for_current()
        bbox = self.display_state.canvas_image_bbox
        if not bbox:
            return [], []
        ix, iy = bbox[0], bbox[1]
        scaled = scale_boxes_to_display(boxes, (ix, iy), self.display_state.scale_factor)
        return scaled, labels

    # Export helpers -----------------------------------------------------

    def non_empty_annotations(self) -> Dict[str, object]:
        return self.controller.non_empty_annotations()

    def _sync_trainer_output(self, rel_paths: List[str], class_labels: List[str]) -> None:
        from core.trainer.readiness import synchronize_produced_app_output

        for rel_path in dict.fromkeys(rel_paths):
            try:
                synchronize_produced_app_output(
                    self.state.dataset_path,
                    rel_path,
                    class_labels,
                )
            except Exception as exc:
                logger.warning(
                    "Trainer lifecycle sync was skipped for '%s': %s",
                    rel_path,
                    getattr(exc, "code", type(exc).__name__),
                )

    def _annotation_rel_paths(self, annotations: Dict[str, object]) -> List[str]:
        root = os.path.normcase(os.path.realpath(str(self.state.dataset_path)))
        paths: List[str] = []
        for image_path in annotations:
            candidate = os.path.normcase(os.path.realpath(str(image_path)))
            try:
                if os.path.commonpath((root, candidate)) != root:
                    continue
            except ValueError:
                continue
            paths.append(os.path.relpath(candidate, root).replace("\\", "/"))
        return paths

    def auto_save_yolo(self):
        data = self.non_empty_annotations()
        if not data or not self.state.images:
            return False

        fname = self.current_fname() or self.state.images[0]
        output_dir = resolve_dataset_export_dir(
            self.state.dataset_path,
            fname,
            "output",
            use_split_dirs=True,
        )
        img_path = os.path.join(self.state.dataset_path, fname)
        s = Image.open(img_path)
        s = ImageOps.exif_transpose(s)
        class_labels = list(self.state.class_labels)
        with _dataset_lifecycle_lock(self.state.dataset_path):
            saved = export_annotations_to_yolo(
                data,
                output_dir,
                s.width,
                s.height,
                class_labels,
                dataset_root=self.state.dataset_path,
            )
            if saved:
                self._sync_trainer_output(self._annotation_rel_paths(data), class_labels)
        return saved

    def auto_save_coco(self):
        data = self.non_empty_annotations()
        if not data or not self.state.images:
            return False

        relative_path = self.current_fname() or self.state.images[0]

        split_prefix = image_output_group(relative_path)

        if split_prefix:
            image_files = [
                image_file
                for image_file in self.state.images
                if image_output_group(image_file) == split_prefix
            ]

            filtered_data = {}
            dataset_root = os.path.normpath(str(self.state.dataset_path))
            for image_path, entry in data.items():
                try:
                    rel = os.path.relpath(str(image_path), dataset_root).replace("\\", "/")
                except Exception:
                    rel = str(image_path).replace("\\", "/")
                if image_output_group(rel) == split_prefix:
                    filtered_data[image_path] = entry
        else:
            image_files = self.state.images
            filtered_data = data

        output_root = resolve_dataset_export_dir(
            self.state.dataset_path,
            relative_path,
            "output",
            use_split_dirs=True,
        )
        output_dir = os.path.join(output_root, "bbox", "coco")
        class_labels = list(self.state.class_labels)
        with _dataset_lifecycle_lock(self.state.dataset_path):
            saved = export_annotations_to_coco(
                filtered_data,
                output_dir,
                class_labels,
                image_files,
                self.state.dataset_path,
                include_segmentation=False,
            )
            if saved:
                self._sync_trainer_output(list(image_files), class_labels)
        return saved
    
    def auto_save_voc(self):
        data = self.non_empty_annotations()
        if not data or not self.state.images:
            return False

        relative_path = self.current_fname() or self.state.images[0]
        output_root = resolve_dataset_export_dir(
            self.state.dataset_path,
            relative_path,
            "output",
            use_split_dirs=True,
        )
        output_dir = os.path.join(output_root, "bbox", "voc")
        class_labels = list(self.state.class_labels)
        with _dataset_lifecycle_lock(self.state.dataset_path):
            saved = export_annotations_to_voc(
                data,
                output_dir,
                class_labels,
                self.state.dataset_path,
            )
            if saved:
                self._sync_trainer_output(self._annotation_rel_paths(data), class_labels)
        return saved
    
    def export_mask_as_binary(self) -> bool:
        """
        Export current polygons as a binary mask (0=background, 255=foreground).
        Suitable for single-class segmentation.
        """
        return self._export_polygons_as_mask("binary")

    def export_mask_as_multiclass(self) -> bool:
        """
        Export current polygons as a multi-class mask.
        0=background, 1,2,3...=class IDs based on polygon labels.
        """
        return self._export_polygons_as_mask("multiclass")

    def export_mask_as_instance(self) -> bool:
        """
        Export current polygons as an instance mask.
        0=background, each polygon gets a unique ID (1, 2, 3...).
        """
        return self._export_polygons_as_mask("instance")

    def export_mask_as_instance_rgb(self) -> bool:
        """
        Export current polygons as an RGB instance mask.
        Each polygon gets a unique color.
        """
        return self._export_polygons_as_mask("instance_rgb")

    def _export_polygons_as_mask(self, mask_type: str) -> bool:
        """
        Internal method to export polygons as a mask of given type.
        """
        if not self.state.images:
            return False

        fname = self.current_fname() or self.state.images[0]
        img_path = os.path.join(self.state.dataset_path, fname)
        
        try:
            pil_img = Image.open(img_path)
            pil_img = ImageOps.exif_transpose(pil_img)
            img_width, img_height = pil_img.size
        except Exception:
            return False

        current_path = self.state.current_image_path()
        if not current_path:
            return False
        entry = self.state.get_entry(current_path)
        
        from core.services.annotations import sync_polygons_with_labels
        polygons, polygon_labels = sync_polygons_with_labels(entry)
        
        if not polygons:
            return False

        base_output = resolve_dataset_export_dir(
            self.state.dataset_path,
            fname,
            "output",
            use_split_dirs=True,
        )
        
        mask_subdir = {
            "binary": "binary_mask",
            "multiclass": "multiclass_mask",
            "instance": "instance_mask",
            "instance_rgb": "instance_rgb_mask",
        }.get(mask_type, "mask")
        
        mask_dir = os.path.join(base_output, "mask", mask_subdir)
        base_name = os.path.splitext(os.path.basename(fname))[0]
        mask_path = os.path.join(mask_dir, f"{base_name}.png")

        class_labels = list(self.state.class_labels)
        with _dataset_lifecycle_lock(self.state.dataset_path):
            saved = export_mask_from_polygons(
                polygons=polygons,
                polygon_labels=polygon_labels,
                class_labels=class_labels,
                image_width=img_width,
                image_height=img_height,
                output_path=mask_path,
                mask_type=mask_type,
            )
            if saved:
                self._sync_trainer_output([fname], class_labels)
        return saved
