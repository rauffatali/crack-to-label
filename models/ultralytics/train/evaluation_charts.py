"""Serialize bounded statistics calculated by the pinned validator."""

from contextlib import contextmanager
import math

import numpy as np

from core.trainer import training_run as domain

CURVE_NAMES = ("precision_recall", "f1_confidence", "precision_confidence", "recall_confidence")
MAX_MATRIX_CLASSES = 64
MAX_CURVE_POINTS = 101


@contextmanager
def structured_validation(model, *, ranking=None, max_det=None, inference_profile=None):
    """Enable statistics computed only in the plot branch without rendering files."""
    from ultralytics.utils import metrics
    from core.trainer.evaluation import OPERATIONAL_INFERENCE_PROFILE
    operational = inference_profile == OPERATIONAL_INFERENCE_PROFILE
    if inference_profile is not None and not operational:
        domain._fail("provider_preflight_failed")

    if operational:
        import cv2
        from ultralytics.data.dataset import YOLODataset
        from ultralytics.utils.patches import imread

        class OperationalDataset(YOLODataset):
            """Resize with the predictor's rounding, then use square LetterBox.

            Inputs are sealed RGB/gray PNG. No cached image or alternate source
            is admitted. Preserve the native validator's label transforms.
            """
            def load_image(self, i, rect_mode=True):
                if not rect_mode or self.rect or self.augment:
                    domain._fail("provider_preflight_failed")
                image = imread(self.im_files[i], flags=self.cv2_flag)
                if image is None:
                    domain._fail("provider_output_invalid")
                h, w = image.shape[:2]
                ratio = self.imgsz / max(h,w)
                width, height = round(w*ratio), round(h*ratio)
                if min(width,height)<1:
                    domain._fail("provider_preflight_failed")
                if (width,height)!=(w,h):
                    image=cv2.resize(image,(width,height),interpolation=cv2.INTER_LINEAR)
                if image.ndim==2:
                    image=image[...,None]
                return image,(h,w),image.shape[:2]

    class StructuredValidator(model._smart_load("validator")):
        def build_dataset(self, img_path, mode="val", batch=None):
            if not operational:
                return super().build_dataset(img_path,mode=mode,batch=batch)
            if mode!="val" or self.args.rect or self.args.single_cls or self.args.classes is not None:
                domain._fail("provider_preflight_failed")
            return OperationalDataset(img_path=img_path,imgsz=self.args.imgsz,batch_size=batch,
                augment=False,hyp=self.args,rect=False,cache=None,single_cls=False,
                stride=self.stride,pad=0.0,prefix="operational val: ",task=self.args.task,
                classes=None,data=self.data,fraction=1.0)

        def preprocess(self,batch):
            batch=super().preprocess(batch)
            if operational and (self.args.rect or tuple(batch["img"].shape[-2:])!=(self.args.imgsz,self.args.imgsz)):
                domain._fail("provider_output_invalid")
            return batch

        def postprocess(self,preds):
            if not operational:
                return super().postprocess(preds)
            # Pinned Ultralytics predictor uses one winning class per box.
            # Keep validation's metric/mask representation but match its NMS.
            from ultralytics.utils import nms,ops
            segmentation=model.task=="segment"
            if segmentation:
                proto=preds[0][-1] if isinstance(preds[0],tuple) else preds[-1]
                preds=preds[0]
            detections=nms.non_max_suppression(preds,self.args.conf,self.args.iou,
                nc=self.nc if segmentation else 0,multi_label=False,agnostic=False,
                max_det=self.args.max_det,end2end=self.end2end,rotated=False)
            result=[{"bboxes":x[:,:4],"conf":x[:,4],"cls":x[:,5],"extra":x[:,6:]} for x in detections]
            if segmentation:
                import torch
                imgsz=[4*x for x in proto.shape[2:]]
                for i,pred in enumerate(result):
                    coefficient=pred.pop("extra")
                    pred["masks"]=(self.process(proto[i],coefficient,pred["bboxes"],shape=imgsz)
                        if coefficient.shape[0] else torch.zeros(
                            (0,*(imgsz if self.process is ops.process_mask_native else proto.shape[2:])),
                            dtype=torch.uint8,device=pred["bboxes"].device))
            return result

        def update_metrics(self, preds, batch):
            if ranking is None:
                return super().update_metrics(preds, batch)
            from pathlib import Path
            from .rank_evidence import encode_image

            stats = self.metrics.stats
            start = len(stats["tp"])
            super().update_metrics(preds, batch)
            if len(stats["tp"]) != start + len(batch["im_file"]):
                domain._fail("provider_output_invalid")
            for i, path in enumerate(batch["im_file"], start):
                ranking.append(encode_image(Path(path).stem, stats["conf"][i], stats["pred_cls"][i],
                                            stats["tp"][i], stats["tp_m"][i] if model.task == "segment" else None,
                                            stats["target_cls"][i], classes=self.nc, max_det=max_det))

        def plot_val_samples(self, *args, **kwargs):
            pass

        def plot_predictions(self, *args, **kwargs):
            pass

    original_pr, original_mc = metrics.plot_pr_curve, metrics.plot_mc_curve
    original_matrix = metrics.ConfusionMatrix.plot

    def omit_image(*args, **kwargs):
        return None

    metrics.plot_pr_curve = metrics.plot_mc_curve = metrics.ConfusionMatrix.plot = omit_image
    try:
        yield StructuredValidator
    finally:
        metrics.plot_pr_curve, metrics.plot_mc_curve = original_pr, original_mc
        metrics.ConfusionMatrix.plot = original_matrix


def collect_charts(metrics, *, segmentation):
    curves = {}
    groups = {"box": metrics.box}
    if segmentation:
        groups["mask"] = metrics.seg
    for name, group in groups.items():
        if not len(group.ap_class_index):
            continue
        for kind, (axis, values, _, _) in zip(CURVE_NAMES, group.curves_results, strict=True):
            if values.ndim != 2 or not values.size or values.shape[1] != len(axis):
                domain._fail("provider_output_invalid")
            sampled = np.linspace(0, len(axis) - 1, num=min(len(axis), MAX_CURVE_POINTS), dtype=int)
            average = values.mean(axis=0)
            curves[f"{name}_{kind}"] = [[float(round(axis[index], 8)), float(round(average[index], 8))]
                                       for index in sampled]
    matrix = metrics.confusion_matrix.matrix
    confusion = matrix.astype(np.int64).tolist() if matrix.shape[0] <= MAX_MATRIX_CLASSES + 1 else None
    return {"schema_version": 1, "curves": curves, "confusion_counts": confusion}


def validate_charts(charts, *, segmentation, population, max_detections):
    domain._fields(charts, ("schema_version", "curves", "confusion_counts"))
    domain._integer(charts["schema_version"], 1, 1)
    target_groups = ("box", "mask") if segmentation else ("box",)
    expected = {f"{group}_{kind}" for group in target_groups for kind in CURVE_NAMES}
    if not sum(population.evaluated_counts):
        expected.clear()
    curves = charts["curves"]
    domain._fields(curves, tuple(expected))
    for points in curves.values():
        if type(points) is not list or not 2 <= len(points) <= MAX_CURVE_POINTS:
            domain._fail("provider_output_invalid")
        previous = -1
        for point in points:
            if (type(point) is not list or len(point) != 2 or any(
                    type(item) not in (int, float) or not 0 <= item <= 1 or not math.isfinite(item)
                    for item in point) or point[0] <= previous):
                domain._fail("provider_output_invalid")
            previous = point[0]
        if points[0][0] != 0 or points[-1][0] != 1:
            domain._fail("provider_output_invalid")
    matrix = charts["confusion_counts"]
    dimensions = len(population.labels) + 1
    if dimensions > MAX_MATRIX_CLASSES + 1:
        if matrix is not None:
            domain._fail("provider_output_invalid")
        return
    if type(matrix) is not list or len(matrix) != dimensions:
        domain._fail("provider_output_invalid")
    for row in matrix:
        if type(row) is not list or len(row) != dimensions:
            domain._fail("provider_output_invalid")
        for count in row:
            domain._integer(count, 0, 10000000)
    for class_id, expected_count in enumerate(population.evaluated_counts):
        if sum(row[class_id] for row in matrix) != expected_count:
            domain._fail("provider_output_invalid")
    if matrix[-1][-1] != 0 or sum(sum(row) for row in matrix[:-1]) > len(population.members) * max_detections:
        domain._fail("provider_output_invalid")
