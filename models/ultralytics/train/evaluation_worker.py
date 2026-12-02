"""Run Ultralytics validation after native worker admission."""

import math
import time

from core.trainer import training_run as domain


def _scores(values):
    keys = ("precision", "recall", "map50", "map50_95")
    return {key: number if math.isfinite(number) else None
            for key, number in zip(keys, map(float, values), strict=True)}


def collect_metrics(metrics, images, *, segmentation):
    counts = [int(value) for value in metrics.nt_per_class]
    indices = {int(class_id): index for index, class_id in enumerate(metrics.ap_class_index)}
    classes = []
    for class_id, count in enumerate(counts):
        index = indices.get(class_id)
        boxes = _scores(metrics.box.class_result(index)) if index is not None else None
        masks = _scores(metrics.seg.class_result(index)) if segmentation and index is not None else None
        classes.append({"class_id": class_id, "instances": count, "box": boxes, "mask": masks})
    instances = sum(counts)
    return {"schema_version": 1, "images": images, "instances": instances,
            "box": _scores(metrics.box.mean_results()) if instances else None,
            "mask": _scores(metrics.seg.mean_results()) if instances and segmentation else None,
            "classes": classes}


def execute_evaluation(model, *, execution, inputs, stage_root, torch, accelerator, cancelled):
    from ultralytics.utils.torch_utils import init_seeds
    from .worker import _sealed_dataset_scan

    settings = execution["evaluation"]["settings"]
    init_seeds(settings["seed"], deterministic=False)
    images = None

    def observe_validator(validator):
        nonlocal images
        images = int(validator.seen)
        cancelled()

    model.add_callback("on_val_batch_end", lambda _validator: cancelled())
    model.add_callback("on_val_end", observe_validator)
    began = time.monotonic()
    with _sealed_dataset_scan(cancelled):
        metrics = model.val(data=str(inputs / "data.yaml"), split="val", imgsz=settings["image_size"],
                            batch=settings["batch_size"], conf=settings["confidence_ppm"] / 1e6,
                            iou=settings["iou_ppm"] / 1e6, max_det=settings["max_detections"],
                            device=torch.device("cuda:0") if accelerator is not None else "cpu", workers=0,
                            half=False, plots=False, verbose=False, save_json=False, save_txt=False,
                            project=str(stage_root), name="framework", exist_ok=False)
    cancelled()
    if images != len(execution["plan"]["split_plan"]["validation_member_ids"]):
        domain._fail("provider_output_invalid")
    if accelerator is not None and not torch.cuda.max_memory_allocated(0):
        domain._fail("provider_output_invalid")
    report = collect_metrics(metrics, images, segmentation=model.task == "segment")
    report["duration_ms"] = round((time.monotonic() - began) * 1000)
    with (stage_root / "framework" / "evaluation.json").open("xb") as stream:
        stream.write(domain._canonical(report) + b"\n")
