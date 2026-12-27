"""Run Ultralytics validation after native worker admission."""

import math
import time

from core.trainer import training_run as domain
from core.trainer.evaluation import evaluation_members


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


def execute_evaluation(model, *, execution, inputs, stage_root, torch, accelerator, cancelled, progress):
    from ultralytics.utils.torch_utils import init_seeds
    from .worker import _sealed_dataset_scan
    from .evaluation_charts import collect_charts, structured_validation

    settings = execution["evaluation"]["settings"]
    init_seeds(settings["seed"], deterministic=False)
    images = None
    finished = 0
    intent = execution["evaluation"]
    modern = intent["schema_version"] >= 2
    device = torch.device("cuda:0") if accelerator is not None else "cpu"

    def report_progress(completed):
        nonlocal finished
        if modern and completed > finished:
            progress(completed)
            finished = completed

    def observe_validator(validator):
        nonlocal images
        images = int(validator.seen)
        cancelled()

    def observe_batch(validator):
        cancelled()
        report_progress(int(validator.seen))

    model.add_callback("on_val_batch_end", observe_batch)
    model.add_callback("on_val_end", observe_validator)
    began = time.monotonic()
    ranking = [] if intent.get("ranking_version") == 1 else None
    profile=settings.get("inference_profile")
    # Leave historical framework defaults intact for unprofiled evaluations.
    operational_kwargs={"rect":False,"augment":False,"agnostic_nms":False,
                        "single_cls":False,"classes":None} if profile is not None else {}
    with _sealed_dataset_scan(cancelled), structured_validation(
            model, ranking=ranking, max_det=settings["max_detections"],inference_profile=profile) as validator:
        metrics = model.val(validator=validator, data=str(inputs / "data.yaml"), split="val", imgsz=settings["image_size"],
                            batch=settings["batch_size"], conf=settings["confidence_ppm"] / 1e6,
                            iou=settings["iou_ppm"] / 1e6, max_det=settings["max_detections"],
                            device=device, workers=0, half=False, plots=modern, verbose=False, save_json=False,
                            save_txt=False, project=str(stage_root), name="framework", exist_ok=False,
                            **operational_kwargs)
    cancelled()
    if images != len(evaluation_members(execution)):
        domain._fail("provider_output_invalid")
    if accelerator is not None and not torch.cuda.max_memory_allocated(0):
        domain._fail("provider_output_invalid")
    report = collect_metrics(metrics, images, segmentation=model.task == "segment")
    if modern:
        report["schema_version"] = 3 if "shape_metrics" in settings else 2
        report["charts"] = collect_charts(metrics, segmentation=model.task == "segment")
        report["pixel_rows"] = None
        if intent["pixel_mode"] == "per_class":
            from .pixel_evaluation import evaluate_pixels
            report["pixel_rows"] = evaluate_pixels(model, execution=execution, inputs=inputs, stage_root=stage_root,
                device=device, cancelled=cancelled, observed=lambda: report_progress(finished + 1))
    if ranking is not None:
        from .evaluation_population import read_population
        from .rank_evidence import commitment
        population = read_population(execution, lambda name: (inputs / name).read_bytes(),
                                     segmentation=model.task == "segment")
        report["schema_version"] = 4
        report["ranking"] = {"schema_version": 1, "population": population.digest,
                             "contract": commitment(intent), "rows": ranking}
    report["duration_ms"] = round((time.monotonic() - began) * 1000)
    with (stage_root / "framework" / "evaluation.json").open("xb") as stream:
        stream.write(domain._canonical(report) + b"\n")
    progress(domain.provider_total(execution))
