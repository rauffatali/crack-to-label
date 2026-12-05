"""Build and dispatch the bounded Linux Ultralytics invocation after admission."""

from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from .checkpoint_catalog import CHECKPOINTS, matches


def _load_trusted_initial_model(framework, tasks, checkpoint, task, data):
    from core.trainer import training_run

    name = str(checkpoint)
    original = tasks.torch_load
    used = False

    def load_admitted(source, *args, **kwargs):
        nonlocal used
        if source != name or used:
            training_run._fail("provider_preflight_failed")
        used = True
        with BytesIO(data) as stream:
            return original(stream, *args, **kwargs)

    # Ultralytics 8.4.2 resolves the model by name and calls this loader during construction.
    tasks.torch_load = load_admitted
    try:
        model = framework.YOLO(name, task=task)
        if not used:
            training_run._fail("provider_preflight_failed")
        return model
    finally:
        tasks.torch_load = original


@dataclass(frozen=True, slots=True)
class InvocationPlan:
    """Input references and explicit intent, without admission or path authority."""

    model_resource: str
    task: str
    checkpoint_input: str
    data_input: str
    training_arguments: tuple
    request_sha256: str
    plan_digest: str
    publication_id: str
    manifest_sha256: str
    checkpoint_sha256: str
    input_files: tuple


def plan_invocation(request):
    """Project a request value; publication custody must be validated separately.

    Input names remain relative references. Unspecified framework settings and
    broker adaptation are deliberately absent, so this is not an executable recipe.
    """
    from core.trainer import training_run, training_workspace

    if type(request) is not training_workspace.ExecutionRequest:
        training_run._fail("provider_preflight_failed")
    return _invocation(request.to_dict(), request.sha256)


def _invocation(value, request_sha256):
    from core.trainer import training_run, training_plan
    from .model_support import resolve_model_target
    from .training_config import ultralytics_yolo_training_config_from_dict

    try:
        plan = training_plan.training_plan_from_dict(value["plan"])
        target = resolve_model_target(plan.model_identity)
        recipe = ultralytics_yolo_training_config_from_dict(value["recipe"])
        if (value["model"] != {"resource_name": target.resource_name,
                              "checkpoint_input": target.resource_name}
                or recipe.to_dict() != plan.training_config.to_dict()):
            training_run._fail("provider_preflight_failed")
        files = {name: (size, digest) for name, size, digest in value["files"]}
        if not {target.resource_name, "data.yaml", "train.txt", "validation.txt"} <= files.keys():
            training_run._fail("provider_preflight_failed")
        from core.trainer.evaluation import checkpoint_binding
        checkpoint = checkpoint_binding(value)
        if files[target.resource_name] != checkpoint:
            training_run._fail("provider_preflight_failed")
        config = plan.training_config
        return InvocationPlan(
            model_resource=target.resource_name, task=target.task,
            checkpoint_input=target.resource_name, data_input="data.yaml",
            training_arguments=(("epochs", config.epochs), ("batch", config.batch_size),
                                ("seed", config.training_seed)),
            request_sha256=request_sha256, plan_digest=plan.plan_digest,
            publication_id=value["publication_id"], manifest_sha256=value["manifest_sha256"],
            checkpoint_sha256=checkpoint[1],
            input_files=tuple(tuple(row) for row in value["files"]))
    except (ValueError, TypeError, KeyError, AttributeError):
        training_run._fail("provider_preflight_failed")


class _AdmittedFramework:
    def __init__(self, request, site, *, accelerator=None, stage=None):
        self.request, self.site = request, site
        self.accelerator = accelerator
        self.stage = stage

    def initialize(self):
        import ctypes
        import os
        from pathlib import Path
        import sys
        from core.trainer import training_run
        from core.trainer.training_namespace_owner import STAGING_PATH

        if self.site is None:
            training_run._fail("provider_preflight_failed")
        # Bound glibc's per-thread virtual allocation arenas before the framework starts.
        if sys.platform == "linux" and ctypes.CDLL(None).mallopt(-8, 2) != 1:
            training_run._fail("provider_preflight_failed")
        stage = Path(STAGING_PATH) if self.stage is None else self.stage
        private = stage / "private"
        private.mkdir(mode=0o700)
        settings = private / "settings"
        settings.mkdir(mode=0o700)
        sys.stdout = (private / "framework.log").open("x", encoding="utf-8", buffering=1)
        cpu_visibility = "-1" if self.stage is not None and sys.platform == "win32" else ""
        os.environ.update({
            "HOME": str(private), "XDG_CONFIG_HOME": str(private), "XDG_CACHE_HOME": str(private),
            "TMPDIR": str(private), "TMP": str(private), "TEMP": str(private),
            "YOLO_CONFIG_DIR": str(settings), "YOLO_OFFLINE": "true", "YOLO_AUTOINSTALL": "false",
            "MPLCONFIGDIR": str(private), "MPLBACKEND": "Agg", "CUDA_VISIBLE_DEVICES": cpu_visibility,
            "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        })
        if self.stage is not None:
            import tempfile
            tempfile.tempdir = str(private)
            if sys.platform == "win32":
                os.environ.update(USERPROFILE=str(private), APPDATA=str(private), LOCALAPPDATA=str(private))
        if self.accelerator is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = self.accelerator["device_uuid"]
            os.environ["CUDA_CACHE_DISABLE"] = "1"
            from core.trainer.training_gpu import VRAM_FRACTION, selected_uuid
            if selected_uuid() != self.accelerator["device_uuid"]:
                training_run._fail("provider_preflight_failed")
        sys.path.append(str(self.site))
        import torch
        native_save = torch.save
        import ultralytics
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        if ultralytics.__version__ != "8.4.2" or torch.__version__ != "2.8.0+cu126":
            training_run._fail("provider_preflight_failed")
        from ultralytics.utils import SETTINGS as config, USER_CONFIG_DIR
        config.update({"datasets_dir": str(private / "datasets"), "weights_dir": str(private / "weights"),
                       "runs_dir": str(private / "runs"), "sync": False, "clearml": False, "comet": False,
                       "dvc": False, "hub": False, "mlflow": False, "neptune": False, "raytune": False,
                       "tensorboard": False, "wandb": False})
        font = self.site / "matplotlib" / "mpl-data" / "fonts" / "ttf" / "DejaVuSans.ttf"
        with font.open("rb") as stream:
            content = stream.read(1024**2 + 1)
        if not 0 < len(content) <= 1024**2:
            training_run._fail("provider_preflight_failed")
        for name in ("Arial.ttf", "Arial.Unicode.ttf"):
            (USER_CONFIG_DIR / name).write_bytes(content)
        if self.accelerator is not None:
            if torch.cuda.device_count() != 1:
                training_run._fail("provider_preflight_failed")
            torch.cuda.set_per_process_memory_fraction(VRAM_FRACTION, 0)
        elif os.environ.get("CUDA_VISIBLE_DEVICES") != cpu_visibility or torch.cuda.is_available():
            training_run._fail("provider_preflight_failed")
        # A failed serialization must abort. Retrying the same open stream can mask the cause.
        torch.save = native_save
        return ultralytics, torch, private


@contextmanager
def _sealed_dataset_scan(cancelled):
    """Scan verified inputs without disk caches or multiprocessing IPC."""
    from ultralytics.data import dataset

    class SerialScan:
        def __init__(self, _workers):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_error):
            return False

        def imap(self, func, iterable):
            for item in iterable:
                cancelled()
                yield func(item)

    def reject_cache(_path):
        raise FileNotFoundError("label caches are outside the sealed dataset")

    def discard_cache(_prefix, _path, records, version):
        records["version"] = version

    pool, load, save = dataset.ThreadPool, dataset.load_dataset_cache_file, dataset.save_dataset_cache_file
    dataset.ThreadPool, dataset.load_dataset_cache_file = SerialScan, reject_cache
    dataset.save_dataset_cache_file = discard_cache
    try:
        yield
    finally:
        dataset.ThreadPool, dataset.load_dataset_cache_file, dataset.save_dataset_cache_file = pool, load, save


def _official_legacy_definition(plan, identity, definition, blueprint):
    """Translate a pinned legacy YOLOv8 definition only when its topology matches."""
    asset = CHECKPOINTS.get(plan.model_resource)
    scale = identity["model_scale"]
    if (asset is None or asset.sha256 != plan.checkpoint_sha256
            or identity["model_family"] != "yolov8"
            or type(definition) is not dict or blueprint.get("scale") != scale
            or blueprint.get("end2end") is not None or blueprint.get("reg_max") is not None):
        return None
    depth, width, max_channels = blueprint["scales"][scale]
    legacy_head = []
    for source, repeats, module, args in blueprint["head"]:
        if module == "nn.Upsample" and args == [None, 2, "nearest"]:
            args = ["None", 2, "nearest"]
        legacy_head.append([source, repeats, module, args])
    expected = {"nc": blueprint["nc"], "ch": 3, "depth_multiple": depth,
                "width_multiple": width, "backbone": blueprint["backbone"], "head": legacy_head}
    stored = {key: value for key, value in definition.items() if key != "yaml_file"}
    if max_channels != 1024 or "max_channels" in stored:
        expected["max_channels"] = max_channels
    return dict(blueprint) if stored == expected else None


def execute(request, progress, cancelled, output, *, _framework=None):
    """Dispatch only in the authenticated writable worker, with no worker artifact frames."""
    from core.trainer import training_run

    if type(_framework) is not _AdmittedFramework or request is not _framework.request:
        training_run._fail("provider_preflight_failed")
    accelerator = request["execution"].get("accelerator")
    if accelerator != _framework.accelerator:
        training_run._fail("executor_unavailable")
    import hashlib
    import json
    import os
    from pathlib import Path
    import sys
    import time
    from core.trainer.training_capacity import (
        PRODUCTION_PROFILES, RESEARCH_RECIPE, RESEARCH_RECIPES, SMOKE_RECIPE, production_envelope,
    )
    from core.trainer.training_namespace_owner import STAGING_PATH
    from core.trainer.training_trusted_local import is_trusted_local
    trusted = is_trusted_local(request["execution"])
    if trusted != (_framework.stage is not None):
        training_run._fail("executor_unavailable")
    stage_root = Path(STAGING_PATH) if not trusted else _framework.stage

    plan = _invocation(request["execution"], request["request_sha256"])
    if plan.model_resource not in PRODUCTION_PROFILES:
        training_run._fail("provider_preflight_failed")
    inputs = Path(request["workspace"]["path"]) / "inputs"
    checkpoint = inputs / plan.checkpoint_input
    from core.trainer.evaluation import checkpoint_binding
    from core.trainer.training_initialization import parent_of
    execution = request["execution"]
    evaluation = execution.get("evaluation")
    parent = parent_of(execution["plan"]) if evaluation is None else None
    expected_bytes, _ = checkpoint_binding(execution)
    pinned_official = matches(plan.model_resource, expected_bytes, plan.checkpoint_sha256)
    if trusted and not pinned_official and evaluation is None and parent is None:
        training_run._fail("provider_preflight_failed")
    verified_checkpoint = None
    with checkpoint.open("rb") as stream:
        if pinned_official or evaluation is not None or parent is not None:
            if expected_bytes > production_envelope(plan.model_resource).checkpoint:
                training_run._fail("provider_preflight_failed")
            verified_checkpoint = stream.read(expected_bytes + 1)
            if (len(verified_checkpoint) != expected_bytes
                    or hashlib.sha256(verified_checkpoint).hexdigest() != plan.checkpoint_sha256):
                training_run._fail("provider_preflight_failed")
        elif hashlib.file_digest(stream, "sha256").hexdigest() != plan.checkpoint_sha256:
            training_run._fail("provider_preflight_failed")
    cancelled()
    framework, torch, _ = _framework.initialize()
    from ultralytics.nn import tasks
    model = (framework.YOLO(str(checkpoint), task=plan.task) if verified_checkpoint is None
             else _load_trusted_initial_model(framework, tasks, checkpoint, plan.task, verified_checkpoint))
    del verified_checkpoint
    expected_type = tasks.SegmentationModel if plan.task == "segment" else tasks.DetectionModel
    identity = request["execution"]["plan"]["model_identity"]
    definition = getattr(model.model, "yaml", {})
    folder = {"yolov8": "v8", "yolo11": "11", "yolo26": "26"}[identity["model_family"]]
    blueprint = tasks.yaml_model_load(Path(framework.__file__).parent / "cfg" / "models" / folder /
                                      Path(plan.model_resource).with_suffix(".yaml"))
    architecture_fields = ("backbone", "head", "scales", "end2end", "reg_max")
    if model.task != plan.task or type(model.model) is not expected_type:
        training_run._fail("provider_preflight_failed")
    initial_backbone = None
    observed_scale = definition.get("scale")
    modern_pinned = pinned_official and identity["model_family"] in ("yolo11", "yolo26")
    topology_matches = all(definition.get(key) == blueprint.get(key) for key in architecture_fields)
    if modern_pinned and observed_scale in (None, "") and topology_matches:
        model.model.yaml = {**definition, "scale": identity["model_scale"]}
        initial_backbone = model.model.get_parameter("model.0.conv.weight").detach().clone()
    elif observed_scale != identity["model_scale"] or not topology_matches:
        normalized = _official_legacy_definition(plan, identity, definition, blueprint)
        if normalized is None:
            training_run._fail("provider_preflight_failed")
        model.model.yaml = normalized
        initial_backbone = model.model.get_parameter("model.0.conv.weight").detach().clone()
    if evaluation is not None:
        from .evaluation_worker import execute_evaluation
        execute_evaluation(model, execution=execution, inputs=inputs, stage_root=stage_root, torch=torch,
                           accelerator=accelerator, cancelled=cancelled, progress=progress)
        return {"completed_epochs": request["epochs"], "request_sha256": plan.request_sha256}
    initial_parameters = None
    parameters_changed = 0
    requested_settings = execution["plan"].get("research_settings")
    effective_settings = None

    def parameter_digests(network):
        return {name: hashlib.sha256(parameter.detach().cpu().contiguous().numpy()).hexdigest()
                for name, parameter in network.named_parameters()}

    if parent is not None:
        from core.trainer.output_identity import class_map_digest

        labels = json.loads((inputs / plan.data_input).read_bytes())["names"]
        names = model.model.names
        if (type(names) is not dict or names != dict(enumerate(labels))
                or class_map_digest(labels) != parent["class_map_digest"]
                or (framework.__version__, torch.__version__) != (parent["ultralytics_version"], parent["torch_version"])):
            training_run._fail("provider_preflight_failed")
        initial_parameters = parameter_digests(model.model)
        if not initial_parameters:
            training_run._fail("provider_preflight_failed")
        model.overrides = {"model": str(checkpoint), "task": plan.task}
    model.add_callback("on_train_batch_end", lambda _trainer: cancelled())
    completed = 0
    steps = 0
    staging_sample = 0
    serialized_bytes = 0
    scientific = request["execution"]["artifact_policy"]["schema_version"] == 4
    checkpoint_epochs = {"best": None, "last": None}

    def optimizer_step(_optimizer, _args, _kwargs):
        nonlocal steps
        steps += 1

    def observe_optimizer(trainer):
        nonlocal effective_settings
        if initial_backbone is not None and not torch.equal(
                initial_backbone, trainer.model.get_parameter("model.0.conv.weight").detach().to(initial_backbone.device)):
            training_run._fail("provider_preflight_failed")
        if initial_parameters is not None and parameter_digests(trainer.model) != initial_parameters:
            training_run._fail("provider_preflight_failed")
        if requested_settings is not None:
            effective_settings = {key: getattr(trainer.args, key) for key in settings}
        if accelerator is not None and next(trainer.model.parameters()).device != torch.device("cuda:0"):
            training_run._fail("provider_preflight_failed")
        if accelerator is not None:
            os.write(2, b"gpu-optimizer-ready\n")
        trainer.optimizer.register_step_post_hook(optimizer_step)

    def observe_save(trainer):
        nonlocal staging_sample, serialized_bytes
        if trusted:
            from types import SimpleNamespace
            from core.trainer.training_trusted_local import scan_stage
            intent = request["execution"]["producer_staging"]
            sampled = scan_stage(stage_root, SimpleNamespace(staging_bytes=intent["capacity_bytes"],
                                  staging_inodes=intent["inode_limit"]), live=True)
        else:
            stat = os.fstatvfs(5)
            sampled = (stat.f_blocks - stat.f_bfree) * stat.f_frsize
        staging_sample = max(staging_sample, sampled)
        serialized_bytes = max(serialized_bytes, trainer.last.stat().st_size)
        if scientific:
            checkpoint_epochs["last"] = trainer.epoch + 1
            if trainer.best_fitness == trainer.fitness:
                checkpoint_epochs["best"] = trainer.epoch + 1

    def finished_epoch(trainer):
        nonlocal completed, parameters_changed
        if trainer.epoch + 1 != completed + 1 or completed >= request["epochs"]:
            training_run._fail("provider_output_invalid")
        completed += 1
        if initial_parameters is not None and completed == request["epochs"]:
            current = parameter_digests(trainer.model)
            parameters_changed = sum(digest != current[name] for name, digest in initial_parameters.items())
        progress(completed)

    model.add_callback("on_train_epoch_end", finished_epoch)
    model.add_callback("on_pretrain_routine_end", observe_optimizer)
    model.add_callback("on_model_save", observe_save)
    began = time.monotonic()
    initial_cpu = time.process_time()
    recipe = request["execution"].get("recipe_profile", SMOKE_RECIPE)
    if recipe in RESEARCH_RECIPES:
        settings = {"imgsz": 160, "optimizer": "AdamW", "nbs": 16, "warmup_epochs": 1.0, "close_mosaic": 0}
    elif recipe == SMOKE_RECIPE:
        settings = {"imgsz": 96, "optimizer": "SGD", "nbs": dict(plan.training_arguments)["batch"],
                    "warmup_epochs": 0, "close_mosaic": 0}
    else:
        training_run._fail("provider_preflight_failed")
    if initial_backbone is not None and (recipe == RESEARCH_RECIPE or trusted):
        settings.update(lr0=0.0001, warmup_bias_lr=0.0)
    if requested_settings is not None:
        from core.trainer.training_research_settings import framework_arguments

        if recipe not in RESEARCH_RECIPES:
            training_run._fail("provider_preflight_failed")
        settings.update(warmup_bias_lr=0.0, **framework_arguments(requested_settings))
    with _sealed_dataset_scan(cancelled):
        model.train(**dict(plan.training_arguments), data=str(inputs / plan.data_input),
                    device=torch.device("cuda:0") if accelerator is not None else "cpu", workers=0,
                    amp=False, cache=False, plots=False, verbose=False, patience=0, resume=False, **settings,
                    project=str(stage_root), name="framework", exist_ok=False, save=True, save_period=-1)
    cancelled()
    if completed != request["epochs"] or steps == 0 or parent is not None and parameters_changed == 0:
        training_run._fail("provider_output_invalid")
    stage = stage_root / "framework"
    if scientific:
        from core.trainer.training_run import _canonical
        for role in checkpoint_epochs:
            if not (stage / "weights" / (role + ".pt")).is_file():
                checkpoint_epochs[role] = None
        with (stage / "training-result.json").open("xb") as stream:
            stream.write(_canonical({
                "checkpoint_epochs": checkpoint_epochs,
                "duration_ms": round((time.monotonic() - began) * 1000),
                "optimizer_steps": steps,
                "settings": {key: (f"{value:.10f}".rstrip("0").rstrip(".") if key in ("lr0", "fliplr") else str(value))
                             for key, value in (effective_settings or settings).items()},
                **({"parent_checkpoint": {"version_id": parent["version_id"],
                                          "sha256": parent["checkpoint_sha256"],
                                          "parameters_verified": len(initial_parameters),
                                          "parameters_changed": parameters_changed}} if parent is not None else {}),
            }))
    if sys.platform == "win32":
        import psutil
        peak_rss = psutil.Process().memory_info().peak_wset // 1024
    else:
        import resource
        peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    evidence = {"optimizer_steps": steps, "epochs": completed, "training_wall_seconds": time.monotonic() - began,
                "pretrained_backbone_verified": initial_backbone is not None,
                "recipe_profile": recipe, "recipe_settings": settings,
                "training_cpu_seconds": time.process_time() - initial_cpu,
                "max_rss_kib": peak_rss,
                "staging_sample_bytes": staging_sample, "serialized_checkpoint_bytes": serialized_bytes,
                "args_bytes": (stage / "args.yaml").stat().st_size, "csv_bytes": (stage / "results.csv").stat().st_size,
                "checkpoints": {path.name: path.stat().st_size for path in
                                (stage / "weights" / "last.pt", stage / "weights" / "best.pt") if path.is_file()}}
    if accelerator is not None:
        if not torch.cuda.max_memory_allocated(0):
            training_run._fail("provider_output_invalid")
        evidence.update(device_uuid=accelerator["device_uuid"],
                        cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                        cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(0))
    os.write(2, b"training-evidence " + json.dumps(evidence).encode("ascii") + b"\n")
    return {"completed_epochs": completed, "request_sha256": plan.request_sha256}
