"""Build and dispatch the bounded Linux Ultralytics invocation after admission."""

from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from .checkpoint_catalog import CHECKPOINTS, matches


def _retain_resume_checkpoint(trainer, stage_root, *, epochs, limit):
    """Copy only the framework's final pre-strip save, through pinned handles."""
    import os
    from pathlib import Path
    from core.trainer import training_run as d, training_runtime as native

    epoch = trainer.epoch + 1
    if epoch != epochs:
        return None
    try:
        with native._pin(stage_root) as root, root.child("framework") as framework, framework.child("weights") as weights:
            # Ultralytics resolves its save directory (including Windows short-path
            # aliases). Resolution is only a consistency check: all I/O below
            # still uses the fixed leaf of the admitted, pinned directory.
            expected = weights.path / "last.pt"
            if Path(trainer.last).resolve(strict=True) != expected.resolve(strict=True):
                d._fail("provider_output_invalid")
            with weights.file("last.pt", os.O_RDONLY) as source:
                before = os.fstat(source)
                if not 0 < before.st_size <= limit:
                    d._fail("provider_quota_exceeded")
                with weights.file("resume.pt", os.O_WRONLY | os.O_CREAT | os.O_EXCL) as target:
                    remaining = before.st_size
                    while remaining:
                        block = os.read(source, min(remaining, 1 << 20))
                        if not block:
                            d._fail("provider_output_invalid")
                        remaining -= len(block)
                        view = memoryview(block)
                        while view:
                            count = os.write(target, view)
                            if count <= 0:
                                d._fail("provider_output_invalid")
                            view = view[count:]
                    os.fsync(target)
                after = weights.same_file("last.pt", source)
                if (os.read(source, 1) or (before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                        != (after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
                    d._fail("provider_output_invalid")
    except OSError:
        d._fail("provider_output_invalid")
    return epoch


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
        self.live = None
        self.recovery = None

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
            from core.trainer.training_gpu import selected_uuid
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
            from core.trainer.training_gpu import allocator_fraction
            fraction=allocator_fraction(self.request["execution"])
            if fraction is not None:
                torch.cuda.set_per_process_memory_fraction(fraction, 0)
        elif os.environ.get("CUDA_VISIBLE_DEVICES") != cpu_visibility or torch.cuda.is_available():
            training_run._fail("provider_preflight_failed")
        # A failed serialization must abort. Retrying the same open stream can mask the cause.
        torch.save = native_save
        return ultralytics, torch, private


def _offline_amp_check(model):
    """Compare actual admitted model's FP32 and AMP outputs without downloads."""
    import re
    import torch
    from core.trainer import training_run
    device=next(model.parameters()).device
    incompatible=r"(nvidia|geforce|quadro|tesla).*?(1660|1650|1630|t400|t550|t600|t1000|t1200|t2000|k40m)"
    if device.type!="cuda" or re.search(incompatible,torch.cuda.get_device_name(device),re.I):
        training_run._fail("cuda_amp_incompatible")
    modes=[(module,module.training) for module in model.modules()]
    def leaves(value):
        if torch.is_tensor(value):
            if value.is_floating_point():
                yield value.detach().float()
        elif isinstance(value,(tuple,list)):
            for child in value:yield from leaves(child)
        elif isinstance(value,dict):
            for key in sorted(value):yield from leaves(value[key])
    try:
        model.eval()
        size=max(256,int(model.stride.max())*4)
        sample=torch.linspace(0,1,3*size*size,device=device).reshape(1,3,size,size)
        with torch.no_grad():
            fp32=list(leaves(model(sample)))
            with torch.autocast(device_type="cuda",dtype=torch.float16):
                mixed=list(leaves(model(sample)))
            if (not fp32 or len(fp32)!=len(mixed) or
                any(a.shape!=b.shape or not torch.isfinite(a).all().item() or
                    not torch.isfinite(b).all().item() or not torch.allclose(a,b,atol=.05,rtol=.05)
                    for a,b in zip(fp32,mixed))):
                training_run._fail("cuda_amp_incompatible")
        return True
    finally:
        for module,mode in modes:module.training=mode


@contextmanager
def _amp_check(amp):
    if not amp:
        yield
        return
    from ultralytics.engine import trainer
    original=trainer.check_amp
    trainer.check_amp=_offline_amp_check
    try:
        yield
    finally:
        trainer.check_amp=original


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


def verify_checkpoint_classes(names, labels, expected_digest):
    from core.trainer import training_run
    from core.trainer.class_map_identity import class_map_digest

    if (type(names) is not dict or any(type(index) is not int for index in names)
            or names != dict(enumerate(labels)) or class_map_digest(labels) != expected_digest):
        training_run._fail("provider_preflight_failed")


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
    from core.trainer.training_initialization import tensor_of, validate_tensor_execution, weight_parent
    from core.trainer.training_continuation import continuation_of
    execution = request["execution"]
    evaluation = execution.get("evaluation")
    validate_tensor_execution(execution)
    tensor = tensor_of(execution["plan"]) if evaluation is None or evaluation["schema_version"] == 4 else None
    if tensor and (not trusted or sys.platform != "win32" or accelerator is not None):
        training_run._fail("provider_preflight_failed")
    parent = weight_parent(execution["plan"]) if evaluation is None else None
    continuation = continuation_of(execution["plan"]) if evaluation is None else None
    epoch_offset = continuation["source_epoch"] if continuation else 0
    target_epoch = epoch_offset + request["epochs"]
    expected_bytes, _ = checkpoint_binding(execution)
    pinned_official = matches(plan.model_resource, expected_bytes, plan.checkpoint_sha256)
    if trusted and not pinned_official and evaluation is None and parent is None and continuation is None:
        training_run._fail("provider_preflight_failed")
    verified_checkpoint = None
    with checkpoint.open("rb") as stream:
        if pinned_official or evaluation is not None or parent is not None or continuation is not None:
            envelope = production_envelope(plan.model_resource)
            if expected_bytes > (envelope.file if continuation else envelope.checkpoint):
                training_run._fail("provider_preflight_failed")
            verified_checkpoint = stream.read(expected_bytes + 1)
            if (len(verified_checkpoint) != expected_bytes
                    or hashlib.sha256(verified_checkpoint).hexdigest() != plan.checkpoint_sha256):
                training_run._fail("provider_preflight_failed")
        elif hashlib.file_digest(stream, "sha256").hexdigest() != plan.checkpoint_sha256:
            training_run._fail("provider_preflight_failed")
    observations = None
    if _framework.live is not None:
        from .live_monitor import TrainingObservations
        observations = TrainingObservations(_framework.live, cancelled, epoch_offset=epoch_offset)
        observations.initialize()
    cancelled()
    framework, torch, _ = _framework.initialize()
    from ultralytics.nn import tasks
    if tensor:
        from .tensor_weights import install
        labels = json.loads((inputs / plan.data_input).read_bytes())["names"]
        model = install(verified_checkpoint, labels, tensor, framework, torch, stage_root / "private")
    elif verified_checkpoint is None:
        model = framework.YOLO(str(checkpoint), task=plan.task)
    else:
        model = _load_trusted_initial_model(framework, tasks, checkpoint, plan.task, verified_checkpoint)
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
    if evaluation is not None or parent is not None or continuation is not None:
        labels = json.loads((inputs / plan.data_input).read_bytes())["names"]
        verify_checkpoint_classes(model.model.names, labels, execution["plan"]["split_plan"]["class_map_digest"])
    if evaluation is not None:
        from .evaluation_worker import execute_evaluation
        execute_evaluation(model, execution=execution, inputs=inputs, stage_root=stage_root, torch=torch,
                           accelerator=accelerator, cancelled=cancelled, progress=progress)
        return {"completed_epochs": request["epochs"], "request_sha256": plan.request_sha256}
    initial_parameters = None
    initial_buffers = None
    parameters_changed = 0
    requested_settings = execution["plan"].get("research_settings")
    effective_settings = None

    def parameter_digests(network):
        return {name: hashlib.sha256(parameter.detach().cpu().contiguous().numpy()).hexdigest()
                for name, parameter in network.named_parameters()}

    def persistent_buffer_digests(network):
        parameters=set(name for name,_ in network.named_parameters())
        return {name:hashlib.sha256(value.detach().cpu().contiguous().numpy()).hexdigest()
                for name,value in network.state_dict().items() if name not in parameters}

    if parent is not None or continuation is not None:
        origin = parent or continuation
        if (framework.__version__, torch.__version__) != (origin["ultralytics_version"], origin["torch_version"]):
            training_run._fail("provider_preflight_failed")
        initial_parameters = parameter_digests(model.model)
        if tensor:
            initial_buffers=persistent_buffer_digests(model.model)
        if not initial_parameters:
            training_run._fail("provider_preflight_failed")
        if not tensor:
            model.overrides = {"model": str(checkpoint), "task": plan.task}
    if observations is None:
        model.add_callback("on_train_batch_end", lambda _trainer: cancelled())
    else:
        model.add_callback("on_train_epoch_start", observations.epoch_start)
        model.add_callback("on_train_batch_end", observations.batch_end)
        model.add_callback("on_val_start", observations.validation_start)
        model.add_callback("on_val_batch_end", observations.validation_batch_end)
        model.add_callback("on_val_end", observations.validation_end)
        model.add_callback("on_fit_epoch_end", observations.epoch_end)
        model.add_callback("on_train_end", observations.finalize)
    completed = 0
    steps = 0
    continuation_evidence = {}
    staging_sample = 0
    serialized_bytes = 0
    policy = execution["artifact_policy"]
    scientific = policy["schema_version"] in (4, 5)
    retain_resume = policy["schema_version"] == 5
    resume_epoch = None
    checkpoint_epochs = {"best": None, "last": None}
    class_checkpoints = {"best": None, "last": None}
    if scientific:
        from .training_class_metrics import capture_validation, fit_validation, supported_labels
        class_labels = json.loads((inputs / plan.data_input).read_bytes())["names"]
        capture_classes = supported_labels(class_labels)

    optimizer_proof = {}

    def optimizer_step(_optimizer, _args, _kwargs):
        nonlocal steps
        steps += 1
        if tensor and steps == 1:
            optimizer_proof["groups"] = [{"parameters": len(group["params"]), "lr": repr(float(group["lr"])),
                                           "weight_decay": repr(float(group["weight_decay"]))}
                                          for group in _optimizer.param_groups]

    def observe_optimizer(trainer):
        nonlocal effective_settings
        if initial_backbone is not None and not torch.equal(
                initial_backbone, trainer.model.get_parameter("model.0.conv.weight").detach().to(initial_backbone.device)):
            training_run._fail("provider_preflight_failed")
        if initial_parameters is not None and parameter_digests(trainer.model) != initial_parameters:
            training_run._fail("provider_preflight_failed")
        if initial_buffers is not None and persistent_buffer_digests(trainer.model)!=initial_buffers:
            training_run._fail("provider_preflight_failed")
        if requested_settings is not None:
            effective_settings = {key: getattr(trainer.args, key) for key in settings}
            if requested_settings["schema_version"]==3:
                effective_settings["amp"]=bool(trainer.amp)
                if (bool(trainer.amp)!=requested_settings["amp"] or
                        bool(trainer.scaler.is_enabled())!=requested_settings["amp"]):
                    training_run._fail("cuda_amp_incompatible")
                if trainer.batch_size!=dict(plan.training_arguments)["batch"]:
                    training_run._fail("provider_preflight_failed")
        if accelerator is not None and next(trainer.model.parameters()).device != torch.device("cuda:0"):
            training_run._fail("provider_preflight_failed")
        if accelerator is not None:
            os.write(2, b"gpu-optimizer-ready\n")
        if tensor:
            optimizer_proof.update(optimizer=type(trainer.optimizer).__name__, warmup_epochs=repr(float(trainer.args.warmup_epochs)),
                                   frozen=sum(not p.requires_grad for p in trainer.model.parameters()),
                                   mosaic=repr(float(trainer.args.mosaic)), fliplr=repr(float(trainer.args.fliplr)))
        trainer.optimizer.register_step_post_hook(optimizer_step)

    def observe_save(trainer):
        nonlocal staging_sample, serialized_bytes, resume_epoch
        if (_framework.recovery is not None and retain_resume and trainer.epoch + 1 < target_epoch
                and steps > 0 and trainer.optimizer.state and trainer.ema.updates > 0):
            from core.trainer import training_runtime as native
            from core.trainer.training_interruption import describe_checkpoint

            with native._pin(stage_root) as root, root.child("framework") as folder, folder.child("weights") as weights:
                if trainer.last.resolve(strict=True) != (weights.path / "last.pt").resolve(strict=True):
                    training_run._fail("provider_output_invalid")
                fact = describe_checkpoint(weights, trainer.epoch + 1 - epoch_offset, limit=policy["roles"]["resume"])
            _framework.recovery(fact)
        if retain_resume and trainer.epoch + 1 == target_epoch:
            resume_epoch = _retain_resume_checkpoint(trainer, stage_root, epochs=target_epoch,
                                                    limit=policy["roles"]["resume"])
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
            checkpoint_epochs["last"] = trainer.epoch + 1 - epoch_offset
            observed = (capture_validation(trainer.validator, class_labels,
                epoch=checkpoint_epochs["last"], segmentation=plan.task == "segment") if capture_classes else None)
            class_checkpoints["last"] = observed
            if trainer.best_fitness == trainer.fitness:
                checkpoint_epochs["best"] = trainer.epoch + 1 - epoch_offset
                class_checkpoints["best"] = observed

    def finished_epoch(trainer):
        nonlocal completed, parameters_changed
        if trainer.epoch + 1 != epoch_offset + completed + 1 or completed >= request["epochs"]:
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
        if tensor:
            settings.update(warmup_epochs=0, nbs=dict(plan.training_arguments)["batch"])
    invocation = dict(plan.training_arguments)
    trainer_options = {}
    if continuation is not None:
        from .continuation_worker import continuation_trainer

        checkpoint_state = model.ckpt
        trainer_options["trainer"] = continuation_trainer(model._smart_load("trainer"), checkpoint_state,
            source=continuation, target_epoch=target_epoch, torch=torch, evidence=continuation_evidence)
        if requested_settings is None:
            settings.update(lr0=checkpoint_state["train_args"]["lr0"], warmup_bias_lr=checkpoint_state["train_args"]["warmup_bias_lr"])
        invocation["epochs"] = target_epoch
    with _sealed_dataset_scan(cancelled), _amp_check(settings.get("amp",False)):
        model.train(**invocation, **trainer_options, data=str(inputs / plan.data_input),
                    device=torch.device("cuda:0") if accelerator is not None else "cpu", workers=0,
                    cache=False, plots=False, verbose=False, patience=0, resume=False, **{"amp":False,**settings},
                    project=str(stage_root), name="framework", exist_ok=False, save=True, save_period=-1)
    cancelled()
    if (completed != request["epochs"] or steps == 0 or (parent is not None or continuation is not None) and parameters_changed == 0
            or retain_resume and resume_epoch != target_epoch):
        training_run._fail("provider_output_invalid")
    stage = stage_root / "framework"
    if scientific:
        from core.trainer.training_run import _canonical
        for role in checkpoint_epochs:
            if not (stage / "weights" / (role + ".pt")).is_file():
                checkpoint_epochs[role] = None
                class_checkpoints[role] = None
        metadata = {
            "checkpoint_epochs": checkpoint_epochs,
            **({"resume_epoch": resume_epoch} if retain_resume else {}),
            **({"continuation": continuation_evidence} if continuation is not None else {}),
            "duration_ms": round((time.monotonic() - began) * 1000),
            "optimizer_steps": steps,
            "settings": {key: (f"{value:.10f}".rstrip("0").rstrip(".") if key in ("lr0", "fliplr") or (requested_settings and requested_settings.get("schema_version") in (2,3) and isinstance(value, float)) else str(value))
                         for key, value in (effective_settings or settings).items()},
            **({"parent_checkpoint": {"version_id": parent["version_id"],
                                      "sha256": parent["checkpoint_sha256"],
                                      "parameters_verified": len(initial_parameters),
                                      **({"first_step": optimizer_proof} if tensor else {}),
                                      "parameters_changed": parameters_changed}} if parent is not None else {}),
        }
        evidence = ({"schema_version": 1, "labels": class_labels, "checkpoints": class_checkpoints}
                    if capture_classes else {"schema_version": 1, "status": "capacity_exceeded"})
        metadata = fit_validation(metadata, evidence, policy["roles"]["summary"])
        with (stage / "training-result.json").open("xb") as stream:
            stream.write(_canonical(metadata))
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
