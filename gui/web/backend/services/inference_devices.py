"""Device policy for web annotation. Desktop callers retain permissive resolution."""

import sys
from typing import Literal

Device = Literal["cpu", "cuda", "mps"]
DevicePolicy = Literal["auto", "cpu", "cuda", "mps"]
REGISTERED = ("cuda", "cpu")
_PRIORITY = ("cuda", "mps", "cpu")


class DeviceError(RuntimeError):
    def __init__(self, code):
        self.code = code
        self.safe_message = {
            "annotation_device_unavailable": "The requested inference device is unavailable.",
            "annotation_device_unsupported": "This model cannot guarantee the selected device. Choose Auto or a supported device.",
            "annotation_device_mismatch": "The runner changed device. The requested device could not be confirmed.",
            "annotation_insufficient_memory": "Not enough memory on the selected device. Choose another device or a smaller model.",
        }[code]
        super().__init__(self.safe_message)


def available_devices(candidates=_PRIORITY):
    try:
        from models.base import _device_available
    except (ImportError, OSError):
        return []
    available = []
    for kind in candidates:
        try:
            if _device_available(kind):
                available.append(kind)
        except (RuntimeError, OSError, AssertionError):
            continue
    return available


def cuda_name():
    try:
        import torch
        name = torch.cuda.get_device_name()
        if isinstance(name, str) and name.isprintable() and len(name) <= 120:
            return name.strip() or None
    except (ImportError, RuntimeError, AssertionError, OSError):
        pass
    return None


def supported(descriptor, *, registered=False):
    declared = getattr(descriptor, "supported_devices", None) or _PRIORITY
    if getattr(descriptor, "backend", "") == "roboflow":
        # Native RF-DETR chooses placement internally and suppresses failed moves.
        return []
    allowed = REGISTERED if registered else _PRIORITY
    if descriptor.name == "SAM 3" and sys.platform == "darwin":
        allowed = ("cpu",)
    return [kind for kind in allowed if kind in declared]


def resolve(descriptor, request, *, registered=False):
    if request == "auto" and not registered:
        return None  # The provider's existing automatic policy remains authoritative.
    options = supported(descriptor, registered=registered)
    if request != "auto" and request not in options:
        raise DeviceError("annotation_device_unsupported")
    available = available_devices(options if request == "auto" else (request,))
    if available:
        return available[0]
    raise DeviceError("annotation_device_unavailable")


def kind(device):
    return str(device).split(":", 1)[0] if device is not None else None


def verify(runner, expected, *, weights=False):
    if not expected or expected == "auto":
        return
    if kind(getattr(runner, "device", None)) != expected:
        raise DeviceError("annotation_device_mismatch")
    if weights:
        model = getattr(runner, "_model", None)
        predictor = getattr(model, "predictor", None)
        predictor_device = getattr(predictor, "device", None)
        if predictor_device is not None and kind(predictor_device) != expected:
            raise DeviceError("annotation_device_mismatch")
        if model is None:
            model = getattr(getattr(runner, "_predictor", None), "model", None)
        parameters = getattr(model, "parameters", None)
        if callable(parameters):
            first = next(iter(parameters()), None)
            if first is not None and kind(first.device) != expected:
                raise DeviceError("annotation_device_mismatch")


def move(runner, expected, operation):
    verify(runner, expected)
    try:
        operation()
    except Exception as exc:
        error = load_error(exc)
        if error is not exc:
            raise error from exc
        if expected:
            raise DeviceError("annotation_device_mismatch") from exc
        raise
    verify(runner, expected, weights=True)


def load_error(exc):
    if isinstance(exc, DeviceError):
        return exc
    if isinstance(exc, MemoryError) or type(exc).__name__ == "OutOfMemoryError" or (
        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
    ):
        return DeviceError("annotation_insufficient_memory")
    return exc
