"""Machine-aware starting configuration for local Ultralytics training.

This module is intentionally separate from ``ultralytics_training.py`` so
hardware recommendation cannot change or slow the worker-critical training
module.  Recommendations are conservative starting values; users may still
override them before training.
"""

from __future__ import annotations

import os
import platform
from typing import Any

from .ultralytics_training import _safe_mps_probe, _safe_nvidia_smi


def _system_memory() -> tuple[int | None, int | None]:
    """Return total and currently available system memory in bytes."""
    try:
        import psutil

        memory = psutil.virtual_memory()
        return int(memory.total), int(memory.available)
    except Exception:
        return None, None


def recommend_local_training_configuration() -> dict[str, Any]:
    """Return a conservative configuration based on current machine capacity.

    Only hardware-dependent parameters are recommended here.  Dataset/model
    quality choices such as epochs and learning rate are deliberately left to
    the existing training configuration rather than guessed from hardware.
    """
    gib = 1024 ** 3
    total_memory, available_memory = _system_memory()
    cpu_count = max(1, int(os.cpu_count() or 1))
    cuda = _safe_nvidia_smi()
    mps = _safe_mps_probe()
    rationale: list[str] = []
    warnings: list[str] = []

    accelerator: dict[str, Any] = {
        "kind": "cpu",
        "name": "CPU",
        "availability": "AVAILABLE",
        "total_memory_bytes": total_memory,
        "free_memory_bytes": available_memory,
    }

    if cuda.get("availability") == "AVAILABLE" and cuda.get("devices"):
        gpu = dict(cuda["devices"][0])
        free_vram = int(gpu.get("free_vram_bytes") or 0)
        total_vram = int(gpu.get("total_vram_bytes") or 0)
        device = "cuda:0"
        amp = True
        image_size = 640 if free_vram >= 4 * gib else 512
        if free_vram >= 12 * gib:
            batch_size = 16
        elif free_vram >= 8 * gib:
            batch_size = 8
        elif free_vram >= 4 * gib:
            batch_size = 4
        elif free_vram >= 2 * gib:
            batch_size = 2
        else:
            batch_size = 1
        accelerator = {
            "kind": "cuda",
            "name": str(gpu.get("name") or "NVIDIA GPU"),
            "availability": "AVAILABLE",
            "total_memory_bytes": total_vram or None,
            "free_memory_bytes": free_vram or None,
        }
        rationale.append(
            "A validated NVIDIA CUDA device is available, so GPU training is recommended."
        )
        if free_vram:
            rationale.append(
                "Batch size is capped from currently free GPU memory to reduce out-of-memory risk."
            )
    elif mps.get("availability") == "AVAILABLE":
        device = "mps"
        amp = False
        # Apple Silicon uses unified memory. Total capacity sets the baseline,
        # then current availability can lower the batch under memory pressure.
        memory_basis = total_memory or available_memory or 0
        image_size = 640 if memory_basis >= 8 * gib else 512
        if memory_basis >= 32 * gib:
            batch_size = 8
        elif memory_basis >= 16 * gib:
            batch_size = 4
        elif memory_basis >= 8 * gib:
            batch_size = 2
        else:
            batch_size = 1

        if total_memory and available_memory:
            available_ratio = available_memory / total_memory
            if available_ratio < 0.15:
                batch_size = max(1, batch_size // 4)
                warnings.append(
                    "Available unified memory is currently very low, so the MPS batch recommendation was reduced."
                )
            elif available_ratio < 0.25:
                batch_size = max(1, batch_size // 2)
                warnings.append(
                    "Available unified memory is currently low, so the MPS batch recommendation was reduced."
                )

        accelerator = {
            "kind": "mps",
            "name": "Apple GPU (MPS)",
            "availability": "AVAILABLE",
            "total_memory_bytes": total_memory,
            "free_memory_bytes": available_memory,
        }
        rationale.append(
            "Apple Metal (MPS) is available, so the Apple GPU is recommended instead of CPU training."
        )
        rationale.append(
            "MPS shares unified system memory, so the batch recommendation is intentionally conservative."
        )
    else:
        device = "cpu"
        amp = False
        memory_basis = available_memory or total_memory or 0
        image_size = 512 if memory_basis >= 4 * gib else 416
        if memory_basis >= 16 * gib:
            batch_size = 4
        elif memory_basis >= 8 * gib:
            batch_size = 2
        else:
            batch_size = 1
        rationale.append(
            "No supported CUDA or MPS accelerator is available, so CPU training is the safe fallback."
        )
        rationale.append(
            "CPU recommendations use a smaller image/batch configuration to limit memory pressure and training time."
        )

    # Keep Windows deterministic and avoid extra multiprocessing pressure on
    # MPS. Other POSIX CUDA/CPU hosts can use a small bounded worker pool.
    if os.name == "nt" or device == "mps":
        workers = 0
    else:
        workers = min(4, max(1, cpu_count // 4))

    if total_memory is None or available_memory is None:
        warnings.append(
            "System memory could not be measured; conservative memory defaults were used."
        )
    if cuda.get("availability") == "UNKNOWN":
        warnings.append("CUDA availability could not be determined reliably.")
    if mps.get("availability") == "UNKNOWN":
        warnings.append("MPS availability could not be determined reliably.")

    return {
        "schema_version": 1,
        "state": "READY" if not warnings else "READY_WITH_WARNINGS",
        "recommended_parameters": {
            "device": device,
            "batch_size": batch_size,
            "image_size": image_size,
            "workers": workers,
            "amp": amp,
        },
        "detected_hardware": {
            "platform": platform.platform(),
            "cpu_count": cpu_count,
            "total_memory_bytes": total_memory,
            "available_memory_bytes": available_memory,
            "accelerator": accelerator,
        },
        "rationale": rationale,
        "warnings": warnings,
        "user_override_allowed": True,
    }
