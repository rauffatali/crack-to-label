"""CPU resource policy for isolated local Ultralytics workers.

The Trainer backend and browser share the host with a separate training process.
CPU workers therefore receive native-library thread caps *before* Python imports
PyTorch/NumPy/Ultralytics, then apply matching PyTorch intra/inter-op limits once
torch is available. Accelerated CUDA/MPS workers are intentionally left alone.
"""

from __future__ import annotations

import os
from typing import Any, Mapping


THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def recommended_training_threads(logical_cpus: int | None = None) -> int:
    """Return a responsive CPU budget without leaving capable hosts underused.

    The original starvation fix reserved two logical CPUs and capped training at
    eight threads.  Local validation showed the backend/browser remain healthy
    with the worker isolated, while that policy can make 1024px CPU segmentation
    unnecessarily slow.  Keep at least one logical CPU outside the worker on an
    8-thread desktop, keep two reserved on 6-7 thread hosts, and cap larger hosts
    at ten threads to avoid native-library oversubscription.
    """
    logical = max(
        1,
        int(logical_cpus if logical_cpus is not None else (os.cpu_count() or 1)),
    )
    if logical >= 8:
        reserve = 1
    elif logical >= 6:
        reserve = 2
    elif logical >= 3:
        reserve = 1
    else:
        reserve = 0
    return max(1, min(10, logical - reserve))


def cpu_worker_environment(
    *,
    device: str,
    logical_cpus: int | None = None,
) -> dict[str, str]:
    """Return native thread caps that must be present in a CPU child at launch.

    This function is deliberately framework-free so the parent can resolve and
    pass the caps in ``subprocess.Popen(env=...)`` before the worker imports any
    native numerical runtime. CUDA and MPS keep their existing behavior.
    """
    if str(device).strip().casefold() != "cpu":
        return {}
    budget = recommended_training_threads(logical_cpus)
    value = str(budget)
    return {key: value for key in THREAD_ENV_KEYS}


def cpu_budget_diagnostics(
    *,
    device: str,
    logical_cpus: int | None = None,
    environment: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Describe the resolved worker budget without importing a framework."""
    logical = max(
        1,
        int(logical_cpus if logical_cpus is not None else (os.cpu_count() or 1)),
    )
    if str(device).strip().casefold() != "cpu":
        return {
            "device": str(device),
            "logical_cpus": logical,
            "training_threads": None,
            "reserved_logical_cpus": None,
            "native_thread_caps": {},
            "process_affinity": None,
        }
    budget = recommended_training_threads(logical)
    source = dict(
        environment or cpu_worker_environment(device="cpu", logical_cpus=logical)
    )
    return {
        "device": "cpu",
        "logical_cpus": logical,
        "training_threads": budget,
        "reserved_logical_cpus": max(0, logical - budget),
        "native_thread_caps": {
            key: str(source.get(key, ""))
            for key in THREAD_ENV_KEYS
            if source.get(key) is not None
        },
        "process_affinity": None,
    }


def apply_windows_cpu_affinity(
    process_id: int,
    *,
    device: str,
    logical_cpus: int | None = None,
) -> dict[str, Any] | None:
    """Best-effort Windows CPU affinity for the isolated CPU worker only.

    The native thread caps are the primary control. Affinity is an additional
    safety boundary on Windows and intentionally fails open if the platform or
    process does not expose a safe affinity API.
    """
    if os.name != "nt" or str(device).strip().casefold() != "cpu":
        return None
    logical = max(
        1,
        int(logical_cpus if logical_cpus is not None else (os.cpu_count() or 1)),
    )
    budget = recommended_training_threads(logical)
    if budget >= logical:
        return {
            "applied": False,
            "cpus": list(range(logical)),
            "reason": "full_host_budget",
        }
    cpus = list(range(budget))
    try:
        import psutil  # type: ignore[import-not-found]

        process = psutil.Process(int(process_id))
        process.cpu_affinity(cpus)
        effective = list(process.cpu_affinity())
        return {"applied": True, "cpus": effective, "reason": None}
    except Exception as exc:
        return {
            "applied": False,
            "cpus": cpus,
            "reason": type(exc).__name__,
        }


def apply_training_thread_budget(
    *, logical_cpus: int | None = None
) -> dict[str, Any]:
    """Apply CPU worker limits and return effective safe diagnostic metadata."""
    logical = max(
        1,
        int(logical_cpus if logical_cpus is not None else (os.cpu_count() or 1)),
    )
    budget = recommended_training_threads(logical)
    value = str(budget)
    for key in THREAD_ENV_KEYS:
        os.environ[key] = value

    torch_applied = False
    interop_threads: int | None = None
    effective_intra: int | None = None
    effective_interop: int | None = None
    try:
        import torch

        torch.set_num_threads(budget)
        interop_threads = max(1, min(2, budget))
        try:
            torch.set_num_interop_threads(interop_threads)
        except RuntimeError:
            # PyTorch permits setting this only before some parallel work begins.
            # Native-library and intra-op limits remain the authoritative budget.
            pass
        try:
            effective_intra = int(torch.get_num_threads())
        except Exception:
            effective_intra = budget
        try:
            effective_interop = int(torch.get_num_interop_threads())
        except Exception:
            effective_interop = interop_threads
        torch_applied = True
    except Exception:
        # Model loading owns framework import/runtime error reporting. This helper
        # must never mask those established diagnostics.
        torch_applied = False

    return {
        "logical_cpus": logical,
        "training_threads": budget,
        "reserved_logical_cpus": max(0, logical - budget),
        "interop_threads": interop_threads,
        "torch_budget_applied": torch_applied,
        "effective_torch_threads": effective_intra,
        "effective_torch_interop_threads": effective_interop,
        "native_thread_caps": {
            key: os.environ.get(key) for key in THREAD_ENV_KEYS
        },
    }
