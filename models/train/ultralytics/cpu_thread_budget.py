"""Small process-local CPU budget for local Ultralytics training.

The Trainer web backend and browser must stay responsive while an isolated
training worker is running. CPU training therefore reserves a small number of
logical CPUs instead of allowing OpenMP/MKL/PyTorch to consume the whole host.
"""

from __future__ import annotations

import os
from typing import Any


_THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def recommended_training_threads(logical_cpus: int | None = None) -> int:
    """Return a conservative compute budget while preserving useful throughput."""
    logical = max(1, int(logical_cpus if logical_cpus is not None else (os.cpu_count() or 1)))
    reserve = 2 if logical >= 6 else 1 if logical >= 3 else 0
    return max(1, min(8, logical - reserve))


def apply_training_thread_budget(*, logical_cpus: int | None = None) -> dict[str, Any]:
    """Apply the process-local thread budget and return safe diagnostic metadata."""
    logical = max(1, int(logical_cpus if logical_cpus is not None else (os.cpu_count() or 1)))
    budget = recommended_training_threads(logical)
    value = str(budget)
    for key in _THREAD_ENV_KEYS:
        os.environ[key] = value

    torch_applied = False
    interop_threads: int | None = None
    try:
        import torch

        torch.set_num_threads(budget)
        interop_threads = max(1, min(2, budget))
        try:
            torch.set_num_interop_threads(interop_threads)
        except RuntimeError:
            # PyTorch permits setting this only before some parallel work begins.
            # Intra-op + OpenMP/MKL limits remain the authoritative safety budget.
            pass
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
    }
