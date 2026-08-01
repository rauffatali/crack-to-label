"""Framework-independent Trainer contracts and capability discovery.

Capability exports are lazy so model training integrations can depend on the
Trainer contracts without creating a package-initialization cycle.
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "TRAINER_CAPABILITY_SCHEMA_VERSION",
    "build_trainer_capability_response",
]


def __getattr__(name: str) -> Any:
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import capabilities

    value = getattr(capabilities, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
