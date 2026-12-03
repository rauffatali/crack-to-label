"""Narrow tensor-state-dictionary loading for compatible PyTorch adapters."""

from __future__ import annotations

import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    import torch


RESTRICTED_LOAD_REJECTED = "CHECKPOINT_RESTRICTED_LOAD_REJECTED"
STATE_DICT_INVALID = "CHECKPOINT_STATE_DICT_INVALID"
CHECKPOINT_INCOMPATIBLE = "CHECKPOINT_INCOMPATIBLE"

_SAFE_MESSAGES = {
    RESTRICTED_LOAD_REJECTED: (
        "The checkpoint could not be loaded through the restricted compatibility "
        "path. Crack to Label did not retry with unsafe deserialization. Use a "
        "compatible tensor state-dictionary checkpoint."
    ),
    STATE_DICT_INVALID: (
        "The checkpoint does not contain a supported non-empty tensor state "
        "dictionary."
    ),
    CHECKPOINT_INCOMPATIBLE: (
        "The checkpoint state dictionary is incompatible with the selected model "
        "architecture."
    ),
}


class RestrictedCheckpointError(RuntimeError):
    """Safe, structured failure from a restricted checkpoint path."""

    def __init__(self, code: str, cause: BaseException | None = None):
        super().__init__(_SAFE_MESSAGES[code])
        self.code = code
        self.cause = cause

    @property
    def safe_message(self) -> str:
        return _SAFE_MESSAGES[self.code]


def _extract_state_dict(checkpoint: Any) -> Mapping[str, torch.Tensor]:
    import torch

    if not isinstance(checkpoint, Mapping):
        raise RestrictedCheckpointError(STATE_DICT_INVALID)

    # These two exact, documented training-checkpoint wrappers are accepted.
    # Additional sibling payloads (optimizer state, custom metadata, and so on)
    # are intentionally rejected instead of being interpreted heuristically.
    keys = set(checkpoint.keys())
    for wrapper_key in ("state_dict", "model_state_dict"):
        if keys == {wrapper_key}:
            checkpoint = checkpoint[wrapper_key]
            if not isinstance(checkpoint, Mapping):
                raise RestrictedCheckpointError(STATE_DICT_INVALID)
            break

    if not checkpoint:
        raise RestrictedCheckpointError(STATE_DICT_INVALID)
    if not all(
        isinstance(key, str) and bool(key) and isinstance(value, torch.Tensor)
        for key, value in checkpoint.items()
    ):
        raise RestrictedCheckpointError(STATE_DICT_INVALID)
    return checkpoint


def load_restricted_state_dict(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> Mapping[str, torch.Tensor]:
    """Load a tensor state dictionary without permitting general unpickling.

    There is deliberately no unrestricted retry path in this helper.
    """
    try:
        import torch

        checkpoint = torch.load(
            path,
            map_location=map_location,
            weights_only=True,
        )
    except pickle.UnpicklingError as exc:
        raise RestrictedCheckpointError(RESTRICTED_LOAD_REJECTED, exc) from exc
    return _extract_state_dict(checkpoint)


def install_state_dict(model: Any, state_dict: Mapping[str, torch.Tensor]) -> None:
    """Install a validated state dictionary using the model's existing strictness."""
    try:
        model.load_state_dict(state_dict)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise RestrictedCheckpointError(CHECKPOINT_INCOMPATIBLE, exc) from exc
