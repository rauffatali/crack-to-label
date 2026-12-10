from __future__ import annotations

from pathlib import Path

from core.storage.resources import resource_directory


def get_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def get_weights_dir() -> Path:
    return resource_directory("pretrained")


def ensure_weights_dir() -> Path:
    return resource_directory("pretrained", create=True)


def get_huggingface_cache_dir(*, create: bool = False) -> Path:
    return resource_directory("huggingface", create=create)


def ensure_download(url: str, filename: str | None = None) -> Path:
    weights_dir = ensure_weights_dir()
    name = filename or Path(url).name
    destination = weights_dir / name
    if not destination.exists():
        import torch

        torch.hub.download_url_to_file(url, destination)
    return destination
