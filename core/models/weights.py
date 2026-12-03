from __future__ import annotations

from pathlib import Path


def get_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def get_weights_dir() -> Path:
    return get_repo_root() / "weights"


def ensure_weights_dir() -> Path:
    weights_dir = get_weights_dir()
    weights_dir.mkdir(parents=True, exist_ok=True)
    return weights_dir


def ensure_download(url: str, filename: str | None = None) -> Path:
    weights_dir = ensure_weights_dir()
    name = filename or Path(url).name
    destination = weights_dir / name
    if not destination.exists():
        import torch

        torch.hub.download_url_to_file(url, destination)
    return destination
