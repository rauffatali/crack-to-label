"""Inspect pixel-level mask semantics before MIIRAG training conversion.

The structural dataset audit proves that image/mask pairs exist and align. This
module answers the next question: how are foreground and background encoded
inside the mask PNGs? It deliberately uses Pillow only and never modifies source
files.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean, median
from typing import Any, Mapping

from PIL import Image


SEMANTICS_SCHEMA_VERSION = 1


def _json_color(value: Any) -> int | list[int] | str:
    """Convert a Pillow color value into a stable JSON representation."""

    if isinstance(value, tuple):
        return [int(item) for item in value]
    try:
        return int(value)
    except (TypeError, ValueError):
        return str(value)


def inspect_mask_semantics(
    dataset_path: str | Path,
    audit_report: Mapping[str, Any],
    *,
    max_colors: int = 256,
) -> dict[str, Any]:
    """Profile mask pixel encodings referenced by a completed dataset audit.

    ``Image.getcolors`` is bounded by ``max_colors``. A mask exceeding that
    discrete palette size is flagged instead of being silently thresholded. This
    keeps the later training conversion conservative and reviewable.
    """

    if max_colors < 2:
        raise ValueError("max_colors must be at least 2.")

    root = Path(dataset_path).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Dataset path is not a directory: {root}")

    summary = audit_report.get("summary")
    pairs = audit_report.get("pairs")
    if not isinstance(summary, Mapping) or not isinstance(pairs, list):
        raise ValueError("Dataset audit must contain 'summary' and 'pairs'.")
    if not bool(summary.get("ready_for_split")):
        raise ValueError("Dataset audit must be clean before mask semantics are inspected.")
    if int(summary.get("paired_count", -1)) != len(pairs):
        raise ValueError("Audit paired_count does not match its pair inventory.")

    mode_counts: Counter[str] = Counter()
    unique_color_counts: Counter[int] = Counter()
    background_counts: Counter[str] = Counter()
    ratios: list[float] = []
    unreadable: list[dict[str, str]] = []
    high_color_masks: list[str] = []
    profiles: list[dict[str, Any]] = []

    for pair in pairs:
        mask_rel = str(pair.get("mask", "")).replace("\\", "/").strip()
        if not mask_rel:
            raise ValueError("Every audit pair must contain a mask path.")
        mask_path = root / mask_rel

        try:
            with Image.open(mask_path) as image:
                image.load()
                mode = str(image.mode)
                width, height = image.size
                total_pixels = int(width * height)
                colors = image.getcolors(maxcolors=max_colors)
        except Exception as exc:
            unreadable.append({"path": mask_rel, "error": f"{type(exc).__name__}: {exc}"})
            continue

        mode_counts[mode] += 1
        profile: dict[str, Any] = {
            "mask": mask_rel,
            "mode": mode,
            "size": [int(width), int(height)],
        }

        if colors is None:
            high_color_masks.append(mask_rel)
            profile["unique_color_count"] = f">{max_colors}"
            profiles.append(profile)
            continue

        colors_sorted = sorted(colors, key=lambda item: (-int(item[0]), repr(item[1])))
        unique_count = len(colors_sorted)
        unique_color_counts[unique_count] += 1
        background_pixels, background_value = colors_sorted[0]
        foreground_pixels = total_pixels - int(background_pixels)
        foreground_ratio = foreground_pixels / total_pixels if total_pixels else 0.0
        ratios.append(foreground_ratio)

        background_json = _json_color(background_value)
        background_key = json.dumps(background_json, sort_keys=True)
        background_counts[background_key] += 1

        profile.update(
            {
                "unique_color_count": unique_count,
                "background_value": background_json,
                "foreground_pixel_count": foreground_pixels,
                "foreground_ratio": round(foreground_ratio, 8),
                "colors": [
                    {"value": _json_color(color), "pixel_count": int(count)}
                    for count, color in colors_sorted
                ],
            }
        )
        profiles.append(profile)

    ratio_summary = {
        "min": round(min(ratios), 8) if ratios else None,
        "median": round(median(ratios), 8) if ratios else None,
        "mean": round(mean(ratios), 8) if ratios else None,
        "max": round(max(ratios), 8) if ratios else None,
    }

    return {
        "schema_version": SEMANTICS_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "max_colors": max_colors,
        "summary": {
            "mask_count": len(pairs),
            "profiled_count": len(profiles),
            "unreadable_count": len(unreadable),
            "high_color_mask_count": len(high_color_masks),
            "ready_for_conversion": not unreadable and not high_color_masks,
        },
        "mode_counts": dict(sorted(mode_counts.items())),
        "unique_color_count_histogram": {
            str(key): value for key, value in sorted(unique_color_counts.items())
        },
        "background_value_histogram": {
            key: value for key, value in sorted(background_counts.items())
        },
        "foreground_ratio": ratio_summary,
        "issues": {
            "unreadable_masks": unreadable,
            "high_color_masks": high_color_masks,
        },
        "profiles": profiles,
    }


def write_mask_semantics_report(report: Mapping[str, Any], output_path: str | Path) -> Path:
    """Persist a mask-semantics report without touching source annotations."""

    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(dict(report), indent=2), encoding="utf-8")
    temporary.replace(destination)
    return destination
