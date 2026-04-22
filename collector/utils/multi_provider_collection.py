"""
Multi-provider route-based image collection.

Provides route sampling utilities used by Mapillary and KartaView providers.
Google Street View continues to use the native ``collect_road_images``
pipeline because the API synthesises images from virtual parameters; both
Mapillary and KartaView instead discover pre-captured imagery near sampled
points along the route.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Callable, Optional

from collector.api.mapillary import (
    download_image_bytes as mapillary_download,
    get_last_mapillary_error,
    search_images_near_point as mapillary_search,
)
from collector.api.kartaview import (
    download_image_bytes as kartaview_download,
    get_last_kartaview_error,
    search_photos_near_point as kartaview_search,
)
from collector.config.config import SAVE_FORMAT
from collector.utils.geo_utils import calculate_distance, calculate_next_point
from collector.utils.image_utils import save_image

LOGGER = logging.getLogger("multi_provider_collection")


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _default_filename(provider: str, lat: float, lon: float) -> str:
    return f"{provider}_{lat:.6f}_{lon:.6f}_{_timestamp()}.{SAVE_FORMAT}"


def collect_from_mapillary(
    *,
    access_token: str,
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
    interval: float = 10.0,
    radius: float = 10.0,
    resolution: str = "1024",
    is_pano: Optional[bool] = None,
    start_captured_at: Optional[str] = None,
    end_captured_at: Optional[str] = None,
    max_images: int = 0,
    progress_callback: Optional[Callable[[float], None]] = None,
    output_path_callback: Optional[Callable[[str], str]] = None,
    should_stop_callback: Optional[Callable[[], bool]] = None,
) -> dict:
    """Walk the start→end line, downloading pre-captured Mapillary images near
    each sampled point. Each image is saved through ``output_path_callback``.
    """
    if not access_token:
        raise RuntimeError("Mapillary access token is required.")

    total_images = 0
    stopped = False
    seen_ids: set[str] = set()

    current_lat, current_lon = start_lat, start_lon
    total_distance = max(1e-6, calculate_distance(start_lat, start_lon, end_lat, end_lon))

    LOGGER.info(
        "Mapillary collection %s,%s → %s,%s (interval=%sm, radius=%sm, res=%s)",
        start_lat, start_lon, end_lat, end_lon, interval, radius, resolution,
    )

    while True:
        if should_stop_callback and should_stop_callback():
            stopped = True
            break
        if max_images and total_images >= max_images:
            break

        results = mapillary_search(
            lat=current_lat,
            lon=current_lon,
            access_token=access_token,
            radius=radius,
            resolution=resolution,
            is_pano=is_pano,
            start_captured_at=start_captured_at,
            end_captured_at=end_captured_at,
            limit=10,
        )

        for item in results:
            item_id = str(item.get("id") or "")
            if not item_id or item_id in seen_ids:
                continue
            if should_stop_callback and should_stop_callback():
                stopped = True
                break

            data = mapillary_download(item.get("thumb_url") or "")
            if not data:
                err = get_last_mapillary_error() or "unknown error"
                LOGGER.warning("Mapillary download failed for %s: %s", item_id, err)
                continue

            base_filename = _default_filename("mapillary", current_lat, current_lon)
            path = output_path_callback(base_filename) if output_path_callback else base_filename
            save_image(data, path)
            seen_ids.add(item_id)
            total_images += 1
            break

        next_lat, next_lon, reached_end = calculate_next_point(
            current_lat, current_lon, end_lat, end_lon, interval,
        )

        if progress_callback:
            distance_covered = calculate_distance(start_lat, start_lon, current_lat, current_lon)
            progress_callback(min(1.0, distance_covered / total_distance))

        if reached_end:
            break
        current_lat, current_lon = next_lat, next_lon

    if progress_callback and not stopped:
        progress_callback(1.0)

    return {"stopped": stopped, "images_collected": total_images}


def collect_from_kartaview(
    *,
    access_token: Optional[str],
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
    interval: float = 10.0,
    radius: float = 25.0,
    resolution: str = "large",
    date: Optional[str] = None,
    max_images: int = 0,
    progress_callback: Optional[Callable[[float], None]] = None,
    output_path_callback: Optional[Callable[[str], str]] = None,
    should_stop_callback: Optional[Callable[[], bool]] = None,
) -> dict:
    """KartaView equivalent of ``collect_from_mapillary``. ``access_token``
    is optional – public imagery is freely accessible without a token."""
    total_images = 0
    stopped = False
    seen_ids: set[str] = set()

    current_lat, current_lon = start_lat, start_lon
    total_distance = max(1e-6, calculate_distance(start_lat, start_lon, end_lat, end_lon))

    LOGGER.info(
        "KartaView collection %s,%s → %s,%s (interval=%sm, radius=%sm, res=%s)",
        start_lat, start_lon, end_lat, end_lon, interval, radius, resolution,
    )

    while True:
        if should_stop_callback and should_stop_callback():
            stopped = True
            break
        if max_images and total_images >= max_images:
            break

        results = kartaview_search(
            lat=current_lat,
            lon=current_lon,
            radius=radius,
            access_token=access_token,
            resolution=resolution,
            limit=20,
            date=date,
        )

        for item in results:
            item_id = str(item.get("id") or "")
            if not item_id or item_id in seen_ids:
                continue
            if should_stop_callback and should_stop_callback():
                stopped = True
                break

            data = kartaview_download(item.get("thumb_url") or "")
            if not data:
                err = get_last_kartaview_error() or "unknown error"
                LOGGER.warning("KartaView download failed for %s: %s", item_id, err)
                continue

            base_filename = _default_filename("kartaview", current_lat, current_lon)
            path = output_path_callback(base_filename) if output_path_callback else base_filename
            save_image(data, path)
            seen_ids.add(item_id)
            total_images += 1
            break

        next_lat, next_lon, reached_end = calculate_next_point(
            current_lat, current_lon, end_lat, end_lon, interval,
        )

        if progress_callback:
            distance_covered = calculate_distance(start_lat, start_lon, current_lat, current_lon)
            progress_callback(min(1.0, distance_covered / total_distance))

        if reached_end:
            break
        current_lat, current_lon = next_lat, next_lon

    if progress_callback and not stopped:
        progress_callback(1.0)

    return {"stopped": stopped, "images_collected": total_images}


__all__ = (
    "collect_from_mapillary",
    "collect_from_kartaview",
)
