"""
Mapillary API client.

Implements the minimal surface required by the collector to:
  - Search nearby images by (lat, lon, radius).
  - Download image bytes given a Mapillary thumbnail URL.

Reference: https://www.mapillary.com/developer/api-documentation
"""

from __future__ import annotations

import logging
import time
from typing import Any, Iterable, List, Optional

import requests

LOGGER = logging.getLogger("mapillary_collector")

GRAPH_BASE_URL = "https://graph.mapillary.com"
HTTP_TIMEOUT = (5, 30)
HTTP_SESSION = requests.Session()
RETRYABLE_HTTP_STATUS = {429, 500, 502, 503, 504}
MAX_RETRIES = 2
RETRY_BACKOFF_BASE_S = 0.6

# Valid thumb field names provided by the Mapillary Graph API.
VALID_RESOLUTIONS = ("256", "1024", "2048", "original")

_LAST_ERROR: Optional[str] = None


def _set_error(msg: Optional[str]) -> None:
    global _LAST_ERROR
    _LAST_ERROR = msg


def get_last_mapillary_error() -> Optional[str]:
    return _LAST_ERROR


def _thumb_field(resolution: str) -> str:
    key = str(resolution or "1024").strip().lower()
    if key not in VALID_RESOLUTIONS:
        key = "1024"
    return f"thumb_{key}_url"


def _http_get(url: str, params: Optional[dict] = None, headers: Optional[dict] = None) -> Optional[requests.Response]:
    last_err: Optional[Exception] = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = HTTP_SESSION.get(url, params=params, headers=headers, timeout=HTTP_TIMEOUT)
        except requests.exceptions.RequestException as exc:
            last_err = exc
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_BASE_S * (2 ** attempt))
                continue
            _set_error(f"Mapillary network error: {exc}")
            LOGGER.error("Mapillary network error: %s", exc)
            return None

        if resp.status_code in RETRYABLE_HTTP_STATUS and attempt < MAX_RETRIES:
            time.sleep(RETRY_BACKOFF_BASE_S * (2 ** attempt))
            continue
        return resp

    _set_error(f"Mapillary request failed before response: {last_err}")
    return None


def search_images_near_point(
    lat: float,
    lon: float,
    access_token: str,
    radius: float = 10.0,
    resolution: str = "1024",
    is_pano: Optional[bool] = None,
    limit: int = 10,
    start_captured_at: Optional[str] = None,
    end_captured_at: Optional[str] = None,
) -> List[dict]:
    """Return a list of image metadata records near the given point.

    Each record contains at least: id, geometry (lon, lat), compass_angle,
    captured_at, is_pano, and a downloadable thumbnail URL keyed as
    ``thumb_url`` (resolved from the requested resolution).
    """
    access_token = (access_token or "").strip()
    if not access_token:
        _set_error("Mapillary access token is missing.")
        return []

    thumb_field = _thumb_field(resolution)
    # Radius docs: default 10m, max 25m.
    safe_radius = max(1.0, min(25.0, float(radius)))

    fields = [
        "id",
        "geometry",
        "compass_angle",
        "captured_at",
        "is_pano",
        thumb_field,
    ]

    params: dict[str, Any] = {
        "access_token": access_token,
        "lat": float(lat),
        "lng": float(lon),
        "radius": safe_radius,
        "limit": max(1, min(100, int(limit))),
        "fields": ",".join(fields),
    }
    if is_pano is True:
        params["is_pano"] = "true"
    elif is_pano is False:
        params["is_pano"] = "false"
    if start_captured_at:
        params["start_captured_at"] = start_captured_at
    if end_captured_at:
        params["end_captured_at"] = end_captured_at

    resp = _http_get(f"{GRAPH_BASE_URL}/images", params=params)
    if resp is None:
        return []

    if resp.status_code != 200:
        # Try to extract a useful error message from the JSON body.
        try:
            payload = resp.json()
            err = (
                payload.get("error", {}).get("message")
                if isinstance(payload, dict) else None
            )
        except Exception:
            err = None
        msg = err or f"Mapillary /images returned HTTP {resp.status_code}."
        _set_error(msg)
        LOGGER.error(msg)
        return []

    try:
        data = resp.json().get("data", [])
    except Exception as exc:
        _set_error(f"Mapillary response parse error: {exc}")
        return []

    results: List[dict] = []
    for item in data if isinstance(data, list) else []:
        if not isinstance(item, dict):
            continue
        geom = item.get("geometry") or {}
        coords = geom.get("coordinates") if isinstance(geom, dict) else None
        thumb_url = item.get(thumb_field)
        if not thumb_url:
            continue

        out: dict[str, Any] = {
            "id": item.get("id"),
            "thumb_url": thumb_url,
            "resolution": str(resolution),
            "is_pano": bool(item.get("is_pano", False)),
            "compass_angle": item.get("compass_angle"),
            "captured_at": item.get("captured_at"),
        }
        if isinstance(coords, list) and len(coords) >= 2:
            out["lon"] = float(coords[0])
            out["lat"] = float(coords[1])
        results.append(out)

    _set_error(None)
    return results


def download_image_bytes(url: str) -> Optional[bytes]:
    """Fetch the raw image bytes from a Mapillary thumbnail URL.

    Mapillary thumb URLs are signed CDN links – no extra auth is needed.
    """
    if not url:
        _set_error("Missing Mapillary image URL.")
        return None
    resp = _http_get(url)
    if resp is None:
        return None
    if resp.status_code != 200:
        _set_error(f"Mapillary image download failed: HTTP {resp.status_code}")
        return None

    ctype = resp.headers.get("Content-Type", "")
    if not ctype.startswith("image/"):
        _set_error("Mapillary image download did not return an image payload.")
        return None

    _set_error(None)
    return resp.content


def verify_access_token(access_token: str) -> tuple[bool, Optional[str]]:
    """Cheap validation by running an empty-ish query.

    Returns (ok, error_message).
    """
    access_token = (access_token or "").strip()
    if not access_token:
        return False, "Empty Mapillary access token."

    # Mapillary returns 200 with empty data for an unlikely bbox;
    # an invalid token instead returns 401/403.
    resp = _http_get(
        f"{GRAPH_BASE_URL}/images",
        params={
            "access_token": access_token,
            "bbox": "0,0,0.001,0.001",
            "fields": "id",
            "limit": 1,
        },
    )
    if resp is None:
        return False, get_last_mapillary_error() or "Failed to reach Mapillary."
    if resp.status_code in (200, 400):
        # 400 can happen for bbox limits; treat as token ok.
        return True, None
    if resp.status_code in (401, 403):
        return False, "Mapillary rejected the access token."
    return False, f"Mapillary unexpected HTTP {resp.status_code}."


__all__: Iterable[str] = (
    "search_images_near_point",
    "download_image_bytes",
    "verify_access_token",
    "get_last_mapillary_error",
    "VALID_RESOLUTIONS",
)
