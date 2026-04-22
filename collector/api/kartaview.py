"""
KartaView / OpenStreetCam API client.

Implements the minimal surface required by the collector to:
  - Search nearby photos by (lat, lon, radius) using the public v2 endpoint.
  - Download photo bytes from the storage URLs returned by the API.

KartaView's public imagery endpoints do not require authentication, but an
optional access_token can be supplied (used for user-specific operations).

The v1 ``/1.0/list/nearby-photos/`` endpoint was deprecated in late 2023 and
now consistently returns HTTP 400 with apiCode 690 ("An unexpected server
error has occurred"). This client targets the current v2 photo endpoint:
``GET https://api.openstreetcam.org/2.0/photo/?lat=...&lng=...&zoomLevel=...``

References:
  - https://kartaview.org/doc/photos
  - https://kartaview.org/doc/api-response
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Iterable, List, Optional

import requests

LOGGER = logging.getLogger("kartaview_collector")

# v2 photo endpoint: supports lat/lng/zoomLevel location search and returns
# ``{status, result: {data: [...], pagination: {...}}}``.
PHOTOS_V2_URL = "https://api.openstreetcam.org/2.0/photo/"
# Fallback base URL used when photos only expose a relative ``filepath``.
STORAGE_BASE_URL = "https://storage.openstreetcam.org/files/photo/"

HTTP_TIMEOUT = (5, 30)
HTTP_SESSION = requests.Session()
HTTP_SESSION.headers.update({
    "User-Agent": "crack-to-label-collector/1.0",
    "Accept": "application/json",
})
RETRYABLE_HTTP_STATUS = {429, 500, 502, 503, 504}
MAX_RETRIES = 2
RETRY_BACKOFF_BASE_S = 0.6

VALID_RESOLUTIONS = ("thumbnail", "large", "original")

# KartaView zoom→approximate accepted radius (metres). Higher zoom narrows the
# spatial query; we pick a zoom that comfortably covers the requested radius
# and then post-filter by haversine distance so users keep pixel-accurate
# control over their capture radius.
#
# NOTE: The server times out on very high zoom levels (18-20) in areas with
# sparse coverage, so we lean conservative and expand the spatial window –
# post-filtering guarantees we never return photos outside the requested
# radius anyway.
_ZOOM_LEVELS: tuple[tuple[int, float], ...] = (
    (17, 50.0),
    (16, 150.0),
    (15, 400.0),
    (14, 1000.0),
    (13, 2000.0),
    (12, 5000.0),
)

_LAST_ERROR: Optional[str] = None


def _set_error(msg: Optional[str]) -> None:
    global _LAST_ERROR
    _LAST_ERROR = msg


def get_last_kartaview_error() -> Optional[str]:
    return _LAST_ERROR


def _http_request(
    method: str,
    url: str,
    params: Optional[dict] = None,
    data: Optional[dict] = None,
) -> Optional[requests.Response]:
    last_err: Optional[Exception] = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = HTTP_SESSION.request(
                method=method,
                url=url,
                params=params,
                data=data,
                timeout=HTTP_TIMEOUT,
            )
        except requests.exceptions.RequestException as exc:
            last_err = exc
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_BASE_S * (2 ** attempt))
                continue
            _set_error(f"KartaView network error: {exc}")
            LOGGER.error("KartaView network error: %s", exc)
            return None

        if resp.status_code in RETRYABLE_HTTP_STATUS and attempt < MAX_RETRIES:
            time.sleep(RETRY_BACKOFF_BASE_S * (2 ** attempt))
            continue
        return resp

    _set_error(f"KartaView request failed before response: {last_err}")
    return None


def _pick_zoom_level(radius_m: float) -> int:
    """Select a zoomLevel whose accepted radius is >= ``radius_m``."""
    for zoom, accepted in _ZOOM_LEVELS:
        if accepted >= radius_m:
            return zoom
    return _ZOOM_LEVELS[-1][0]


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _expand_sizeprefix(url_or_path: str, prefix: str) -> str:
    """Replace the ``{{sizeprefix}}``/``[[sizeprefix]]`` placeholder with
    ``prefix`` (e.g. ``th`` / ``lth`` / ``proc``).

    The live API response uses ``{{sizeprefix}}`` with curly braces while the
    published docs show ``[[sizeprefix]]`` – we handle both. When ``prefix``
    is empty (original), we also collapse the leftover ``//`` that marks the
    missing size directory.
    """
    if not isinstance(url_or_path, str) or not url_or_path:
        return url_or_path
    result = url_or_path.replace("{{sizeprefix}}", prefix).replace("[[sizeprefix]]", prefix)
    if prefix == "":
        scheme_idx = result.find("://")
        head = result[: scheme_idx + 3] if scheme_idx >= 0 else ""
        tail = result[scheme_idx + 3 :] if scheme_idx >= 0 else result
        tail = tail.replace("//", "/")
        result = head + tail
    return result


def _pick_photo_url(photo: dict, resolution: str) -> Optional[str]:
    """Extract the best downloadable URL for a photo record.

    The v2 ``/photo/`` response exposes several URL variants:
      * ``imageLthUrl`` / ``imageProcUrl`` – KartaView CDN URLs that proxy
        and resize on demand. These are the most reliable source because
        the direct storage origins return 404 for many older photos.
      * ``fileurlTh`` / ``fileurlLTh`` / ``fileurlProc`` – direct-storage
        URLs with the size prefix already expanded.
      * ``fileurl`` / ``filepath`` – still contain the ``{{sizeprefix}}``
        placeholder and need expansion.

    We try CDN URLs first, then the direct-storage variants, then fall back
    to expanding the placeholder in ``fileurl`` / ``filepath``.
    """
    res = str(resolution or "large").lower()
    priority: dict[str, tuple[str, ...]] = {
        "thumbnail": (
            "imageLthUrl", "fileurlTh", "fileurlLTh", "imageProcUrl",
            "fileurlProc", "fileurl",
        ),
        "large": (
            "imageLthUrl", "fileurlLTh", "imageProcUrl", "fileurlProc",
            "fileurlTh", "fileurl",
        ),
        "original": (
            "imageProcUrl", "fileurlProc", "imageLthUrl", "fileurlLTh",
            "fileurl", "fileurlTh",
        ),
    }
    keys = priority.get(res, priority["large"])
    size_prefix = {"thumbnail": "th", "large": "lth", "original": "proc"}.get(res, "lth")

    for key in keys:
        raw = photo.get(key)
        if not isinstance(raw, str) or not raw.strip():
            continue
        candidate = raw.strip()
        if "{{sizeprefix}}" in candidate or "[[sizeprefix]]" in candidate:
            candidate = _expand_sizeprefix(candidate, size_prefix)
        if candidate.startswith("http://") or candidate.startswith("https://"):
            return candidate
        # Relative path — attach the KartaView storage base.
        return STORAGE_BASE_URL + candidate.lstrip("/")

    # Last-ditch fallback: build a URL from the ``filepath`` field directly.
    filepath = photo.get("filepath")
    if isinstance(filepath, str) and filepath.strip():
        expanded = _expand_sizeprefix(filepath.strip(), size_prefix)
        return STORAGE_BASE_URL + expanded.lstrip("/")
    return None


def _coerce_float(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def search_photos_near_point(
    lat: float,
    lon: float,
    radius: float = 25.0,
    access_token: Optional[str] = None,
    resolution: str = "large",
    limit: int = 20,
    date: Optional[str] = None,
    external_user_id: Optional[str] = None,
) -> List[dict]:
    """Return a list of photo metadata records near the given point.

    Uses the KartaView v2 ``/photo/`` endpoint with a computed ``zoomLevel``
    and post-filters by haversine distance to respect the requested radius.

    Each record contains: id, sequence_id, lat, lon, heading, captured_at,
    and a downloadable ``thumb_url`` keyed by the requested resolution.
    """
    radius_m = float(max(1.0, min(5000.0, radius)))
    items_per_page = max(1, min(150, int(limit)))
    zoom_level = _pick_zoom_level(radius_m)

    params: dict[str, Any] = {
        "lat": float(lat),
        "lng": float(lon),
        "zoomLevel": zoom_level,
        "itemsPerPage": items_per_page,
        "page": 1,
    }
    if date:
        params["date"] = str(date)
    if external_user_id:
        params["externalUserId"] = str(external_user_id)
    if access_token:
        params["access_token"] = str(access_token)

    resp = _http_request("GET", PHOTOS_V2_URL, params=params)
    if resp is None:
        return []

    if resp.status_code != 200:
        _set_error(f"KartaView photo search returned HTTP {resp.status_code}.")
        LOGGER.error(
            "KartaView photo search HTTP %s: %s",
            resp.status_code,
            (resp.text or "")[:300],
        )
        return []

    try:
        body = resp.json()
    except Exception as exc:
        _set_error(f"KartaView response parse error: {exc}")
        return []

    api_code = None
    if isinstance(body, dict) and isinstance(body.get("status"), dict):
        api_code = body["status"].get("apiCode")
    if api_code is not None and int(api_code) not in (600, 601, 602):
        msg = body["status"].get("apiMessage") if isinstance(body.get("status"), dict) else None
        _set_error(f"KartaView apiCode {api_code}: {msg or 'unknown error'}")
        LOGGER.error("KartaView apiCode %s: %s", api_code, msg)
        return []

    raw_items: List[Any] = []
    if isinstance(body, dict):
        result = body.get("result")
        if isinstance(result, dict) and isinstance(result.get("data"), list):
            raw_items = result["data"]
        elif isinstance(body.get("currentPageItems"), list):
            # Legacy shape — kept as a defensive fallback.
            raw_items = body["currentPageItems"]

    out: List[dict] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        item_lat = _coerce_float(item.get("lat"))
        item_lon = _coerce_float(item.get("lng")) or _coerce_float(item.get("lon"))
        # Enforce the user-facing radius (zoom is coarse-grained).
        if item_lat is not None and item_lon is not None:
            dist = _haversine_m(float(lat), float(lon), item_lat, item_lon)
            if dist > radius_m:
                continue
        url = _pick_photo_url(item, resolution)
        if not url:
            continue
        out.append({
            "id": item.get("id"),
            "sequence_id": item.get("sequenceId") or item.get("sequence_id"),
            "thumb_url": url,
            "resolution": str(resolution),
            "lat": item_lat,
            "lon": item_lon,
            "heading": _coerce_float(item.get("heading")),
            "captured_at": item.get("shotDate") or item.get("dateAdded"),
            "field_of_view": _coerce_float(item.get("fieldOfView")),
        })

    _set_error(None)
    return out


def download_image_bytes(url: str) -> Optional[bytes]:
    """Download raw image bytes from a KartaView photo URL."""
    if not url:
        _set_error("Missing KartaView image URL.")
        return None
    resp = _http_request("GET", url)
    if resp is None:
        return None
    if resp.status_code != 200:
        _set_error(f"KartaView image download failed: HTTP {resp.status_code}")
        return None

    ctype = resp.headers.get("Content-Type", "")
    if not ctype.startswith("image/"):
        _set_error("KartaView image download did not return an image payload.")
        return None

    _set_error(None)
    return resp.content


def verify_access_token(access_token: str) -> tuple[bool, Optional[str]]:
    """Best-effort validation – KartaView accepts public reads, so an empty
    token is considered OK (the collector will operate in unauthenticated
    mode). With a token, we ping a low-cost location that always has
    coverage so we can confirm the server accepts the call."""
    access_token = (access_token or "").strip()
    if not access_token:
        return True, None
    params: dict[str, Any] = {
        "lat": 52.5200,
        "lng": 13.4050,  # Berlin centre – stable KartaView coverage.
        "zoomLevel": 18,
        "itemsPerPage": 1,
        "page": 1,
        "access_token": access_token,
    }
    resp = _http_request("GET", PHOTOS_V2_URL, params=params)
    if resp is None:
        return False, get_last_kartaview_error() or "Failed to reach KartaView."
    if resp.status_code == 200:
        return True, None
    return False, f"KartaView unexpected HTTP {resp.status_code}."


__all__: Iterable[str] = (
    "search_photos_near_point",
    "download_image_bytes",
    "verify_access_token",
    "get_last_kartaview_error",
    "VALID_RESOLUTIONS",
)
