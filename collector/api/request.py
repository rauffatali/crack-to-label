from __future__ import annotations

import os
import time
import requests
import logging

from dotenv import load_dotenv

from collector.config.config import *

load_dotenv()

HTTP_TIMEOUT = (5, 20)
HTTP_SESSION = requests.Session()
RETRYABLE_HTTP_STATUS = {429, 500, 502, 503, 504}
MAX_RETRIES = 2
RETRY_BACKOFF_BASE_S = 0.6
LOGGER = logging.getLogger('street_view_collector')

_LAST_STREET_VIEW_ERROR = None


def _set_last_street_view_error(message):
    global _LAST_STREET_VIEW_ERROR
    _LAST_STREET_VIEW_ERROR = message


def get_last_street_view_error():
    return _LAST_STREET_VIEW_ERROR


def get_street_view_image(
    latitude, 
    longitude, 
    pitch=DEFAULT_PITCH, 
    fov=DEFAULT_FOV, 
    heading=DEFAULT_HEADING,
    width=IMAGE_WIDTH,
    height=IMAGE_HEIGHT,
    scale=DEFAULT_SCALE):
    """
    Fetch a street view image for the given coordinates and parameters.
    Args:
        latitude, longitude: Location coordinates
        pitch: Camera pitch angle (-90 to 90 degrees)
        fov: Field of view (0 to 120 degrees)
        heading: Direction to face (0-360 degrees)
    Returns:
        bytes or None: Image content if successful, None if failed
    """
    LOGGER.debug(
        "Fetching street view image at (%s, %s), pitch=%s, fov=%s, heading=%s, size=%sx%s, scale=%s",
        latitude,
        longitude,
        pitch,
        fov,
        heading,
        width,
        height,
        scale,
    )
    
    api_key = os.getenv("GOOGLE_MAPS_API_KEY")
    if not api_key:
        msg = "GOOGLE_MAPS_API_KEY is missing."
        _set_last_street_view_error(msg)
        LOGGER.error(msg)
        return None
    
    try:
        width = int(width)
        height = int(height)
        scale = int(scale)
    except (TypeError, ValueError):
        msg = "Invalid image size or scale values."
        _set_last_street_view_error(msg)
        LOGGER.error(msg)
        return None

    if width < 1 or width > 640 or height < 1 or height > 640:
        msg = "Image width and height must be between 1 and 640."
        _set_last_street_view_error(msg)
        LOGGER.error(msg)
        return None

    if scale not in (1, 2):
        msg = "Image scale must be 1 or 2."
        _set_last_street_view_error(msg)
        LOGGER.error(msg)
        return None

    params = {
        "size": f"{width}x{height}",
        "scale": scale,
        "location": f"{latitude},{longitude}",
        "heading": heading,
        "pitch": pitch,
        "fov": fov,
        "source": "outdoor",
        "key": api_key,
        "return_error_code": "true",
    }

    response = None
    last_network_error = None

    for attempt in range(MAX_RETRIES + 1):
        try:
            response = HTTP_SESSION.get(API_BASE_URL, params=params, timeout=HTTP_TIMEOUT)
        except requests.exceptions.RequestException as e:
            last_network_error = e
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_BASE_S * (2 ** attempt))
                continue
            msg = f"Network error while requesting Street View: {e}"
            _set_last_street_view_error(msg)
            LOGGER.error(msg)
            return None

        if response.status_code in RETRYABLE_HTTP_STATUS and attempt < MAX_RETRIES:
            time.sleep(RETRY_BACKOFF_BASE_S * (2 ** attempt))
            continue

        break

    if response is None:
        msg = f"Street View request failed before response: {last_network_error}"
        _set_last_street_view_error(msg)
        LOGGER.error(msg)
        return None

    if response.status_code != 200:
        code = response.status_code
        if code == 403:
            msg = "Street View API authorization failed (check API key, billing, API restrictions)."
        elif code == 404:
            msg = "No Street View imagery available for this location."
        elif code == 429:
            msg = "Street View quota/rate limit exceeded."
        elif code == 400:
            msg = "Invalid Street View request parameters."
        else:
            msg = f"Street View request failed with HTTP {code}."

        _set_last_street_view_error(msg)
        LOGGER.error(msg)
        return None

    content_type = response.headers.get("Content-Type", "")
    if not content_type.startswith("image/"):
        msg = "Street View response was not an image."
        _set_last_street_view_error(msg)
        LOGGER.error(msg)
        return None

    _set_last_street_view_error(None)
    LOGGER.debug("Successfully fetched street view image")
    return response.content
