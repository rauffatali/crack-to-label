from typing import Optional, Tuple

import time
import requests
from math import sin, cos, sqrt, atan2, radians

_GEOCODE_CACHE = {}
_REVERSE_GEOCODE_CACHE = {}
_MAX_CACHE_ITEMS = 512

HTTP_TIMEOUT = (5, 20)  # connect timeout, read timeout
HTTP_SESSION = requests.Session()
HTTP_SESSION.headers.update({"User-Agent": "street_view_collector"})

RETRYABLE_HTTP_STATUS = {429, 500, 502, 503, 504}
MAX_RETRIES = 2
RETRY_BACKOFF_BASE_S = 0.5


class GeocodingError(Exception):
    """Exception raised for geocoding errors"""
    pass


def _http_get_with_retry(url: str, params: dict):
    last_error = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            response = HTTP_SESSION.get(url, params=params, timeout=HTTP_TIMEOUT)
            if response.status_code in RETRYABLE_HTTP_STATUS and attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_BASE_S * (2 ** attempt))
                continue
            response.raise_for_status()
            return response
        except requests.exceptions.RequestException as e:
            last_error = e
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_BACKOFF_BASE_S * (2 ** attempt))
                continue
            raise GeocodingError(f"HTTP request failed: {e}") from e

    raise GeocodingError(f"HTTP request failed: {last_error}")


def _cache_put(cache, key, value):
    if key not in cache and len(cache) >= _MAX_CACHE_ITEMS:
        cache.pop(next(iter(cache)))
    cache[key] = value


def _normalize_address(address: str) -> str:
    return " ".join(address.strip().lower().split())


def _normalize_coords(lat: float, lon: float):
    return (round(float(lat), 6), round(float(lon), 6))


def calculate_distance(lat1, lon1, lat2, lon2):
    """
    Calculate the distance between two points using the Haversine formula.
    Returns distance in meters.
    """
    R = 6371000  # Earth's radius in meters

    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * atan2(sqrt(a), sqrt(1-a))
    distance = R * c
    
    return distance

def calculate_next_point(lat, lon, target_lat, target_lon, interval):
    """
    Calculate the next point along the path with the specified interval.
    Returns (next_lat, next_lon, reached_end)
    """
    # Calculate total distance to target
    total_distance = calculate_distance(lat, lon, target_lat, target_lon)
    
    if total_distance <= interval:
        return target_lat, target_lon, True
    
    # Calculate the fraction of the distance to move
    fraction = interval / total_distance
    
    # Calculate the next point
    next_lat = lat + (target_lat - lat) * fraction
    next_lon = lon + (target_lon - lon) * fraction
    
    return next_lat, next_lon, False

def geocode_address(address: str) -> Optional[Tuple[float, float]]:
    """Convert address to coordinates using Nominatim API directly.
    
    Args:
        address (str): The address to geocode
        
    Returns:
        tuple: A tuple of (latitude, longitude) if successful, None otherwise
        
    Raises:
        GeocodingError: If there is an error during geocoding
    """
    cache_key = _normalize_address(address)
    if cache_key in _GEOCODE_CACHE:
        return _GEOCODE_CACHE[cache_key]
    
    try:
        response = _http_get_with_retry(
            "https://nominatim.openstreetmap.org/search",
            {
                "q": address,
                "format": "json",
                "limit": 1,
            },
        )
        
        results = response.json()
        if results:
            coords = (float(results[0]['lat']), float(results[0]['lon']))
            _cache_put(_GEOCODE_CACHE, cache_key, coords)
            return coords
            
    except Exception as e:
        raise GeocodingError(f"Failed to geocode address: {str(e)}")
        
    _cache_put(_GEOCODE_CACHE, cache_key, None)
    return None

def reverse_geocode(lat: float, lon: float) -> Optional[str]:
    """Convert coordinates to address using Nominatim API directly"""
    cache_key = _normalize_coords(lat, lon)
    if cache_key in _REVERSE_GEOCODE_CACHE:
        return _REVERSE_GEOCODE_CACHE[cache_key]
    
    try:        
        response = _http_get_with_retry(
            "https://nominatim.openstreetmap.org/reverse",
            {
                "lat": lat,
                "lon": lon,
                "format": "json",
            },
        )
        
        result = response.json()
        if 'address' in result:
            # Try to get the most specific address component
            address = result['address']
            for key in ['road', 'street', 'suburb', 'city_district', 'city']:
                if key in address:
                    value = address[key]
                    _cache_put(_REVERSE_GEOCODE_CACHE, cache_key, value)
                    return value
                    
    except Exception as e:
        raise GeocodingError(f"Failed to reverse geocode: {str(e)}")
        
    _cache_put(_REVERSE_GEOCODE_CACHE, cache_key, None)
    return None

def set_default_position(map_widget):
    """Set default map position to Paris"""
    map_widget.set_position(48.8566, 2.3522)  # Paris
    map_widget.set_zoom(12)

def focus_map_on_location(map_widget, city, country):
    """Focus the map on the specified location with better error handling"""
    try:
        location = f"{city}, {country}" if city and country else None
        if location:
            coords = geocode_address(location)
            if coords:
                map_widget.set_position(*coords)
                map_widget.set_zoom(12)
                return None  # Return None when successful
            else:
                set_default_position(map_widget)
                return ("Invalid Location",
                        f"Could not find location: {city}, {country}\nDefaulting to Paris.")
        else:
            set_default_position(map_widget)
            return ("Location Not Found",
                    f"Please provide both city and country.\nDefaulting to Paris.")
            
    except GeocodingError as e:
        set_default_position(map_widget)
        return ("Geocoding Error",
                f"Error finding location: {str(e)}\nDefaulting to Paris.")
        
    except Exception as e:
        set_default_position(map_widget)
        return ("Error",
                f"Unexpected error: {str(e)}\nDefaulting to Paris.")