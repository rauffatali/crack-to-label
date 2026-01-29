from __future__ import annotations

from typing import Any, Optional

from datetime import datetime
from PIL import Image
from PIL.ExifTags import TAGS, GPSTAGS, IFD
from functools import lru_cache


def get_exif_orientation(image: Image.Image) -> int:
    """
    Get the EXIF orientation value from an image.
    
    Args:
        image (PIL.Image): The image to check.
        
    Returns:
        int: Orientation value (1-8), default 1 (normal).
    """
    exif = image.getexif()
    return exif.get(0x0112, 1)


def apply_exif_orientation(image: Image.Image, orientation: int) -> Image.Image:
    """
    Apply a specific EXIF orientation transformation to an image.
    
    Args:
        image (PIL.Image): The image to transform.
        orientation (int): The EXIF orientation value (1-8).
        
    Returns:
        PIL.Image: The transformed image.
    """
    if orientation > 1:
        method = {
            2: Image.FLIP_LEFT_RIGHT,
            3: Image.ROTATE_180,
            4: Image.FLIP_TOP_BOTTOM,
            5: Image.TRANSPOSE,
            6: Image.ROTATE_270,
            7: Image.TRANSVERSE,
            8: Image.ROTATE_90,
        }.get(orientation)
        if method is not None:
            return image.transpose(method)
    return image


def exif_transpose(image: Image.Image) -> Image.Image:
    """
    Transpose a PIL image accordingly if it has an EXIF Orientation tag.

    Args:
        image (PIL.Image): The image to transpose.

    Returns:
        PIL.Image: The transposed image.
    """
    orientation = get_exif_orientation(image)
    if orientation > 1:
        image = apply_exif_orientation(image, orientation)
        exif = image.getexif()
        if 0x0112 in exif:
            del exif[0x0112]
            image.info["exif"] = exif.tobytes()
    return image


def convert_gps_to_decimal(gps_value: Any, ref_value: Optional[str] = None) -> Optional[float]:
    """Convert GPS coordinates to decimal degrees from various formats."""
    try:
        if isinstance(gps_value, (int, float)):
            result = float(gps_value)
        
        elif isinstance(gps_value, str):
            # formats like "36°18'19.7298\"N"
            import re
            if '°' in gps_value:
                # DMS string format
                dms_match = re.match(r'(\d+)°(\d+)\'([0-9.]+)"?', gps_value)
                if dms_match:
                    d, m, s = map(float, dms_match.groups())
                    result = d + m/60 + s/3600
                else:
                    result = float(gps_value.replace('°', '.').replace('\'', '.').replace('"', ''))
            else:
                result = float(gps_value)
        
        elif isinstance(gps_value, (tuple, list)):
            if len(gps_value) == 3:
                # DMS format: (degrees, minutes, seconds)
                d, m, s = gps_value
                if isinstance(d, (tuple, list)) and len(d) == 2:
                    # Rational format: ((d_num, d_den), (m_num, m_den), (s_num, s_den))
                    result = d[0]/d[1] + m[0]/m[1]/60 + s[0]/s[1]/3600
                else:
                    # Decimal format: (degrees, minutes, seconds) as floats
                    result = float(d) + float(m)/60 + float(s)/3600
            elif len(gps_value) == 2:
                # Simple DMS without seconds: (degrees, minutes)
                d, m = gps_value
                result = float(d) + float(m)/60
            else:
                return None
        else:
            return None
        
        if ref_value: # hemisphere reference
            if ref_value.upper() in ['S', 'W']:
                result = -result
        
        return result
        
    except (ValueError, TypeError, IndexError, AttributeError) as e:
        print(f"Error converting GPS {gps_value}: {e}")
        return None


@lru_cache(maxsize=256)
def _reverse_geocode_country_cached(lat_key: float, lon_key: float, timeout: float) -> Optional[str]:
    from geopy.geocoders import Nominatim

    geolocator = Nominatim(user_agent="geoapirequests", timeout=timeout)
    try:
        location = geolocator.reverse(f"{lat_key},{lon_key}", language="en")
        if location and getattr(location, "raw", None):
            return location.raw.get("address", {}).get("country")
        return None
    except Exception as e:
        print(f"Error getting country from GPS: {e}")
        return None


def get_country_from_gps(lat: float, lon: float, timeout: float = 2.0) -> Optional[str]:
    """Get the country from GPS coordinates."""
    if lat is None or lon is None:
        return None

    lat_key = round(lat, 5)
    lon_key = round(lon, 5)
    return _reverse_geocode_country_cached(lat_key, lon_key, timeout)


def get_exif_metadata(image: Image.Image, lookup_country: bool = False, geocode_timeout: float = 2.0) -> dict:
    """Return a friendly-named subset of the image's EXIF data."""
    exif = image.getexif()
    if not exif:
        return {}
        
    base_data = {TAGS.get(k, k): v for k, v in exif.items()}
    
    other_data = {}
    for ifd_id in IFD:
        other_data[ifd_id.name] = {}
        try:
            ifd = exif.get_ifd(ifd_id)

            if ifd_id == IFD.GPSInfo:
                resolve = GPSTAGS
            else:
                resolve = TAGS

            for k, v in ifd.items():
                tag = resolve.get(k, k)
                other_data[ifd_id.name][tag] = v
        except KeyError:
            pass

    make  = base_data.get("Make")
    model = base_data.get("Model")
    taken = base_data.get("DateTime")
    taken_date = None
    if taken:
        try:
            if isinstance(taken, bytes):
                taken = taken.decode(errors="ignore")
            taken_date = datetime.strptime(str(taken), "%Y:%m:%d %H:%M:%S").date()
        except (ValueError, TypeError):
            taken_date = None

    focal = other_data.get("Exif").get("FocalLength")
    if focal and hasattr(focal, "numerator"):
        focal = round(focal.numerator / focal.denominator, 2)

    lat = lon = None
    if "GPSInfo" in other_data:
        try:
            gps = other_data["GPSInfo"]
            lat = convert_gps_to_decimal(gps["GPSLatitude"], gps["GPSLatitudeRef"])
            lon = convert_gps_to_decimal(gps["GPSLongitude"], gps["GPSLongitudeRef"])
            altitude = gps.get("GPSAltitude")
            if altitude is not None:
                if isinstance(altitude, (tuple, list)) and len(altitude) == 2:
                    alt_value = altitude[0] / altitude[1]
                else:
                    alt_value = float(altitude)
                
                # GPSAltitudeRef: 0 = above sea level, 1 = below sea level
                if gps.get("GPSAltitudeRef") == 1:
                    alt_value = -alt_value

        except Exception:
            pass

    country = get_country_from_gps(lat, lon, timeout=geocode_timeout) if lookup_country else None

    return {
        "make": make,
        "model": model,
        "taken": taken_date,
        "focal": focal,
        "lat": lat,
        "lon": lon,
        "country": country,
    }