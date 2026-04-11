from random import uniform
from datetime import datetime

from collector.api import LOGGER, get_street_view_image, get_last_street_view_error
from collector.utils.image_utils import save_image
from collector.utils.geo_utils import (
    calculate_distance, calculate_next_point,
)
from collector.config.config import *

def collect_road_images(
    start_lat, 
    start_lon, 
    end_lat, 
    end_lon, 
    interval=DISTANCE_INTERVAL, 
    pitch_min=DEFAULT_PITCH, 
    pitch_max=DEFAULT_PITCH,
    fov_min=DEFAULT_FOV, 
    fov_max=DEFAULT_FOV,
    heading_min=DEFAULT_HEADING,
    heading_max=DEFAULT_HEADING,
    image_width=IMAGE_WIDTH,
    image_height=IMAGE_HEIGHT,
    scale=DEFAULT_SCALE,
    progress_callback=None,
    output_path_callback=None,
    should_stop_callback=None):
    """
    Collect road surface images between two points with specified interval.
    Args:
        start_lat, start_lon: Starting coordinates
        end_lat, end_lon: Ending coordinates
        interval: Distance between consecutive captures in meters
        pitch_min, pitch_max: Range for camera pitch angles
        fov_min, fov_max: Range for field of view
        heading_min, heading_max: Range for camera heading angles
        image_width, image_height: Requested Street View image size (max 640x640)
        scale: Street View scale multiplier (1 or 2)
        progress_callback: Optional callback function to report progress (0-1)
        output_path_callback: Optional callback that takes filename and returns full path
        should_stop_callback: Optional callback returning True when collection should stop early
    """
    current_lat, current_lon = start_lat, start_lon
    total_images = 0
    stopped = False
    
    # Calculate total distance to estimate progress
    total_distance = calculate_distance(start_lat, start_lon, end_lat, end_lon)
    distance_covered = 0
    
    LOGGER.info(f"Starting image collection from ({start_lat}, {start_lon}) to ({end_lat}, {end_lon})")
    LOGGER.info(f"Using interval of {interval} meters")
    LOGGER.info(f"Pitch range: {pitch_min}° to {pitch_max}°")
    LOGGER.info(f"FOV range: {fov_min}° to {fov_max}°")
    LOGGER.info(f"Heading range: {heading_min}° to {heading_max}°")
    LOGGER.info(f"Image request: {image_width}x{image_height} @ scale {scale}")
    
    try:
        while True:
            if should_stop_callback and should_stop_callback():
                stopped = True
                LOGGER.info("Collection stop requested; finishing current job early.")
                break

            # Generate random angles within ranges
            heading = int(heading_min) if heading_min == heading_max else int(uniform(heading_min, heading_max))
            pitch = int(uniform(pitch_min, pitch_max))
            fov = int(uniform(fov_min, fov_max))
            
            image_data = get_street_view_image(
                current_lat, current_lon,
                pitch=pitch,
                fov=fov,
                heading=heading,
                width=image_width,
                height=image_height,
                scale=scale,
            )
            
            if image_data:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                base_filename = f"road_surface_{current_lat}_{current_lon}_{heading}_{timestamp}.{SAVE_FORMAT}"
                
                # Use custom output path if provided, otherwise default
                if output_path_callback:
                    filename = output_path_callback(base_filename)
                else:
                    filename = f"{RAW_IMAGES_DIR}/{base_filename}"
                
                save_image(image_data, filename)
                total_images += 1
            else:
                err = get_last_street_view_error() or "Unknown error"
                LOGGER.warning(
                    f"Failed to collect image at ({current_lat}, {current_lon}), heading {heading}. Reason: {err}"
                )
            
            # Calculate next point
            next_lat, next_lon, reached_end = calculate_next_point(
                current_lat, current_lon, 
                end_lat, end_lon, 
                interval
            )
            
            if reached_end:
                break
            
            # Update progress
            distance_covered = calculate_distance(start_lat, start_lon, current_lat, current_lon)
            if progress_callback:
                progress = min(1.0, distance_covered / total_distance)
                progress_callback(progress)
                
            current_lat, current_lon = next_lat, next_lon
        
        # Ensure progress shows 100% only when naturally completed.
        if progress_callback and not stopped:
            progress_callback(1.0)
        
        if stopped:
            LOGGER.info(f"Collection stopped early. Total images collected: {total_images}")
        else:
            LOGGER.info(f"Collection completed. Total images collected: {total_images}")

        return {
            "stopped": stopped,
            "images_collected": total_images,
        }
    
    except Exception as e:
        LOGGER.error(f"Error during collection: {str(e)}")
        raise