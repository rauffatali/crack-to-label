import os
from datetime import datetime

from collector.api import LOGGER
from collector.config.config import *

def save_image(image_data, filename=None):
    """
    Save the image data to a file.
    Args:
        image_data: Binary image data
        filename: Optional filename, if not provided will generate one
    """
    if not filename:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{RAW_IMAGES_DIR}/street_view_{timestamp}.{SAVE_FORMAT}"
    
    try:
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        with open(filename, "wb") as file:
            file.write(image_data)
        LOGGER.info(f"Successfully saved image: {filename}")
        return filename
    except Exception as e:
        LOGGER.error(f"Error saving image: {str(e)}")
        return None