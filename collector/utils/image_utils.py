import os
from datetime import datetime

from PIL import Image, ImageTk

from collector.api import LOGGER
from collector.config.config import *

def load_and_resize_image(image_path, target_size=None):
    """Load an image and optionally resize it."""
    try:
        image = Image.open(image_path)
        if target_size:
            image = image.resize(target_size, Image.Resampling.LANCZOS)
        return ImageTk.PhotoImage(image)
    except Exception as e:
        print(f"Error loading image: {e}")
        return None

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