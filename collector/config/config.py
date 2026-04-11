"""
Configuration settings for the Google Street View image collection project.
"""

import os
from pathlib import Path

# Root Directory
ROOT_DIR = Path(__file__).resolve().parents[2]

# API Configuration
API_BASE_URL = "https://maps.googleapis.com/maps/api/streetview"

# Image Parameters
IMAGE_WIDTH = 640  # Higher resolution for better crack detection
IMAGE_HEIGHT = 640
DEFAULT_SCALE = 1
DEFAULT_FOV = 85  # Narrower FOV for better road surface detail
DEFAULT_PITCH = -50  # Steeper downward angle to focus on road surface
DEFAULT_HEADING = 90  # Default heading angle (NW direction)
SAVE_FORMAT = "jpg"

# Path Configuration
DATA_DIR = str(ROOT_DIR / "data")
RAW_IMAGES_DIR = str(ROOT_DIR / "data/raw_images")
PROCESSED_IMAGES_DIR = str(ROOT_DIR / "data/processed_images")
TEST_IMAGES_DIR = str(ROOT_DIR / "data/test")
LOGS_DIR = str(ROOT_DIR / "logs")

# Logging Configuration
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
LOG_FILE = os.path.join(LOGS_DIR, "image_collection.log")

# Sampling Parameters
HEADING_INTERVALS = [
    0,
    45,
    90,
    135,
    180,
    225,
    270,
    315,
]  # More angles for better coverage
DISTANCE_INTERVAL = 10  # Distance in meters between consecutive image captures
