import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Files from the team (downloaded by get_models.py, never edited)
TEAM_DIR = os.path.join(BASE_DIR, "team")
DETECTOR_DIR = os.path.join(TEAM_DIR, "v2.0")
UNET_DIR = os.path.join(TEAM_DIR, "unet")

# Files that the product creates
STORAGE_DIR = os.environ.get("STORAGE_DIR", os.path.join(BASE_DIR, "storage"))
IMAGES_DIR = os.path.join(STORAGE_DIR, "images")
DATABASE_FILE = os.path.join(STORAGE_DIR, "inspections.db")

# Input checks
PRODUCT = "pcb1"
ALLOWED_FORMATS = ["JPEG", "PNG"]
MAX_FILE_MB = 10
MAX_PIXELS = 25_000_000
MIN_SIDE = 224

# The dashboard calls the API on this address
API_URL = os.environ.get("API_URL", "http://localhost:8000")
