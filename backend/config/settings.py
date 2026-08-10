"""
config/settings.py
==================
Central configuration for the Fake Currency Detection system.
All tunable parameters, paths, and thresholds are defined here.
To extend to a new currency, update SUPPORTED_CURRENCIES and add a model path.
"""

import os
from pathlib import Path

# ─── Project Root ─────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent

# ─── Directories ──────────────────────────────────────────────────────────────
DATA_DIR        = BASE_DIR / "data" / "dataset"
MODELS_DIR      = BASE_DIR / "models"
LOGS_DIR        = BASE_DIR / "logs"
TEMP_DIR        = BASE_DIR / "temp"
REPORTS_DIR     = BASE_DIR / "reports"

# Ensure critical directories exist at import time
for _dir in [MODELS_DIR, LOGS_DIR, TEMP_DIR, REPORTS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ─── Image Preprocessing ──────────────────────────────────────────────────────
IMAGE_SIZE          = (380, 380)       # EfficientNet-B4 optimal input size
IMAGE_CHANNELS      = 3               # RGB
IMAGE_MEAN          = [0.485, 0.456, 0.406]   # ImageNet normalization mean
IMAGE_STD           = [0.229, 0.224, 0.225]   # ImageNet normalization std

# Minimum acceptable image quality for inference
MIN_IMAGE_WIDTH     = 200             # pixels
MIN_IMAGE_HEIGHT    = 100             # pixels
MAX_BLUR_THRESHOLD  = 100.0           # Laplacian variance below this = too blurry
MIN_BRIGHTNESS      = 40             # 0-255 scale
MAX_BRIGHTNESS      = 240            # 0-255 scale

# ─── Model Settings ───────────────────────────────────────────────────────────
MODEL_BACKBONE      = "efficientnet_b4"
PRETRAINED          = True
DROPOUT_RATE        = 0.3
NUM_CLASSES         = 2               # 0=Real, 1=Fake

# ─── Training Hyperparameters ─────────────────────────────────────────────────
BATCH_SIZE          = 16
NUM_EPOCHS          = 50
LEARNING_RATE       = 1e-4
LR_STEP_SIZE        = 10             # Decay LR every N epochs
LR_GAMMA            = 0.5            # Multiply LR by this on each step
EARLY_STOPPING_PATIENCE = 8         # Stop if val loss doesn't improve
WEIGHT_DECAY        = 1e-4
RANDOM_SEED         = 42

# ─── Dataset Split Ratios ─────────────────────────────────────────────────────
TRAIN_RATIO         = 0.70
VAL_RATIO           = 0.15
TEST_RATIO          = 0.15           # Must sum to 1.0

# ─── Inference / Prediction ───────────────────────────────────────────────────
CONFIDENCE_THRESHOLDS = {
    "GENUINE":     0.85,             # >= 85% real confidence → Genuine
    "SUSPICIOUS":  0.60,             # 60-85% → Suspicious (manual review)
    "FAKE":        0.60,             # >= 60% fake confidence → Fake
}

RISK_LEVELS = {
    "LOW":    "🟢 Genuine",
    "MEDIUM": "🟡 Suspicious — Manual Review Required",
    "HIGH":   "🔴 Counterfeit Detected",
}

# ─── Supported Currencies & Denominations ─────────────────────────────────────
# Adding a new currency: add its entry here + create dataset folder + train model
SUPPORTED_CURRENCIES = {
    "PKR": {
        "name": "Pakistani Rupee",
        # 'mixed' = all PKR denominations combined in one dataset.
        # The model acts as a general PKR fake detector (works on any denomination).
        # To add denomination-specific models later, add entries like:
        #   "denominations": ["mixed", "1000", "500"]
        # and provide separate image folders for each.
        "denominations": ["mixed"],     # 950 real + 650 fake, all denominations
        "active": True,
        "model_file": "pkr_efficientnet_v1.pth",
    },
    "USD": {
        "name": "US Dollar",
        "denominations": [1, 5, 10, 20, 50, 100],
        "active": False,              # Not yet implemented
        "model_file": "usd_efficientnet_v1.pth",
    },
    "INR": {
        "name": "Indian Rupee",
        "denominations": [10, 20, 50, 100, 200, 500, 2000],
        "active": False,
        "model_file": "inr_efficientnet_v1.pth",
    },
}

DEFAULT_CURRENCY     = "PKR"
DEFAULT_DENOMINATION = "mixed"   # General detector across all PKR denominations

# ─── Security Zone Definitions (relative to note bounding box) ────────────────
# Each zone: (x_start%, y_start%, x_end%, y_end%) as fraction of note dimensions
SECURITY_ZONES = {
    "serial_number_top":  (0.00, 0.00, 0.40, 0.25),
    "state_bank_logo":    (0.40, 0.00, 1.00, 0.25),
    "portrait":           (0.00, 0.25, 0.45, 0.80),
    "security_thread":    (0.45, 0.25, 0.60, 0.80),
    "denomination_text":  (0.00, 0.80, 0.70, 1.00),
    "watermark":          (0.70, 0.80, 1.00, 1.00),
}

# ─── API Settings ─────────────────────────────────────────────────────────────
API_HOST            = os.getenv("API_HOST", "0.0.0.0")
API_PORT            = int(os.getenv("API_PORT", 8000))
API_VERSION         = "v1"
API_PREFIX          = f"/api/{API_VERSION}"
ALLOWED_ORIGINS     = ["http://localhost:3000", "http://127.0.0.1:3000"]

# ─── Database ─────────────────────────────────────────────────────────────────
DATABASE_URL        = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR}/data/scans.db")

# ─── Logging ──────────────────────────────────────────────────────────────────
LOG_LEVEL           = os.getenv("LOG_LEVEL", "INFO")
LOG_FORMAT          = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
LOG_DATE_FORMAT     = "%Y-%m-%d %H:%M:%S"
LOG_FILE            = LOGS_DIR / "app.log"
LOG_MAX_BYTES       = 10 * 1024 * 1024   # 10 MB per log file
LOG_BACKUP_COUNT    = 5                  # Keep 5 rotated log files

# ─── File Upload Settings ─────────────────────────────────────────────────────
ALLOWED_EXTENSIONS  = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MAX_UPLOAD_SIZE_MB  = 10
MAX_UPLOAD_BYTES    = MAX_UPLOAD_SIZE_MB * 1024 * 1024
