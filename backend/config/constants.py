"""
config/constants.py
===================
Immutable constants, enumerations, and label maps.
Do NOT store configurable values here — use settings.py for those.
"""

from enum import Enum, IntEnum

# ─── Class Labels ─────────────────────────────────────────────────────────────
class NoteLabel(IntEnum):
    REAL = 0
    FAKE = 1

LABEL_TO_NAME = {
    NoteLabel.REAL: "Real",
    NoteLabel.FAKE: "Fake",
}

LABEL_TO_EMOJI = {
    NoteLabel.REAL: "🟢",
    NoteLabel.FAKE: "🔴",
}

# ─── Risk Levels ──────────────────────────────────────────────────────────────
class RiskLevel(str, Enum):
    LOW     = "LOW"       # Genuine with high confidence
    MEDIUM  = "MEDIUM"    # Uncertain — needs manual review
    HIGH    = "HIGH"      # Fake with high confidence

RISK_COLORS = {
    RiskLevel.LOW:    "#22c55e",   # Green
    RiskLevel.MEDIUM: "#f59e0b",   # Amber
    RiskLevel.HIGH:   "#ef4444",   # Red
}

# ─── Zone Status ──────────────────────────────────────────────────────────────
class ZoneStatus(str, Enum):
    PASS       = "PASS"
    FAIL       = "FAIL"
    SUSPICIOUS = "SUSPICIOUS"
    SKIPPED    = "SKIPPED"     # Zone could not be analyzed (e.g. image too small)

ZONE_STATUS_EMOJI = {
    ZoneStatus.PASS:       "✅",
    ZoneStatus.FAIL:       "❌",
    ZoneStatus.SUSPICIOUS: "⚠️",
    ZoneStatus.SKIPPED:    "⏭️",
}

# ─── Image Quality Status ─────────────────────────────────────────────────────
class ImageQuality(str, Enum):
    GOOD       = "GOOD"
    BLURRY     = "BLURRY"
    TOO_DARK   = "TOO_DARK"
    TOO_BRIGHT = "TOO_BRIGHT"
    TOO_SMALL  = "TOO_SMALL"
    CORRUPT    = "CORRUPT"

IMAGE_QUALITY_MESSAGES = {
    ImageQuality.GOOD:       "Image quality is acceptable.",
    ImageQuality.BLURRY:     "Image is too blurry. Please retake with better focus.",
    ImageQuality.TOO_DARK:   "Image is too dark. Improve lighting and retry.",
    ImageQuality.TOO_BRIGHT: "Image is overexposed. Reduce glare and retry.",
    ImageQuality.TOO_SMALL:  "Image resolution is too low. Use a higher resolution image.",
    ImageQuality.CORRUPT:    "Image file is corrupt or unreadable.",
}

# ─── PKR Note Colors (dominant color reference for real notes) ─────────────────
# HSV ranges for genuine PKR note colors (approximate)
PKR_COLORS = {
    5000: {"name": "Cyan",         "bgr_approx": (180, 140, 90)},
    1000: {"name": "Dark Blue",    "bgr_approx": (130, 80,  40)},
    500:  {"name": "Green",        "bgr_approx": (60,  130, 60)},
    100:  {"name": "Red/Maroon",   "bgr_approx": (30,  40,  130)},
    50:   {"name": "Purple",       "bgr_approx": (130, 50,  100)},
    20:   {"name": "Green",        "bgr_approx": (70,  140, 70)},
    10:   {"name": "Green/Grey",   "bgr_approx": (90,  110, 80)},
}

# ─── Supported File Extensions ────────────────────────────────────────────────
SUPPORTED_IMAGE_EXTENSIONS = frozenset([
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"
])

# ─── API Response Codes ───────────────────────────────────────────────────────
class APIStatus(str, Enum):
    SUCCESS = "success"
    ERROR   = "error"
    WARNING = "warning"

# ─── Model Architecture Options ───────────────────────────────────────────────
class BackboneModel(str, Enum):
    EFFICIENTNET_B4 = "efficientnet_b4"
    EFFICIENTNET_B0 = "efficientnet_b0"    # Lighter, faster
    RESNET50        = "resnet50"
    MOBILENET_V3    = "mobilenet_v3_large"  # For mobile deployment

# ─── Processing Modes ─────────────────────────────────────────────────────────
class ProcessingMode(str, Enum):
    FAST      = "fast"       # CNN only, no zone analysis (~80ms)
    STANDARD  = "standard"   # CNN + zone analysis (~200ms)
    THOROUGH  = "thorough"   # CNN + zones + FFT + texture (~500ms)

# ─── Version Info ─────────────────────────────────────────────────────────────
APP_NAME        = "Fake Currency Detection System"
APP_VERSION     = "2.0.0"
APP_DESCRIPTION = "AI-powered currency authentication for PKR notes (extensible to all currencies)"
AUTHOR          = "FCD Team"
