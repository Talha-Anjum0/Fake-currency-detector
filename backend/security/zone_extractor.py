"""
security/zone_extractor.py
==========================
Cuts a rectified note image into 6 security zone crops.

Zone coordinates are loaded from config/settings.py → SECURITY_ZONES.
Each zone is defined as (x_start%, y_start%, x_end%, y_end%) fractions
of the note's total width and height.

This coordinate-driven design means:
- To adjust a zone boundary → edit settings.py, no code change needed
- To add a new currency's zones → add a new key in SECURITY_ZONES
- To add new denominations later → use denomination-specific zone configs

Usage:
    zones = extract_zones(rectified_note_bgr)
    portrait_crop = zones["portrait"]    # numpy array (h, w, 3)

Zone names (from settings.py):
    serial_number_top  — top-right serial number area
    state_bank_logo    — State Bank of Pakistan logo
    portrait           — Quaid-e-Azam portrait
    security_thread    — embedded security thread strip
    denomination_text  — denomination value text
    watermark          — watermark area
"""

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import SECURITY_ZONES
from utils.logger import get_logger

log = get_logger(__name__)

try:
    import numpy as np
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

# Minimum zone size in pixels — zones smaller than this are marked SKIPPED
MIN_ZONE_PIXELS = 20


# ─── Main Extraction Function ─────────────────────────────────────────────────

def extract_zones(
    note_image: "np.ndarray",
    zone_defs: Optional[dict] = None,
) -> Dict[str, Optional["np.ndarray"]]:
    """
    Cuts the note image into named zone crops.

    Args:
        note_image: Rectified note image in BGR format. Shape: (H, W, 3).
                    Typically (380, 760, 3) from note_localizer output.
        zone_defs:  Optional override for zone coordinates. Uses
                    SECURITY_ZONES from settings.py if None.

    Returns:
        Dict mapping zone_name → BGR numpy array crop.
        Value is None if the zone could not be extracted.

    Example return:
        {
            "serial_number_top": np.ndarray (95, 304, 3),
            "state_bank_logo":   np.ndarray (95, 456, 3),
            "portrait":          np.ndarray (209, 342, 3),
            ...
        }
    """
    if zone_defs is None:
        zone_defs = SECURITY_ZONES

    if not CV2_AVAILABLE or note_image is None or note_image.size == 0:
        log.warning("Zone extraction skipped — OpenCV unavailable or invalid image.")
        return {name: None for name in zone_defs}

    h, w = note_image.shape[:2]
    zones = {}

    for zone_name, coords in zone_defs.items():
        try:
            crop = _extract_single_zone(note_image, coords, w, h, zone_name)
            zones[zone_name] = crop
        except Exception as e:
            log.warning("Failed to extract zone '%s': %s", zone_name, e)
            zones[zone_name] = None

    log.debug(
        "Extracted %d/%d zones from %dx%d image.",
        sum(1 for v in zones.values() if v is not None),
        len(zone_defs), w, h
    )
    return zones


def _extract_single_zone(
    image: "np.ndarray",
    coords: list,
    img_w: int,
    img_h: int,
    zone_name: str,
) -> Optional["np.ndarray"]:
    """
    Extracts a single zone crop from the image.

    Args:
        image:     Full note image (BGR).
        coords:    [x_start%, y_start%, x_end%, y_end%] fractions (0.0–1.0).
        img_w:     Image width in pixels.
        img_h:     Image height in pixels.
        zone_name: Zone name for logging.

    Returns:
        Cropped zone image or None if too small.
    """
    x1_frac, y1_frac, x2_frac, y2_frac = coords

    x1 = max(0, int(x1_frac * img_w))
    y1 = max(0, int(y1_frac * img_h))
    x2 = min(img_w, int(x2_frac * img_w))
    y2 = min(img_h, int(y2_frac * img_h))

    zone_w = x2 - x1
    zone_h = y2 - y1

    if zone_w < MIN_ZONE_PIXELS or zone_h < MIN_ZONE_PIXELS:
        log.warning(
            "Zone '%s' is too small (%dx%d px) — skipping.",
            zone_name, zone_w, zone_h
        )
        return None

    crop = image[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    return crop.copy()   # Return a copy to avoid shared memory issues


# ─── Visualization Helper ─────────────────────────────────────────────────────

def draw_zones(
    note_image: "np.ndarray",
    zone_defs: Optional[dict] = None,
    labels: bool = True,
) -> "np.ndarray":
    """
    Draws colored zone rectangles on the note image for visualization.
    Useful for debugging and generating zone overlay images.

    Args:
        note_image: Rectified note image (BGR).
        zone_defs:  Zone coordinate definitions.
        labels:     If True, draws zone names as text.

    Returns:
        Note image with colored zone overlays.
    """
    if not CV2_AVAILABLE or note_image is None:
        return note_image

    if zone_defs is None:
        zone_defs = SECURITY_ZONES

    vis = note_image.copy()
    h, w = vis.shape[:2]

    # Distinct colors per zone (BGR)
    colors = [
        (0, 255, 0),    # serial_number  — green
        (255, 0, 0),    # state_bank     — blue
        (0, 165, 255),  # portrait       — orange
        (0, 0, 255),    # security_thread — red
        (255, 255, 0),  # denomination   — cyan
        (255, 0, 255),  # watermark      — magenta
    ]

    for idx, (zone_name, coords) in enumerate(zone_defs.items()):
        x1_f, y1_f, x2_f, y2_f = coords
        x1 = int(x1_f * w);  y1 = int(y1_f * h)
        x2 = int(x2_f * w);  y2 = int(y2_f * h)
        color = colors[idx % len(colors)]

        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        if labels:
            label = zone_name.replace("_", " ").title()
            cv2.putText(
                vis, label, (x1 + 4, y1 + 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1,
                cv2.LINE_AA
            )

    return vis


def get_zone_info(note_image: "np.ndarray", zone_defs: Optional[dict] = None) -> dict:
    """
    Returns size information about each zone without extracting the crops.

    Useful for validation and debugging.

    Returns:
        Dict mapping zone_name → {x1, y1, x2, y2, width, height, pixels}
    """
    if zone_defs is None:
        zone_defs = SECURITY_ZONES

    if note_image is None:
        return {}

    h, w = note_image.shape[:2]
    info = {}

    for zone_name, coords in zone_defs.items():
        x1_f, y1_f, x2_f, y2_f = coords
        x1 = int(x1_f * w);  y1 = int(y1_f * h)
        x2 = int(x2_f * w);  y2 = int(y2_f * h)
        zw  = x2 - x1;  zh = y2 - y1
        info[zone_name] = {
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "width": zw, "height": zh, "pixels": zw * zh,
        }

    return info
