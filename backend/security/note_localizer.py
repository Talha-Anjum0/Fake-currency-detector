"""
security/note_localizer.py
==========================
Currency note boundary detection and perspective correction.

Problem: Users photograph notes at various angles, on different
backgrounds, with other objects visible. Zone analysis requires
knowing exactly where the note is in the image.

Solution:
1. Edge detection → find contours → pick the largest quadrilateral
2. Compute perspective transform → warp to a flat, top-down view
3. Output a clean, rectified note image for zone extraction

If localization fails (bad angle, same-color background, etc.),
the original image is returned with a warning flag — graceful degradation.

Usage:
    result = localize_note(image_bgr)
    if result.success:
        flat_note = result.rectified_image
    else:
        flat_note = result.original_image  # fallback
"""

import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.logger import get_logger

log = get_logger(__name__)

try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

# Standard output size for the rectified note image.
# EfficientNet-B4 uses 380×380 but for zone analysis we want
# a wider, note-shaped output.
RECTIFIED_WIDTH  = 760
RECTIFIED_HEIGHT = 380
MIN_NOTE_AREA_FRACTION = 0.10  # Note must cover at least 10% of image


# ─── Result Dataclass ─────────────────────────────────────────────────────────

@dataclass
class LocalizationResult:
    """
    Result of note boundary detection and perspective correction.

    Fields:
        success          : True if the note was found and rectified
        rectified_image  : Flat, top-down note image (BGR, uint8)
        original_image   : Original input image (unchanged)
        corners          : 4 detected corner points [[x,y], ...] or None
        message          : Description of what happened
        confidence       : Localization confidence 0.0–1.0
    """
    success:          bool
    rectified_image:  "np.ndarray"
    original_image:   "np.ndarray"
    corners:          Optional["np.ndarray"] = None
    message:          str = ""
    confidence:       float = 0.0

    @property
    def best_image(self) -> "np.ndarray":
        """Returns rectified image if available, else original."""
        return self.rectified_image if self.success else self.original_image


# ─── Main Localization Function ───────────────────────────────────────────────

def localize_note(image_bgr: "np.ndarray") -> LocalizationResult:
    """
    Detects the currency note in the image and applies a perspective warp
    to produce a clean, flat, top-down view.

    Args:
        image_bgr: Input image in BGR format (from cv2.imread).

    Returns:
        LocalizationResult with rectified image and metadata.
    """
    if not CV2_AVAILABLE:
        return LocalizationResult(
            success=False,
            rectified_image=image_bgr,
            original_image=image_bgr,
            message="OpenCV not available — localization skipped.",
        )

    if image_bgr is None or image_bgr.size == 0:
        return LocalizationResult(
            success=False,
            rectified_image=image_bgr,
            original_image=image_bgr,
            message="Invalid input image.",
        )

    img_h, img_w = image_bgr.shape[:2]
    min_area = img_h * img_w * MIN_NOTE_AREA_FRACTION

    # ── Step 1: Preprocessing ─────────────────────────────────────────────────
    gray    = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Adaptive threshold handles varied lighting conditions better than
    # a fixed threshold
    thresh = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )

    # Also try Canny for additional edges
    edges = cv2.Canny(blurred, 30, 100)
    combined = cv2.bitwise_or(thresh, edges)

    # Morphological close to fill small gaps in the note boundary
    kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed  = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)

    # ── Step 2: Contour Detection ─────────────────────────────────────────────
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return _fallback(image_bgr, "No contours found in image.")

    # Sort by area (largest first)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    # ── Step 3: Find the Note Quadrilateral ───────────────────────────────────
    note_corners = None
    best_area    = 0.0

    for contour in contours[:5]:   # Check top 5 largest contours
        area = cv2.contourArea(contour)
        if area < min_area:
            break

        # Approximate contour to polygon
        perimeter = cv2.arcLength(contour, True)
        approx    = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

        if len(approx) == 4:   # Found a quadrilateral
            note_corners = approx
            best_area    = area
            break

    if note_corners is None:
        # Try convex hull as last resort
        for contour in contours[:3]:
            area = cv2.contourArea(contour)
            if area < min_area:
                break
            hull   = cv2.convexHull(contour)
            perim  = cv2.arcLength(hull, True)
            approx = cv2.approxPolyDP(hull, 0.02 * perim, True)
            if len(approx) == 4:
                note_corners = approx
                best_area    = area
                break

    if note_corners is None:
        return _fallback(image_bgr, "Could not find a rectangular note boundary.")

    # ── Step 4: Order Corners & Perspective Warp ──────────────────────────────
    corners = _order_corners(note_corners.reshape(4, 2).astype(np.float32))

    dst_pts = np.array([
        [0,                  0],
        [RECTIFIED_WIDTH-1,  0],
        [RECTIFIED_WIDTH-1,  RECTIFIED_HEIGHT-1],
        [0,                  RECTIFIED_HEIGHT-1],
    ], dtype=np.float32)

    M        = cv2.getPerspectiveTransform(corners, dst_pts)
    rectified = cv2.warpPerspective(
        image_bgr, M, (RECTIFIED_WIDTH, RECTIFIED_HEIGHT),
        flags=cv2.INTER_LINEAR
    )

    # Confidence based on how much of the image the note occupies
    confidence = min(1.0, best_area / (img_w * img_h))

    log.debug(
        "Note localized: area=%.1f%% of image | confidence=%.2f",
        100 * confidence, confidence
    )

    return LocalizationResult(
        success=True,
        rectified_image=rectified,
        original_image=image_bgr,
        corners=corners,
        message="Note localized and perspective-corrected.",
        confidence=round(confidence, 3),
    )


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _fallback(image_bgr: "np.ndarray", reason: str) -> LocalizationResult:
    """Returns a fallback result using the original image resized to output dims."""
    log.warning("Note localization failed: %s — using original image.", reason)

    # Resize original to standard dimensions for consistent zone extraction
    resized = cv2.resize(image_bgr, (RECTIFIED_WIDTH, RECTIFIED_HEIGHT))

    return LocalizationResult(
        success=False,
        rectified_image=resized,
        original_image=image_bgr,
        corners=None,
        message=f"Localization failed: {reason}. Using full image.",
        confidence=0.0,
    )


def _order_corners(pts: "np.ndarray") -> "np.ndarray":
    """
    Orders 4 corner points as: top-left, top-right, bottom-right, bottom-left.

    Args:
        pts: Array of shape (4, 2) with unordered corner coordinates.

    Returns:
        Ordered array of shape (4, 2).
    """
    rect = np.zeros((4, 2), dtype=np.float32)

    # Top-left has smallest sum, bottom-right has largest sum
    s          = pts.sum(axis=1)
    rect[0]    = pts[np.argmin(s)]   # top-left
    rect[2]    = pts[np.argmax(s)]   # bottom-right

    # Top-right has smallest difference, bottom-left has largest difference
    diff       = np.diff(pts, axis=1)
    rect[1]    = pts[np.argmin(diff)]  # top-right
    rect[3]    = pts[np.argmax(diff)]  # bottom-left

    return rect


def draw_localization(image_bgr: "np.ndarray", result: LocalizationResult) -> "np.ndarray":
    """
    Draws the detected note boundary on the original image.
    Useful for debugging and API response visualization.

    Args:
        image_bgr: Original image.
        result: LocalizationResult from localize_note().

    Returns:
        Image with green bounding quadrilateral drawn.
    """
    if not CV2_AVAILABLE:
        return image_bgr

    vis = image_bgr.copy()
    if result.success and result.corners is not None:
        corners_int = result.corners.astype(np.int32)
        cv2.polylines(vis, [corners_int], isClosed=True, color=(0, 255, 0), thickness=3)
        for pt in corners_int:
            cv2.circle(vis, tuple(pt), 8, (0, 0, 255), -1)
    return vis
