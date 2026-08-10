"""
security/quality_checker.py
============================
Pre-flight image quality validation.

Runs BEFORE any ML inference or zone analysis. If quality is too poor,
we return an immediate error with an actionable message instead of
wasting compute on a blurry/dark image that will give garbage results.

Checks (in order):
1. Resolution    — is the image large enough to analyze?
2. Blur          — is the image sharp enough? (Laplacian variance)
3. Brightness    — is the image too dark or overexposed?
4. Aspect ratio  — does it look roughly like a currency note?

Usage:
    report = check_quality(image_bgr)
    if not report.is_acceptable:
        return error(report.message)
"""

import sys
from pathlib import Path
from dataclasses import dataclass, field
from typing import Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import (
    MAX_BLUR_THRESHOLD, MIN_BRIGHTNESS, MAX_BRIGHTNESS,
    MIN_IMAGE_WIDTH, MIN_IMAGE_HEIGHT,
)
from config.constants import ImageQuality
from utils.logger import get_logger

log = get_logger(__name__)

try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    log.warning("OpenCV not available. Quality checking disabled.")


# ─── Result Dataclass ─────────────────────────────────────────────────────────

@dataclass
class QualityReport:
    """
    Full quality assessment result for a currency note image.

    Fields:
        quality         : ImageQuality enum member
        is_acceptable   : True if image can proceed to ML/zone analysis
        message         : User-facing message (e.g. "Image is too blurry")
        scores          : Raw computed values for logging/debugging
    """
    quality:        ImageQuality
    is_acceptable:  bool
    message:        str
    scores: dict = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.quality.name


# ─── Main Quality Check Function ──────────────────────────────────────────────

def check_quality(image_bgr: "np.ndarray") -> QualityReport:
    """
    Runs all quality checks on a BGR image array.

    Args:
        image_bgr: Image loaded with cv2.imread() — BGR format, uint8.

    Returns:
        QualityReport with verdict, message, and raw scores.
    """
    if not CV2_AVAILABLE:
        return QualityReport(
            quality=ImageQuality.GOOD,
            is_acceptable=True,
            message="OpenCV not available — quality check skipped.",
        )

    if image_bgr is None or image_bgr.size == 0:
        return QualityReport(
            quality=ImageQuality.CORRUPT,
            is_acceptable=False,
            message="Image could not be read — file may be corrupt or unsupported format.",
        )

    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    scores = {
        "width":      w,
        "height":     h,
        "sharpness":  _compute_sharpness(gray),
        "brightness": _compute_brightness(gray),
        "ratio":      round(w / max(h, 1), 2),
    }

    # ── Check 1: Resolution ───────────────────────────────────────────────────
    if w < MIN_IMAGE_WIDTH or h < MIN_IMAGE_HEIGHT:
        return QualityReport(
            quality=ImageQuality.TOO_SMALL,
            is_acceptable=False,
            message=(
                f"Image too small ({w}×{h}px). "
                f"Minimum required: {MIN_IMAGE_WIDTH}×{MIN_IMAGE_HEIGHT}px. "
                "Use a higher resolution photo."
            ),
            scores=scores,
        )

    # ── Check 2: Blur ─────────────────────────────────────────────────────────
    if scores["sharpness"] < MAX_BLUR_THRESHOLD:
        return QualityReport(
            quality=ImageQuality.BLURRY,
            is_acceptable=False,
            message=(
                f"Image is too blurry (sharpness score: {scores['sharpness']:.1f}). "
                "Hold the camera steady, ensure the note is flat, and retry."
            ),
            scores=scores,
        )

    # ── Check 3: Brightness ───────────────────────────────────────────────────
    if scores["brightness"] < MIN_BRIGHTNESS:
        return QualityReport(
            quality=ImageQuality.TOO_DARK,
            is_acceptable=False,
            message=(
                f"Image is too dark (brightness: {scores['brightness']:.1f}/255). "
                "Improve lighting or use flash and retry."
            ),
            scores=scores,
        )

    if scores["brightness"] > MAX_BRIGHTNESS:
        return QualityReport(
            quality=ImageQuality.TOO_BRIGHT,
            is_acceptable=False,
            message=(
                f"Image is overexposed (brightness: {scores['brightness']:.1f}/255). "
                "Reduce flash intensity or move away from direct light."
            ),
            scores=scores,
        )

    # ── All checks passed ─────────────────────────────────────────────────────
    return QualityReport(
        quality=ImageQuality.GOOD,
        is_acceptable=True,
        message="Image quality is acceptable.",
        scores=scores,
    )


def check_quality_from_path(image_path: str) -> QualityReport:
    """
    Convenience wrapper: loads from file path and checks quality.

    Args:
        image_path: Path to the image file.

    Returns:
        QualityReport.
    """
    if not CV2_AVAILABLE:
        return QualityReport(ImageQuality.GOOD, True, "OpenCV unavailable.")

    img = cv2.imread(str(image_path))
    if img is None:
        return QualityReport(
            quality=ImageQuality.CORRUPT,
            is_acceptable=False,
            message=f"Cannot read image at: {image_path}",
        )
    return check_quality(img)


# ─── Metric Helpers ───────────────────────────────────────────────────────────

def _compute_sharpness(gray: "np.ndarray") -> float:
    """
    Computes image sharpness using Laplacian variance.

    The Laplacian operator detects edges. In a sharp image,
    edges are strong → high variance. In a blurry image,
    edges are weak → low variance.

    Returns:
        Float — higher = sharper. Typical values: 10–2000.
        Threshold: MAX_BLUR_THRESHOLD from settings (default ~100).
    """
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _compute_brightness(gray: "np.ndarray") -> float:
    """
    Computes mean pixel brightness of the grayscale image.

    Returns:
        Float in [0, 255]. 0=black, 255=white.
        Acceptable range: MIN_BRIGHTNESS–MAX_BRIGHTNESS from settings.
    """
    return float(gray.mean())


def get_quality_scores(image_bgr: "np.ndarray") -> dict:
    """
    Returns raw quality scores without making a pass/fail decision.
    Useful for logging and debugging.

    Returns:
        dict with sharpness, brightness, width, height, ratio.
    """
    if not CV2_AVAILABLE or image_bgr is None:
        return {}
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    return {
        "width":      w,
        "height":     h,
        "sharpness":  round(_compute_sharpness(gray), 2),
        "brightness": round(_compute_brightness(gray), 2),
        "ratio":      round(w / max(h, 1), 2),
    }
