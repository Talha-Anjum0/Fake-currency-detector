"""
utils/helpers.py
================
Shared utility functions used across all modules.
Keep this file focused — only pure helper functions with no ML or UI logic.
"""

import hashlib
import os
import uuid
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from utils.logger import get_logger

log = get_logger(__name__)


# ─── File & Path Utilities ────────────────────────────────────────────────────

def get_file_hash(file_path: str | Path, algorithm: str = "sha256") -> str:
    """
    Computes the cryptographic hash of a file.
    Used to detect duplicate uploads and as a unique scan ID component.

    Args:
        file_path: Path to the file.
        algorithm: Hash algorithm ('sha256', 'md5').

    Returns:
        Hex digest string of the file hash.
    """
    h = hashlib.new(algorithm)
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_scan_id() -> str:
    """
    Generates a unique scan identifier for each prediction request.

    Returns:
        UUID4 string, e.g. 'f3a2b1c4-...'
    """
    return str(uuid.uuid4())


def get_safe_temp_path(base_dir: str | Path, extension: str = ".jpg") -> Path:
    """
    Generates a unique temporary file path to prevent concurrent upload conflicts.
    Replaces the v1.0 problem of all users writing to the same 'temp.jpg'.

    Args:
        base_dir: Directory to store temp files.
        extension: File extension including dot.

    Returns:
        Unique Path object that doesn't currently exist on disk.
    """
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    temp_path = base_dir / f"tmp_{uuid.uuid4().hex}{extension}"
    return temp_path


def cleanup_temp_file(file_path: str | Path) -> bool:
    """
    Safely deletes a temporary file after processing.

    Args:
        file_path: Path to the file to delete.

    Returns:
        True if deleted successfully, False if file didn't exist or couldn't be removed.
    """
    try:
        path = Path(file_path)
        if path.exists():
            path.unlink()
            log.debug("Cleaned up temp file: %s", path.name)
            return True
        return False
    except Exception as e:
        log.warning("Could not clean up temp file %s: %s", file_path, e)
        return False


def is_valid_image_extension(filename: str | Path) -> bool:
    """
    Checks if a filename has a supported image extension.

    Args:
        filename: File name or path to check.

    Returns:
        True if extension is supported.
    """
    try:
        from config.settings import ALLOWED_EXTENSIONS
    except ImportError:
        ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    ext = Path(filename).suffix.lower()
    return ext in ALLOWED_EXTENSIONS


def get_file_size_mb(file_path: str | Path) -> float:
    """
    Returns file size in megabytes.

    Args:
        file_path: Path to the file.

    Returns:
        File size in MB, or 0.0 if file doesn't exist.
    """
    path = Path(file_path)
    if path.exists():
        return path.stat().st_size / (1024 * 1024)
    return 0.0


# ─── Image Utilities ──────────────────────────────────────────────────────────

def load_image(image_path: str | Path) -> Optional[np.ndarray]:
    """
    Safely loads an image from disk using OpenCV.
    Returns None instead of crashing if the file is corrupt or unreadable.

    Args:
        image_path: Path to the image file.

    Returns:
        BGR numpy array, or None on failure.
    """
    try:
        image = cv2.imread(str(image_path))
        if image is None:
            log.error("cv2.imread returned None for: %s", image_path)
            return None
        return image
    except Exception as e:
        log.error("Failed to load image %s: %s", image_path, e)
        return None


def get_image_dimensions(image: np.ndarray) -> Tuple[int, int, int]:
    """
    Returns image dimensions as (height, width, channels).

    Args:
        image: BGR numpy array.

    Returns:
        Tuple of (height, width, channels).
    """
    if len(image.shape) == 2:
        h, w = image.shape
        return h, w, 1
    return image.shape[0], image.shape[1], image.shape[2]


def resize_with_aspect_ratio(
    image: np.ndarray,
    target_size: Tuple[int, int],
    pad_color: Tuple[int, int, int] = (0, 0, 0)
) -> np.ndarray:
    """
    Resizes an image to target_size while maintaining aspect ratio.
    Pads the shorter dimension with pad_color instead of stretching/distorting.

    This replaces the v1.0 approach of blindly resizing to (200, 100),
    which distorted notes photographed vertically.

    Args:
        image: Input BGR numpy array.
        target_size: Desired (width, height).
        pad_color: BGR color for padding (default black).

    Returns:
        Padded, aspect-ratio-correct BGR numpy array of shape target_size.
    """
    target_w, target_h = target_size
    h, w = image.shape[:2]

    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

    # Create canvas and center the resized image
    canvas = np.full((target_h, target_w, 3), pad_color, dtype=np.uint8)
    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

    return canvas


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Converts OpenCV BGR image to RGB for PyTorch/PIL compatibility."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def compute_image_sharpness(image: np.ndarray) -> float:
    """
    Computes image sharpness using the Laplacian variance method.
    Higher = sharper. Below ~100 is typically too blurry for reliable detection.

    Args:
        image: BGR numpy array.

    Returns:
        Laplacian variance score (float).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_image_brightness(image: np.ndarray) -> float:
    """
    Computes mean brightness of an image in HSV Value channel (0-255 scale).

    Args:
        image: BGR numpy array.

    Returns:
        Mean brightness value.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 2].mean())


# ─── Formatting Utilities ─────────────────────────────────────────────────────

def format_confidence(confidence: float) -> str:
    """
    Formats a confidence score (0.0–1.0) as a percentage string.
    e.g., 0.9472 → '94.72%'
    """
    return f"{confidence * 100:.2f}%"


def truncate_string(text: str, max_length: int = 50) -> str:
    """Truncates a string to max_length with ellipsis."""
    if len(text) <= max_length:
        return text
    return text[:max_length - 3] + "..."
