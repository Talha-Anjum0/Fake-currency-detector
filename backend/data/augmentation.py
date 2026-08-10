"""
data/augmentation.py
====================
Image augmentation pipeline for currency note training images.

Why augmentation matters:
- Multiplies dataset size 6-8x without collecting new images
- Teaches the model to handle real-world photo conditions:
  phone cameras, different lighting, slight rotations, etc.
- Prevents overfitting on small datasets

Two pipelines:
- TRAIN_TRANSFORMS: Heavy augmentation for training
- EVAL_TRANSFORMS : Only normalization — no augmentation for val/test
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from PIL import Image

from config.settings import IMAGE_SIZE, IMAGE_MEAN, IMAGE_STD
from logger import get_logger

log = get_logger(__name__)

# ─── Try to import albumentations; fall back to torchvision if not installed ──
try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    ALBUMENTATIONS_AVAILABLE = True
    log.debug("Albumentations available — using advanced augmentation pipeline.")
except ImportError:
    ALBUMENTATIONS_AVAILABLE = False
    log.warning("Albumentations not installed. Falling back to torchvision transforms.")

try:
    import torch
    import torchvision.transforms as T
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    log.warning("PyTorch not installed. Transforms will be unavailable.")


# ─── Albumentations Pipeline (preferred) ──────────────────────────────────────

def get_train_transforms_albumentations():
    """
    Heavy augmentation pipeline for training.
    Simulates real-world capture conditions for currency notes.
    """
    return A.Compose([
        # --- Geometric ---
        A.Resize(IMAGE_SIZE[0], IMAGE_SIZE[1]),
        A.HorizontalFlip(p=0.3),              # Notes can be scanned either way
        A.Rotate(limit=12, p=0.5),            # Slight tilt when placing note
        A.Affine(
            translate_percent={"x": (-0.05, 0.05), "y": (-0.05, 0.05)},
            scale=(0.9, 1.1),
            rotate=(-10, 10),
            p=0.4
        ),
        A.Perspective(scale=(0.02, 0.05), p=0.3),  # Camera angle variation

        # --- Lighting & Color ---
        A.RandomBrightnessContrast(
            brightness_limit=0.25,
            contrast_limit=0.25,
            p=0.6
        ),
        A.HueSaturationValue(
            hue_shift_limit=8,
            sat_shift_limit=20,
            val_shift_limit=20,
            p=0.4
        ),
        A.CLAHE(clip_limit=2.0, p=0.3),       # Simulate poor lighting enhancement
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),

        # --- Blur & Noise (simulate low-quality cameras) ---
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
            A.MotionBlur(blur_limit=5, p=1.0),
            A.MedianBlur(blur_limit=3, p=1.0),
        ], p=0.3),
        A.GaussNoise(std_range=(0.02, 0.1), p=0.3),

        # --- Occlusion (simulate partial note coverage) ---
        A.CoarseDropout(
            num_holes_range=(1, 4),
            hole_height_range=(10, 30),
            hole_width_range=(10, 30),
            fill=0,
            p=0.2
        ),

        # --- Normalization & Tensor conversion ---
        A.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
        ToTensorV2(),
    ])


def get_eval_transforms_albumentations():
    """
    Minimal pipeline for validation and test sets.
    Only resize + normalize — no augmentation.
    """
    return A.Compose([
        A.Resize(IMAGE_SIZE[0], IMAGE_SIZE[1]),
        A.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
        ToTensorV2(),
    ])


# ─── Torchvision Fallback Pipeline ────────────────────────────────────────────

def get_train_transforms_torchvision():
    """Torchvision-based training transforms (fallback if albumentations unavailable)."""
    return T.Compose([
        T.Resize(IMAGE_SIZE),
        T.RandomHorizontalFlip(p=0.3),
        T.RandomRotation(degrees=12),
        T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05),
        T.RandomGrayscale(p=0.02),
        T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
        T.ToTensor(),
        T.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
    ])


def get_eval_transforms_torchvision():
    """Torchvision-based eval transforms (fallback)."""
    return T.Compose([
        T.Resize(IMAGE_SIZE),
        T.ToTensor(),
        T.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
    ])


# ─── Public Interface ─────────────────────────────────────────────────────────

def get_train_transforms():
    """
    Returns the best available training augmentation pipeline.
    Prefers albumentations if installed, falls back to torchvision.
    """
    if ALBUMENTATIONS_AVAILABLE:
        return get_train_transforms_albumentations()
    elif TORCH_AVAILABLE:
        log.warning("Using torchvision transforms — install albumentations for better augmentation.")
        return get_train_transforms_torchvision()
    else:
        raise ImportError(
            "Neither albumentations nor torchvision is installed. "
            "Run: pip install albumentations torch torchvision"
        )


def get_eval_transforms():
    """
    Returns the evaluation-only transform pipeline.
    Prefers albumentations if installed, falls back to torchvision.
    """
    if ALBUMENTATIONS_AVAILABLE:
        return get_eval_transforms_albumentations()
    elif TORCH_AVAILABLE:
        return get_eval_transforms_torchvision()
    else:
        raise ImportError("Neither albumentations nor torchvision is installed.")


def apply_transform_to_image(image_path: str | Path, transform) -> "torch.Tensor | None":
    """
    Loads an image from disk and applies a transform pipeline.
    Handles both albumentations (expects numpy/BGR→RGB) and torchvision (expects PIL).

    Args:
        image_path: Path to image file.
        transform: Transform pipeline (albumentations or torchvision).

    Returns:
        Transformed tensor, or None on failure.
    """
    try:
        if ALBUMENTATIONS_AVAILABLE and isinstance(transform, A.Compose):
            # Albumentations expects RGB numpy array
            img_bgr = cv2.imread(str(image_path))
            if img_bgr is None:
                log.error("Could not read image: %s", image_path)
                return None
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            result = transform(image=img_rgb)
            return result["image"]
        else:
            # Torchvision expects PIL Image
            pil_img = Image.open(str(image_path)).convert("RGB")
            return transform(pil_img)
    except Exception as e:
        log.error("Transform failed for %s: %s", image_path, e)
        return None


def get_augmentation_info() -> dict:
    """Returns metadata about the current augmentation setup."""
    return {
        "albumentations_available": ALBUMENTATIONS_AVAILABLE,
        "torch_available": TORCH_AVAILABLE,
        "image_size": IMAGE_SIZE,
        "normalization_mean": IMAGE_MEAN,
        "normalization_std": IMAGE_STD,
        "backend": "albumentations" if ALBUMENTATIONS_AVAILABLE else "torchvision",
    }
