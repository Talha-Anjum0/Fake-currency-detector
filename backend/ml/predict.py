"""
ml/predict.py
=============
Single-image inference engine — the runtime prediction interface.

This is the file called every time a user submits a currency note photo.
It handles the full pipeline from raw image → structured prediction result.

Pipeline:
    1. Validate image quality (blur, brightness, size)
    2. Load image → apply eval transforms (NO augmentation)
    3. Run through loaded model
    4. Apply softmax → confidence scores
    5. Assign risk level based on thresholds
    6. Return PredictionResult dataclass

Usage:
    from ml.predict import predict_image

    result = predict_image("path/to/note.jpg")
    print(result.risk_level)    # 'HIGH', 'MEDIUM', or 'LOW'
    print(result.confidence)    # 0.9472
    print(result.label)         # 'FAKE'
"""

import sys
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional, Union, Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import (
    CONFIDENCE_THRESHOLDS, DEFAULT_CURRENCY, DEFAULT_DENOMINATION,
    MAX_BLUR_THRESHOLD, MIN_BRIGHTNESS, MAX_BRIGHTNESS,
    MIN_IMAGE_WIDTH, MIN_IMAGE_HEIGHT,
)
from config.constants import NoteLabel, RiskLevel, ImageQuality
from utils.helpers import (
    load_image, compute_image_sharpness,
    compute_image_brightness, generate_scan_id, format_confidence
)
from data.augmentation import get_eval_transforms, apply_transform_to_image
from ml.model_registry import ModelRegistry
from utils.logger import get_logger

log = get_logger(__name__)

try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import numpy as np
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


# ─── Result Dataclass ─────────────────────────────────────────────────────────

@dataclass
class PredictionResult:
    """
    Structured result returned by predict_image().

    All fields are populated even on failure — check `success` first.
    """
    # Identity
    scan_id:        str   = ""
    currency:       str   = "PKR"
    denomination:   str   = "mixed"
    model_version:  str   = "unknown"

    # Core prediction
    success:        bool  = False
    label:          str   = ""           # 'REAL' or 'FAKE'
    label_int:      int   = -1           # 0=Real, 1=Fake
    confidence:     float = 0.0          # Probability of predicted class
    real_score:     float = 0.0          # P(Real)
    fake_score:     float = 0.0          # P(Fake)

    # Risk level
    risk_level:     str   = ""           # 'LOW', 'MEDIUM', 'HIGH'
    risk_label:     str   = ""           # Human-readable verdict

    # Image quality
    image_quality:  str   = ""           # ImageQuality enum name
    quality_message: str  = ""           # User-facing quality message

    # Performance
    processing_ms:  int   = 0

    # Error info (populated on failure)
    error:          str   = ""
    
    # Internal usage
    tensor:         Optional[Any] = None


# ─── Predictor Class (Singleton-friendly) ─────────────────────────────────────

class CurrencyPredictor:
    """
    Loads the model once and keeps it in memory for repeated predictions.

    Use this for the backend API where you don't want to reload the model
    on every request — load once at server startup, predict many times.

    Example:
        predictor = CurrencyPredictor(currency="PKR")
        result    = predictor.predict("path/to/note.jpg")
    """

    def __init__(
        self,
        currency: str    = DEFAULT_CURRENCY,
        version: str     = "best",
        device: Optional["torch.device"] = None,
    ):
        self.currency  = currency
        self.version   = version
        self.transform = get_eval_transforms()
        self._model    = None
        self._meta     = None
        self._device   = device

        # Load model eagerly
        self._load_model()

    def _load_model(self):
        """Loads model from registry into memory."""
        try:
            registry = ModelRegistry()
            if self.version == "best":
                self._model, self._meta = registry.load_best_model(self.currency)
            else:
                self._model, self._meta = registry.load_model(self.currency, self.version)

            if self._device is None:
                self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            self._model = self._model.to(self._device)
            self._model.eval()
            log.info(
                "Model loaded: %s v%s on %s",
                self.currency, self._meta.get("version", "?"), self._device
            )
        except Exception as e:
            log.error("Failed to load model: %s", e)
            raise

    def predict(
        self,
        image_input: Union[str, Path, "np.ndarray"],
    ) -> PredictionResult:
        """
        Predicts whether a currency note is real or fake.

        Args:
            image_input: File path (str/Path) or RGB numpy array.

        Returns:
            PredictionResult with all fields populated.
        """
        t_start  = time.time()
        scan_id  = generate_scan_id()
        result   = PredictionResult(
            scan_id=scan_id,
            currency=self.currency,
            denomination=self._meta.get("denomination", DEFAULT_DENOMINATION),
            model_version=self._meta.get("version", "unknown"),
        )

        try:
            # ── Step 1: Load image ────────────────────────────────────────────
            if isinstance(image_input, np.ndarray):
                img_rgb = image_input
            else:
                img_bgr = load_image(image_input)
                if img_bgr is None:
                    result.error = f"Cannot read image: {image_input}"
                    result.image_quality = ImageQuality.CORRUPT.name
                    result.quality_message = ImageQuality.CORRUPT.value
                    return result
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            # ── Step 2: Quality gate ──────────────────────────────────────────
            quality, quality_msg = _check_image_quality(img_rgb)
            result.image_quality    = quality.name
            result.quality_message  = quality_msg

            if quality in (ImageQuality.CORRUPT, ImageQuality.TOO_SMALL):
                result.error = quality_msg
                return result

            # Allow blurry/dark images through with a warning
            if quality not in (ImageQuality.GOOD,):
                log.warning("Low quality image (continuing): %s", quality_msg)

            # ── Step 3: Transform ─────────────────────────────────────────────
            import albumentations as A
            if isinstance(self.transform, A.Compose):
                img_tensor = self.transform(image=img_rgb)["image"]
            else:
                from PIL import Image as PILImage
                img_tensor = self.transform(PILImage.fromarray(img_rgb))

            img_tensor = img_tensor.unsqueeze(0).to(self._device, dtype=torch.float32)

            # ── Step 4: Inference ─────────────────────────────────────────────
            with torch.no_grad():
                logits = self._model(img_tensor)
                probs  = F.softmax(logits, dim=1)[0]

            real_prob  = float(probs[NoteLabel.REAL].item())
            fake_prob  = float(probs[NoteLabel.FAKE].item())
            pred_label = int(torch.argmax(probs).item())
            confidence = float(probs[pred_label].item())

            # ── Step 5: Risk level assignment ─────────────────────────────────
            risk_level, risk_label = _assign_risk(fake_prob)

            # ── Populate result ───────────────────────────────────────────────
            result.success      = True
            result.label        = "FAKE" if pred_label == NoteLabel.FAKE else "REAL"
            result.label_int    = pred_label
            result.confidence   = confidence
            result.real_score   = real_prob
            result.fake_score   = fake_prob
            result.risk_level   = risk_level
            result.risk_label   = risk_label
            result.tensor       = img_tensor

        except Exception as e:
            log.error("Prediction failed for scan %s: %s", scan_id, e)
            result.error = str(e)
        finally:
            result.processing_ms = int((time.time() - t_start) * 1000)

        log.info(
            "Scan %s: %s (%.1f%%) | Risk: %s | %dms",
            scan_id, result.label, confidence * 100,
            result.risk_level, result.processing_ms
        ) if result.success else log.warning(
            "Scan %s failed: %s", scan_id, result.error
        )

        return result


# ─── Module-Level Convenience Function ────────────────────────────────────────

_default_predictor: Optional[CurrencyPredictor] = None


def predict_image(
    image_input: Union[str, Path, "np.ndarray"],
    currency: str = DEFAULT_CURRENCY,
) -> PredictionResult:
    """
    Convenience function — loads model once, caches it, predicts.

    For one-off scripts and CLI use. For high-throughput APIs,
    use CurrencyPredictor directly (explicit lifecycle control).

    Args:
        image_input: File path or RGB numpy array.
        currency: Currency code.

    Returns:
        PredictionResult.
    """
    global _default_predictor
    if _default_predictor is None or _default_predictor.currency != currency:
        _default_predictor = CurrencyPredictor(currency=currency)
    return _default_predictor.predict(image_input)


# ─── Quality Gate ─────────────────────────────────────────────────────────────

def _check_image_quality(img_rgb: "np.ndarray"):
    """
    Checks image quality before running inference.

    Returns:
        (ImageQuality enum, user-facing message string)
    """
    h, w = img_rgb.shape[:2]

    # Size check
    if w < MIN_IMAGE_WIDTH or h < MIN_IMAGE_HEIGHT:
        return (
            ImageQuality.TOO_SMALL,
            f"Image too small ({w}×{h}px). Use a higher resolution photo."
        )

    # Convert to BGR for OpenCV functions
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    # Blur check
    gray      = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    sharpness = compute_image_sharpness(img_bgr)
    if sharpness < MAX_BLUR_THRESHOLD:
        return (
            ImageQuality.BLURRY,
            f"Image is blurry (sharpness={sharpness:.0f}). "
            "Hold camera steady and ensure note is in focus."
        )

    # Brightness check
    brightness = compute_image_brightness(img_bgr)
    if brightness < MIN_BRIGHTNESS:
        return (
            ImageQuality.TOO_DARK,
            f"Image is too dark (brightness={brightness:.0f}). "
            "Improve lighting and try again."
        )
    if brightness > MAX_BRIGHTNESS:
        return (
            ImageQuality.TOO_BRIGHT,
            f"Image is overexposed (brightness={brightness:.0f}). "
            "Reduce flash/lighting and try again."
        )

    return ImageQuality.GOOD, "Image quality is good."


def _assign_risk(fake_prob: float):
    """
    Maps fake probability to a risk level.

    Thresholds from config/settings.py CONFIDENCE_THRESHOLDS:
        GENUINE key (0.85) : fake_prob >= 0.85  → HIGH  (counterfeit)
        SUSPICIOUS key (0.60): fake_prob 0.60–0.85 → MEDIUM (suspicious)
        below SUSPICIOUS    : fake_prob < 0.60   → LOW   (genuine)
    """
    high_threshold = CONFIDENCE_THRESHOLDS.get("GENUINE", 0.85)
    mid_threshold  = CONFIDENCE_THRESHOLDS.get("SUSPICIOUS", 0.60)

    if fake_prob >= high_threshold:
        return RiskLevel.HIGH.name,   "Counterfeit Detected — Do NOT accept"
    elif fake_prob >= mid_threshold:
        return RiskLevel.MEDIUM.name, "Suspicious — Requires Manual Verification"
    else:
        return RiskLevel.LOW.name,    "Genuine — Note Appears Authentic"


# ─── CLI Entry Point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Predict if a currency note is fake.")
    parser.add_argument("image", help="Path to currency note image")
    parser.add_argument("--currency", default=DEFAULT_CURRENCY, help="Currency code")
    args = parser.parse_args()

    result = predict_image(args.image, currency=args.currency)

    print("\n" + "="*50)
    print(f"  SCAN ID    : {result.scan_id}")
    print(f"  VERDICT    : {result.label}  ({result.risk_label})")
    print(f"  CONFIDENCE : {format_confidence(result.confidence)}")
    print(f"  Real score : {format_confidence(result.real_score)}")
    print(f"  Fake score : {format_confidence(result.fake_score)}")
    print(f"  Risk level : {result.risk_level}")
    print(f"  Processing : {result.processing_ms}ms")
    if result.error:
        print(f"  ERROR      : {result.error}")
    print("="*50)
