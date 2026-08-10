"""
backend/services.py
===================
The Coordinator service for the Fake Currency Detection backend.

This service acts as the bridge between the API layer and the underlying
ML and Security modules. It keeps the ML model loaded in memory and
coordinates the processing pipeline for an uploaded image.
"""

import sys
import time
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import DEFAULT_CURRENCY
from utils.logger import get_logger

# Import ML Engine (Module 3)
try:
    from ml.predict import CurrencyPredictor
    from ml.explainability import GradCAM
    import torch
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False

# Import Security Engine (Module 4)
from security.quality_checker import check_quality
from security.note_localizer import localize_note
from security.zone_extractor import extract_zones
from security.zone_analyzer import analyze_zones, summarize_results

log = get_logger(__name__)


class AnalysisException(Exception):
    """Custom exception for errors during the analysis pipeline."""
    def __init__(self, message: str, code: str = "ANALYSIS_ERROR"):
        self.message = message
        self.code = code
        super().__init__(self.message)


class AnalysisCoordinator:
    """
    Coordinates the full fake currency detection pipeline.
    Maintains a long-lived instance of the ML model for fast inference.
    """

    def __init__(self, currency: str = DEFAULT_CURRENCY):
        self.currency = currency
        self._predictor = None
        self._grad_cam = None
        
        # Eagerly load the model at startup
        self._load_model()

    def _load_model(self):
        """Loads the CNN model into memory."""
        if not ML_AVAILABLE:
            log.warning("ML Engine not available. Backend will run in fallback mode.")
            return

        try:
            log.info("Backend initializing ML Predictor for %s...", self.currency)
            self._predictor = CurrencyPredictor(currency=self.currency)
            
            # Initialize Grad-CAM on the final conv layer of EfficientNet backbone
            target_layer = self._predictor._model.backbone.conv_head
            self._grad_cam = GradCAM(self._predictor._model, target_layer)
            
            log.info("ML Predictor and Grad-CAM initialized successfully.")
        except Exception as e:
            log.error("Failed to initialize ML Predictor: %s", e)
            self._predictor = None
            self._grad_cam = None

    def get_model_version(self) -> str:
        if self._predictor and hasattr(self._predictor, "_meta"):
            return self._predictor._meta.get("version", "unknown")
        return "not_loaded"

    def analyze_image(self, image_bytes: bytes) -> dict:
        """
        The master pipeline:
        1. Decode bytes → OpenCV array
        2. Quality Gate (Blur/Brightness check)
        3. Localize Note (Perspective warp)
        4. Predict (CNN - Module 3)
        5. Extract & Analyze Zones (CV - Module 4)
        6. Combine and return results
        """
        t_start = time.time()
        
        # 1. Decode Image
        try:
            np_arr = np.frombuffer(image_bytes, np.uint8)
            img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise AnalysisException("Could not decode image bytes.", "INVALID_IMAGE")
        except Exception as e:
            raise AnalysisException(f"Image decode failed: {e}", "DECODE_ERROR")

        # 2. Quality Gate (Module 4)
        quality_report = check_quality(img_bgr)
        if not quality_report.is_acceptable:
            # We reject the image immediately if it's too bad to analyze
            raise AnalysisException(quality_report.message, quality_report.quality.name)

        # 3. Localize Note (Module 4)
        loc_result = localize_note(img_bgr)
        # We always use the best image available (rectified or fallback)
        note_img = loc_result.best_image

        # 4. ML Inference (Module 3)
        # We convert to RGB for the ML model because that's what it expects
        img_rgb = cv2.cvtColor(note_img, cv2.COLOR_BGR2RGB)
        
        ml_result_dict = {}
        heatmap_b64 = None
        scan_id = "unknown"
        if self._predictor:
            ml_pred = self._predictor.predict(img_rgb)
            if not ml_pred.success:
                raise AnalysisException(f"ML inference failed: {ml_pred.error}", "ML_ERROR")
            
            scan_id = ml_pred.scan_id
            ml_result_dict = {
                "is_fake": ml_pred.label == "FAKE",
                "confidence": ml_pred.confidence,
                "risk_level": ml_pred.risk_level,
                "risk_label": ml_pred.risk_label,
            }
            
            # 4b. Grad-CAM Explainability (Module 7)
            if self._grad_cam and ml_pred.tensor is not None:
                try:
                    # Move tensor to the device where the model is
                    tensor = ml_pred.tensor.to(next(self._predictor._model.parameters()).device)
                    # Generate the heatmap
                    cam = self._grad_cam.generate_heatmap(tensor)
                    if cam is not None:
                        # Overlay on the rectified note (note_img is BGR)
                        overlay = self._grad_cam.overlay_heatmap(note_img, cam)
                        heatmap_b64 = self._grad_cam.encode_base64(overlay)
                except Exception as e:
                    log.warning("Grad-CAM generation failed: %s", e)
        else:
            # Fallback if ML isn't available
            ml_result_dict = {
                "is_fake": False,
                "confidence": 0.0,
                "risk_level": "LOW",
                "risk_label": "ML Model Offline",
            }

        # 5. Security Zone Analysis (Module 4)
        zones = extract_zones(note_img)
        zone_analysis = analyze_zones(zones)
        zone_summary = summarize_results(zone_analysis)

        # 6. Combine Results
        processing_time_ms = int((time.time() - t_start) * 1000)

        response_dict = {
            "scan_id": scan_id,
            "is_fake": ml_result_dict["is_fake"],
            "confidence": ml_result_dict["confidence"],
            "risk_level": ml_result_dict["risk_level"],
            "risk_label": ml_result_dict["risk_label"],
            "heatmap_base64": heatmap_b64,
            "zones_analyzed": zone_summary["pass_count"] + zone_summary["fail_count"] + zone_summary["suspicious_count"],
            "zones_passed": zone_summary["pass_count"],
            "zones_failed": zone_summary["fail_count"],
            "zone_details": zone_summary["zones"],
            "processing_ms": processing_time_ms,
            "model_version": self.get_model_version(),
        }

        log.info("Analysis complete for scan %s in %dms (Risk: %s)", 
                 scan_id, processing_time_ms, ml_result_dict["risk_level"])

        return response_dict

# Singleton instance to be shared across API requests
coordinator = AnalysisCoordinator()
