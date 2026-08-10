"""
ml/__init__.py
==============
Core ML Engine package for Fake Currency Detection System v2.0
"""
from ml.model           import CurrencyDetector
from ml.predict         import predict_image, PredictionResult
from ml.model_registry  import ModelRegistry

__all__ = ["CurrencyDetector", "predict_image", "PredictionResult", "ModelRegistry"]
