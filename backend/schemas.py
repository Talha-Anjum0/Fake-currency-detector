"""
backend/schemas.py
==================
Pydantic schemas for the FastAPI backend.

These schemas define the exact JSON structure of all API responses.
Using Pydantic ensures data validation and automatic OpenAPI (Swagger)
documentation generation.
"""

from typing import Dict, Optional, Any
from pydantic import BaseModel, Field


# ─── Common Responses ────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = Field(..., description="Server status, e.g., 'ok'")
    version: str = Field(..., description="API version")
    model_version: str = Field(..., description="Currently loaded ML model version")
    currency: str = Field(..., description="Default currency setting")


class ErrorResponse(BaseModel):
    error: str = Field(..., description="Error message")
    code: str = Field("INTERNAL_ERROR", description="Error code")


# ─── Prediction Responses ────────────────────────────────────────────────────

class ZoneResultSchema(BaseModel):
    status: str = Field(..., description="PASS, FAIL, SUSPICIOUS, or SKIPPED")
    score: float = Field(..., description="Score from 0.0 to 1.0 (1.0 is best)")
    reason: str = Field(..., description="Human-readable explanation of the result")


class PredictResponse(BaseModel):
    """
    Combined response containing both the CNN (Brain) result
    and the Zone Analysis (Detective) result.
    """
    scan_id: str = Field(..., description="Unique ID for this scan")
    
    # ML Engine Results (The Brain)
    is_fake: bool = Field(..., description="True if the model predicts the note is fake")
    confidence: float = Field(..., description="Confidence score from 0.0 to 1.0")
    risk_level: str = Field(..., description="LOW, MEDIUM, or HIGH")
    risk_label: str = Field(..., description="Human-readable risk verdict")
    
    # Security Engine Results (The Detective)
    heatmap_base64: Optional[str] = None
    zones_analyzed: int = Field(..., description="Number of security zones successfully analyzed")
    zones_passed: int = Field(..., description="Number of zones that passed")
    zones_failed: int = Field(..., description="Number of zones that failed")
    zone_details: Dict[str, ZoneResultSchema] = Field(
        ..., description="Detailed breakdown of each security zone"
    )
    
    # Performance & Debugging
    processing_ms: int = Field(..., description="Total time taken in milliseconds")
    model_version: str = Field(..., description="Version of the ML model used")
