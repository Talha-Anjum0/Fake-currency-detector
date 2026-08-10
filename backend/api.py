"""
backend/api.py
==============
FastAPI Routers defining the API endpoints.
"""

import sys
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException, status
from fastapi.responses import JSONResponse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.constants import APP_VERSION
from config.settings import DEFAULT_CURRENCY, MAX_UPLOAD_BYTES, ALLOWED_EXTENSIONS
from backend.schemas import HealthResponse, PredictResponse, ErrorResponse
from backend.services import coordinator, AnalysisException
from utils.logger import get_logger

log = get_logger(__name__)

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint.
    Used by load balancers and the frontend to verify the backend is alive.
    """
    return HealthResponse(
        status="ok",
        version=APP_VERSION,
        model_version=coordinator.get_model_version(),
        currency=DEFAULT_CURRENCY
    )


@router.post(
    "/predict", 
    response_model=PredictResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Bad Request (e.g., blurry image)"},
        413: {"model": ErrorResponse, "description": "Payload Too Large"},
        415: {"model": ErrorResponse, "description": "Unsupported Media Type"}
    }
)
def predict(file: UploadFile = File(...)):
    """
    Main endpoint for fake currency detection.
    Accepts a single image file upload and returns the combined ML + Security analysis.
    """
    log.info("Received prediction request for file: %s", file.filename)

    # 1. Validate extension
    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        log.warning("Rejected file %s: Unsupported extension", file.filename)
        return JSONResponse(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            content=ErrorResponse(
                error=f"Unsupported file type '{ext}'. Allowed types: {', '.join(ALLOWED_EXTENSIONS)}",
                code="INVALID_EXTENSION"
            ).model_dump()
        )

    # 2. Read and validate file size
    image_bytes = file.file.read()
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        log.warning("Rejected file %s: Too large (%.1f MB)", 
                    file.filename, len(image_bytes)/(1024*1024))
        return JSONResponse(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            content=ErrorResponse(
                error=f"File is too large. Maximum size is {MAX_UPLOAD_BYTES / (1024*1024):.0f}MB.",
                code="FILE_TOO_LARGE"
            ).model_dump()
        )
        
    if len(image_bytes) == 0:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=ErrorResponse(
                error="Uploaded file is empty.",
                code="EMPTY_FILE"
            ).model_dump()
        )

    # 3. Process the image through the Coordinator
    try:
        result_dict = coordinator.analyze_image(image_bytes)
        return PredictResponse(**result_dict)
        
    except AnalysisException as e:
        # These are expected errors like "Image too blurry" or "Note not found"
        log.warning("Analysis rejected: %s (Code: %s)", e.message, e.code)
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=ErrorResponse(
                error=e.message,
                code=e.code
            ).model_dump()
        )
        
    except Exception as e:
        # Unexpected crashes
        log.error("Unhandled error during prediction: %s", e, exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error="An internal server error occurred while analyzing the image.",
                code="INTERNAL_ERROR"
            ).model_dump()
        )
