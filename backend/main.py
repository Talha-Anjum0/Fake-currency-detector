"""
backend/main.py
===============
FastAPI application entry point.

Creates the FastAPI app, configures CORS, and mounts the API routers.
Run this using Uvicorn:
    uvicorn backend.main:app --reload
"""

import sys
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config.settings import API_PREFIX, ALLOWED_ORIGINS
from config.constants import APP_NAME, APP_VERSION
from backend.api import router as api_router
from utils.logger import get_logger

log = get_logger(__name__)

# Create the FastAPI application
app = FastAPI(
    title=APP_NAME,
    version=APP_VERSION,
    description="Backend API for the Fake Currency Detection System."
)

# Configure CORS (Cross-Origin Resource Sharing)
# This is required so the Frontend (Next.js) running on a different port
# can make requests to this backend API without being blocked by the browser.
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount the routers under the configured API prefix (e.g., "/api/v1")
app.include_router(api_router, prefix=API_PREFIX)


@app.on_event("startup")
async def startup_event():
    """Executes when the server starts up."""
    log.info("Starting up FastAPI Server for %s v%s", APP_NAME, APP_VERSION)
    log.info("API exposed at %s", API_PREFIX)


@app.on_event("shutdown")
async def shutdown_event():
    """Executes when the server shuts down."""
    log.info("Shutting down FastAPI Server.")


if __name__ == "__main__":
    import uvicorn
    # If run directly via `python backend/main.py`, start the server.
    # Note: For production or development with auto-reload, use the CLI:
    # `uvicorn backend.main:app --reload`
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
