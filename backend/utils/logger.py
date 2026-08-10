"""
utils/logger.py
===============
Centralized structured logging for the Fake Currency Detection system.

Usage:
    from utils.logger import get_logger
    log = get_logger(__name__)
    log.info("Processing image: %s", filename)
    log.warning("Low confidence prediction: %.2f", confidence)
    log.error("Failed to load model: %s", str(e))
"""

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

# Import settings — use defaults if config not yet set up
try:
    from config.settings import (
        LOG_LEVEL, LOG_FORMAT, LOG_DATE_FORMAT,
        LOG_FILE, LOG_MAX_BYTES, LOG_BACKUP_COUNT
    )
except ImportError:
    LOG_LEVEL       = "INFO"
    LOG_FORMAT      = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
    LOG_FILE        = Path("logs/app.log")
    LOG_MAX_BYTES   = 10 * 1024 * 1024
    LOG_BACKUP_COUNT = 5

# Ensure log directory exists
Path(LOG_FILE).parent.mkdir(parents=True, exist_ok=True)

# ─── Custom Formatter with Color Support (console only) ───────────────────────
class ColoredConsoleFormatter(logging.Formatter):
    """Adds ANSI color codes to console log output for readability."""

    COLORS = {
        logging.DEBUG:    "\033[36m",    # Cyan
        logging.INFO:     "\033[32m",    # Green
        logging.WARNING:  "\033[33m",    # Yellow
        logging.ERROR:    "\033[31m",    # Red
        logging.CRITICAL: "\033[35m",    # Magenta
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelno, self.RESET)
        record.levelname = f"{color}{record.levelname:<8}{self.RESET}"
        return super().format(record)


# ─── Logger Factory ───────────────────────────────────────────────────────────
_configured_loggers: dict[str, logging.Logger] = {}

def get_logger(name: str) -> logging.Logger:
    """
    Returns a named logger with both console and rotating file handlers.
    Safe to call multiple times — returns the same logger instance.

    Args:
        name: Logger name, typically __name__ of the calling module.

    Returns:
        Configured logging.Logger instance.
    """
    if name in _configured_loggers:
        return _configured_loggers[name]

    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, LOG_LEVEL.upper(), logging.INFO))

    # Avoid adding duplicate handlers if logger already has some
    if logger.handlers:
        _configured_loggers[name] = logger
        return logger

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=LOG_DATE_FORMAT)

    # ── Console Handler (colored) ──────────────────────────────────────────
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(ColoredConsoleFormatter(fmt=LOG_FORMAT, datefmt=LOG_DATE_FORMAT))
    console_handler.setLevel(logging.DEBUG)

    # ── File Handler (rotating, plain text) ───────────────────────────────
    file_handler = RotatingFileHandler(
        filename=LOG_FILE,
        maxBytes=LOG_MAX_BYTES,
        backupCount=LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG)

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    # Don't propagate to root logger to avoid duplicate output
    logger.propagate = False

    _configured_loggers[name] = logger
    return logger


# ─── Application-level startup log ────────────────────────────────────────────
def log_startup_info() -> None:
    """Logs system startup banner."""
    try:
        from config.constants import APP_NAME, APP_VERSION
    except ImportError:
        APP_NAME, APP_VERSION = "Fake Currency Detection", "2.0.0"

    log = get_logger("startup")
    log.info("=" * 60)
    log.info("  %s v%s", APP_NAME, APP_VERSION)
    log.info("  Logging to: %s", LOG_FILE)
    log.info("  Log Level : %s", LOG_LEVEL)
    log.info("=" * 60)
