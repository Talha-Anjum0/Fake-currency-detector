"""
security/__init__.py
====================
Security Analysis Engine for Fake Currency Detection System v2.0

Exposes the three primary interfaces used by the FastAPI backend:
  - analyze_note()       : full pipeline (localize → extract → analyze)
  - check_quality()      : pre-flight image quality gate
  - ZoneResult           : result dataclass
"""

from security.quality_checker import check_quality, QualityReport
from security.note_localizer  import localize_note, LocalizationResult
from security.zone_extractor  import extract_zones
from security.zone_analyzer   import analyze_zones, ZoneResult

__all__ = [
    "check_quality",   "QualityReport",
    "localize_note",   "LocalizationResult",
    "extract_zones",
    "analyze_zones",   "ZoneResult",
]
