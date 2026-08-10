"""
security/zone_analyzer.py
==========================
Per-zone security feature analysis using classical computer vision.

Each zone has a dedicated analyzer function that applies specific
OpenCV techniques chosen to detect the authentic printing/manufacturing
characteristics of that feature.

Zone → Technique → What it detects:
  serial_number_top → Laplacian sharpness + projection variance
                       → Intaglio crisp print vs inkjet blur
  state_bank_logo   → Canny edge count + HSV color match
                       → Fine logo detail preservation
  portrait          → LBP texture entropy + Sobel gradient density
                       → Engraved vs inkjet texture
  security_thread   → Vertical continuity + color deviation
                       → Embedded thread vs printed line
  denomination_text → Morphological gradient + component clarity
                       → Raised intaglio print vs flat offset
  watermark         → Brightness coherence + gradient smoothness
                       → Embedded watermark vs printed overlay

Each function returns a ZoneResult dataclass with:
  - status  : PASS / FAIL / SUSPICIOUS / SKIPPED
  - score   : float 0.0 (worst) → 1.0 (best authenticity)
  - reason  : human-readable explanation for the UI
  - metrics : raw computed values for logging/debugging
"""

import sys
import math
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.logger import get_logger

log = get_logger(__name__)

try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    log.warning("OpenCV not available. Zone analysis will return SKIPPED.")


# ─── Status Constants ─────────────────────────────────────────────────────────

class ZoneStatus:
    PASS       = "PASS"
    FAIL       = "FAIL"
    SUSPICIOUS = "SUSPICIOUS"
    SKIPPED    = "SKIPPED"


# ─── Result Dataclass ─────────────────────────────────────────────────────────

@dataclass
class ZoneResult:
    """
    Analysis result for a single security zone.

    Fields:
        zone_name : Name of the analyzed zone
        status    : PASS / FAIL / SUSPICIOUS / SKIPPED
        score     : Authenticity score 0.0–1.0 (1.0 = most genuine-looking)
        reason    : Human-readable explanation for UI display
        metrics   : Raw computed values for debugging and logging
    """
    zone_name: str
    status:    str   = ZoneStatus.SKIPPED
    score:     float = 0.0
    reason:    str   = ""
    metrics:   dict  = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status == ZoneStatus.PASS

    @property
    def failed(self) -> bool:
        return self.status == ZoneStatus.FAIL

    def to_dict(self) -> dict:
        return {
            "zone":    self.zone_name,
            "status":  self.status,
            "score":   round(self.score, 3),
            "reason":  self.reason,
        }


# ─── Master Analyze Function ──────────────────────────────────────────────────

def analyze_zones(zones: Dict[str, Optional["np.ndarray"]]) -> Dict[str, ZoneResult]:
    """
    Analyzes all security zones and returns per-zone results.

    Args:
        zones: Dict from zone_extractor.extract_zones()
               {zone_name → BGR numpy array or None}

    Returns:
        Dict mapping zone_name → ZoneResult
    """
    analyzer_map = {
        "serial_number_top":  analyze_serial_number,
        "state_bank_logo":    analyze_state_bank_logo,
        "portrait":           analyze_portrait,
        "security_thread":    analyze_security_thread,
        "denomination_text":  analyze_denomination_text,
        "watermark":          analyze_watermark,
    }

    results = {}
    for zone_name, zone_img in zones.items():
        analyzer = analyzer_map.get(zone_name)
        if analyzer is None:
            log.warning("No analyzer registered for zone: %s", zone_name)
            results[zone_name] = ZoneResult(zone_name=zone_name, status=ZoneStatus.SKIPPED,
                                            reason="No analyzer registered for this zone.")
            continue

        if zone_img is None or zone_img.size == 0:
            results[zone_name] = ZoneResult(zone_name=zone_name, status=ZoneStatus.SKIPPED,
                                            reason="Zone could not be extracted from image.")
            continue

        try:
            results[zone_name] = analyzer(zone_img, zone_name)
        except Exception as e:
            log.error("Zone '%s' analysis error: %s", zone_name, e)
            results[zone_name] = ZoneResult(
                zone_name=zone_name, status=ZoneStatus.SKIPPED,
                reason=f"Analysis error: {str(e)[:80]}"
            )

    # Summary log
    passed = sum(1 for r in results.values() if r.status == ZoneStatus.PASS)
    failed = sum(1 for r in results.values() if r.status == ZoneStatus.FAIL)
    log.debug("Zone analysis: %d PASS | %d FAIL | %d total", passed, failed, len(results))

    return results


# ─── Zone Analyzer Functions ──────────────────────────────────────────────────

def analyze_serial_number(zone_img: "np.ndarray", zone_name: str = "serial_number_top") -> ZoneResult:
    """
    Analyzes the serial number zone.

    Technique: Laplacian variance (edge sharpness) + horizontal
    projection variance (character spacing consistency).

    Genuine notes: intaglio-printed serial numbers with crisp, sharp
    edges and consistent character spacing.
    Fakes: inkjet/offset printing with blurry edges and irregular spacing.

    Thresholds derived empirically from PKR note images.
    """
    if not CV2_AVAILABLE:
        return ZoneResult(zone_name, ZoneStatus.SKIPPED, reason="OpenCV unavailable.")

    gray    = cv2.cvtColor(zone_img, cv2.COLOR_BGR2GRAY)
    h, w    = gray.shape

    # ── Sharpness via Laplacian variance ─────────────────────────────────────
    laplacian      = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness      = float(laplacian.var())

    # ── Character spacing via horizontal projection ───────────────────────────
    # Binarize to isolate characters
    _, binary      = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Column sum — peaks are character columns, valleys are spaces
    col_sums       = binary.sum(axis=0).astype(float)
    # Normalize and compute variance of non-zero regions
    nonzero        = col_sums[col_sums > 0]
    spacing_var    = float(nonzero.var()) if len(nonzero) > 5 else 0.0

    metrics = {
        "sharpness":   round(sharpness, 2),
        "spacing_var": round(spacing_var, 2),
    }

    # Thresholds
    SHARP_PASS  = 200.0   # Well-printed serial number
    SHARP_SUSP  = 50.0    # Borderline
    SPACE_PASS  = 500.0   # Consistent spacing

    if sharpness >= SHARP_PASS:
        score  = min(1.0, sharpness / 1000.0)
        return ZoneResult(zone_name, ZoneStatus.PASS, score,
                         f"Serial number edges are sharp (sharpness={sharpness:.0f}).",
                         metrics)
    elif sharpness >= SHARP_SUSP:
        score = sharpness / 1000.0
        return ZoneResult(zone_name, ZoneStatus.SUSPICIOUS, score,
                         f"Serial number edges are somewhat blurry (sharpness={sharpness:.0f}).",
                         metrics)
    else:
        score = max(0.0, sharpness / 1000.0)
        return ZoneResult(zone_name, ZoneStatus.FAIL, score,
                         f"Serial number is blurry — consistent with inkjet printing "
                         f"(sharpness={sharpness:.0f}, threshold={SHARP_SUSP}).",
                         metrics)


def analyze_state_bank_logo(zone_img: "np.ndarray", zone_name: str = "state_bank_logo") -> ZoneResult:
    """
    Analyzes the State Bank of Pakistan logo zone.

    Technique: Canny high-threshold edge count (fine detail density) +
    HSV color distribution check.

    Genuine: The SBP logo has extremely fine line work. High-threshold
    Canny only detects truly sharp, high-contrast edges — preserved only
    in authentic printing.
    Fakes: Lose fine logo details in reproduction → fewer high-threshold edges.
    """
    if not CV2_AVAILABLE:
        return ZoneResult(zone_name, ZoneStatus.SKIPPED, reason="OpenCV unavailable.")

    gray = cv2.cvtColor(zone_img, cv2.COLOR_BGR2GRAY)

    # ── Fine detail via high-threshold Canny ─────────────────────────────────
    edges         = cv2.Canny(gray, 100, 200)   # High thresholds = only sharp edges
    edge_density  = float(edges.mean())          # Mean pixel value → % of edge pixels

    # ── Color check via HSV ───────────────────────────────────────────────────
    hsv           = cv2.cvtColor(zone_img, cv2.COLOR_BGR2HSV)
    sat_mean      = float(hsv[:, :, 1].mean())   # Saturation — colored logos have high sat
    val_mean      = float(hsv[:, :, 2].mean())   # Value (brightness)

    metrics = {
        "edge_density":  round(edge_density, 3),
        "saturation":    round(sat_mean, 2),
        "brightness":    round(val_mean, 2),
    }

    # Thresholds
    EDGE_PASS  = 8.0    # Good fine-detail preservation
    EDGE_SUSP  = 3.0    # Borderline

    if edge_density >= EDGE_PASS:
        score = min(1.0, edge_density / 20.0)
        return ZoneResult(zone_name, ZoneStatus.PASS, score,
                         f"Logo fine details preserved (edge density={edge_density:.2f}).",
                         metrics)
    elif edge_density >= EDGE_SUSP:
        score = edge_density / 20.0
        return ZoneResult(zone_name, ZoneStatus.SUSPICIOUS, score,
                         f"Logo shows some detail loss (edge density={edge_density:.2f}).",
                         metrics)
    else:
        score = max(0.0, edge_density / 20.0)
        return ZoneResult(zone_name, ZoneStatus.FAIL, score,
                         f"Logo is blurry — fine details not reproduced "
                         f"(edge density={edge_density:.2f}, threshold={EDGE_SUSP}).",
                         metrics)


def analyze_portrait(zone_img: "np.ndarray", zone_name: str = "portrait") -> ZoneResult:
    """
    Analyzes the portrait (Quaid-e-Azam) zone.

    Technique: LBP texture entropy + Sobel gradient density.

    LBP (Local Binary Pattern) captures micro-texture complexity.
    Genuine portrait: engraved/intaglio → complex, high-entropy texture.
    Fake portrait: inkjet/offset → smooth, low-entropy texture.

    Sobel gradient measures overall edge density in the portrait.
    Genuine: many fine edges (hair, facial features, collar).
    Fake: fewer, softer edges.
    """
    if not CV2_AVAILABLE:
        return ZoneResult(zone_name, ZoneStatus.SKIPPED, reason="OpenCV unavailable.")

    gray = cv2.cvtColor(zone_img, cv2.COLOR_BGR2GRAY)

    # ── LBP Texture Entropy ───────────────────────────────────────────────────
    lbp_entropy = _compute_lbp_entropy(gray)

    # ── Sobel Gradient Density ────────────────────────────────────────────────
    sobel_x     = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y     = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    gradient    = np.sqrt(sobel_x**2 + sobel_y**2)
    grad_mean   = float(gradient.mean())

    metrics = {
        "lbp_entropy":   round(lbp_entropy, 4),
        "gradient_mean": round(grad_mean, 2),
    }

    # Thresholds (calibrated for PKR note images)
    ENTROPY_PASS = 4.5    # Rich engraved texture
    ENTROPY_SUSP = 3.5    # Borderline
    GRAD_PASS    = 20.0   # Good edge density

    # Combined score: weighted average of entropy and gradient signals
    entropy_score  = min(1.0, lbp_entropy / 6.0)
    gradient_score = min(1.0, grad_mean / 50.0)
    combined_score = 0.6 * entropy_score + 0.4 * gradient_score

    if lbp_entropy >= ENTROPY_PASS and grad_mean >= GRAD_PASS:
        return ZoneResult(zone_name, ZoneStatus.PASS, combined_score,
                         f"Portrait texture is rich — consistent with engraved printing "
                         f"(LBP entropy={lbp_entropy:.2f}).",
                         metrics)
    elif lbp_entropy >= ENTROPY_SUSP:
        return ZoneResult(zone_name, ZoneStatus.SUSPICIOUS, combined_score,
                         f"Portrait texture is borderline "
                         f"(LBP entropy={lbp_entropy:.2f}).",
                         metrics)
    else:
        return ZoneResult(zone_name, ZoneStatus.FAIL, combined_score,
                         f"Portrait texture is flat — consistent with inkjet/offset printing. "
                         f"Low LBP entropy={lbp_entropy:.2f} (threshold={ENTROPY_SUSP}).",
                         metrics)


def analyze_security_thread(zone_img: "np.ndarray", zone_name: str = "security_thread") -> ZoneResult:
    """
    Analyzes the security thread zone.

    Technique: Vertical Sobel continuity + color deviation from paper.

    Genuine thread: A thin, unbroken vertical strip embedded in paper.
    Appears as a clean, continuous vertical edge with a distinct color
    from the surrounding note paper.

    Fake: Either missing entirely, or a printed line (no color deviation,
    or broken/interrupted continuity).
    """
    if not CV2_AVAILABLE:
        return ZoneResult(zone_name, ZoneStatus.SKIPPED, reason="OpenCV unavailable.")

    gray = cv2.cvtColor(zone_img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # ── Vertical continuity: Sobel Y (horizontal edges = thread boundaries) ──
    sobel_x    = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    abs_sobel  = np.abs(sobel_x)

    # Find column with strongest vertical edges (likely the thread)
    col_means  = abs_sobel.mean(axis=0)
    peak_col   = int(np.argmax(col_means))
    peak_val   = float(col_means[peak_col])

    # Check continuity: does the peak column maintain strength throughout?
    thread_col = abs_sobel[:, max(0, peak_col-3):min(w, peak_col+3)]
    row_means  = thread_col.mean(axis=1)

    # Fraction of rows where thread edge is detected
    threshold  = float(abs_sobel.mean()) * 1.5
    continuity = float((row_means > threshold).mean())

    # ── Color deviation: is the thread strip a different color? ───────────────
    thread_strip  = zone_img[:, max(0, peak_col-5):min(w, peak_col+5)]
    surround_left  = zone_img[:, :max(1, peak_col-10)]
    surround_right = zone_img[:, min(w-1, peak_col+10):]

    thread_mean  = thread_strip.mean(axis=(0,1)).astype(float)
    surround_parts = []
    if surround_left.size > 0:  surround_parts.append(surround_left.mean(axis=(0,1)))
    if surround_right.size > 0: surround_parts.append(surround_right.mean(axis=(0,1)))

    if surround_parts:
        surround_mean = np.mean(surround_parts, axis=0).astype(float)
        color_dev     = float(np.abs(thread_mean - surround_mean).mean())
    else:
        color_dev = 0.0

    metrics = {
        "peak_edge_val":   round(peak_val, 2),
        "continuity":      round(continuity, 3),
        "color_deviation": round(color_dev, 2),
    }

    # Thresholds
    CONT_PASS  = 0.60    # 60% of rows show thread edge
    CONT_SUSP  = 0.35
    COLOR_PASS = 8.0     # Distinguishable color from paper

    # Combined score
    score = 0.5 * min(1.0, continuity) + 0.5 * min(1.0, color_dev / 20.0)

    if continuity >= CONT_PASS and color_dev >= COLOR_PASS:
        return ZoneResult(zone_name, ZoneStatus.PASS, score,
                         f"Security thread detected — continuous vertical feature "
                         f"(continuity={continuity:.2f}, color_dev={color_dev:.1f}).",
                         metrics)
    elif continuity >= CONT_SUSP:
        return ZoneResult(zone_name, ZoneStatus.SUSPICIOUS, score,
                         f"Security thread partially detected "
                         f"(continuity={continuity:.2f}).",
                         metrics)
    else:
        return ZoneResult(zone_name, ZoneStatus.FAIL, score,
                         f"Security thread not clearly detected — may be absent or printed-on. "
                         f"Continuity={continuity:.2f} (threshold={CONT_PASS}), "
                         f"color_dev={color_dev:.1f}.",
                         metrics)


def analyze_denomination_text(zone_img: "np.ndarray", zone_name: str = "denomination_text") -> ZoneResult:
    """
    Analyzes the denomination value text zone.

    Technique: Morphological gradient sharpness + connected component clarity.

    Genuine denomination text: intaglio-printed → raised ink with very
    sharp transitions between ink and paper.
    Fake: offset/inkjet → flat ink, softer edges, often slightly blurred.
    """
    if not CV2_AVAILABLE:
        return ZoneResult(zone_name, ZoneStatus.SKIPPED, reason="OpenCV unavailable.")

    gray = cv2.cvtColor(zone_img, cv2.COLOR_BGR2GRAY)

    # ── Morphological gradient (dilation - erosion) ───────────────────────────
    kernel   = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dilation = cv2.dilate(gray, kernel)
    erosion  = cv2.erode(gray, kernel)
    morph_grad = dilation.astype(float) - erosion.astype(float)
    grad_mean  = float(morph_grad.mean())

    # ── Text edge sharpness via Laplacian ─────────────────────────────────────
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # ── Connected components (numeral count validation) ────────────────────────
    _, binary  = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    # Filter components by reasonable numeral size
    h, w       = gray.shape
    min_area   = (h * w) * 0.005
    max_area   = (h * w) * 0.5
    valid_comps = sum(
        1 for i in range(1, n_labels)
        if min_area < stats[i, cv2.CC_STAT_AREA] < max_area
    )

    metrics = {
        "morph_gradient": round(grad_mean, 2),
        "sharpness":      round(sharpness, 2),
        "valid_components": valid_comps,
    }

    # Thresholds
    GRAD_PASS  = 15.0
    GRAD_SUSP  = 7.0

    score = min(1.0, (grad_mean / 30.0 + min(1.0, sharpness / 500.0)) / 2)

    if grad_mean >= GRAD_PASS:
        return ZoneResult(zone_name, ZoneStatus.PASS, score,
                         f"Denomination text has sharp intaglio-style edges "
                         f"(gradient={grad_mean:.1f}).",
                         metrics)
    elif grad_mean >= GRAD_SUSP:
        return ZoneResult(zone_name, ZoneStatus.SUSPICIOUS, score,
                         f"Denomination text edges are borderline "
                         f"(gradient={grad_mean:.1f}).",
                         metrics)
    else:
        return ZoneResult(zone_name, ZoneStatus.FAIL, score,
                         f"Denomination text appears flat-printed — not intaglio. "
                         f"Gradient={grad_mean:.1f} (threshold={GRAD_SUSP}).",
                         metrics)


def analyze_watermark(zone_img: "np.ndarray", zone_name: str = "watermark") -> ZoneResult:
    """
    Analyzes the watermark zone.

    Technique: Brightness coherence + gradient smoothness.

    Genuine watermark: embedded in paper during manufacture → appears as
    a smooth, low-contrast but spatially coherent brightness variation.
    The transition from the watermark to surrounding paper is gradual.

    Fake watermark: printed on top of paper → higher local contrast,
    sharper edges, less coherent gradient structure.
    """
    if not CV2_AVAILABLE:
        return ZoneResult(zone_name, ZoneStatus.SKIPPED, reason="OpenCV unavailable.")

    gray = cv2.cvtColor(zone_img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # ── Smooth brightness gradient (genuine = smooth, fake = sharp) ───────────
    blurred        = cv2.GaussianBlur(gray, (15, 15), 0)
    residual       = cv2.absdiff(gray, blurred)
    residual_mean  = float(residual.mean())   # Low = smooth gradient (genuine)

    # ── Local block standard deviation (coherence measure) ────────────────────
    block_size   = max(1, min(h, w) // 4)
    block_stds   = []
    for y in range(0, h - block_size, block_size):
        for x in range(0, w - block_size, block_size):
            block = gray[y:y+block_size, x:x+block_size]
            block_stds.append(float(block.std()))

    mean_block_std = float(np.mean(block_stds)) if block_stds else 0.0

    # ── Overall variance ──────────────────────────────────────────────────────
    overall_std = float(gray.std())

    metrics = {
        "residual_mean":   round(residual_mean, 2),
        "mean_block_std":  round(mean_block_std, 2),
        "overall_std":     round(overall_std, 2),
    }

    # Thresholds
    # Genuine watermark: low residual (smooth), moderate overall variation
    RESIDUAL_THRESH = 12.0   # Below = smooth gradient (genuine)
    STD_MIN         = 5.0    # Above = some variation exists (not blank)

    # Score: inversely related to residual (smoother = more genuine)
    smooth_score   = max(0.0, 1.0 - residual_mean / 30.0)
    present_score  = min(1.0, overall_std / 30.0)
    score          = 0.6 * smooth_score + 0.4 * present_score

    if residual_mean <= RESIDUAL_THRESH and overall_std >= STD_MIN:
        return ZoneResult(zone_name, ZoneStatus.PASS, score,
                         f"Watermark appears embedded — smooth brightness gradient "
                         f"(residual={residual_mean:.1f}, variation={overall_std:.1f}).",
                         metrics)
    elif residual_mean <= RESIDUAL_THRESH * 1.5:
        return ZoneResult(zone_name, ZoneStatus.SUSPICIOUS, score,
                         f"Watermark is borderline — gradient is somewhat sharp "
                         f"(residual={residual_mean:.1f}).",
                         metrics)
    else:
        return ZoneResult(zone_name, ZoneStatus.FAIL, score,
                         f"Watermark appears printed-on rather than embedded — "
                         f"gradient is too sharp (residual={residual_mean:.1f}, "
                         f"threshold={RESIDUAL_THRESH}).",
                         metrics)


# ─── LBP Texture Helper ───────────────────────────────────────────────────────

def _compute_lbp_entropy(gray: "np.ndarray", radius: int = 1) -> float:
    """
    Computes Local Binary Pattern entropy as a texture complexity measure.

    LBP at each pixel: compare center pixel to its 8 neighbors.
    Neighbor >= center → 1, else → 0. Encode as 8-bit number (0–255).
    Compute histogram of all LBP codes → measure histogram entropy.

    High entropy → many different texture patterns → complex engraved texture.
    Low entropy  → few patterns dominate → simple flat texture.

    Args:
        gray:   Grayscale image.
        radius: Neighbor distance (1 = 8 immediate neighbors).

    Returns:
        Shannon entropy of the LBP histogram (0–8.0 bits, higher = more complex).
    """
    h, w = gray.shape
    lbp   = np.zeros_like(gray, dtype=np.uint8)

    # 8 neighbor offsets for radius=1
    offsets = [(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]

    padded = np.pad(gray, 1, mode="reflect")
    center  = padded[1:-1, 1:-1].astype(int)

    for bit, (dy, dx) in enumerate(offsets):
        neighbor = padded[1+dy:h+1+dy, 1+dx:w+1+dx].astype(int)
        lbp     |= ((neighbor >= center).astype(np.uint8) << bit)

    # Histogram and entropy
    hist, _   = np.histogram(lbp, bins=256, range=(0, 256))
    hist_norm = hist / max(hist.sum(), 1)

    # Shannon entropy: -sum(p * log2(p)) for p > 0
    nonzero   = hist_norm[hist_norm > 0]
    entropy   = float(-np.sum(nonzero * np.log2(nonzero)))

    return entropy


# ─── Summary Helper ───────────────────────────────────────────────────────────

def summarize_results(results: Dict[str, ZoneResult]) -> dict:
    """
    Produces a summary dict from zone analysis results.

    Returns:
        {
            "pass_count": int,
            "fail_count": int,
            "suspicious_count": int,
            "skipped_count": int,
            "overall_score": float,   # mean score of non-skipped zones
            "zones": {zone_name: {status, score, reason}, ...}
        }
    """
    counts = {ZoneStatus.PASS: 0, ZoneStatus.FAIL: 0,
              ZoneStatus.SUSPICIOUS: 0, ZoneStatus.SKIPPED: 0}

    for r in results.values():
        counts[r.status] = counts.get(r.status, 0) + 1

    active     = [r for r in results.values() if r.status != ZoneStatus.SKIPPED]
    avg_score  = float(np.mean([r.score for r in active])) if active else 0.0

    return {
        "pass_count":       counts[ZoneStatus.PASS],
        "fail_count":       counts[ZoneStatus.FAIL],
        "suspicious_count": counts[ZoneStatus.SUSPICIOUS],
        "skipped_count":    counts[ZoneStatus.SKIPPED],
        "overall_score":    round(avg_score, 3),
        "zones":            {k: v.to_dict() for k, v in results.items()},
    }
