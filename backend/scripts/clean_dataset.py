"""
scripts/clean_dataset.py
========================
Dataset cleaning tool for Fake Currency Detection.

Step 1: Generates visual contact sheets (grids of thumbnails) saved to
        reports/inspection/ so you can see suspicious images before deleting.

Step 2: Auto-quarantines images that are clearly not currency notes based on
        multiple heuristics (aspect ratio + color + edge density).

Step 3: Moves suspicious images to data/quarantine/ for manual review.

Run:
    python scripts/clean_dataset.py --inspect     # Generate visual grids only
    python scripts/clean_dataset.py --clean       # Auto-quarantine bad images
    python scripts/clean_dataset.py --stats       # Show stats only
"""

import sys
import os
import shutil
import argparse
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from config.settings import DATA_DIR, REPORTS_DIR
from utils.logger import get_logger

log = get_logger(__name__)

MIXED_REAL = DATA_DIR / "PKR" / "mixed" / "real"
MIXED_FAKE = DATA_DIR / "PKR" / "mixed" / "fake"
QUARANTINE  = DATA_DIR / "PKR" / "quarantine"
INSPECT_DIR = REPORTS_DIR / "inspection"

INSPECT_DIR.mkdir(parents=True, exist_ok=True)
(QUARANTINE / "real").mkdir(parents=True, exist_ok=True)
(QUARANTINE / "fake").mkdir(parents=True, exist_ok=True)

THUMB_SIZE  = (200, 120)   # Thumbnail size in contact sheet
GRID_COLS   = 8            # Thumbnails per row
SUPPORTED   = {".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG"}


# ─── Heuristics ───────────────────────────────────────────────────────────────

def score_image(img: np.ndarray) -> dict:
    """
    Scores an image on multiple currency-note heuristics.
    Returns a dict with individual scores and a final verdict.

    Scoring criteria:
    - aspect_ok   : Width/height ratio consistent with a currency note
    - not_uniform : Image has enough variation (not all white/black/grey)
    - has_color   : Has some color variation (notes are colored)
    - has_edges   : Has sufficient edge density (printed text/patterns)
    """
    h, w = img.shape[:2]
    ratio = w / h

    # 1. Aspect ratio check
    # Currency notes: landscape 1.5-4.0, portrait photo 0.25-0.75
    # Square scanner images with note inside: need deeper check
    aspect_ok = (1.5 <= ratio <= 4.5) or (0.25 <= ratio <= 0.75)

    # 2. Uniformity check — blank/solid-color images are not notes
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    std_dev = float(gray.std())
    not_uniform = std_dev > 15.0   # Very low std = blank/solid image

    # 3. Color variation — notes are colored, not purely greyscale
    b, g, r = img[:,:,0].mean(), img[:,:,1].mean(), img[:,:,2].mean()
    color_range = max(b, g, r) - min(b, g, r)
    has_color = color_range > 8.0

    # 4. Edge density — genuine/fake notes have lots of printed text/lines
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(edges.mean())
    has_edges = edge_density > 2.0

    # 5. For square images — check if center crop looks like a note
    # (scanner captures often have white borders around the note)
    center_check = True
    if 0.85 <= ratio <= 1.15:   # Square-ish
        # Crop center 60% of the image
        cy, cx = h // 2, w // 2
        crop_h, crop_w = int(h * 0.6), int(w * 0.6)
        crop = img[cy-crop_h//2:cy+crop_h//2, cx-crop_w//2:cx+crop_w//2]
        crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        crop_std = float(crop_gray.std())
        crop_edges = cv2.Canny(crop_gray, 50, 150)
        crop_edge_density = float(crop_edges.mean())
        # Center crop should have more detail than borders if it's a scanned note
        center_check = crop_std > 20.0 and crop_edge_density > 3.0

    # Final verdict
    passes = sum([aspect_ok, not_uniform, has_color, has_edges, center_check])
    is_likely_currency = passes >= 3

    return {
        "ratio":              round(ratio, 2),
        "aspect_ok":          aspect_ok,
        "not_uniform":        not_uniform,
        "has_color":          has_color,
        "has_edges":          has_edges,
        "center_check":       center_check,
        "std_dev":            round(std_dev, 1),
        "edge_density":       round(edge_density, 2),
        "color_range":        round(color_range, 1),
        "passes":             passes,
        "is_likely_currency": is_likely_currency,
    }


# ─── Contact Sheet Generator ──────────────────────────────────────────────────

def make_contact_sheet(
    image_paths: list[Path],
    output_path: Path,
    title: str,
    cols: int = GRID_COLS,
    thumb_size: tuple = THUMB_SIZE,
) -> int:
    """
    Creates a grid of thumbnails and saves it as a PNG.

    Args:
        image_paths: List of image paths to include.
        output_path: Where to save the PNG.
        title: Label shown on the sheet.
        cols: Number of thumbnails per row.
        thumb_size: (width, height) of each thumbnail.

    Returns:
        Number of images included.
    """
    if not image_paths:
        return 0

    tw, th = thumb_size
    rows = (len(image_paths) + cols - 1) // cols

    # Canvas: header (40px) + grid
    canvas_w = cols * (tw + 2)
    canvas_h = 40 + rows * (th + 20)
    canvas = np.full((canvas_h, canvas_w, 3), 240, dtype=np.uint8)

    # Header
    cv2.putText(canvas, title, (5, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 50, 50), 1)

    for idx, img_path in enumerate(image_paths):
        row, col = divmod(idx, cols)
        x = col * (tw + 2)
        y = 40 + row * (th + 20)

        img = cv2.imread(str(img_path))
        if img is None:
            thumb = np.full((th, tw, 3), 180, dtype=np.uint8)
        else:
            thumb = cv2.resize(img, (tw, th))

        # Red border for suspicious images
        cv2.rectangle(thumb, (0, 0), (tw-1, th-1), (0, 0, 200), 2)

        canvas[y:y+th, x:x+tw] = thumb

        # Filename label below thumbnail
        name = img_path.name[:18]
        cv2.putText(canvas, name, (x, y + th + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.28, (80, 80, 80), 1)

    cv2.imwrite(str(output_path), canvas)
    return len(image_paths)


# ─── Main Functions ────────────────────────────────────────────────────────────

def analyze_folder(folder: Path, label: str) -> tuple[list, list]:
    """
    Analyzes all images in a folder and separates them into
    likely_currency and suspicious lists.

    Returns:
        (likely_currency_paths, suspicious_paths)
    """
    files = [f for f in sorted(folder.glob("*")) if f.suffix in SUPPORTED]
    likely, suspicious = [], []

    print(f"\nAnalyzing {label} ({len(files)} images)...")
    for i, fpath in enumerate(files):
        if (i + 1) % 100 == 0:
            print(f"  Processed {i+1}/{len(files)}...")
        img = cv2.imread(str(fpath))
        if img is None:
            suspicious.append(fpath)
            continue
        result = score_image(img)
        if result["is_likely_currency"]:
            likely.append(fpath)
        else:
            suspicious.append(fpath)

    print(f"  Likely currency : {len(likely)}")
    print(f"  Suspicious      : {len(suspicious)}")
    return likely, suspicious


def cmd_stats():
    """Print statistics without moving any files."""
    print("\n" + "="*55)
    print("  DATASET QUALITY STATISTICS")
    print("="*55)

    for folder, label in [(MIXED_REAL, "REAL"), (MIXED_FAKE, "FAKE")]:
        likely, suspicious = analyze_folder(folder, label)
        total = len(likely) + len(suspicious)
        pct = 100 * len(suspicious) / max(total, 1)
        print(f"\n  {label}: {len(suspicious)}/{total} suspicious ({pct:.1f}%)")
        if suspicious:
            print(f"  First 5 flagged:")
            for p in suspicious[:5]:
                print(f"    {p.name}")


def cmd_inspect():
    """Generate visual contact sheets of suspicious images for manual review."""
    print("\nGenerating inspection contact sheets...")
    print(f"Output directory: {INSPECT_DIR}")

    for folder, label in [(MIXED_REAL, "REAL"), (MIXED_FAKE, "FAKE")]:
        likely, suspicious = analyze_folder(folder, label)

        if not suspicious:
            print(f"\n{label}: No suspicious images found.")
            continue

        # Split into chunks of 80 images per sheet (10 rows × 8 cols)
        chunk_size = 80
        chunks = [suspicious[i:i+chunk_size] for i in range(0, len(suspicious), chunk_size)]

        for sheet_idx, chunk in enumerate(chunks):
            out_path = INSPECT_DIR / f"suspicious_{label.lower()}_sheet{sheet_idx+1:02d}.png"
            count = make_contact_sheet(
                chunk, out_path,
                title=f"SUSPICIOUS {label} images — Sheet {sheet_idx+1}/{len(chunks)} ({len(chunk)} images)"
            )
            print(f"  Saved: {out_path.name}  ({count} thumbnails)")

    print(f"\n[OK] Open the PNG files in {INSPECT_DIR} to review suspicious images.")
    print("     After reviewing, run:  python scripts/clean_dataset.py --clean")


def cmd_clean():
    """Move suspicious images to quarantine folder."""
    print("\nRunning auto-quarantine...")
    print("Images are MOVED to quarantine/ — not deleted. You can restore them manually.\n")

    total_quarantined = 0
    total_kept        = 0

    for folder, label, q_sub in [
        (MIXED_REAL, "REAL", "real"),
        (MIXED_FAKE, "FAKE", "fake"),
    ]:
        likely, suspicious = analyze_folder(folder, label)

        q_folder = QUARANTINE / q_sub
        q_folder.mkdir(parents=True, exist_ok=True)

        for img_path in suspicious:
            dest = q_folder / img_path.name
            shutil.move(str(img_path), str(dest))

        print(f"\n  {label}:")
        print(f"    Kept in dataset  : {len(likely)}")
        print(f"    Moved to quarantine: {len(suspicious)}")

        total_quarantined += len(suspicious)
        total_kept        += len(likely)

    print("\n" + "="*55)
    print(f"  QUARANTINE COMPLETE")
    print(f"  Images kept     : {total_kept}")
    print(f"  Images quarantined: {total_quarantined}")
    print(f"  Quarantine folder: {QUARANTINE}")
    print("="*55)
    print("\n[NEXT] Run: python data/dataset_report.py PKR")
    print("       to see the updated dataset statistics.")


# ─── CLI Entry Point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Dataset cleaning tool for PKR currency images."
    )
    parser.add_argument("--stats",   action="store_true", help="Show statistics only")
    parser.add_argument("--inspect", action="store_true", help="Generate visual inspection sheets")
    parser.add_argument("--clean",   action="store_true", help="Auto-quarantine suspicious images")
    args = parser.parse_args()

    if args.stats:
        cmd_stats()
    elif args.inspect:
        cmd_inspect()
    elif args.clean:
        cmd_clean()
    else:
        # Default: run stats first
        cmd_stats()
        print("\nOptions:")
        print("  --inspect   Generate visual PNG grids to review suspicious images")
        print("  --clean     Auto-move suspicious images to quarantine/")
