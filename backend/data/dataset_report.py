"""
data/dataset_report.py
======================
Generates a visual, human-readable report of the dataset state.
Saves report to reports/dataset_report.txt and optionally to HTML.

Useful before starting training to understand:
- How many images you have
- Whether any denominations are dangerously under-represented
- What the split distribution looks like
- Recommendations for collecting more data
"""

import sys
from pathlib import Path
from datetime import datetime
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import DATA_DIR, SUPPORTED_CURRENCIES, REPORTS_DIR
from config.constants import APP_NAME, APP_VERSION
from data.dataset_validator import validate_dataset, ValidationReport
from data.split_dataset import create_split, load_split
from logger import get_logger

log = get_logger(__name__)

# Minimum recommended images per class for reasonable model performance
RECOMMENDED_MIN = 50
GOOD_MIN = 100


def _bar(count: int, max_count: int, width: int = 20) -> str:
    """Generates an ASCII progress bar."""
    if max_count == 0:
        return "[" + " " * width + "]"
    filled = int((count / max_count) * width)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _recommend(count: int) -> str:
    """Returns a recommendation label based on image count."""
    if count == 0:
        return "NO DATA"
    elif count < 10:
        return "CRITICAL — add more images"
    elif count < RECOMMENDED_MIN:
        return f"LOW — recommend {RECOMMENDED_MIN}+"
    elif count < GOOD_MIN:
        return f"FAIR — recommend {GOOD_MIN}+ for best results"
    else:
        return "GOOD"


def generate_dataset_report(
    currency: str = "PKR",
    save_to_file: bool = True,
    verbose: bool = True,
) -> str:
    """
    Generates a comprehensive dataset report for a currency.

    Args:
        currency: Currency code to report on.
        save_to_file: If True, saves report to reports/dataset_report.txt.
        verbose: If True, also prints to console.

    Returns:
        Report as a multi-line string.
    """
    lines = []

    def add(text: str = "") -> None:
        lines.append(text)
        if verbose:
            print(text)

    # Header
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    add("=" * 60)
    add(f"  {APP_NAME} v{APP_VERSION}")
    add(f"  Dataset Report — {currency}")
    add(f"  Generated: {now}")
    add("=" * 60)

    # Run validation
    add("\n[1/3] Scanning dataset...")
    report: ValidationReport = validate_dataset(currency=currency, verbose=False)

    if not report.denominations:
        add(f"\n  [NO DATA] No dataset found for {currency}.")
        add(f"  Expected location: {DATA_DIR / currency}/")
        add(f"\n  To add data:")
        add(f"    1. Create: data/dataset/{currency}/1000/real/  (add real note images)")
        add(f"    2. Create: data/dataset/{currency}/1000/fake/  (add fake note images)")
        add(f"    3. Re-run this report.")
        return "\n".join(lines)

    # Per-denomination breakdown
    add(f"\n[2/3] Per-Denomination Breakdown:")
    add("-" * 60)
    add(f"  {'Denomination':<14} {'Real':>6} {'Fake':>6} {'Total':>7}  Status")
    add(f"  {'-'*14} {'-'*6} {'-'*6} {'-'*7}  {'-'*30}")

    max_count = max(
        (max(d.real.count, d.fake.count) for d in report.denominations),
        default=1
    )

    for d in report.denominations:
        total = d.total_valid
        rec = _recommend(min(d.real.count, d.fake.count))
        add(
            f"  {currency}/{d.denomination:<10} "
            f"{d.real.count:>6} {d.fake.count:>6} {total:>7}  {rec}"
        )

    # Totals
    total_real = sum(d.real.count for d in report.denominations)
    total_fake = sum(d.fake.count for d in report.denominations)
    total_all  = report.total_images

    add("-" * 60)
    add(f"  {'TOTAL':<14} {total_real:>6} {total_fake:>6} {total_all:>7}")
    add("")

    # Visual bar chart
    add("[3/3] Class Distribution:")
    add(f"  Real  {_bar(total_real, total_all)}  {total_real} ({100*total_real/max(total_all,1):.1f}%)")
    add(f"  Fake  {_bar(total_fake, total_all)}  {total_fake} ({100*total_fake/max(total_all,1):.1f}%)")
    add("")

    # Errors & Warnings
    if report.errors:
        add("ERRORS (must fix before training):")
        for e in report.errors:
            add(f"  [ERROR] {e}")
        add("")

    if report.warnings:
        add("WARNINGS:")
        for w in report.warnings:
            add(f"  [WARN]  {w}")
        add("")

    # Recommendations
    add("RECOMMENDATIONS:")
    if total_all < 20:
        add("  - Dataset is too small for reliable training.")
        add(f"    Collect at least {RECOMMENDED_MIN} real + {RECOMMENDED_MIN} fake images per denomination.")
    elif total_all < 100:
        add(f"  - Dataset is small. Results will improve significantly with {GOOD_MIN}+ images per class.")
        add("  - Data augmentation is enabled to compensate, but more real data is always better.")
    else:
        add("  - Dataset size looks reasonable. Enable augmentation during training.")

    if total_real > total_fake * 2:
        add("  - Class imbalance detected: more real than fake images.")
        add("    The model will use class-weighted loss to compensate.")
        add("    Consider collecting more fake note images for best results.")

    # Overall status
    add("")
    add("=" * 60)
    status = "READY FOR TRAINING" if report.is_valid else "NOT READY — Fix errors above"
    add(f"  Dataset Status: {status}")
    add("=" * 60)

    report_str = "\n".join(lines)

    # Save to file
    if save_to_file:
        report_file = REPORTS_DIR / f"dataset_report_{currency}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        try:
            with open(report_file, "w", encoding="utf-8") as f:
                f.write(report_str)
            log.info("Dataset report saved: %s", report_file)
            if verbose:
                print(f"\n  Report saved to: {report_file}")
        except Exception as e:
            log.warning("Could not save report: %s", e)

    return report_str


if __name__ == "__main__":
    import sys
    currency = sys.argv[1] if len(sys.argv) > 1 else "PKR"
    generate_dataset_report(currency=currency)
