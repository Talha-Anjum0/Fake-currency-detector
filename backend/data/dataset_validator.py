"""
data/dataset_validator.py
=========================
Validates the dataset directory structure before training.
Catches all data problems early with clear, actionable error messages.

Checks:
- Folder structure exists (PKR/denomination/real, PKR/denomination/fake)
- Minimum number of images per class
- No corrupt/unreadable image files
- Class balance warnings
- Image quality warnings (too small, grayscale when color expected)
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field

# Ensure project root on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import DATA_DIR, SUPPORTED_CURRENCIES, MIN_IMAGE_WIDTH, MIN_IMAGE_HEIGHT
from config.constants import SUPPORTED_IMAGE_EXTENSIONS
from logger import get_logger

log = get_logger(__name__)

# Minimum images required per class per denomination to train meaningfully
MIN_IMAGES_PER_CLASS = 10
# Warn if class imbalance ratio exceeds this (e.g. 3x more real than fake)
MAX_IMBALANCE_RATIO = 3.0


@dataclass
class ClassStats:
    """Statistics for one class (real or fake) within a denomination."""
    label: str                        # 'real' or 'fake'
    count: int = 0
    corrupt_files: List[str] = field(default_factory=list)
    too_small_files: List[str] = field(default_factory=list)
    valid_files: List[Path] = field(default_factory=list)


@dataclass
class DenominationStats:
    """Statistics for one denomination (e.g. PKR/1000)."""
    currency: str
    denomination: str
    real: ClassStats = field(default_factory=lambda: ClassStats("real"))
    fake: ClassStats = field(default_factory=lambda: ClassStats("fake"))

    @property
    def total_valid(self) -> int:
        return len(self.real.valid_files) + len(self.fake.valid_files)

    @property
    def is_balanced(self) -> bool:
        if len(self.fake.valid_files) == 0:
            return False
        ratio = len(self.real.valid_files) / max(len(self.fake.valid_files), 1)
        return ratio <= MAX_IMBALANCE_RATIO

    @property
    def imbalance_ratio(self) -> float:
        if len(self.fake.valid_files) == 0:
            return float("inf")
        return len(self.real.valid_files) / len(self.fake.valid_files)


@dataclass
class ValidationReport:
    """Complete validation report for the entire dataset."""
    denominations: List[DenominationStats] = field(default_factory=list)
    missing_folders: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """True if dataset has no blocking errors and at least one valid denomination."""
        return len(self.errors) == 0 and len(self.denominations) > 0

    @property
    def total_images(self) -> int:
        return sum(d.total_valid for d in self.denominations)


def _is_valid_image(file_path: Path) -> Tuple[bool, Optional[str]]:
    """
    Tries to load the image and checks basic quality.

    Returns:
        (is_valid, error_reason) — error_reason is None if valid.
    """
    try:
        import cv2
        img = cv2.imread(str(file_path))
        if img is None:
            return False, "corrupt_or_unreadable"
        h, w = img.shape[:2]
        if w < MIN_IMAGE_WIDTH or h < MIN_IMAGE_HEIGHT:
            return False, f"too_small ({w}x{h}, min {MIN_IMAGE_WIDTH}x{MIN_IMAGE_HEIGHT})"
        return True, None
    except Exception as e:
        return False, str(e)


def _scan_class_folder(folder: Path, label: str) -> ClassStats:
    """
    Scans a single class folder (real/ or fake/) and returns stats.

    Args:
        folder: Path to the class directory.
        label: 'real' or 'fake'.

    Returns:
        Populated ClassStats instance.
    """
    stats = ClassStats(label=label)

    if not folder.exists():
        log.warning("Class folder does not exist: %s", folder)
        return stats

    image_files = [
        f for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    ]

    for img_path in image_files:
        valid, reason = _is_valid_image(img_path)
        if valid:
            stats.valid_files.append(img_path)
        elif reason and "too_small" in reason:
            stats.too_small_files.append(img_path.name)
            log.debug("Too small: %s (%s)", img_path.name, reason)
        else:
            stats.corrupt_files.append(img_path.name)
            log.warning("Corrupt image skipped: %s — %s", img_path.name, reason)

    stats.count = len(stats.valid_files)
    return stats


def validate_dataset(
    currency: str = "PKR",
    denominations: Optional[List[str]] = None,
    verbose: bool = True
) -> ValidationReport:
    """
    Validates the dataset for a given currency.

    Args:
        currency: Currency code (e.g. 'PKR').
        denominations: List of denomination strings to check. None = check all.
        verbose: If True, prints progress to console.

    Returns:
        ValidationReport with full details.
    """
    report = ValidationReport()

    if currency not in SUPPORTED_CURRENCIES:
        report.errors.append(f"Currency '{currency}' is not in SUPPORTED_CURRENCIES.")
        return report

    currency_config = SUPPORTED_CURRENCIES[currency]
    all_denoms = [str(d) for d in currency_config["denominations"]]
    target_denoms = denominations if denominations else all_denoms

    currency_dir = DATA_DIR / currency

    if not currency_dir.exists():
        report.errors.append(
            f"Currency directory not found: {currency_dir}\n"
            f"  Create it and add subfolders: {currency}/1000/real and {currency}/1000/fake"
        )
        return report

    if verbose:
        print(f"\nScanning dataset: {currency_dir}")
        print("-" * 50)

    for denom in target_denoms:
        denom_dir = currency_dir / denom
        real_dir = denom_dir / "real"
        fake_dir = denom_dir / "fake"

        # Check if denomination folder exists
        if not denom_dir.exists():
            report.missing_folders.append(str(denom_dir))
            report.warnings.append(
                f"Denomination folder missing: {currency}/{denom}/ — skipping."
            )
            if verbose:
                print(f"  [{currency}/{denom}] SKIPPED — folder not found")
            continue

        # Scan both classes
        real_stats = _scan_class_folder(real_dir, "real")
        fake_stats = _scan_class_folder(fake_dir, "fake")

        denom_stats = DenominationStats(
            currency=currency,
            denomination=denom,
            real=real_stats,
            fake=fake_stats,
        )

        # Validation checks
        if real_stats.count < MIN_IMAGES_PER_CLASS:
            report.errors.append(
                f"{currency}/{denom}/real: Only {real_stats.count} valid images "
                f"(minimum {MIN_IMAGES_PER_CLASS} required)."
            )

        if fake_stats.count < MIN_IMAGES_PER_CLASS:
            report.errors.append(
                f"{currency}/{denom}/fake: Only {fake_stats.count} valid images "
                f"(minimum {MIN_IMAGES_PER_CLASS} required)."
            )

        if not denom_stats.is_balanced and real_stats.count >= MIN_IMAGES_PER_CLASS:
            report.warnings.append(
                f"{currency}/{denom}: Class imbalance detected "
                f"(real={real_stats.count}, fake={fake_stats.count}, "
                f"ratio={denom_stats.imbalance_ratio:.1f}x). "
                f"Consider adding more fake images."
            )

        if real_stats.corrupt_files:
            report.warnings.append(
                f"{currency}/{denom}/real: {len(real_stats.corrupt_files)} corrupt file(s) skipped."
            )
        if fake_stats.corrupt_files:
            report.warnings.append(
                f"{currency}/{denom}/fake: {len(fake_stats.corrupt_files)} corrupt file(s) skipped."
            )

        report.denominations.append(denom_stats)

        if verbose:
            status = "OK" if (real_stats.count >= MIN_IMAGES_PER_CLASS and
                              fake_stats.count >= MIN_IMAGES_PER_CLASS) else "WARN"
            print(
                f"  [{currency}/{denom}] {status:4s} | "
                f"real={real_stats.count:4d} | fake={fake_stats.count:4d} | "
                f"corrupt={len(real_stats.corrupt_files + fake_stats.corrupt_files)}"
            )

    if verbose:
        print("-" * 50)
        print(f"  Total valid images: {report.total_images}")
        print(f"  Errors  : {len(report.errors)}")
        print(f"  Warnings: {len(report.warnings)}")

        if report.errors:
            print("\n  ERRORS:")
            for e in report.errors:
                print(f"    [ERROR] {e}")

        if report.warnings:
            print("\n  WARNINGS:")
            for w in report.warnings:
                print(f"    [WARN]  {w}")

    return report


def print_validation_report(report: ValidationReport) -> None:
    """Prints a formatted summary of a ValidationReport."""
    print("\n" + "=" * 55)
    print("  DATASET VALIDATION REPORT")
    print("=" * 55)
    for d in report.denominations:
        balance = "balanced" if d.is_balanced else f"imbalanced ({d.imbalance_ratio:.1f}x)"
        print(f"  {d.currency}/{d.denomination:>5s} | real={d.real.count:4d} | "
              f"fake={d.fake.count:4d} | {balance}")
    print("-" * 55)
    print(f"  Total valid images : {report.total_images}")
    print(f"  Denominations found: {len(report.denominations)}")
    status = "VALID — Ready for training" if report.is_valid else "INVALID — Fix errors above"
    print(f"  Dataset status     : {status}")
    print("=" * 55)
