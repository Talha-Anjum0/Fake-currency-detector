"""
data/split_dataset.py
=====================
Creates a reproducible, stratified train/val/test split for the dataset.

Why this matters vs v1.0:
- v1.0 had NO split — it trained and evaluated on the same images (data leakage)
- This module ensures the model is evaluated on images it has NEVER seen
- Stratified = maintains same real/fake ratio in all three splits
- Reproducible = same random seed always produces the same split
- Saves split to JSON so all future runs use the identical partition

Outputs:
- data/splits/PKR_1000_split.json  (one per currency+denomination)
- data/splits/PKR_all_split.json   (combined across all denominations)
"""

import sys
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import (
    DATA_DIR, SUPPORTED_CURRENCIES,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO, RANDOM_SEED
)
from config.constants import SUPPORTED_IMAGE_EXTENSIONS, NoteLabel
from logger import get_logger

log = get_logger(__name__)

SPLITS_DIR = DATA_DIR.parent / "splits"
SPLITS_DIR.mkdir(parents=True, exist_ok=True)


def _gather_samples(currency: str, denomination: str) -> List[Dict]:
    """
    Gathers all valid image samples for one denomination.

    Returns:
        List of dicts: {path, label, label_name, currency, denomination}
    """
    samples = []
    currency_dir = DATA_DIR / currency / denomination

    for label_name, label_int in [("real", int(NoteLabel.REAL)), ("fake", int(NoteLabel.FAKE))]:
        class_dir = currency_dir / label_name
        if not class_dir.exists():
            log.warning("Folder not found, skipping: %s", class_dir)
            continue

        images = [
            f for f in class_dir.iterdir()
            if f.is_file() and f.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ]

        for img in images:
            samples.append({
                "path": str(img),
                "label": label_int,
                "label_name": label_name,
                "currency": currency,
                "denomination": denomination,
            })

    return samples


def _stratified_split(
    samples: List[Dict],
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    seed: int = RANDOM_SEED,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Splits samples into train/val/test while maintaining real/fake ratio in each split.

    Args:
        samples: All samples to split.
        train_ratio: Fraction for training.
        val_ratio: Fraction for validation.
        seed: Random seed for reproducibility.

    Returns:
        (train_samples, val_samples, test_samples)
    """
    rng = random.Random(seed)

    # Group by label for stratification
    by_label: Dict[int, List[Dict]] = defaultdict(list)
    for s in samples:
        by_label[s["label"]].append(s)

    train, val, test = [], [], []

    for label, label_samples in by_label.items():
        shuffled = label_samples.copy()
        rng.shuffle(shuffled)
        n = len(shuffled)

        n_train = max(1, int(n * train_ratio))
        n_val   = max(1, int(n * val_ratio))
        # Remaining go to test
        n_test  = n - n_train - n_val

        if n_test < 1 and n >= 3:
            # Steal one from val if test would be empty
            n_val -= 1
            n_test = 1

        train.extend(shuffled[:n_train])
        val.extend(shuffled[n_train:n_train + n_val])
        test.extend(shuffled[n_train + n_val:])

    # Final shuffle of each split
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)

    return train, val, test


def create_split(
    currency: str = "PKR",
    denomination: Optional[str] = None,
    force: bool = False,
) -> Dict[str, List[Dict]]:
    """
    Creates and saves a train/val/test split for a currency denomination.

    Args:
        currency: Currency code.
        denomination: Specific denomination, or None to combine all.
        force: If True, re-creates split even if file exists.

    Returns:
        Dict with keys 'train', 'val', 'test' each containing sample lists.
    """
    if denomination:
        split_name = f"{currency}_{denomination}_split.json"
        denominations = [denomination]
    else:
        split_name = f"{currency}_all_split.json"
        denoms_config = SUPPORTED_CURRENCIES.get(currency, {}).get("denominations", [])
        denominations = [str(d) for d in denoms_config]

    split_file = SPLITS_DIR / split_name

    if split_file.exists() and not force:
        log.info("Split already exists: %s (use force=True to regenerate)", split_file)
        with open(split_file) as f:
            return json.load(f)

    # Gather all samples
    all_samples = []
    for denom in denominations:
        denom_samples = _gather_samples(currency, denom)
        all_samples.extend(denom_samples)
        log.debug("Gathered %d samples from %s/%s", len(denom_samples), currency, denom)

    if not all_samples:
        log.error(
            "No samples found for %s. "
            "Please add images to data/dataset/%s/<denomination>/real and /fake",
            currency, currency
        )
        return {"train": [], "val": [], "test": []}

    # Create stratified split
    train, val, test = _stratified_split(all_samples)

    split_data = {
        "train": train,
        "val": val,
        "test": test,
        "metadata": {
            "currency": currency,
            "denominations": denominations,
            "seed": RANDOM_SEED,
            "train_ratio": TRAIN_RATIO,
            "val_ratio": VAL_RATIO,
            "test_ratio": TEST_RATIO,
            "total": len(all_samples),
            "train_count": len(train),
            "val_count": len(val),
            "test_count": len(test),
        }
    }

    # Save to JSON
    with open(split_file, "w") as f:
        json.dump(split_data, f, indent=2)

    log.info(
        "Split created: %s | train=%d | val=%d | test=%d | total=%d",
        split_name, len(train), len(val), len(test), len(all_samples)
    )

    return split_data


def print_split_report(split_data: Dict) -> None:
    """Prints a formatted split summary to console."""
    meta = split_data.get("metadata", {})
    print("\n" + "=" * 55)
    print("  DATASET SPLIT REPORT")
    print("=" * 55)
    print(f"  Currency     : {meta.get('currency', 'N/A')}")
    print(f"  Denominations: {', '.join(str(d) for d in meta.get('denominations', []))}")
    print(f"  Random Seed  : {meta.get('seed', 'N/A')}")
    print("-" * 55)
    print(f"  {'Split':<10} {'Total':>8} {'Real':>8} {'Fake':>8}")
    print(f"  {'-'*10} {'-'*8} {'-'*8} {'-'*8}")

    for split_name in ["train", "val", "test"]:
        samples = split_data.get(split_name, [])
        real_count = sum(1 for s in samples if s["label"] == int(NoteLabel.REAL))
        fake_count = sum(1 for s in samples if s["label"] == int(NoteLabel.FAKE))
        print(f"  {split_name:<10} {len(samples):>8} {real_count:>8} {fake_count:>8}")

    print("-" * 55)
    print(f"  {'TOTAL':<10} {meta.get('total', 0):>8}")
    print("=" * 55)


def load_split(currency: str = "PKR", denomination: Optional[str] = None) -> Optional[Dict]:
    """
    Loads an existing split file.

    Returns:
        Split dict or None if file doesn't exist.
    """
    if denomination:
        split_name = f"{currency}_{denomination}_split.json"
    else:
        split_name = f"{currency}_all_split.json"

    split_file = SPLITS_DIR / split_name
    if not split_file.exists():
        log.warning("Split file not found: %s. Run create_split() first.", split_file)
        return None

    with open(split_file) as f:
        return json.load(f)


if __name__ == "__main__":
    """Run directly to create splits for PKR."""
    import sys

    currency = sys.argv[1] if len(sys.argv) > 1 else "PKR"
    force    = "--force" in sys.argv

    print(f"\nCreating split for: {currency}")
    split_data = create_split(currency=currency, force=force)
    if split_data["metadata"]["total"] > 0:
        print_split_report(split_data)
    else:
        print(f"\n[WARN] No images found. Add images to data/dataset/{currency}/ first.")
