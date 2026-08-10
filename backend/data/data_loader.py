"""
data/data_loader.py
===================
PyTorch Dataset class for the Fake Currency Detection system.

Key improvements over v1.0:
- Denomination-aware: each denomination can have its own class mapping
- Currency-aware: same loader works for PKR, USD, INR (future)
- Lazy loading: images are loaded on demand, not all at once
- Caching: optional in-memory cache for small datasets
- Returns rich metadata per sample (currency, denomination, path)
- Compatible with both albumentations and torchvision transforms
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from config.settings import DATA_DIR, SUPPORTED_CURRENCIES
from config.constants import NoteLabel, SUPPORTED_IMAGE_EXTENSIONS
from logger import get_logger

log = get_logger(__name__)

# Try torch import
try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    log.warning("PyTorch not installed — CurrencyDataset will not be available.")
    Dataset = object   # Placeholder so class definition doesn't crash


@dataclass
class SampleRecord:
    """Metadata record for a single image sample."""
    image_path: Path
    label: int          # 0=Real, 1=Fake
    label_name: str     # 'real' or 'fake'
    currency: str       # e.g. 'PKR'
    denomination: str   # e.g. '1000'


class CurrencyDataset(Dataset):
    """
    PyTorch Dataset for loading currency note images.

    Supports:
    - Multiple currencies (PKR, USD, INR) from the same loader
    - Multiple denominations per currency
    - albumentations and torchvision transforms
    - Optional in-memory image cache

    Example usage:
        from data.data_loader import CurrencyDataset
        from data.augmentation import get_train_transforms

        dataset = CurrencyDataset(
            currency="PKR",
            denominations=["1000", "500"],
            transform=get_train_transforms(),
            split="train"
        )
        loader = dataset.get_dataloader(batch_size=16, shuffle=True)
    """

    def __init__(
        self,
        currency: str = "PKR",
        denominations: Optional[List[str]] = None,
        transform=None,
        split: str = "all",             # 'train', 'val', 'test', or 'all'
        split_file: Optional[Path] = None,   # Path to split index JSON
        use_cache: bool = False,        # Cache images in RAM (for small datasets)
        data_dir: Optional[Path] = None,
    ):
        """
        Args:
            currency: Currency code to load.
            denominations: Which denominations to include. None = all available.
            transform: Image transform pipeline.
            split: Which split to load ('train', 'val', 'test', 'all').
            split_file: JSON file with pre-computed split indices (created by split_dataset.py).
            use_cache: If True, loads all images into RAM on first access.
            data_dir: Override for DATA_DIR (used in tests).
        """
        super().__init__()

        self.currency = currency
        self.transform = transform
        self.split = split
        self.use_cache = use_cache
        self.data_dir = Path(data_dir) if data_dir else DATA_DIR
        self._cache: Dict[int, Any] = {}

        # Resolve denominations
        if currency not in SUPPORTED_CURRENCIES:
            raise ValueError(
                f"Currency '{currency}' not in SUPPORTED_CURRENCIES. "
                f"Available: {list(SUPPORTED_CURRENCIES.keys())}"
            )
        all_denoms = [str(d) for d in SUPPORTED_CURRENCIES[currency]["denominations"]]
        self.denominations = denominations or all_denoms

        # Build the sample index
        self.samples: List[SampleRecord] = []
        self._build_sample_index()

        # Filter to split if split_file provided
        if split_file and Path(split_file).exists() and split != "all":
            self._apply_split(split_file, split)

        log.info(
            "CurrencyDataset[%s/%s] — %d samples | split=%s | cache=%s",
            currency, "+".join(self.denominations),
            len(self.samples), split, use_cache
        )

    def _build_sample_index(self) -> None:
        """Scans the dataset directory and builds the full sample list."""
        currency_dir = self.data_dir / self.currency
        found = 0

        for denom in self.denominations:
            for label_name, label_int in [("real", NoteLabel.REAL), ("fake", NoteLabel.FAKE)]:
                class_dir = currency_dir / denom / label_name
                if not class_dir.exists():
                    log.debug("Skipping missing folder: %s", class_dir)
                    continue

                images = [
                    f for f in class_dir.iterdir()
                    if f.is_file() and f.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
                ]

                for img_path in images:
                    self.samples.append(SampleRecord(
                        image_path=img_path,
                        label=int(label_int),
                        label_name=label_name,
                        currency=self.currency,
                        denomination=denom,
                    ))
                    found += 1

            log.debug("Indexed %s/%s: %d images so far", self.currency, denom, found)

        if found == 0:
            log.warning(
                "No images found for %s in %s. "
                "Add images to data/dataset/%s/<denomination>/real and /fake",
                self.currency, self.data_dir, self.currency
            )

    def _apply_split(self, split_file: Path, split: str) -> None:
        """Filters samples to only those belonging to the requested split."""
        import json
        try:
            with open(split_file) as f:
                split_data = json.load(f)
            indices = split_data.get(split, [])
            self.samples = [self.samples[i] for i in indices if i < len(self.samples)]
            log.info("Applied split '%s': %d samples loaded.", split, len(self.samples))
        except Exception as e:
            log.error("Failed to apply split from %s: %s", split_file, e)

    def _load_image(self, path: Path) -> Optional[np.ndarray]:
        """Loads an image as RGB numpy array."""
        try:
            img_bgr = cv2.imread(str(path))
            if img_bgr is None:
                log.warning("Could not read: %s", path.name)
                return None
            return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        except Exception as e:
            log.error("Image load error %s: %s", path.name, e)
            return None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[Any, int, Dict]:
        """
        Returns one sample.

        Returns:
            (image_tensor, label, metadata_dict)
            - image_tensor: Transformed tensor or raw numpy array if no transform
            - label: int (0=Real, 1=Fake)
            - metadata: dict with currency, denomination, path, label_name
        """
        # Check cache first
        if self.use_cache and idx in self._cache:
            return self._cache[idx]

        record = self.samples[idx]

        # Load image
        image = self._load_image(record.image_path)
        if image is None:
            # Return a black image as fallback — model will learn to ignore corrupts
            log.warning("Returning blank image for failed load: index %d", idx)
            from config.settings import IMAGE_SIZE
            image = np.zeros((*IMAGE_SIZE, 3), dtype=np.uint8)

        # Apply transform
        if self.transform is not None:
            try:
                # Albumentations transform
                import albumentations as A
                if isinstance(self.transform, A.Compose):
                    result = self.transform(image=image)
                    image = result["image"]
                else:
                    # Torchvision: needs PIL
                    from PIL import Image as PILImage
                    image = self.transform(PILImage.fromarray(image))
            except Exception as e:
                log.error("Transform error at index %d: %s", idx, e)

        metadata = {
            "currency": record.currency,
            "denomination": record.denomination,
            "label_name": record.label_name,
            "path": str(record.image_path),
        }

        sample = (image, record.label, metadata)

        # Store in cache if enabled
        if self.use_cache:
            self._cache[idx] = sample

        return sample

    def get_dataloader(
        self,
        batch_size: int = 16,
        shuffle: bool = True,
        num_workers: int = 0,
        pin_memory: bool = False,
    ) -> "DataLoader":
        """
        Convenience method to create a DataLoader from this dataset.

        Args:
            batch_size: Number of samples per batch.
            shuffle: Whether to shuffle samples each epoch.
            num_workers: Parallel data loading workers (0 = main process).
            pin_memory: Pin memory for faster GPU transfer.

        Returns:
            Configured DataLoader instance.
        """
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required to create a DataLoader.")

        return DataLoader(
            self,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=_collate_fn,
        )

    def get_class_counts(self) -> Dict[str, int]:
        """Returns count of real vs fake samples."""
        counts = {"real": 0, "fake": 0}
        for s in self.samples:
            counts[s.label_name] += 1
        return counts

    def get_class_weights(self) -> "torch.Tensor":
        """
        Computes inverse-frequency class weights for weighted loss.
        Handles class imbalance — if you have 200 real and 50 fake,
        fake samples are weighted 4x higher in loss calculation.

        Returns:
            Tensor of shape [num_classes] with weights.
        """
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch required for class weights.")
        counts = self.get_class_counts()
        total = sum(counts.values())
        # Weight = total / (num_classes * count_for_class)
        weight_real = total / (2 * max(counts["real"], 1))
        weight_fake = total / (2 * max(counts["fake"], 1))
        return torch.tensor([weight_real, weight_fake], dtype=torch.float32)

    def get_denomination_counts(self) -> Dict[str, Dict[str, int]]:
        """Returns per-denomination class counts."""
        counts: Dict[str, Dict[str, int]] = {}
        for s in self.samples:
            denom = s.denomination
            if denom not in counts:
                counts[denom] = {"real": 0, "fake": 0}
            counts[denom][s.label_name] += 1
        return counts

    def summary(self) -> str:
        """Returns a human-readable summary string."""
        counts = self.get_class_counts()
        denom_str = ", ".join(self.denominations)
        return (
            f"CurrencyDataset | {self.currency} | denominations=[{denom_str}] | "
            f"real={counts['real']} | fake={counts['fake']} | "
            f"total={len(self.samples)} | split={self.split}"
        )


def _collate_fn(batch):
    """
    Custom collate function that handles the (image, label, metadata) tuple format.
    Separates metadata dicts from tensors for proper batching.
    """
    images, labels, metadatas = zip(*batch)

    try:
        import torch
        images = torch.stack(images)
        labels = torch.tensor(labels, dtype=torch.long)
    except Exception:
        pass  # Return as-is if torch not available or transform wasn't applied

    return images, labels, list(metadatas)
