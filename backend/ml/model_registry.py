"""
ml/model_registry.py
====================
Versioned model save/load system.

Why versioning:
- If a new model performs worse in production, roll back instantly.
- Each saved model comes with a metadata JSON recording train date,
  accuracy, dataset size, and hyperparameters for full traceability.
- load_best_model() automatically picks the highest val-F1 model
  for a given currency.

File structure:
    models/
    ├── pkr_v1.0.pth          ← model weights
    ├── pkr_v1.0_meta.json    ← training metadata
    ├── pkr_v1.1.pth
    ├── pkr_v1.1_meta.json
    └── registry.json         ← index of all saved models
"""

import sys
import json
from pathlib import Path
from datetime import datetime
from typing import Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import MODELS_DIR, DEFAULT_CURRENCY
from config.constants import APP_VERSION
from utils.logger import get_logger

log = get_logger(__name__)

REGISTRY_FILE = MODELS_DIR / "registry.json"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class ModelRegistry:
    """
    Manages saving, loading, and listing of trained model versions.

    Usage:
        registry = ModelRegistry()

        # Save after training
        registry.save_model(model, currency="PKR", metadata={...})

        # Load best model
        model, meta = registry.load_best_model(currency="PKR")

        # List all models
        registry.list_models()
    """

    def __init__(self):
        self._index = self._load_index()

    # ─── Save ────────────────────────────────────────────────────────────────

    def save_model(
        self,
        model: "torch.nn.Module",
        currency: str,
        denomination: str = "mixed",
        metadata: Optional[dict] = None,
    ) -> Tuple[Path, Path]:
        """
        Saves model weights and metadata. Auto-increments version number.

        Args:
            model: Trained PyTorch model.
            currency: Currency code (e.g. 'PKR').
            denomination: Denomination key (e.g. 'mixed').
            metadata: Training stats to store alongside the model.

        Returns:
            (weights_path, meta_path)
        """
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch required to save models.")

        version      = self._next_version(currency)
        model_key    = f"{currency.lower()}_{version}"
        weights_path = MODELS_DIR / f"{model_key}.pth"
        meta_path    = MODELS_DIR / f"{model_key}_meta.json"

        # Save weights
        torch.save(model.state_dict(), weights_path)

        # Build metadata record
        full_meta = {
            "currency":     currency,
            "denomination": denomination,
            "version":      version,
            "backbone":     "efficientnet_b4",
            "app_version":  APP_VERSION,
            "saved_at":     datetime.now().isoformat(),
            "weights_file": weights_path.name,
        }
        if metadata:
            full_meta.update(metadata)

        with open(meta_path, "w") as f:
            json.dump(full_meta, f, indent=2)

        # Update registry index
        self._index[model_key] = {
            "currency":    currency,
            "denomination": denomination,
            "version":     version,
            "val_f1":      full_meta.get("val_f1", 0.0),
            "val_accuracy": full_meta.get("val_accuracy", 0.0),
            "saved_at":    full_meta["saved_at"],
            "weights_file": weights_path.name,
            "meta_file":   meta_path.name,
        }
        self._save_index()

        log.info(
            "Model saved: %s | val_f1=%.4f | %s",
            model_key, full_meta.get("val_f1", 0.0), weights_path
        )
        return weights_path, meta_path

    # ─── Load ────────────────────────────────────────────────────────────────

    def load_model(
        self,
        currency: str,
        version: str,
        device: Optional["torch.device"] = None,
    ) -> Tuple["torch.nn.Module", dict]:
        """
        Loads a specific model version.

        Args:
            currency: Currency code.
            version: Version string (e.g. 'v1.0').
            device: Target device. Auto-detects if None.

        Returns:
            (model, metadata_dict)
        """
        model_key    = f"{currency.lower()}_{version}"
        weights_path = MODELS_DIR / f"{model_key}.pth"
        meta_path    = MODELS_DIR / f"{model_key}_meta.json"

        if not weights_path.exists():
            raise FileNotFoundError(
                f"No model found at {weights_path}. "
                "Train the model first: python ml/train.py"
            )

        meta = {}
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        from ml.model import CurrencyDetector
        model = CurrencyDetector(pretrained=False)
        model.load_state_dict(
            torch.load(weights_path, map_location=device, weights_only=True)
        )
        model.to(device)
        model.eval()

        log.info("Loaded model: %s v%s from %s", currency, version, weights_path.name)
        return model, meta

    def load_best_model(
        self,
        currency: str,
        device: Optional["torch.device"] = None,
    ) -> Tuple["torch.nn.Module", dict]:
        """
        Loads the model with the highest val_f1 for a given currency.

        Args:
            currency: Currency code.
            device: Target device.

        Returns:
            (model, metadata_dict)
        """
        currency_models = {
            k: v for k, v in self._index.items()
            if v["currency"].upper() == currency.upper()
        }

        if not currency_models:
            raise FileNotFoundError(
                f"No saved models found for {currency}. "
                "Train the model first: python ml/train.py"
            )

        best_key = max(currency_models, key=lambda k: currency_models[k].get("val_f1", 0.0))
        best     = currency_models[best_key]
        log.info(
            "Best model for %s: %s (val_f1=%.4f)",
            currency, best_key, best.get("val_f1", 0.0)
        )
        return self.load_model(currency, best["version"], device=device)

    # ─── List ────────────────────────────────────────────────────────────────

    def list_models(self, currency: Optional[str] = None) -> list:
        """
        Lists all saved models. Optionally filter by currency.

        Returns:
            List of model metadata dicts, sorted by saved_at descending.
        """
        models = list(self._index.values())
        if currency:
            models = [m for m in models if m["currency"].upper() == currency.upper()]
        models.sort(key=lambda m: m.get("saved_at", ""), reverse=True)
        return models

    def print_models(self, currency: Optional[str] = None) -> None:
        """Prints a formatted table of all saved models."""
        models = self.list_models(currency)
        if not models:
            print("No models saved yet. Run: python ml/train.py")
            return

        print("\n" + "="*70)
        print("  SAVED MODELS")
        print("="*70)
        print(f"  {'Currency':<8} {'Version':<10} {'Val F1':<10} {'Val Acc':<10} {'Saved At'}")
        print(f"  {'-'*8} {'-'*10} {'-'*10} {'-'*10} {'-'*20}")
        for m in models:
            print(
                f"  {m['currency']:<8} {m['version']:<10} "
                f"{m.get('val_f1', 0.0):<10.4f} "
                f"{m.get('val_accuracy', 0.0):<10.2f} "
                f"{m.get('saved_at', '')[:19]}"
            )
        print("="*70)

    def delete_model(self, currency: str, version: str) -> bool:
        """
        Deletes a specific model version's weights and metadata files.

        Args:
            currency: Currency code.
            version: Version string.

        Returns:
            True if deleted, False if not found.
        """
        model_key    = f"{currency.lower()}_{version}"
        weights_path = MODELS_DIR / f"{model_key}.pth"
        meta_path    = MODELS_DIR / f"{model_key}_meta.json"

        deleted = False
        for path in [weights_path, meta_path]:
            if path.exists():
                path.unlink()
                deleted = True

        if model_key in self._index:
            del self._index[model_key]
            self._save_index()

        if deleted:
            log.info("Deleted model: %s", model_key)
        return deleted

    # ─── Index Management ────────────────────────────────────────────────────

    def _load_index(self) -> dict:
        """Loads or initializes the registry index file."""
        if REGISTRY_FILE.exists():
            try:
                with open(REGISTRY_FILE) as f:
                    return json.load(f)
            except Exception as e:
                log.warning("Could not load registry.json: %s — starting fresh", e)
        return {}

    def _save_index(self) -> None:
        """Persists the registry index to disk."""
        with open(REGISTRY_FILE, "w") as f:
            json.dump(self._index, f, indent=2)

    def _next_version(self, currency: str) -> str:
        """
        Determines the next version string for a currency.
        v1.0 → v1.1 → v1.2 → etc.
        """
        currency_models = {
            k: v for k, v in self._index.items()
            if v["currency"].upper() == currency.upper()
        }
        if not currency_models:
            return "v1.0"

        # Parse existing version numbers
        versions = []
        for v in currency_models.values():
            try:
                parts = v["version"].lstrip("v").split(".")
                versions.append((int(parts[0]), int(parts[1])))
            except Exception:
                pass

        if not versions:
            return "v1.0"

        major, minor = max(versions)
        return f"v{major}.{minor + 1}"


# ─── CLI Entry Point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    registry = ModelRegistry()
    registry.print_models()
