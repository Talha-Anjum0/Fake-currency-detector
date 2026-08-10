"""
ml/train.py
===========
Two-phase training loop for the CurrencyDetector model.

Phase 1 (Epochs 1–PHASE1_EPOCHS):
    Backbone frozen. Only classification head trains.
    High learning rate (1e-3) — safe since backbone is frozen.

Phase 2 (Epochs PHASE1_EPOCHS+1 – MAX_EPOCHS):
    Last N backbone blocks unfrozen. Entire network fine-tunes gently.
    Low learning rate (1e-4) — prevents destroying pre-trained weights.

Early stopping: If val F1 doesn't improve for PATIENCE epochs → stop.
Best model: Only saved when val F1 improves → always the best-ever checkpoint.

Usage:
    python ml/train.py                    # Train PKR/mixed
    python ml/train.py --currency PKR     # Explicit currency
    python ml/train.py --epochs 30        # Override max epochs
    python ml/train.py --no-pretrained    # Train from scratch (not recommended)
"""

import sys
import time
import argparse
from pathlib import Path
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import (
    DATA_DIR, MODELS_DIR, REPORTS_DIR,
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO,
    RANDOM_SEED, DEFAULT_CURRENCY, DEFAULT_DENOMINATION,
)
from data.data_loader import CurrencyDataset
from data.augmentation import get_train_transforms, get_eval_transforms
from data.split_dataset import create_split
from ml.model import CurrencyDetector
from ml.model_registry import ModelRegistry
from utils.logger import get_logger

log = get_logger(__name__)

# ─── Hyperparameters ──────────────────────────────────────────────────────────
PHASE1_EPOCHS = 5         # Epochs with frozen backbone
MAX_EPOCHS    = 50        # Maximum total epochs
PATIENCE      = 8         # Early stopping patience (epochs without improvement)
PHASE1_LR     = 1e-3      # Learning rate for Phase 1 (head only)
PHASE2_LR     = 1e-4      # Learning rate for Phase 2 (fine-tune)
BATCH_SIZE    = 16        # Images per batch (reduce to 8 if GPU OOM)
NUM_WORKERS   = 0         # DataLoader workers (0 = main process, safe for Windows)
UNFREEZE_BLOCKS = 3       # Backbone blocks to unfreeze in Phase 2

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.optim.lr_scheduler import ReduceLROnPlateau
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from sklearn.metrics import f1_score, accuracy_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    from tqdm import tqdm
    TQDM_AVAILABLE = True
except ImportError:
    TQDM_AVAILABLE = False


# ─── Metric Helpers ───────────────────────────────────────────────────────────

def compute_metrics(all_labels, all_preds) -> dict:
    """Computes accuracy and F1 from prediction lists."""
    if SKLEARN_AVAILABLE:
        acc = accuracy_score(all_labels, all_preds)
        f1  = f1_score(all_labels, all_preds, average="binary", zero_division=0)
    else:
        correct = sum(l == p for l, p in zip(all_labels, all_preds))
        acc = correct / max(len(all_labels), 1)
        # Simple F1
        tp = sum(1 for l, p in zip(all_labels, all_preds) if l == 1 and p == 1)
        fp = sum(1 for l, p in zip(all_labels, all_preds) if l == 0 and p == 1)
        fn = sum(1 for l, p in zip(all_labels, all_preds) if l == 1 and p == 0)
        prec = tp / max(tp + fp, 1)
        rec  = tp / max(tp + fn, 1)
        f1   = 2 * prec * rec / max(prec + rec, 1e-8)
    return {"accuracy": acc, "f1": f1}


def run_epoch(model, loader, criterion, optimizer, device, is_train: bool, desc: str = ""):
    """
    Runs one epoch (train or eval).

    Returns:
        dict with avg_loss, accuracy, f1
    """
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_labels, all_preds = [], []

    context = torch.enable_grad() if is_train else torch.no_grad()

    if TQDM_AVAILABLE:
        iterable = tqdm(loader, desc=desc, leave=False, ncols=80)
    else:
        iterable = loader

    with context:
        for batch in iterable:
            images, labels, _ = batch
            images = images.to(device, dtype=torch.float32)
            labels = labels.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(images)
            loss   = criterion(logits, labels)

            if is_train:
                loss.backward()
                # Gradient clipping — prevents exploding gradients
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = logits.argmax(dim=1)
            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())

    avg_loss = total_loss / max(len(all_labels), 1)
    metrics  = compute_metrics(all_labels, all_preds)
    metrics["loss"] = avg_loss
    return metrics


# ─── Main Training Function ───────────────────────────────────────────────────

def train(
    currency: str    = DEFAULT_CURRENCY,
    denomination: str = DEFAULT_DENOMINATION,
    max_epochs: int  = MAX_EPOCHS,
    batch_size: int  = BATCH_SIZE,
    pretrained: bool = True,
    force_split: bool = False,
    resume: str = None,
) -> dict:
    """
    Full two-phase training loop.

    Args:
        currency: Currency code (e.g. 'PKR').
        denomination: Denomination key (e.g. 'mixed').
        max_epochs: Maximum number of epochs to train.
        batch_size: Batch size for DataLoader.
        pretrained: Use ImageNet pretrained weights.
        force_split: Regenerate train/val/test split even if exists.

    Returns:
        dict with training history and best model metadata.
    """
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required. Run: pip install torch torchvision")

    # ── Device setup ──────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info("Training device: %s", device)
    if str(device) == "cpu":
        log.warning(
            "Training on CPU. Expect ~25-35 min/epoch for 1,120 images. "
            "Consider training overnight or using a GPU."
        )

    # ── Dataset & DataLoaders ─────────────────────────────────────────────────
    log.info("Creating dataset split for %s/%s...", currency, denomination)
    split_data = create_split(currency=currency, denomination=denomination, force=force_split)

    if split_data["metadata"]["total"] == 0:
        raise FileNotFoundError(
            f"No images found for {currency}/{denomination}. "
            f"Add images to data/dataset/{currency}/{denomination}/real and /fake"
        )

    log.info(
        "Split: train=%d | val=%d | test=%d",
        split_data["metadata"]["train_count"],
        split_data["metadata"]["val_count"],
        split_data["metadata"]["test_count"],
    )

    train_transform = get_train_transforms()
    eval_transform  = get_eval_transforms()

    # Build datasets from split lists directly
    train_dataset = _SplitDataset(split_data["train"], transform=train_transform)
    val_dataset   = _SplitDataset(split_data["val"],   transform=eval_transform)

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=(device.type == "cuda"),
        collate_fn=_collate,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=_collate,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = CurrencyDetector(pretrained=pretrained).to(device)

    # Class weights for imbalanced dataset
    real_count = sum(1 for s in split_data["train"] if s["label"] == 0)
    fake_count = sum(1 for s in split_data["train"] if s["label"] == 1)
    total      = real_count + fake_count
    w_real = total / (2 * max(real_count, 1))
    w_fake = total / (2 * max(fake_count, 1))
    class_weights = torch.tensor([w_real, w_fake], dtype=torch.float32).to(device)
    log.info(
        "Class weights — Real: %.3f | Fake: %.3f  (imbalance correction)",
        w_real, w_fake
    )

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # ── Training State ────────────────────────────────────────────────────────
    best_val_f1    = 0.0
    best_epoch     = 0
    patience_count = 0
    history        = {"train": [], "val": []}
    start_time     = time.time()
    registry       = ModelRegistry()

    print("\n" + "="*65)
    print(f"  TRAINING: {currency}/{denomination}")
    print(f"  Device  : {device}")
    print(f"  Images  : {total} train | {len(val_dataset)} val")
    print(f"  Backbone: EfficientNet-B4 (pretrained={pretrained})")
    print(f"  Epochs  : up to {max_epochs} (early stop patience={PATIENCE})")
    print("="*65)

    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 1 — Train head only (backbone frozen)
    # ══════════════════════════════════════════════════════════════════════════
    model.phase1_freeze()
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=PHASE1_LR, weight_decay=1e-4
    )

    if resume:
        log.info("Resuming from checkpoint: %s (Skipping Phase 1)", resume)
        ckpt = torch.load(resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
        phase1_end = 0
    else:
        phase1_end = min(PHASE1_EPOCHS, max_epochs)

    for epoch in range(1, phase1_end + 1):
        _print_epoch_header(epoch, max_epochs, "HEAD ONLY", optimizer)

        t_metrics = run_epoch(model, train_loader, criterion, optimizer,
                              device, is_train=True,
                              desc=f"Ep{epoch:02d} Train")
        v_metrics = run_epoch(model, val_loader, criterion, optimizer,
                              device, is_train=False,
                              desc=f"Ep{epoch:02d} Val  ")

        history["train"].append(t_metrics)
        history["val"].append(v_metrics)

        is_best = v_metrics["f1"] > best_val_f1
        if is_best:
            best_val_f1 = v_metrics["f1"]
            best_epoch  = epoch
            patience_count = 0
            _save_checkpoint(model, registry, currency, denomination,
                             epoch, v_metrics, split_data["metadata"])
        else:
            patience_count += 1

        _print_epoch_result(epoch, t_metrics, v_metrics, is_best,
                            optimizer, start_time, max_epochs)

    # ══════════════════════════════════════════════════════════════════════════
    # PHASE 2 — Fine-tune last N backbone blocks
    # ══════════════════════════════════════════════════════════════════════════
    if max_epochs > phase1_end:
        model.phase2_unfreeze(n_blocks=UNFREEZE_BLOCKS)
        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=PHASE2_LR, weight_decay=1e-4
        )
        scheduler = ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5,
            patience=4
        )

        for epoch in range(phase1_end + 1, max_epochs + 1):
            _print_epoch_header(epoch, max_epochs, "FINE-TUNE", optimizer)

            t_metrics = run_epoch(model, train_loader, criterion, optimizer,
                                  device, is_train=True,
                                  desc=f"Ep{epoch:02d} Train")
            v_metrics = run_epoch(model, val_loader, criterion, optimizer,
                                  device, is_train=False,
                                  desc=f"Ep{epoch:02d} Val  ")

            scheduler.step(v_metrics["f1"])

            history["train"].append(t_metrics)
            history["val"].append(v_metrics)

            is_best = v_metrics["f1"] > best_val_f1
            if is_best:
                best_val_f1    = v_metrics["f1"]
                best_epoch     = epoch
                patience_count = 0
                _save_checkpoint(model, registry, currency, denomination,
                                 epoch, v_metrics, split_data["metadata"])
            else:
                patience_count += 1

            _print_epoch_result(epoch, t_metrics, v_metrics, is_best,
                                optimizer, start_time, max_epochs)

            if patience_count >= PATIENCE:
                log.info(
                    "Early stopping at epoch %d. No improvement for %d epochs.",
                    epoch, PATIENCE
                )
                print(f"\n  [Early Stop] No val F1 improvement for {PATIENCE} epochs.")
                break

    # ── Final Summary ─────────────────────────────────────────────────────────
    total_time = (time.time() - start_time) / 60
    print("\n" + "="*65)
    print("  TRAINING COMPLETE")
    print(f"  Best Val F1    : {best_val_f1:.4f}  (epoch {best_epoch})")
    print(f"  Total time     : {total_time:.1f} min")
    print(f"  Model saved to : models/")
    print("="*65)
    print("\n[NEXT] Run: python ml/evaluate.py  to evaluate on test set")

    return {
        "best_val_f1": best_val_f1,
        "best_epoch":  best_epoch,
        "history":     history,
        "total_minutes": round(total_time, 1),
    }


# ─── Internal Helpers ─────────────────────────────────────────────────────────

def _save_checkpoint(model, registry, currency, denomination, epoch, v_metrics, split_meta):
    """Saves model checkpoint via the registry."""
    try:
        registry.save_model(
            model=model,
            currency=currency,
            denomination=denomination,
            metadata={
                "epoch":          epoch,
                "val_accuracy":   round(v_metrics["accuracy"] * 100, 2),
                "val_f1":         round(v_metrics["f1"], 4),
                "val_loss":       round(v_metrics["loss"], 4),
                "dataset_total":  split_meta.get("total", 0),
                "train_count":    split_meta.get("train_count", 0),
            }
        )
    except Exception as e:
        log.error("Failed to save checkpoint: %s", e)


def _print_epoch_header(epoch, max_epochs, phase, optimizer):
    """Prints epoch header line."""
    lr = optimizer.param_groups[0]["lr"]
    print(f"\nEpoch {epoch:02d}/{max_epochs} | Phase: {phase} | LR: {lr:.2e}")


def _print_epoch_result(epoch, t, v, is_best, optimizer, start_time, max_epochs):
    """Prints formatted epoch metrics."""
    elapsed = (time.time() - start_time) / 60
    eta     = (elapsed / epoch) * (max_epochs - epoch) if epoch > 0 else 0
    best_marker = " ← BEST ✓" if is_best else ""
    print(
        f"  Train → loss: {t['loss']:.4f}  acc: {t['accuracy']*100:.1f}%  f1: {t['f1']:.4f}"
    )
    print(
        f"  Val   → loss: {v['loss']:.4f}  acc: {v['accuracy']*100:.1f}%  f1: {v['f1']:.4f}"
        f"{best_marker}"
    )
    print(f"  Elapsed: {elapsed:.1f} min | ETA: ~{eta:.0f} min")


# ─── Lightweight Dataset Wrapper for Split Lists ───────────────────────────────

import cv2
import numpy as np

class _SplitDataset(torch.utils.data.Dataset if TORCH_AVAILABLE else object):
    """Lightweight dataset that loads from pre-computed split sample lists."""

    def __init__(self, samples: list, transform=None):
        self.samples   = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s   = self.samples[idx]
        img = cv2.imread(s["path"])
        if img is None:
            from config.settings import IMAGE_SIZE
            img = np.zeros((*IMAGE_SIZE, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            try:
                import albumentations as A
                if isinstance(self.transform, A.Compose):
                    img = self.transform(image=img)["image"]
                else:
                    from PIL import Image as PILImage
                    img = self.transform(PILImage.fromarray(img))
            except Exception as e:
                log.warning("Transform error at idx %d: %s", idx, e)

        return img, s["label"], {"path": s["path"]}


def _collate(batch):
    """Custom collate to handle (tensor, label, meta) tuples."""
    imgs, labels, metas = zip(*batch)
    try:
        imgs   = torch.stack(imgs)
        labels = torch.tensor(labels, dtype=torch.long)
    except Exception:
        pass
    return imgs, labels, list(metas)


# ─── CLI Entry Point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the CurrencyDetector model.")
    parser.add_argument("--currency",      default=DEFAULT_CURRENCY,     help="Currency code")
    parser.add_argument("--denomination",  default=DEFAULT_DENOMINATION, help="Denomination key")
    parser.add_argument("--epochs",        type=int, default=MAX_EPOCHS, help="Max epochs")
    parser.add_argument("--batch-size",    type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--no-pretrained", action="store_true",          help="Train from scratch")
    parser.add_argument("--force-split",   action="store_true",          help="Regenerate split")
    parser.add_argument("--resume",        type=str, default=None,       help="Resume from checkpoint path")
    args = parser.parse_args()

    train(
        currency=args.currency,
        denomination=args.denomination,
        max_epochs=args.epochs,
        batch_size=args.batch_size,
        pretrained=not args.no_pretrained,
        force_split=args.force_split,
        resume=args.resume,
    )
