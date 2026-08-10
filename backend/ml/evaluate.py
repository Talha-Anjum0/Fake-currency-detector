"""
ml/evaluate.py
==============
Comprehensive model evaluation on the held-out test set.

Produces:
- Console report with all metrics
- reports/evaluation_PKR_v1.txt     — saved text report
- reports/confusion_matrix_PKR.png  — visual confusion matrix
- reports/roc_curve_PKR.png         — ROC curve chart

Usage:
    python ml/evaluate.py                       # Evaluate best PKR model
    python ml/evaluate.py --currency PKR        # Explicit currency
    python ml/evaluate.py --version v1.0        # Specific version

Key metric: RECALL
    Recall = how many of the actual fake notes did we catch?
    A missed fake (False Negative) = real money lost.
    Target: recall > 95%.
"""

import sys
import json
from pathlib import Path
from datetime import datetime

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import REPORTS_DIR, DEFAULT_CURRENCY, DEFAULT_DENOMINATION
from data.split_dataset import load_split
from data.augmentation import get_eval_transforms
from ml.model_registry import ModelRegistry
from utils.logger import get_logger

log = get_logger(__name__)

try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False

try:
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score,
        f1_score, roc_auc_score, confusion_matrix,
        classification_report
    )
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    log.warning("scikit-learn not installed. Some metrics will be skipped.")

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


# ─── Evaluation ───────────────────────────────────────────────────────────────

def evaluate(
    currency: str     = DEFAULT_CURRENCY,
    denomination: str = DEFAULT_DENOMINATION,
    version: str      = "best",
    save_plots: bool  = True,
) -> dict:
    """
    Loads the saved model, runs it on the test set, and reports all metrics.

    Args:
        currency: Currency code.
        denomination: Denomination key.
        version: Model version ('best' to use the highest F1 model).
        save_plots: If True, generates and saves confusion matrix + ROC curve.

    Returns:
        dict with all computed metrics.
    """
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch required. Run: pip install torch torchvision")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load model ────────────────────────────────────────────────────────────
    registry = ModelRegistry()
    if version == "best":
        model, meta = registry.load_best_model(currency=currency)
    else:
        model, meta = registry.load_model(currency=currency, version=version)

    model = model.to(device)
    model.eval()
    log.info("Loaded model: %s v%s", currency, meta.get("version", "?"))

    # ── Load test split ───────────────────────────────────────────────────────
    split_data = load_split(currency=currency, denomination=denomination)
    if split_data is None or not split_data.get("test"):
        raise FileNotFoundError(
            f"No test split found for {currency}/{denomination}. "
            "Run ml/train.py first to create the split."
        )

    test_samples = split_data["test"]
    log.info("Test set size: %d images", len(test_samples))

    # ── Run inference on test set ─────────────────────────────────────────────
    transform  = get_eval_transforms()
    all_labels = []
    all_preds  = []
    all_probs  = []    # P(Fake) for each sample — used for AUC-ROC

    import cv2 as _cv2
    import numpy as _np

    log.info("Running inference on %d test images...", len(test_samples))
    with torch.no_grad():
        for sample in test_samples:
            img_bgr = _cv2.imread(sample["path"])
            if img_bgr is None:
                log.warning("Cannot read: %s — skipping", sample["path"])
                continue

            img_rgb = _cv2.cvtColor(img_bgr, _cv2.COLOR_BGR2RGB)

            # Apply eval transform
            try:
                import albumentations as A
                if isinstance(transform, A.Compose):
                    img_tensor = transform(image=img_rgb)["image"]
                else:
                    from PIL import Image as PILImage
                    img_tensor = transform(PILImage.fromarray(img_rgb))
            except Exception as e:
                log.warning("Transform error: %s", e)
                continue

            img_tensor = img_tensor.unsqueeze(0).to(device, dtype=torch.float32)
            logits     = model(img_tensor)
            probs      = F.softmax(logits, dim=1)[0]

            pred  = int(torch.argmax(probs).item())
            p_fake = float(probs[1].item())

            all_labels.append(sample["label"])
            all_preds.append(pred)
            all_probs.append(p_fake)

    if not all_labels:
        raise RuntimeError("No test images could be loaded. Check paths in split file.")

    # ── Compute Metrics ───────────────────────────────────────────────────────
    metrics = _compute_all_metrics(all_labels, all_preds, all_probs)
    metrics["test_size"]   = len(all_labels)
    metrics["currency"]    = currency
    metrics["denomination"] = denomination
    metrics["model_version"] = meta.get("version", "unknown")
    metrics["eval_date"]   = datetime.now().strftime("%Y-%m-%d %H:%M")

    # ── Print Report ──────────────────────────────────────────────────────────
    report_text = _format_report(metrics, all_labels, all_preds, meta)
    print(report_text)

    # ── Save Text Report ──────────────────────────────────────────────────────
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = REPORTS_DIR / f"evaluation_{currency}_{ts}.txt"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report_text)
    log.info("Report saved: %s", report_file)

    # ── Save Plots ────────────────────────────────────────────────────────────
    if save_plots:
        _save_confusion_matrix(all_labels, all_preds, currency, ts)
        _save_roc_curve(all_labels, all_probs, metrics.get("auc_roc"), currency, ts)

    return metrics


# ─── Metric Computation ───────────────────────────────────────────────────────

def _compute_all_metrics(labels: list, preds: list, probs: list) -> dict:
    """Computes the full set of classification metrics."""
    if SKLEARN_AVAILABLE:
        metrics = {
            "accuracy":  round(accuracy_score(labels, preds) * 100, 2),
            "precision": round(precision_score(labels, preds, zero_division=0) * 100, 2),
            "recall":    round(recall_score(labels, preds, zero_division=0) * 100, 2),
            "f1":        round(f1_score(labels, preds, zero_division=0) * 100, 2),
        }
        try:
            metrics["auc_roc"] = round(roc_auc_score(labels, probs), 4)
        except Exception:
            metrics["auc_roc"] = None

        cm = confusion_matrix(labels, preds, labels=[0, 1])
        metrics["tn"] = int(cm[0][0])
        metrics["fp"] = int(cm[0][1])
        metrics["fn"] = int(cm[1][0])
        metrics["tp"] = int(cm[1][1])
    else:
        tp = sum(1 for l, p in zip(labels, preds) if l == 1 and p == 1)
        fp = sum(1 for l, p in zip(labels, preds) if l == 0 and p == 1)
        fn = sum(1 for l, p in zip(labels, preds) if l == 1 and p == 0)
        tn = sum(1 for l, p in zip(labels, preds) if l == 0 and p == 0)
        prec = tp / max(tp + fp, 1)
        rec  = tp / max(tp + fn, 1)
        f1   = 2 * prec * rec / max(prec + rec, 1e-8)
        acc  = (tp + tn) / max(len(labels), 1)
        metrics = {
            "accuracy":  round(acc * 100, 2),
            "precision": round(prec * 100, 2),
            "recall":    round(rec * 100, 2),
            "f1":        round(f1 * 100, 2),
            "auc_roc":   None,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        }
    return metrics


def _format_report(metrics: dict, labels: list, preds: list, meta: dict) -> str:
    """Formats the evaluation report as a string."""
    lines = [
        "",
        "=" * 60,
        "  EVALUATION REPORT — CURRENCY DETECTOR",
        "=" * 60,
        f"  Currency     : {metrics.get('currency', 'PKR')}",
        f"  Denomination : {metrics.get('denomination', 'mixed')}",
        f"  Model version: {metrics.get('model_version', 'N/A')}",
        f"  Test images  : {metrics.get('test_size', 0)}",
        f"  Eval date    : {metrics.get('eval_date', '')}",
        "-" * 60,
        "",
        "  METRICS:",
        f"    Accuracy   : {metrics['accuracy']}%",
        f"    Precision  : {metrics['precision']}%   (of notes called Fake, how many truly are?)",
        f"    Recall     : {metrics['recall']}%   ← KEY: of all fakes, how many caught?",
        f"    F1 Score   : {metrics['f1']}%",
    ]
    if metrics.get("auc_roc"):
        lines.append(f"    AUC-ROC    : {metrics['auc_roc']}")

    lines += [
        "",
        "  CONFUSION MATRIX:",
        f"    True  Negatives (Real → Real) : {metrics.get('tn', '?'):>6}  ✅",
        f"    False Positives (Real → Fake) : {metrics.get('fp', '?'):>6}  (false alarms)",
        f"    False Negatives (Fake → Real) : {metrics.get('fn', '?'):>6}  ⚠️  MISSED FAKES",
        f"    True  Positives (Fake → Fake) : {metrics.get('tp', '?'):>6}  ✅",
        "",
    ]

    # Recall interpretation
    recall = metrics["recall"]
    if recall >= 95:
        lines.append(f"  STATUS: ✅ EXCELLENT — Catching {recall}% of all fake notes")
    elif recall >= 90:
        lines.append(f"  STATUS: ✅ GOOD — Catching {recall}% of all fake notes")
    elif recall >= 80:
        lines.append(f"  STATUS: ⚠️  FAIR — Missing {100-recall:.0f}% of fake notes. Collect more data.")
    else:
        lines.append(f"  STATUS: ❌ POOR — Missing {100-recall:.0f}% of fake notes. Model needs improvement.")

    lines.append("=" * 60)

    if SKLEARN_AVAILABLE:
        lines += [
            "",
            "  FULL CLASSIFICATION REPORT:",
            classification_report(labels, preds, target_names=["Real", "Fake"]),
        ]

    return "\n".join(lines)


# ─── Plot Generators ──────────────────────────────────────────────────────────

def _save_confusion_matrix(labels, preds, currency, timestamp):
    """Generates and saves a confusion matrix image using OpenCV."""
    if not (CV2_AVAILABLE and NUMPY_AVAILABLE and SKLEARN_AVAILABLE):
        return
    try:
        cm = confusion_matrix(labels, preds, labels=[0, 1])
        img = _draw_confusion_matrix(cm)
        path = REPORTS_DIR / f"confusion_matrix_{currency}_{timestamp}.png"
        import cv2 as _cv2
        _cv2.imwrite(str(path), img)
        log.info("Confusion matrix saved: %s", path)
    except Exception as e:
        log.warning("Could not save confusion matrix: %s", e)


def _draw_confusion_matrix(cm) -> "np.ndarray":
    """Draws a simple 2×2 confusion matrix as an image."""
    import numpy as _np, cv2 as _cv2

    cell  = 160
    pad   = 60
    size  = 2 * cell + pad
    img   = _np.full((size + pad, size + pad, 3), 255, dtype=_np.uint8)

    labels_str = ["Real (0)", "Fake (1)"]
    colors = {
        (0, 0): (200, 230, 200),   # TN — green
        (0, 1): (200, 200, 240),   # FP — blue
        (1, 0): (240, 200, 200),   # FN — red
        (1, 1): (200, 230, 200),   # TP — green
    }

    for r in range(2):
        for c in range(2):
            x1 = pad + c * cell
            y1 = pad + r * cell
            x2, y2 = x1 + cell, y1 + cell
            _cv2.rectangle(img, (x1, y1), (x2, y2), colors[(r, c)], -1)
            _cv2.rectangle(img, (x1, y1), (x2, y2), (100, 100, 100), 1)
            val = str(cm[r][c])
            tw, th = _cv2.getTextSize(val, _cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)[0]
            _cv2.putText(img, val,
                        (x1 + (cell - tw)//2, y1 + (cell + th)//2),
                        _cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2)

    # Axis labels
    for i, label in enumerate(labels_str):
        _cv2.putText(img, label, (pad + i*cell + 10, pad - 10),
                    _cv2.FONT_HERSHEY_SIMPLEX, 0.45, (50, 50, 50), 1)
        _cv2.putText(img, label, (5, pad + i*cell + cell//2),
                    _cv2.FONT_HERSHEY_SIMPLEX, 0.45, (50, 50, 50), 1)

    _cv2.putText(img, "Predicted", (pad + cell//2 - 30, 15),
                _cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 80), 1)
    _cv2.putText(img, "Actual", (5, pad + cell - 10),
                _cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 80), 1)

    return img


def _save_roc_curve(labels, probs, auc, currency, timestamp):
    """Saves a simple ROC curve chart using matplotlib (if available)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import roc_curve

        fpr, tpr, _ = roc_curve(labels, probs)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, color="#2196F3", lw=2,
                 label=f"AUC = {auc:.4f}" if auc else "ROC Curve")
        plt.plot([0,1],[0,1], color="#999", linestyle="--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate (Recall)")
        plt.title(f"ROC Curve — {currency} Currency Detector")
        plt.legend(loc="lower right")
        plt.tight_layout()
        path = REPORTS_DIR / f"roc_curve_{currency}_{timestamp}.png"
        plt.savefig(str(path), dpi=120)
        plt.close()
        log.info("ROC curve saved: %s", path)
    except Exception as e:
        log.warning("Could not save ROC curve: %s", e)


# ─── CLI Entry Point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate the trained CurrencyDetector model.")
    parser.add_argument("--currency",     default=DEFAULT_CURRENCY,     help="Currency code")
    parser.add_argument("--denomination", default=DEFAULT_DENOMINATION, help="Denomination key")
    parser.add_argument("--version",      default="best",               help="Model version")
    parser.add_argument("--no-plots",     action="store_true",          help="Skip plot generation")
    args = parser.parse_args()

    evaluate(
        currency=args.currency,
        denomination=args.denomination,
        version=args.version,
        save_plots=not args.no_plots,
    )
