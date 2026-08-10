"""
ml/model.py
===========
Full CurrencyDetector model = EfficientNet-B4 backbone + custom classification head.

Architecture:
    Input (3, 380, 380)
    → EfficientNet-B4 backbone → 1792-dim feature vector
    → Linear(1792→512) + ReLU + Dropout(0.3)
    → Linear(512→128)  + ReLU + Dropout(0.3)
    → Linear(128→2)    → [Real_logit, Fake_logit]
    → Softmax → [P(Real), P(Fake)]

The classification head is intentionally three layers deep (not one) because:
- A single linear layer from 1792→2 doesn't learn non-linear boundaries
- Two Dropout layers reduce overfitting on our relatively small dataset (1,600 images)
- Intermediate dimension 512→128 forces the model to compress features progressively
"""

import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.settings import IMAGE_SIZE
from config.constants import NoteLabel
from ml.feature_extractor import (
    get_backbone, freeze_backbone, unfreeze_last_n_blocks,
    get_trainable_param_count, FEATURE_DIM
)
from utils.logger import get_logger

log = get_logger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


# ─── Classification Head ──────────────────────────────────────────────────────

class ClassificationHead(nn.Module):
    """
    Three-layer classification head that maps the 1,792-dim
    EfficientNet feature vector to a 2-class output (Real / Fake).

    Design rationale:
    - Dropout(0.3) after each ReLU — prevents memorization of training images
    - Progressive compression: 1792 → 512 → 128 → 2
    - No activation on final layer (raw logits for CrossEntropyLoss)
    """

    def __init__(
        self,
        in_features: int = FEATURE_DIM,
        hidden1: int = 512,
        hidden2: int = 128,
        num_classes: int = 2,
        dropout_rate: float = 0.3,
    ):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(in_features, hidden1),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(hidden2, num_classes),
        )

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        return self.classifier(x)


# ─── Full Model ────────────────────────────────────────────────────────────────

class CurrencyDetector(nn.Module):
    """
    Full fake currency detection model.

    Usage:
        model = CurrencyDetector()
        model.phase1_freeze()    # Phase 1: only head trains
        model.phase2_unfreeze()  # Phase 2: fine-tune last 3 blocks

        # Training:
        logits = model(image_batch)   # shape (batch, 2)
        loss = criterion(logits, labels)

        # Inference:
        result = model.predict(image_tensor)   # PredictionResult
    """

    def __init__(
        self,
        pretrained: bool = True,
        dropout_rate: float = 0.3,
        num_classes: int = 2,
    ):
        super().__init__()
        self.backbone = get_backbone(pretrained=pretrained)
        self.head     = ClassificationHead(
            in_features=FEATURE_DIM,
            dropout_rate=dropout_rate,
            num_classes=num_classes,
        )
        self.num_classes = num_classes
        log.info("CurrencyDetector created. Backbone: EfficientNet-B4")

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        """
        Full forward pass.

        Args:
            x: Image tensor of shape (batch, 3, H, W).

        Returns:
            Logits tensor of shape (batch, 2) — [real_score, fake_score].
            Use F.softmax(logits, dim=1) to get probabilities.
        """
        features = self.backbone(x)   # (batch, 1792)
        logits   = self.head(features) # (batch, 2)
        return logits

    def predict(
        self,
        x: "torch.Tensor",
        device: Optional["torch.device"] = None,
    ) -> Tuple[int, float, float]:
        """
        Runs inference on a single image tensor.

        Args:
            x: Image tensor, shape (1, 3, H, W) or (3, H, W).
            device: Target device. Auto-detects if None.

        Returns:
            (predicted_label, confidence, fake_probability)
            - predicted_label: 0=Real, 1=Fake
            - confidence: Probability of the predicted class (0.0–1.0)
            - fake_probability: P(Fake) regardless of prediction (0.0–1.0)
        """
        if device is None:
            device = next(self.parameters()).device

        self.eval()
        with torch.no_grad():
            if x.dim() == 3:
                x = x.unsqueeze(0)    # Add batch dimension
            x = x.to(device)

            logits = self.forward(x)                          # (1, 2)
            probs  = F.softmax(logits, dim=1)[0]              # (2,)

            fake_prob  = float(probs[NoteLabel.FAKE].item())
            real_prob  = float(probs[NoteLabel.REAL].item())
            pred_label = int(torch.argmax(probs).item())
            confidence = float(probs[pred_label].item())

        return pred_label, confidence, fake_prob

    # ─── Phase Controls ──────────────────────────────────────────────────────

    def phase1_freeze(self) -> None:
        """
        Phase 1: Freeze backbone, train only the classification head.
        Call this before the first training phase.
        """
        freeze_backbone(self.backbone)
        # Ensure head is trainable
        for param in self.head.parameters():
            param.requires_grad = True
        stats = get_trainable_param_count(self)
        log.info(
            "Phase 1 — Backbone frozen. "
            "Trainable: %s / %s params (%.1f%%)",
            f"{stats['trainable']:,}", f"{stats['total']:,}",
            stats["trainable_pct"]
        )

    def phase2_unfreeze(self, n_blocks: int = 3) -> None:
        """
        Phase 2: Unfreeze the last N backbone blocks for fine-tuning.
        Call this after Phase 1 is complete.

        Args:
            n_blocks: Number of EfficientNet blocks to unfreeze from end.
        """
        unfreeze_last_n_blocks(self.backbone, n=n_blocks)
        stats = get_trainable_param_count(self)
        log.info(
            "Phase 2 — Last %d blocks unfrozen. "
            "Trainable: %s / %s params (%.1f%%)",
            n_blocks,
            f"{stats['trainable']:,}", f"{stats['total']:,}",
            stats["trainable_pct"]
        )

    def get_param_stats(self) -> dict:
        """Returns parameter count statistics."""
        return get_trainable_param_count(self)

    def summary(self) -> str:
        """Human-readable model summary."""
        stats = get_trainable_param_count(self)
        return (
            f"CurrencyDetector | EfficientNet-B4 + 3-layer head | "
            f"Total params: {stats['total']:,} | "
            f"Trainable: {stats['trainable']:,} ({stats['trainable_pct']}%)"
        )
