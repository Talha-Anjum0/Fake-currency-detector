"""
ml/feature_extractor.py
=======================
EfficientNet-B4 backbone loader and feature extraction utilities.

Why separated from model.py:
- The backbone can be reused for denomination classification and
  future multi-currency identification without reloading weights.
- Clean separation: backbone = feature extractor, model.py = classifier.

Key design:
- Backbone is loaded with pretrained ImageNet weights (downloads ~74MB once).
- Original classification head (1000 classes) is removed.
- Global Average Pooling collapses spatial dims → 1,792-dim feature vector.
- freeze_backbone() / unfreeze_last_n_blocks() support two-phase training.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.logger import get_logger

log = get_logger(__name__)

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    log.warning("PyTorch not installed. Feature extractor unavailable.")

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False
    log.warning("timm not installed. Run: pip install timm")


# ─── Constants ────────────────────────────────────────────────────────────────

BACKBONE_NAME       = "efficientnet_b4"
FEATURE_DIM         = 1792       # EfficientNet-B4 output feature dimension
PRETRAINED_WEIGHTS  = True       # Use ImageNet pretrained weights


# ─── Backbone Loader ──────────────────────────────────────────────────────────

def get_backbone(pretrained: bool = PRETRAINED_WEIGHTS) -> "nn.Module":
    """
    Loads EfficientNet-B4 backbone with the classification head removed.

    The backbone outputs a 1,792-dimensional feature vector per image after
    Global Average Pooling — a rich numerical fingerprint of the input.

    Args:
        pretrained: If True, loads ImageNet pretrained weights (~74MB, downloaded once).

    Returns:
        nn.Module — the backbone feature extractor.

    Raises:
        ImportError if timm or torch are not installed.
    """
    if not TIMM_AVAILABLE:
        raise ImportError(
            "timm is required for EfficientNet-B4. "
            "Run: pip install timm"
        )
    if not TORCH_AVAILABLE:
        raise ImportError("PyTorch is required. Run: pip install torch torchvision")

    log.info(
        "Loading %s backbone (pretrained=%s)...",
        BACKBONE_NAME, pretrained
    )

    # timm's create_model with num_classes=0 removes the classification head
    # and returns the feature extractor with Global Average Pooling applied.
    backbone = timm.create_model(
        BACKBONE_NAME,
        pretrained=pretrained,
        num_classes=0,          # Remove classifier head
        global_pool="avg",      # Global Average Pooling → (batch, 1792)
    )

    log.info(
        "Backbone loaded. Output feature dimension: %d",
        FEATURE_DIM
    )
    return backbone


# ─── Freeze / Unfreeze Controls ───────────────────────────────────────────────

def freeze_backbone(backbone: "nn.Module") -> None:
    """
    Freezes all backbone parameters.
    Used in Phase 1 training — only the classification head trains.

    Args:
        backbone: The EfficientNet backbone module.
    """
    for param in backbone.parameters():
        param.requires_grad = False

    frozen_count = sum(1 for p in backbone.parameters() if not p.requires_grad)
    log.info("Backbone frozen. %d parameters frozen.", frozen_count)


def unfreeze_last_n_blocks(backbone: "nn.Module", n: int = 3) -> None:
    """
    Unfreezes the last N blocks of the EfficientNet backbone for fine-tuning.

    In Phase 2, we unfreeze the last few blocks to allow the backbone to
    adapt its learned features to PKR currency-specific patterns.
    We keep early blocks frozen because they learn universal features
    (edges, textures) that are useful for all image tasks.

    Args:
        backbone: The EfficientNet backbone module.
        n: Number of blocks to unfreeze from the end (default 3).
    """
    # First freeze everything
    for param in backbone.parameters():
        param.requires_grad = False

    # Then unfreeze the last N blocks
    # EfficientNet-B4 has blocks named 'blocks' in timm
    if hasattr(backbone, "blocks"):
        total_blocks = len(backbone.blocks)
        unfreeze_from = max(0, total_blocks - n)
        for i in range(unfreeze_from, total_blocks):
            for param in backbone.blocks[i].parameters():
                param.requires_grad = True
        # Always unfreeze the head (conv_head + bn2)
        for module_name in ["conv_head", "bn2"]:
            if hasattr(backbone, module_name):
                for param in getattr(backbone, module_name).parameters():
                    param.requires_grad = True

    trainable = sum(1 for p in backbone.parameters() if p.requires_grad)
    frozen    = sum(1 for p in backbone.parameters() if not p.requires_grad)
    log.info(
        "Unfroze last %d blocks. Trainable params: %d | Frozen: %d",
        n, trainable, frozen
    )


def get_trainable_param_count(model: "nn.Module") -> dict:
    """Returns count of trainable vs total parameters."""
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total":     total,
        "trainable": trainable,
        "frozen":    total - trainable,
        "trainable_pct": round(100 * trainable / max(total, 1), 2),
    }


# ─── Feature Extraction Utility ───────────────────────────────────────────────

def extract_features(
    backbone: "nn.Module",
    image_tensor: "torch.Tensor",
    device: "torch.device | None" = None,
) -> "torch.Tensor":
    """
    Extracts the 1,792-dimensional feature vector from an image tensor.

    Args:
        backbone: Frozen or unfrozen EfficientNet backbone.
        image_tensor: Shape (batch, 3, 380, 380).
        device: Target device. Auto-detects if None.

    Returns:
        Feature tensor of shape (batch, 1792).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    backbone = backbone.to(device)
    image_tensor = image_tensor.to(device)

    backbone.eval()
    with torch.no_grad():
        features = backbone(image_tensor)

    return features   # shape: (batch, 1792)
