"""
ml/explainability.py
====================
Gradient-weighted Class Activation Mapping (Grad-CAM).

This module hooks into the PyTorch CNN to mathematically determine which
regions of the input image contributed most to the final prediction.
It generates a visual heatmap (glowing red for high importance) that
can be overlaid on the original image.

This transforms the CNN from a "black box" into a fully explainable
system, satisfying Module 7 requirements.
"""

import sys
import base64
from pathlib import Path
from typing import Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.logger import get_logger

log = get_logger(__name__)

try:
    import torch
    import torch.nn.functional as F
    import numpy as np
    import cv2
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class GradCAM:
    """
    Implements Grad-CAM for PyTorch models.
    """
    def __init__(self, model: "torch.nn.Module", target_layer: "torch.nn.Module"):
        """
        Args:
            model: The full PyTorch model.
            target_layer: The specific convolutional layer to hook into
                          (usually the last conv layer before pooling).
        """
        self.model = model
        self.target_layer = target_layer
        
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self._forward_hook)
        self.target_layer.register_full_backward_hook(self._backward_hook)
        
    def _forward_hook(self, module, input, output):
        """Saves the feature maps (activations) during the forward pass."""
        self.activations = output.detach()
        
    def _backward_hook(self, module, grad_input, grad_output):
        """Saves the gradients during the backward pass."""
        self.gradients = grad_output[0].detach()
        
    def generate_heatmap(self, input_tensor: "torch.Tensor", target_class: Optional[int] = None) -> Optional["np.ndarray"]:
        """
        Runs the forward and backward passes to generate the Grad-CAM heatmap.
        
        Args:
            input_tensor: Normalized image tensor (1, C, H, W).
            target_class: The class index to explain (e.g., 1 for Fake).
                          If None, uses the model's top prediction.
                          
        Returns:
            A 2D numpy array (H, W) normalized between 0.0 and 1.0 representing
            the heatmap, or None if generation fails.
        """
        if not TORCH_AVAILABLE:
            return None
            
        self.model.eval()
        self.model.zero_grad()
        
        # Forward pass
        # The input tensor must require_grad so we can trace gradients all the way back
        input_tensor = input_tensor.clone().requires_grad_(True)
        logits = self.model(input_tensor)
        
        if target_class is None:
            target_class = logits.argmax(dim=1).item()
            
        # We want to explain the score of the target class
        score = logits[0, target_class]
        
        # Backward pass to get gradients at the target layer
        score.backward(retain_graph=True)
        
        if self.gradients is None or self.activations is None:
            log.error("Grad-CAM hooks failed to capture data.")
            return None
            
        # Global average pooling on the gradients to get importance weights for each feature map
        # shape: (1, Channels, 1, 1)
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        
        # Multiply each feature map by its importance weight
        # activations shape: (1, Channels, H_feat, W_feat)
        cam = torch.sum(weights * self.activations, dim=1).squeeze()
        
        # Apply ReLU to only keep features that positively contribute to the class
        cam = F.relu(cam)
        
        # Normalize between 0 and 1
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
            
        return cam.cpu().numpy()

    @staticmethod
    def overlay_heatmap(original_bgr: "np.ndarray", heatmap: "np.ndarray", alpha: float = 0.5) -> "np.ndarray":
        """
        Overlays the 2D heatmap array onto the original BGR image using a color map.
        
        Args:
            original_bgr: Original image (H, W, 3) in uint8.
            heatmap: 2D numpy array (H_feat, W_feat) with values 0.0-1.0.
            alpha: Opacity of the heatmap overlay (0.0 to 1.0).
            
        Returns:
            The combined image (H, W, 3) in uint8 BGR.
        """
        if not TORCH_AVAILABLE or heatmap is None:
            return original_bgr
            
        h, w = original_bgr.shape[:2]
        
        # Resize heatmap to match the original image dimensions
        heatmap_resized = cv2.resize(heatmap, (w, h))
        
        # Convert to 8-bit [0, 255]
        heatmap_8bit = np.uint8(255 * heatmap_resized)
        
        # Apply JET colormap (Red = high, Blue = low)
        heatmap_color = cv2.applyColorMap(heatmap_8bit, cv2.COLORMAP_JET)
        
        # Blend with original image
        overlay = cv2.addWeighted(heatmap_color, alpha, original_bgr, 1 - alpha, 0)
        return overlay

    @staticmethod
    def encode_base64(image_bgr: "np.ndarray") -> str:
        """Converts an OpenCV BGR image to a base64 JPEG string for the frontend."""
        if not TORCH_AVAILABLE:
            return ""
        success, buffer = cv2.imencode(".jpg", image_bgr)
        if not success:
            return ""
        return base64.b64encode(buffer).decode("utf-8")
