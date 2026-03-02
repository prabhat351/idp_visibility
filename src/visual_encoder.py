#!/usr/bin/env python3
"""
Visual Encoder Module for Smart Document Classifier

Provides neural network architectures for encoding document images
into feature vectors for multimodal classification.
"""

import logging
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import numpy as np

# Optional deep learning imports
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    
try:
    import torchvision.models as models
    from torchvision.models import ResNet18_Weights, ResNet50_Weights, EfficientNet_B0_Weights
    HAS_TORCHVISION = True
except ImportError:
    HAS_TORCHVISION = False

logger = logging.getLogger(__name__)


@dataclass
class VisualEncoderConfig:
    """Configuration for visual encoder."""
    backbone: str = "resnet18"  # resnet18, resnet50, efficientnet_b0
    pretrained: bool = True
    frozen_backbone: bool = False
    output_dim: int = 256
    dropout: float = 0.3
    use_attention: bool = True
    pool_type: str = "adaptive_avg"  # adaptive_avg, adaptive_max, attention


if HAS_TORCH:
    class AttentionPooling(nn.Module):
        """Attention-based pooling for spatial features."""
        
        def __init__(self, in_features: int, hidden_dim: int = 128):
            super().__init__()
            self.attention = nn.Sequential(
                nn.Linear(in_features, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, 1)
            )
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (batch, channels, height, width)
            batch_size, channels, h, w = x.shape
            
            # Reshape to (batch, h*w, channels)
            x_flat = x.view(batch_size, channels, -1).permute(0, 2, 1)
            
            # Compute attention weights
            attn_weights = self.attention(x_flat)  # (batch, h*w, 1)
            attn_weights = F.softmax(attn_weights, dim=1)
            
            # Weighted sum
            attended = (x_flat * attn_weights).sum(dim=1)  # (batch, channels)
            
            return attended
    
    
    class VisualEncoder(nn.Module):
        """Neural network encoder for document images."""
        
        def __init__(self, config: VisualEncoderConfig = None):
            super().__init__()
            self.config = config or VisualEncoderConfig()
            
            # Build backbone
            self.backbone, self.backbone_dim = self._build_backbone()
            
            # Pooling layer
            if self.config.pool_type == "attention":
                self.pool = AttentionPooling(self.backbone_dim)
            elif self.config.pool_type == "adaptive_max":
                self.pool = nn.AdaptiveMaxPool2d((1, 1))
            else:
                self.pool = nn.AdaptiveAvgPool2d((1, 1))
            
            # Projection head
            self.projection = nn.Sequential(
                nn.Linear(self.backbone_dim, self.config.output_dim * 2),
                nn.LayerNorm(self.config.output_dim * 2),
                nn.GELU(),
                nn.Dropout(self.config.dropout),
                nn.Linear(self.config.output_dim * 2, self.config.output_dim),
                nn.LayerNorm(self.config.output_dim)
            )
            
            # Freeze backbone if specified
            if self.config.frozen_backbone:
                self._freeze_backbone()
        
        def _build_backbone(self) -> Tuple[nn.Module, int]:
            """Build the CNN backbone."""
            if not HAS_TORCHVISION:
                raise ImportError("torchvision required for visual encoder")
            
            if self.config.backbone == "resnet18":
                weights = ResNet18_Weights.IMAGENET1K_V1 if self.config.pretrained else None
                backbone = models.resnet18(weights=weights)
                backbone_dim = 512
                # Remove final FC layer
                backbone = nn.Sequential(*list(backbone.children())[:-2])
                
            elif self.config.backbone == "resnet50":
                weights = ResNet50_Weights.IMAGENET1K_V2 if self.config.pretrained else None
                backbone = models.resnet50(weights=weights)
                backbone_dim = 2048
                backbone = nn.Sequential(*list(backbone.children())[:-2])
                
            elif self.config.backbone == "efficientnet_b0":
                weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if self.config.pretrained else None
                backbone = models.efficientnet_b0(weights=weights)
                backbone_dim = 1280
                # Remove classifier
                backbone = backbone.features
                
            else:
                raise ValueError(f"Unknown backbone: {self.config.backbone}")
            
            return backbone, backbone_dim
        
        def _freeze_backbone(self):
            """Freeze backbone parameters."""
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        def unfreeze_backbone(self, num_layers: int = -1):
            """Unfreeze backbone layers for fine-tuning."""
            layers = list(self.backbone.children())
            
            if num_layers == -1:
                # Unfreeze all
                for param in self.backbone.parameters():
                    param.requires_grad = True
            else:
                # Unfreeze last n layers
                for layer in layers[-num_layers:]:
                    for param in layer.parameters():
                        param.requires_grad = True
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """
            Forward pass.
            
            Args:
                x: Input images (batch, channels, height, width)
                
            Returns:
                Visual features (batch, output_dim)
            """
            # Extract features from backbone
            features = self.backbone(x)  # (batch, backbone_dim, h, w)
            
            # Pool features
            if self.config.pool_type == "attention":
                pooled = self.pool(features)  # (batch, backbone_dim)
            else:
                pooled = self.pool(features)
                pooled = pooled.view(pooled.size(0), -1)  # (batch, backbone_dim)
            
            # Project to output dimension
            output = self.projection(pooled)
            
            return output
        
        def get_feature_maps(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
            """Get intermediate feature maps for visualization."""
            feature_maps = {}
            
            # Hook to capture intermediate outputs
            def hook_fn(name):
                def hook(module, input, output):
                    feature_maps[name] = output.detach()
                return hook
            
            # Register hooks
            hooks = []
            for name, module in self.backbone.named_children():
                hooks.append(module.register_forward_hook(hook_fn(name)))
            
            # Forward pass
            with torch.no_grad():
                _ = self.forward(x)
            
            # Remove hooks
            for hook in hooks:
                hook.remove()
            
            return feature_maps
    
    
    class LightweightVisualEncoder(nn.Module):
        """Lightweight CNN encoder for faster inference."""
        
        def __init__(self, output_dim: int = 256, dropout: float = 0.3):
            super().__init__()
            
            self.features = nn.Sequential(
                # Block 1: 224 -> 112
                nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                
                # Block 2: 112 -> 56
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                
                # Block 3: 56 -> 28
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                
                # Block 4: 28 -> 14
                nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                
                # Block 5: 14 -> 7
                nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True),
            )
            
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            
            self.projection = nn.Sequential(
                nn.Linear(512, output_dim),
                nn.LayerNorm(output_dim),
                nn.Dropout(dropout)
            )
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            features = self.features(x)
            pooled = self.pool(features).view(x.size(0), -1)
            return self.projection(pooled)


class SimpleVisualEncoder:
    """Simple visual encoder using handcrafted features (no deep learning)."""
    
    def __init__(self, output_dim: int = 256):
        self.output_dim = output_dim
    
    def encode(self, images: List[np.ndarray]) -> np.ndarray:
        """Encode images using simple features."""
        features = []
        
        for img in images:
            if img is None or img.size == 0:
                features.append(np.zeros(self.output_dim))
                continue
            
            feat = self._extract_simple_features(img)
            
            # Pad or truncate to output_dim
            if len(feat) < self.output_dim:
                feat = np.pad(feat, (0, self.output_dim - len(feat)))
            else:
                feat = feat[:self.output_dim]
            
            features.append(feat)
        
        return np.array(features)
    
    def _extract_simple_features(self, img: np.ndarray) -> np.ndarray:
        """Extract simple statistical features from image."""
        features = []
        
        # Color statistics per channel
        for c in range(min(3, img.shape[-1] if len(img.shape) == 3 else 1)):
            if len(img.shape) == 3:
                channel = img[:, :, c]
            else:
                channel = img
            
            features.extend([
                np.mean(channel),
                np.std(channel),
                np.min(channel),
                np.max(channel),
                np.median(channel)
            ])
        
        # Spatial statistics
        h, w = img.shape[:2]
        features.extend([
            h / w,  # Aspect ratio
            h * w / (224 * 224),  # Relative size
        ])
        
        # Edge density (simple approximation)
        if len(img.shape) == 3:
            gray = np.mean(img, axis=2)
        else:
            gray = img
        
        # Simple gradient magnitude
        grad_x = np.abs(np.diff(gray, axis=1))
        grad_y = np.abs(np.diff(gray, axis=0))
        features.append(np.mean(grad_x))
        features.append(np.mean(grad_y))
        
        return np.array(features, dtype=np.float32)


def create_visual_encoder(config: Dict[str, Any] = None) -> Any:
    """Factory function to create appropriate visual encoder."""
    config = config or {}
    
    if HAS_TORCH and config.get("use_neural", True):
        encoder_config = VisualEncoderConfig(
            backbone=config.get("backbone", "resnet18"),
            pretrained=config.get("pretrained", True),
            frozen_backbone=config.get("frozen_backbone", False),
            output_dim=config.get("output_dim", 256),
            dropout=config.get("dropout", 0.3),
            use_attention=config.get("use_attention", True),
            pool_type=config.get("pool_type", "adaptive_avg")
        )
        
        if config.get("lightweight", False):
            return LightweightVisualEncoder(
                output_dim=config.get("output_dim", 256),
                dropout=config.get("dropout", 0.3)
            )
        
        return VisualEncoder(encoder_config)
    else:
        logger.warning("PyTorch not available, using simple visual encoder")
        return SimpleVisualEncoder(output_dim=config.get("output_dim", 256))