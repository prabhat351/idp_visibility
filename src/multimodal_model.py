#!/usr/bin/env python3
"""
Multimodal Model for Smart Document Classifier

Combines text and visual features for document classification.
"""

import logging
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

from .visual_encoder import VisualEncoder, VisualEncoderConfig, create_visual_encoder

logger = logging.getLogger(__name__)


@dataclass
class MultimodalConfig:
    """Configuration for multimodal model."""
    # Text encoder
    text_input_dim: int = 768  # BERT hidden size
    text_hidden_dim: int = 256
    
    # Visual encoder
    visual_config: Dict[str, Any] = field(default_factory=lambda: {
        "backbone": "resnet18",
        "pretrained": True,
        "output_dim": 256
    })
    
    # Fusion
    fusion_type: str = "attention"  # concat, attention, gated, bilinear
    fusion_dim: int = 512
    
    # Classifier
    num_classes: int = 10
    dropout: float = 0.3
    
    # Training
    use_visual: bool = True
    visual_weight: float = 0.5  # Weight for visual features in fusion


if HAS_TORCH:
    class CrossModalAttention(nn.Module):
        """Cross-modal attention between text and visual features."""
        
        def __init__(self, text_dim: int, visual_dim: int, hidden_dim: int):
            super().__init__()
            
            self.text_proj = nn.Linear(text_dim, hidden_dim)
            self.visual_proj = nn.Linear(visual_dim, hidden_dim)
            
            self.attention = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=4,
                dropout=0.1,
                batch_first=True
            )
            
            self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        
        def forward(self, text_feat: torch.Tensor, visual_feat: torch.Tensor) -> torch.Tensor:
            # Project features
            text_proj = self.text_proj(text_feat).unsqueeze(1)  # (batch, 1, hidden)
            visual_proj = self.visual_proj(visual_feat).unsqueeze(1)  # (batch, 1, hidden)
            
            # Cross attention: text attends to visual
            combined = torch.cat([text_proj, visual_proj], dim=1)  # (batch, 2, hidden)
            attn_out, _ = self.attention(combined, combined, combined)
            
            # Pool and project
            pooled = attn_out.mean(dim=1)
            return self.output_proj(pooled)
    
    
    class GatedFusion(nn.Module):
        """Gated fusion of text and visual features."""
        
        def __init__(self, text_dim: int, visual_dim: int, output_dim: int):
            super().__init__()
            
            self.text_proj = nn.Linear(text_dim, output_dim)
            self.visual_proj = nn.Linear(visual_dim, output_dim)
            
            # Gating mechanism
            self.gate = nn.Sequential(
                nn.Linear(text_dim + visual_dim, output_dim),
                nn.Sigmoid()
            )
        
        def forward(self, text_feat: torch.Tensor, visual_feat: torch.Tensor) -> torch.Tensor:
            text_proj = self.text_proj(text_feat)
            visual_proj = self.visual_proj(visual_feat)
            
            # Compute gate
            combined = torch.cat([text_feat, visual_feat], dim=-1)
            gate = self.gate(combined)
            
            # Gated combination
            fused = gate * text_proj + (1 - gate) * visual_proj
            return fused
    
    
    class BilinearFusion(nn.Module):
        """Bilinear fusion of text and visual features."""
        
        def __init__(self, text_dim: int, visual_dim: int, output_dim: int):
            super().__init__()
            
            self.bilinear = nn.Bilinear(text_dim, visual_dim, output_dim)
            self.text_proj = nn.Linear(text_dim, output_dim)
            self.visual_proj = nn.Linear(visual_dim, output_dim)
        
        def forward(self, text_feat: torch.Tensor, visual_feat: torch.Tensor) -> torch.Tensor:
            bilinear_out = self.bilinear(text_feat, visual_feat)
            text_out = self.text_proj(text_feat)
            visual_out = self.visual_proj(visual_feat)
            
            return bilinear_out + text_out + visual_out
    
    
    class MultimodalClassifier(nn.Module):
        """Multimodal document classifier combining text and visual features."""
        
        def __init__(self, config: MultimodalConfig):
            super().__init__()
            self.config = config
            
            # Text encoder (projection from pre-extracted features)
            self.text_encoder = nn.Sequential(
                nn.Linear(config.text_input_dim, config.text_hidden_dim),
                nn.LayerNorm(config.text_hidden_dim),
                nn.GELU(),
                nn.Dropout(config.dropout)
            )
            
            # Visual encoder
            if config.use_visual:
                self.visual_encoder = create_visual_encoder(config.visual_config)
                visual_dim = config.visual_config.get("output_dim", 256)
            else:
                self.visual_encoder = None
                visual_dim = 0
            
            # Fusion layer
            text_dim = config.text_hidden_dim
            
            if config.use_visual:
                if config.fusion_type == "concat":
                    self.fusion = nn.Sequential(
                        nn.Linear(text_dim + visual_dim, config.fusion_dim),
                        nn.LayerNorm(config.fusion_dim),
                        nn.GELU(),
                        nn.Dropout(config.dropout)
                    )
                elif config.fusion_type == "attention":
                    self.fusion = CrossModalAttention(text_dim, visual_dim, config.fusion_dim)
                elif config.fusion_type == "gated":
                    self.fusion = GatedFusion(text_dim, visual_dim, config.fusion_dim)
                elif config.fusion_type == "bilinear":
                    self.fusion = BilinearFusion(text_dim, visual_dim, config.fusion_dim)
                else:
                    raise ValueError(f"Unknown fusion type: {config.fusion_type}")
                
                classifier_input = config.fusion_dim
            else:
                self.fusion = None
                classifier_input = text_dim
            
            # Classification head
            self.classifier = nn.Sequential(
                nn.Linear(classifier_input, classifier_input // 2),
                nn.LayerNorm(classifier_input // 2),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(classifier_input // 2, config.num_classes)
            )
        
        def forward(
            self,
            text_features: torch.Tensor,
            images: Optional[torch.Tensor] = None,
            return_embeddings: bool = False
        ) -> Dict[str, torch.Tensor]:
            """
            Forward pass.
            
            Args:
                text_features: Pre-extracted text features (batch, text_input_dim)
                images: Document images (batch, 3, H, W)
                return_embeddings: Whether to return intermediate embeddings
                
            Returns:
                Dictionary with logits and optionally embeddings
            """
            # Encode text
            text_encoded = self.text_encoder(text_features)
            
            # Encode visual (if available)
            if self.config.use_visual and images is not None and self.visual_encoder is not None:
                visual_encoded = self.visual_encoder(images)
                
                # Fuse modalities
                if self.config.fusion_type == "concat":
                    combined = torch.cat([text_encoded, visual_encoded], dim=-1)
                    fused = self.fusion(combined)
                else:
                    fused = self.fusion(text_encoded, visual_encoded)
            else:
                fused = text_encoded
                visual_encoded = None
            
            # Classify
            logits = self.classifier(fused)
            
            output = {"logits": logits}
            
            if return_embeddings:
                output["text_embedding"] = text_encoded
                output["visual_embedding"] = visual_encoded
                output["fused_embedding"] = fused
            
            return output
        
        def get_attention_weights(
            self,
            text_features: torch.Tensor,
            images: torch.Tensor
        ) -> Optional[torch.Tensor]:
            """Get attention weights for interpretability."""
            if not isinstance(self.fusion, CrossModalAttention):
                return None
            
            text_encoded = self.text_encoder(text_features)
            visual_encoded = self.visual_encoder(images)
            
            # Get attention weights
            text_proj = self.fusion.text_proj(text_encoded).unsqueeze(1)
            visual_proj = self.fusion.visual_proj(visual_encoded).unsqueeze(1)
            combined = torch.cat([text_proj, visual_proj], dim=1)
            
            _, attn_weights = self.fusion.attention(
                combined, combined, combined,
                need_weights=True
            )
            
            return attn_weights


class SimpleMultimodalClassifier:
    """Simple multimodal classifier without deep learning."""
    
    def __init__(
        self,
        num_classes: int,
        text_weight: float = 0.7,
        visual_weight: float = 0.3
    ):
        self.num_classes = num_classes
        self.text_weight = text_weight
        self.visual_weight = visual_weight
        
        self.text_classifier = None
        self.visual_classifier = None
    
    def fit(
        self,
        text_features: np.ndarray,
        visual_features: np.ndarray,
        labels: np.ndarray
    ):
        """Train the classifier."""
        from sklearn.linear_model import LogisticRegression
        
        # Train text classifier
        self.text_classifier = LogisticRegression(max_iter=1000)
        self.text_classifier.fit(text_features, labels)
        
        # Train visual classifier
        self.visual_classifier = LogisticRegression(max_iter=1000)
        self.visual_classifier.fit(visual_features, labels)
    
    def predict(
        self,
        text_features: np.ndarray,
        visual_features: np.ndarray
    ) -> np.ndarray:
        """Predict class labels."""
        text_proba = self.text_classifier.predict_proba(text_features)
        visual_proba = self.visual_classifier.predict_proba(visual_features)
        
        # Weighted combination
        combined_proba = (
            self.text_weight * text_proba +
            self.visual_weight * visual_proba
        )
        
        return np.argmax(combined_proba, axis=1)
    
    def predict_proba(
        self,
        text_features: np.ndarray,
        visual_features: np.ndarray
    ) -> np.ndarray:
        """Predict class probabilities."""
        text_proba = self.text_classifier.predict_proba(text_features)
        visual_proba = self.visual_classifier.predict_proba(visual_features)
        
        return (
            self.text_weight * text_proba +
            self.visual_weight * visual_proba
        )


def build_multimodal_model_from_config(config: Dict[str, Any]) -> Any:
    """Alias for create_multimodal_model — used by src/__init__.py public API."""
    return create_multimodal_model(config)


# Alias used by src/__init__.py public API
MultimodalDocumentClassifier = MultimodalClassifier if HAS_TORCH else SimpleMultimodalClassifier


def create_multimodal_model(config: Dict[str, Any]) -> Any:
    """Factory function to create multimodal model."""
    if HAS_TORCH and config.get("use_neural", True):
        mm_config = MultimodalConfig(
            text_input_dim=config.get("text_input_dim", 768),
            text_hidden_dim=config.get("text_hidden_dim", 256),
            visual_config=config.get("visual_config", {}),
            fusion_type=config.get("fusion_type", "attention"),
            fusion_dim=config.get("fusion_dim", 512),
            num_classes=config.get("num_classes", 10),
            dropout=config.get("dropout", 0.3),
            use_visual=config.get("use_visual", True)
        )
        return MultimodalClassifier(mm_config)
    else:
        return SimpleMultimodalClassifier(
            num_classes=config.get("num_classes", 10),
            text_weight=config.get("text_weight", 0.7),
            visual_weight=config.get("visual_weight", 0.3)
        )