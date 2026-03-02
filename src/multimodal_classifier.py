#!/usr/bin/env python3
"""
Multimodal Classifier Inference for Smart Document Classifier

Handles inference for multimodal document classification.
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass
import json
import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

from .multimodal_model import create_multimodal_model
from .visual_features import VisualFeatureExtractor
from .text_extractor import TextExtractor

logger = logging.getLogger(__name__)


@dataclass
class ClassificationResult:
    """Result of document classification."""
    file_path: str
    predicted_category: str
    confidence: float
    all_probabilities: Dict[str, float]
    text_contribution: float
    visual_contribution: float
    processing_time: float
    error: Optional[str] = None


class MultimodalDocumentClassifier:
    """Production-ready multimodal document classifier."""

    def __init__(
        self,
        model_path: Union[str, Path],
        config_path: Optional[Union[str, Path]] = None,
        device: str = "auto",
        confidence_threshold: float = 0.5,
    ):
        """
        Initialize classifier.

        Args:
            model_path: Path to model checkpoint file
            config_path: Optional path to config JSON (falls back to config.yaml)
            device: 'auto', 'cuda', or 'cpu'
            confidence_threshold: Minimum confidence; below this → 'uncertain'
        """
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold

        # Determine device
        if device == "auto":
            self.device = "cuda" if HAS_TORCH and torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        # Load configuration
        self.config = self._load_config(config_path)

        # Load model
        self.model = self._load_model()

        # Load label mapping
        self.label_map = self._load_label_map()
        self.idx_to_label = {v: k for k, v in self.label_map.items()}

        # Initialise feature extractors — pass shared config so paths/settings propagate
        self.text_extractor = TextExtractor(config=self.config)
        self.visual_extractor = VisualFeatureExtractor(config=self.config)

        logger.info(f"Initialised multimodal classifier on {self.device}")
        logger.info(f"Categories ({len(self.label_map)}): {list(self.label_map.keys())}")

    # ------------------------------------------------------------------
    # Config / model loading
    # ------------------------------------------------------------------

    def _load_config(self, config_path: Optional[Union[str, Path]]) -> Dict[str, Any]:
        """Load model configuration from JSON, config.yaml, or use defaults."""
        # 1. Explicit JSON config next to the checkpoint
        if config_path:
            config_file = Path(config_path)
            if config_file.exists() and config_file.suffix == ".json":
                with open(config_file, "r") as f:
                    return json.load(f)

        # 2. config.json in the same directory as the checkpoint
        model_config = self.model_path.parent / "config.json"
        if model_config.exists():
            with open(model_config, "r") as f:
                return json.load(f)

        # 3. config.yaml in the same directory as the checkpoint (or project root)
        for yaml_candidate in [
            self.model_path.parent / "config.yaml",
            Path("config.yaml"),
        ]:
            if yaml_candidate.exists():
                try:
                    import yaml
                    with open(yaml_candidate, "r") as f:
                        return yaml.safe_load(f) or {}
                except Exception:
                    pass

        # 4. Built-in defaults
        return {
            "text_input_dim": 768,
            "text_hidden_dim": 256,
            "visual_config": {
                "backbone": "resnet18",
                "pretrained": True,
                "output_dim": 256,
            },
            "fusion_type": "attention",
            "fusion_dim": 512,
            "num_classes": 10,
            "use_visual": True,
        }

    def _load_model(self) -> Any:
        """Load model weights."""
        if HAS_TORCH:
            model = create_multimodal_model(self.config)

            if self.model_path.exists():
                checkpoint = torch.load(
                    self.model_path, map_location=self.device, weights_only=True
                )
                state_dict = (
                    checkpoint["model_state_dict"]
                    if "model_state_dict" in checkpoint
                    else checkpoint
                )
                model.load_state_dict(state_dict)
                logger.info(f"Loaded model weights from {self.model_path}")
            else:
                logger.warning(
                    f"Checkpoint not found at {self.model_path}; using random weights"
                )

            model.to(self.device)
            model.eval()
            return model

        else:
            import pickle
            with open(self.model_path, "rb") as f:
                return pickle.load(f)

    def _load_label_map(self) -> Dict[str, int]:
        """Load label→index mapping from labels.json next to the checkpoint."""
        label_file = self.model_path.parent / "labels.json"
        if label_file.exists():
            with open(label_file, "r") as f:
                return json.load(f)

        # Fall back to numbered placeholders
        return {
            f"category_{i}": i
            for i in range(self.config.get("num_classes", 10))
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify(
        self,
        file_path: Union[str, Path],
    ) -> ClassificationResult:
        """Classify a single PDF document."""
        start = time.time()
        file_path = Path(file_path)

        try:
            text = self.text_extractor.extract_text(file_path)
            text_features = self._encode_text(text)

            images = self.visual_extractor.pdf_to_images(file_path)
            visual_features = self._encode_images(images)

            probabilities, contributions = self._predict(text_features, visual_features)

            predicted_idx = int(np.argmax(probabilities))
            confidence = float(probabilities[predicted_idx])
            predicted_category = self.idx_to_label[predicted_idx]

            if confidence < self.confidence_threshold:
                predicted_category = "uncertain"

            return ClassificationResult(
                file_path=str(file_path),
                predicted_category=predicted_category,
                confidence=confidence,
                all_probabilities={
                    self.idx_to_label[i]: float(p)
                    for i, p in enumerate(probabilities)
                },
                text_contribution=contributions["text"],
                visual_contribution=contributions["visual"],
                processing_time=time.time() - start,
            )

        except Exception as e:
            logger.error(f"Error classifying {file_path}: {e}")
            return ClassificationResult(
                file_path=str(file_path),
                predicted_category="error",
                confidence=0.0,
                all_probabilities={},
                text_contribution=0.0,
                visual_contribution=0.0,
                processing_time=time.time() - start,
                error=str(e),
            )

    def classify_batch(
        self,
        file_paths: List[Union[str, Path]],
        show_progress: bool = True,
    ) -> List[ClassificationResult]:
        """Classify multiple documents."""
        results = []

        try:
            from tqdm import tqdm
            iterator = tqdm(file_paths, desc="Classifying") if show_progress else file_paths
        except ImportError:
            iterator = file_paths

        for fp in iterator:
            results.append(self.classify(fp))

        return results

    def explain(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """Return a human-readable explanation dict for a classification."""
        result = self.classify(file_path)
        return {
            "prediction": result.predicted_category,
            "confidence": result.confidence,
            "modality_contributions": {
                "text": result.text_contribution,
                "visual": result.visual_contribution,
            },
            "top_categories": sorted(
                result.all_probabilities.items(),
                key=lambda x: x[1],
                reverse=True,
            )[:5],
        }

    # ------------------------------------------------------------------
    # Internal encoding helpers
    # ------------------------------------------------------------------

    def _encode_text(self, text: str) -> np.ndarray:
        """
        Encode raw text to a 768-dim float32 vector.

        Tries sentence-transformers first; falls back to a zero-padded
        TF-IDF vector so inference never crashes even if the optional
        library is missing.
        """
        target_dim = self.config.get("text_input_dim", 768)

        # Option 1: sentence-transformers (best quality)
        try:
            from sentence_transformers import SentenceTransformer
            encoder = SentenceTransformer("all-MiniLM-L6-v2")
            vec = encoder.encode([text])[0]
            return vec.astype(np.float32)
        except ImportError:
            pass

        # Option 2: simple character/word statistics fallback
        # Produces a deterministic, non-trivial vector without needing
        # a fitted vocabulary so it works on a single document.
        if not text:
            return np.zeros(target_dim, dtype=np.float32)

        words = text.lower().split()
        n = max(len(words), 1)
        feat = np.zeros(target_dim, dtype=np.float32)

        # Hash each word into the feature space (hashing trick)
        for w in words:
            idx = hash(w) % target_dim
            feat[idx] += 1.0 / n  # normalise by doc length

        return feat

    def _encode_images(self, images: List[np.ndarray]) -> np.ndarray:
        """Preprocess the first page image for the visual encoder."""
        if not images:
            return np.zeros((3, 224, 224), dtype=np.float32)

        img = images[0]

        if HAS_CV2:
            img = cv2.resize(img, (224, 224))
        elif HAS_PIL:
            pil_img = Image.fromarray(img)
            pil_img = pil_img.resize((224, 224))
            img = np.array(pil_img)
        else:
            return np.zeros((3, 224, 224), dtype=np.float32)

        img = img.astype(np.float32) / 255.0

        # ImageNet normalisation
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        img = (img - mean) / std
        img = img.transpose(2, 0, 1)  # HWC → CHW

        return img

    def _compute_contributions(
        self,
        text_embedding: "torch.Tensor",
        visual_embedding: Optional["torch.Tensor"],
    ) -> Dict[str, float]:
        """
        Compute relative text / visual contribution from embedding norms.

        Uses L2 norm of each modality's embedding as a proxy for how much
        that branch is "activated" for this particular document.
        """
        if visual_embedding is None:
            return {"text": 1.0, "visual": 0.0}

        t_norm = float(text_embedding.norm().item())
        v_norm = float(visual_embedding.norm().item())
        total = t_norm + v_norm + 1e-9

        return {"text": round(t_norm / total, 4), "visual": round(v_norm / total, 4)}

    def _predict(
        self,
        text_features: np.ndarray,
        visual_features: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Run forward pass and return (probabilities, contributions)."""
        if HAS_TORCH and isinstance(self.model, torch.nn.Module):
            with torch.no_grad():
                text_tensor = (
                    torch.tensor(text_features, dtype=torch.float32)
                    .unsqueeze(0)
                    .to(self.device)
                )
                visual_tensor = (
                    torch.tensor(visual_features, dtype=torch.float32)
                    .unsqueeze(0)
                    .to(self.device)
                )

                outputs = self.model(
                    text_tensor, visual_tensor, return_embeddings=True
                )
                logits = outputs["logits"]
                probabilities = torch.softmax(logits, dim=-1).cpu().numpy()[0]

                # Compute contributions from embedding norms
                contributions = self._compute_contributions(
                    outputs.get("text_embedding", text_tensor),
                    outputs.get("visual_embedding"),
                )

        else:
            # Simple sklearn fallback
            combined = np.concatenate(
                [text_features.flatten(), visual_features.flatten()]
            ).reshape(1, -1)
            probabilities = self.model.predict_proba(combined)[0]

            # Estimate contributions from feature vector halves
            t_norm = float(np.linalg.norm(text_features))
            v_norm = float(np.linalg.norm(visual_features))
            total = t_norm + v_norm + 1e-9
            contributions = {
                "text": round(t_norm / total, 4),
                "visual": round(v_norm / total, 4),
            }

        return probabilities, contributions
