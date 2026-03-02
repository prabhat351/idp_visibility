"""
Visual Feature Extractor - wraps VisualProcessor for use in multimodal inference.
"""

import logging
from pathlib import Path
from typing import List, Union

import numpy as np

from .visual_processor import VisualProcessor, VisualFeatures

logger = logging.getLogger(__name__)


class VisualFeatureExtractor:
    """Extracts visual features from PDF documents for multimodal classification."""

    def __init__(self, config: dict = None):
        self.config = config or {}
        self.processor = VisualProcessor(self.config)

    def pdf_to_images(self, pdf_path: Union[str, Path]) -> List[np.ndarray]:
        """Render PDF pages to numpy RGB arrays."""
        return self.processor.render_pages(pdf_path)

    def extract_features(self, pdf_path: Union[str, Path]) -> np.ndarray:
        """
        Extract a fixed-size visual feature vector from a PDF.

        Returns:
            np.ndarray of shape (50,) — layout + texture features.
        """
        visual = self.processor.extract_all_features(pdf_path)
        return visual.layout_features

    def extract_all(self, pdf_path: Union[str, Path]) -> VisualFeatures:
        """Extract all visual features (images + feature vector + metadata)."""
        return self.processor.extract_all_features(pdf_path)

    def preprocess_images_for_cnn(
        self,
        images: List[np.ndarray],
        target_size: tuple = (224, 224),
    ) -> np.ndarray:
        """
        Preprocess page images for CNN input.

        Returns:
            np.ndarray of shape (N, H, W, 3), float32, ImageNet-normalised.
        """
        return self.processor.preprocess_for_cnn(images, target_size)
