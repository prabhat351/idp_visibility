#!/usr/bin/env python3
"""
Multimodal Dataset for Smart Document Classifier

Handles loading and preprocessing of text and visual data.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Callable
import json
import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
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

logger = logging.getLogger(__name__)


if HAS_TORCH:
    class MultimodalDocumentDataset(Dataset):
        """PyTorch dataset for multimodal document classification."""
        
        def __init__(
            self,
            data_dir: Path,
            split: str = "train",
            text_transform: Optional[Callable] = None,
            image_transform: Optional[Callable] = None,
            max_text_length: int = 512,
            image_size: Tuple[int, int] = (224, 224),
            use_cached_features: bool = True
        ):
            """
            Initialize dataset.
            
            Args:
                data_dir: Root data directory
                split: Data split (train, val, test)
                text_transform: Optional text transformation function
                image_transform: Optional image transformation function
                max_text_length: Maximum text sequence length
                image_size: Target image size
                use_cached_features: Whether to use pre-computed features
            """
            self.data_dir = Path(data_dir)
            self.split = split
            self.text_transform = text_transform
            self.image_transform = image_transform
            self.max_text_length = max_text_length
            self.image_size = image_size
            self.use_cached_features = use_cached_features
            
            # Load metadata
            self.samples = self._load_metadata()
            
            # Load label mapping
            self.label_map = self._load_label_map()
            self.num_classes = len(self.label_map)
            
            logger.info(f"Loaded {len(self.samples)} samples for {split} split")
        
        def _load_metadata(self) -> List[Dict[str, Any]]:
            """Load dataset metadata."""
            metadata_file = self.data_dir / f"{self.split}_metadata.json"
            
            if metadata_file.exists():
                with open(metadata_file, 'r') as f:
                    return json.load(f)
            
            # Fallback: scan directory structure
            samples = []
            split_dir = self.data_dir / self.split
            
            if not split_dir.exists():
                split_dir = self.data_dir
            
            for category_dir in split_dir.iterdir():
                if not category_dir.is_dir():
                    continue
                
                category = category_dir.name
                
                for doc_file in category_dir.glob("*.pdf"):
                    sample = {
                        "id": doc_file.stem,
                        "category": category,
                        "pdf_path": str(doc_file),
                        "text_path": str(doc_file.with_suffix(".txt")),
                        "image_path": str(doc_file.with_suffix(".png"))
                    }
                    samples.append(sample)
            
            return samples
        
        def _load_label_map(self) -> Dict[str, int]:
            """Load or create label mapping."""
            label_file = self.data_dir / "labels.json"
            
            if label_file.exists():
                with open(label_file, 'r') as f:
                    return json.load(f)
            
            # Create from samples
            categories = sorted(set(s["category"] for s in self.samples))
            return {cat: idx for idx, cat in enumerate(categories)}
        
        def __len__(self) -> int:
            return len(self.samples)
        
        def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
            """Get a sample."""
            sample = self.samples[idx]
            
            # Load text
            text_features = self._load_text(sample)
            
            # Load image
            image = self._load_image(sample)
            
            # Get label
            label = self.label_map[sample["category"]]
            
            return {
                "text_features": torch.tensor(text_features, dtype=torch.float32),
                "image": torch.tensor(image, dtype=torch.float32),
                "label": torch.tensor(label, dtype=torch.long),
                "id": sample["id"]
            }
        
        def _load_text(self, sample: Dict[str, Any]) -> np.ndarray:
            """Load text features."""
            # Try cached features first
            if self.use_cached_features:
                feature_path = Path(sample.get("text_features_path", ""))
                if not feature_path.exists():
                    feature_path = Path(sample["pdf_path"]).with_suffix(".text_features.npy")
                
                if feature_path.exists():
                    return np.load(feature_path)
            
            # Load raw text and apply transform
            text_path = Path(sample.get("text_path", ""))
            if text_path.exists():
                with open(text_path, 'r', encoding='utf-8') as f:
                    text = f.read()
                
                if self.text_transform:
                    return self.text_transform(text)
            
            # Return zeros if nothing available
            return np.zeros(768, dtype=np.float32)  # Default BERT dim
        
        def _load_image(self, sample: Dict[str, Any]) -> np.ndarray:
            """Load and preprocess image."""
            # Try cached features
            if self.use_cached_features:
                feature_path = Path(sample.get("image_features_path", ""))
                if not feature_path.exists():
                    feature_path = Path(sample["pdf_path"]).with_suffix(".image_features.npy")
                
                if feature_path.exists():
                    return np.load(feature_path)
            
            # Load image
            image_path = Path(sample.get("image_path", ""))
            
            if image_path.exists():
                if HAS_CV2:
                    img = cv2.imread(str(image_path))
                    if img is not None:
                        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                        img = cv2.resize(img, self.image_size)
                        img = img.astype(np.float32) / 255.0
                        img = img.transpose(2, 0, 1)  # HWC -> CHW
                        
                        if self.image_transform:
                            img = self.image_transform(img)
                        
                        return img
                elif HAS_PIL:
                    img = Image.open(image_path).convert('RGB')
                    img = img.resize(self.image_size)
                    img = np.array(img, dtype=np.float32) / 255.0
                    img = img.transpose(2, 0, 1)
                    
                    if self.image_transform:
                        img = self.image_transform(img)
                    
                    return img
            
            # Return blank image
            return np.zeros((3, *self.image_size), dtype=np.float32)


class SimpleMultimodalDataset:
    """Simple dataset class without PyTorch dependency."""
    
    def __init__(
        self,
        data_dir: Path,
        split: str = "train"
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.samples = []
        self.labels = []
        self.label_map = {}
        
        self._load_data()
    
    def _load_data(self):
        """Load all data into memory."""
        metadata_file = self.data_dir / f"{self.split}_metadata.json"
        
        if metadata_file.exists():
            with open(metadata_file, 'r') as f:
                samples = json.load(f)
        else:
            samples = self._scan_directory()
        
        # Build label map
        categories = sorted(set(s["category"] for s in samples))
        self.label_map = {cat: idx for idx, cat in enumerate(categories)}
        
        # Load features
        for sample in samples:
            text_feat = self._load_features(sample, "text")
            visual_feat = self._load_features(sample, "visual")
            label = self.label_map[sample["category"]]
            
            self.samples.append({
                "text_features": text_feat,
                "visual_features": visual_feat,
                "id": sample["id"]
            })
            self.labels.append(label)
        
        self.labels = np.array(self.labels)
    
    def _scan_directory(self) -> List[Dict[str, Any]]:
        """Scan directory for samples."""
        samples = []
        split_dir = self.data_dir / self.split
        
        if not split_dir.exists():
            split_dir = self.data_dir
        
        for category_dir in split_dir.iterdir():
            if not category_dir.is_dir():
                continue
            
            for doc_file in category_dir.glob("*.pdf"):
                samples.append({
                    "id": doc_file.stem,
                    "category": category_dir.name,
                    "pdf_path": str(doc_file)
                })
        
        return samples
    
    def _load_features(self, sample: Dict, feature_type: str) -> np.ndarray:
        """Load pre-computed features."""
        pdf_path = Path(sample["pdf_path"])
        
        if feature_type == "text":
            feat_path = pdf_path.with_suffix(".text_features.npy")
            default_dim = 768
        else:
            feat_path = pdf_path.with_suffix(".visual_features.npy")
            default_dim = 256
        
        if feat_path.exists():
            return np.load(feat_path)
        
        return np.zeros(default_dim, dtype=np.float32)
    
    def get_text_features(self) -> np.ndarray:
        """Get all text features."""
        return np.array([s["text_features"] for s in self.samples])
    
    def get_visual_features(self) -> np.ndarray:
        """Get all visual features."""
        return np.array([s["visual_features"] for s in self.samples])
    
    def __len__(self) -> int:
        return len(self.samples)


# ---------------------------------------------------------------------------
# Module-level helpers — importable regardless of PyTorch availability
# ---------------------------------------------------------------------------

def collate_multimodal(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Custom collate function for multimodal batches."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for collate_multimodal")
    import torch
    return {
        "text_features": torch.stack([b["text_features"] for b in batch]),
        "image": torch.stack([b["image"] for b in batch]),
        "label": torch.stack([b["label"] for b in batch]),
        "ids": [b["id"] for b in batch],
    }


def create_dataloader(
    dataset,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
):
    """Create a DataLoader for the dataset."""
    if not HAS_TORCH:
        raise ImportError("PyTorch is required for create_dataloader")
    from torch.utils.data import DataLoader
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_multimodal,
    )


# Provide a module-level alias so the import in multimodal_trainer.py:
#   from .multimodal_dataset import MultimodalDocumentDataset, create_dataloader
# works even when PyTorch is unavailable.
if not HAS_TORCH:
    MultimodalDocumentDataset = SimpleMultimodalDataset