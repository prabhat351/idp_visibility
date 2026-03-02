# """
# Smart Document Classifier - Source Package
# """

# from .pdf_processor import PDFProcessor
# from .text_preprocessor import TextPreprocessor, TextAugmenter
# from .embeddings import SequenceEmbedding
# from .dataset import DocumentDataset, DatasetLoader
# from .model import CNNRNNClassifier, build_model_from_config
# from .trainer import DocumentClassifierTrainer
# from .classifier import DocumentClassifier
# from .utils import set_seed, get_device, validate_folder_structure

# __all__ = [
#     'PDFProcessor',
#     'TextPreprocessor',
#     'TextAugmenter',
#     'SequenceEmbedding',
#     'DocumentDataset',
#     'DatasetLoader',
#     'CNNRNNClassifier',
#     'build_model_from_config',
#     'DocumentClassifierTrainer',
#     'DocumentClassifier',
#     'set_seed',
#     'get_device',
#     'validate_folder_structure',
# ]
# src/__init__.py

# src/__init__.py - UPDATED

"""
Smart Document Classifier - Source Package

A CNN-RNN hybrid model for document classification with optional
multimodal (text + visual) support and Out-of-Domain detection.

Components:
    - DocumentClassifier: Production inference with OOD detection
    - MultimodalClassifier: Inference with text + visual features
    - DocumentClassifierTrainer: Text-only training pipeline
    - MultimodalTrainer: Multimodal training pipeline
    - DatasetLoader: PDF extraction and preprocessing
    - CNNRNNClassifier: Neural network architecture

Quick Start (Text-only):
    >>> from src import DocumentClassifier
    >>> classifier = DocumentClassifier(model_path="models/")
    >>> result = classifier.classify("contract.pdf")

Quick Start (Multimodal):
    >>> from src import MultimodalClassifier
    >>> classifier = MultimodalClassifier(model_path="models/")
    >>> result = classifier.classify("contract.pdf")

Author: AgreeYa Solutions
"""

__version__ = "2.0.0"
__author__ = "AgreeYa Solutions"

# =============================================================================
# Core Processing Components
# =============================================================================
from .pdf_processor import PDFProcessor
from .text_preprocessor import TextPreprocessor, TextAugmenter
from .embeddings import SequenceEmbedding

# =============================================================================
# Dataset Components
# =============================================================================
from .dataset import DocumentDataset, DatasetLoader

# =============================================================================
# Model Components (Text-only)
# =============================================================================
from .model import CNNRNNClassifier, build_model_from_config

# =============================================================================
# Training Components (Text-only)
# =============================================================================
from .trainer import DocumentClassifierTrainer

# =============================================================================
# Inference Components (Text-only)
# =============================================================================
from .classifier import DocumentClassifier

# =============================================================================
# Utilities
# =============================================================================
from .utils import (
    set_seed, 
    get_device, 
    validate_folder_structure,
    log_memory_usage,
    get_memory_usage,
    timer,
    load_config,
    format_time,
)

# =============================================================================
# Multimodal Components (NEW) - Lazy imports to avoid dependency issues
# =============================================================================
def _get_multimodal_components():
    """Lazy load multimodal components."""
    from .visual_processor import VisualProcessor, VisualFeatures
    from .visual_encoder import VisualDocumentEncoder, LightweightCNN
    from .multimodal_model import MultimodalDocumentClassifier, build_multimodal_model_from_config
    from .multimodal_dataset import MultimodalDatasetLoader, MultimodalDocumentDataset
    from .multimodal_trainer import MultimodalTrainer
    from .multimodal_classifier import MultimodalClassifier
    return {
        'VisualProcessor': VisualProcessor,
        'VisualFeatures': VisualFeatures,
        'VisualDocumentEncoder': VisualDocumentEncoder,
        'LightweightCNN': LightweightCNN,
        'MultimodalDocumentClassifier': MultimodalDocumentClassifier,
        'build_multimodal_model_from_config': build_multimodal_model_from_config,
        'MultimodalDatasetLoader': MultimodalDatasetLoader,
        'MultimodalDocumentDataset': MultimodalDocumentDataset,
        'MultimodalTrainer': MultimodalTrainer,
        'MultimodalClassifier': MultimodalClassifier,
    }

# Lazy attribute access for multimodal components
def __getattr__(name):
    multimodal_names = [
        'VisualProcessor', 'VisualFeatures', 'VisualDocumentEncoder',
        'LightweightCNN', 'MultimodalDocumentClassifier', 
        'build_multimodal_model_from_config', 'MultimodalDatasetLoader',
        'MultimodalDocumentDataset', 'MultimodalTrainer', 'MultimodalClassifier'
    ]
    if name in multimodal_names:
        components = _get_multimodal_components()
        return components[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

# =============================================================================
# Visualization (NEW)
# =============================================================================
try:
    from .visualization import TrainingVisualizer
except ImportError:
    TrainingVisualizer = None

# =============================================================================
# Public API
# =============================================================================
__all__ = [
    # Metadata
    "__version__",
    "__author__",
    # Processing
    "PDFProcessor",
    "TextPreprocessor",
    "TextAugmenter",
    # Embeddings
    "SequenceEmbedding",
    # Data
    "DocumentDataset",
    "DatasetLoader",
    # Model
    "CNNRNNClassifier",
    "build_model_from_config",
    # Training & Inference (Text-only)
    "DocumentClassifierTrainer",
    "DocumentClassifier",
    # Utilities
    "set_seed",
    "get_device",
    "validate_folder_structure",
    "log_memory_usage",
    "get_memory_usage",
    "timer",
    "load_config",
    "format_time",
    # Visualization
    "TrainingVisualizer",
    # Multimodal (lazy loaded)
    "VisualProcessor",
    "VisualFeatures", 
    "VisualDocumentEncoder",
    "LightweightCNN",
    "MultimodalDocumentClassifier",
    "build_multimodal_model_from_config",
    "MultimodalDatasetLoader",
    "MultimodalDocumentDataset",
    "MultimodalTrainer",
    "MultimodalClassifier",
]


# =============================================================================
# Convenience Functions
# =============================================================================
def classify_document(pdf_path: str, 
                      model_path: str = "models/",
                      config_path: str = "config.yaml",
                      multimodal: bool = False) -> dict:
    """
    Classify a single document (convenience function).
    
    Args:
        pdf_path: Path to PDF file
        model_path: Path to trained model directory
        config_path: Path to config file
        multimodal: If True, use multimodal classifier
        
    Returns:
        Classification result dictionary
    """
    if multimodal:
        from .multimodal_classifier import MultimodalClassifier
        classifier = MultimodalClassifier(
            model_path=model_path,
            config_path=config_path
        )
    else:
        classifier = DocumentClassifier(
            model_path=model_path,
            config_path=config_path
        )
    return classifier.classify(pdf_path)


def classify_folder(input_dir: str,
                    output_dir: str = None,
                    model_path: str = "models/",
                    config_path: str = "config.yaml",
                    multimodal: bool = False) -> dict:
    """
    Classify all PDFs in a folder (convenience function).
    
    Args:
        input_dir: Directory containing PDF files
        output_dir: Optional output directory for organized results
        model_path: Path to trained model directory
        config_path: Path to config file
        multimodal: If True, use multimodal classifier
        
    Returns:
        Summary dictionary with classification statistics
    """
    if multimodal:
        from .multimodal_classifier import MultimodalClassifier
        classifier = MultimodalClassifier(
            model_path=model_path,
            config_path=config_path
        )
    else:
        classifier = DocumentClassifier(
            model_path=model_path,
            config_path=config_path
        )
    
    return classifier.classify_folder(
        input_dir=input_dir,
        output_dir=output_dir,
        copy_files=output_dir is not None
    )