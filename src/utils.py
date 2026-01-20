"""
Utilities Module - Helper functions and utilities.
"""

import os
import random
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union, Any

import numpy as np
import torch

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.info(f"Random seed set to {seed}")


def get_device() -> torch.device:
    """Get the best available device."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def validate_folder_structure(data_dir: Union[str, Path]) -> Dict[str, Any]:
    """Validate training data folder structure."""
    data_dir = Path(data_dir)
    
    result: Dict[str, Any] = {
        'valid': False,
        'error': None,
        'categories': {},
        'total_pdfs': 0
    }
    
    if not data_dir.exists():
        result['error'] = f"Directory not found: {data_dir}"
        return result
    
    if not data_dir.is_dir():
        result['error'] = f"Not a directory: {data_dir}"
        return result
    
    # Get subdirectories
    subdirs = [d for d in data_dir.iterdir() if d.is_dir() and not d.name.startswith('.')]
    
    if not subdirs:
        result['error'] = "No category subdirectories found"
        return result
    
    total_pdfs = 0
    
    for subdir in subdirs:
        pdf_count = len(list(subdir.glob("*.pdf"))) + len(list(subdir.glob("*.PDF")))
        result['categories'][subdir.name] = {
            'path': str(subdir),
            'pdf_count': pdf_count
        }
        total_pdfs += pdf_count
    
    result['total_pdfs'] = total_pdfs
    
    if total_pdfs == 0:
        result['error'] = "No PDF files found in any category"
        return result
    
    result['valid'] = True
    return result


def get_memory_usage() -> Dict[str, float]:
    """Get current memory usage."""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        mem_info = process.memory_info()
        
        return {
            'rss_gb': mem_info.rss / (1024 ** 3),
            'system_percent': psutil.virtual_memory().percent
        }
    except ImportError:
        return {'rss_gb': 0, 'system_percent': 0}


def log_memory_usage() -> None:
    """Log current memory usage."""
    mem = get_memory_usage()
    logger.info(f"Memory Usage: Process RSS={mem['rss_gb']:.2f}GB, System={mem['system_percent']:.1f}% used")
