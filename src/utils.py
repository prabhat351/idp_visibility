# """
# Utilities Module - Helper functions and utilities.
# """

# import os
# import random
# import logging
# from pathlib import Path
# from typing import Dict, List, Optional, Union, Any

# import numpy as np
# import torch

# logger = logging.getLogger(__name__)


# def set_seed(seed: int = 42) -> None:
#     """Set random seed for reproducibility."""
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed_all(seed)
#     logger.info(f"Random seed set to {seed}")


# def get_device() -> torch.device:
#     """Get the best available device."""
#     if torch.cuda.is_available():
#         return torch.device('cuda')
#     return torch.device('cpu')


# def validate_folder_structure(data_dir: Union[str, Path]) -> Dict[str, Any]:
#     """Validate training data folder structure."""
#     data_dir = Path(data_dir)
    
#     result: Dict[str, Any] = {
#         'valid': False,
#         'error': None,
#         'categories': {},
#         'total_pdfs': 0
#     }
    
#     if not data_dir.exists():
#         result['error'] = f"Directory not found: {data_dir}"
#         return result
    
#     if not data_dir.is_dir():
#         result['error'] = f"Not a directory: {data_dir}"
#         return result
    
#     # Get subdirectories
#     subdirs = [d for d in data_dir.iterdir() if d.is_dir() and not d.name.startswith('.')]
    
#     if not subdirs:
#         result['error'] = "No category subdirectories found"
#         return result
    
#     total_pdfs = 0
    
#     for subdir in subdirs:
#         pdf_count = len(list(subdir.glob("*.pdf"))) + len(list(subdir.glob("*.PDF")))
#         result['categories'][subdir.name] = {
#             'path': str(subdir),
#             'pdf_count': pdf_count
#         }
#         total_pdfs += pdf_count
    
#     result['total_pdfs'] = total_pdfs
    
#     if total_pdfs == 0:
#         result['error'] = "No PDF files found in any category"
#         return result
    
#     result['valid'] = True
#     return result


# def get_memory_usage() -> Dict[str, float]:
#     """Get current memory usage."""
#     try:
#         import psutil
#         process = psutil.Process(os.getpid())
#         mem_info = process.memory_info()
        
#         return {
#             'rss_gb': mem_info.rss / (1024 ** 3),
#             'system_percent': psutil.virtual_memory().percent
#         }
#     except ImportError:
#         return {'rss_gb': 0, 'system_percent': 0}


# def log_memory_usage() -> None:
#     """Log current memory usage."""
#     mem = get_memory_usage()
#     logger.info(f"Memory Usage: Process RSS={mem['rss_gb']:.2f}GB, System={mem['system_percent']:.1f}% used")
# src/utils.py - UPDATED (Extended utilities)

"""
Utilities Module - Helper functions and utilities.
"""

import os
import random
import logging
import time
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Union, Any, Iterator
from contextlib import contextmanager
from datetime import datetime

import numpy as np
import torch

logger = logging.getLogger(__name__)


# =============================================================================
# REPRODUCIBILITY
# =============================================================================
def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed value
        deterministic: If True, use deterministic algorithms (slower but reproducible)
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    
    logger.info(f"Random seed set to {seed} (deterministic={deterministic})")


# =============================================================================
# DEVICE MANAGEMENT
# =============================================================================
def get_device(device: str = 'auto', gpu_id: int = 0) -> torch.device:
    """
    Get the best available device.
    
    Args:
        device: 'auto', 'cpu', 'cuda', or 'cuda:N'
        gpu_id: GPU index if device='auto' and multiple GPUs available
        
    Returns:
        torch.device object
    """
    if device == 'auto':
        if torch.cuda.is_available():
            device_str = f'cuda:{gpu_id}'
            try:
                gpu_name = torch.cuda.get_device_name(gpu_id)
                gpu_memory = torch.cuda.get_device_properties(gpu_id).total_memory / 1e9
                logger.info(f"Using GPU: {gpu_name} ({gpu_memory:.1f}GB)")
            except Exception:
                logger.info(f"Using CUDA device {gpu_id}")
            return torch.device(device_str)
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            logger.info("Using Apple MPS")
            return torch.device('mps')
        else:
            logger.info("Using CPU")
            return torch.device('cpu')
    
    return torch.device(device)


def get_available_gpus() -> List[Dict[str, Any]]:
    """List all available GPUs with their properties."""
    gpus = []
    
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            gpus.append({
                'id': i,
                'name': props.name,
                'memory_gb': props.total_memory / 1e9,
                'compute_capability': f"{props.major}.{props.minor}",
            })
    
    return gpus


# =============================================================================
# DATA VALIDATION
# =============================================================================
def validate_folder_structure(data_dir: Union[str, Path]) -> Dict[str, Any]:
    """
    Validate training data folder structure.
    
    Args:
        data_dir: Path to data directory
        
    Returns:
        Validation result dictionary
    """
    data_dir = Path(data_dir)
    
    result: Dict[str, Any] = {
        'valid': False,
        'error': None,
        'categories': {},
        'total_pdfs': 0,
        'class_balance': {}
    }
    
    if not data_dir.exists():
        result['error'] = f"Directory not found: {data_dir}"
        return result
    
    if not data_dir.is_dir():
        result['error'] = f"Not a directory: {data_dir}"
        return result
    
    # Get subdirectories (categories)
    subdirs = [d for d in data_dir.iterdir() if d.is_dir() and not d.name.startswith('.')]
    
    if not subdirs:
        result['error'] = "No category subdirectories found"
        return result
    
    total_pdfs = 0
    pdf_counts = []
    
    for subdir in subdirs:
        pdf_files = list(subdir.glob("*.[pP][dD][fF]"))
        pdf_count = len(pdf_files)
        result['categories'][subdir.name] = {
            'path': str(subdir),
            'pdf_count': pdf_count
        }
        total_pdfs += pdf_count
        pdf_counts.append(pdf_count)
    
    result['total_pdfs'] = total_pdfs
    
    if total_pdfs == 0:
        result['error'] = "No PDF files found in any category"
        return result
    
    # Check class balance
    if pdf_counts:
        min_count = min(pdf_counts)
        max_count = max(pdf_counts)
        imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
        
        result['class_balance'] = {
            'min_samples': min_count,
            'max_samples': max_count,
            'imbalance_ratio': imbalance_ratio,
            'is_balanced': imbalance_ratio <= 3.0
        }
        
        if imbalance_ratio > 3.0:
            logger.warning(f"Class imbalance detected: {imbalance_ratio:.1f}x ratio")
    
    result['valid'] = True
    return result


def validate_pdf_file(pdf_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Validate a single PDF file.
    
    Args:
        pdf_path: Path to PDF file
        
    Returns:
        Validation result dictionary
    """
    pdf_path = Path(pdf_path)
    
    result = {
        'valid': False,
        'error': None,
        'size_mb': 0,
        'is_pdf': False
    }
    
    if not pdf_path.exists():
        result['error'] = 'File not found'
        return result
    
    result['size_mb'] = pdf_path.stat().st_size / (1024 * 1024)
    
    # Check magic bytes
    try:
        with open(pdf_path, 'rb') as f:
            header = f.read(8)
            result['is_pdf'] = header.startswith(b'%PDF')
    except Exception as e:
        result['error'] = f'Cannot read file: {e}'
        return result
    
    if not result['is_pdf']:
        result['error'] = 'Not a valid PDF file (invalid magic bytes)'
        return result
    
    result['valid'] = True
    return result


# =============================================================================
# MEMORY MONITORING
# =============================================================================
def get_memory_usage() -> Dict[str, float]:
    """Get current memory usage."""
    try:
        import psutil
        process = psutil.Process(os.getpid())
        mem_info = process.memory_info()
        
        return {
            'rss_gb': mem_info.rss / (1024 ** 3),
            'vms_gb': mem_info.vms / (1024 ** 3),
            'system_percent': psutil.virtual_memory().percent,
            'system_available_gb': psutil.virtual_memory().available / (1024 ** 3)
        }
    except ImportError:
        return {'rss_gb': 0, 'vms_gb': 0, 'system_percent': 0, 'system_available_gb': 0}


def log_memory_usage() -> None:
    """Log current memory usage."""
    mem = get_memory_usage()
    logger.info(f"Memory Usage: Process RSS={mem['rss_gb']:.2f}GB, "
                f"System={mem['system_percent']:.1f}% used, "
                f"Available={mem['system_available_gb']:.1f}GB")


def get_gpu_memory_usage() -> Dict[str, float]:
    """Get GPU memory usage."""
    if not torch.cuda.is_available():
        return {}
    
    return {
        'allocated_gb': torch.cuda.memory_allocated() / 1e9,
        'reserved_gb': torch.cuda.memory_reserved() / 1e9,
        'max_allocated_gb': torch.cuda.max_memory_allocated() / 1e9,
    }


def clear_gpu_memory() -> None:
    """Clear GPU memory cache."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        logger.info("GPU memory cache cleared")


# =============================================================================
# TIMING UTILITIES
# =============================================================================
@contextmanager
def timer(name: str = "Operation"):
    """
    Context manager for timing code blocks.
    
    Usage:
        with timer("Data loading"):
            load_data()
    """
    start = time.perf_counter()
    yield
    elapsed = time.perf_counter() - start
    logger.info(f"{name} completed in {format_time(elapsed)}")


class Timer:
    """Reusable timer for tracking multiple operations."""
    
    def __init__(self):
        self.times: Dict[str, List[float]] = {}
        self._start_time = 0
        self._current_name = ""
    
    def start(self, name: str) -> None:
        self._start_time = time.perf_counter()
        self._current_name = name
    
    def stop(self) -> float:
        elapsed = time.perf_counter() - self._start_time
        if self._current_name not in self.times:
            self.times[self._current_name] = []
        self.times[self._current_name].append(elapsed)
        return elapsed
    
    def summary(self) -> Dict[str, Dict[str, float]]:
        return {
            name: {
                'total': sum(times),
                'mean': np.mean(times),
                'count': len(times)
            }
            for name, times in self.times.items()
        }


def format_time(seconds: float) -> str:
    """Format seconds into human-readable string."""
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"


def format_number(n: int) -> str:
    """Format large numbers with commas."""
    return f"{n:,}"


# =============================================================================
# CONFIG UTILITIES
# =============================================================================
def load_config(path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load configuration from YAML or JSON file.
    
    Args:
        path: Path to config file
        
    Returns:
        Configuration dictionary
    """
    path = Path(path)
    
    if not path.exists():
        logger.warning(f"Config file not found: {path}, using defaults")
        return {}
    
    if path.suffix in ['.yaml', '.yml']:
        import yaml
        with open(path, 'r') as f:
            return yaml.safe_load(f) or {}
    
    elif path.suffix == '.json':
        import json
        with open(path, 'r') as f:
            return json.load(f)
    
    else:
        raise ValueError(f"Unsupported config format: {path.suffix}")


def save_config(config: Dict[str, Any], path: Union[str, Path]) -> None:
    """
    Save configuration to YAML or JSON file.
    
    Args:
        config: Configuration dictionary
        path: Path to save config
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    if path.suffix in ['.yaml', '.yml']:
        import yaml
        with open(path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
    
    elif path.suffix == '.json':
        import json
        with open(path, 'w') as f:
            json.dump(config, f, indent=2)
    
    logger.info(f"Config saved to {path}")


# =============================================================================
# FILE UTILITIES
# =============================================================================
def ensure_dir(path: Union[str, Path]) -> Path:
    """Create directory if it doesn't exist."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_file_hash(file_path: Union[str, Path], algorithm: str = 'md5') -> str:
    """
    Get hash of a file for caching/verification.
    
    Args:
        file_path: Path to file
        algorithm: Hash algorithm ('md5', 'sha256', etc.)
        
    Returns:
        Hash string
    """
    hasher = hashlib.new(algorithm)
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_file_size_mb(file_path: Union[str, Path]) -> float:
    """Get file size in megabytes."""
    return Path(file_path).stat().st_size / (1024 * 1024)


# =============================================================================
# ENVIRONMENT UTILITIES
# =============================================================================
def get_env(key: str, default: Any = None, required: bool = False) -> Any:
    """
    Get environment variable with type conversion.
    
    Args:
        key: Environment variable name
        default: Default value if not set
        required: If True, raise error if not set
        
    Returns:
        Environment variable value
    """
    value = os.environ.get(key)
    
    if value is None:
        if required:
            raise EnvironmentError(f"Required environment variable not set: {key}")
        return default
    
    # Try to convert to appropriate type based on default
    if isinstance(default, bool):
        return value.lower() in ('true', '1', 'yes', 'on')
    elif isinstance(default, int):
        return int(value)
    elif isinstance(default, float):
        return float(value)
    
    return value


# =============================================================================
# MODEL UTILITIES
# =============================================================================
def model_summary(model: torch.nn.Module, input_size: tuple = None) -> str:
    """
    Generate a summary of model architecture.
    
    Args:
        model: PyTorch model
        input_size: Optional input size tuple
        
    Returns:
        Summary string
    """
    lines = []
    lines.append("=" * 70)
    lines.append(f"Model: {model.__class__.__name__}")
    lines.append("=" * 70)
    
    total_params = 0
    trainable_params = 0
    
    for name, param in model.named_parameters():
        param_count = param.numel()
        total_params += param_count
        if param.requires_grad:
            trainable_params += param_count
    
    lines.append(f"Total parameters: {format_number(total_params)}")
    lines.append(f"Trainable parameters: {format_number(trainable_params)}")
    lines.append(f"Non-trainable parameters: {format_number(total_params - trainable_params)}")
    lines.append("=" * 70)
    
    return "\n".join(lines)


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """Count model parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        'total': total,
        'trainable': trainable,
        'non_trainable': total - trainable
    }


# =============================================================================
# LOGGING SETUP
# =============================================================================
def setup_logging(log_dir: Union[str, Path] = "logs/",
                  log_level: int = logging.INFO,
                  log_to_file: bool = True,
                  log_to_console: bool = True) -> None:
    """
    Setup logging configuration.
    
    Args:
        log_dir: Directory for log files
        log_level: Logging level
        log_to_file: Whether to log to file
        log_to_console: Whether to log to console
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)
    
    # Remove existing handlers
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    
    if log_to_file:
        log_file = log_dir / f"app_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)
    
    if log_to_console:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(log_level)
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)