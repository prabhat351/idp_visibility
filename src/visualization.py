#!/usr/bin/env python3
"""
Visualization Utilities for Smart Document Classifier

Provides visualization tools for training metrics and results.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import json
import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

logger = logging.getLogger(__name__)


def plot_training_history(
    history: Dict[str, List[float]],
    output_path: Optional[Path] = None,
    title: str = "Training History"
) -> Optional[Any]:
    """Plot training history curves."""
    if not HAS_MATPLOTLIB:
        logger.warning("matplotlib not available for plotting")
        return None
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    ax1 = axes[0]
    epochs = range(1, len(history.get("train_loss", [])) + 1)
    
    if "train_loss" in history:
        ax1.plot(epochs, history["train_loss"], 'b-', label='Train Loss', linewidth=2)
    if "val_loss" in history:
        ax1.plot(epochs, history["val_loss"], 'r-', label='Val Loss', linewidth=2)
    
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Loss Over Time', fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Accuracy plot
    ax2 = axes[1]
    
    if "train_acc" in history:
        ax2.plot(epochs, history["train_acc"], 'b-', label='Train Acc', linewidth=2)
    if "val_acc" in history:
        ax2.plot(epochs, history["val_acc"], 'r-', label='Val Acc', linewidth=2)
    
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.set_title('Accuracy Over Time', fontsize=14)
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1])
    
    plt.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved training history plot to {output_path}")
    
    return fig


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: List[str],
    output_path: Optional[Path] = None,
    normalize: bool = True,
    title: str = "Confusion Matrix"
) -> Optional[Any]:
    """Plot confusion matrix."""
    if not HAS_MATPLOTLIB:
        logger.warning("matplotlib not available for plotting")
        return None
    
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
    else:
        fmt = 'd'
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    if HAS_SEABORN:
        sns.heatmap(
            cm, annot=True, fmt=fmt, cmap='Blues',
            xticklabels=labels, yticklabels=labels,
            ax=ax, cbar_kws={'shrink': 0.8}
        )
    else:
        im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        ax.figure.colorbar(im, ax=ax, shrink=0.8)
        
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, format(cm[i, j], fmt),
                       ha="center", va="center",
                       color="white" if cm[i, j] > cm.max() / 2 else "black")
    
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        logger.info(f"Saved confusion matrix to {output_path}")
    
    return fig


def plot_class_distribution(
    labels: np.ndarray,
    label_names: List[str],
    output_path: Optional[Path] = None,
    title: str = "Class Distribution"
) -> Optional[Any]:
    """Plot class distribution."""
    if not HAS_MATPLOTLIB:
        return None
    
    unique, counts = np.unique(labels, return_counts=True)
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(unique)))
    
    bars = ax.bar(range(len(unique)), counts, color=colors, edgecolor='black', linewidth=0.5)
    ax.set_xticks(range(len(unique)))
    ax.set_xticklabels([label_names[i] for i in unique], rotation=45, ha='right')
    ax.set_xlabel('Category', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Add count labels on bars
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
               str(count), ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_modality_contributions(
    contributions: List[Dict[str, float]],
    categories: List[str],
    output_path: Optional[Path] = None
) -> Optional[Any]:
    """Plot contribution of each modality per category."""
    if not HAS_MATPLOTLIB:
        return None
    
    text_contrib = [c.get("text", 0.5) for c in contributions]
    visual_contrib = [c.get("visual", 0.5) for c in contributions]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(categories))
    width = 0.35
    
    ax.bar(x - width/2, text_contrib, width, label='Text', color='steelblue')
    ax.bar(x + width/2, visual_contrib, width, label='Visual', color='coral')
    
    ax.set_xlabel('Category', fontsize=12)
    ax.set_ylabel('Contribution', fontsize=12)
    ax.set_title('Modality Contributions by Category', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_learning_rate(
    learning_rates: List[float],
    output_path: Optional[Path] = None
) -> Optional[Any]:
    """Plot learning rate schedule."""
    if not HAS_MATPLOTLIB:
        return None
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    ax.plot(learning_rates, 'b-', linewidth=2)
    ax.set_xlabel('Step', fontsize=12)
    ax.set_ylabel('Learning Rate', fontsize=12)
    ax.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
    
    return fig


def create_training_report(
    history: Dict[str, List[float]],
    metrics: Dict[str, float],
    output_dir: Path,
    label_names: Optional[List[str]] = None,
    y_true: Optional[np.ndarray] = None,
    y_pred: Optional[np.ndarray] = None
):
    """Create comprehensive training report with all visualizations."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Training history
    plot_training_history(
        history,
        output_dir / "training_history.png"
    )
    
    # Learning rate
    if "learning_rate" in history:
        plot_learning_rate(
            history["learning_rate"],
            output_dir / "learning_rate.png"
        )
    
    # Confusion matrix
    if y_true is not None and y_pred is not None and label_names:
        plot_confusion_matrix(
            y_true, y_pred, label_names,
            output_dir / "confusion_matrix.png"
        )
    
    # Save metrics as JSON
    with open(output_dir / "metrics.json", 'w') as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"Training report saved to {output_dir}")