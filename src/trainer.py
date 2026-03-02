# src/trainer.py - FIXED VERSION

"""
Training Module - Handles model training pipeline.
"""

import json
import time
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from tqdm import tqdm

from .dataset import DatasetLoader
from .model import build_model_from_config
from .visualization import create_training_report

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Early stopping handler to prevent overfitting."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.001, mode: str = 'max'):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            mode: 'max' for metrics to maximize, 'min' for metrics to minimize
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.should_stop = False
    
    def __call__(self, score: float) -> bool:
        """
        Check if training should stop.
        
        Args:
            score: Current metric value
            
        Returns:
            True if training should stop
        """
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                return True
        
        return False
    
    def reset(self):
        """Reset early stopping state."""
        self.counter = 0
        self.best_score = None
        self.should_stop = False


class DocumentClassifierTrainer:
    """Training pipeline for document classifier."""
    
    def __init__(self,
                 data_dir: str,
                 model_dir: str = "models/",
                 config_path: str = "config.yaml"):
        """
        Initialize trainer.
        
        Args:
            data_dir: Path to training data directory
            model_dir: Path to save trained models
            config_path: Path to configuration file
        """
        self.data_dir = Path(data_dir)
        self.model_dir = Path(model_dir)
        self.config_path = Path(config_path)
        
        # Load configuration
        self._load_config()
        
        # Setup logging
        self._setup_logging()
        
        # Initialize components (will be set during training)
        self.dataset_loader: Optional[DatasetLoader] = None
        self.model: Optional[nn.Module] = None
        self.optimizer: Optional[optim.Optimizer] = None
        self.scheduler: Optional[Any] = None
        self.criterion: Optional[nn.Module] = None
        
        # Training state
        self.current_epoch = 0
        self.best_val_accuracy = 0.0
        self.training_history: Dict[str, List[float]] = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_f1': [],
            'learning_rate': [],
        }
        
        logger.info(f"Trainer initialized")
        logger.info(f"  Data directory: {self.data_dir}")
        logger.info(f"  Model directory: {self.model_dir}")
        logger.info(f"  Config: {self.config_path}")
    
    def _load_config(self) -> None:
        """Load configuration from file."""
        import yaml
        
        if self.config_path.exists():
            with open(self.config_path, 'r') as f:
                self.config = yaml.safe_load(f) or {}
        else:
            logger.warning(f"Config file not found: {self.config_path}, using defaults")
            self.config = {}
        
        # Extract training config
        train_config = self.config.get('training', {})
        self.epochs = train_config.get('epochs', 100)
        self.batch_size = train_config.get('batch_size', 16)
        self.learning_rate = train_config.get('learning_rate', 0.001)
        self.weight_decay = train_config.get('weight_decay', 0.0001)
        self.gradient_clip = train_config.get('gradient_clip', 1.0)
        
        # Early stopping config
        es_config = train_config.get('early_stopping', {})
        self.early_stopping_enabled = es_config.get('enabled', True)
        self.early_stopping_patience = es_config.get('patience', 15)
        self.early_stopping_min_delta = es_config.get('min_delta', 0.001)
        
        # Scheduler config
        self.scheduler_patience = train_config.get('scheduler', {}).get('patience', 5)
        self.scheduler_factor = train_config.get('scheduler', {}).get('factor', 0.5)
    
    def _setup_logging(self) -> None:
        """Setup logging to file."""
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        
        from datetime import datetime
        log_file = log_dir / f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        
        root_logger = logging.getLogger()
        root_logger.addHandler(file_handler)
        
        logger.info(f"Training log: {log_file}")
    
    def prepare_data(self) -> 'DocumentClassifierTrainer':
        """Load and prepare training data."""
        logger.info("\n" + "=" * 60)
        logger.info("PREPARING DATA")
        logger.info("=" * 60)
        
        self.dataset_loader = DatasetLoader(self.config)
        self.dataset_loader.load_from_folder(self.data_dir)
        self.dataset_loader.prepare()
        
        return self
    
    def build_model(self) -> 'DocumentClassifierTrainer':
        """Build the neural network model."""
        if self.dataset_loader is None:
            raise ValueError("Data not prepared. Call prepare_data() first.")
        
        logger.info("\n" + "=" * 60)
        logger.info("BUILDING MODEL")
        logger.info("=" * 60)
        
        # Get embedding matrix if available
        embedding_matrix = self.dataset_loader.get_embedding_matrix()
        
        # Build model
        self.model = build_model_from_config(
            self.config,
            vocab_size=self.dataset_loader.get_vocab_size(),
            num_classes=self.dataset_loader.get_num_classes(),
            embedding_matrix=embedding_matrix
        )
        
        # Loss function with label smoothing
        label_smoothing = self.config.get('training', {}).get('label_smoothing', 0.1)
        self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        
        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        # Learning rate scheduler (FIXED - removed verbose parameter)
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            patience=self.scheduler_patience,
            factor=self.scheduler_factor,
            min_lr=1e-7
        )
        
        # Log model info
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"Model parameters: {total_params:,} total, {trainable_params:,} trainable")
        
        return self
    
    def train(self) -> Dict[str, Any]:
        """Run the complete training pipeline."""
        # Prepare data if not done
        if self.dataset_loader is None:
            self.prepare_data()
        
        # Build model if not done
        if self.model is None:
            self.build_model()
        
        logger.info("\n" + "=" * 60)
        logger.info("STARTING TRAINING")
        logger.info("=" * 60)
        logger.info(f"Epochs: {self.epochs}")
        logger.info(f"Batch size: {self.batch_size}")
        logger.info(f"Learning rate: {self.learning_rate}")
        
        # Get data loaders
        train_loader, val_loader, test_loader = self.dataset_loader.get_data_loaders()
        
        # Check if we have enough data
        if len(train_loader) == 0:
            raise ValueError("Training data is empty. Please add more documents.")
        
        # Initialize early stopping
        early_stopping = None
        if self.early_stopping_enabled:
            early_stopping = EarlyStopping(
                patience=self.early_stopping_patience,
                min_delta=self.early_stopping_min_delta,
                mode='max'
            )
        
        start_time = time.time()
        
        # Training loop
        for epoch in range(self.epochs):
            self.current_epoch = epoch + 1
            
            # Train one epoch
            train_metrics = self._train_epoch(train_loader)
            
            # Validate
            val_metrics = self._validate(val_loader)
            
            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Store history
            self.training_history['train_loss'].append(train_metrics['loss'])
            self.training_history['train_acc'].append(train_metrics['accuracy'])
            self.training_history['val_loss'].append(val_metrics['loss'])
            self.training_history['val_acc'].append(val_metrics['accuracy'])
            self.training_history['val_f1'].append(val_metrics['f1'])
            self.training_history['learning_rate'].append(current_lr)
            
            # Print progress
            print(f"Epoch {self.current_epoch:3d}/{self.epochs} | "
                  f"Loss: {train_metrics['loss']:.4f} | "
                  f"Train Acc: {train_metrics['accuracy']:.4f} | "
                  f"Val Acc: {val_metrics['accuracy']:.4f} | "
                  f"Val F1: {val_metrics['f1']:.4f} | "
                  f"LR: {current_lr:.2e}", end="")
            
            # Learning rate scheduling
            old_lr = current_lr
            if self.scheduler:
                self.scheduler.step(val_metrics['accuracy'])
                new_lr = self.optimizer.param_groups[0]['lr']
                if new_lr < old_lr:
                    logger.info(f"Learning rate reduced: {old_lr:.2e} -> {new_lr:.2e}")
            
            # Save best model
            if val_metrics['accuracy'] > self.best_val_accuracy:
                self.best_val_accuracy = val_metrics['accuracy']
                self._save_model(is_best=True)
                print(" ★ Best!")
            else:
                print()
            
            # Early stopping check
            if early_stopping and early_stopping(val_metrics['accuracy']):
                logger.info(f"Early stopping triggered at epoch {self.current_epoch}")
                print(f"\n[Early Stopping] No improvement for {self.early_stopping_patience} epochs")
                break
        
        training_time = time.time() - start_time
        logger.info(f"\nTraining completed in {training_time/60:.1f} minutes")
        
        # Evaluate on test set
        test_results = self.evaluate(test_loader)
        
        # Save final model and artifacts
        self._save_model(is_best=False)
        self._save_training_artifacts(test_results)
        
        return {
            'training_time': training_time,
            'best_val_accuracy': self.best_val_accuracy,
            'test_results': test_results,
            'history': self.training_history,
        }
    
    def _train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0.0
        all_preds = []
        all_labels = []
        
        for batch in train_loader:
            texts, labels = batch
            
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.model(texts)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.gradient_clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clip)
            
            self.optimizer.step()
            
            # Track metrics
            total_loss += loss.item()
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(train_loader)
        accuracy = accuracy_score(all_labels, all_preds)
        
        return {'loss': avg_loss, 'accuracy': accuracy}
    
    def _validate(self, val_loader: DataLoader) -> Dict[str, float]:
        """Validate the model."""
        self.model.eval()
        
        total_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in val_loader:
                texts, labels = batch
                
                outputs = self.model(texts)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                preds = outputs.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(val_loader) if len(val_loader) > 0 else 0
        
        if len(all_labels) > 0:
            accuracy = accuracy_score(all_labels, all_preds)
            precision, recall, f1, _ = precision_recall_fscore_support(
                all_labels, all_preds, average='weighted', zero_division=0
            )
        else:
            accuracy = 0.0
            precision, recall, f1 = 0.0, 0.0, 0.0
        
        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
        }
    
    def evaluate(self, test_loader: DataLoader) -> Dict[str, Any]:
        """Evaluate model on test set."""
        # Load best model
        best_model_path = self.model_dir / 'best_model.pth'
        if best_model_path.exists():
            self.model.load_state_dict(torch.load(best_model_path, map_location='cpu', weights_only=True))
            logger.info("Loaded best model for evaluation")
        
        self.model.eval()
        
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch in test_loader:
                texts, labels = batch
                
                outputs = self.model(texts)
                probs = torch.softmax(outputs, dim=1)
                
                preds = outputs.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        # Handle empty test set
        if len(all_labels) == 0:
            logger.warning("Test set is empty!")
            return {
                'accuracy': 0.0,
                'precision': 0.0,
                'recall': 0.0,
                'f1': 0.0,
                'confusion_matrix': [],
                'per_class': {}
            }
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_preds)
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='weighted', zero_division=0
        )
        conf_matrix = confusion_matrix(all_labels, all_preds)
        
        # Print results
        print("\n" + "=" * 60)
        print("TEST SET RESULTS")
        print("=" * 60)
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        
        # Per-class metrics
        class_names = self.dataset_loader.get_class_names()
        per_class_p, per_class_r, per_class_f1, support = precision_recall_fscore_support(
            all_labels, all_preds, average=None, zero_division=0
        )
        
        print("\nPer-class Performance:")
        print("-" * 60)
        for i, name in enumerate(class_names):
            if i < len(per_class_p):
                print(f"  {name:30s} | P: {per_class_p[i]:.3f} | R: {per_class_r[i]:.3f} | "
                      f"F1: {per_class_f1[i]:.3f} | N: {support[i]}")
        
        return {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'confusion_matrix': conf_matrix.tolist(),
            'per_class': {
                'precision': per_class_p.tolist(),
                'recall': per_class_r.tolist(),
                'f1': per_class_f1.tolist(),
                'support': support.tolist(),
            },
            'y_true': np.array(all_labels),
            'y_pred': np.array(all_preds),
        }
    
    def _save_model(self, is_best: bool = False) -> None:
        """Save model checkpoint."""
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model weights
        filename = 'best_model.pth' if is_best else 'final_model.pth'
        model_path = self.model_dir / filename
        torch.save(self.model.state_dict(), model_path)
        
        if is_best:
            logger.info(f"Best model saved: {model_path}")
        
        # Save model config
        model_config = {
            'vocab_size': self.dataset_loader.get_vocab_size(),
            'num_classes': self.dataset_loader.get_num_classes(),
            'class_names': self.dataset_loader.get_class_names(),
            'config': self.config.get('model', {}),
            'is_multimodal': False,
        }
        
        with open(self.model_dir / 'model_config.json', 'w') as f:
            json.dump(model_config, f, indent=2)
        
        # Save dataset artifacts (vocabulary, etc.)
        self.dataset_loader.save(self.model_dir)
    
    def _save_training_artifacts(self, test_results: Optional[Dict] = None) -> None:
        """Save training history, metrics JSON, and all visualization charts."""
        # Save training history
        with open(self.model_dir / 'training_history.json', 'w') as f:
            json.dump(self.training_history, f, indent=2)

        # Build scalar metrics dict (JSON-serialisable only)
        metrics = {}
        if test_results:
            metrics = {
                k: v for k, v in test_results.items()
                if isinstance(v, (int, float, str, list, dict))
            }

        # Pull out y_true / y_pred for the confusion matrix
        y_true = test_results.get('y_true') if test_results else None
        y_pred = test_results.get('y_pred') if test_results else None
        label_names = (
            self.dataset_loader.get_class_names()
            if self.dataset_loader else None
        )

        create_training_report(
            history=self.training_history,
            metrics=metrics,
            output_dir=self.model_dir / 'visualizations',
            label_names=label_names,
            y_true=y_true,
            y_pred=y_pred,
        )

        logger.info(f"Training artifacts saved to {self.model_dir}")
    
    def load_checkpoint(self, checkpoint_path: str) -> 'DocumentClassifierTrainer':
        """
        Load a training checkpoint to resume training.
        
        Args:
            checkpoint_path: Path to checkpoint file
            
        Returns:
            Self for chaining
        """
        checkpoint_path = Path(checkpoint_path)
        
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        if self.model is None:
            raise ValueError("Build model before loading checkpoint")
        
        self.model.load_state_dict(torch.load(checkpoint_path, map_location='cpu', weights_only=True))
        logger.info(f"Loaded checkpoint: {checkpoint_path}")
        
        return self