"""
Training Module - Handles model training, validation, and evaluation.
"""

import json
import time
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from tqdm import tqdm

from .dataset import DatasetLoader
from .model import CNNRNNClassifier, build_model_from_config

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Early stopping to prevent overfitting."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score: Optional[float] = None
        self.early_stop = False
        
    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False
        
        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop


class DocumentClassifierTrainer:
    """Training pipeline for document classifier."""
    
    def __init__(self,
                 data_dir: Union[str, Path],
                 model_dir: Union[str, Path] = "models/",
                 config_path: Union[str, Path] = "config.yaml"):
        
        self.data_dir = Path(data_dir)
        self.model_dir = Path(model_dir)
        self.config_path = Path(config_path)
        
        self._load_config()
        self._setup_logging()
        
        self.dataset_loader: Optional[DatasetLoader] = None
        self.model: Optional[CNNRNNClassifier] = None
        self.optimizer: Optional[optim.Optimizer] = None
        self.scheduler: Optional[Any] = None
        self.criterion: Optional[nn.Module] = None
        
        self.current_epoch = 0
        self.best_val_accuracy = 0.0
        self.training_history: Dict[str, List[float]] = {
            'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': [], 'val_f1': []
        }
        
    def _load_config(self) -> None:
        """Load configuration from YAML file."""
        import yaml
        
        if self.config_path.exists():
            with open(self.config_path, 'r') as f:
                self.config = yaml.safe_load(f)
        else:
            self.config = {}
        
        train_config = self.config.get('training', {})
        self.epochs = train_config.get('epochs', 50)
        self.learning_rate = train_config.get('learning_rate', 0.001)
        self.weight_decay = train_config.get('weight_decay', 0.0001)
        self.batch_size = train_config.get('batch_size', 8)
        
        es_config = train_config.get('early_stopping', {})
        self.early_stopping_enabled = es_config.get('enabled', True)
        self.early_stopping_patience = es_config.get('patience', 10)
        
    def _setup_logging(self) -> None:
        """Setup logging configuration."""
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        
        log_file = log_dir / f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        
        # Use UTF-8 encoding for file handler to support all characters
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        
        # Console handler - ASCII only for Windows compatibility
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
        
        # Configure root logger
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.INFO)
        
        # Remove existing handlers
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)
        
        root_logger.addHandler(file_handler)
        root_logger.addHandler(console_handler)
        
        logger.info(f"Logging to {log_file}")
        
    def prepare_data(self) -> 'DocumentClassifierTrainer':
        """Load and prepare training data."""
        self.dataset_loader = DatasetLoader(self.config)
        self.dataset_loader.load_from_folder(self.data_dir)
        self.dataset_loader.prepare()
        return self
    
    def build_model(self) -> 'DocumentClassifierTrainer':
        """Build the model."""
        if self.dataset_loader is None:
            raise ValueError("Must call prepare_data() first")
        
        logger.info("\nBUILDING MODEL")
        
        embedding_matrix = self.dataset_loader.get_embedding_matrix()
        
        self.model = build_model_from_config(
            self.config,
            vocab_size=self.dataset_loader.get_vocab_size(),
            num_classes=self.dataset_loader.get_num_classes(),
            embedding_matrix=embedding_matrix
        )
        
        self.criterion = nn.CrossEntropyLoss()
        
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode='max', patience=5, factor=0.5)
        
        logger.info(f"Model parameters: {self.model.get_num_params():,}")
        
        return self
    
    def train(self) -> Dict[str, Any]:
        """Run full training pipeline."""
        if self.dataset_loader is None:
            self.prepare_data()
        
        if self.model is None:
            self.build_model()
        
        if self.dataset_loader is None or self.model is None or self.optimizer is None or self.criterion is None:
            raise ValueError("Training components not initialized")
        
        logger.info("\nSTARTING TRAINING")
        logger.info(f"Epochs: {self.epochs}, Batch size: {self.batch_size}, LR: {self.learning_rate}")
        
        train_loader, val_loader, test_loader = self.dataset_loader.get_data_loaders()
        
        logger.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}, Test batches: {len(test_loader)}")
        
        early_stopping = EarlyStopping(patience=self.early_stopping_patience) if self.early_stopping_enabled else None
        
        start_time = time.time()
        
        for epoch in range(self.epochs):
            self.current_epoch = epoch + 1
            
            train_loss, train_acc = self._train_epoch(train_loader)
            val_loss, val_acc, val_f1 = self._validate(val_loader)
            
            self.training_history['train_loss'].append(train_loss)
            self.training_history['train_acc'].append(train_acc)
            self.training_history['val_loss'].append(val_loss)
            self.training_history['val_acc'].append(val_acc)
            self.training_history['val_f1'].append(val_f1)
            
            print(f"Epoch {self.current_epoch:3d}/{self.epochs} | "
                  f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                  f"Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}", end="")
            
            if self.scheduler is not None:
                self.scheduler.step(val_acc)
            
            if val_acc > self.best_val_accuracy:
                self.best_val_accuracy = val_acc
                self._save_model(is_best=True)
                print(" ★ Best!")
            else:
                print()
            
            if early_stopping is not None and early_stopping(val_acc):
                logger.info(f"Early stopping at epoch {self.current_epoch}")
                break
        
        training_time = time.time() - start_time
        logger.info(f"\nTraining completed in {training_time/60:.1f} minutes")
        
        # Evaluate on test set
        test_results = self.evaluate(test_loader)
        
        self._save_model(is_best=False)
        self._save_artifacts()
        
        return {
            'training_time': training_time,
            'best_val_accuracy': self.best_val_accuracy,
            'test_results': test_results,
            'history': self.training_history
        }
    
    def _train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """Train for one epoch."""
        if self.model is None or self.optimizer is None or self.criterion is None:
            raise ValueError("Model not initialized")
        
        self.model.train()
        
        total_loss = 0.0
        all_preds: List[int] = []
        all_labels: List[int] = []
        
        for sequences, labels in train_loader:
            self.optimizer.zero_grad()
            
            outputs = self.model(sequences)
            loss = self.criterion(outputs, labels)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            preds = outputs.argmax(dim=1).cpu().numpy().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy().tolist())
        
        avg_loss = total_loss / len(train_loader)
        accuracy = accuracy_score(all_labels, all_preds)
        
        return avg_loss, accuracy
    
    def _validate(self, val_loader: DataLoader) -> Tuple[float, float, float]:
        """Validate the model."""
        if self.model is None or self.criterion is None:
            raise ValueError("Model not initialized")
        
        self.model.eval()
        
        total_loss = 0.0
        all_preds: List[int] = []
        all_labels: List[int] = []
        
        with torch.no_grad():
            for sequences, labels in val_loader:
                outputs = self.model(sequences)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                preds = outputs.argmax(dim=1).cpu().numpy().tolist()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy().tolist())
        
        avg_loss = total_loss / len(val_loader)
        accuracy = accuracy_score(all_labels, all_preds)
        _, _, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted', zero_division=0)
        
        return avg_loss, accuracy, float(f1)
    
    def evaluate(self, test_loader: DataLoader) -> Dict[str, Any]:
        """Evaluate model on test set."""
        if self.model is None or self.dataset_loader is None:
            raise ValueError("Model not initialized")
        
        # Load best model
        best_model_path = self.model_dir / 'best_model.pth'
        if best_model_path.exists():
            self.model.load_state_dict(torch.load(best_model_path, map_location='cpu'))
        
        self.model.eval()
        
        all_preds: List[int] = []
        all_labels: List[int] = []
        
        with torch.no_grad():
            for sequences, labels in test_loader:
                outputs = self.model(sequences)
                preds = outputs.argmax(dim=1).cpu().numpy().tolist()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy().tolist())
        
        accuracy = accuracy_score(all_labels, all_preds)
        precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted', zero_division=0)
        conf_matrix = confusion_matrix(all_labels, all_preds)
        
        class_names = self.dataset_loader.get_class_names()
        report = classification_report(all_labels, all_preds, target_names=class_names, zero_division=0)
        
        print("\n" + "=" * 60)
        print("TEST SET RESULTS")
        print("=" * 60)
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        print("\n" + report)
        
        return {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'confusion_matrix': conf_matrix.tolist(),
            'classification_report': report
        }
    
    def _save_model(self, is_best: bool = False) -> None:
        """Save model checkpoint."""
        if self.model is None or self.dataset_loader is None:
            return
        
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        model_path = self.model_dir / ('best_model.pth' if is_best else 'final_model.pth')
        torch.save(self.model.state_dict(), model_path)
        
        model_config = {
            'vocab_size': self.dataset_loader.get_vocab_size(),
            'num_classes': self.dataset_loader.get_num_classes(),
            'class_names': self.dataset_loader.get_class_names(),
            'config': self.config.get('model', {})
        }
        with open(self.model_dir / 'model_config.json', 'w') as f:
            json.dump(model_config, f, indent=2)
        
        self.dataset_loader.save(self.model_dir)
    
    def _save_artifacts(self) -> None:
        """Save training history."""
        with open(self.model_dir / 'training_history.json', 'w') as f:
            json.dump(self.training_history, f, indent=2)