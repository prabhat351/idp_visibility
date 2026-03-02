#!/usr/bin/env python3
"""
Multimodal Trainer for Smart Document Classifier

Handles training loop, validation, and checkpointing for multimodal models.
"""

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Callable
from dataclasses import dataclass, field
import json
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader
    from torch.cuda.amp import GradScaler, autocast
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False

from .multimodal_model import MultimodalClassifier, MultimodalConfig
from .multimodal_dataset import MultimodalDocumentDataset, create_dataloader

logger = logging.getLogger(__name__)


@dataclass
class TrainerConfig:
    """Training configuration."""
    # Optimization
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 500
    max_epochs: int = 50
    batch_size: int = 32
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    
    # Scheduler
    scheduler_type: str = "cosine"  # cosine, linear, step
    
    # Early stopping
    patience: int = 10
    min_delta: float = 0.001
    
    # Checkpointing
    save_every: int = 5
    save_best_only: bool = True
    
    # Mixed precision
    use_amp: bool = True
    
    # Logging
    log_every: int = 100
    eval_every: int = 1  # Evaluate every N epochs
    
    # Paths
    output_dir: Path = Path("outputs")
    checkpoint_dir: Path = Path("checkpoints")
    
    # Device
    device: str = "cuda" if HAS_TORCH and torch.cuda.is_available() else "cpu"


class EarlyStopping:
    """Early stopping handler."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.001, mode: str = "min"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.should_stop = False
    
    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.mode == "min":
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        
        return self.should_stop


if HAS_TORCH:
    class MultimodalTrainer:
        """Trainer for multimodal document classifier."""
        
        def __init__(
            self,
            model: MultimodalClassifier,
            config: TrainerConfig,
            train_loader: DataLoader,
            val_loader: Optional[DataLoader] = None,
            callbacks: Optional[List[Callable]] = None
        ):
            self.model = model.to(config.device)
            self.config = config
            self.train_loader = train_loader
            self.val_loader = val_loader
            self.callbacks = callbacks or []
            
            # Setup optimizer
            self.optimizer = self._create_optimizer()
            self.scheduler = self._create_scheduler()
            
            # Loss function
            self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
            
            # Mixed precision
            self.scaler = GradScaler() if config.use_amp else None
            
            # Early stopping
            self.early_stopping = EarlyStopping(
                patience=config.patience,
                min_delta=config.min_delta,
                mode="max"  # Maximize accuracy
            )
            
            # Tracking
            self.global_step = 0
            self.current_epoch = 0
            self.best_metric = 0.0
            self.history = {
                "train_loss": [],
                "train_acc": [],
                "val_loss": [],
                "val_acc": [],
                "learning_rate": []
            }
            
            # Tensorboard
            if HAS_TENSORBOARD:
                self.writer = SummaryWriter(config.output_dir / "tensorboard")
            else:
                self.writer = None
            
            # Create directories
            config.output_dir.mkdir(parents=True, exist_ok=True)
            config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        def _create_optimizer(self) -> optim.Optimizer:
            """Create optimizer with weight decay."""
            # Separate parameters for weight decay
            no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
            
            optimizer_grouped_parameters = [
                {
                    "params": [p for n, p in self.model.named_parameters() 
                              if not any(nd in n for nd in no_decay) and p.requires_grad],
                    "weight_decay": self.config.weight_decay,
                },
                {
                    "params": [p for n, p in self.model.named_parameters() 
                              if any(nd in n for nd in no_decay) and p.requires_grad],
                    "weight_decay": 0.0,
                },
            ]
            
            return optim.AdamW(
                optimizer_grouped_parameters,
                lr=self.config.learning_rate,
                betas=(0.9, 0.999),
                eps=1e-8
            )
        
        def _create_scheduler(self) -> optim.lr_scheduler._LRScheduler:
            """Create learning rate scheduler."""
            total_steps = len(self.train_loader) * self.config.max_epochs
            
            if self.config.scheduler_type == "cosine":
                return optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer,
                    T_max=total_steps,
                    eta_min=self.config.learning_rate * 0.01
                )
            elif self.config.scheduler_type == "linear":
                return optim.lr_scheduler.LinearLR(
                    self.optimizer,
                    start_factor=1.0,
                    end_factor=0.01,
                    total_iters=total_steps
                )
            else:
                return optim.lr_scheduler.StepLR(
                    self.optimizer,
                    step_size=total_steps // 3,
                    gamma=0.1
                )
        
        def train(self) -> Dict[str, Any]:
            """Run full training loop."""
            logger.info(f"Starting training for {self.config.max_epochs} epochs")
            logger.info(f"Device: {self.config.device}")
            logger.info(f"Train samples: {len(self.train_loader.dataset)}")
            if self.val_loader:
                logger.info(f"Val samples: {len(self.val_loader.dataset)}")
            
            start_time = time.time()
            
            for epoch in range(self.config.max_epochs):
                self.current_epoch = epoch
                
                # Training epoch
                train_metrics = self._train_epoch()
                
                # Validation
                if self.val_loader and (epoch + 1) % self.config.eval_every == 0:
                    val_metrics = self._validate()
                    
                    # Log metrics
                    self._log_metrics(train_metrics, val_metrics, epoch)
                    
                    # Check for best model
                    if val_metrics["accuracy"] > self.best_metric:
                        self.best_metric = val_metrics["accuracy"]
                        self._save_checkpoint("best")
                    
                    # Early stopping check
                    if self.early_stopping(val_metrics["accuracy"]):
                        logger.info(f"Early stopping triggered at epoch {epoch + 1}")
                        break
                else:
                    self._log_metrics(train_metrics, None, epoch)
                
                # Save periodic checkpoint
                if (epoch + 1) % self.config.save_every == 0:
                    self._save_checkpoint(f"epoch_{epoch + 1}")
                
                # Run callbacks
                for callback in self.callbacks:
                    callback(self, epoch, train_metrics)
            
            # Final save
            self._save_checkpoint("final")
            
            total_time = time.time() - start_time
            logger.info(f"Training completed in {total_time / 60:.2f} minutes")
            logger.info(f"Best validation accuracy: {self.best_metric:.4f}")
            
            return {
                "best_metric": self.best_metric,
                "total_epochs": self.current_epoch + 1,
                "total_time": total_time,
                "history": self.history
            }
        
        def _train_epoch(self) -> Dict[str, float]:
            """Run one training epoch."""
            self.model.train()
            
            total_loss = 0.0
            correct = 0
            total = 0
            
            for batch_idx, batch in enumerate(self.train_loader):
                # Move to device
                text_features = batch["text_features"].to(self.config.device)
                images = batch["image"].to(self.config.device)
                labels = batch["label"].to(self.config.device)
                
                # Forward pass with mixed precision
                if self.config.use_amp:
                    with autocast():
                        outputs = self.model(text_features, images)
                        loss = self.criterion(outputs["logits"], labels)
                        loss = loss / self.config.gradient_accumulation_steps
                    
                    self.scaler.scale(loss).backward()
                    
                    if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            self.config.max_grad_norm
                        )
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        self.optimizer.zero_grad()
                        self.scheduler.step()
                else:
                    outputs = self.model(text_features, images)
                    loss = self.criterion(outputs["logits"], labels)
                    loss = loss / self.config.gradient_accumulation_steps
                    loss.backward()
                    
                    if (batch_idx + 1) % self.config.gradient_accumulation_steps == 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            self.config.max_grad_norm
                        )
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                        self.scheduler.step()
                
                # Track metrics
                total_loss += loss.item() * self.config.gradient_accumulation_steps
                preds = outputs["logits"].argmax(dim=-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                
                self.global_step += 1
                
                # Log progress
                if (batch_idx + 1) % self.config.log_every == 0:
                    avg_loss = total_loss / (batch_idx + 1)
                    accuracy = correct / total
                    lr = self.optimizer.param_groups[0]['lr']
                    logger.info(
                        f"Epoch {self.current_epoch + 1} | "
                        f"Batch {batch_idx + 1}/{len(self.train_loader)} | "
                        f"Loss: {avg_loss:.4f} | Acc: {accuracy:.4f} | LR: {lr:.6f}"
                    )
            
            return {
                "loss": total_loss / len(self.train_loader),
                "accuracy": correct / total
            }
        
        @torch.no_grad()
        def _validate(self) -> Dict[str, float]:
            """Run validation."""
            self.model.eval()
            
            total_loss = 0.0
            correct = 0
            total = 0
            all_preds = []
            all_labels = []
            
            for batch in self.val_loader:
                text_features = batch["text_features"].to(self.config.device)
                images = batch["image"].to(self.config.device)
                labels = batch["label"].to(self.config.device)
                
                outputs = self.model(text_features, images)
                loss = self.criterion(outputs["logits"], labels)
                
                total_loss += loss.item()
                preds = outputs["logits"].argmax(dim=-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
            
            return {
                "loss": total_loss / len(self.val_loader),
                "accuracy": correct / total,
                "predictions": np.array(all_preds),
                "labels": np.array(all_labels)
            }
        
        def _log_metrics(
            self,
            train_metrics: Dict[str, float],
            val_metrics: Optional[Dict[str, float]],
            epoch: int
        ):
            """Log metrics to console and tensorboard."""
            self.history["train_loss"].append(train_metrics["loss"])
            self.history["train_acc"].append(train_metrics["accuracy"])
            self.history["learning_rate"].append(self.optimizer.param_groups[0]['lr'])
            
            log_msg = f"Epoch {epoch + 1} | Train Loss: {train_metrics['loss']:.4f} | Train Acc: {train_metrics['accuracy']:.4f}"
            
            if val_metrics:
                self.history["val_loss"].append(val_metrics["loss"])
                self.history["val_acc"].append(val_metrics["accuracy"])
                log_msg += f" | Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['accuracy']:.4f}"
            
            logger.info(log_msg)
            
            if self.writer:
                self.writer.add_scalar("Loss/train", train_metrics["loss"], epoch)
                self.writer.add_scalar("Accuracy/train", train_metrics["accuracy"], epoch)
                if val_metrics:
                    self.writer.add_scalar("Loss/val", val_metrics["loss"], epoch)
                    self.writer.add_scalar("Accuracy/val", val_metrics["accuracy"], epoch)
                self.writer.add_scalar("Learning_rate", self.optimizer.param_groups[0]['lr'], epoch)
        
        def _save_checkpoint(self, name: str):
            """Save model checkpoint."""
            checkpoint_path = self.config.checkpoint_dir / f"checkpoint_{name}.pt"
            
            checkpoint = {
                "epoch": self.current_epoch,
                "global_step": self.global_step,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "best_metric": self.best_metric,
                "config": self.config.__dict__,
                "history": self.history
            }
            
            torch.save(checkpoint, checkpoint_path)
            logger.info(f"Saved checkpoint: {checkpoint_path}")
        
        def load_checkpoint(self, checkpoint_path: Path):
            """Load from checkpoint."""
            checkpoint = torch.load(checkpoint_path, map_location=self.config.device)
            
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            self.current_epoch = checkpoint["epoch"]
            self.global_step = checkpoint["global_step"]
            self.best_metric = checkpoint["best_metric"]
            self.history = checkpoint.get("history", self.history)
            
            logger.info(f"Loaded checkpoint from epoch {self.current_epoch}")


def train_simple_multimodal(
    text_features: np.ndarray,
    visual_features: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    val_split: float = 0.2
) -> Dict[str, Any]:
    """Train simple multimodal classifier without PyTorch."""
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, classification_report
    
    # Split data
    indices = np.arange(len(labels))
    train_idx, val_idx = train_test_split(indices, test_size=val_split, stratify=labels)
    
    # Combine features
    combined_features = np.concatenate([text_features, visual_features], axis=1)
    
    X_train = combined_features[train_idx]
    X_val = combined_features[val_idx]
    y_train = labels[train_idx]
    y_val = labels[val_idx]
    
    # Train classifier
    classifier = LogisticRegression(max_iter=1000, multi_class="multinomial")
    classifier.fit(X_train, y_train)
    
    # Evaluate
    train_preds = classifier.predict(X_train)
    val_preds = classifier.predict(X_val)
    
    return {
        "train_accuracy": accuracy_score(y_train, train_preds),
        "val_accuracy": accuracy_score(y_val, val_preds),
        "classifier": classifier,
        "report": classification_report(y_val, val_preds)
    }