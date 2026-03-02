#!/usr/bin/env python3
"""
Multimodal Training Script for Smart Document Classifier
"""

import argparse
import sys
import logging
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.multimodal_model import MultimodalConfig, create_multimodal_model
from src.multimodal_trainer import TrainerConfig, MultimodalTrainer, train_simple_multimodal
from src.multimodal_dataset import MultimodalDocumentDataset, SimpleMultimodalDataset, create_dataloader
from src.visualization import create_training_report

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def parse_args():
    parser = argparse.ArgumentParser(description="Train multimodal document classifier")
    
    # Data arguments
    parser.add_argument("--data-dir", type=str, required=True, help="Data directory")
    parser.add_argument("--output-dir", type=str, default="outputs/multimodal", help="Output directory")
    
    # Model arguments
    parser.add_argument("--backbone", type=str, default="resnet18", 
                        choices=["resnet18", "resnet50", "efficientnet_b0"],
                        help="Visual encoder backbone")
    parser.add_argument("--fusion", type=str, default="attention",
                        choices=["concat", "attention", "gated", "bilinear"],
                        help="Fusion method")
    parser.add_argument("--text-dim", type=int, default=768, help="Text feature dimension")
    parser.add_argument("--hidden-dim", type=int, default=256, help="Hidden dimension")
    parser.add_argument("--fusion-dim", type=int, default=512, help="Fusion dimension")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout rate")
    parser.add_argument("--no-visual", action="store_true", help="Disable visual features")
    
    # Training arguments
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    parser.add_argument("--scheduler", type=str, default="cosine",
                        choices=["cosine", "linear", "step"],
                        help="LR scheduler type")
    
    # Hardware arguments
    parser.add_argument("--device", type=str, default="auto", help="Device (auto, cuda, cpu)")
    parser.add_argument("--num-workers", type=int, default=4, help="Data loader workers")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision")
    
    # Other arguments
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Set seed
    if HAS_TORCH:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
    
    # Setup paths
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Data directory: {data_dir}")
    logger.info(f"Output directory: {output_dir}")
    
    if HAS_TORCH:
        # Create datasets
        logger.info("Loading datasets...")
        
        train_dataset = MultimodalDocumentDataset(
            data_dir=data_dir,
            split="train",
            use_cached_features=True
        )
        
        val_dataset = MultimodalDocumentDataset(
            data_dir=data_dir,
            split="val",
            use_cached_features=True
        )
        
        # Create data loaders
        train_loader = create_dataloader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers
        )
        
        val_loader = create_dataloader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers
        )
        
        # Create model configuration
        model_config = MultimodalConfig(
            text_input_dim=args.text_dim,
            text_hidden_dim=args.hidden_dim,
            visual_config={
                "backbone": args.backbone,
                "pretrained": True,
                "output_dim": args.hidden_dim,
                "dropout": args.dropout
            },
            fusion_type=args.fusion,
            fusion_dim=args.fusion_dim,
            num_classes=train_dataset.num_classes,
            dropout=args.dropout,
            use_visual=not args.no_visual
        )
        
        # Create model
        model = create_multimodal_model(model_config.__dict__)
        
        # Create trainer configuration
        trainer_config = TrainerConfig(
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            max_epochs=args.epochs,
            batch_size=args.batch_size,
            patience=args.patience,
            scheduler_type=args.scheduler,
            use_amp=not args.no_amp,
            output_dir=output_dir,
            checkpoint_dir=output_dir / "checkpoints",
            device=args.device if args.device != "auto" else (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )
        
        # Create trainer
        trainer = MultimodalTrainer(
            model=model,
            config=trainer_config,
            train_loader=train_loader,
            val_loader=val_loader
        )
        
        # Resume if specified
        if args.resume:
            trainer.load_checkpoint(Path(args.resume))
        
        # Train
        results = trainer.train()
        
        # Create report
        create_training_report(
            history=results["history"],
            metrics={"best_accuracy": results["best_metric"]},
            output_dir=output_dir / "report",
            label_names=list(train_dataset.label_map.keys())
        )
        
    else:
        # Simple training without PyTorch
        logger.info("PyTorch not available, using simple classifier")
        
        train_dataset = SimpleMultimodalDataset(data_dir, split="train")
        
        results = train_simple_multimodal(
            text_features=train_dataset.get_text_features(),
            visual_features=train_dataset.get_visual_features(),
            labels=train_dataset.labels,
            num_classes=len(train_dataset.label_map)
        )
        
        logger.info(f"Train accuracy: {results['train_accuracy']:.4f}")
        logger.info(f"Val accuracy: {results['val_accuracy']:.4f}")
        
        # Save classifier
        import pickle
        with open(output_dir / "classifier.pkl", 'wb') as f:
            pickle.dump(results["classifier"], f)
    
    logger.info("Training complete!")
    return 0


if __name__ == "__main__":
    sys.exit(main())