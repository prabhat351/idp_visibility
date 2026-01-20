#!/usr/bin/env python3
"""
Training Script for Smart Document Classifier
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.utils import set_seed, validate_folder_structure, log_memory_usage
from src.trainer import DocumentClassifierTrainer


def main():
    parser = argparse.ArgumentParser(description="Train document classifier")
    parser.add_argument("--data_dir", type=str, required=True, help="Training data directory")
    parser.add_argument("--model_dir", type=str, default="models/", help="Model output directory")
    parser.add_argument("--config", type=str, default="config.yaml", help="Config file path")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    set_seed(args.seed)
    
    print("\n" + "=" * 70)
    print("   SMART DOCUMENT CLASSIFIER - TRAINING")
    print("=" * 70 + "\n")
    
    # Validate data
    print("Validating training data...")
    validation = validate_folder_structure(args.data_dir)
    
    if not validation['valid']:
        print(f"ERROR: {validation['error']}")
        return 1
    
    print(f"Found {len(validation['categories'])} categories:")
    for cat, info in validation['categories'].items():
        print(f"  - {cat}: {info['pdf_count']} documents")
    
    log_memory_usage()
    
    try:
        trainer = DocumentClassifierTrainer(
            data_dir=args.data_dir,
            model_dir=args.model_dir,
            config_path=args.config
        )
        
        # Override config with CLI args
        trainer.epochs = args.epochs
        trainer.batch_size = args.batch_size
        trainer.learning_rate = args.learning_rate
        
        results = trainer.train()
        
        print("\n" + "=" * 70)
        print("TRAINING COMPLETE!")
        print(f"Best validation accuracy: {results['best_val_accuracy']:.4f}")
        print(f"Test accuracy: {results['test_results']['accuracy']:.4f}")
        print(f"Model saved to: {args.model_dir}")
        print("=" * 70 + "\n")
        
        return 0
        
    except Exception as e:
        print(f"\nERROR: Training failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
