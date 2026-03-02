# scripts/train.py - FIXED VERSION

#!/usr/bin/env python3
"""
Training Script for Smart Document Classifier (Text-only mode)

Usage:
    python scripts/train.py --data_dir data/training_docs --model_dir models/
    python scripts/train.py --data_dir data/training_docs --epochs 50 --batch_size 16
"""

import argparse
import sys
import logging
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Setup basic logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Train Smart Document Classifier",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python scripts/train.py --data_dir data/training_docs
    python scripts/train.py --data_dir data/training_docs --epochs 100 --batch_size 16
    python scripts/train.py --data_dir data/training_docs --model_dir models/v2
        """
    )
    
    # Required arguments
    parser.add_argument(
        "--data_dir", 
        type=str, 
        required=True,
        help="Path to training data directory (with category subfolders)"
    )
    
    # Optional arguments
    parser.add_argument(
        "--model_dir", 
        type=str, 
        default="models/",
        help="Path to save trained model (default: models/)"
    )
    parser.add_argument(
        "--config", 
        type=str, 
        default="config.yaml",
        help="Path to configuration file (default: config.yaml)"
    )
    parser.add_argument(
        "--epochs", 
        type=int, 
        default=None,
        help="Number of training epochs (overrides config)"
    )
    parser.add_argument(
        "--batch_size", 
        type=int, 
        default=None,
        help="Batch size (overrides config)"
    )
    parser.add_argument(
        "--learning_rate", 
        type=float, 
        default=None,
        help="Learning rate (overrides config)"
    )
    parser.add_argument(
        "--seed", 
        type=int, 
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )
    parser.add_argument(
        "--no_augmentation", 
        action="store_true",
        help="Disable data augmentation"
    )
    parser.add_argument(
        "--resume", 
        type=str, 
        default=None,
        help="Path to checkpoint to resume training from"
    )
    parser.add_argument(
        "--verbose", 
        action="store_true",
        help="Enable verbose output"
    )
    
    args = parser.parse_args()
    
    # Set verbose logging if requested
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Print header
    print("\n" + "=" * 70)
    print("   SMART DOCUMENT CLASSIFIER - TRAINING (Text-only Mode)")
    print("=" * 70 + "\n")
    
    # Import utilities
    try:
        from src.utils import set_seed, validate_folder_structure, log_memory_usage
    except ImportError as e:
        logger.error(f"Failed to import utilities: {e}")
        logger.error("Make sure you're running from the project root directory")
        return 1
    
    # Set random seed
    set_seed(args.seed)
    
    # Validate data directory
    print("Validating training data...")
    validation = validate_folder_structure(args.data_dir)
    
    if not validation['valid']:
        print(f"\n[ERROR] Invalid data directory: {validation['error']}")
        print("\nExpected structure:")
        print("  data_dir/")
        print("  ├── Category1/")
        print("  │   ├── doc1.pdf")
        print("  │   └── doc2.pdf")
        print("  ├── Category2/")
        print("  │   ├── doc3.pdf")
        print("  │   └── ...")
        return 1
    
    print(f"\n[OK] Found {len(validation['categories'])} categories:")
    for cat_name, cat_info in validation['categories'].items():
        print(f"     - {cat_name}: {cat_info['pdf_count']} documents")
    
    print(f"\n[OK] Total documents: {validation['total_pdfs']}")
    
    # Check class balance
    if 'class_balance' in validation and validation['class_balance']:
        balance = validation['class_balance']
        if not balance.get('is_balanced', True):
            print(f"\n[WARNING] Class imbalance detected: {balance['imbalance_ratio']:.1f}x ratio")
            print("          Consider adding more samples to minority classes")
    
    # Log memory
    log_memory_usage()
    
    # Import trainer (FIXED IMPORT)
    try:
        from src.trainer import DocumentClassifierTrainer
    except ImportError as e:
        logger.error(f"Failed to import trainer: {e}")
        return 1
    
    # Create trainer
    print("\n" + "-" * 70)
    print("Initializing trainer...")
    
    try:
        trainer = DocumentClassifierTrainer(
            data_dir=args.data_dir,
            model_dir=args.model_dir,
            config_path=args.config
        )
        
        # Override config with command line arguments
        if args.epochs is not None:
            trainer.epochs = args.epochs
            print(f"  [Override] Epochs: {args.epochs}")
        
        if args.batch_size is not None:
            trainer.batch_size = args.batch_size
            print(f"  [Override] Batch size: {args.batch_size}")
        
        if args.learning_rate is not None:
            trainer.learning_rate = args.learning_rate
            print(f"  [Override] Learning rate: {args.learning_rate}")
        
        if args.no_augmentation:
            if hasattr(trainer, 'config') and 'augmentation' in trainer.config:
                trainer.config['augmentation']['enabled'] = False
            print("  [Override] Augmentation: Disabled")
        
        print("-" * 70 + "\n")
        
        # Run training
        results = trainer.train()
        
        # Print final results
        print("\n" + "=" * 70)
        print("TRAINING COMPLETE!")
        print("=" * 70)
        print(f"\nResults:")
        print(f"  - Best Validation Accuracy: {results['best_val_accuracy']:.4f}")
        print(f"  - Test Accuracy:            {results['test_results']['accuracy']:.4f}")
        print(f"  - Test Precision:           {results['test_results']['precision']:.4f}")
        print(f"  - Test Recall:              {results['test_results']['recall']:.4f}")
        print(f"  - Test F1 Score:            {results['test_results']['f1']:.4f}")
        print(f"\nModel saved to: {args.model_dir}")
        print(f"Training time: {results['training_time']/60:.1f} minutes")
        print("=" * 70 + "\n")
        
        return 0
        
    except KeyboardInterrupt:
        print("\n\n[!] Training interrupted by user")
        return 130
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())