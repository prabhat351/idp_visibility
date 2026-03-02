# #!/usr/bin/env python3
# """
# Evaluation Script for Smart Document Classifier
# """

# import argparse
# import sys
# from pathlib import Path

# project_root = Path(__file__).parent.parent
# sys.path.insert(0, str(project_root))


# def main():
#     parser = argparse.ArgumentParser(description="Evaluate model")
#     parser.add_argument("--test_dir", type=str, required=True, help="Test data directory")
#     parser.add_argument("--model", type=str, default="models/", help="Model directory")
#     parser.add_argument("--config", type=str, default="config.yaml", help="Config file")
    
#     args = parser.parse_args()
    
#     print("Evaluation script - Use classify.py for testing")
#     return 0


# if __name__ == "__main__":
#     sys.exit(main())
#!/usr/bin/env python3
"""
Evaluation Script for Smart Document Classifier
"""

import argparse
import sys
import logging
import json
from pathlib import Path
from typing import Dict, List, Any

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)

from src.multimodal_classifier import MultimodalDocumentClassifier
from src.visualization import plot_confusion_matrix, plot_class_distribution

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate document classifier")
    
    parser.add_argument("--model", type=str, required=True, help="Model checkpoint path")
    parser.add_argument("--data-dir", type=str, required=True, help="Test data directory")
    parser.add_argument("--output-dir", type=str, default="outputs/evaluation", help="Output directory")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--threshold", type=float, default=0.5, help="Confidence threshold")
    
    return parser.parse_args()


def load_test_data(data_dir: Path) -> tuple:
    """Load test data."""
    metadata_file = data_dir / "test_metadata.json"
    
    if metadata_file.exists():
        with open(metadata_file, 'r') as f:
            samples = json.load(f)
    else:
        # Scan directory
        samples = []
        for category_dir in data_dir.iterdir():
            if not category_dir.is_dir():
                continue
            for pdf_file in category_dir.glob("*.pdf"):
                samples.append({
                    "path": str(pdf_file),
                    "category": category_dir.name
                })
    
    return samples


def evaluate(
    classifier: MultimodalDocumentClassifier,
    samples: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Run evaluation."""
    predictions = []
    true_labels = []
    confidences = []
    
    logger.info(f"Evaluating on {len(samples)} samples...")
    
    for sample in samples:
        result = classifier.classify(sample["path"])
        
        predictions.append(result.predicted_category)
        true_labels.append(sample["category"])
        confidences.append(result.confidence)
    
    # Calculate metrics
    accuracy = accuracy_score(true_labels, predictions)
    precision, recall, f1, support = precision_recall_fscore_support(
        true_labels, predictions, average='weighted', zero_division=0
    )
    
    # Per-class metrics
    report = classification_report(true_labels, predictions, output_dict=True, zero_division=0)
    
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "avg_confidence": np.mean(confidences),
        "classification_report": report,
        "predictions": predictions,
        "true_labels": true_labels,
        "confidences": confidences
    }


def main():
    args = parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load classifier
    logger.info(f"Loading model from {args.model}")
    classifier = MultimodalDocumentClassifier(
        model_path=Path(args.model),
        confidence_threshold=args.threshold
    )
    
    # Load test data
    data_dir = Path(args.data_dir)
    samples = load_test_data(data_dir)
    
    # Evaluate
    results = evaluate(classifier, samples)
    
    # Print results
    logger.info("=" * 50)
    logger.info("EVALUATION RESULTS")
    logger.info("=" * 50)
    logger.info(f"Accuracy:  {results['accuracy']:.4f}")
    logger.info(f"Precision: {results['precision']:.4f}")
    logger.info(f"Recall:    {results['recall']:.4f}")
    logger.info(f"F1 Score:  {results['f1']:.4f}")
    logger.info(f"Avg Confidence: {results['avg_confidence']:.4f}")
    logger.info("=" * 50)
    
    # Save results
    with open(output_dir / "results.json", 'w') as f:
        json.dump({
            "accuracy": results["accuracy"],
            "precision": results["precision"],
            "recall": results["recall"],
            "f1": results["f1"],
            "avg_confidence": results["avg_confidence"],
            "classification_report": results["classification_report"]
        }, f, indent=2)
    
    # Generate confusion matrix
    labels = sorted(set(results["true_labels"]))
    
    # Convert to numeric for confusion matrix
    label_to_idx = {l: i for i, l in enumerate(labels)}
    y_true = np.array([label_to_idx[l] for l in results["true_labels"]])
    y_pred = np.array([label_to_idx.get(l, -1) for l in results["predictions"]])
    
    plot_confusion_matrix(
        y_true, y_pred, labels,
        output_path=output_dir / "confusion_matrix.png",
        normalize=True
    )
    
    logger.info(f"Results saved to {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())