#!/usr/bin/env python3
"""
Classification Script for Smart Document Classifier
"""

import argparse
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.classifier import DocumentClassifier


def main():
    parser = argparse.ArgumentParser(description="Classify documents")
    parser.add_argument("--input", type=str, required=True, help="Input PDF file or folder")
    parser.add_argument("--output", type=str, default=None, help="Output directory")
    parser.add_argument("--model", type=str, default="models/", help="Model directory")
    parser.add_argument("--config", type=str, default="config.yaml", help="Config file")
    parser.add_argument("--threshold", type=float, default=0.5, help="Confidence threshold")
    
    args = parser.parse_args()
    
    try:
        classifier = DocumentClassifier(
            model_path=args.model,
            config_path=args.config,
            confidence_threshold=args.threshold
        )
        
        input_path = Path(args.input)
        
        if input_path.is_file():
            result = classifier.classify(input_path)
            
            print(f"\nFile: {result['file_name']}")
            print(f"Category: {result['predicted_category']}")
            print(f"Confidence: {result['confidence']:.2%}")
            
            if result['error']:
                print(f"Error: {result['error']}")
        else:
            summary = classifier.classify_folder(
                input_dir=input_path,
                output_dir=args.output,
                copy_files=args.output is not None
            )
            
            print(f"\nTotal: {summary['total']}")
            print(f"Classified: {summary['classified']}")
            print(f"Uncertain: {summary['uncertain']}")
            print(f"Errors: {summary['errors']}")
        
        return 0
        
    except Exception as e:
        print(f"ERROR: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
