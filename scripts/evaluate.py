#!/usr/bin/env python3
"""
Evaluation Script for Smart Document Classifier
"""

import argparse
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def main():
    parser = argparse.ArgumentParser(description="Evaluate model")
    parser.add_argument("--test_dir", type=str, required=True, help="Test data directory")
    parser.add_argument("--model", type=str, default="models/", help="Model directory")
    parser.add_argument("--config", type=str, default="config.yaml", help="Config file")
    
    args = parser.parse_args()
    
    print("Evaluation script - Use classify.py for testing")
    return 0


if __name__ == "__main__":
    sys.exit(main())
