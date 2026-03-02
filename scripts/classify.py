# #!/usr/bin/env python3
# """
# Classification Script for Smart Document Classifier
# """

# import argparse
# import sys
# from pathlib import Path

# project_root = Path(__file__).parent.parent
# sys.path.insert(0, str(project_root))

# from src.classifier import DocumentClassifier


# def main():
#     parser = argparse.ArgumentParser(description="Classify documents")
#     parser.add_argument("--input", type=str, required=True, help="Input PDF file or folder")
#     parser.add_argument("--output", type=str, default=None, help="Output directory")
#     parser.add_argument("--model", type=str, default="models/", help="Model directory")
#     parser.add_argument("--config", type=str, default="config.yaml", help="Config file")
#     parser.add_argument("--threshold", type=float, default=0.5, help="Confidence threshold")
    
#     args = parser.parse_args()
    
#     try:
#         classifier = DocumentClassifier(
#             model_path=args.model,
#             config_path=args.config,
#             confidence_threshold=args.threshold
#         )
        
#         input_path = Path(args.input)
        
#         if input_path.is_file():
#             result = classifier.classify(input_path)
            
#             print(f"\nFile: {result['file_name']}")
#             print(f"Category: {result['predicted_category']}")
#             print(f"Confidence: {result['confidence']:.2%}")
            
#             if result['error']:
#                 print(f"Error: {result['error']}")
#         else:
#             summary = classifier.classify_folder(
#                 input_dir=input_path,
#                 output_dir=args.output,
#                 copy_files=args.output is not None
#             )
            
#             print(f"\nTotal: {summary['total']}")
#             print(f"Classified: {summary['classified']}")
#             print(f"Uncertain: {summary['uncertain']}")
#             print(f"Errors: {summary['errors']}")
        
#         return 0
        
#     except Exception as e:
#         print(f"ERROR: {e}")
#         return 1


# if __name__ == "__main__":
#     sys.exit(main())
#!/usr/bin/env python3
"""
Classification Script for Smart Document Classifier
Updated to support both text-only and multimodal classification.
"""

import argparse
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.classifier import DocumentClassifier
# NEW: Import multimodal classifier
from src.multimodal_classifier import MultimodalDocumentClassifier


def main():
    parser = argparse.ArgumentParser(description="Classify documents")
    parser.add_argument("--input", type=str, required=True, help="Input PDF file or folder")
    parser.add_argument("--output", type=str, default=None, help="Output directory")
    parser.add_argument("--model", type=str, default="models/", help="Model directory")
    parser.add_argument("--config", type=str, default="config.yaml", help="Config file")
    parser.add_argument("--threshold", type=float, default=0.5, help="Confidence threshold")
    
    # NEW: Add multimodal argument
    parser.add_argument("--multimodal", action="store_true",
                        help="Use multimodal classifier")
    
    args = parser.parse_args()
    
    try:
        input_path = Path(args.input)
        
        # NEW: Choose classifier based on mode
        if args.multimodal:
            print("Using MULTIMODAL classifier...")
            classifier = MultimodalDocumentClassifier(
                model_path=Path(args.model) / "checkpoint_best.pt",
                confidence_threshold=args.threshold
            )
            
            if input_path.is_file():
                result = classifier.classify(input_path)
                
                print(f"\nFile: {result.file_path}")
                print(f"Category: {result.predicted_category}")
                print(f"Confidence: {result.confidence:.2%}")
                print(f"Text contribution: {result.text_contribution:.2%}")
                print(f"Visual contribution: {result.visual_contribution:.2%}")
                
                if result.error:
                    print(f"Error: {result.error}")
            else:
                # Batch classification
                pdf_files = list(input_path.glob("**/*.pdf"))
                results = classifier.classify_batch(pdf_files)
                
                print(f"\nClassified {len(results)} documents")
                for result in results:
                    print(f"  {Path(result.file_path).name}: {result.predicted_category} ({result.confidence:.2%})")
        
        else:
            # Original text-only classification
            print("Using TEXT-ONLY classifier...")
            classifier = DocumentClassifier(
                model_path=args.model,
                config_path=args.config,
                confidence_threshold=args.threshold
            )
            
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
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())