# """
# Classifier Module - Handles document classification/inference.
# Place this file at: src/classifier.py
# """

# import csv
# import json
# import shutil
# import logging
# from pathlib import Path
# from typing import Dict, List, Optional, Union, Any
# from datetime import datetime
# from collections import Counter

# import numpy as np
# import torch
# import torch.nn.functional as F
# from tqdm import tqdm

# from .pdf_processor import PDFProcessor
# from .text_preprocessor import TextPreprocessor
# from .embeddings import SequenceEmbedding
# from .model import CNNRNNClassifier

# logger = logging.getLogger(__name__)


# class DocumentClassifier:
#     """Document classification for inference."""
    
#     def __init__(self,
#                  model_path: Union[str, Path],
#                  config_path: Union[str, Path] = "config.yaml",
#                  confidence_threshold: float = 0.):
        
#         self.model_path = Path(model_path)
#         self.config_path = Path(config_path)
#         self.confidence_threshold = confidence_threshold
        
#         self._load_config()
        
#         self.pdf_processor = PDFProcessor(self.config)
#         self.text_preprocessor = TextPreprocessor(self.config)
#         self.sequence_embedder = SequenceEmbedding(self.config)
        
#         self._load_model()
        
#         logger.info(f"Classifier initialized with {len(self.class_names)} classes")
    
#     def _load_config(self) -> None:
#         """Load configuration."""
#         import yaml
        
#         if self.config_path.exists():
#             with open(self.config_path, 'r') as f:
#                 self.config = yaml.safe_load(f) or {}
#         else:
#             self.config = {}
    
#     def _load_model(self) -> None:
#         """Load trained model and artifacts."""
#         model_dir = self.model_path if self.model_path.is_dir() else self.model_path.parent
        
#         # Load model config
#         config_file = model_dir / 'model_config.json'
#         if not config_file.exists():
#             raise FileNotFoundError(f"Model config not found: {config_file}")
            
#         with open(config_file, 'r') as f:
#             model_config = json.load(f)
        
#         self.vocab_size: int = model_config['vocab_size']
#         self.num_classes: int = model_config['num_classes']
#         self.class_names: List[str] = model_config['class_names']
        
#         # Load sequence embedder
#         self.sequence_embedder.load(model_dir)
        
#         # Get saved model config
#         saved_config = model_config.get('config', {})
#         cnn_config = saved_config.get('cnn', {})
#         rnn_config = saved_config.get('rnn', {})
#         attention_config = saved_config.get('attention', {})
#         classifier_config = saved_config.get('classifier', {})
        
#         # Build model
#         self.model = CNNRNNClassifier(
#             vocab_size=self.vocab_size,
#             num_classes=self.num_classes,
#             embedding_dim=saved_config.get('embedding_dim', 300),
#             cnn_num_filters=cnn_config.get('num_filters', 128),
#             cnn_kernel_sizes=cnn_config.get('kernel_sizes', [2, 3, 4, 5]),
#             rnn_hidden_size=rnn_config.get('hidden_size', 128),
#             rnn_num_layers=rnn_config.get('num_layers', 1),
#             rnn_type=rnn_config.get('type', 'gru'),
#             use_attention=attention_config.get('enabled', True),
#             attention_heads=attention_config.get('heads', 4),
#             classifier_hidden_dims=classifier_config.get('hidden_dims', [256, 128]),
#             dropout=classifier_config.get('dropout', 0.5)
#         )
        
#         # Load weights
#         model_file = model_dir / 'best_model.pth'
#         if not model_file.exists():
#             model_file = model_dir / 'final_model.pth'
        
#         if not model_file.exists():
#             raise FileNotFoundError(f"Model file not found in {model_dir}")
        
#         state_dict = torch.load(model_file, map_location='cpu')
#         self.model.load_state_dict(state_dict)
#         self.model.eval()
        
#         logger.info(f"Model loaded from {model_file}")
    
#     def classify(self, pdf_path: Union[str, Path], top_k: int = 3) -> Dict[str, Any]:
#         """Classify a single document."""
#         pdf_path = Path(pdf_path)
        
#         result: Dict[str, Any] = {
#             'file_path': str(pdf_path),
#             'file_name': pdf_path.name,
#             'predicted_category': None,
#             'confidence': 0.0,
#             'all_probabilities': {},
#             'top_predictions': [],
#             'is_uncertain': True,
#             'is_out_of_domain': False,
#             'uncertainty_reason': None,
#             'error': None
#         }
        
#         try:
#             # Extract text
#             extraction = self.pdf_processor.extract_text(pdf_path)
            
#             if not extraction['success']:
#                 result['error'] = f"Text extraction failed: {extraction.get('error', 'Unknown')}"
#                 return result
            
#             # Preprocess
#             _, tokens = self.text_preprocessor.process(extraction['text'])
            
#             if len(tokens) < 10:
#                 result['error'] = "Document too short after preprocessing"
#                 return result
            
#             # Convert to sequence
#             sequence = self.sequence_embedder.texts_to_sequences([tokens])
            
#             # Predict
#             with torch.no_grad():
#                 input_tensor = torch.LongTensor(sequence)
#                 logits = self.model(input_tensor)
#                 probs = F.softmax(logits, dim=-1).squeeze().numpy()
            
#             # Get results
#             predicted_idx = int(np.argmax(probs))
#             confidence = float(probs[predicted_idx])
            
#             # ================================================================
#             # OUT-OF-DOMAIN DETECTION
#             # ================================================================
#             entropy = -np.sum(probs * np.log(probs + 1e-10))
#             max_entropy = np.log(len(self.class_names))
#             normalized_entropy = entropy / max_entropy
            
#             sorted_probs = np.sort(probs)[::-1]
#             prob_gap = sorted_probs[0] - sorted_probs[1] if len(sorted_probs) > 1 else sorted_probs[0]
            
#             is_out_of_domain = False
#             uncertainty_reason = None
            
#             if confidence < self.confidence_threshold:
#                 is_out_of_domain = True
#                 uncertainty_reason = f"Low confidence ({confidence:.1%} < {self.confidence_threshold:.1%})"
#             elif normalized_entropy > 0.75:
#                 is_out_of_domain = True
#                 uncertainty_reason = f"High entropy ({normalized_entropy:.2f}) - model very unsure"
#             elif prob_gap < 0.15:
#                 is_out_of_domain = True
#                 uncertainty_reason = f"Ambiguous - top predictions too close (gap: {prob_gap:.1%})"
            
#             if is_out_of_domain:
#                 result['predicted_category'] = "UNCLASSIFIED"
#                 result['is_out_of_domain'] = True
#                 result['uncertainty_reason'] = uncertainty_reason
#                 result['is_uncertain'] = True
#             else:
#                 result['predicted_category'] = self.class_names[predicted_idx]
#                 result['is_uncertain'] = False
#                 result['is_out_of_domain'] = False
            
#             result['confidence'] = confidence
            
#             result['all_probabilities'] = {
#                 self.class_names[i]: float(probs[i])
#                 for i in range(len(self.class_names))
#             }
            
#             result['all_probabilities']['_entropy'] = float(normalized_entropy)
#             result['all_probabilities']['_prob_gap'] = float(prob_gap)
            
#             top_indices = np.argsort(probs)[::-1][:top_k]
#             result['top_predictions'] = [
#                 {'category': self.class_names[i], 'probability': float(probs[i])}
#                 for i in top_indices
#             ]
            
#         except Exception as e:
#             result['error'] = str(e)
#             logger.error(f"Classification error: {e}")
        
#         return result
    
#     def classify_folder(self,
#                         input_dir: Union[str, Path],
#                         output_dir: Optional[Union[str, Path]] = None,
#                         copy_files: bool = True,
#                         generate_report: bool = True,
#                         show_progress: bool = True) -> Dict[str, Any]:
#         """Classify all PDFs in a folder.
        
#         UNCLASSIFIED documents are automatically reassigned to the 
#         category with the highest document count.
#         """
#         input_dir = Path(input_dir)
        
#         if not input_dir.exists():
#             raise FileNotFoundError(f"Input directory not found: {input_dir}")
        
#         pdf_files = list(set(list(input_dir.glob("*.pdf")) + list(input_dir.glob("*.PDF"))))
        
#         if not pdf_files:
#             raise ValueError(f"No PDF files found in {input_dir}")
        
#         logger.info(f"Found {len(pdf_files)} PDF files")
        
#         # ================================================================
#         # STEP 1: CLASSIFY ALL DOCUMENTS
#         # ================================================================
#         results: List[Dict[str, Any]] = []
#         iterator = tqdm(pdf_files, desc="Classifying") if show_progress else pdf_files
        
#         for pdf_file in iterator:
#             result = self.classify(pdf_file)
#             results.append(result)
        
#         # ================================================================
#         # STEP 2: FIND MAJORITY CATEGORY (highest count, excluding UNCLASSIFIED)
#         # ================================================================
#         category_counts = Counter()
#         for r in results:
#             cat = r.get('predicted_category')
#             if cat and cat != 'UNCLASSIFIED' and not r.get('error'):
#                 category_counts[cat] += 1
        
#         if category_counts:
#             majority_category = category_counts.most_common(1)[0][0]
#             logger.info(f"Majority category: '{majority_category}' with {category_counts[majority_category]} documents")
#         else:
#             majority_category = self.class_names[0] if self.class_names else None
#             logger.warning(f"No classified documents, fallback to: '{majority_category}'")
        
#         # ================================================================
#         # STEP 3: REASSIGN ALL UNCLASSIFIED TO MAJORITY CATEGORY
#         # ================================================================
#         originally_unclassified = 0
#         for r in results:
#             if r.get('predicted_category') == 'UNCLASSIFIED' and majority_category:
#                 originally_unclassified += 1
#                 r['was_unclassified'] = True
#                 r['original_prediction'] = 'UNCLASSIFIED'
#                 # >>> KEY CHANGE: Reassign to majority category <<<
#                 r['predicted_category'] = majority_category
#                 logger.debug(f"Reassigned '{r['file_name']}' to '{majority_category}'")
#             else:
#                 r['was_unclassified'] = False
#                 r['original_prediction'] = r.get('predicted_category')
        
#         if originally_unclassified > 0:
#             logger.info(f"Reassigned {originally_unclassified} UNCLASSIFIED documents to '{majority_category}'")
        
#         # ================================================================
#         # STEP 4: BUILD FINAL COUNTS (after reassignment - NO UNCLASSIFIED)
#         # ================================================================
#         final_counts: Dict[str, int] = {}
#         for class_name in self.class_names:
#             final_counts[class_name] = sum(
#                 1 for r in results 
#                 if r.get('predicted_category') == class_name and not r.get('error')
#             )
        
#         # ================================================================
#         # STEP 5: COPY FILES TO OUTPUT DIRECTORY
#         # ================================================================
#         if output_dir:
#             output_dir = Path(output_dir)
#             output_dir.mkdir(parents=True, exist_ok=True)
            
#             if copy_files:
#                 # Create category folders (NO UNCLASSIFIED folder)
#                 for class_name in self.class_names:
#                     (output_dir / class_name).mkdir(exist_ok=True)
#                 (output_dir / 'errors').mkdir(exist_ok=True)
                
#                 for result in results:
#                     src = Path(result['file_path'])
                    
#                     if result.get('error'):
#                         dst_folder = output_dir / 'errors'
#                     else:
#                         # Files go to their (possibly reassigned) category
#                         dst_folder = output_dir / str(result['predicted_category'])
                    
#                     shutil.copy2(src, dst_folder / src.name)
            
#             if generate_report:
#                 report_path = output_dir / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                
#                 with open(report_path, 'w', newline='', encoding='utf-8') as f:
#                     writer = csv.writer(f)
#                     writer.writerow([
#                         'file_name', 'final_category', 'was_unclassified', 
#                         'confidence', 'uncertainty_reason', 'top_predictions', 'error'
#                     ])
                    
#                     for r in results:
#                         top_preds = "; ".join([
#                             f"{p['category']}:{p['probability']:.1%}" 
#                             for p in r.get('top_predictions', [])
#                         ])
                        
#                         writer.writerow([
#                             r['file_name'],
#                             r.get('predicted_category', ''),
#                             r.get('was_unclassified', False),
#                             f"{r['confidence']:.4f}" if r.get('confidence') else '',
#                             r.get('uncertainty_reason', '') or '',
#                             top_preds,
#                             r.get('error', '') or ''
#                         ])
                
#                 logger.info(f"Report saved to {report_path}")
        
#         # ================================================================
#         # STEP 6: BUILD SUMMARY (NO UNCLASSIFIED in by_category)
#         # ================================================================
#         summary: Dict[str, Any] = {
#             'total': len(results),
#             'classified': sum(1 for r in results if r.get('predicted_category') and not r.get('error')),
#             'errors': sum(1 for r in results if r.get('error')),
#             'originally_unclassified': originally_unclassified,
#             'majority_category': majority_category,
#             'by_category': final_counts  # NO 'UNCLASSIFIED' key here
#         }
        
#         return summary
"""
Classifier Module - Handles document classification/inference.
"""

import csv
import json
import shutil
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union, Any
from datetime import datetime
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from .pdf_processor import PDFProcessor
from .text_preprocessor import TextPreprocessor
from .embeddings import SequenceEmbedding
from .model import CNNRNNClassifier

logger = logging.getLogger(__name__)


class DocumentClassifier:
    """Document classification for inference with Out-of-Domain detection."""
    
    def __init__(self,
                 model_path: Union[str, Path],
                 config_path: Union[str, Path] = "config.yaml",
                 confidence_threshold: float = 0.75,      # CHANGED: from 0.0 to 0.75
                 entropy_threshold: float = 0.50,         # NEW: normalized entropy threshold
                 prob_gap_threshold: float = 0.25,        # NEW: probability gap threshold
                 max_logit_threshold: float = 2.5,        # NEW: max logit for OOD detection
                 temperature: float = 1.5):               # NEW: temperature scaling
        
        self.model_path = Path(model_path)
        self.config_path = Path(config_path)
        
        # OOD Detection Thresholds
        self.confidence_threshold = confidence_threshold
        self.entropy_threshold = entropy_threshold
        self.prob_gap_threshold = prob_gap_threshold
        self.max_logit_threshold = max_logit_threshold
        self.temperature = temperature
        
        self._load_config()
        
        self.pdf_processor = PDFProcessor(self.config)
        self.text_preprocessor = TextPreprocessor(self.config)
        self.sequence_embedder = SequenceEmbedding(self.config)
        
        self._load_model()
        
        logger.info(f"Classifier initialized with {len(self.class_names)} classes")
        logger.info(f"OOD Thresholds - Confidence: {confidence_threshold}, Entropy: {entropy_threshold}, "
                    f"ProbGap: {prob_gap_threshold}, MaxLogit: {max_logit_threshold}")
    
    def _load_config(self) -> None:
        """Load configuration."""
        import yaml
        
        if self.config_path.exists():
            with open(self.config_path, 'r') as f:
                self.config = yaml.safe_load(f) or {}
        else:
            self.config = {}
    
    def _load_model(self) -> None:
        """Load trained model and artifacts."""
        model_dir = self.model_path if self.model_path.is_dir() else self.model_path.parent
        
        # Load model config
        config_file = model_dir / 'model_config.json'
        if not config_file.exists():
            raise FileNotFoundError(f"Model config not found: {config_file}")
            
        with open(config_file, 'r') as f:
            model_config = json.load(f)
        
        self.vocab_size: int = model_config['vocab_size']
        self.num_classes: int = model_config['num_classes']
        self.class_names: List[str] = model_config['class_names']
        
        # Load sequence embedder
        self.sequence_embedder.load(model_dir)
        
        # Get saved model config
        saved_config = model_config.get('config', {})
        cnn_config = saved_config.get('cnn', {})
        rnn_config = saved_config.get('rnn', {})
        attention_config = saved_config.get('attention', {})
        classifier_config = saved_config.get('classifier', {})
        
        # Build model
        self.model = CNNRNNClassifier(
            vocab_size=self.vocab_size,
            num_classes=self.num_classes,
            embedding_dim=saved_config.get('embedding_dim', 300),
            cnn_num_filters=cnn_config.get('num_filters', 128),
            cnn_kernel_sizes=cnn_config.get('kernel_sizes', [2, 3, 4, 5]),
            rnn_hidden_size=rnn_config.get('hidden_size', 128),
            rnn_num_layers=rnn_config.get('num_layers', 1),
            rnn_type=rnn_config.get('type', 'gru'),
            use_attention=attention_config.get('enabled', True),
            attention_heads=attention_config.get('heads', 4),
            classifier_hidden_dims=classifier_config.get('hidden_dims', [256, 128]),
            dropout=classifier_config.get('dropout', 0.5)
        )
        
        # Load weights
        model_file = model_dir / 'best_model.pth'
        if not model_file.exists():
            model_file = model_dir / 'final_model.pth'
        
        if not model_file.exists():
            raise FileNotFoundError(f"Model file not found in {model_dir}")
        
        state_dict = torch.load(model_file, map_location='cpu')
        self.model.load_state_dict(state_dict)
        self.model.eval()
        
        logger.info(f"Model loaded from {model_file}")
    
    def _detect_out_of_domain(self, 
                               logits: torch.Tensor, 
                               probs: np.ndarray) -> tuple:
        """
        Detect if document is out-of-domain using multiple metrics.
        
        Returns:
            tuple: (is_out_of_domain, uncertainty_reason, metrics_dict)
        """
        # ================================================================
        # METRIC 1: Max Logit (raw model confidence before softmax)
        # Lower max logit = model hasn't seen similar documents
        # ================================================================
        max_logit = torch.max(logits).item()
        
        # ================================================================
        # METRIC 2: Confidence (max probability after softmax)
        # ================================================================
        confidence = float(np.max(probs))
        
        # ================================================================
        # METRIC 3: Entropy (uncertainty across all classes)
        # High entropy = model equally unsure about all classes
        # ================================================================
        entropy = -np.sum(probs * np.log(probs + 1e-10))
        max_entropy = np.log(len(self.class_names))
        normalized_entropy = entropy / max_entropy  # 0 = certain, 1 = uncertain
        
        # ================================================================
        # METRIC 4: Probability Gap (difference between top 2 predictions)
        # Small gap = model can't decide between classes
        # ================================================================
        sorted_probs = np.sort(probs)[::-1]
        prob_gap = sorted_probs[0] - sorted_probs[1] if len(sorted_probs) > 1 else sorted_probs[0]
        
        # ================================================================
        # METRIC 5: Top-3 Concentration (how much probability in top 3)
        # Low concentration = probability spread across many classes
        # ================================================================
        top3_concentration = np.sum(sorted_probs[:3])
        
        # Store metrics
        metrics = {
            'max_logit': float(max_logit),
            'confidence': float(confidence),
            'normalized_entropy': float(normalized_entropy),
            'prob_gap': float(prob_gap),
            'top3_concentration': float(top3_concentration)
        }
        
        # ================================================================
        # OOD DETECTION LOGIC (Multiple criteria - ANY triggers UNCLASSIFIED)
        # ================================================================
        is_out_of_domain = False
        uncertainty_reason = None
        triggered_reasons = []
        
        # Check 1: Max Logit (most reliable for OOD)
        if max_logit < self.max_logit_threshold:
            triggered_reasons.append(f"Low logit ({max_logit:.2f} < {self.max_logit_threshold})")
        
        # Check 2: Confidence threshold
        if confidence < self.confidence_threshold:
            triggered_reasons.append(f"Low confidence ({confidence:.1%} < {self.confidence_threshold:.1%})")
        
        # Check 3: High entropy
        if normalized_entropy > self.entropy_threshold:
            triggered_reasons.append(f"High entropy ({normalized_entropy:.2f} > {self.entropy_threshold})")
        
        # Check 4: Small probability gap
        if prob_gap < self.prob_gap_threshold:
            triggered_reasons.append(f"Ambiguous (gap {prob_gap:.1%} < {self.prob_gap_threshold:.1%})")
        
        # Check 5: Low top-3 concentration (for multi-class scenarios)
        if len(self.class_names) > 2 and top3_concentration < 0.85:
            triggered_reasons.append(f"Spread predictions (top3: {top3_concentration:.1%})")
        
        # ================================================================
        # DECISION: Mark as OOD if ANY 2 criteria are triggered
        # This reduces false positives while catching true OOD
        # ================================================================
        if len(triggered_reasons) >= 2:
            is_out_of_domain = True
            uncertainty_reason = " | ".join(triggered_reasons[:2])  # Show top 2 reasons
        elif len(triggered_reasons) == 1 and (max_logit < self.max_logit_threshold - 0.5 or 
                                               confidence < self.confidence_threshold - 0.1):
            # Single strong trigger
            is_out_of_domain = True
            uncertainty_reason = triggered_reasons[0]
        
        return is_out_of_domain, uncertainty_reason, metrics
    
    def classify(self, pdf_path: Union[str, Path], top_k: int = 3) -> Dict[str, Any]:
        """Classify a single document with OOD detection."""
        pdf_path = Path(pdf_path)
        
        result: Dict[str, Any] = {
            'file_path': str(pdf_path),
            'file_name': pdf_path.name,
            'predicted_category': None,
            'confidence': 0.0,
            'all_probabilities': {},
            'top_predictions': [],
            'is_uncertain': True,
            'is_out_of_domain': False,
            'uncertainty_reason': None,
            'ood_metrics': {},
            'error': None
        }
        
        try:
            # Extract text
            extraction = self.pdf_processor.extract_text(pdf_path)
            
            if not extraction['success']:
                result['error'] = f"Text extraction failed: {extraction.get('error', 'Unknown')}"
                return result
            
            # Preprocess
            _, tokens = self.text_preprocessor.process(extraction['text'])
            
            if len(tokens) < 10:
                result['error'] = "Document too short after preprocessing"
                return result
            
            # Convert to sequence
            sequence = self.sequence_embedder.texts_to_sequences([tokens])
            
            # Predict with temperature scaling
            with torch.no_grad():
                input_tensor = torch.LongTensor(sequence)
                logits = self.model(input_tensor)
                
                # Apply temperature scaling for better calibration
                scaled_logits = logits / self.temperature
                probs = F.softmax(scaled_logits, dim=-1).squeeze().numpy()
            
            # Get predictions
            predicted_idx = int(np.argmax(probs))
            confidence = float(probs[predicted_idx])
            
            # ================================================================
            # OUT-OF-DOMAIN DETECTION
            # ================================================================
            is_out_of_domain, uncertainty_reason, ood_metrics = self._detect_out_of_domain(
                logits.squeeze(), probs
            )
            
            # Set final category
            if is_out_of_domain:
                result['predicted_category'] = "UNCLASSIFIED"
                result['is_out_of_domain'] = True
                result['uncertainty_reason'] = uncertainty_reason
                result['is_uncertain'] = True
            else:
                result['predicted_category'] = self.class_names[predicted_idx]
                result['is_uncertain'] = False
                result['is_out_of_domain'] = False
            
            result['confidence'] = confidence
            result['ood_metrics'] = ood_metrics
            
            # All probabilities
            result['all_probabilities'] = {
                self.class_names[i]: float(probs[i])
                for i in range(len(self.class_names))
            }
            
            # Top-k predictions (what model thinks, even if marked UNCLASSIFIED)
            top_indices = np.argsort(probs)[::-1][:top_k]
            result['top_predictions'] = [
                {'category': self.class_names[i], 'probability': float(probs[i])}
                for i in top_indices
            ]
            
            # Add suggested category for UNCLASSIFIED (for manual review)
            if is_out_of_domain:
                result['suggested_category'] = self.class_names[predicted_idx]
                result['suggested_confidence'] = confidence
            
        except Exception as e:
            result['error'] = str(e)
            logger.error(f"Classification error: {e}")
        
        return result
    
    def classify_folder(self,
                        input_dir: Union[str, Path],
                        output_dir: Optional[Union[str, Path]] = None,
                        copy_files: bool = True,
                        generate_report: bool = True,
                        show_progress: bool = True) -> Dict[str, Any]:
        """Classify all PDFs in a folder."""
        input_dir = Path(input_dir)
        
        if not input_dir.exists():
            raise FileNotFoundError(f"Input directory not found: {input_dir}")
        
        # Find PDFs
        pdf_files = list(set(list(input_dir.glob("*.pdf")) + list(input_dir.glob("*.PDF"))))
        
        if not pdf_files:
            raise ValueError(f"No PDF files found in {input_dir}")
        
        logger.info(f"Found {len(pdf_files)} PDF files")
        
        # Classify
        results: List[Dict[str, Any]] = []
        iterator = tqdm(pdf_files, desc="Classifying") if show_progress else pdf_files
        
        for pdf_file in iterator:
            result = self.classify(pdf_file)
            results.append(result)
        
        # Organize output
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            if copy_files:
                # Create folders for each category + UNCLASSIFIED + errors
                for class_name in self.class_names:
                    (output_dir / class_name).mkdir(exist_ok=True)
                (output_dir / 'UNCLASSIFIED').mkdir(exist_ok=True)
                (output_dir / 'errors').mkdir(exist_ok=True)
                
                for result in results:
                    src = Path(result['file_path'])
                    
                    if result['error']:
                        dst_folder = output_dir / 'errors'
                    elif result['is_out_of_domain'] or result['predicted_category'] == 'UNCLASSIFIED':
                        dst_folder = output_dir / 'UNCLASSIFIED'
                    else:
                        dst_folder = output_dir / str(result['predicted_category'])
                    
                    shutil.copy2(src, dst_folder / src.name)
            
            if generate_report:
                report_path = output_dir / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                
                with open(report_path, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        'file_name', 'predicted_category', 'confidence', 
                        'is_out_of_domain', 'uncertainty_reason', 
                        'max_logit', 'entropy', 'prob_gap',
                        'suggested_category', 'top_predictions', 'error'
                    ])
                    
                    for r in results:
                        # Format top predictions
                        top_preds = "; ".join([
                            f"{p['category']}:{p['probability']:.1%}" 
                            for p in r.get('top_predictions', [])
                        ])
                        
                        # Get OOD metrics
                        metrics = r.get('ood_metrics', {})
                        
                        writer.writerow([
                            r['file_name'],
                            r['predicted_category'] or '',
                            f"{r['confidence']:.4f}" if r['confidence'] else '',
                            r.get('is_out_of_domain', False),
                            r.get('uncertainty_reason', '') or '',
                            f"{metrics.get('max_logit', 0):.2f}",
                            f"{metrics.get('normalized_entropy', 0):.2f}",
                            f"{metrics.get('prob_gap', 0):.2f}",
                            r.get('suggested_category', ''),
                            top_preds,
                            r['error'] or ''
                        ])
                
                logger.info(f"Report saved to {report_path}")
        
        # Summary
        summary: Dict[str, Any] = {
            'total': len(results),
            'classified': sum(1 for r in results if r['predicted_category'] and r['predicted_category'] != 'UNCLASSIFIED' and not r['error']),
            'unclassified': sum(1 for r in results if r['predicted_category'] == 'UNCLASSIFIED'),
            'errors': sum(1 for r in results if r['error']),
            'by_category': {},
            'ood_detection_stats': {
                'avg_max_logit_classified': 0.0,
                'avg_max_logit_unclassified': 0.0
            }
        }
        
        # Count by category
        for class_name in self.class_names:
            summary['by_category'][class_name] = sum(
                1 for r in results 
                if r['predicted_category'] == class_name
            )
        
        # Add UNCLASSIFIED count
        summary['by_category']['UNCLASSIFIED'] = summary['unclassified']
        summary['by_category']['errors'] = summary['errors']
        
        # Calculate OOD stats for threshold tuning
        classified_logits = [r['ood_metrics'].get('max_logit', 0) for r in results 
                           if r['predicted_category'] != 'UNCLASSIFIED' and not r['error']]
        unclassified_logits = [r['ood_metrics'].get('max_logit', 0) for r in results 
                              if r['predicted_category'] == 'UNCLASSIFIED']
        
        if classified_logits:
            summary['ood_detection_stats']['avg_max_logit_classified'] = np.mean(classified_logits)
        if unclassified_logits:
            summary['ood_detection_stats']['avg_max_logit_unclassified'] = np.mean(unclassified_logits)
        
        return summary
    
    def calibrate_thresholds(self, 
                             known_docs_dir: Union[str, Path],
                             unknown_docs_dir: Union[str, Path]) -> Dict[str, float]:
        """
        Calibrate OOD thresholds using known and unknown document sets.
        
        Args:
            known_docs_dir: Directory with documents from trained classes
            unknown_docs_dir: Directory with documents from unknown classes
            
        Returns:
            Suggested threshold values
        """
        logger.info("Calibrating OOD thresholds...")
        
        known_metrics = []
        unknown_metrics = []
        
        # Process known documents
        known_dir = Path(known_docs_dir)
        for pdf_file in known_dir.glob("**/*.pdf"):
            result = self.classify(pdf_file)
            if not result['error']:
                known_metrics.append(result['ood_metrics'])
        
        # Process unknown documents
        unknown_dir = Path(unknown_docs_dir)
        for pdf_file in unknown_dir.glob("**/*.pdf"):
            result = self.classify(pdf_file)
            if not result['error']:
                unknown_metrics.append(result['ood_metrics'])
        
        if not known_metrics or not unknown_metrics:
            logger.warning("Not enough documents for calibration")
            return {}
        
        # Calculate suggested thresholds (midpoint between known and unknown)
        known_logits = [m['max_logit'] for m in known_metrics]
        unknown_logits = [m['max_logit'] for m in unknown_metrics]
        
        known_conf = [m['confidence'] for m in known_metrics]
        unknown_conf = [m['confidence'] for m in unknown_metrics]
        
        known_entropy = [m['normalized_entropy'] for m in known_metrics]
        unknown_entropy = [m['normalized_entropy'] for m in unknown_metrics]
        
        suggested = {
            'max_logit_threshold': (np.percentile(known_logits, 10) + np.percentile(unknown_logits, 90)) / 2,
            'confidence_threshold': (np.percentile(known_conf, 10) + np.percentile(unknown_conf, 90)) / 2,
            'entropy_threshold': (np.percentile(known_entropy, 90) + np.percentile(unknown_entropy, 10)) / 2,
        }
        
        logger.info(f"Suggested thresholds: {suggested}")
        logger.info(f"Known docs - avg logit: {np.mean(known_logits):.2f}, avg conf: {np.mean(known_conf):.2%}")
        logger.info(f"Unknown docs - avg logit: {np.mean(unknown_logits):.2f}, avg conf: {np.mean(unknown_conf):.2%}")
        
        return suggested