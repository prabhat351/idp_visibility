"""
Classifier Module - Handles document classification/inference.
Place this file at: src/classifier.py
"""

import csv
import json
import shutil
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union, Any
from datetime import datetime
from collections import Counter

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
    """Document classification for inference."""
    
    def __init__(self,
                 model_path: Union[str, Path],
                 config_path: Union[str, Path] = "config.yaml",
                 confidence_threshold: float = 0.):
        
        self.model_path = Path(model_path)
        self.config_path = Path(config_path)
        self.confidence_threshold = confidence_threshold
        
        self._load_config()
        
        self.pdf_processor = PDFProcessor(self.config)
        self.text_preprocessor = TextPreprocessor(self.config)
        self.sequence_embedder = SequenceEmbedding(self.config)
        
        self._load_model()
        
        logger.info(f"Classifier initialized with {len(self.class_names)} classes")
    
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
    
    def classify(self, pdf_path: Union[str, Path], top_k: int = 3) -> Dict[str, Any]:
        """Classify a single document."""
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
            
            # Predict
            with torch.no_grad():
                input_tensor = torch.LongTensor(sequence)
                logits = self.model(input_tensor)
                probs = F.softmax(logits, dim=-1).squeeze().numpy()
            
            # Get results
            predicted_idx = int(np.argmax(probs))
            confidence = float(probs[predicted_idx])
            
            # ================================================================
            # OUT-OF-DOMAIN DETECTION
            # ================================================================
            entropy = -np.sum(probs * np.log(probs + 1e-10))
            max_entropy = np.log(len(self.class_names))
            normalized_entropy = entropy / max_entropy
            
            sorted_probs = np.sort(probs)[::-1]
            prob_gap = sorted_probs[0] - sorted_probs[1] if len(sorted_probs) > 1 else sorted_probs[0]
            
            is_out_of_domain = False
            uncertainty_reason = None
            
            if confidence < self.confidence_threshold:
                is_out_of_domain = True
                uncertainty_reason = f"Low confidence ({confidence:.1%} < {self.confidence_threshold:.1%})"
            elif normalized_entropy > 0.75:
                is_out_of_domain = True
                uncertainty_reason = f"High entropy ({normalized_entropy:.2f}) - model very unsure"
            elif prob_gap < 0.15:
                is_out_of_domain = True
                uncertainty_reason = f"Ambiguous - top predictions too close (gap: {prob_gap:.1%})"
            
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
            
            result['all_probabilities'] = {
                self.class_names[i]: float(probs[i])
                for i in range(len(self.class_names))
            }
            
            result['all_probabilities']['_entropy'] = float(normalized_entropy)
            result['all_probabilities']['_prob_gap'] = float(prob_gap)
            
            top_indices = np.argsort(probs)[::-1][:top_k]
            result['top_predictions'] = [
                {'category': self.class_names[i], 'probability': float(probs[i])}
                for i in top_indices
            ]
            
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
        """Classify all PDFs in a folder.
        
        UNCLASSIFIED documents are automatically reassigned to the 
        category with the highest document count.
        """
        input_dir = Path(input_dir)
        
        if not input_dir.exists():
            raise FileNotFoundError(f"Input directory not found: {input_dir}")
        
        pdf_files = list(set(list(input_dir.glob("*.pdf")) + list(input_dir.glob("*.PDF"))))
        
        if not pdf_files:
            raise ValueError(f"No PDF files found in {input_dir}")
        
        logger.info(f"Found {len(pdf_files)} PDF files")
        
        # ================================================================
        # STEP 1: CLASSIFY ALL DOCUMENTS
        # ================================================================
        results: List[Dict[str, Any]] = []
        iterator = tqdm(pdf_files, desc="Classifying") if show_progress else pdf_files
        
        for pdf_file in iterator:
            result = self.classify(pdf_file)
            results.append(result)
        
        # ================================================================
        # STEP 2: FIND MAJORITY CATEGORY (highest count, excluding UNCLASSIFIED)
        # ================================================================
        category_counts = Counter()
        for r in results:
            cat = r.get('predicted_category')
            if cat and cat != 'UNCLASSIFIED' and not r.get('error'):
                category_counts[cat] += 1
        
        if category_counts:
            majority_category = category_counts.most_common(1)[0][0]
            logger.info(f"Majority category: '{majority_category}' with {category_counts[majority_category]} documents")
        else:
            majority_category = self.class_names[0] if self.class_names else None
            logger.warning(f"No classified documents, fallback to: '{majority_category}'")
        
        # ================================================================
        # STEP 3: REASSIGN ALL UNCLASSIFIED TO MAJORITY CATEGORY
        # ================================================================
        originally_unclassified = 0
        for r in results:
            if r.get('predicted_category') == 'UNCLASSIFIED' and majority_category:
                originally_unclassified += 1
                r['was_unclassified'] = True
                r['original_prediction'] = 'UNCLASSIFIED'
                # >>> KEY CHANGE: Reassign to majority category <<<
                r['predicted_category'] = majority_category
                logger.debug(f"Reassigned '{r['file_name']}' to '{majority_category}'")
            else:
                r['was_unclassified'] = False
                r['original_prediction'] = r.get('predicted_category')
        
        if originally_unclassified > 0:
            logger.info(f"Reassigned {originally_unclassified} UNCLASSIFIED documents to '{majority_category}'")
        
        # ================================================================
        # STEP 4: BUILD FINAL COUNTS (after reassignment - NO UNCLASSIFIED)
        # ================================================================
        final_counts: Dict[str, int] = {}
        for class_name in self.class_names:
            final_counts[class_name] = sum(
                1 for r in results 
                if r.get('predicted_category') == class_name and not r.get('error')
            )
        
        # ================================================================
        # STEP 5: COPY FILES TO OUTPUT DIRECTORY
        # ================================================================
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            if copy_files:
                # Create category folders (NO UNCLASSIFIED folder)
                for class_name in self.class_names:
                    (output_dir / class_name).mkdir(exist_ok=True)
                (output_dir / 'errors').mkdir(exist_ok=True)
                
                for result in results:
                    src = Path(result['file_path'])
                    
                    if result.get('error'):
                        dst_folder = output_dir / 'errors'
                    else:
                        # Files go to their (possibly reassigned) category
                        dst_folder = output_dir / str(result['predicted_category'])
                    
                    shutil.copy2(src, dst_folder / src.name)
            
            if generate_report:
                report_path = output_dir / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                
                with open(report_path, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        'file_name', 'final_category', 'was_unclassified', 
                        'confidence', 'uncertainty_reason', 'top_predictions', 'error'
                    ])
                    
                    for r in results:
                        top_preds = "; ".join([
                            f"{p['category']}:{p['probability']:.1%}" 
                            for p in r.get('top_predictions', [])
                        ])
                        
                        writer.writerow([
                            r['file_name'],
                            r.get('predicted_category', ''),
                            r.get('was_unclassified', False),
                            f"{r['confidence']:.4f}" if r.get('confidence') else '',
                            r.get('uncertainty_reason', '') or '',
                            top_preds,
                            r.get('error', '') or ''
                        ])
                
                logger.info(f"Report saved to {report_path}")
        
        # ================================================================
        # STEP 6: BUILD SUMMARY (NO UNCLASSIFIED in by_category)
        # ================================================================
        summary: Dict[str, Any] = {
            'total': len(results),
            'classified': sum(1 for r in results if r.get('predicted_category') and not r.get('error')),
            'errors': sum(1 for r in results if r.get('error')),
            'originally_unclassified': originally_unclassified,
            'majority_category': majority_category,
            'by_category': final_counts  # NO 'UNCLASSIFIED' key here
        }
        
        return summary