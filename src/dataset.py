"""
Dataset Module - Handles loading and preparing document datasets.
"""

import json
import pickle
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union
from collections import Counter

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

from .pdf_processor import PDFProcessor
from .text_preprocessor import TextPreprocessor, TextAugmenter
from .embeddings import SequenceEmbedding

logger = logging.getLogger(__name__)


class DocumentDataset(Dataset):
    """PyTorch Dataset for document classification."""
    
    def __init__(self, 
                 sequences: np.ndarray, 
                 labels: np.ndarray,
                 texts: Optional[List[str]] = None,
                 file_paths: Optional[List[str]] = None):
        self.sequences = torch.LongTensor(sequences)
        self.labels = torch.LongTensor(labels)
        self.texts = texts
        self.file_paths = file_paths
        
    def __len__(self) -> int:
        return len(self.labels)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.sequences[idx], self.labels[idx]


class DatasetLoader:
    """Loads and prepares datasets from folder structure."""
    
    def __init__(self, config: dict):
        self.config = config
        
        self.pdf_processor = PDFProcessor(config)
        self.text_preprocessor = TextPreprocessor(config)
        self.text_augmenter = TextAugmenter(config)
        self.sequence_embedder = SequenceEmbedding(config)
        
        self.label_encoder = LabelEncoder()
        
        train_config = config.get('training', {})
        self.validation_split = train_config.get('validation_split', 0.15)
        self.test_split = train_config.get('test_split', 0.15)
        self.batch_size = train_config.get('batch_size', 8)
        self.min_seq_length = train_config.get('min_seq_length', 10)
        
        self.raw_data: List[Dict] = []
        self.categories: List[str] = []
        self.is_prepared = False
        
    def load_from_folder(self, data_dir: Union[str, Path], show_progress: bool = True) -> 'DatasetLoader':
        """Load documents from folder structure."""
        data_dir = Path(data_dir)
        
        if not data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {data_dir}")
        
        logger.info("=" * 60)
        logger.info("LOADING TRAINING DATA")
        logger.info("=" * 60)
        logger.info(f"Data directory: {data_dir}")
        
        # Get categories
        self.categories = sorted([
            d.name for d in data_dir.iterdir() 
            if d.is_dir() and not d.name.startswith('.')
        ])
        
        if not self.categories:
            raise ValueError(f"No category subdirectories found in {data_dir}")
        
        logger.info(f"\nFound {len(self.categories)} categories:")
        for cat in self.categories:
            cat_dir = data_dir / cat
            pdf_count = len(list(cat_dir.glob("*.pdf"))) + len(list(cat_dir.glob("*.PDF")))
            logger.info(f"  - {cat}: {pdf_count} PDF files")
        
        self.raw_data = []
        stats = {'total': 0, 'success': 0, 'failed': 0}
        
        for category in self.categories:
            category_dir = data_dir / category
            pdf_files = list(set(list(category_dir.glob("*.pdf")) + list(category_dir.glob("*.PDF"))))
            
            if not pdf_files:
                continue
            
            stats['total'] += len(pdf_files)
            
            desc = f"Loading {category}"
            iterator = tqdm(pdf_files, desc=desc, leave=True) if show_progress else pdf_files
            
            for pdf_file in iterator:
                result = self.pdf_processor.extract_text(pdf_file)
                
                if result['success'] and result['text'].strip():
                    self.raw_data.append({
                        'file_path': str(pdf_file),
                        'file_name': pdf_file.name,
                        'category': category,
                        'raw_text': result['text'],
                        'pages': result['pages'],
                        'extraction_method': result['method']
                    })
                    stats['success'] += 1
                else:
                    stats['failed'] += 1
            
            logger.info(f"  {category}: {stats['success']} loaded")
        
        logger.info("=" * 60)
        logger.info(f"Total: {stats['total']}, Success: {stats['success']}, Failed: {stats['failed']}")
        logger.info("=" * 60)
        
        if not self.raw_data:
            raise ValueError("No documents could be loaded.")
        
        return self
    
    def prepare(self, show_progress: bool = True) -> 'DatasetLoader':
        """Prepare data for training."""
        if not self.raw_data:
            raise ValueError("No data loaded. Call load_from_folder() first.")
        
        logger.info("\nPREPARING DATA FOR TRAINING")
        
        # Step 1: Preprocess texts
        logger.info("Step 1/4: Preprocessing texts...")
        tokenized_texts: List[List[str]] = []
        valid_indices: List[int] = []
        
        iterator = tqdm(self.raw_data, desc="Preprocessing") if show_progress else self.raw_data
        
        for idx, doc in enumerate(iterator):
            preprocessed, tokens = self.text_preprocessor.process(doc['raw_text'])
            
            if len(tokens) >= self.min_seq_length:
                tokenized_texts.append(tokens)
                valid_indices.append(idx)
                doc['preprocessed_text'] = preprocessed
                doc['tokens'] = tokens
        
        self.raw_data = [self.raw_data[i] for i in valid_indices]
        logger.info(f"  Documents after filtering: {len(self.raw_data)}")
        
        if not self.raw_data:
            raise ValueError("All documents were filtered out.")
        
        # Step 2: Encode labels
        logger.info("Step 2/4: Encoding labels...")
        labels = [doc['category'] for doc in self.raw_data]
        self.label_encoder.fit(labels)
        encoded_labels = self.label_encoder.transform(labels)
        
        for doc, label in zip(self.raw_data, encoded_labels):
            doc['label'] = int(label)
        
        logger.info(f"  Classes: {list(self.label_encoder.classes_)}")
        
        # Step 3: Build vocabulary and embeddings
        logger.info("Step 3/4: Building vocabulary...")
        self.sequence_embedder.build_vocabulary(tokenized_texts)
        self.sequence_embedder.train_word2vec(tokenized_texts)
        
        # Step 4: Convert to sequences
        logger.info("Step 4/4: Converting to sequences...")
        sequences = self.sequence_embedder.texts_to_sequences(tokenized_texts)
        
        for doc, seq in zip(self.raw_data, sequences):
            doc['sequence'] = seq
        
        self.is_prepared = True
        logger.info(f"\nDATA PREPARATION COMPLETE! Total documents: {len(self.raw_data)}")
        
        return self
    
    def get_splits(self, random_state: int = 42) -> Tuple[DocumentDataset, DocumentDataset, DocumentDataset]:
        """Split data into train, validation, and test sets."""
        if not self.is_prepared:
            raise ValueError("Data not prepared. Call prepare() first.")
        
        sequences = np.array([doc['sequence'] for doc in self.raw_data])
        labels = np.array([doc['label'] for doc in self.raw_data])
        texts = [doc['preprocessed_text'] for doc in self.raw_data]
        file_paths = [doc['file_path'] for doc in self.raw_data]
        
        # Split
        indices = list(range(len(labels)))
        
        train_val_idx, test_idx = train_test_split(
            indices, test_size=self.test_split, random_state=random_state, stratify=labels
        )
        
        train_idx, val_idx = train_test_split(
            train_val_idx, 
            test_size=self.validation_split / (1 - self.test_split),
            random_state=random_state,
            stratify=labels[train_val_idx]
        )
        
        train_dataset = DocumentDataset(
            sequences[train_idx], labels[train_idx],
            [texts[i] for i in train_idx], [file_paths[i] for i in train_idx]
        )
        
        val_dataset = DocumentDataset(
            sequences[val_idx], labels[val_idx],
            [texts[i] for i in val_idx], [file_paths[i] for i in val_idx]
        )
        
        test_dataset = DocumentDataset(
            sequences[test_idx], labels[test_idx],
            [texts[i] for i in test_idx], [file_paths[i] for i in test_idx]
        )
        
        logger.info(f"Data split: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}")
        
        return train_dataset, val_dataset, test_dataset
    
    def get_data_loaders(self, random_state: int = 42) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """Get DataLoaders for train, validation, and test sets."""
        train_dataset, val_dataset, test_dataset = self.get_splits(random_state)
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,
            drop_last=len(train_dataset) > self.batch_size
        )
        
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=0)
        test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=0)
        
        return train_loader, val_loader, test_loader
    
    def get_num_classes(self) -> int:
        return len(self.categories)
    
    def get_class_names(self) -> List[str]:
        return list(self.label_encoder.classes_)
    
    def get_embedding_matrix(self) -> Optional[np.ndarray]:
        return self.sequence_embedder.get_embedding_matrix()
    
    def get_vocab_size(self) -> int:
        return len(self.sequence_embedder.word_to_idx)
    
    def save(self, model_dir: Union[str, Path]) -> None:
        """Save dataset state for inference."""
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        
        with open(model_dir / 'label_encoder.pkl', 'wb') as f:
            pickle.dump(self.label_encoder, f)
        
        self.sequence_embedder.save(model_dir)
        
        with open(model_dir / 'categories.json', 'w') as f:
            json.dump(self.categories, f)
    
    def load(self, model_dir: Union[str, Path]) -> 'DatasetLoader':
        """Load dataset state for inference."""
        model_dir = Path(model_dir)
        
        with open(model_dir / 'label_encoder.pkl', 'rb') as f:
            self.label_encoder = pickle.load(f)
        
        self.sequence_embedder.load(model_dir)
        
        with open(model_dir / 'categories.json', 'r') as f:
            self.categories = json.load(f)
        
        self.is_prepared = True
        return self
