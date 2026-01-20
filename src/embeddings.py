"""
Embeddings Module - Word embeddings and sequence conversion.
"""

import json
import logging
import pickle
from pathlib import Path
from typing import List, Dict, Optional, Union
from collections import Counter

import numpy as np

logger = logging.getLogger(__name__)


class SequenceEmbedding:
    """Handles vocabulary building and sequence conversion."""
    
    def __init__(self, config: dict):
        self.config = config.get('embeddings', {})
        
        self.embedding_dim = self.config.get('dimension', 300)
        self.max_vocab_size = self.config.get('max_vocab_size', 50000)
        self.min_freq = self.config.get('min_frequency', 1)
        self.max_seq_length = self.config.get('max_sequence_length', 512)
        
        # Special tokens
        self.pad_token = '<PAD>'
        self.unk_token = '<UNK>'
        
        # Vocabulary
        self.word_to_idx: Dict[str, int] = {}
        self.idx_to_word: Dict[int, str] = {}
        self.word_counts: Dict[str, int] = {}
        
        # Embedding matrix
        self.embedding_matrix: Optional[np.ndarray] = None
        
        # Word2Vec model
        self.w2v_model = None
    
    def build_vocabulary(self, tokenized_texts: List[List[str]]) -> None:
        """Build vocabulary from tokenized texts."""
        logger.info("Building vocabulary...")
        
        # Count words
        word_counts: Counter = Counter()
        for tokens in tokenized_texts:
            word_counts.update(tokens)
        
        self.word_counts = dict(word_counts)
        
        # Filter by frequency
        filtered_words = [
            word for word, count in word_counts.most_common()
            if count >= self.min_freq
        ]
        
        # Limit vocabulary size
        if len(filtered_words) > self.max_vocab_size - 2:  # -2 for special tokens
            filtered_words = filtered_words[:self.max_vocab_size - 2]
        
        # Build mappings
        self.word_to_idx = {self.pad_token: 0, self.unk_token: 1}
        
        for idx, word in enumerate(filtered_words, start=2):
            self.word_to_idx[word] = idx
        
        self.idx_to_word = {idx: word for word, idx in self.word_to_idx.items()}
        
        logger.info(f"Vocabulary size: {len(self.word_to_idx)}")
    
    def train_word2vec(self, tokenized_texts: List[List[str]]) -> None:
        """Train Word2Vec model for embedding initialization."""
        logger.info("Training Word2Vec for embedding matrix...")
        
        try:
            from gensim.models import Word2Vec
            
            self.w2v_model = Word2Vec(
                sentences=tokenized_texts,
                vector_size=self.embedding_dim,
                window=5,
                min_count=1,
                workers=4,
                sg=1,  # Skip-gram
                epochs=10
            )
            
            # Build embedding matrix
            vocab_size = len(self.word_to_idx)
            self.embedding_matrix = np.random.uniform(
                -0.25, 0.25, (vocab_size, self.embedding_dim)
            ).astype(np.float32)
            
            # Set padding to zeros
            self.embedding_matrix[0] = np.zeros(self.embedding_dim)
            
            # Fill with Word2Vec vectors
            found = 0
            for word, idx in self.word_to_idx.items():
                if word in self.w2v_model.wv:
                    self.embedding_matrix[idx] = self.w2v_model.wv[word]
                    found += 1
            
            logger.info(f"Embedding matrix: {found}/{vocab_size} words found in Word2Vec")
            
        except ImportError:
            logger.warning("gensim not installed, using random embeddings")
            vocab_size = len(self.word_to_idx)
            self.embedding_matrix = np.random.uniform(
                -0.25, 0.25, (vocab_size, self.embedding_dim)
            ).astype(np.float32)
            self.embedding_matrix[0] = np.zeros(self.embedding_dim)
    
    def texts_to_sequences(self, tokenized_texts: List[List[str]]) -> np.ndarray:
        """Convert tokenized texts to padded sequences."""
        sequences = []
        
        for tokens in tokenized_texts:
            seq = [
                self.word_to_idx.get(token, self.word_to_idx[self.unk_token])
                for token in tokens
            ]
            sequences.append(seq)
        
        # Pad sequences
        padded = np.zeros((len(sequences), self.max_seq_length), dtype=np.int64)
        
        for i, seq in enumerate(sequences):
            length = min(len(seq), self.max_seq_length)
            padded[i, :length] = seq[:length]
        
        return padded
    
    def get_embedding_matrix(self) -> Optional[np.ndarray]:
        """Get the embedding matrix."""
        return self.embedding_matrix
    
    def save(self, model_dir: Union[str, Path]) -> None:
        """Save embeddings to directory."""
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save vocabulary
        with open(model_dir / 'vocabulary.json', 'w') as f:
            json.dump(self.word_to_idx, f)
        
        # Save embedding matrix
        if self.embedding_matrix is not None:
            np.save(model_dir / 'embedding_matrix.npy', self.embedding_matrix)
        
        # Save config
        config = {
            'embedding_dim': self.embedding_dim,
            'max_vocab_size': self.max_vocab_size,
            'min_freq': self.min_freq,
            'max_seq_length': self.max_seq_length,
        }
        with open(model_dir / 'embedding_config.json', 'w') as f:
            json.dump(config, f)
        
        logger.info(f"Embeddings saved to {model_dir}")
    
    def load(self, model_dir: Union[str, Path]) -> None:
        """Load embeddings from directory."""
        model_dir = Path(model_dir)
        
        # Load vocabulary
        with open(model_dir / 'vocabulary.json', 'r') as f:
            self.word_to_idx = json.load(f)
        
        self.idx_to_word = {int(idx): word for word, idx in self.word_to_idx.items()}
        
        # Load embedding matrix
        embedding_path = model_dir / 'embedding_matrix.npy'
        if embedding_path.exists():
            self.embedding_matrix = np.load(embedding_path)
        
        # Load config
        config_path = model_dir / 'embedding_config.json'
        if config_path.exists():
            with open(config_path, 'r') as f:
                config = json.load(f)
            self.embedding_dim = config.get('embedding_dim', 300)
            self.max_seq_length = config.get('max_seq_length', 512)
        
        logger.info(f"Embeddings loaded from {model_dir}")
