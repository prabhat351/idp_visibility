"""
Model Module - CNN-RNN Hybrid Architecture for Document Classification.
"""

import math
import logging
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

logger = logging.getLogger(__name__)


class Attention(nn.Module):
    """Self-attention mechanism for sequence modeling."""
    
    def __init__(self, hidden_size: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        assert hidden_size % num_heads == 0, "hidden_size must be divisible by num_heads"
        
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.out = nn.Linear(hidden_size, hidden_size)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)
        
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        batch_size, seq_len, _ = x.size()
        
        Q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        context = torch.matmul(attn_weights, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        
        return self.out(context)


class TextCNN(nn.Module):
    """1D CNN for capturing local n-gram patterns."""
    
    def __init__(self, 
                 embedding_dim: int,
                 num_filters: int = 128,
                 kernel_sizes: Optional[List[int]] = None,
                 dropout: float = 0.5):
        super().__init__()
        
        if kernel_sizes is None:
            kernel_sizes = [2, 3, 4, 5]
        
        self.kernel_sizes = kernel_sizes
        self.convs = nn.ModuleList()
        
        for k in kernel_sizes:
            # Use padding = k-1 to ensure output >= input length
            conv = nn.Conv1d(
                in_channels=embedding_dim,
                out_channels=num_filters,
                kernel_size=k,
                padding=k - 1
            )
            self.convs.append(conv)
        
        self.dropout = nn.Dropout(dropout)
        self.output_dim = num_filters * len(kernel_sizes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, embedding_dim)
        x = x.transpose(1, 2)  # (batch, embedding_dim, seq_len)
        seq_len = x.size(2)
        
        conv_outputs = []
        for conv in self.convs:
            c = F.relu(conv(x))
            # Trim to exact sequence length
            c = c[:, :, :seq_len]
            conv_outputs.append(c)
        
        x = torch.cat(conv_outputs, dim=1)
        x = x.transpose(1, 2)  # (batch, seq_len, output_dim)
        
        return self.dropout(x)


class BiRNN(nn.Module):
    """Bidirectional RNN (GRU or LSTM) for sequence modeling."""
    
    def __init__(self,
                 input_size: int,
                 hidden_size: int = 128,
                 num_layers: int = 1,
                 rnn_type: str = 'gru',
                 dropout: float = 0.3,
                 bidirectional: bool = True):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        
        rnn_class = nn.GRU if rnn_type.lower() == 'gru' else nn.LSTM
        
        self.rnn = rnn_class(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        self.output_dim = hidden_size * self.num_directions
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        output, hidden = self.rnn(x)
        
        if isinstance(hidden, tuple):  # LSTM
            hidden = hidden[0]
        
        return output, hidden


# class CNNRNNClassifier(nn.Module):
#     """Hybrid CNN-RNN model for document classification."""
    
#     def __init__(self,
#                  vocab_size: int,
#                  num_classes: int,
#                  embedding_dim: int = 300,
#                  embedding_matrix: Optional[np.ndarray] = None,
#                  freeze_embeddings: bool = False,
#                  cnn_num_filters: int = 128,
#                  cnn_kernel_sizes: Optional[List[int]] = None,
#                  rnn_hidden_size: int = 128,
#                  rnn_num_layers: int = 1,
#                  rnn_type: str = 'gru',
#                  use_attention: bool = True,
#                  attention_heads: int = 4,
#                  classifier_hidden_dims: Optional[List[int]] = None,
#                  dropout: float = 0.5):
#         super().__init__()
        
#         if cnn_kernel_sizes is None:
#             cnn_kernel_sizes = [2, 3, 4, 5]
#         if classifier_hidden_dims is None:
#             classifier_hidden_dims = [256, 128]
        
#         self.vocab_size = vocab_size
#         self.num_classes = num_classes
#         self.embedding_dim = embedding_dim
#         self.use_attention = use_attention
        
#         # Embedding layer
#         self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
#         if embedding_matrix is not None:
#             self.embedding.weight.data.copy_(torch.FloatTensor(embedding_matrix))
#             if freeze_embeddings:
#                 self.embedding.weight.requires_grad = False
        
#         self.embed_dropout = nn.Dropout(dropout)
        
#         # CNN layer
#         self.cnn = TextCNN(
#             embedding_dim=embedding_dim,
#             num_filters=cnn_num_filters,
#             kernel_sizes=cnn_kernel_sizes,
#             dropout=dropout
#         )
        
#         # RNN layer
#         self.rnn = BiRNN(
#             input_size=self.cnn.output_dim,
#             hidden_size=rnn_hidden_size,
#             num_layers=rnn_num_layers,
#             rnn_type=rnn_type,
#             dropout=dropout,
#             bidirectional=True
#         )
        
#         # Attention layer
#         if use_attention:
#             self.attention = Attention(
#                 hidden_size=self.rnn.output_dim,
#                 num_heads=attention_heads,
#                 dropout=dropout
#             )
        
#         # Classification head
#         classifier_input_dim = self.rnn.output_dim
        
#         layers: List[nn.Module] = []
#         prev_dim = classifier_input_dim
        
#         for hidden_dim in classifier_hidden_dims:
#             layers.extend([
#                 nn.Linear(prev_dim, hidden_dim),
#                 nn.ReLU(),
#                 nn.Dropout(dropout)
#             ])
#             prev_dim = hidden_dim
        
#         layers.append(nn.Linear(prev_dim, num_classes))
        
#         self.classifier = nn.Sequential(*layers)
        
#         self._init_weights()
        
#         logger.info(f"Model initialized: vocab_size={vocab_size}, num_classes={num_classes}")
#         logger.info(f"  CNN: {cnn_num_filters} filters, kernels={cnn_kernel_sizes}")
#         logger.info(f"  RNN: {rnn_type.upper()}, hidden={rnn_hidden_size}, layers={rnn_num_layers}")
#         logger.info(f"  Attention: {'enabled' if use_attention else 'disabled'}")
        
#     def _init_weights(self) -> None:
#         for module in self.modules():
#             if isinstance(module, nn.Linear):
#                 nn.init.xavier_uniform_(module.weight)
#                 if module.bias is not None:
#                     nn.init.zeros_(module.bias)
#             elif isinstance(module, nn.Conv1d):
#                 nn.init.kaiming_uniform_(module.weight, nonlinearity='relu')
#                 if module.bias is not None:
#                     nn.init.zeros_(module.bias)
    
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         mask = (x != 0).float()
        
#         embedded = self.embedding(x)
#         embedded = self.embed_dropout(embedded)
        
#         cnn_out = self.cnn(embedded)
#         rnn_out, _ = self.rnn(cnn_out)
        
#         if self.use_attention:
#             attn_out = self.attention(rnn_out)
#             mask_expanded = mask.unsqueeze(-1).expand_as(attn_out)
#             pooled = (attn_out * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1e-9)
#         else:
#             mask_expanded = mask.unsqueeze(-1).expand_as(rnn_out)
#             pooled = (rnn_out * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1e-9)
        
#         logits = self.classifier(pooled)
        
#         return logits
    
#     def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
#         self.eval()
#         with torch.no_grad():
#             logits = self.forward(x)
#             probs = F.softmax(logits, dim=-1)
#             confidence, predicted = probs.max(dim=-1)
#         return predicted, confidence
    
#     def get_num_params(self) -> int:
#         return sum(p.numel() for p in self.parameters())
    
#     def get_num_trainable_params(self) -> int:
#         return sum(p.numel() for p in self.parameters() if p.requires_grad)


# def build_model_from_config(config: dict,
#                             vocab_size: int,
#                             num_classes: int,
#                             embedding_matrix: Optional[np.ndarray] = None) -> CNNRNNClassifier:
#     """Build model from configuration dictionary."""
#     model_config = config.get('model', {})
#     cnn_config = model_config.get('cnn', {})
#     rnn_config = model_config.get('rnn', {})
#     attention_config = model_config.get('attention', {})
#     classifier_config = model_config.get('classifier', {})
    
#     model = CNNRNNClassifier(
#         vocab_size=vocab_size,
#         num_classes=num_classes,
#         embedding_dim=model_config.get('embedding_dim', 300),
#         embedding_matrix=embedding_matrix,
#         freeze_embeddings=False,
#         cnn_num_filters=cnn_config.get('num_filters', 128),
#         cnn_kernel_sizes=cnn_config.get('kernel_sizes', [2, 3, 4, 5]),
#         rnn_hidden_size=rnn_config.get('hidden_size', 128),
#         rnn_num_layers=rnn_config.get('num_layers', 1),
#         rnn_type=rnn_config.get('type', 'gru'),
#         use_attention=attention_config.get('enabled', True),
#         attention_heads=attention_config.get('heads', 4),
#         classifier_hidden_dims=classifier_config.get('hidden_dims', [256, 128]),
#         dropout=classifier_config.get('dropout', 0.5)
#     )
    
#     logger.info(f"Model parameters: {model.get_num_params():,} total, {model.get_num_trainable_params():,} trainable")
    
#     return model
class CNNRNNClassifier(nn.Module):
    """Hybrid multi‑scale CNN + deep BiRNN + multi‑head attention classifier."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        embedding_dim: int = 300,
        embedding_matrix: Optional[np.ndarray] = None,
        freeze_embeddings: bool = False,
        cnn_num_filters: int = 256,               # more filters, fine‑grained
        cnn_kernel_sizes: Optional[List[int]] = None,
        rnn_hidden_size: int = 256,              # deeper RNN size
        rnn_num_layers: int = 2,
        rnn_type: str = "gru",
        use_attention: bool = True,
        attention_heads: int = 8,
        classifier_hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.5
    ):
        super().__init__()

        if cnn_kernel_sizes is None:
            cnn_kernel_sizes = [1, 2, 3, 4, 5, 7]   # matches EnhancedCNNRNN
        if classifier_hidden_dims is None:
            classifier_hidden_dims = [256, 128]

        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.use_attention = use_attention

        # ---------------- Embedding ----------------
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if embedding_matrix is not None:
            self.embedding.weight.data.copy_(torch.tensor(embedding_matrix, dtype=torch.float32))
            if freeze_embeddings:
                self.embedding.weight.requires_grad = False

        self.embed_dropout = nn.Dropout(dropout)

        # ---------------- Multi‑scale CNN ----------------
        self.cnn = TextCNN(
            embedding_dim=embedding_dim,
            num_filters=cnn_num_filters,
            kernel_sizes=cnn_kernel_sizes,
            dropout=dropout,
        )

        # ---------------- Deep BiRNN ----------------
        self.rnn = BiRNN(
            input_size=self.cnn.output_dim,
            hidden_size=rnn_hidden_size,
            num_layers=rnn_num_layers,
            rnn_type=rnn_type,
            dropout=0.3,
            bidirectional=True,
        )

        # ---------------- Attention ----------------
        if use_attention:
            self.attention = Attention(
                hidden_size=self.rnn.output_dim,
                num_heads=attention_heads,
                dropout=0.1,
            )

        # ---------------- Classification head ----------------
        classifier_input_dim = self.rnn.output_dim  # same dim with/without attention (we pool later)

        layers: List[nn.Module] = []
        prev_dim = classifier_input_dim
        for hidden_dim in classifier_hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, num_classes))
        self.classifier = nn.Sequential(*layers)

        self._init_weights()

    # -----------------------------------------------------------------
    # Weight init (kept compatible)
    # -----------------------------------------------------------------
    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv1d):
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    # -----------------------------------------------------------------
    # Forward / predict API unchanged
    # -----------------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, L) with 0 as PAD.
        returns: logits (B, num_classes)
        """
        mask = (x != 0).float()          # (B, L)

        embedded = self.embedding(x)     # (B, L, E)
        embedded = self.embed_dropout(embedded)

        cnn_out = self.cnn(embedded)     # (B, L, C_cnn)
        rnn_out, _ = self.rnn(cnn_out)   # (B, L, H*2)

        if self.use_attention:
            attn_out = self.attention(rnn_out)  # (B, L, H*2)
            mask_expanded = mask.unsqueeze(-1).expand_as(attn_out)
            pooled = (attn_out * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1e-9)
        else:
            mask_expanded = mask.unsqueeze(-1).expand_as(rnn_out)
            pooled = (rnn_out * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1e-9)

        logits = self.classifier(pooled)
        return logits

    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = F.softmax(logits, dim=-1)
            confidence, predicted = probs.max(dim=-1)
        return predicted, confidence

    def get_num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def get_num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------
# Config builder: unchanged signature, uses new defaults
# ---------------------------------------------------------------------
def build_model_from_config(
    config: dict,
    vocab_size: int,
    num_classes: int,
    embedding_matrix: Optional[np.ndarray] = None
) -> CNNRNNClassifier:
    model_config = config.get("model", {})
    cnn_config = model_config.get("cnn", {})
    rnn_config = model_config.get("rnn", {})
    attention_config = model_config.get("attention", {})
    classifier_config = model_config.get("classifier", {})

    model = CNNRNNClassifier(
        vocab_size=vocab_size,
        num_classes=num_classes,
        embedding_dim=model_config.get("embedding_dim", 300),
        embedding_matrix=embedding_matrix,
        freeze_embeddings=model_config.get("freeze_embeddings", False),
        cnn_num_filters=cnn_config.get("num_filters", 256),
        cnn_kernel_sizes=cnn_config.get("kernel_sizes", [1, 2, 3, 4, 5, 7]),
        rnn_hidden_size=rnn_config.get("hidden_size", 256),
        rnn_num_layers=rnn_config.get("num_layers", 2),
        rnn_type=rnn_config.get("type", "gru"),
        use_attention=attention_config.get("enabled", True),
        attention_heads=attention_config.get("heads", 8),
        classifier_hidden_dims=classifier_config.get("hidden_dims", [256, 128]),
        dropout=classifier_config.get("dropout", 0.5),
    )

    return model