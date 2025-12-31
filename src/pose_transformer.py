"""
SkeleLM: Skeleton Language Model
Pose Transformer for Action Classification

This module implements a Transformer encoder that operates on discrete
pose tokens for skeleton-based action recognition.

References:
    - Vaswani et al., "Attention Is All You Need", NeurIPS 2017
    - Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers", NAACL 2019
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding for temporal position awareness.
    """
    def __init__(self, d_model, max_len=500, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        """
        Args:
            x: (B, T, D)
        Returns:
            x + positional encoding
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class PoseTransformer(nn.Module):
    """
    Transformer Encoder for Pose Token Sequences.
    
    Operates on sequences of discrete pose tokens (after VQ encoding)
    and outputs a classification prediction.
    
    Args:
        embedding_dim: Dimension of pose embeddings (from VQ)
        num_heads: Number of attention heads
        num_layers: Number of Transformer encoder layers
        dim_feedforward: FFN hidden dimension
        num_classes: Number of action classes
        dropout: Dropout rate
        max_seq_len: Maximum sequence length
    """
    def __init__(self, embedding_dim=256, num_heads=8, num_layers=6,
                 dim_feedforward=1024, num_classes=60, dropout=0.1, max_seq_len=300):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        
        # [CLS] token for classification
        self.cls_token = nn.Parameter(torch.randn(1, 1, embedding_dim))
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(embedding_dim, max_len=max_seq_len + 1, dropout=dropout)
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True  # Pre-LN for better training stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, dim_feedforward),
            nn.LayerNorm(dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, num_classes)
        )
        
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights with truncated normal."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
    def forward(self, z_q, return_attention=False):
        """
        Args:
            z_q: Quantized pose embeddings (B, T, D)
            return_attention: If True, return attention weights
            
        Returns:
            logits: Classification logits (B, num_classes)
            attn_weights: (optional) Attention weights from last layer
        """
        B, T, D = z_q.shape
        
        # Prepend [CLS] token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, z_q], dim=1)  # (B, T+1, D)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Transformer encoding
        x = self.transformer(x)  # (B, T+1, D)
        
        # Extract [CLS] token representation
        cls_output = x[:, 0]  # (B, D)
        
        # Classification
        logits = self.classifier(cls_output)
        
        return logits



# SkeleLM class removed (moved to skelelm.py)
