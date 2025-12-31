"""
SkeleLM: Skeleton Language Model
Complete Model Assembly

This module provides the complete SkeleLM model combining:
1. VQ Encoder: Converts continuous poses to discrete tokens
2. Pose Transformer: Classifies action from token sequence

The model can be trained end-to-end or in two stages:
  Stage 1: VQ pretraining with reconstruction loss
  Stage 2: Classifier fine-tuning with classification loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SkeleLM(nn.Module):
    """
    Skeleton Language Model for Action Recognition.
    
    Treats skeleton sequences as sentences of discrete pose tokens,
    enabling NLP-style Transformer processing.
    
    Args:
        input_dim: Raw skeleton feature dimension (J * 3)
        hidden_dim: Joint encoder hidden dimension
        embedding_dim: VQ and Transformer embedding dimension
        num_embeddings: VQ codebook size (vocabulary)
        num_heads: Transformer attention heads
        num_layers: Transformer encoder layers
        dim_feedforward: Transformer FFN dimension
        num_classes: Number of action classes
        dropout: Dropout rate
        commitment_cost: VQ commitment loss weight
    """
    def __init__(self, input_dim=150, hidden_dim=512, embedding_dim=256,
                 num_embeddings=512, num_heads=8, num_layers=6,
                 dim_feedforward=1024, num_classes=60, dropout=0.1,
                 commitment_cost=0.25, max_seq_len=300):
        super().__init__()
        
        from vq_encoder import JointEncoder, VectorQuantizer, JointDecoder
        from pose_transformer import PoseTransformer
        
        # VQ Components
        self.joint_encoder = JointEncoder(input_dim, hidden_dim, embedding_dim)
        self.vq = VectorQuantizer(num_embeddings, embedding_dim, commitment_cost)
        self.joint_decoder = JointDecoder(embedding_dim, hidden_dim, input_dim)
        
        # Pose Transformer
        self.pose_transformer = PoseTransformer(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            num_classes=num_classes,
            dropout=dropout,
            max_seq_len=max_seq_len
        )
        
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        
    def encode(self, x):
        """
        Encode skeleton sequence to discrete tokens.
        
        Args:
            x: Raw skeleton (B, T, input_dim)
        Returns:
            z_q: Quantized embeddings (B, T, embedding_dim)
            tokens: Token indices (B, T)
        """
        z = self.joint_encoder(x)
        z_q, vq_loss, tokens = self.vq(z)
        return z_q, tokens
    
    def decode(self, z_q):
        """Reconstruct skeleton from quantized embeddings."""
        return self.joint_decoder(z_q)
    
    def forward(self, x, mode='classify'):
        """
        Forward pass with different modes:
        
        Args:
            x: Raw skeleton data (B, T, input_dim)
            mode: 'classify' | 'reconstruct' | 'full'
            
        Returns:
            Depends on mode:
            - classify: logits, vq_loss
            - reconstruct: x_recon, vq_loss
            - full: logits, x_recon, vq_loss, tokens
        """
        # Encode to continuous embeddings
        z = self.joint_encoder(x)
        
        # Quantize to discrete tokens
        z_q, vq_loss, tokens = self.vq(z)
        
        if mode == 'classify':
            # Classification only
            logits = self.pose_transformer(z_q)
            return logits, vq_loss
        
        elif mode == 'reconstruct':
            # VQ-VAE pretraining
            x_recon = self.joint_decoder(z_q)
            return x_recon, vq_loss
        
        else:  # 'full'
            logits = self.pose_transformer(z_q)
            x_recon = self.joint_decoder(z_q)
            return logits, x_recon, vq_loss, tokens
    
    def get_codebook_usage(self):
        """Return percentage of codebook entries being used."""
        usage = (self.vq.ema_cluster_size > 0).float().mean()
        return usage.item()
    
    def get_token_distribution(self, x):
        """Get histogram of token usage for a batch."""
        _, tokens = self.encode(x)
        hist = torch.bincount(tokens.flatten(), minlength=self.num_embeddings)
        return hist
    
    def freeze_vq(self):
        """Freeze VQ encoder for classifier-only training."""
        for param in self.joint_encoder.parameters():
            param.requires_grad = False
        for param in self.vq.parameters():
            param.requires_grad = False
        for param in self.joint_decoder.parameters():
            param.requires_grad = False
    
    def unfreeze_vq(self):
        """Unfreeze VQ encoder for joint training."""
        for param in self.joint_encoder.parameters():
            param.requires_grad = True
        for param in self.vq.parameters():
            param.requires_grad = True
        for param in self.joint_decoder.parameters():
            param.requires_grad = True


def create_skelelm(config='base', num_classes=60, input_dim=150):
    """
    Factory function to create SkeleLM with preset configurations.
    
    Args:
        config: 'tiny' | 'base' | 'large'
        num_classes: Number of output classes
        input_dim: Input feature dimension
    """
    configs = {
        'tiny': {
            'hidden_dim': 256,
            'embedding_dim': 128,
            'num_embeddings': 256,
            'num_heads': 4,
            'num_layers': 3,
            'dim_feedforward': 512,
        },
        'compact': {
            'hidden_dim': 256,
            'embedding_dim': 128,
            'num_embeddings': 256,
            'num_heads': 4,
            'num_layers': 4,
            'dim_feedforward': 256,
        },
        'base': {
            'hidden_dim': 512,
            'embedding_dim': 256,
            'num_embeddings': 512,
            'num_heads': 8,
            'num_layers': 6,
            'dim_feedforward': 1024,
        },
        'large': {
            'hidden_dim': 768,
            'embedding_dim': 384,
            'num_embeddings': 1024,
            'num_heads': 12,
            'num_layers': 8,
            'dim_feedforward': 1536,
        }
    }
    
    cfg = configs[config].copy()
    cfg['num_classes'] = num_classes
    cfg['input_dim'] = input_dim
    
    print(f"Factory create_skelelm: config='{config}', final_params={cfg}")
    return SkeleLM(**cfg)


if __name__ == "__main__":
    # Quick test
    import sys
    sys.path.insert(0, '.')
    
    model = create_skelelm('base', num_classes=60, input_dim=150)
    x = torch.randn(8, 100, 150)
    
    # Test classify mode
    logits, vq_loss = model(x, mode='classify')
    print(f"Classify Mode:")
    print(f"  Input: {x.shape}")
    print(f"  Logits: {logits.shape}")
    print(f"  VQ Loss: {vq_loss.item():.4f}")
    
    # Test reconstruct mode
    x_recon, vq_loss = model(x, mode='reconstruct')
    print(f"\nReconstruct Mode:")
    print(f"  Reconstruction: {x_recon.shape}")
    print(f"  Recon MSE: {F.mse_loss(x, x_recon).item():.4f}")
    
    # Test full mode
    logits, x_recon, vq_loss, tokens = model(x, mode='full')
    print(f"\nFull Mode:")
    print(f"  Tokens shape: {tokens.shape}")
    print(f"  Unique tokens: {tokens.unique().numel()}/{model.num_embeddings}")
    
    print(f"\nModel Parameters: {sum(p.numel() for p in model.parameters()):,}")
