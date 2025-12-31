"""
SkeleLM: Skeleton Language Model
Vector Quantization Encoder for Discrete Pose Tokenization

This module implements a VQ-VAE style encoder that converts continuous
skeleton poses into discrete tokens from a learned codebook.

References:
    - van den Oord et al., "Neural Discrete Representation Learning", NeurIPS 2017
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class VectorQuantizer(nn.Module):
    """
    Vector Quantization layer with Exponential Moving Average (EMA) codebook updates.
    
    Args:
        num_embeddings: Size of the discrete vocabulary (K)
        embedding_dim: Dimension of each embedding vector
        commitment_cost: Weight for commitment loss (beta)
        decay: EMA decay rate for codebook updates
    """
    def __init__(self, num_embeddings=512, embedding_dim=256, 
                 commitment_cost=0.25, decay=0.99, epsilon=1e-5):
        super().__init__()
        
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.commitment_cost = commitment_cost
        self.decay = decay
        self.epsilon = epsilon
        
        # Codebook: (K, D)
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding.weight.data.uniform_(-1/num_embeddings, 1/num_embeddings)
        
        # EMA tracking
        self.register_buffer('ema_cluster_size', torch.zeros(num_embeddings))
        self.register_buffer('ema_w', torch.zeros(num_embeddings, embedding_dim))
        
    def forward(self, z):
        """
        Args:
            z: Continuous latent vectors (B, T, D)
        
        Returns:
            z_q: Quantized vectors (B, T, D)
            loss: VQ loss for training
            encoding_indices: Token indices (B, T)
        """
        B, T, D = z.shape
        
        # Flatten for distance computation
        flat_z = z.reshape(-1, D)  # (B*T, D)
        
        # Compute distances to codebook
        distances = (
            flat_z.pow(2).sum(1, keepdim=True) 
            - 2 * flat_z @ self.embedding.weight.t()
            + self.embedding.weight.pow(2).sum(1)
        )  # (B*T, K)
        
        # Find nearest codebook entry
        encoding_indices = distances.argmin(dim=1)  # (B*T,)
        
        # Quantize
        z_q = self.embedding(encoding_indices).view(B, T, D)
        
        # Compute losses
        if self.training:
            # EMA update for codebook
            with torch.no_grad():
                # One-hot encodings
                encodings = F.one_hot(encoding_indices, self.num_embeddings).float()
                
                # Update cluster sizes
                self.ema_cluster_size.data.mul_(self.decay).add_(
                    encodings.sum(0), alpha=1 - self.decay
                )
                
                # Laplace smoothing
                n = self.ema_cluster_size.sum()
                cluster_size = (
                    (self.ema_cluster_size + self.epsilon) 
                    / (n + self.num_embeddings * self.epsilon) * n
                )
                
                # Update embeddings
                dw = encodings.t() @ flat_z
                self.ema_w.data.mul_(self.decay).add_(dw, alpha=1 - self.decay)
                
                self.embedding.weight.data.copy_(self.ema_w / cluster_size.unsqueeze(1))
                
                # Restart dead codes: replace unused embeddings with random latents from batch
                if self.training:
                    # Identify dead codes (very small usage)
                    dead_codes = self.ema_cluster_size < 0.1
                    n_dead = dead_codes.sum().item()
                    if n_dead > 0:
                        # Randomly sample from current batch latents
                        # Sample at most n_dead or batch_size indices
                        n_samples = min(int(n_dead), flat_z.size(0))
                        indices = torch.randperm(flat_z.size(0))[:n_samples]
                        random_latents = flat_z[indices]
                        
                        # Indices of dead codes to replace
                        dead_indices = torch.where(dead_codes)[0][:n_samples]
                        
                        # Replace
                        self.embedding.weight.data[dead_indices] = random_latents
                        self.ema_cluster_size.data[dead_indices] = self.ema_cluster_size.mean() # Reset to mean for stability
                        self.ema_w.data[dead_indices] = random_latents * self.ema_cluster_size[dead_indices].unsqueeze(1)
            
            # Commitment loss only (codebook updated via EMA)
            loss = self.commitment_cost * F.mse_loss(z, z_q.detach())
        else:
            loss = torch.tensor(0.0, device=z.device)
        
        # Straight-through estimator
        z_q = z + (z_q - z).detach()
        
        return z_q, loss, encoding_indices.view(B, T)


class JointEncoder(nn.Module):
    """
    Encodes raw skeleton joint coordinates into dense continuous embeddings.
    
    Args:
        input_dim: Number of input features per frame (J * 3 for J joints)
        hidden_dim: Hidden layer dimension
        output_dim: Output embedding dimension
    """
    def __init__(self, input_dim=150, hidden_dim=512, output_dim=256):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim)
        )
        
    def forward(self, x):
        """
        Args:
            x: Raw skeleton data (B, T, input_dim)
        Returns:
            z: Continuous embeddings (B, T, output_dim)
        """
        return self.encoder(x)


class JointDecoder(nn.Module):
    """
    Reconstructs skeleton coordinates from quantized embeddings.
    Used for VQ-VAE pretraining.
    """
    def __init__(self, input_dim=256, hidden_dim=512, output_dim=150):
        super().__init__()
        
        self.decoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(self, z_q):
        """
        Args:
            z_q: Quantized embeddings (B, T, input_dim)
        Returns:
            x_recon: Reconstructed skeleton (B, T, output_dim)
        """
        return self.decoder(z_q)


class VQEncoder(nn.Module):
    """
    Complete VQ-VAE Encoder combining Joint Encoder + Vector Quantizer.
    
    This module converts continuous skeleton sequences into discrete pose tokens.
    """
    def __init__(self, input_dim=150, hidden_dim=512, embedding_dim=256,
                 num_embeddings=512, commitment_cost=0.25):
        super().__init__()
        
        self.joint_encoder = JointEncoder(input_dim, hidden_dim, embedding_dim)
        self.vq = VectorQuantizer(num_embeddings, embedding_dim, commitment_cost)
        self.joint_decoder = JointDecoder(embedding_dim, hidden_dim, input_dim)
        
    def forward(self, x, return_tokens=False):
        """
        Args:
            x: Raw skeleton data (B, T, input_dim)
            return_tokens: If True, return token indices
            
        Returns:
            x_recon: Reconstructed skeleton (B, T, input_dim)
            vq_loss: VQ commitment loss
            z_q: Quantized embeddings (B, T, embedding_dim)
            tokens: (optional) Token indices (B, T)
        """
        # Encode
        z = self.joint_encoder(x)
        
        # Quantize
        z_q, vq_loss, tokens = self.vq(z)
        
        # Decode
        x_recon = self.joint_decoder(z_q)
        
        if return_tokens:
            return x_recon, vq_loss, z_q, tokens
        return x_recon, vq_loss, z_q
    
    def encode(self, x):
        """Encode skeleton to discrete tokens."""
        z = self.joint_encoder(x)
        z_q, _, tokens = self.vq(z)
        return z_q, tokens
    
    def get_codebook_usage(self):
        """Return codebook utilization statistics."""
        usage = (self.vq.ema_cluster_size > 0).float().mean()
        return usage.item()


if __name__ == "__main__":
    # Quick test
    model = VQEncoder(input_dim=150, num_embeddings=512)
    x = torch.randn(8, 100, 150)  # (batch, time, joints*3)
    
    x_recon, vq_loss, z_q, tokens = model(x, return_tokens=True)
    
    print(f"Input shape: {x.shape}")
    print(f"Quantized shape: {z_q.shape}")
    print(f"Tokens shape: {tokens.shape}")
    print(f"Unique tokens: {tokens.unique().numel()}")
    print(f"VQ Loss: {vq_loss.item():.4f}")
    print(f"Recon Loss: {F.mse_loss(x, x_recon).item():.4f}")
