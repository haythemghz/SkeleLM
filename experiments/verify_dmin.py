
import os
import sys
import torch
import numpy as np

def calculate_dmin():
    print("=== Empirical Verification: Minimum Inter-Centroid Distance (d_min) ===")
    device = 'cpu'
    checkpoint_path = 'checkpoints/best_model.pth'
    
    if not os.path.exists(checkpoint_path):
        print(f"Error: {checkpoint_path} not found.")
        return
        
    print(f"Loading weights from {checkpoint_path}...")
    ckpt = torch.load(checkpoint_path, map_location=device)
    
    # Extract codebook weights
    weights = None
    if 'vq.embedding.weight' in ckpt:
        weights = ckpt['vq.embedding.weight']
    elif 'vq_encoder.codebook.weight' in ckpt:
        weights = ckpt['vq_encoder.codebook.weight']
        
    if weights is None:
        print("Error: Could not find codebook weights in checkpoint.")
        return
        
    # weights: (K, D) = (1024, 384)
    K = weights.shape[0]
    print(f"Codebook Size: {K}")
    
    # Calculate pairwise distances (using torch for speed)
    # ||a-b||^2 = ||a||^2 + ||b||^2 - 2<a,b>
    sq_norms = torch.sum(weights**2, dim=1)
    dot_product = torch.mm(weights, weights.t())
    
    # Pairwise L2 distances squared
    dist_sq = sq_norms.view(-1, 1) + sq_norms.view(1, -1) - 2 * dot_product
    
    # Set diagonal to infinity to ignore distance to self
    dist_sq.fill_diagonal_(float('inf'))
    
    # Min distance
    min_dist_sq = torch.min(dist_sq)
    d_min = torch.sqrt(min_dist_sq).item()
    
    # Average min distance (distance to NEAREST neighbor for each centroid)
    avg_min_dist = torch.sqrt(torch.min(dist_sq, dim=1)[0]).mean().item()
    
    print(f"\nResults:")
    print(f"Absolute d_min (minimum inter-centroid distance): {d_min:.4f}")
    print(f"Average d_min (mean distance to nearest neighbor): {avg_min_dist:.4f}")
    print(f"Robustness Radius (d_min/2): {d_min/2:.4f}")
    
    print("\n--- Synthesis for Theorem 1 ---")
    print(f"The empirical data supports d_min ≈ {d_min:.2f}.")
    print(f"This justifies a Voronoi Stability radius of ~{d_min/2:.2f} embedding units.")

if __name__ == '__main__':
    calculate_dmin()
