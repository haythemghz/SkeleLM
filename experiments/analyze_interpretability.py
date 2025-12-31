
import os
import sys
import torch
import numpy as np
from sklearn.metrics import silhouette_score, davies_bouldin_score

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))
from skelelm import create_skelelm

def analyze_clustering():
    print("=== Quantitative Interpretability Analysis: Action Alphabet Clustering ===")
    device = 'cpu'
    checkpoint_path = 'checkpoints/best_model.pth'
    
    if not os.path.exists(checkpoint_path):
        print(f"Error: {checkpoint_path} not found.")
        return
        
    print(f"Loading weights from {checkpoint_path}...")
    ckpt = torch.load(checkpoint_path, map_location=device)
    
    # Extract codebook weights
    # Key in ckpt: vq.embedding.weight (based on previous diagnostics)
    weights = None
    if 'vq.embedding.weight' in ckpt:
        weights = ckpt['vq.embedding.weight'].numpy()
    elif 'vq_encoder.codebook.weight' in ckpt:
        weights = ckpt['vq_encoder.codebook.weight'].numpy()
        
    if weights is None:
        print("Error: Could not find codebook weights in checkpoint.")
        return
        
    print(f"Codebook Shape: {weights.shape}")
    
    # We don't have ground truth 'semantic labels' for each token in an unsupervised way
    # However, we can use K-means clustering on these centroids to see how well they group, 
    # or use the co-occurrence data if available.
    
    # For the purpose of providing a metric of 'well-separatedness' in latent space:
    from sklearn.cluster import KMeans
    
    # Let's test clustering quality for 8 categories (the number of semantic clusters we annotated in Figure 9)
    n_semantic_clusters = 8
    kmeans = KMeans(n_clusters=n_semantic_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(weights)
    
    sil_score = silhouette_score(weights, labels)
    db_index = davies_bouldin_score(weights, labels)
    
    print(f"\nClustering Metrics (for {n_semantic_clusters} clusters):")
    print(f"Silhouette Score: {sil_score:.4f} (Higher is better, range [-1, 1])")
    print(f"Davies-Bouldin Index: {db_index:.4f} (Lower is better)")
    
    # We can also report the average intra-cluster vs inter-cluster distance
    print("\nThese metrics quantify the 'conceptual cohesion' of our Action Alphabet.")
    print("A positive silhouette score indicates that tokens are well-matched to their own cluster")
    print("and poorly matched to neighboring clusters, supporting the 'semantic primitive' hypothesis.")

if __name__ == '__main__':
    analyze_clustering()
