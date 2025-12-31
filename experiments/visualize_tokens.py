"""
SkeleLM: Skeleton Language Model
Pose Token Visualization Tool

This script loads a trained SkeleLM/VQ-VAE model and visualizes the
learned pose vocabulary ("The Action Alphabet") by clustering and
rendering the centroids of the VQ codebook.
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from skelelm import create_skelelm

def plot_skeleton(joint_coords, ax, title=""):
    """Render a 25-joint NTU skeleton in 3D."""
    # NTU Joint Connections (simplified for visualization)
    connections = [
        (0, 1), (1, 2), (2, 20), (20, 3), # Spine
        (20, 4), (4, 5), (5, 6), (6, 7), # Left Arm
        (20, 8), (8, 9), (9, 10), (10, 11), # Right Arm
        (0, 12), (12, 13), (13, 14), (14, 15), # Left Leg
        (0, 16), (16, 17), (17, 18), (18, 19) # Right Leg
    ]
    
    joints = joint_coords.reshape(-1, 3)
    
    for start, end in connections:
        if start < len(joints) and end < len(joints):
            ax.plot([joints[start, 0], joints[end, 0]],
                    [joints[start, 1], joints[end, 1]],
                    [joints[start, 2], joints[end, 2]], 'b-')
    
    ax.scatter(joints[:, 0], joints[:, 1], joints[:, 2], c='r', s=5)
    ax.set_title(title)
    ax.set_axis_off()

def visualize_codebook(model_path, output_dir='docs/figures'):
    os.makedirs(output_dir, exist_ok=True)
    
    # Load model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = create_skelelm('base').to(device)
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Loaded model from {model_path}")
    else:
        print(f"Model not found at {model_path}. Using random weights.")
    
    model.eval()
    
    # Get codebook and decode to skeletons
    with torch.no_grad():
        codebook = model.vq.embedding.weight # (V, D)
        # Reconstruct poses from codebook vectors
        # Note: We use the joint_decoder which expects (B, T, D)
        # So we expand to (V, 1, D)
        recon_poses = model.decode(codebook.unsqueeze(1)).squeeze(1) # (V, J*3)
        recon_poses = recon_poses.cpu().numpy()
        
    # Pick some varied tokens to display
    indices = np.random.choice(len(recon_poses), 16, replace=False)
    
    fig = plt.figure(figsize=(16, 16))
    for i, idx in enumerate(indices):
        ax = fig.add_subplot(4, 4, i+1, projection='3d')
        plot_skeleton(recon_poses[idx], ax, title=f"Token #{idx}")
        
    plt.tight_layout()
    save_path = os.path.join(output_dir, 'pose_vocabulary.png')
    plt.savefig(save_path)
    print(f"Vocabulary visualization saved to {save_path}")

if __name__ == "__main__":
    # Path to the best model or VQ pretrained checkpoint
    model_path = 'checkpoints/vq_pretrained.pth'
    visualize_codebook(model_path)
