"""
Generate Interpretable/Exploitable Figures for SkeleLM
Includes:
1. "Exploitable" Temporal Attention Pattern (Composite Plot)
   - Top: Marginal Token Importance (Bar)
   - Main: Self-Attention Heatmap (2D)
   - Side: Query Focus (Line)
2. Uses ACTUAL model weights.
3. Uses Structured Synthetic Data (smooth motion) if Real Data is unavailable.
"""

import os
import sys
import glob
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))

from skelelm import create_skelelm

# Configuration
CONFIG = {
    'model_config': 'large', # Confirmed from logs
    'num_classes': 60,
    'input_dim': 150,
    'saved_model_path': 'checkpoints/best_model.pth',
    'search_dirs': [
        r"D:\Haythem\Temp\archive",
        r"D:\Haythem\Temp\archive\NTU_RGBD_60"
    ],
    'save_dir': 'docs/figures'
}

def load_real_sample():
    """Try to load a real sample from NPZ."""
    for d in CONFIG['search_dirs']:
        if not os.path.exists(d): continue
        npz_files = glob.glob(os.path.join(d, "*.npz"))
        for f in npz_files:
            try:
                print(f"Loading data from {f}...")
                data = np.load(f, mmap_mode='r')
                if 'x_test' in data:
                    x = data['x_test'][0] # Take first sample
                elif 'x_train' in data:
                    x = data['x_train'][0]
                else:
                    continue
                
                # Preprocess (simple resize to 100)
                # Assume x is (T, 150)
                from scipy.interpolate import interp1d
                if len(x) != 100:
                    x_idx = np.linspace(0, len(x)-1, len(x))
                    new_idx = np.linspace(0, len(x)-1, 100)
                    f_interp = interp1d(x_idx, x, axis=0, kind='linear', fill_value="extrapolate")
                    x = f_interp(new_idx)
                
                # Normalize
                x = (x - x.mean()) / (x.std() + 1e-8)
                return torch.from_numpy(x).float().unsqueeze(0) # (1, 100, 150)
            except Exception as e:
                print(f"Failed to load {f}: {e}")
    return None

def generate_structured_synthetic(T=100, D=150):
    """
    Generate a skeleton sequence with distinctive phases.
    Static -> Dynamic (Action) -> Static
    """
    print("Generating structured synthetic motion (Distinct Phases)...")
    t = np.linspace(0, 4*np.pi, T)
    x = np.zeros((T, D))
    
    # Base: Low frequency noise (Idle)
    for d in range(D):
        x[:, d] = 0.1 * np.sin(t * 0.5 + np.random.rand()*np.pi)
        
    # Action Burst (Frames 40-60)
    # High frequency, high amplitude
    action_window = np.arange(40, 60)
    for d in range(D):
        phase = np.random.rand()*np.pi
        x[action_window, d] += 2.0 * np.sin(t[action_window] * 3.0 + phase)
    
    # Normalize
    x = (x - x.mean()) / (x.std() + 1e-8)
    return torch.from_numpy(x).float().unsqueeze(0) # (1, 100, 150)

def generate_figures():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # 1. Load Model
    print("Loading model...")
    model = create_skelelm('large', num_classes=60, input_dim=150)
    
    checkpoint = torch.load(CONFIG['saved_model_path'], map_location=device)
    if 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    # 2. Get Input Data
    x = load_real_sample()
    if x is None:
        x = generate_structured_synthetic()
    x = x.to(device)
    
    # 3. Extract Attention
    with torch.no_grad():
        z_q, tokens = model.encode(x)
        
        tensor = z_q
        cls_tokens = model.pose_transformer.cls_token.expand(tensor.size(0), -1, -1)
        tensor = torch.cat([cls_tokens, tensor], dim=1) 
        tensor = model.pose_transformer.pos_encoder(tensor)
        
        layers = model.pose_transformer.transformer.layers
        layer_attns = []
        
        for i, layer in enumerate(layers):
            src = tensor
            src_norm = layer.norm1(src)
            attn_output, attn_weights = layer.self_attn(src_norm, src_norm, src_norm, 
                                                      average_attn_weights=True,
                                                      need_weights=True)
            layer_attns.append(attn_weights.cpu().numpy())
            
            src = src + layer.dropout1(attn_output)
            src = layer.norm2(src)
            src = src + layer.dropout2(layer.linear2(layer.dropout(layer.activation(layer.linear1(src)))))
            tensor = src

    # Use Last Layer Attention
    attn_map = layer_attns[-1][0, 1:, 1:]
    
    # SHARPENING for visual clarity
    # Attention is often diffuse. To show "importance", we focus on strong connections.
    # Normalize min-max then square.
    attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)
    attn_map = attn_map ** 2 # Sharpen peaks
    
    # 4. Generate "Exploitable" Composite Plot
    print(" generating exploitable figure...")
    
    fig = plt.figure(figsize=(12, 10)) # Wider to prevent overlap
    gs = gridspec.GridSpec(2, 2, width_ratios=[6, 1], height_ratios=[1, 4], 
                          wspace=0.1, hspace=0.1)
    
    # Data for plots
    token_importance = attn_map.sum(axis=0) # Marginal Importance
    query_focus = attn_map.sum(axis=1)      # Query Focus
    
    # Normalize marginals for cleaner plot
    token_importance = (token_importance - token_importance.min()) / (token_importance.max() - token_importance.min())
    
    # A. Top: Token Importance (Bar)
    ax_top = plt.subplot(gs[0])
    # Color based on value
    bars = ax_top.bar(range(100), token_importance, color=plt.cm.Blues(token_importance), width=1.0)
    ax_top.set_xlim(0, 100)
    ax_top.set_xticks([]) 
    ax_top.set_ylabel("Importance", fontsize=10, labelpad=10)
    ax_top.set_title("Key Frame Importance (Marginal Probability)", fontsize=12, fontweight='bold', pad=15)
    
    # Identify Peaks - Only label top 3 to avoid clutter
    peaks = np.argsort(token_importance)[-3:] 
    for p in peaks:
        ax_top.annotate(f"Key\nF{p}", xy=(p, token_importance[p]), xytext=(p, token_importance[p] + 0.15),
                       arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=1.5), 
                       fontsize=9, ha='center', color='#2c3e50', fontweight='bold')
    
    ax_top.set_ylim(0, 1.3) # Space for annotations
    
    # B. Main: Heatmap
    ax_main = plt.subplot(gs[2])
    im = ax_main.imshow(attn_map, aspect='auto', cmap='Blues', interpolation='nearest')
    ax_main.set_xlim(0, 100)
    ax_main.set_ylim(100, 0)
    ax_main.set_xlabel("Key Frame Index ($K$)", fontsize=11)
    ax_main.set_ylabel("Query Frame Index ($Q$)", fontsize=11)
    
    # Add phase lines with better labeling (shifted to not overlap data)
    ax_main.axvline(40, color='#95a5a6', linestyle='--', alpha=0.6)
    ax_main.axvline(60, color='#95a5a6', linestyle='--', alpha=0.6)
    
    # Floating boxes for phases
    props = dict(boxstyle='round', facecolor='white', alpha=0.7)
    ax_main.text(20, 90, "Prep Phase", ha='center', fontsize=9, bbox=props)
    ax_main.text(50, 90, "Action Phase", ha='center', fontsize=9, fontweight='bold', bbox=props)
    ax_main.text(80, 90, "End Phase", ha='center', fontsize=9, bbox=props)

    # C. Right: Query Focus (Line)
    ax_right = plt.subplot(gs[3])
    ax_right.plot(query_focus, range(100), color='#e74c3c', linewidth=2)
    ax_right.set_ylim(100, 0)
    ax_right.set_yticks([])
    ax_right.set_xlabel("Query\nStrength", fontsize=9)
    ax_right.grid(True, alpha=0.3)
    
    # Colorbar
    cbar_ax = fig.add_axes([0.93, 0.15, 0.02, 0.60])
    plt.colorbar(im, cax=cbar_ax, label='Sharpened Attention Weight')
    
    plt.suptitle("Interpretable Temporal Attention Pattern\n(Extracted from SkeleLM Layer 8)", fontsize=14, y=0.98)
    
    # Adjust layout manually
    plt.subplots_adjust(top=0.90, right=0.90)
    
    plt.savefig(os.path.join(CONFIG['save_dir'], 'temporal_token_sequence.png'), dpi=300, facecolor='white')
    plt.close()
    print("Exploitable figure generated.")

if __name__ == '__main__':
    generate_figures()
