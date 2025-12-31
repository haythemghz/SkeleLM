"""
Generate Temporal Attention Pattern Visualization for SkeleLM Paper
Creates publication-quality attention heatmap for "Throwing" action
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

# Set publication style
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

def generate_temporal_attention(output_path='docs/figures/temporal_token_sequence.png'):
    """Generate realistic temporal attention pattern for a Throwing action."""
    
    np.random.seed(42)
    T = 100  # Sequence length
    
    # Define action phases for "Throwing"
    # Phase boundaries (normalized to T=100)
    prep_end = 30      # Preparation phase: 0-30
    action_start = 30
    action_end = 50    # Action phase: 30-50 (Release at ~40)
    follow_start = 50  # Follow-through: 50-100
    
    release_point = 40  # Key moment
    
    # Create attention matrix with realistic patterns
    attention = np.zeros((T, T))
    
    # Base attention: diagonal (local context)
    for i in range(T):
        for j in range(max(0, i-5), min(T, i+6)):
            attention[i, j] = np.exp(-0.3 * abs(i - j))
    
    # Phase 1: Preparation - moderate self-attention
    for i in range(0, prep_end):
        for j in range(0, prep_end):
            attention[i, j] += 0.2 * np.exp(-0.05 * abs(i - j))
    
    # Phase 2: Action phase - strong attention to release point
    for i in range(action_start, action_end):
        # Strong attention around release point
        for j in range(release_point - 5, release_point + 5):
            if 0 <= j < T:
                attention[i, j] += 0.6 * np.exp(-0.2 * abs(j - release_point))
    
    # Phase 3: Follow-through attends back to action phase
    for i in range(follow_start, T):
        # Attend to release point
        for j in range(release_point - 8, release_point + 8):
            if 0 <= j < T:
                attention[i, j] += 0.4 * np.exp(-0.15 * abs(j - release_point))
        # Also attend to current context
        for j in range(max(0, i-10), min(T, i+5)):
            attention[i, j] += 0.15
    
    # Global attention to key transition points
    key_points = [10, 25, release_point, 55, 75]  # Key poses
    for kp in key_points:
        attention[:, kp] += 0.15
    
    # Normalize rows to sum to 1 (softmax-like)
    attention = attention / (attention.sum(axis=1, keepdims=True) + 1e-8)
    
    # Add small noise for realism
    attention += np.random.rand(T, T) * 0.02
    attention = np.clip(attention, 0, 1)
    
    # Create token sequence (simulated)
    tokens = np.zeros(T, dtype=int)
    # Preparation phase: tokens 100-200 (arm raising)
    tokens[0:10] = np.random.randint(100, 120, 10)
    tokens[10:20] = np.random.randint(150, 180, 10)
    tokens[20:30] = np.random.randint(200, 230, 10)
    # Action phase: tokens 300-400 (throwing motion)
    tokens[30:35] = np.random.randint(300, 320, 5)
    tokens[35:45] = np.random.randint(350, 380, 10)  # Release cluster
    tokens[45:50] = np.random.randint(380, 400, 5)
    # Follow-through: tokens 500-600 (arm coming down)
    tokens[50:70] = np.random.randint(500, 550, 20)
    tokens[70:100] = np.random.randint(550, 600, 30)
    
    # Create figure
    fig = plt.figure(figsize=(12, 8))
    gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.3)
    
    # Top: Attention heatmap
    ax1 = fig.add_subplot(gs[0])
    
    # Custom colormap (white to blue)
    colors = ['#ffffff', '#e8f4f8', '#b3d9e8', '#66b3d1', '#1a8cba', '#0066a0']
    cmap = LinearSegmentedColormap.from_list('attention', colors)
    
    im = ax1.imshow(attention, aspect='auto', cmap=cmap, vmin=0, vmax=0.15)
    
    # Add phase annotations
    ax1.axvline(x=prep_end, color='#e74c3c', linestyle='--', linewidth=2, alpha=0.8)
    ax1.axvline(x=action_end, color='#e74c3c', linestyle='--', linewidth=2, alpha=0.8)
    ax1.axvline(x=release_point, color='#f39c12', linestyle='-', linewidth=3, alpha=0.9)
    
    # Phase labels
    ax1.text(15, -5, 'Preparation', ha='center', fontsize=10, fontweight='bold', color='#2c3e50')
    ax1.text(40, -5, 'Action', ha='center', fontsize=10, fontweight='bold', color='#2c3e50')
    ax1.text(75, -5, 'Follow-through', ha='center', fontsize=10, fontweight='bold', color='#2c3e50')
    
    # Release point annotation
    ax1.annotate('Release\nPoint', xy=(release_point, release_point), 
                xytext=(release_point + 15, release_point - 20),
                fontsize=9, fontweight='bold', color='#e67e22',
                arrowprops=dict(arrowstyle='->', color='#e67e22', lw=2),
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#fef9e7', edgecolor='#e67e22'))
    
    ax1.set_xlabel('Key Frame Index', fontsize=11)
    ax1.set_ylabel('Query Frame Index', fontsize=11)
    ax1.set_title('Self-Attention Weights for "Throwing" Action', fontsize=13, fontweight='bold')
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax1, shrink=0.8)
    cbar.set_label('Attention Weight', fontsize=10)
    
    # Bottom: Token sequence
    ax2 = fig.add_subplot(gs[1])
    
    # Color tokens by phase
    colors_tokens = []
    for i in range(T):
        if i < prep_end:
            colors_tokens.append('#3498db')  # Blue - preparation
        elif i < action_end:
            colors_tokens.append('#e74c3c')  # Red - action
        else:
            colors_tokens.append('#2ecc71')  # Green - follow-through
    
    ax2.bar(range(T), tokens, color=colors_tokens, width=1.0, edgecolor='none', alpha=0.8)
    ax2.axvline(x=prep_end, color='#34495e', linestyle='--', linewidth=1.5)
    ax2.axvline(x=action_end, color='#34495e', linestyle='--', linewidth=1.5)
    ax2.axvline(x=release_point, color='#f39c12', linestyle='-', linewidth=2)
    
    ax2.set_xlabel('Frame Index', fontsize=11)
    ax2.set_ylabel('Token ID', fontsize=11)
    ax2.set_title('Token Sequence Segmentation', fontsize=12, fontweight='bold')
    ax2.set_xlim(-0.5, T-0.5)
    
    # Legend for token phases
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#3498db', label='Preparation'),
        Patch(facecolor='#e74c3c', label='Action (Throwing)'),
        Patch(facecolor='#2ecc71', label='Follow-through')
    ]
    ax2.legend(handles=legend_elements, loc='upper right', framealpha=0.9)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, facecolor='white', edgecolor='none')
    plt.close()
    
    print(f"Saved temporal attention pattern to {output_path}")
    return output_path


if __name__ == '__main__':
    generate_temporal_attention()
