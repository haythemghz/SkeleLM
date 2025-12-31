"""
SkeleLM Failure Analysis & Confusion Matrix Generation
1. Loads trained SkeleLM models.
2. Performs inference on test datasets.
3. Generates Confusion Matrices (Normalized).
4. Identifies Top-K confused action pairs.
"""

import os
import sys
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))
import skelelm
from skelelm import create_skelelm
from dataset import NTUDataset, CZUDataset

print(f"DEBUG: skelelm file = {skelelm.__file__}")
print(f"DEBUG: SkeleLM init args = {skelelm.SkeleLM.__init__.__code__.co_varnames}")

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def analyze_model(dataset_name, model_config, checkpoint_path, num_classes, data_path):
    print(f"\n--- Analyzing {dataset_name} ---")
    
    # 1. Load Data
    if dataset_name == 'NTU-60':
        dataset = NTUDataset(data_path, split='test')
        class_names = [f"A{i+1}" for i in range(num_classes)] # Simplified
    else:
        dataset = CZUDataset(data_path, split='test')
        # Standard CZU names (indices 0..21)
        # Based on CZU documentation / metadata
        class_names = [f"Act {i+1}" for i in range(num_classes)]

    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    
    # 2. Load Model
    input_dim = 150 if dataset_name == 'NTU-60' else 75
    model = create_skelelm(model_config, num_classes=num_classes, input_dim=input_dim)
    
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    print(f"INTERNAL DEBUG: {dataset_name} model classifier = {model.pose_transformer.classifier[1]}")
    if 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'], strict=False)
    else:
        model.load_state_dict(checkpoint, strict=False)
    
    model.to(DEVICE)
    model.eval()
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEVICE)
            logits = model(x)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.numpy())
            
    # 3. Compute Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds, labels=range(num_classes))
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    # 4. Find Top-3 Confusions
    confusions = []
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and cm[i, j] > 0:
                confusions.append((i, j, cm[i, j]))
    
    confusions.sort(key=lambda x: x[2], reverse=True)
    print(f"Top 3 Confusions in {dataset_name}:")
    for i, j, count in confusions[:3]:
        print(f"  {class_names[i]} confused with {class_names[j]}: {count} samples")
        
    # 5. Plot
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_norm, cmap='YlGnBu', xticklabels=False, yticklabels=False)
    plt.title(f"Confusion Matrix: {dataset_name} (SkeleLM)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    
    save_path = f"docs/figures/confmat_{dataset_name.lower().replace('-', '')}.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Confusion matrix saved to {save_path}")

if __name__ == '__main__':
    # Analyze CZU (Refined run)
    analyze_model(
        dataset_name='CZU-MHAD',
        model_config='compact',
        checkpoint_path='checkpoints_czu_refined/best_czu_stage2.pth',
        num_classes=22,
        data_path=r"D:\Haythem\Garbage Collector\CZU-MHAD-skeleton_mat"
    )
    
    # Analyze NTU (Original run - assume it exists in checkpoints/)
    if os.path.exists('checkpoints/best_model.pth'):
        analyze_model(
            dataset_name='NTU-60',
            model_config='large',
            checkpoint_path='checkpoints/best_model.pth',
            num_classes=60,
            data_path=r"D:\Haythem\Temp\archive"
        )
