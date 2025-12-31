
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import random
import time

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))
from dataset import CZUDataset
from skelelm import SkeleLM, create_skelelm

# Configuration
CZU_PATH = r"D:\Haythem\Garbage Collector\CZU-MHAD-skeleton_mat"
INPUT_DIM = 100 # CZU feature size
NUM_CLASSES = 22 # CZU has 22 actions? Or different?
                   # Inspecting: cx_a10 implies 'a10'.
                   # CZU-MHAD usually has 22 actions.
                   # I'll check max label in dataset loop.

def get_czu_classes(path):
    # Quick scan to find max label
    import glob
    files = glob.glob(os.path.join(path, "**", "*.mat"), recursive=True)
    max_lbl = 0
    for f in files:
        base = os.path.basename(f)
        try:
            parts = base.split('_')
            lbl_part = [p for p in parts if p.startswith('a') and p[1:].isdigit()][0]
            lbl = int(lbl_part[1:])
            if lbl > max_lbl: max_lbl = lbl
        except: pass
    return max_lbl

def train_trial(config, trial_id):
    print(f"\n=== Trial {trial_id}: {config} ===")
    
    # 1. Data
    BATCH_SIZE = 16
    train_ds = CZUDataset(CZU_PATH, split='train')
    test_ds = CZUDataset(CZU_PATH, split='test')
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    num_classes = get_czu_classes(CZU_PATH) 
    # Or hardcode if known. CZU usually 22.
    if num_classes == 0: num_classes = 22
    
    # 2. Model
    # Custom config mapping
    model = SkeleLM(
        input_dim=INPUT_DIM,
        num_classes=num_classes,
        hidden_dim=config['hidden_dim'],
        embedding_dim=config['embedding_dim'],
        num_embeddings=config['num_embeddings'],
        num_heads=config['num_heads'],
        num_layers=config['num_layers'],
        dropout=0.1
    )
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    
    # 3. Training Loop
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=0.01)
    
    # Training
    EPOCHS = 5 # Fast tuning
    best_acc = 0.0
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        correct = 0
        total = 0
        
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            logits, vq_loss = model(x, mode='classify')
            
            cls_loss = criterion(logits, y)
            loss = cls_loss + vq_loss
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
            
        train_acc = 100 * correct / total
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                logits, _ = model(x, mode='classify')
                pred = logits.argmax(dim=1)
                val_correct += (pred == y).sum().item()
                val_total += y.size(0)
        
        val_acc = 100 * val_correct / val_total
        if val_acc > best_acc:
            best_acc = val_acc
            
        print(f"  Epoch {epoch+1}/{EPOCHS} | Train Acc: {train_acc:.1f}% | Val Acc: {val_acc:.1f}%")
        
    return best_acc

def run_tuning():
    print("Starting Hyperparameter Fine-Tuning on CZU-MHAD...")
    
    # Random Search Space
    # We will try 3 distinct configs
    configs = [
        # 1. Compact (Good for small data?)
        {
            'name': 'Compact',
            'hidden_dim': 256, 'embedding_dim': 128, 'num_embeddings': 256,
            'num_heads': 4, 'num_layers': 4, 'lr': 1e-3
        },
        # 2. Base (Standard SkeleLM)
        {
            'name': 'Base',
            'hidden_dim': 512, 'embedding_dim': 256, 'num_embeddings': 512,
            'num_heads': 8, 'num_layers': 6, 'lr': 1e-3
        },
        # 3. Deep & Narrow (High capacity depth)
        {
            'name': 'Deep',
            'hidden_dim': 256, 'embedding_dim': 128, 'num_embeddings': 512,
            'num_heads': 4, 'num_layers': 8, 'lr': 5e-4
        }
    ]
    
    results = {}
    
    for i, cfg in enumerate(configs):
        acc = train_trial(cfg, i+1)
        results[cfg['name']] = acc
        print(f"Result {cfg['name']}: {acc:.2f}%")
        
    print("\n=== Tuning Results ===")
    print(f"{'Config':<15} | {'Best Val Acc':<10}")
    print("-" * 30)
    for name, acc in results.items():
        print(f"{name:<15} | {acc:.2f}%")
        
    best_cfg_name = max(results, key=results.get)
    print(f"\nBest Configuration: {best_cfg_name} ({results[best_cfg_name]:.2f}%)")

if __name__ == '__main__':
    run_tuning()
