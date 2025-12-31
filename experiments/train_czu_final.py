
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import time

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))
from dataset import CZUDataset
from skelelm import SkeleLM

# Configuration (Best Findings: "Deep")
CONFIG = {
    'dataset_path': r"D:\Haythem\Garbage Collector\CZU-MHAD-skeleton_mat",
    'input_dim': 100,
    'hidden_dim': 256,
    'embedding_dim': 128,
    'num_embeddings': 512,
    'num_heads': 4,
    'num_layers': 8,
    'lr': 5e-4,
    'batch_size': 16,
    'epochs': 50, # Increased for convergence
    'save_dir': 'checkpoints_czu'
}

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

def train():
    print(f"=== Starting Final CZU Training (Deep Config) ===")
    print(f"Hyperparameters: {CONFIG}")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    
    # 0. Setup
    if not os.path.exists(CONFIG['save_dir']):
        os.makedirs(CONFIG['save_dir'])
        
    # 1. Data
    print("Loading Datasets...")
    train_ds = CZUDataset(CONFIG['dataset_path'], split='train')
    test_ds = CZUDataset(CONFIG['dataset_path'], split='test')
    
    train_loader = DataLoader(train_ds, batch_size=CONFIG['batch_size'], shuffle=True, drop_last=True)
    test_loader = DataLoader(test_ds, batch_size=CONFIG['batch_size'], shuffle=False)
    
    num_classes = get_czu_classes(CONFIG['dataset_path'])
    if num_classes == 0: num_classes = 22 # Fallback
    print(f" Detected {num_classes} classes.")
    
    # 2. Model
    model = SkeleLM(
        input_dim=CONFIG['input_dim'],
        num_classes=num_classes,
        hidden_dim=CONFIG['hidden_dim'],
        embedding_dim=CONFIG['embedding_dim'],
        num_embeddings=CONFIG['num_embeddings'],
        num_heads=CONFIG['num_heads'],
        num_layers=CONFIG['num_layers'],
        dropout=0.1
    )
    model.to(device)
    
    # 3. Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG['epochs'])
    
    # 4. Loop
    best_acc = 0.0
    start_time = time.time()
    
    for epoch in range(CONFIG['epochs']):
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
            
        train_acc = 100 * correct / (total + 1e-8)
        
        # Validation
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                logits, vq_loss = model(x, mode='classify')
                pred = logits.argmax(dim=1)
                val_correct += (pred == y).sum().item()
                val_total += y.size(0)
        
        val_acc = 100 * val_correct / (val_total + 1e-8)
        scheduler.step()
        
        print(f"Epoch {epoch+1:02d}/{CONFIG['epochs']} | Loss: {train_loss/len(train_loader):.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")
        
        # Save Best
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(CONFIG['save_dir'], 'best_czu_model.pth'))
            print(f"  --> New Best Saved! ({best_acc:.2f}%)")
            
    total_time = (time.time() - start_time) / 60
    print(f"\nTraining Complete in {total_time:.1f} min.")
    print(f"Best Validation Accuracy: {best_acc:.2f}%")

if __name__ == '__main__':
    train()
