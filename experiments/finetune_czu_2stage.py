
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

# Global Config
DATASET_PATH = r"D:\Haythem\Garbage Collector\CZU-MHAD-skeleton_mat"
INPUT_DIM = 75
NUM_CLASSES = 22
EPOCHS_VQ = 10
EPOCHS_CLS = 10
BATCH_SIZE = 16

PARAMS_GRID = [
    {
        'name': 'Compact',
        'hidden_dim': 256, 'embedding_dim': 128, 'num_embeddings': 256,
        'num_heads': 4, 'num_layers': 4, 'lr': 1e-3
    },
    {
        'name': 'Base',
        'hidden_dim': 512, 'embedding_dim': 256, 'num_embeddings': 512,
        'num_heads': 8, 'num_layers': 6, 'lr': 1e-3
    },
    {
        'name': 'Deep', # Previous best
        'hidden_dim': 256, 'embedding_dim': 128, 'num_embeddings': 512,
        'num_heads': 4, 'num_layers': 8, 'lr': 5e-4
    },
    {
        'name': 'Wide',
        'hidden_dim': 512, 'embedding_dim': 256, 'num_embeddings': 512,
        'num_heads': 8, 'num_layers': 4, 'lr': 1e-3
    }
]

def run_trial(config):
    print(f"\n=== Testing Config: {config['name']} ===")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Init Model
    model = SkeleLM(
        input_dim=INPUT_DIM,
        num_classes=NUM_CLASSES,
        hidden_dim=config['hidden_dim'],
        embedding_dim=config['embedding_dim'],
        num_embeddings=config['num_embeddings'],
        num_heads=config['num_heads'],
        num_layers=config['num_layers'],
        dropout=0.1
    )
    model.to(device)
    
    # -------------------------
    # STAGE 1: VQ Pre-training
    # -------------------------
    print(f"  [Stage 1] VQ Training ({EPOCHS_VQ} Epochs)...")
    train_ds = CZUDataset(DATASET_PATH, split='train')
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    
    optimizer_vq = optim.AdamW(model.parameters(), lr=config['lr'])
    
    for epoch in range(EPOCHS_VQ):
        model.train()
        total_loss = 0
        for x, _ in train_loader:
            x = x.to(device)
            optimizer_vq.zero_grad()
            x_recon, vq_loss = model(x, mode='reconstruct')
            recon_loss = nn.MSELoss()(x_recon, x)
            loss = recon_loss + vq_loss
            loss.backward()
            optimizer_vq.step()
            total_loss += loss.item()
            
    print(f"  [Stage 1] Final VQ Loss: {total_loss/len(train_loader):.4f}")
    
    # -------------------------
    # STAGE 2: Finetuning
    # -------------------------
    print(f"  [Stage 2] Classifier Training ({EPOCHS_CLS} Epochs)...")
    
    # Freeze VQ
    model.freeze_vq()
    
    # New Optimizer for Transformer only
    optimizer_cls = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                                lr=config['lr'])
    
    test_ds = CZUDataset(DATASET_PATH, split='test')
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    criterion = nn.CrossEntropyLoss()
    best_acc = 0.0
    
    for epoch in range(EPOCHS_CLS):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer_cls.zero_grad()
            logits, _ = model(x, mode='classify')
            loss = criterion(logits, y)
            loss.backward()
            optimizer_cls.step()
            
        # Validation
        model.eval()
        correct = 0; total = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                logits, _ = model(x, mode='classify')
                pred = logits.argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        
        acc = 100 * correct / (total + 1e-8)
        if acc > best_acc: best_acc = acc
        # print(f"    Ep {epoch+1}: {acc:.2f}%")
        
    print(f"  [Result] Best Validation Accuracy: {best_acc:.2f}%")
    return best_acc

def run_study():
    results = {}
    print("Starting 2-Stage Hyperparameter Search on CZU...")
    
    for cfg in PARAMS_GRID:
        try:
            acc = run_trial(cfg)
            results[cfg['name']] = acc
        except Exception as e:
            print(f"Failed config {cfg['name']}: {e}")
            results[cfg['name']] = 0.0
            
    print("\n=== FINAL RESULTS (2-Stage, 10 Epochs) ===")
    print(f"{'Config':<15} | {'Acc':<10}")
    print("-" * 30)
    for k, v in results.items():
        print(f"{k:<15} | {v:.2f}%")
        
    best_name = max(results, key=results.get)
    print(f"\nBest Config: {best_name} ({results[best_name]:.2f}%)")

if __name__ == '__main__':
    run_study()
