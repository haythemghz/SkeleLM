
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

# Configuration
CONFIG = {
    'dataset_path': r"D:\Haythem\Garbage Collector\CZU-MHAD-skeleton_mat",
    'input_dim': 75, 
    'hidden_dim': 256,
    'embedding_dim': 128,
    'num_embeddings': 256, # Best
    'num_heads': 4,        # Compact
    'num_layers': 4,       # Compact
    'lr': 5e-4, 
    'batch_size': 16,
    'epochs': 150,
    'pretrained_vq_path': 'checkpoints_czu_refined/czu_vq_pretrained.pth',
    'save_dir': 'checkpoints_czu_refined'
}

def get_czu_classes(path):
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

def train_stage2():
    print(f"=== Starting Stage 2: Fine-Tuning with Pre-trained VQ ===")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 0. Setup
    if not os.path.exists(CONFIG['save_dir']):
        os.makedirs(CONFIG['save_dir'])
        
    num_classes = get_czu_classes(CONFIG['dataset_path'])
    if num_classes == 0: num_classes = 22
    
    # 1. Model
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
    
    # 2. Load Pretraining
    print(f"Loading VQ Pre-trained weights from {CONFIG['pretrained_vq_path']}...")
    checkpoint = torch.load(CONFIG['pretrained_vq_path'], map_location=device)
    # Load compatible keys (VQ/Encoder/Decoder)
    model_dict = model.state_dict()
    # Filter out mismatching keys (e.g. classifier head if any, or size mismatch)
    # Since we use same architecture params, keys should match for VQ parts.
    pretrained_dict = {k: v for k, v in checkpoint.items() if k in model_dict}
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)
    print(f"Loaded {len(pretrained_dict)} keys.")
    
    model.to(device)
    
    # 3. Strategy: Freeze VQ?
    # Usually we freeze Codebook to keep "Action Alphabet" stable, but maybe fine-tune slightly?
    # Let's freeze for first 10 epochs then unfreeze? Or just freeze.
    # The paper implies fixed codebook.
    print("Freezing VQ Encoder/Codebook...")
    model.freeze_vq()
    
    # 4. Data
    train_ds = CZUDataset(CONFIG['dataset_path'], split='train')
    test_ds = CZUDataset(CONFIG['dataset_path'], split='test')
    train_loader = DataLoader(train_ds, batch_size=CONFIG['batch_size'], shuffle=True, drop_last=True)
    test_loader = DataLoader(test_ds, batch_size=CONFIG['batch_size'], shuffle=False)
    
    # 5. Optimizer
    # Only filter for requires_grad=True
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                           lr=CONFIG['lr'], weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10, verbose=True)
    criterion = nn.CrossEntropyLoss()
    
    # 6. Loop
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
            # Mode='classify' uses frozen VQ to get tokens -> Transformer -> Logits
            logits, vq_loss = model(x, mode='classify')
            
            loss = criterion(logits, y)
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
        scheduler.step(val_acc)
        
        print(f"Epoch {epoch+1:02d}/{CONFIG['epochs']} | Loss: {train_loss/len(train_loader):.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(CONFIG['save_dir'], 'best_czu_stage2.pth'))
            
    total_time = (time.time() - start_time) / 60
    print(f"\nStage 2 Complete in {total_time:.1f} min.")
    print(f"Best Validation Accuracy: {best_acc:.2f}%")

if __name__ == '__main__':
    train_stage2()
