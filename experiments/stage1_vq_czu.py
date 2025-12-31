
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

# Configuration (Deep Config matching Stage 2 plans)
CONFIG = {
    'dataset_path': r"D:\Haythem\Garbage Collector\CZU-MHAD-skeleton_mat",
    'input_dim': 75, 
    'hidden_dim': 256,
    'embedding_dim': 128,
    'num_embeddings': 256, # Best
    'num_heads': 4,        # Compact
    'num_layers': 4,       # Compact
    'lr': 1e-3, 
    'batch_size': 32,
    'epochs': 30, # Sufficient for pre-training
    'save_dir': 'checkpoints_czu_refined'
}

def train_stage1():
    print(f"=== Starting Stage 1: VQ-VAE Pre-training on CZU ===")
    print(f"Hyperparameters: {CONFIG}")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 0. Setup
    if not os.path.exists(CONFIG['save_dir']):
        os.makedirs(CONFIG['save_dir'])
        
    # 1. Data
    print("Loading Dataset...")
    # For VQ, we can use both train and test data to learn the vocabulary (unsupervised)
    # But strictly speaking we should only use training split.
    train_ds = CZUDataset(CONFIG['dataset_path'], split='train')
    train_loader = DataLoader(train_ds, batch_size=CONFIG['batch_size'], shuffle=True, drop_last=True)
    
    # 2. Model
    model = SkeleLM(
        input_dim=CONFIG['input_dim'],
        num_classes=22, # Dummy, not used in reconstruct mode
        hidden_dim=CONFIG['hidden_dim'],
        embedding_dim=CONFIG['embedding_dim'],
        num_embeddings=CONFIG['num_embeddings'],
        num_heads=CONFIG['num_heads'],
        num_layers=CONFIG['num_layers'],
        dropout=0.1
    )
    model.to(device)
    
    # 3. Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG['lr'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)
    
    criterion = nn.MSELoss()
    
    print(f"  Training for {CONFIG['epochs']} epochs...")
    best_loss = float('inf')
    
    # 4. Loop
    start_time = time.time()
    
    for epoch in range(CONFIG['epochs']):
        model.train()
        total_recon = 0
        total_vq = 0
        
        for x, _ in train_loader: # Ignore labels
            x = x.to(device)
            
            optimizer.zero_grad()
            # Reconstruct Mode
            x_recon, vq_loss = model(x, mode='reconstruct')
            
            # Reconstruction Loss (MSE)
            recon_loss = criterion(x_recon, x)
            
            loss = recon_loss + vq_loss
            loss.backward()
            optimizer.step()
            
            total_recon += recon_loss.item()
            total_vq += vq_loss.item()
            
        avg_loss = (total_recon + total_vq) / len(train_loader)
        scheduler.step(avg_loss)
        
        # Codebook Usage Monitor
        with torch.no_grad():
            usage = model.get_codebook_usage() * 100
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{CONFIG['epochs']} | Loss: {avg_loss:.4f} (Recon: {total_recon/len(train_loader):.4f}) | Codebook Usage: {usage:.1f}%")
        
    # Save Pre-trained Weights
    save_path = os.path.join(CONFIG['save_dir'], 'czu_vq_pretrained.pth')
    torch.save(model.state_dict(), save_path)
    print(f"\nStage 1 Complete. Model saved to {save_path}")

if __name__ == '__main__':
    train_stage1()
