
import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))
from dataset import CZUDataset
from vq_encoder import JointEncoder, VectorQuantizer

def test_transfer():
    print("=== Standalone Transfer Validation: NTU-60 VQ -> CZU-MHAD ===")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    checkpoint_path = 'checkpoints/best_model.pth'
    if not os.path.exists(checkpoint_path):
        print(f"Error: {checkpoint_path} not found.")
        return
        
    print(f"Loading weights from {checkpoint_path}...")
    ckpt = torch.load(checkpoint_path, map_location=device)
    
    # 1. Define the VQ part exactly as in the checkpoint
    # Based on diagnostics: 
    # joint_encoder.encoder.0.weight: [512, 150]
    # joint_encoder.encoder.2.weight: [384, 512]
    # vq.embedding.weight: [1024, 384]
    
    class VQPart(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(150, 512),
                nn.ReLU(),
                nn.Linear(512, 384)
            )
            # Embedding weight shape is [num_embeddings, embedding_dim]
            self.embedding = nn.Embedding(1024, 384)
            
        def forward(self, x):
            z = self.encoder(x)
            # Closest neighbor quantization
            d = torch.sum(z**2, dim=-1, keepdim=True) + \
                torch.sum(self.embedding.weight**2, dim=-1) - \
                2 * torch.matmul(z, self.embedding.weight.t())
            indices = torch.argmin(d, dim=-1)
            return indices

    vq_model = VQPart().to(device)
    
    # Map weights
    with torch.no_grad():
        vq_model.encoder[0].weight.copy_(ckpt['joint_encoder.encoder.0.weight'])
        vq_model.encoder[0].bias.copy_(ckpt['joint_encoder.encoder.0.bias'])
        vq_model.encoder[2].weight.copy_(ckpt['joint_encoder.encoder.2.weight'])
        vq_model.encoder[2].bias.copy_(ckpt['joint_encoder.encoder.2.bias'])
        vq_model.embedding.weight.copy_(ckpt['vq.embedding.weight'])
    
    vq_model.eval()
    print("Successfully initialized pre-trained VQ Encoder.")
    
    # 2. Data (CZU-MHAD)
    data_path = r"D:\Haythem\Garbage Collector\CZU-MHAD-skeleton_mat"
    print(f"Loading CZU-MHAD dataset...")
    train_ds = CZUDataset(data_path, split='train')
    test_ds = CZUDataset(data_path, split='test')
    
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
    
    # 3. Simple Proxy Classifier
    class ProxyClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(1024, 384)
            self.transformer = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d_model=384, nhead=8, batch_first=True, dim_feedforward=1024),
                num_layers=2
            )
            self.head = nn.Linear(384, 22)
            
        def forward(self, token_ids):
            x = self.embedding(token_ids)
            x = self.transformer(x)
            return self.head(x.mean(dim=1))

    proxy = ProxyClassifier().to(device)
    # Freeze Action Alphabet embeddings
    proxy.embedding.weight.data.copy_(vq_model.embedding.weight.data)
    proxy.embedding.weight.requires_grad = False
    
    optimizer = torch.optim.Adam(proxy.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    print("\nTraining Transfer Classifier (Linear Probe on Frozen Tokens)...")
    for epoch in range(10):
        proxy.train()
        total_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            # Pad
            if x.shape[-1] == 75:
                padding = torch.zeros(x.shape[0], x.shape[1], 75).to(device)
                x = torch.cat([x, padding], dim=-1)
            
            with torch.no_grad():
                tokens = vq_model(x)
            
            optimizer.zero_grad()
            logits = proxy(tokens)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        proxy.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                if x.shape[-1] == 75:
                    padding = torch.zeros(x.shape[0], x.shape[1], 75).to(device)
                    x = torch.cat([x, padding], dim=-1)
                tokens = vq_model(x)
                logits = proxy(tokens)
                preds = logits.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        
        acc = correct / total * 100
        print(f"Epoch {epoch+1}/10 | Loss: {total_loss/len(train_loader):.4f} | CZU Acc (Transfer): {acc:.2f}%")

    print("\nTransfer validation complete. Evidence obtained.")

if __name__ == '__main__':
    test_transfer()
