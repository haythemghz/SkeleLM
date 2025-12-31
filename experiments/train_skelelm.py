"""
SkeleLM: Skeleton Language Model
Training Script for NTU RGB+D 60

Two-stage training:
  Stage 1: VQ pretraining with reconstruction loss
  Stage 2: End-to-end fine-tuning with classification loss
"""

import os
import sys
import argparse
import logging
from datetime import datetime

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from skelelm import create_skelelm
from dataset import NTUDataset, NTUSkeletonDataset


def setup_logger(save_dir, name='train'):
    os.makedirs(save_dir, exist_ok=True)
    log_file = os.path.join(save_dir, f'{name}_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)


def get_dataset(data_path, split, target_length, normalize=True):
    """Factory function to create appropriate dataset based on path type."""
    if os.path.isfile(data_path) and data_path.endswith('.npz'):
        return NTUDataset(data_path, split=split, target_length=target_length, normalize=normalize)
    elif os.path.isdir(data_path):
        return NTUSkeletonDataset(data_path, split=split, target_length=target_length, normalize=normalize)
    else:
        raise ValueError(f"Invalid data path: {data_path}")


def train_vq_epoch(model, loader, optimizer, device, epoch, logger):
    """Train VQ encoder with reconstruction loss."""
    model.train()
    total_loss = 0
    total_recon = 0
    total_vq = 0
    
    for batch_idx, (x, _) in enumerate(loader):
        x = x.to(device)
        
        optimizer.zero_grad()
        x_recon, vq_loss = model(x, mode='reconstruct')
        
        recon_loss = F.mse_loss(x, x_recon)
        loss = recon_loss + vq_loss
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        total_recon += recon_loss.item()
        total_vq += vq_loss.item()
        
        if batch_idx % 50 == 0:
            codebook_usage = model.get_codebook_usage()
            logger.info(f"VQ Epoch {epoch} [{batch_idx}/{len(loader)}] "
                       f"Recon: {recon_loss.item():.4f} VQ: {vq_loss.item():.4f} "
                       f"Codebook: {codebook_usage*100:.1f}%")
    
    avg_loss = total_loss / len(loader)
    avg_recon = total_recon / len(loader)
    avg_vq = total_vq / len(loader)
    
    return avg_loss, avg_recon, avg_vq


def train_classifier_epoch(model, loader, optimizer, criterion, device, epoch, logger):
    """Train classifier end-to-end."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        logits, vq_loss = model(x, mode='classify')
        
        ce_loss = criterion(logits, y)
        loss = ce_loss + 0.1 * vq_loss  # Small VQ regularization
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = logits.max(1)
        total += y.size(0)
        correct += predicted.eq(y).sum().item()
        
        if batch_idx % 50 == 0:
            acc = 100. * correct / total
            logger.info(f"Epoch {epoch} [{batch_idx}/{len(loader)}] "
                       f"Loss: {loss.item():.4f} Acc: {acc:.2f}%")
    
    avg_loss = total_loss / len(loader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Evaluate classification performance."""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits, _ = model(x, mode='classify')
        
        loss = criterion(logits, y)
        total_loss += loss.item()
        
        _, predicted = logits.max(1)
        total += y.size(0)
        correct += predicted.eq(y).sum().item()
    
    avg_loss = total_loss / len(loader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy


def main(args):
    logger = setup_logger(args.save_dir)
    logger.info(f"SkeleLM Training with args: {args}")
    
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Device: {device}")
    
    # Data
    train_ds = get_dataset(args.data_path, split='train', target_length=args.seq_len, normalize=True)
    test_ds = get_dataset(args.data_path, split='test', target_length=args.seq_len, normalize=True)
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=True)
    
    logger.info(f"Train: {len(train_ds)}, Test: {len(test_ds)}")
    
    # Model
    model = create_skelelm(
        config=args.model_config,
        num_classes=args.num_classes,
        input_dim=args.input_dim
    ).to(device)
    
    logger.info(f"Model Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    criterion = nn.CrossEntropyLoss()
    
    # Resume logic
    start_epoch = 1
    if args.resume and os.path.exists(args.resume):
        logger.info(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint)
        # Note: In a production script we'd also load optimizer/scheduler state
        # For simplicity here we just load weights
    
    # ========== Stage 1: VQ Pretraining ==========
    if args.vq_epochs > 0:
        logger.info("="*50)
        logger.info("Stage 1: VQ Pretraining (Reconstruction)")
        logger.info("="*50)
        
        vq_optimizer = torch.optim.AdamW(model.parameters(), lr=args.vq_lr, weight_decay=1e-4)
        vq_scheduler = CosineAnnealingLR(vq_optimizer, T_max=args.vq_epochs)
        
        for epoch in range(1, args.vq_epochs + 1):
            loss, recon, vq = train_vq_epoch(model, train_loader, vq_optimizer, device, epoch, logger)
            vq_scheduler.step()
            
            logger.info(f"VQ Epoch {epoch}/{args.vq_epochs} | "
                       f"Loss: {loss:.4f} Recon: {recon:.4f} VQ: {vq:.4f} | "
                       f"Codebook: {model.get_codebook_usage()*100:.1f}%")
            
            # Save intermediate VQ checkpoint
            vq_epoch_path = os.path.join(args.save_dir, 'vq_latest.pth')
            torch.save(model.state_dict(), vq_epoch_path)
        
        # Save VQ checkpoint
        vq_path = os.path.join(args.save_dir, 'vq_pretrained.pth')
        torch.save(model.state_dict(), vq_path)
        logger.info(f"VQ checkpoint saved to {vq_path}")
    
    # ========== Stage 2: Classifier Training ==========
    logger.info("="*50)
    logger.info("Stage 2: Classifier Fine-tuning")
    logger.info("="*50)
    
    # Optionally freeze VQ
    if args.freeze_vq:
        model.freeze_vq()
        logger.info("VQ encoder frozen for classifier training")
    
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=1e-4
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    best_acc = 0.0
    
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_classifier_epoch(
            model, train_loader, optimizer, criterion, device, epoch, logger
        )
        val_loss, val_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()
        
        logger.info(f"Epoch {epoch}/{args.epochs} | "
                   f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
                   f"Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}% | "
                   f"LR: {scheduler.get_last_lr()[0]:.6f}")
        
        if val_acc > best_acc:
            best_acc = val_acc
            save_path = os.path.join(args.save_dir, 'best_model.pth')
            torch.save(model.state_dict(), save_path)
            logger.info(f"New Best! {best_acc:.2f}%")
    
    logger.info("="*50)
    logger.info(f"Training Complete! Best Accuracy: {best_acc:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='SkeleLM Training')
    
    # Data
    parser.add_argument('--data_path', type=str, default=r"D:\Haythem\Temp\archive\NTU60_CS.npz")
    parser.add_argument('--save_dir', type=str, default='checkpoints')
    parser.add_argument('--seq_len', type=int, default=100)
    parser.add_argument('--input_dim', type=int, default=150)
    parser.add_argument('--num_classes', type=int, default=60)
    
    # Model
    parser.add_argument('--model_config', type=str, default='large', choices=['tiny', 'base', 'large'])
    
    # VQ Pretraining
    parser.add_argument('--vq_epochs', type=int, default=10, help='VQ pretraining epochs (0 to skip)')
    parser.add_argument('--vq_lr', type=float, default=1e-3)
    parser.add_argument('--freeze_vq', action='store_true', help='Freeze VQ during classifier training')
    
    # Classifier Training
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32) # Reduced for 'large' config memory
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--resume', type=str, default='', help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    main(args)
