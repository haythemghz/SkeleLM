
import os
import sys
import torch
import torch.nn as nn

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))
from skelelm import SkeleLM, create_skelelm

def diag():
    device = 'cpu'
    checkpoint_path = 'checkpoints/best_model.pth'
    ckpt = torch.load(checkpoint_path, map_location=device)
    
    # Try different configs
    configs = ['tiny', 'compact', 'base', 'large']
    for cfg_name in configs:
        print(f"\n--- Testing Config: {cfg_name} ---")
        model = create_skelelm(config=cfg_name, num_classes=60, input_dim=150)
        
        mismatches = []
        for k, v in model.state_dict().items():
            if k in ckpt:
                if v.shape != ckpt[k].shape:
                    mismatches.append(f"{k}: model={v.shape} vs ckpt={ckpt[k].shape}")
            else:
                mismatches.append(f"{k}: missing in checkpoint")
        
        if not mismatches:
            print(f"Config '{cfg_name}' matches EXACTLY!")
            return
        else:
            print(f"Mismatches found ({len(mismatches)}):")
            for m in mismatches[:5]:
                print(f"  {m}")

if __name__ == '__main__':
    diag()
