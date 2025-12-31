
import os
import sys
import torch
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../src'))
from dataset import CZUDataset

def debug_data():
    czu_path = r"D:\Haythem\Garbage Collector\CZU-MHAD-skeleton_mat"
    print(f"Checking data at: {czu_path}")
    
    # Check RAW data (normalize=False)
    ds = CZUDataset(czu_path, split='train', normalize=False)
    
    if len(ds) == 0:
        print("Dataset is empty!")
        return

    print("\n--- Inspecting First RAW Sample After Fix ---")
    x, y = ds[0] # Should be (100, 75)
    
    print(f"Sample 0 Shape: {x.shape}")
    print(f"Range: [{x.min():.4f}, {x.max():.4f}]")
    print(f"Mean: {x.mean():.4f}")
    
    if x.shape[1] == 75:
        print("SUCCESS: Data flattened to 75 dimensions.")
    else:
        print(f"FAILURE: Data shape is {x.shape[1]}, expected 75.")
        
    if x.max() < 1000:
        print("SUCCESS: No massive outliers found.")
    else:
        print("FAILURE: Massive outliers still present!")


if __name__ == '__main__':
    debug_data()
