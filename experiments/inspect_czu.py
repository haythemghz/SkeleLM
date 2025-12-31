import os
import glob
import scipy.io
import numpy as np

def inspect_mat():
    root = r"D:\Haythem\Garbage Collector\CZU-MHAD-skeleton_mat"
    print(f"Searching in {root}...")
    
    files = glob.glob(os.path.join(root, "**", "*.mat"), recursive=True)
    if not files:
        print("No .mat files found.")
        return
        
    f = files[0]
    print(f"Inspecting {f}...")
    
    try:
        mat = scipy.io.loadmat(f)
        print("Keys:", mat.keys())
        
        for k in mat.keys():
            if k.startswith('__'): continue
            val = mat[k]
            print(f"Key: {k}, Type: {type(val)}")
            if isinstance(val, np.ndarray):
                print(f"  Shape: {val.shape}")
                
    except Exception as e:
        print(f"Error: {e}")

if __name__ == '__main__':
    inspect_mat()
