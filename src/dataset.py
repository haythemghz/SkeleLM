"""
SkeleLM: Skeleton Language Model
Dataset Loaders for NTU RGB+D 60

Supports both:
1. Pre-processed NPZ files (NTU60_CS.npz, NTU60_CV.npz)
2. Raw .skeleton files organized by class folders
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.interpolate import interp1d


class NTUDataset(Dataset):
    """
    NTU RGB+D 60 Dataset from pre-processed NPZ files.
    
    Args:
        npz_path: Path to NPZ file (e.g., NTU60_CS.npz)
        split: 'train' or 'test'
        target_length: Temporal resolution to normalize to
        normalize: Whether to apply per-sample normalization
    """
    def __init__(self, npz_path, split='train', target_length=100, normalize=True):
        print(f"Loading NTU data from {npz_path} (split: {split})...")
        data = np.load(npz_path, mmap_mode='r')
        
        if split == 'train':
            self.x = data['x_train']
            self.y = data['y_train']
        else:
            self.x = data['x_test']
            self.y = data['y_test']
            
        self.target_length = target_length
        self.normalize = normalize
        
        # Handle one-hot labels
        if self.y.ndim == 2:
            print("Converting one-hot labels to indices...")
            self.y = np.argmax(self.y, axis=1)
        
        print(f"Loaded {len(self.x)} samples.")
        
    def __len__(self):
        return len(self.x)
    
    def _preprocess(self, x):
        """Remove padding and interpolate to target length."""
        # Find valid frames (non-zero)
        valid_mask = np.any(x != 0, axis=1)
        valid_indices = np.where(valid_mask)[0]
        
        if len(valid_indices) == 0:
            return np.zeros((self.target_length, x.shape[1]))
        
        # Crop to valid range
        x_valid = x[valid_indices]
        T_valid = len(x_valid)
        
        # Interpolate to target length
        if T_valid != self.target_length:
            x_idx = np.linspace(0, T_valid - 1, num=T_valid)
            f = interp1d(x_idx, x_valid, axis=0, kind='linear', fill_value="extrapolate")
            new_idx = np.linspace(0, T_valid - 1, num=self.target_length)
            x_out = f(new_idx)
        else:
            x_out = x_valid
            
        # Per-sample normalization
        if self.normalize:
            mean = x_out.mean()
            std = x_out.std() + 1e-8
            x_out = (x_out - mean) / std
            
        return x_out.astype(np.float32)
    
    def __getitem__(self, idx):
        x = self._preprocess(self.x[idx])
        y = self.y[idx]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


class NTUSkeletonDataset(Dataset):
    """
    NTU RGB+D 60 from raw .skeleton files.
    
    Directory structure:
        root/train/A01/*.skeleton
        root/train/A02/*.skeleton
        ...
        root/test/A01/*.skeleton
        ...
    """
    def __init__(self, root_dir, split='train', target_length=100, 
                 max_bodies=2, num_joints=25, normalize=True):
        self.root_dir = root_dir
        self.split = split
        self.target_length = target_length
        self.max_bodies = max_bodies
        self.num_joints = num_joints
        self.normalize = normalize
        self.input_dim = max_bodies * num_joints * 3
        
        self.samples = []
        split_dir = os.path.join(root_dir, split)
        
        print(f"Loading NTU skeleton data from {split_dir}...")
        
        for action_folder in sorted(os.listdir(split_dir)):
            action_path = os.path.join(split_dir, action_folder)
            if not os.path.isdir(action_path):
                continue
            
            # A01 -> 0, A02 -> 1, etc.
            label = int(action_folder[1:]) - 1
            
            for skel_file in os.listdir(action_path):
                if skel_file.endswith('.skeleton'):
                    self.samples.append((os.path.join(action_path, skel_file), label))
        
        print(f"Loaded {len(self.samples)} samples.")
    
    def __len__(self):
        return len(self.samples)
    
    def _parse_skeleton(self, file_path):
        """Parse NTU .skeleton file format."""
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        frame_count = int(lines[0].strip())
        frames = []
        idx = 1
        
        for _ in range(frame_count):
            if idx >= len(lines):
                break
            body_count = int(lines[idx].strip())
            idx += 1
            
            frame_data = np.zeros((self.max_bodies, self.num_joints, 3))
            
            for b in range(min(body_count, self.max_bodies)):
                if idx >= len(lines):
                    break
                idx += 1  # Body info
                joint_count = int(lines[idx].strip())
                idx += 1
                
                for j in range(min(joint_count, self.num_joints)):
                    if idx >= len(lines):
                        break
                    joint_data = lines[idx].strip().split()
                    idx += 1
                    if len(joint_data) >= 3:
                        frame_data[b, j, :] = [
                            float(joint_data[0]), 
                            float(joint_data[1]), 
                            float(joint_data[2])
                        ]
                
                for _ in range(max(0, joint_count - self.num_joints)):
                    idx += 1
            
            for _ in range(max(0, body_count - self.max_bodies)):
                if idx >= len(lines):
                    break
                idx += 1
                if idx < len(lines):
                    extra_joints = int(lines[idx].strip())
                    idx += 1 + extra_joints
            
            frames.append(frame_data.flatten())
        
        return np.array(frames, dtype=np.float32)
    
    def _preprocess(self, x):
        """Interpolate and normalize."""
        T = x.shape[0]
        if T == 0:
            return np.zeros((self.target_length, self.input_dim), dtype=np.float32)
        
        if T != self.target_length:
            x_idx = np.linspace(0, T - 1, num=T)
            f = interp1d(x_idx, x, axis=0, kind='linear', fill_value="extrapolate")
            new_idx = np.linspace(0, T - 1, num=self.target_length)
            x = f(new_idx)
        
        if self.normalize:
            mean = x.mean()
            std = x.std() + 1e-8
            x = (x - mean) / std
            
        return x.astype(np.float32)
    
    def __getitem__(self, idx):
        file_path, label = self.samples[idx]
        
        try:
            data = self._parse_skeleton(file_path)
            data = self._preprocess(data)
        except Exception:
            data = np.zeros((self.target_length, self.input_dim), dtype=np.float32)
        
        return torch.from_numpy(data), torch.tensor(label, dtype=torch.long)



class CZUDataset(Dataset):
    """
    CZU-MHAD Dataset Loader (MAT files).
    
    Structure:
    root/cx_a{action}_t{trial}.mat
    
    Data shape in mat: (Frames, 100) -> We assume this is the feature vector.
    """
    def __init__(self, root_dir, split='train', target_length=100, normalize=True):
        self.root_dir = root_dir
        self.split = split
        self.target_length = target_length
        self.normalize = normalize
        
        self.samples = []
        
        print(f"Loading CZU data from {root_dir}...")
        
        all_files = []
        # Support recursive search in case of subfolders
        if os.path.isdir(root_dir):
            import glob
            all_files = glob.glob(os.path.join(root_dir, "**", "*.mat"), recursive=True)
            
        # Parse files
        # Filename format: cx_a{action}_t{trial}.mat
        # We need to split into train/test.
        # CZU-MHAD protocol: usually Cross-Subject (CS).
        # We'll implement a simple split: Subjects 1,2 to Train, 3,4,5 to Test?
        # Or cx = Camera/Subject?
        # Filename: cx could be camera X? or subject X?
        # Standard CZU-MHAD papers use Subject-independent protocol.
        # Let's assume filenames don't explicitly say subject (except maybe folder structure?).
        # If flat folder, we might need a protocol.
        # However, for hyperparam tuning, random split (80/20) is often acceptable if protocol is unclear.
        # Let's use Random Split based on file hash or simple indexing if no subject info.
        
        # Checking filename again: cx_a10_t1.mat
        # Where is subject? Maybe folder?
        # If simply all mixed, we'll do random split.
        
        for f in all_files:
            # Extract Label (a10 -> 9)
            basename = os.path.basename(f)
            try:
                # expecting ..._a{label}_...
                parts = basename.split('_')
                # Find the part starting with 'a'
                label_part = [p for p in parts if p.startswith('a') and p[1:].isdigit()][0]
                label = int(label_part[1:]) - 1
                self.samples.append((f, label))
            except Exception:
                continue
                
        # Split (Deterministic Shuffle)
        import random
        random.seed(42)
        random.shuffle(self.samples)
        
        split_idx = int(len(self.samples) * 0.8)
        if split == 'train':
            self.samples = self.samples[:split_idx]
        else:
            self.samples = self.samples[split_idx:]
            
        print(f"Loaded {len(self.samples)} samples for split {split}.")

    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            from scipy.io import loadmat
            mat = loadmat(path)
            # Find key: 'skeleton'
            if 'skeleton' in mat:
                x = mat['skeleton'] # (T, 100)
            else:
                # Fallback: finding first numeric array
                for k in mat:
                    if not k.startswith('__') and isinstance(mat[k], np.ndarray):
                        x = mat[k]
                        break
            
            # Preprocess
            T = x.shape[0]
            
            # CZU Fix: Shape is (T, 100) = (T, 25 joints * 4 channels)
            # The 4th channel (indices 3, 7, 11...) contains massive timestamps/garbage.
            # We must filter it out to keep only (X, Y, Z).
            if x.shape[1] == 100:
                try:
                    # Reshape to (T, 25, 4)
                    x_reshaped = x.reshape(T, 25, 4)
                    # Keep first 3 channels (X, Y, Z)
                    x_filtered = x_reshaped[:, :, :3]
                    # Flatten back to (T, 75)
                    x = x_filtered.reshape(T, 75)
                except Exception as e:
                    print(f"Error filtering CZU channels: {e}")
            
            if T != self.target_length:
                x_idx = np.linspace(0, T - 1, num=T)
                f = interp1d(x_idx, x, axis=0, kind='linear', fill_value="extrapolate")
                new_idx = np.linspace(0, T - 1, num=self.target_length)
                x = f(new_idx)
            
            if self.normalize:
                mean = x.mean()
                std = x.std() + 1e-8
                x = (x - mean) / std
                
            return torch.from_numpy(x.astype(np.float32)), torch.tensor(label, dtype=torch.long)
            
        except Exception as e:
            print(f"Error loading {path}: {e}")
            return torch.zeros(self.target_length, 100), torch.tensor(label, dtype=torch.long)

if __name__ == "__main__":
    # Test NPZ loader
    npz_path = r"D:\Haythem\Temp\archive\NTU60_CS.npz"
    if os.path.exists(npz_path):
        ds = NTUDataset(npz_path, split='train', target_length=100)
        x, y = ds[0]
        print(f"NPZ Dataset: {x.shape}, Label: {y}")
        
    # Test CZU Loader
    czu_path = r"D:\Haythem\Garbage Collector\CZU-MHAD-skeleton_mat"
    if os.path.exists(czu_path):
        print("\nTesting CZU Dataset...")
        ds = CZUDataset(czu_path, split='train')
        if len(ds) > 0:
            x, y = ds[0]
            print(f"CZU Sample: {x.shape}, Label: {y}")

