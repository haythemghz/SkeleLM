# SkeleLM: Skeleton Language Model

This repository contains the core implementation of SkeleLM for skeleton-based action recognition.

## Setup
```bash
pip install -r requirements.txt
```

## Training
To train the model on NTU-60 (X-View):
```bash
python train.py --config base
```

## Structure
- `src/`: Core architecture (VQ-VAE, Pose Transformer).
- `train.py`: Main training and evaluation script.
- `Dockerfile`: Environment for reproducibility.
