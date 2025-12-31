# SkeleLM: Skeleton Language Model

A novel framework for skeleton-based action recognition that treats skeletal sequences as natural language.

## Core Innovation

Instead of processing continuous skeleton coordinates directly, SkeleLM:
1. **Tokenizes poses** using Vector Quantization (VQ-VAE)
2. **Treats actions as sentences** of discrete pose tokens
3. **Classifies using Transformers** operating on symbolic sequences

This is analogous to how GPT/BERT process text—leverage the power of discrete representations and self-attention.

## Theoretical Motivation

- **Information Bottleneck**: VQ compresses noisy continuous data into clean discrete tokens
- **Compositionality**: Actions are compositions of atomic poses, like sentences are compositions of words
- **Generalization**: Shared pose tokens across actions enable compositional generalization

## Project Structure

```
SkeleLM/
├── src/
│   ├── vq_encoder.py        # VQ-VAE for pose tokenization
│   ├── pose_transformer.py  # Transformer encoder for classification
│   ├── skelelm.py           # Complete model assembly
│   └── dataset.py           # NTU dataset loaders
├── experiments/
│   └── train_skelelm.py     # Training script
├── checkpoints/             # Model checkpoints
├── data/                    # Dataset links/symlinks
└── docs/                    # Paper and documentation
```

## Quick Start

```bash
# Train on NTU-60 xSub
python experiments/train_skelelm.py \
    --data_path "D:\Haythem\Temp\archive\NTU60_CS.npz" \
    --model_config base \
    --vq_epochs 10 \
    --epochs 30 \
    --batch_size 64

# Skip VQ pretraining (end-to-end training)
python experiments/train_skelelm.py \
    --data_path "D:\Haythem\Temp\archive\NTU60_CS.npz" \
    --vq_epochs 0 \
    --epochs 50
```

## Model Configurations

| Config | Embedding | Vocab | Layers | Heads | Params |
|:-------|:----------|:------|:-------|:------|:-------|
| tiny   | 128       | 256   | 3      | 4     | ~2M    |
| base   | 256       | 512   | 6      | 8     | ~10M   |
| large  | 384       | 1024  | 8      | 12    | ~25M   |

## Requirements

- PyTorch >= 2.0
- scipy
- numpy

## References

- van den Oord et al., "Neural Discrete Representation Learning" (VQ-VAE), NeurIPS 2017
- Vaswani et al., "Attention Is All You Need", NeurIPS 2017
- Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers", NAACL 2019
