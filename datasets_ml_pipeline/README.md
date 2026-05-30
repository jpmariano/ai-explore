# Simple ML pipeline demo using Hugging Face Dataset
load dataset → tokenize → prepare tensors → DataLoader batches

# Steaming Dataset
Streaming lets training happen piece-by-piece.
Notice:
no full download
loads examples lazily
efficient for massive datasets

# Real Pipleine Overview
Raw Text
   ↓
Tokenizer
   ↓
Token IDs
   ↓
Batching
   ↓
Model Forward Pass
   ↓
Loss
   ↓
Backpropagation
   ↓
Weight Updates
   ↓
Training

# Core Technology: Apache Arrow
Arrow is a very fast columnar data format designed for analytics and ML.

# To see where datasets are saved in your computer
```bash
ls -la ~/.cache/huggingface/datasets/
```