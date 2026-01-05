# Indian Sign Language to English Translation System

A lightweight, mobile-compatible PyTorch implementation for translating Indian Sign Language (ISL) gesture sequences to continuous English sentences using pre-extracted MediaPipe landmarks.

## 🏗️ Architecture Overview

```
Input: (T, 138) landmark sequences
       ↓
┌─────────────────────────────────────────────────────┐
│  INPUT PROJECTION                                   │
│  Linear(138 → 128) + LayerNorm + ReLU              │
│  + Positional Encoding                              │
└─────────────────────────────────────────────────────┘
       ↓
┌─────────────────────────────────────────────────────┐
│  RESIDUAL TCN ENCODER                               │
│  Block 1: Conv1D(128→128, k=3, d=1) + Residual     │
│  Block 2: Conv1D(128→192, k=3, d=2) + Residual     │
│  Block 3: Conv1D(192→192, k=3, d=4) + Residual     │
│  BatchNorm + ReLU + Dropout(0.3) per block          │
└─────────────────────────────────────────────────────┘
       ↓
┌─────────────────────────────────────────────────────┐
│  GRU DECODER WITH CROSS-ATTENTION                   │
│  Token Embedding(vocab → 192)                       │
│  2-Layer GRU(192, dropout=0.2)                      │
│  Multi-Head Attention(4 heads × 48 dims)            │
│  Linear(192 → vocab_size)                           │
└─────────────────────────────────────────────────────┘
       ↓
Output: English sentence tokens
```

## 📁 Project Structure

```
scam/
├── model.py          # Model architecture (Encoder, Decoder, Attention)
├── dataset.py        # Dataset & DataLoader with augmentation
├── train.py          # Training with knowledge distillation
├── inference.py      # Greedy and beam search decoding
├── test.py           # Evaluation (WER, CER, BLEU)
├── quantize.py       # Dynamic INT8 quantization
├── export.py         # TorchScript & ONNX export
├── main.py           # Main entry point
├── colab_train.py    # Google Colab training script
├── requirements.txt  # Dependencies
└── README.md         # This file
```

## 🚀 Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Run Demo

```bash
python main.py --demo
```

This will:
1. Generate synthetic data
2. Create teacher and student models
3. Run a quick training demonstration
4. Perform inference
5. Quantize the model
6. Export for deployment

### Full Training

```bash
# Train with synthetic data
python train.py --use_synthetic --epochs 100 --batch_size 16

# Train with real data (implement data loading first)
python train.py --data_dir /path/to/data --epochs 100
```

### Evaluation

```bash
python test.py --checkpoint checkpoints/best_model.pt --vocab checkpoints/vocab.json
```

### Inference

```bash
python inference.py --checkpoint checkpoints/best_model.pt --vocab checkpoints/vocab.json
```

### Quantization

```bash
python quantize.py --checkpoint checkpoints/best_model.pt --vocab checkpoints/vocab.json
```

### Export

```bash
# Export all formats
python export.py --checkpoint checkpoints/best_model.pt --format all

# Export specific format
python export.py --checkpoint checkpoints/best_model.pt --format torchscript
python export.py --checkpoint checkpoints/best_model.pt --format onnx
```

## 📊 Model Specifications

### Student Model (~880K parameters)
| Component | Parameters |
|-----------|------------|
| Input Projection | ~18K |
| TCN Encoder | ~258K |
| Token Embedding | ~7K |
| GRU Decoder (2-layer) | ~442K |
| Cross-Attention | ~147K |
| Output Projection | ~7K |

### Teacher Model (~1.8M parameters)
- Larger encoder: 128 → 256 channels
- Larger decoder: 256 hidden units

## 🔧 Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning Rate | 3×10⁻⁴ |
| Batch Size | 8-16 |
| Gradient Clipping | 5.0 |
| Label Smoothing | 0.1 |
| Distillation α | 0.7 |
| Temperature | 4.0 |

## 📱 Mobile Deployment

### TorchScript (Android/iOS)
```python
import torch

# Load exported model
model = torch.jit.load("exports/encoder_torchscript.pt")

# Inference
landmarks = torch.randn(1, 60, 138)
output = model(landmarks)
```

### ONNX (Cross-platform)
```python
import onnxruntime as ort

# Load model
session = ort.InferenceSession("exports/encoder.onnx")

# Inference
import numpy as np
landmarks = np.random.randn(1, 60, 138).astype(np.float32)
output = session.run(None, {"landmarks": landmarks})
```

### TensorFlow Lite
```bash
# Convert from ONNX
pip install onnx-tf tensorflow

python -c "
import onnx
from onnx_tf.backend import prepare
import tensorflow as tf

onnx_model = onnx.load('exports/encoder.onnx')
tf_rep = prepare(onnx_model)
tf_rep.export_graph('exports/saved_model')

converter = tf.lite.TFLiteConverter.from_saved_model('exports/saved_model')
tflite_model = converter.convert()
open('exports/model.tflite', 'wb').write(tflite_model)
"
```

## 📈 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| WER | Word Error Rate (lower is better) |
| CER | Character Error Rate (lower is better) |
| BLEU | Bilingual Evaluation Understudy (higher is better) |

## 🔄 Data Format

### Input
- Shape: `(T, 138)` where T is variable (max 90 frames)
- 46 keypoints × 3 coordinates (x, y, z)
- Normalized MediaPipe landmarks

### Output
- Tokenized English sentences
- Special tokens: `<pad>`, `<sos>`, `<eos>`, `<unk>`

### Expected Data Structure
```python
# landmarks: List of numpy arrays, each (T, 138)
# sentences: List of English strings

landmarks = [
    np.array([[...], [...], ...]),  # (T1, 138)
    np.array([[...], [...], ...]),  # (T2, 138)
    ...
]

sentences = [
    "hello how are you",
    "my name is john",
    ...
]
```

## 🎯 Google Colab Training

1. Upload all `.py` files to Colab
2. Run `colab_train.py` or copy cells to a notebook
3. Enable GPU: Runtime → Change runtime type → GPU

```python
# In Colab
!pip install torch numpy tqdm tensorboard onnx onnxruntime
%run colab_train.py
```

## 📋 Knowledge Distillation

The training uses a teacher-student paradigm:

1. **Teacher Pre-training**: Train larger model (256-dim) on ground truth
2. **Student Training**: Train smaller model (192-dim) using:
   - Cross-entropy with ground truth (weight: α = 0.7)
   - KL-divergence with teacher outputs (weight: 1-α = 0.3)
   - Temperature scaling (T = 4.0) for softer distributions

```
L = α × CE(student, GT) + (1-α) × KL(student || teacher)
```

## ⚡ Quantization

Dynamic INT8 quantization is applied to:
- All `nn.Linear` layers
- All `nn.GRU` layers

Expected speedup: 1.5-3x on CPU

## 📝 License

MIT License

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📧 Contact

For questions or issues, please open a GitHub issue.
