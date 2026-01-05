# ISL Translation - Colab Training Guide

## Quick Start

### Option 1: Using the Python Script
```python
# In Colab, upload your files and run:
!python colab_train.py
```

### Option 2: Using Real Data

1. **Mount Google Drive:**
```python
from google.colab import drive
drive.mount('/content/drive')
```

2. **Copy your data:**
```python
!cp -r /content/drive/MyDrive/isl_data/* /content/
```

3. **Modify colab_train.py:**
```python
USE_REAL_DATA = True  # Change to True

CONFIG = {
    "csv_path": "final_cleaned.csv",
    "npy_dir": "final_cleaned_npy",
    ...
}
```

4. **Run training:**
```python
!python colab_train.py
```

## Required Files

Upload these files to Colab:
- `model.py` - Model architecture
- `dataset.py` - Data loading utilities  
- `train.py` - Training utilities
- `inference.py` - Inference utilities
- `test.py` - Evaluation utilities
- `quantize.py` - Quantization utilities
- `export.py` - Export utilities
- `colab_train.py` - Main training script

For real data, also upload:
- `final_cleaned.csv` - CSV with uid,text columns
- `final_cleaned_npy/` - Directory with .npy landmark files

## GPU Memory Tips

If you run out of GPU memory:
1. Reduce `batch_size` (try 8 or 4)
2. Increase `grad_accumulation_steps` (try 2 or 4)
3. The effective batch size = batch_size × grad_accumulation_steps

## Resume Training

If Colab disconnects:
```python
CONFIG["resume_from"] = "checkpoints/best_model.pt"
```

## Save Models to Drive

After training:
```python
!cp -r checkpoints /content/drive/MyDrive/isl_checkpoints/
```
