"""
Google Colab Training Script for ISL Translation

This script is designed to run directly in Google Colab with GPU support.
Copy this file to Colab and run cells sequentially.

Usage in Colab:
1. Upload all .py files to Colab or clone from GitHub
2. Mount Google Drive and upload your data
3. Run this script
4. Models will be saved to checkpoints/

Author: ISL Translation Project
Date: January 2026
"""

# ============================================================================
# CELL 1: Setup and Imports
# ============================================================================

# Install dependencies (uncomment in Colab)
# !pip install torch numpy tqdm tensorboard onnx onnxruntime

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import os
import time
import tempfile
import shutil
from tqdm.auto import tqdm

# Check GPU availability
print("=" * 50)
print("ENVIRONMENT SETUP")
print("=" * 50)

if torch.cuda.is_available():
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
else:
    device = torch.device("cpu")
    print("Running on CPU (training will be slow!)")

print(f"PyTorch version: {torch.__version__}")

# ============================================================================
# CELL 2: Import Project Modules
# ============================================================================

from model import create_teacher_model, create_student_model
from dataset import (
    generate_synthetic_data,
    create_dataloaders,
    create_dataloaders_from_csv,
    load_data_with_video_splits,
    Vocabulary,
    LandmarkAugmentation
)
from train import (
    LabelSmoothingCrossEntropy,
    DistillationLoss,
    train_teacher
)
from inference import ISLInference
from test import ISLEvaluator, compute_wer, compute_cer, compute_bleu

print("All modules imported successfully!")

# ============================================================================
# CELL 3: Configuration
# ============================================================================

# Set USE_REAL_DATA = True to use your actual dataset
USE_REAL_DATA = False  # Change to True when you have real data

CONFIG = {
    # Data paths (for real data)
    "csv_path": "final_cleaned.csv",       # Path to CSV with uid,text columns
    "npy_dir": "final_cleaned_npy",        # Directory with .npy landmark files
    "splits_dir": "splits",                # Directory to save/load splits
    "rebuild_splits": False,               # Set True to rebuild splits
    
    # Synthetic data settings (when USE_REAL_DATA = False)
    "num_samples": 1000,        # Number of synthetic samples
    "synthetic_vocab_size": 35, # Synthetic vocabulary size
    
    # Data
    "max_seq_len": 90,          # Maximum sequence length
    "train_split": 0.8,         # Training split ratio (for synthetic)
    "val_split": 0.1,           # Validation split ratio (for synthetic)
    
    # Model
    "input_dim": 138,           # 46 keypoints × 3 (x, y, z)
    "proj_dim": 128,            # Projection dimension
    "student_hidden": 192,      # Student hidden dimension
    "teacher_hidden": 256,      # Teacher hidden dimension
    
    # Training
    "batch_size": 16,           # Batch size (adjust for GPU memory)
    "grad_accumulation_steps": 1, # Gradient accumulation steps
    "teacher_epochs": 30,       # Teacher pre-training epochs
    "student_epochs": 100,      # Student training epochs
    "lr": 3e-4,                 # Learning rate
    "grad_clip": 5.0,           # Gradient clipping
    "label_smoothing": 0.1,     # Label smoothing
    
    # Distillation
    "alpha": 0.7,               # CE loss weight
    "temperature": 4.0,         # Distillation temperature
    
    # Augmentation
    "augment": True,
    "temporal_scale": (0.8, 1.2),
    "noise_std": 0.01,
    
    # Checkpointing
    "checkpoint_dir": "checkpoints",
    "log_dir": "runs",
    "resume_from": None,        # Path to checkpoint to resume from
    
    # Early stopping
    "patience": 10,             # Epochs to wait before early stopping
}

print("\nConfiguration:")
for k, v in CONFIG.items():
    print(f"  {k}: {v}")

# ============================================================================
# CELL 4: Data Preparation
# ============================================================================

print("\n" + "=" * 50)
print("DATA PREPARATION")
print("=" * 50)

if USE_REAL_DATA:
    # Load real data with video-level splits (no data leakage)
    print("Loading real data with video-level splits...")
    
    train_loader, val_loader, test_loader, vocab = create_dataloaders_from_csv(
        csv_path=CONFIG["csv_path"],
        npy_dir=CONFIG["npy_dir"],
        splits_dir=CONFIG["splits_dir"],
        batch_size=CONFIG["batch_size"],
        max_seq_len=CONFIG["max_seq_len"],
        augmentation_enabled=CONFIG["augment"],
        rebuild_splits=CONFIG["rebuild_splits"]
    )
    
    print(f"\nData loaded successfully!")
    print(f"  Vocab size: {len(vocab)} tokens")
    
else:
    # Generate synthetic data for testing
    print("Generating synthetic data...")
    landmarks, sentences, vocab = generate_synthetic_data(
        num_samples=CONFIG["num_samples"],
        vocab_size=CONFIG["synthetic_vocab_size"]
    )
    
    # Split data
    n = len(landmarks)
    train_size = int(CONFIG["train_split"] * n)
    val_size = int(CONFIG["val_split"] * n)
    
    train_landmarks = landmarks[:train_size]
    train_sentences = sentences[:train_size]
    val_landmarks = landmarks[train_size:train_size + val_size]
    val_sentences = sentences[train_size:train_size + val_size]
    test_landmarks = landmarks[train_size + val_size:]
    test_sentences = sentences[train_size + val_size:]
    
    print(f"Train: {len(train_landmarks)} samples")
    print(f"Val: {len(val_landmarks)} samples")
    print(f"Test: {len(test_landmarks)} samples")
    print(f"Vocab: {len(vocab)} tokens")
    
    # Create dataloaders
    train_loader, val_loader, test_loader, vocab = create_dataloaders(
        train_landmarks, train_sentences,
        val_landmarks, val_sentences,
        test_landmarks, test_sentences,
        vocab=vocab,
        batch_size=CONFIG["batch_size"],
        max_seq_len=CONFIG["max_seq_len"],
        augmentation_enabled=CONFIG["augment"]
    )

print(f"Batches per epoch: {len(train_loader)}")

# ============================================================================
# CELL 5: Model Creation
# ============================================================================

print("\n" + "=" * 50)
print("MODEL CREATION")
print("=" * 50)

vocab_size = len(vocab)

teacher = create_teacher_model(vocab_size, pad_idx=vocab.pad_idx)
student = create_student_model(vocab_size, pad_idx=vocab.pad_idx)

teacher = teacher.to(device)
student = student.to(device)

print(f"Teacher: {teacher.count_parameters():,} parameters")
print(f"Student: {student.count_parameters():,} parameters")
print(f"Vocabulary: {vocab_size} tokens")

# Verify student is ~800K-1M params
if not (700000 < student.count_parameters() < 1500000):
    print(f"Warning: Student has {student.count_parameters()} params, expected ~800K-1M")

# ============================================================================
# CELL 6: Teacher Pre-training
# ============================================================================

print("\n" + "=" * 50)
print("TEACHER PRE-TRAINING")
print("=" * 50)

os.makedirs(CONFIG["checkpoint_dir"], exist_ok=True)

# Train teacher
teacher = train_teacher(
    teacher=teacher,
    train_loader=train_loader,
    val_loader=val_loader,
    vocab=vocab,
    device=device,
    config=CONFIG,
    num_epochs=CONFIG["teacher_epochs"]
)

# ============================================================================
# CELL 7: Student Training with Knowledge Distillation
# ============================================================================

print("\n" + "=" * 50)
print("STUDENT TRAINING WITH DISTILLATION")
print("=" * 50)

# Freeze teacher
teacher.eval()
for param in teacher.parameters():
    param.requires_grad = False

# Setup training
optimizer = optim.Adam(student.parameters(), lr=CONFIG["lr"])
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=5
)

distill_loss = DistillationLoss(
    alpha=CONFIG["alpha"],
    temperature=CONFIG["temperature"],
    smoothing=CONFIG["label_smoothing"],
    ignore_index=vocab.pad_idx
)

# Resume from checkpoint if specified
start_epoch = 0
best_val_loss = float('inf')
global_step = 0

if CONFIG["resume_from"] and os.path.exists(CONFIG["resume_from"]):
    print(f"Resuming from checkpoint: {CONFIG['resume_from']}")
    checkpoint = torch.load(CONFIG["resume_from"], map_location=device)
    
    # Validate vocab size
    if checkpoint.get("vocab_size") != vocab_size:
        raise ValueError(
            f"Vocab size mismatch! Checkpoint: {checkpoint.get('vocab_size')}, "
            f"Current: {vocab_size}"
        )
    
    student.load_state_dict(checkpoint["student_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    start_epoch = checkpoint["epoch"] + 1
    best_val_loss = checkpoint.get("best_val_loss", float('inf'))
    global_step = checkpoint.get("global_step", 0)
    print(f"  Resuming from epoch {start_epoch + 1}, best val loss: {best_val_loss:.4f}")

patience_counter = 0
patience = CONFIG["patience"]
grad_accum_steps = CONFIG["grad_accumulation_steps"]

def save_checkpoint_atomic(state, filepath):
    """Save checkpoint atomically to prevent corruption."""
    temp_path = filepath + ".tmp"
    torch.save(state, temp_path)
    shutil.move(temp_path, filepath)

def greedy_decode(model, src, src_lens, vocab, max_len=50):
    """Simple greedy decoding for sample predictions."""
    model.eval()
    with torch.no_grad():
        batch_size = src.size(0)
        device = src.device
        
        # Start with SOS token
        tgt = torch.full((batch_size, 1), vocab.sos_idx, dtype=torch.long, device=device)
        
        for _ in range(max_len):
            logits, _ = model(src, tgt, src_lens)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            tgt = torch.cat([tgt, next_token], dim=1)
            
            # Stop if all sequences have EOS
            if (next_token == vocab.eos_idx).all():
                break
        
        return tgt

# Training loop
print(f"\nStarting training for {CONFIG['student_epochs']} epochs (from epoch {start_epoch + 1})")
print(f"Gradient accumulation steps: {grad_accum_steps}")
print(f"Effective batch size: {CONFIG['batch_size'] * grad_accum_steps}")
print("-" * 50)

for epoch in range(start_epoch, CONFIG["student_epochs"]):
    epoch_start = time.time()
    student.train()
    total_loss = 0
    total_ce_loss = 0
    total_kl_loss = 0
    num_batches = 0
    
    optimizer.zero_grad()
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
    
    for batch_idx, batch in enumerate(pbar):
        src = batch["src"].to(device)
        src_lens = batch["src_lens"].to(device)
        tgt = batch["tgt"].to(device)
        
        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]
        
        # Forward pass
        student_logits, _ = student(src, tgt_input, src_lens)
        
        with torch.no_grad():
            teacher_logits, _ = teacher(src, tgt_input, src_lens)
        
        # Compute distillation loss
        loss, loss_dict = distill_loss(student_logits, teacher_logits, tgt_output)
        
        # Check for NaN
        if torch.isnan(loss):
            print(f"\nWarning: NaN loss detected at batch {batch_idx}, skipping...")
            optimizer.zero_grad()
            continue
        
        # Scale loss for gradient accumulation
        scaled_loss = loss / grad_accum_steps
        scaled_loss.backward()
        
        # Update weights every grad_accum_steps batches
        if (batch_idx + 1) % grad_accum_steps == 0:
            torch.nn.utils.clip_grad_norm_(student.parameters(), CONFIG["grad_clip"])
            optimizer.step()
            optimizer.zero_grad()
            global_step += 1
        
        total_loss += loss.item()
        total_ce_loss += loss_dict['ce_loss']
        total_kl_loss += loss_dict['kl_loss']
        num_batches += 1
        
        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "ce": f"{loss_dict['ce_loss']:.4f}",
            "kl": f"{loss_dict['kl_loss']:.4f}"
        })
    
    # Handle remaining gradients
    if num_batches % grad_accum_steps != 0:
        torch.nn.utils.clip_grad_norm_(student.parameters(), CONFIG["grad_clip"])
        optimizer.step()
        optimizer.zero_grad()
    
    avg_train_loss = total_loss / max(num_batches, 1)
    avg_ce_loss = total_ce_loss / max(num_batches, 1)
    avg_kl_loss = total_kl_loss / max(num_batches, 1)
    
    # Validation
    student.eval()
    val_loss = 0
    val_ce_loss = 0
    val_batches = 0
    sample_preds = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            src = batch["src"].to(device)
            src_lens = batch["src_lens"].to(device)
            tgt = batch["tgt"].to(device)
            
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            
            student_logits, _ = student(src, tgt_input, src_lens)
            teacher_logits, _ = teacher(src, tgt_input, src_lens)
            
            loss, loss_dict = distill_loss(student_logits, teacher_logits, tgt_output)
            val_loss += loss.item()
            val_ce_loss += loss_dict['ce_loss']
            val_batches += 1
            
            # Collect sample predictions (first 2 from first batch)
            if batch_idx == 0 and len(sample_preds) < 2:
                pred_tokens = greedy_decode(student, src, src_lens, vocab)
                for i in range(min(2, src.size(0))):
                    target_text = vocab.decode(tgt[i].tolist())
                    pred_text = vocab.decode(pred_tokens[i].tolist())
                    sample_preds.append((target_text, pred_text))
    
    avg_val_loss = val_loss / max(val_batches, 1)
    avg_val_ce = val_ce_loss / max(val_batches, 1)
    scheduler.step(avg_val_loss)
    
    epoch_time = time.time() - epoch_start
    
    # Print epoch summary
    print(f"\n{'='*60}")
    print(f"Epoch {epoch + 1}/{CONFIG['student_epochs']} ({epoch_time:.1f}s)")
    print(f"{'='*60}")
    print(f"  Train Loss: {avg_train_loss:.4f} (CE: {avg_ce_loss:.4f}, KL: {avg_kl_loss:.4f})")
    print(f"  Val Loss:   {avg_val_loss:.4f} (CE: {avg_val_ce:.4f})")
    
    # Print sample predictions
    if sample_preds:
        print(f"\n  Sample Predictions:")
        for i, (target, pred) in enumerate(sample_preds, 1):
            print(f"    [{i}] Target:     \"{target}\"")
            print(f"        Predicted:  \"{pred}\"")
    
    # Checkpointing
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        
        checkpoint_state = {
            "epoch": epoch,
            "global_step": global_step,
            "student_state_dict": student.state_dict(),
            "teacher_state_dict": teacher.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "vocab_size": vocab_size,
            "config": CONFIG
        }
        
        save_checkpoint_atomic(
            checkpoint_state,
            os.path.join(CONFIG["checkpoint_dir"], "best_model.pt")
        )
        patience_counter = 0
        print(f"\n  [Saved best model - Val Loss: {best_val_loss:.4f}]")
    else:
        patience_counter += 1
    
    # Early stopping
    if patience_counter >= patience:
        print(f"\nEarly stopping at epoch {epoch + 1}")
        break

# Save vocabulary
vocab.save(os.path.join(CONFIG["checkpoint_dir"], "vocab.json"))

# Save final model
save_checkpoint_atomic(
    {
        "epoch": epoch,
        "global_step": global_step,
        "student_state_dict": student.state_dict(),
        "teacher_state_dict": teacher.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_loss": best_val_loss,
        "vocab_size": vocab_size,
        "config": CONFIG
    },
    os.path.join(CONFIG["checkpoint_dir"], "final_model.pt")
)

print("\nTraining complete!")
print(f"Best validation loss: {best_val_loss:.4f}")

# ============================================================================
# CELL 8: Evaluation
# ============================================================================

print("\n" + "=" * 50)
print("EVALUATION")
print("=" * 50)

# Load best model
checkpoint = torch.load(os.path.join(CONFIG["checkpoint_dir"], "best_model.pt"))
student.load_state_dict(checkpoint["student_state_dict"])
student.eval()

# Evaluate on CPU for consistency
student_cpu = student.cpu()
evaluator = ISLEvaluator(student_cpu, vocab, torch.device("cpu"))

# Evaluate on test set
print("\nEvaluating on test set...")
metrics = evaluator.evaluate(test_loader, verbose=True)
evaluator.print_metrics(metrics)

# Move back to device for further operations
student = student.to(device)

# ============================================================================
# CELL 9: Quantization (Optional)
# ============================================================================

print("\n" + "=" * 50)
print("QUANTIZATION")
print("=" * 50)

try:
    from quantize import dynamic_quantize_model, benchmark_inference
    
    # Move to CPU for quantization
    student_cpu = student.cpu()
    
    # Quantize
    quantized_student = dynamic_quantize_model(student_cpu)
    
    # Benchmark
    sample_input = torch.randn(1, 60, 138)
    
    print("Benchmarking inference speed...")
    fp32_stats = benchmark_inference(student_cpu, sample_input, num_runs=50)
    quant_stats = benchmark_inference(quantized_student, sample_input, num_runs=50)
    
    print(f"\nFP32 inference: {fp32_stats['mean_ms']:.2f} ± {fp32_stats['std_ms']:.2f} ms")
    print(f"INT8 inference: {quant_stats['mean_ms']:.2f} ± {quant_stats['std_ms']:.2f} ms")
    print(f"Speedup: {fp32_stats['mean_ms'] / quant_stats['mean_ms']:.2f}x")
    
    # Save quantized model
    torch.save(
        quantized_student.state_dict(),
        os.path.join(CONFIG["checkpoint_dir"], "model_quantized.pt")
    )
    print("\nQuantized model saved!")
    
except Exception as e:
    print(f"Quantization skipped: {e}")

# ============================================================================
# CELL 10: Export for Mobile (Optional)
# ============================================================================

print("\n" + "=" * 50)
print("EXPORT FOR MOBILE")
print("=" * 50)

try:
    from export import EncoderWrapper, export_to_onnx
    
    export_dir = "exports"
    os.makedirs(export_dir, exist_ok=True)
    
    # Move to CPU for export
    student_cpu = student.cpu()
    
    # Export encoder to TorchScript
    encoder_wrapper = EncoderWrapper(student_cpu.encoder)
    encoder_wrapper.eval()
    sample_input = torch.randn(1, 60, 138)
    
    try:
        traced_encoder = torch.jit.trace(encoder_wrapper, sample_input)
        traced_encoder.save(os.path.join(export_dir, "encoder_torchscript.pt"))
        print(f"TorchScript encoder: {export_dir}/encoder_torchscript.pt")
    except Exception as e:
        print(f"TorchScript export failed: {e}")
    
    # Export to ONNX
    try:
        onnx_path = os.path.join(export_dir, "encoder.onnx")
        torch.onnx.export(
            encoder_wrapper,
            sample_input,
            onnx_path,
            export_params=True,
            opset_version=14,
            input_names=['landmarks'],
            output_names=['encoder_output'],
            dynamic_axes={
                'landmarks': {0: 'batch', 1: 'seq_len'},
                'encoder_output': {0: 'batch', 1: 'seq_len'}
            }
        )
        print(f"ONNX encoder: {onnx_path}")
    except Exception as e:
        print(f"ONNX export failed: {e}")
        
except Exception as e:
    print(f"Export skipped: {e}")

print("\n" + "=" * 50)
print("PIPELINE COMPLETE!")
print("=" * 50)
print(f"\nSaved files:")
print(f"  - {CONFIG['checkpoint_dir']}/best_model.pt")
print(f"  - {CONFIG['checkpoint_dir']}/final_model.pt")
print(f"  - {CONFIG['checkpoint_dir']}/vocab.json")
if os.path.exists(os.path.join(CONFIG["checkpoint_dir"], "model_quantized.pt")):
    print(f"  - {CONFIG['checkpoint_dir']}/model_quantized.pt")
if os.path.exists("exports"):
    print(f"  - exports/encoder_torchscript.pt")
    print(f"  - exports/encoder.onnx")
