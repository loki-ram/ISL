"""
Training script for ISL to English Translation with Knowledge Distillation.

Features:
- Teacher-Student knowledge distillation
- Label smoothing cross-entropy loss
- Gradient clipping
- Learning rate scheduling
- Checkpoint saving
- TensorBoard logging

Author: ISL Translation Project
Date: January 2026
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import numpy as np
import os
import time
import argparse
from typing import Optional, Dict, Tuple
from tqdm import tqdm

# Optional TensorBoard support
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    print("TensorBoard not available, logging disabled")

from model import create_teacher_model, create_student_model, ISLTranslator
from dataset import (
    create_dataloaders,
    create_dataloaders_from_csv,
    generate_synthetic_data, 
    Vocabulary,
    collate_fn
)


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross-entropy loss with label smoothing.
    
    Args:
        smoothing: Label smoothing factor (0.0 = no smoothing)
        ignore_index: Index to ignore in loss computation (padding)
    """
    
    def __init__(self, smoothing: float = 0.1, ignore_index: int = 0):
        super().__init__()
        self.smoothing = smoothing
        self.ignore_index = ignore_index
        self.confidence = 1.0 - smoothing
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute label smoothing cross-entropy.
        
        Args:
            pred: (batch * seq_len, vocab_size) - Predicted logits
            target: (batch * seq_len,) - Target indices
        
        Returns:
            Scalar loss
        """
        vocab_size = pred.size(-1)
        
        # Create smoothed target distribution
        with torch.no_grad():
            smooth_target = torch.zeros_like(pred)
            smooth_target.fill_(self.smoothing / (vocab_size - 1))
            smooth_target.scatter_(1, target.unsqueeze(1), self.confidence)
            
            # Mask padding
            mask = (target != self.ignore_index).unsqueeze(1)
            smooth_target = smooth_target * mask.float()
        
        # Compute cross-entropy
        log_probs = F.log_softmax(pred, dim=-1)
        loss = -(smooth_target * log_probs).sum(dim=-1)
        
        # Average over non-padding tokens
        non_pad_mask = target != self.ignore_index
        loss = loss[non_pad_mask].mean()
        
        return loss


class DistillationLoss(nn.Module):
    """
    Combined loss for knowledge distillation.
    
    L = α * CE(student, GT) + (1 - α) * KL(student, teacher)
    
    Args:
        alpha: Weight for CE loss (default 0.7)
        temperature: Distillation temperature (default 4.0)
        smoothing: Label smoothing for CE loss
        ignore_index: Padding index
    """
    
    def __init__(
        self,
        alpha: float = 0.7,
        temperature: float = 2.5,
        smoothing: float = 0.1,
        ignore_index: int = 0
    ):
        super().__init__()
        self.alpha = alpha
        self.temperature = temperature
        self.ce_loss = LabelSmoothingCrossEntropy(smoothing, ignore_index)
        self.ignore_index = ignore_index
    
    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        targets: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute distillation loss.
        
        Args:
            student_logits: (batch, seq_len, vocab_size)
            teacher_logits: (batch, seq_len, vocab_size)
            targets: (batch, seq_len)
        
        Returns:
            total_loss: Combined loss
            loss_dict: Dictionary with individual loss components
        """
        batch_size, seq_len, vocab_size = student_logits.shape
        
        # Reshape for loss computation (use reshape instead of view for non-contiguous tensors)
        student_flat = student_logits.reshape(-1, vocab_size)
        teacher_flat = teacher_logits.reshape(-1, vocab_size)
        targets_flat = targets.reshape(-1)
        
        # Cross-entropy loss with ground truth
        ce_loss = self.ce_loss(student_flat, targets_flat)
        
        # KL divergence loss with teacher
        # Apply temperature scaling
        soft_student = F.log_softmax(student_flat / self.temperature, dim=-1)
        soft_teacher = F.softmax(teacher_flat / self.temperature, dim=-1)
        
        # Mask padding for KL loss
        mask = (targets_flat != self.ignore_index).unsqueeze(1)
        soft_student_masked = soft_student * mask.float()
        soft_teacher_masked = soft_teacher * mask.float()
        
        kl_loss = F.kl_div(
            soft_student_masked,
            soft_teacher_masked,
            reduction='batchmean'
        ) * (self.temperature ** 2)
        
        # Combined loss
        total_loss = self.alpha * ce_loss + (1 - self.alpha) * kl_loss
        
        loss_dict = {
            "ce_loss": ce_loss.item(),
            "kl_loss": kl_loss.item(),
            "total_loss": total_loss.item()
        }
        
        return total_loss, loss_dict


class Trainer:
    """
    Trainer class for ISL Translation model with knowledge distillation.
    """
    
    def __init__(
        self,
        teacher: ISLTranslator,
        student: ISLTranslator,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        vocab: Vocabulary,
        device: torch.device,
        config: Dict
    ):
        self.teacher = teacher.to(device)
        self.student = student.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.vocab = vocab
        self.device = device
        self.config = config
        
        # Freeze teacher
        self.teacher.eval()
        for param in self.teacher.parameters():
            param.requires_grad = False
        
        # Setup optimizer
        self.optimizer = optim.Adam(
            self.student.parameters(),
            lr=config.get("lr", 3e-4),
            betas=(0.9, 0.999),
            weight_decay=config.get("weight_decay", 1e-5)
        )
        
        # Setup scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )
        
        # Setup loss
        self.criterion = DistillationLoss(
            alpha=config.get("alpha", 0.7),
            temperature=config.get("temperature", 4.0),
            smoothing=config.get("label_smoothing", 0.1),
            ignore_index=vocab.pad_idx
        )
        
        # For training without distillation
        self.ce_criterion = LabelSmoothingCrossEntropy(
            smoothing=config.get("label_smoothing", 0.1),
            ignore_index=vocab.pad_idx
        )
        
        # Gradient clipping
        self.grad_clip = config.get("grad_clip", 5.0)
        
        # Gradient accumulation for memory efficiency
        self.grad_accumulation_steps = config.get("grad_accumulation_steps", 1)
        
        # Teacher forcing ratio for scheduled sampling (1.0 = always teacher forcing, 0.0 = always autoregressive)
        self.teacher_forcing_ratio = config.get("teacher_forcing_ratio", 0.7)
        
        # NaN detection counter
        self.nan_count = 0
        self.max_nan_count = 10  # Stop training if too many NaNs
        
        # Logging (optional TensorBoard)
        self.log_dir = config.get("log_dir", "runs")
        if TENSORBOARD_AVAILABLE:
            self.writer = SummaryWriter(self.log_dir)
        else:
            self.writer = None
        
        # Checkpointing
        self.checkpoint_dir = config.get("checkpoint_dir", "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # Training state
        self.epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
    
    def _scheduled_sampling_forward(self, src: torch.Tensor, src_lens: torch.Tensor, 
                                     tgt_input: torch.Tensor) -> torch.Tensor:
        """
        Token-level scheduled sampling: mix ground-truth and predicted tokens per timestep.
        
        At each timestep, with probability teacher_forcing_ratio use ground-truth token,
        otherwise use the model's previous prediction.
        
        Args:
            src: Source landmarks (batch, seq_len, features)
            src_lens: Source lengths
            tgt_input: Target input tokens (batch, tgt_len) - ground truth with <sos>
        
        Returns:
            Logits tensor (batch, tgt_len, vocab_size)
        """
        batch_size = src.size(0)
        tgt_len = tgt_input.size(1)
        device = src.device
        
        # Start with <sos> token
        current_input = tgt_input[:, :1]  # (batch, 1) - just <sos>
        
        all_logits = []
        
        for t in range(tgt_len):
            # Forward pass with current input sequence
            logits, _ = self.student(src, current_input, src_lens)
            
            # Get logits for the last position only
            last_logits = logits[:, -1:, :]  # (batch, 1, vocab_size)
            all_logits.append(last_logits)
            
            # Decide next input token: teacher forcing or model prediction
            if t < tgt_len - 1:  # Don't need next token after last step
                use_ground_truth = np.random.random() < self.teacher_forcing_ratio
                
                if use_ground_truth:
                    next_token = tgt_input[:, t+1:t+2]  # Use ground-truth token
                else:
                    next_token = torch.argmax(last_logits, dim=-1)  # Use model's prediction
                
                current_input = torch.cat([current_input, next_token], dim=1)
        
        # Concatenate all logits
        return torch.cat(all_logits, dim=1)  # (batch, tgt_len, vocab_size)
    
    def train_epoch(self, use_distillation: bool = True) -> Dict[str, float]:
        """
        Train for one epoch with token-level scheduled sampling.
        
        Uses teacher_forcing_ratio at each timestep to decide whether to use ground-truth
        tokens or the model's own predictions as input for the next step.
        
        Args:
            use_distillation: Whether to use knowledge distillation
        
        Returns:
            Dictionary of average losses
        """
        self.student.train()
        
        total_losses = {"ce_loss": 0, "kl_loss": 0, "total_loss": 0}
        num_batches = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            src = batch["src"].to(self.device)
            src_lens = batch["src_lens"].to(self.device)
            tgt = batch["tgt"].to(self.device)
            
            # Shift target for teacher forcing
            # Input: <sos> w1 w2 w3
            # Target: w1 w2 w3 <eos>
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            
            # Use token-level scheduled sampling (mixes ground-truth and predictions per timestep)
            # When teacher_forcing_ratio = 1.0, this is equivalent to standard teacher forcing
            if self.teacher_forcing_ratio >= 1.0:
                # Pure teacher forcing - use efficient single forward pass
                student_logits, _ = self.student(src, tgt_input, src_lens)
            else:
                # Token-level scheduled sampling
                student_logits = self._scheduled_sampling_forward(src, src_lens, tgt_input)
            
            if use_distillation:
                # Get teacher predictions (always use teacher forcing for teacher)
                with torch.no_grad():
                    teacher_logits, _ = self.teacher(src, tgt_input, src_lens)
                
                # Compute distillation loss
                loss, loss_dict = self.criterion(
                    student_logits, teacher_logits, tgt_output
                )
            else:
                # Standard CE loss without distillation
                batch_size, seq_len, vocab_size = student_logits.shape
                loss = self.ce_criterion(
                    student_logits.reshape(-1, vocab_size),
                    tgt_output.reshape(-1)
                )
                loss_dict = {"ce_loss": loss.item(), "kl_loss": 0, "total_loss": loss.item()}
            
            # NaN detection
            if torch.isnan(loss) or torch.isinf(loss):
                self.nan_count += 1
                print(f"\nWarning: NaN/Inf loss detected at step {self.global_step} (count: {self.nan_count})")
                if self.nan_count >= self.max_nan_count:
                    raise RuntimeError(f"Training stopped: Too many NaN losses ({self.nan_count})")
                continue  # Skip this batch
            
            # Scale loss for gradient accumulation
            loss = loss / self.grad_accumulation_steps
            
            # Backward pass
            loss.backward()
            
            # Update weights only after accumulating gradients
            if (batch_idx + 1) % self.grad_accumulation_steps == 0:
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    self.student.parameters(),
                    self.grad_clip
                )
                
                # Update weights
                self.optimizer.step()
                self.optimizer.zero_grad()
            
            # Accumulate losses (use unscaled loss for logging)
            for k, v in loss_dict.items():
                total_losses[k] += v
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({
                "loss": f"{loss_dict['total_loss']:.4f}",
                "ce": f"{loss_dict['ce_loss']:.4f}",
                "kl": f"{loss_dict['kl_loss']:.4f}"
            })
            
            # Log to tensorboard (if available)
            if self.writer:
                self.writer.add_scalar("train/loss", loss_dict["total_loss"], self.global_step)
                self.writer.add_scalar("train/ce_loss", loss_dict["ce_loss"], self.global_step)
                self.writer.add_scalar("train/kl_loss", loss_dict["kl_loss"], self.global_step)
                self.writer.add_scalar("train/lr", self.optimizer.param_groups[0]["lr"], self.global_step)
            
            self.global_step += 1
        
        # Average losses
        avg_losses = {k: v / num_batches for k, v in total_losses.items()}
        return avg_losses
    
    @torch.no_grad()
    def validate(self, num_samples_to_show: int = 2) -> Dict[str, float]:
        """
        Validate the model and show sample predictions.
        
        Args:
            num_samples_to_show: Number of sample predictions to display
        
        Returns:
            Dictionary of average losses
        """
        if self.val_loader is None:
            return {}
        
        self.student.eval()
        
        total_losses = {"ce_loss": 0, "kl_loss": 0, "total_loss": 0}
        num_batches = 0
        
        # Collect samples for display
        sample_predictions = []
        sample_targets = []
        samples_collected = 0
        
        for batch in self.val_loader:
            src = batch["src"].to(self.device)
            src_lens = batch["src_lens"].to(self.device)
            tgt = batch["tgt"].to(self.device)
            sentences = batch["sentences"]
            
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            
            # Forward pass
            student_logits, _ = self.student(src, tgt_input, src_lens)
            teacher_logits, _ = self.teacher(src, tgt_input, src_lens)
            
            # Compute loss
            _, loss_dict = self.criterion(
                student_logits, teacher_logits, tgt_output
            )
            
            for k, v in loss_dict.items():
                total_losses[k] += v
            num_batches += 1
            
            # Collect sample predictions for display
            if samples_collected < num_samples_to_show:
                # Get greedy predictions from student
                pred_tokens = student_logits.argmax(dim=-1)  # (batch, seq_len)
                
                for i in range(min(num_samples_to_show - samples_collected, src.size(0))):
                    # Decode prediction
                    pred_indices = pred_tokens[i].cpu().tolist()
                    pred_sentence = self.vocab.decode(pred_indices, remove_special=True)
                    
                    # Get target sentence
                    target_sentence = sentences[i]
                    
                    sample_predictions.append(pred_sentence)
                    sample_targets.append(target_sentence)
                    samples_collected += 1
        
        avg_losses = {k: v / num_batches for k, v in total_losses.items()}
        
        # Log to tensorboard (if available)
        if self.writer:
            self.writer.add_scalar("val/loss", avg_losses["total_loss"], self.epoch)
            self.writer.add_scalar("val/ce_loss", avg_losses["ce_loss"], self.epoch)
        
        # Store samples for display in epoch summary
        self._val_samples = list(zip(sample_predictions, sample_targets))
        
        return avg_losses
    
    def train(
        self,
        num_epochs: int,
        use_distillation: bool = True,
        early_stopping_patience: int = 30,
        start_epoch: int = 0
    ):
        """
        Full training loop.
        
        Args:
            num_epochs: Number of epochs to train
            use_distillation: Whether to use knowledge distillation
            early_stopping_patience: Patience for early stopping
            start_epoch: Starting epoch (for resuming training)
        """
        patience_counter = 0
        
        print(f"\nStarting training for {num_epochs} epochs (from epoch {start_epoch + 1})")
        print(f"Distillation: {'enabled' if use_distillation else 'disabled'}")
        print(f"Device: {self.device}")
        print(f"Teacher params: {self.teacher.count_parameters():,}")
        print(f"Student params: {self.student.count_parameters():,}")
        print("-" * 50)
        
        for epoch in range(start_epoch, num_epochs):
            self.epoch = epoch
            start_time = time.time()
            
            # Train
            train_losses = self.train_epoch(use_distillation)
            
            # Validate
            val_losses = self.validate()
            
            epoch_time = time.time() - start_time
            
            # Print epoch summary
            print(f"\n{'='*60}")
            print(f"Epoch {epoch + 1}/{num_epochs} ({epoch_time:.1f}s)")
            print(f"{'='*60}")
            print(f"  Train Loss: {train_losses['total_loss']:.4f} "
                  f"(CE: {train_losses['ce_loss']:.4f}, KL: {train_losses['kl_loss']:.4f})")
            
            if val_losses:
                print(f"  Val Loss:   {val_losses['total_loss']:.4f} "
                      f"(CE: {val_losses['ce_loss']:.4f})")
                
                # Display sample predictions
                if hasattr(self, '_val_samples') and self._val_samples:
                    print(f"\n  Sample Predictions:")
                    for i, (pred, target) in enumerate(self._val_samples):
                        print(f"    [{i+1}] Target:     \"{target}\"")
                        print(f"        Predicted:  \"{pred}\"")
                
                # Learning rate scheduling
                self.scheduler.step(val_losses['total_loss'])
                
                # Checkpointing
                if val_losses['total_loss'] < self.best_val_loss:
                    self.best_val_loss = val_losses['total_loss']
                    self.save_checkpoint("best_model.pt")
                    patience_counter = 0
                    print(f"\n  [Saved best model - Val Loss: {self.best_val_loss:.4f}]")
                else:
                    patience_counter += 1
                
                # Early stopping
                if patience_counter >= early_stopping_patience:
                    print(f"\nEarly stopping after {epoch + 1} epochs")
                    break
            
            # Save periodic checkpoint for resuming
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint("latest_checkpoint.pt")
                print(f"  [Saved checkpoint at epoch {epoch + 1}]")
            
            # Save numbered checkpoint every 10 epochs
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(f"checkpoint_epoch_{epoch + 1}.pt")
        
        # Save final model
        self.save_checkpoint("final_model.pt")
        if self.writer:
            self.writer.close()
        
        print("\nTraining complete!")
    
    def save_checkpoint(self, filename: str):
        """Save model checkpoint with all training state for resuming (atomic write)."""
        path = os.path.join(self.checkpoint_dir, filename)
        temp_path = path + ".tmp"
        
        checkpoint_data = {
            "epoch": self.epoch,
            "global_step": self.global_step,
            "student_state_dict": self.student.state_dict(),
            "teacher_state_dict": self.teacher.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": self.config,
            "vocab_size": len(self.vocab)  # Store vocab size for validation
        }
        
        # Atomic save: write to temp file, then rename
        torch.save(checkpoint_data, temp_path)
        
        # On Windows, need to remove existing file before rename
        if os.path.exists(path):
            os.remove(path)
        os.rename(temp_path, path)
    
    def load_checkpoint(self, filename: str) -> int:
        """
        Load model checkpoint for resuming training.
        
        Args:
            filename: Checkpoint filename
            
        Returns:
            The epoch to resume from (next epoch after saved)
        """
        path = os.path.join(self.checkpoint_dir, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint not found: {path}")
            
        checkpoint = torch.load(path, map_location=self.device)
        
        # Validate vocab size matches
        saved_vocab_size = checkpoint.get("vocab_size")
        current_vocab_size = len(self.vocab)
        if saved_vocab_size is not None and saved_vocab_size != current_vocab_size:
            raise ValueError(
                f"Vocabulary size mismatch! Checkpoint has {saved_vocab_size} tokens, "
                f"but current vocab has {current_vocab_size} tokens. "
                f"Make sure you're using the same vocabulary file."
            )
        
        self.epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.student.load_state_dict(checkpoint["student_state_dict"])
        self.teacher.load_state_dict(checkpoint["teacher_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        # Load scheduler state if available
        if "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        self.best_val_loss = checkpoint["best_val_loss"]
        
        resume_epoch = self.epoch + 1
        print(f"Loaded checkpoint from epoch {self.epoch + 1}")
        print(f"  Best val loss: {self.best_val_loss:.4f}")
        print(f"  Global step: {self.global_step}")
        print(f"  Will resume from epoch {resume_epoch + 1}")
        
        return resume_epoch


def train_teacher(
    teacher: ISLTranslator,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    vocab: Vocabulary,
    device: torch.device,
    config: Dict,
    num_epochs: int = 50
):
    """
    Pre-train the teacher model (without distillation).
    """
    print("\n" + "=" * 50)
    print("PRE-TRAINING TEACHER MODEL")
    print("=" * 50)
    
    teacher = teacher.to(device)
    teacher.train()
    
    optimizer = optim.Adam(
        teacher.parameters(),
        lr=config.get("lr", 3e-4)
    )
    
    criterion = LabelSmoothingCrossEntropy(
        smoothing=config.get("label_smoothing", 0.1),
        ignore_index=vocab.pad_idx
    )
    
    best_loss = float('inf')
    checkpoint_dir = config.get("checkpoint_dir", "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    for epoch in range(num_epochs):
        teacher.train()
        total_loss = 0
        num_batches = 0
        
        pbar = tqdm(train_loader, desc=f"Teacher Epoch {epoch + 1}")
        
        for batch in pbar:
            src = batch["src"].to(device)
            src_lens = batch["src_lens"].to(device)
            tgt = batch["tgt"].to(device)
            
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            
            optimizer.zero_grad()
            
            logits, _ = teacher(src, tgt_input, src_lens)
            
            batch_size, seq_len, vocab_size = logits.shape
            loss = criterion(
                logits.reshape(-1, vocab_size),
                tgt_output.reshape(-1)
            )
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(teacher.parameters(), 5.0)
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        avg_loss = total_loss / num_batches
        print(f"  Epoch {epoch + 1}: Loss = {avg_loss:.4f}")
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                teacher.state_dict(),
                os.path.join(checkpoint_dir, "teacher_best.pt")
            )
    
    # Load best teacher weights
    teacher.load_state_dict(
        torch.load(os.path.join(checkpoint_dir, "teacher_best.pt"))
    )
    
    print(f"Teacher pre-training complete! Best loss: {best_loss:.4f}")
    
    return teacher


def main():
    parser = argparse.ArgumentParser(description="Train ISL Translation Model")
    
    # Data arguments
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Directory containing data files")
    parser.add_argument("--csv_path", type=str, default="final_cleaned.csv",
                        help="Path to final_cleaned.csv")
    parser.add_argument("--npy_dir", type=str, default="final_cleaned_npy",
                        help="Directory containing .npy landmark files")
    parser.add_argument("--splits_dir", type=str, default="splits",
                        help="Directory for split CSVs and vocab")
    parser.add_argument("--use_synthetic", action="store_true",
                        help="Use synthetic data for testing")
    parser.add_argument("--rebuild_splits", action="store_true",
                        help="Rebuild train/val/test splits")
    parser.add_argument("--num_samples", type=int, default=1000,
                        help="Number of synthetic samples")
    
    # Training arguments
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs")
    parser.add_argument("--teacher_epochs", type=int, default=20,
                        help="Number of teacher pre-training epochs")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Batch size")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Learning rate")
    parser.add_argument("--grad_clip", type=float, default=5.0,
                        help="Gradient clipping norm")
    parser.add_argument("--grad_accumulation_steps", type=int, default=1,
                        help="Gradient accumulation steps (increase to reduce memory usage)")
    
    # Distillation arguments
    parser.add_argument("--alpha", type=float, default=0.7,
                        help="Weight for CE loss in distillation")
    parser.add_argument("--temperature", type=float, default=3,
                        help="Distillation temperature")
    parser.add_argument("--label_smoothing", type=float, default=0.1,
                        help="Label smoothing factor")
    parser.add_argument("--teacher_forcing_ratio", type=float, default=1.0,
                        help="Teacher forcing ratio (1.0 = always use ground truth, lower = more model predictions)")
    
    # Model arguments
    parser.add_argument("--max_seq_len", type=int, default=90,
                        help="Maximum sequence length")
    
    # Output arguments
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints",
                        help="Directory for saving checkpoints")
    parser.add_argument("--log_dir", type=str, default="runs",
                        help="Directory for TensorBoard logs")
    
    # Resume training
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from (e.g., 'latest_checkpoint.pt')")
    
    # Device
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to use (cuda/cpu)")
    
    args = parser.parse_args()
    
    # Set device
    if args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("Using CPU")
    
    # Load or generate data
    if args.use_synthetic:
        print("\nGenerating synthetic data...")
        landmarks, sentences, vocab = generate_synthetic_data(
            num_samples=args.num_samples,
            vocab_size=35
        )
        
        # Split data
        train_size = int(0.8 * len(landmarks))
        val_size = int(0.1 * len(landmarks))
        
        train_landmarks = landmarks[:train_size]
        train_sentences = sentences[:train_size]
        val_landmarks = landmarks[train_size:train_size + val_size]
        val_sentences = sentences[train_size:train_size + val_size]
        test_landmarks = landmarks[train_size + val_size:]
        test_sentences = sentences[train_size + val_size:]
        
        print(f"\nData split:")
        print(f"  Train: {len(train_landmarks)}")
        print(f"  Val:   {len(val_landmarks)}")
        print(f"  Test:  {len(test_landmarks)}")
        print(f"  Vocab: {len(vocab)} tokens")
        
        # Create dataloaders
        train_loader, val_loader, test_loader, vocab = create_dataloaders(
            train_landmarks, train_sentences,
            val_landmarks, val_sentences,
            test_landmarks, test_sentences,
            vocab=vocab,
            batch_size=args.batch_size,
            max_seq_len=args.max_seq_len,
            augmentation_enabled=True
        )
    else:
        # Load real data with video-level splits (leakage-free)
        print("\nLoading real data with video-level splits...")
        train_loader, val_loader, test_loader, vocab = create_dataloaders_from_csv(
            csv_path=args.csv_path,
            npy_dir=args.npy_dir,
            output_dir=args.splits_dir,
            batch_size=args.batch_size,
            max_seq_len=args.max_seq_len,
            augmentation_enabled=True,
            num_workers=0,
            train_ratio=0.8,
            val_ratio=0.1,
            test_ratio=0.1,
            random_seed=42,
            rebuild_splits=args.rebuild_splits
        )
        
        # Limit training samples for overfitting demonstration
        if args.num_samples is not None and args.num_samples < len(train_loader.dataset):
            train_dataset = train_loader.dataset
            num_to_use = min(args.num_samples, len(train_dataset))
            print(f"\nLimiting training data: {len(train_dataset)} -> {num_to_use} samples")
            
            # Create a new DataLoader with only the first N samples
            train_loader = DataLoader(
                Subset(train_dataset, range(num_to_use)),
                batch_size=args.batch_size,
                shuffle=True,
                collate_fn=collate_fn
            )
    
    # Save vocabulary
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    vocab.save(os.path.join(args.checkpoint_dir, "vocab.json"))
    
    # Create models
    teacher = create_teacher_model(len(vocab), pad_idx=vocab.pad_idx)
    student = create_student_model(len(vocab), pad_idx=vocab.pad_idx)
    
    print(f"\nModel sizes:")
    print(f"  Teacher: {teacher.count_parameters():,} parameters")
    print(f"  Student: {student.count_parameters():,} parameters")
    
    # Config dictionary
    config = {
        "lr": args.lr,
        "grad_clip": args.grad_clip,
        "grad_accumulation_steps": args.grad_accumulation_steps,
        "alpha": args.alpha,
        "temperature": args.temperature,
        "label_smoothing": args.label_smoothing,
        "teacher_forcing_ratio": args.teacher_forcing_ratio,
        "checkpoint_dir": args.checkpoint_dir,
        "log_dir": args.log_dir
    }
    
    start_epoch = 0
    
    # Check if resuming from checkpoint
    if args.resume:
        print(f"\n{'='*50}")
        print("RESUMING TRAINING FROM CHECKPOINT")
        print(f"{'='*50}")
        
        # Create trainer first
        trainer = Trainer(
            teacher=teacher,
            student=student,
            train_loader=train_loader,
            val_loader=val_loader,
            vocab=vocab,
            device=device,
            config=config
        )
        
        # Load checkpoint
        start_epoch = trainer.load_checkpoint(args.resume)
        
        # Train student (continuing from checkpoint)
        trainer.train(
            num_epochs=args.epochs,
            use_distillation=True,
            early_stopping_patience=30,
            start_epoch=start_epoch
        )
    else:
        # Pre-train teacher (only if not resuming)
        teacher = train_teacher(
            teacher, train_loader, val_loader, vocab,
            device, config, num_epochs=args.teacher_epochs
        )
        
        # Train student with distillation
        print("\n" + "=" * 50)
        print("TRAINING STUDENT WITH KNOWLEDGE DISTILLATION")
        print("=" * 50)
        
        trainer = Trainer(
            teacher=teacher,
            student=student,
            train_loader=train_loader,
            val_loader=val_loader,
            vocab=vocab,
            device=device,
            config=config
        )
        
        trainer.train(
            num_epochs=args.epochs,
            use_distillation=True,
            early_stopping_patience=10,
            start_epoch=0
        )
    
    print("\nTraining complete! Models saved to:", args.checkpoint_dir)


if __name__ == "__main__":
    main()
