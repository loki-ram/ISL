"""
Indian Sign Language to English Translation System
Model Architecture: Residual TCN Encoder + GRU Decoder with Cross-Attention

Author: ISL Translation Project
Date: January 2026
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for temporal awareness."""
    
    def __init__(self, d_model: int, max_len: int = 100, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        Returns:
            (batch, seq_len, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class ResidualTCNBlock(nn.Module):
    """
    Residual Temporal Convolutional Block with 1D convolution.
    Includes BatchNorm, ReLU, and Dropout with skip connection.
    """
    
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        kernel_size: int = 3, 
        dilation: int = 1, 
        dropout: float = 0.3
    ):
        super().__init__()
        
        self.conv = nn.Conv1d(
            in_channels, 
            out_channels, 
            kernel_size, 
            padding=dilation,  # Same padding with dilation
            dilation=dilation
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=dropout)
        
        # Residual projection if channel dimensions differ
        self.residual_proj = None
        if in_channels != out_channels:
            self.residual_proj = nn.Conv1d(in_channels, out_channels, kernel_size=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, channels, seq_len)
        Returns:
            (batch, out_channels, seq_len)
        """
        residual = x
        
        out = self.conv(x)
        out = self.bn(out)
        out = self.relu(out)
        out = self.dropout(out)
        
        # Apply residual connection
        if self.residual_proj is not None:
            residual = self.residual_proj(residual)
        
        # Handle potential length mismatch due to convolution
        if out.size(2) != residual.size(2):
            min_len = min(out.size(2), residual.size(2))
            out = out[:, :, :min_len]
            residual = residual[:, :, :min_len]
        
        return out + residual


class TCNEncoder(nn.Module):
    """
    Temporal Convolutional Network Encoder with residual connections.
    
    Architecture:
        - Input Projection: 138 -> proj_dim
        - LayerNorm + ReLU
        - Positional Encoding
        - 3 Residual TCN Blocks with dilations 1, 2, 4
    """
    
    def __init__(
        self,
        input_dim: int = 138,
        proj_dim: int = 128,
        hidden_dim: int = 192,
        kernel_size: int = 3,
        dropout: float = 0.3,
        max_seq_len: int = 90
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.proj_dim = proj_dim
        self.hidden_dim = hidden_dim
        
        # Input projection: 138 -> proj_dim
        self.input_proj = nn.Linear(input_dim, proj_dim)
        self.layer_norm = nn.LayerNorm(proj_dim)
        self.relu = nn.ReLU(inplace=True)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(proj_dim, max_len=max_seq_len, dropout=dropout)
        
        # Residual TCN blocks
        # Block 1: proj_dim -> proj_dim, dilation=1
        self.tcn_block1 = ResidualTCNBlock(proj_dim, proj_dim, kernel_size, dilation=1, dropout=dropout)
        
        # Block 2: proj_dim -> hidden_dim, dilation=2
        self.tcn_block2 = ResidualTCNBlock(proj_dim, hidden_dim, kernel_size, dilation=2, dropout=dropout)
        
        # Block 3: hidden_dim -> hidden_dim, dilation=4
        self.tcn_block3 = ResidualTCNBlock(hidden_dim, hidden_dim, kernel_size, dilation=4, dropout=dropout)
    
    def forward(
        self, 
        x: torch.Tensor, 
        lengths: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: (batch, seq_len, 138) - Landmark features
            lengths: (batch,) - Actual sequence lengths for masking
        
        Returns:
            encoder_out: (batch, seq_len, hidden_dim)
            mask: (batch, seq_len) - Padding mask (True for valid positions)
        """
        batch_size, seq_len, _ = x.shape
        
        # Input projection
        x = self.input_proj(x)  # (batch, seq_len, proj_dim)
        x = self.layer_norm(x)
        x = self.relu(x)
        
        # Add positional encoding
        x = self.pos_encoder(x)
        
        # Reshape for 1D convolution: (batch, channels, seq_len)
        x = x.transpose(1, 2)
        
        # Apply TCN blocks
        x = self.tcn_block1(x)
        x = self.tcn_block2(x)
        x = self.tcn_block3(x)
        
        # Reshape back: (batch, seq_len, hidden_dim)
        x = x.transpose(1, 2)
        
        # Create padding mask if lengths provided
        mask = None
        if lengths is not None:
            mask = torch.arange(seq_len, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
        
        return x, mask


class MultiHeadCrossAttention(nn.Module):
    """
    Multi-Head Cross-Attention mechanism for decoder.
    Attends over encoder outputs using decoder hidden state as query.
    """
    
    def __init__(self, hidden_dim: int = 192, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        # Linear projections for Q, K, V
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self, 
        query: torch.Tensor, 
        key_value: torch.Tensor, 
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: (batch, 1, hidden_dim) - Decoder hidden state
            key_value: (batch, src_len, hidden_dim) - Encoder outputs
            mask: (batch, src_len) - Padding mask (True for valid positions)
        
        Returns:
            context: (batch, 1, hidden_dim) - Attention context
            attn_weights: (batch, num_heads, 1, src_len) - Attention weights
        """
        batch_size, tgt_len, _ = query.shape
        src_len = key_value.size(1)
        
        # Project Q, K, V
        Q = self.q_proj(query)  # (batch, 1, hidden_dim)
        K = self.k_proj(key_value)  # (batch, src_len, hidden_dim)
        V = self.v_proj(key_value)  # (batch, src_len, hidden_dim)
        
        # Reshape for multi-head attention
        Q = Q.view(batch_size, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, src_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, src_len, self.num_heads, self.head_dim).transpose(1, 2)
        # Now: (batch, num_heads, seq_len, head_dim)
        
        # Compute attention scores
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
        # (batch, num_heads, 1, src_len)
        
        # Apply mask
        if mask is not None:
            # Expand mask: (batch, 1, 1, src_len)
            mask = mask.unsqueeze(1).unsqueeze(2)
            attn_scores = attn_scores.masked_fill(~mask, float('-inf'))
        
        # Softmax and dropout
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        context = torch.matmul(attn_weights, V)
        # (batch, num_heads, 1, head_dim)
        
        # Concatenate heads
        context = context.transpose(1, 2).contiguous().view(batch_size, tgt_len, self.hidden_dim)
        
        # Output projection
        context = self.out_proj(context)
        
        return context, attn_weights


class GRUDecoder(nn.Module):
    """
    GRU Decoder with Multi-Head Cross-Attention.
    Generates English sentences auto-regressively.
    """
    
    def __init__(
        self,
        vocab_size: int,
        hidden_dim: int = 192,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.2,
        pad_idx: int = 0
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.pad_idx = pad_idx
        
        # Token embedding
        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=pad_idx)
        
        # GRU decoder
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Cross-attention
        self.attention = MultiHeadCrossAttention(hidden_dim, num_heads, dropout)
        
        # Context combination layer
        self.context_combine = nn.Linear(hidden_dim * 2, hidden_dim)
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, vocab_size)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        tgt_tokens: torch.Tensor,
        encoder_out: torch.Tensor,
        encoder_mask: Optional[torch.Tensor] = None,
        hidden: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass for training with teacher forcing.
        
        Args:
            tgt_tokens: (batch, tgt_len) - Target token indices
            encoder_out: (batch, src_len, hidden_dim) - Encoder outputs
            encoder_mask: (batch, src_len) - Encoder padding mask
            hidden: (num_layers, batch, hidden_dim) - Initial hidden state
        
        Returns:
            logits: (batch, tgt_len, vocab_size)
            hidden: (num_layers, batch, hidden_dim)
            attn_weights: (batch, num_heads, tgt_len, src_len)
        """
        batch_size, tgt_len = tgt_tokens.shape
        
        # Initialize hidden state if not provided
        if hidden is None:
            # Use mean-pooled encoder output as initial hidden
            if encoder_mask is not None:
                masked_encoder = encoder_out * encoder_mask.unsqueeze(-1).float()
                pooled = masked_encoder.sum(dim=1) / encoder_mask.sum(dim=1, keepdim=True).float()
            else:
                pooled = encoder_out.mean(dim=1)
            hidden = pooled.unsqueeze(0).repeat(self.num_layers, 1, 1)
        
        # Embed tokens
        embedded = self.embedding(tgt_tokens)  # (batch, tgt_len, hidden_dim)
        embedded = self.dropout(embedded)
        
        # Process through GRU
        gru_out, hidden = self.gru(embedded, hidden)
        # gru_out: (batch, tgt_len, hidden_dim)
        
        # Apply cross-attention at each position
        all_contexts = []
        all_attn_weights = []
        
        for t in range(tgt_len):
            query = gru_out[:, t:t+1, :]  # (batch, 1, hidden_dim)
            context, attn_weights = self.attention(query, encoder_out, encoder_mask)
            all_contexts.append(context)
            all_attn_weights.append(attn_weights)
        
        contexts = torch.cat(all_contexts, dim=1)  # (batch, tgt_len, hidden_dim)
        attn_weights = torch.cat(all_attn_weights, dim=2)  # (batch, num_heads, tgt_len, src_len)
        
        # Combine GRU output with attention context
        combined = torch.cat([gru_out, contexts], dim=-1)  # (batch, tgt_len, hidden_dim*2)
        combined = self.context_combine(combined)  # (batch, tgt_len, hidden_dim)
        combined = torch.tanh(combined)
        combined = self.dropout(combined)
        
        # Project to vocabulary
        logits = self.output_proj(combined)  # (batch, tgt_len, vocab_size)
        
        return logits, hidden, attn_weights
    
    def decode_step(
        self,
        token: torch.Tensor,
        encoder_out: torch.Tensor,
        encoder_mask: Optional[torch.Tensor],
        hidden: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Single decoding step for inference.
        
        Args:
            token: (batch, 1) - Current token
            encoder_out: (batch, src_len, hidden_dim)
            encoder_mask: (batch, src_len)
            hidden: (num_layers, batch, hidden_dim)
        
        Returns:
            logits: (batch, vocab_size)
            hidden: (num_layers, batch, hidden_dim)
            attn_weights: (batch, num_heads, 1, src_len)
        """
        # Embed token
        embedded = self.embedding(token)  # (batch, 1, hidden_dim)
        embedded = self.dropout(embedded)
        
        # GRU step
        gru_out, hidden = self.gru(embedded, hidden)
        
        # Cross-attention
        context, attn_weights = self.attention(gru_out, encoder_out, encoder_mask)
        
        # Combine and project
        combined = torch.cat([gru_out, context], dim=-1)
        combined = self.context_combine(combined)
        combined = torch.tanh(combined)
        combined = self.dropout(combined)
        
        logits = self.output_proj(combined).squeeze(1)  # (batch, vocab_size)
        
        return logits, hidden, attn_weights


class ISLTranslator(nn.Module):
    """
    Complete ISL to English Translation Model.
    Combines TCN Encoder with GRU Decoder + Cross-Attention.
    """
    
    def __init__(
        self,
        vocab_size: int,
        input_dim: int = 138,
        proj_dim: int = 128,
        hidden_dim: int = 192,
        num_layers: int = 2,
        num_heads: int = 4,
        kernel_size: int = 3,
        encoder_dropout: float = 0.3,
        decoder_dropout: float = 0.2,
        max_seq_len: int = 90,
        pad_idx: int = 0
    ):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.pad_idx = pad_idx
        
        # Encoder
        self.encoder = TCNEncoder(
            input_dim=input_dim,
            proj_dim=proj_dim,
            hidden_dim=hidden_dim,
            kernel_size=kernel_size,
            dropout=encoder_dropout,
            max_seq_len=max_seq_len
        )
        
        # Decoder
        self.decoder = GRUDecoder(
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=decoder_dropout,
            pad_idx=pad_idx
        )
    
    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        src_lengths: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for training.
        
        Args:
            src: (batch, src_len, 138) - Source landmark sequences
            tgt: (batch, tgt_len) - Target token indices (with <sos>)
            src_lengths: (batch,) - Source sequence lengths
        
        Returns:
            logits: (batch, tgt_len, vocab_size)
            attn_weights: (batch, num_heads, tgt_len, src_len)
        """
        # Encode
        encoder_out, encoder_mask = self.encoder(src, src_lengths)
        
        # Decode
        logits, _, attn_weights = self.decoder(tgt, encoder_out, encoder_mask)
        
        return logits, attn_weights
    
    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class ISLTranslatorTeacher(ISLTranslator):
    """
    Teacher model with larger capacity for knowledge distillation.
    Encoder: 128 -> 256 channels
    Decoder: 256 hidden units
    """
    
    def __init__(
        self,
        vocab_size: int,
        input_dim: int = 138,
        proj_dim: int = 128,
        hidden_dim: int = 256,  # Larger than student
        num_layers: int = 2,
        num_heads: int = 4,
        kernel_size: int = 3,
        encoder_dropout: float = 0.3,
        decoder_dropout: float = 0.2,
        max_seq_len: int = 90,
        pad_idx: int = 0
    ):
        # Override hidden_dim to 256 for teacher
        super().__init__(
            vocab_size=vocab_size,
            input_dim=input_dim,
            proj_dim=proj_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            kernel_size=kernel_size,
            encoder_dropout=encoder_dropout,
            decoder_dropout=decoder_dropout,
            max_seq_len=max_seq_len,
            pad_idx=pad_idx
        )


class ISLTranslatorStudent(ISLTranslator):
    """
    Student model with ~800K-1M parameters.
    Encoder: 128 -> 192 channels
    Decoder: 192 hidden units
    """
    
    def __init__(
        self,
        vocab_size: int,
        input_dim: int = 138,
        proj_dim: int = 128,
        hidden_dim: int = 192,  # Student size
        num_layers: int = 2,
        num_heads: int = 4,
        kernel_size: int = 3,
        encoder_dropout: float = 0.3,
        decoder_dropout: float = 0.2,
        max_seq_len: int = 90,
        pad_idx: int = 0
    ):
        super().__init__(
            vocab_size=vocab_size,
            input_dim=input_dim,
            proj_dim=proj_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            kernel_size=kernel_size,
            encoder_dropout=encoder_dropout,
            decoder_dropout=decoder_dropout,
            max_seq_len=max_seq_len,
            pad_idx=pad_idx
        )


def create_teacher_model(vocab_size: int, pad_idx: int = 0) -> ISLTranslatorTeacher:
    """Factory function to create teacher model."""
    return ISLTranslatorTeacher(vocab_size=vocab_size, pad_idx=pad_idx)


def create_student_model(vocab_size: int, pad_idx: int = 0) -> ISLTranslatorStudent:
    """Factory function to create student model."""
    return ISLTranslatorStudent(vocab_size=vocab_size, pad_idx=pad_idx)


if __name__ == "__main__":
    # Test the models
    batch_size = 4
    src_len = 60
    tgt_len = 10
    vocab_size = 35
    
    # Create models
    teacher = create_teacher_model(vocab_size)
    student = create_student_model(vocab_size)
    
    print(f"Teacher parameters: {teacher.count_parameters():,}")
    print(f"Student parameters: {student.count_parameters():,}")
    
    # Test forward pass
    src = torch.randn(batch_size, src_len, 138)
    tgt = torch.randint(0, vocab_size, (batch_size, tgt_len))
    lengths = torch.tensor([60, 50, 45, 55])
    
    # Teacher forward
    teacher_logits, teacher_attn = teacher(src, tgt, lengths)
    print(f"Teacher output shape: {teacher_logits.shape}")
    
    # Student forward
    student_logits, student_attn = student(src, tgt, lengths)
    print(f"Student output shape: {student_logits.shape}")
    
    print("\nModel architecture test passed!")
