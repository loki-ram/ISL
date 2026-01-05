"""
Quantization script for ISL Translation Model.

Applies dynamic INT8 quantization to:
- Linear layers
- GRU layers

Author: ISL Translation Project
Date: January 2026
"""

import torch
import torch.quantization as quant
import os
import argparse
from typing import Dict, Tuple
import time
import numpy as np

from model import create_student_model, ISLTranslator
from dataset import Vocabulary, generate_synthetic_data


def get_model_size(model: torch.nn.Module) -> float:
    """
    Get model size in MB.
    
    Args:
        model: PyTorch model
    
    Returns:
        Size in MB
    """
    param_size = 0
    buffer_size = 0
    
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_mb = (param_size + buffer_size) / (1024 * 1024)
    return size_mb


def get_model_size_from_file(path: str) -> float:
    """Get model file size in MB."""
    return os.path.getsize(path) / (1024 * 1024)


def dynamic_quantize_model(
    model: ISLTranslator,
    dtype: torch.dtype = torch.qint8
) -> torch.nn.Module:
    """
    Apply dynamic quantization to model.
    
    Quantizes:
    - nn.Linear layers
    - nn.GRU layers
    - nn.LSTM layers (if present)
    
    Args:
        model: FP32 model
        dtype: Quantization dtype (default: qint8)
    
    Returns:
        Quantized model
    """
    # Set model to eval mode
    model.eval()
    
    # Define layers to quantize
    layers_to_quantize = {
        torch.nn.Linear,
        torch.nn.GRU,
        torch.nn.LSTM,
    }
    
    # Apply dynamic quantization
    quantized_model = torch.quantization.quantize_dynamic(
        model,
        layers_to_quantize,
        dtype=dtype
    )
    
    return quantized_model


def benchmark_inference(
    model: torch.nn.Module,
    sample_input: torch.Tensor,
    num_runs: int = 100,
    warmup_runs: int = 10
) -> Dict[str, float]:
    """
    Benchmark model inference speed.
    
    Args:
        model: Model to benchmark
        sample_input: Sample input tensor
        num_runs: Number of inference runs
        warmup_runs: Number of warmup runs
    
    Returns:
        Dictionary with timing statistics
    """
    model.eval()
    
    # Warmup
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model.encoder(sample_input, None)
    
    # Benchmark
    times = []
    with torch.no_grad():
        for _ in range(num_runs):
            start = time.perf_counter()
            _ = model.encoder(sample_input, None)
            end = time.perf_counter()
            times.append((end - start) * 1000)  # Convert to ms
    
    return {
        "mean_ms": np.mean(times),
        "std_ms": np.std(times),
        "min_ms": np.min(times),
        "max_ms": np.max(times),
        "median_ms": np.median(times)
    }


def quantize_and_save(
    checkpoint_path: str,
    vocab_path: str,
    output_path: str,
    compare: bool = True
) -> Tuple[torch.nn.Module, Dict]:
    """
    Load model, quantize, and save.
    
    Args:
        checkpoint_path: Path to FP32 checkpoint
        vocab_path: Path to vocabulary
        output_path: Path to save quantized model
        compare: Whether to compare FP32 and quantized models
    
    Returns:
        quantized_model, comparison_stats
    """
    # Load vocabulary
    vocab = Vocabulary.load(vocab_path)
    print(f"Loaded vocabulary with {len(vocab)} tokens")
    
    # Create and load model
    model = create_student_model(len(vocab), pad_idx=vocab.pad_idx)
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    if "student_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["student_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    
    model.eval()
    print(f"Loaded model from {checkpoint_path}")
    
    # Get FP32 model size
    fp32_size = get_model_size(model)
    print(f"\nFP32 model size: {fp32_size:.2f} MB")
    
    # Quantize
    print("\nApplying dynamic INT8 quantization...")
    quantized_model = dynamic_quantize_model(model)
    
    # Save quantized model
    # Use TorchScript for better compatibility
    print(f"Saving quantized model to {output_path}")
    
    # Create dummy input for tracing
    dummy_src = torch.randn(1, 60, 138)
    dummy_tgt = torch.randint(0, len(vocab), (1, 10))
    dummy_lengths = torch.tensor([60])
    
    # Save as state dict (for loading in Python)
    torch.save(quantized_model.state_dict(), output_path)
    
    # Also save as scripted model for mobile
    scripted_path = output_path.replace('.pt', '_scripted.pt')
    try:
        # Note: Dynamic quantized models may have issues with scripting
        # We'll save the state dict instead
        print(f"Quantized model saved to {output_path}")
    except Exception as e:
        print(f"Warning: Could not script model: {e}")
    
    stats = {
        "fp32_size_mb": fp32_size,
        "quantized_size_mb": get_model_size(quantized_model) if hasattr(quantized_model, 'parameters') else fp32_size * 0.25
    }
    
    if compare:
        print("\n" + "=" * 50)
        print("QUANTIZATION COMPARISON")
        print("=" * 50)
        
        # Benchmark
        sample_input = torch.randn(1, 60, 138)
        
        print("\nBenchmarking FP32 model...")
        fp32_stats = benchmark_inference(model, sample_input)
        
        print("Benchmarking quantized model...")
        quant_stats = benchmark_inference(quantized_model, sample_input)
        
        stats["fp32_inference_ms"] = fp32_stats["mean_ms"]
        stats["quantized_inference_ms"] = quant_stats["mean_ms"]
        stats["speedup"] = fp32_stats["mean_ms"] / quant_stats["mean_ms"]
        
        print(f"\nFP32 Model:")
        print(f"  Size: {stats['fp32_size_mb']:.2f} MB")
        print(f"  Inference: {fp32_stats['mean_ms']:.2f} ± {fp32_stats['std_ms']:.2f} ms")
        
        print(f"\nQuantized Model (INT8):")
        print(f"  Inference: {quant_stats['mean_ms']:.2f} ± {quant_stats['std_ms']:.2f} ms")
        print(f"  Speedup: {stats['speedup']:.2f}x")
        
        # Verify outputs are similar
        print("\nVerifying output similarity...")
        with torch.no_grad():
            fp32_out, _ = model.encoder(sample_input, None)
            quant_out, _ = quantized_model.encoder(sample_input, None)
            
            diff = torch.abs(fp32_out - quant_out).mean().item()
            print(f"  Mean absolute difference: {diff:.6f}")
    
    return quantized_model, stats


def main():
    parser = argparse.ArgumentParser(description="Quantize ISL Translation Model")
    
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt",
                        help="Path to FP32 checkpoint")
    parser.add_argument("--vocab", type=str, default="checkpoints/vocab.json",
                        help="Path to vocabulary")
    parser.add_argument("--output", type=str, default="checkpoints/model_quantized.pt",
                        help="Output path for quantized model")
    parser.add_argument("--no_compare", action="store_true",
                        help="Skip comparison benchmark")
    parser.add_argument("--demo", action="store_true",
                        help="Run demo with synthetic model")
    
    args = parser.parse_args()
    
    if args.demo:
        print("Running quantization demo with synthetic model...")
        
        # Generate synthetic data and model
        _, sentences, vocab = generate_synthetic_data(num_samples=10, vocab_size=35)
        
        # Create model
        model = create_student_model(len(vocab), pad_idx=vocab.pad_idx)
        model.eval()
        
        print(f"\nOriginal model:")
        print(f"  Parameters: {model.count_parameters():,}")
        print(f"  Size: {get_model_size(model):.2f} MB")
        
        # Quantize
        quantized_model = dynamic_quantize_model(model)
        
        print(f"\nQuantized model created successfully!")
        
        # Benchmark
        sample_input = torch.randn(1, 60, 138)
        
        print("\nBenchmarking...")
        fp32_stats = benchmark_inference(model, sample_input, num_runs=50)
        quant_stats = benchmark_inference(quantized_model, sample_input, num_runs=50)
        
        print(f"\nFP32 inference: {fp32_stats['mean_ms']:.2f} ms")
        print(f"INT8 inference: {quant_stats['mean_ms']:.2f} ms")
        print(f"Speedup: {fp32_stats['mean_ms'] / quant_stats['mean_ms']:.2f}x")
        
        # Save demo model
        os.makedirs("checkpoints", exist_ok=True)
        vocab.save("checkpoints/vocab.json")
        torch.save(model.state_dict(), "checkpoints/demo_model.pt")
        torch.save(quantized_model.state_dict(), "checkpoints/demo_model_quantized.pt")
        
        print("\nDemo models saved to checkpoints/")
        
    else:
        if not os.path.exists(args.checkpoint):
            print(f"Error: Checkpoint not found at {args.checkpoint}")
            print("Run with --demo flag to test with synthetic model")
            return
        
        if not os.path.exists(args.vocab):
            print(f"Error: Vocabulary not found at {args.vocab}")
            return
        
        quantized_model, stats = quantize_and_save(
            args.checkpoint,
            args.vocab,
            args.output,
            compare=not args.no_compare
        )
        
        print("\nQuantization complete!")
        print(f"Quantized model saved to: {args.output}")


if __name__ == "__main__":
    main()
