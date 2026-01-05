"""
Export script for ISL Translation Model.

Exports to:
- TorchScript (for mobile deployment)
- ONNX (for cross-platform deployment)

Author: ISL Translation Project
Date: January 2026
"""

import torch
import torch.nn as nn
import os
import argparse
from typing import Tuple, Optional
import warnings

from model import create_student_model, ISLTranslator, TCNEncoder, GRUDecoder
from dataset import Vocabulary, generate_synthetic_data


class EncoderWrapper(nn.Module):
    """
    Wrapper for encoder to simplify tracing.
    Takes only the landmark input and returns encoder output.
    """
    
    def __init__(self, encoder: TCNEncoder):
        super().__init__()
        self.encoder = encoder
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, 138) - Landmark features
        
        Returns:
            encoder_out: (batch, seq_len, hidden_dim)
        """
        out, _ = self.encoder(x, None)
        return out


class DecoderStepWrapper(nn.Module):
    """
    Wrapper for single decoder step for mobile inference.
    """
    
    def __init__(self, decoder: GRUDecoder, hidden_dim: int, num_layers: int):
        super().__init__()
        self.decoder = decoder
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
    
    def forward(
        self,
        token: torch.Tensor,
        encoder_out: torch.Tensor,
        hidden: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Single decoding step.
        
        Args:
            token: (batch, 1) - Current token
            encoder_out: (batch, src_len, hidden_dim)
            hidden: (num_layers, batch, hidden_dim)
        
        Returns:
            logits: (batch, vocab_size)
            new_hidden: (num_layers, batch, hidden_dim)
        """
        logits, new_hidden, _ = self.decoder.decode_step(
            token, encoder_out, None, hidden
        )
        return logits, new_hidden


class ISLTranslatorForExport(nn.Module):
    """
    Simplified model wrapper for export.
    Combines encoder and greedy decoding for end-to-end inference.
    """
    
    def __init__(
        self,
        model: ISLTranslator,
        max_len: int = 50,
        sos_idx: int = 1,
        eos_idx: int = 2
    ):
        super().__init__()
        self.encoder = model.encoder
        self.decoder = model.decoder
        self.max_len = max_len
        self.sos_idx = sos_idx
        self.eos_idx = eos_idx
        self.hidden_dim = model.hidden_dim
        self.num_layers = model.decoder.num_layers
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Full forward pass with greedy decoding.
        
        Args:
            x: (batch, seq_len, 138) - Landmark features
        
        Returns:
            tokens: (batch, max_len) - Predicted token indices
        """
        batch_size = x.size(0)
        device = x.device
        
        # Encode
        encoder_out, _ = self.encoder(x, None)
        
        # Initialize hidden state
        pooled = encoder_out.mean(dim=1)
        hidden = pooled.unsqueeze(0).repeat(self.num_layers, 1, 1)
        
        # Initialize with <sos>
        current_token = torch.full(
            (batch_size, 1),
            self.sos_idx,
            dtype=torch.long,
            device=device
        )
        
        # Collect predictions
        all_tokens = []
        
        for _ in range(self.max_len):
            logits, hidden, _ = self.decoder.decode_step(
                current_token, encoder_out, None, hidden
            )
            
            # Greedy selection
            next_token = logits.argmax(dim=-1, keepdim=True)
            all_tokens.append(next_token)
            current_token = next_token
        
        # Stack tokens
        tokens = torch.cat(all_tokens, dim=1)
        
        return tokens


def export_to_torchscript(
    model: ISLTranslator,
    output_path: str,
    vocab: Vocabulary,
    method: str = "trace"
) -> str:
    """
    Export model to TorchScript.
    
    Args:
        model: Model to export
        output_path: Output file path
        vocab: Vocabulary (for special token indices)
        method: "trace" or "script"
    
    Returns:
        Path to exported model
    """
    model.eval()
    
    # Create export wrapper
    export_model = ISLTranslatorForExport(
        model,
        max_len=50,
        sos_idx=vocab.sos_idx,
        eos_idx=vocab.eos_idx
    )
    export_model.eval()
    
    # Create dummy input
    dummy_input = torch.randn(1, 60, 138)
    
    if method == "trace":
        print("Tracing model...")
        with torch.no_grad():
            traced_model = torch.jit.trace(export_model, dummy_input)
    else:
        print("Scripting model...")
        with torch.no_grad():
            traced_model = torch.jit.script(export_model)
    
    # Optimize for mobile
    print("Optimizing for mobile...")
    traced_model = torch.jit.optimize_for_inference(traced_model)
    
    # Save
    traced_model.save(output_path)
    print(f"TorchScript model saved to {output_path}")
    
    # Verify
    print("Verifying exported model...")
    loaded_model = torch.jit.load(output_path)
    with torch.no_grad():
        test_output = loaded_model(dummy_input)
    print(f"Verification passed. Output shape: {test_output.shape}")
    
    return output_path


def export_encoder_to_torchscript(
    model: ISLTranslator,
    output_path: str
) -> str:
    """
    Export only encoder to TorchScript.
    Useful for mobile apps that need separate encoder/decoder.
    """
    model.eval()
    
    encoder_wrapper = EncoderWrapper(model.encoder)
    encoder_wrapper.eval()
    
    dummy_input = torch.randn(1, 60, 138)
    
    with torch.no_grad():
        traced_encoder = torch.jit.trace(encoder_wrapper, dummy_input)
    
    traced_encoder.save(output_path)
    print(f"Encoder saved to {output_path}")
    
    return output_path


def export_to_onnx(
    model: ISLTranslator,
    output_path: str,
    vocab: Vocabulary,
    opset_version: int = 14
) -> str:
    """
    Export model to ONNX format.
    
    Args:
        model: Model to export
        output_path: Output file path
        vocab: Vocabulary
        opset_version: ONNX opset version
    
    Returns:
        Path to exported model
    """
    model.eval()
    
    # For ONNX, we export just the encoder for simplicity
    # (Full seq2seq with attention is complex for ONNX)
    encoder_wrapper = EncoderWrapper(model.encoder)
    encoder_wrapper.eval()
    
    # Create dummy input
    dummy_input = torch.randn(1, 60, 138)
    
    print(f"Exporting to ONNX (opset {opset_version})...")
    
    # Export
    torch.onnx.export(
        encoder_wrapper,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=['landmarks'],
        output_names=['encoder_output'],
        dynamic_axes={
            'landmarks': {0: 'batch_size', 1: 'seq_len'},
            'encoder_output': {0: 'batch_size', 1: 'seq_len'}
        }
    )
    
    print(f"ONNX model saved to {output_path}")
    
    # Verify with ONNX Runtime if available
    try:
        import onnxruntime as ort
        
        print("Verifying with ONNX Runtime...")
        ort_session = ort.InferenceSession(output_path)
        
        # Test inference
        ort_inputs = {ort_session.get_inputs()[0].name: dummy_input.numpy()}
        ort_outputs = ort_session.run(None, ort_inputs)
        
        print(f"Verification passed. Output shape: {ort_outputs[0].shape}")
        
    except ImportError:
        print("ONNX Runtime not installed. Skipping verification.")
        print("Install with: pip install onnxruntime")
    
    return output_path


def export_for_tflite(
    model: ISLTranslator,
    output_dir: str,
    vocab: Vocabulary
) -> str:
    """
    Prepare model for TensorFlow Lite conversion.
    
    Note: This creates an ONNX model that can be converted to TFLite
    using onnx-tf and TensorFlow.
    
    Args:
        model: Model to export
        output_dir: Output directory
        vocab: Vocabulary
    
    Returns:
        Path to ONNX model (for TFLite conversion)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # First export to ONNX
    onnx_path = os.path.join(output_dir, "model_for_tflite.onnx")
    export_to_onnx(model, onnx_path, vocab, opset_version=12)
    
    print("\nTo convert to TFLite, run:")
    print("  pip install onnx-tf tensorflow")
    print("  python -c \"")
    print("    import onnx")
    print("    from onnx_tf.backend import prepare")
    print("    import tensorflow as tf")
    print(f"    onnx_model = onnx.load('{onnx_path}')")
    print("    tf_rep = prepare(onnx_model)")
    print(f"    tf_rep.export_graph('{output_dir}/saved_model')")
    print("    converter = tf.lite.TFLiteConverter.from_saved_model('saved_model')")
    print("    tflite_model = converter.convert()")
    print(f"    open('{output_dir}/model.tflite', 'wb').write(tflite_model)")
    print("  \"")
    
    return onnx_path


def export_all(
    checkpoint_path: str,
    vocab_path: str,
    output_dir: str
) -> dict:
    """
    Export model to all supported formats.
    
    Args:
        checkpoint_path: Path to model checkpoint
        vocab_path: Path to vocabulary
        output_dir: Output directory
    
    Returns:
        Dictionary of export paths
    """
    os.makedirs(output_dir, exist_ok=True)
    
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
    
    export_paths = {}
    
    # Export to TorchScript
    print("\n" + "=" * 50)
    print("EXPORTING TO TORCHSCRIPT")
    print("=" * 50)
    
    ts_path = os.path.join(output_dir, "model_torchscript.pt")
    try:
        export_to_torchscript(model, ts_path, vocab, method="trace")
        export_paths["torchscript"] = ts_path
    except Exception as e:
        print(f"TorchScript export failed: {e}")
    
    # Export encoder separately
    ts_encoder_path = os.path.join(output_dir, "encoder_torchscript.pt")
    try:
        export_encoder_to_torchscript(model, ts_encoder_path)
        export_paths["torchscript_encoder"] = ts_encoder_path
    except Exception as e:
        print(f"Encoder TorchScript export failed: {e}")
    
    # Export to ONNX
    print("\n" + "=" * 50)
    print("EXPORTING TO ONNX")
    print("=" * 50)
    
    onnx_path = os.path.join(output_dir, "model_encoder.onnx")
    try:
        export_to_onnx(model, onnx_path, vocab)
        export_paths["onnx"] = onnx_path
    except Exception as e:
        print(f"ONNX export failed: {e}")
    
    # Prepare for TFLite
    print("\n" + "=" * 50)
    print("PREPARING FOR TFLITE")
    print("=" * 50)
    
    try:
        tflite_onnx = export_for_tflite(model, output_dir, vocab)
        export_paths["tflite_prep"] = tflite_onnx
    except Exception as e:
        print(f"TFLite preparation failed: {e}")
    
    # Print summary
    print("\n" + "=" * 50)
    print("EXPORT SUMMARY")
    print("=" * 50)
    
    for format_name, path in export_paths.items():
        size_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"  {format_name}: {path} ({size_mb:.2f} MB)")
    
    return export_paths


def main():
    parser = argparse.ArgumentParser(description="Export ISL Translation Model")
    
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt",
                        help="Path to model checkpoint")
    parser.add_argument("--vocab", type=str, default="checkpoints/vocab.json",
                        help="Path to vocabulary")
    parser.add_argument("--output_dir", type=str, default="exports",
                        help="Output directory for exported models")
    parser.add_argument("--format", type=str, default="all",
                        choices=["all", "torchscript", "onnx", "tflite"],
                        help="Export format")
    parser.add_argument("--demo", action="store_true",
                        help="Run demo with synthetic model")
    
    args = parser.parse_args()
    
    if args.demo:
        print("Running export demo with synthetic model...")
        
        # Generate synthetic vocabulary
        _, sentences, vocab = generate_synthetic_data(num_samples=10, vocab_size=35)
        
        # Create model
        model = create_student_model(len(vocab), pad_idx=vocab.pad_idx)
        model.eval()
        
        # Create output directory
        os.makedirs(args.output_dir, exist_ok=True)
        
        # Save vocabulary and model for demo
        vocab.save(os.path.join(args.output_dir, "vocab.json"))
        torch.save(model.state_dict(), os.path.join(args.output_dir, "demo_model.pt"))
        
        print(f"\nModel parameters: {model.count_parameters():,}")
        
        if args.format in ["all", "torchscript"]:
            print("\n" + "=" * 50)
            print("EXPORTING TO TORCHSCRIPT")
            print("=" * 50)
            
            ts_path = os.path.join(args.output_dir, "demo_torchscript.pt")
            try:
                export_to_torchscript(model, ts_path, vocab)
            except Exception as e:
                print(f"TorchScript export failed: {e}")
                # Try encoder only
                ts_enc_path = os.path.join(args.output_dir, "demo_encoder_torchscript.pt")
                export_encoder_to_torchscript(model, ts_enc_path)
        
        if args.format in ["all", "onnx"]:
            print("\n" + "=" * 50)
            print("EXPORTING TO ONNX")
            print("=" * 50)
            
            onnx_path = os.path.join(args.output_dir, "demo_encoder.onnx")
            try:
                export_to_onnx(model, onnx_path, vocab)
            except Exception as e:
                print(f"ONNX export failed: {e}")
        
        print("\nDemo export complete!")
        print(f"Files saved to: {args.output_dir}")
        
    else:
        if not os.path.exists(args.checkpoint):
            print(f"Error: Checkpoint not found at {args.checkpoint}")
            print("Run with --demo flag to test with synthetic model")
            return
        
        if not os.path.exists(args.vocab):
            print(f"Error: Vocabulary not found at {args.vocab}")
            return
        
        if args.format == "all":
            export_all(args.checkpoint, args.vocab, args.output_dir)
        else:
            # Load model
            vocab = Vocabulary.load(args.vocab)
            model = create_student_model(len(vocab), pad_idx=vocab.pad_idx)
            
            checkpoint = torch.load(args.checkpoint, map_location='cpu')
            if "student_state_dict" in checkpoint:
                model.load_state_dict(checkpoint["student_state_dict"])
            else:
                model.load_state_dict(checkpoint)
            
            model.eval()
            os.makedirs(args.output_dir, exist_ok=True)
            
            if args.format == "torchscript":
                path = os.path.join(args.output_dir, "model_torchscript.pt")
                export_to_torchscript(model, path, vocab)
            elif args.format == "onnx":
                path = os.path.join(args.output_dir, "model_encoder.onnx")
                export_to_onnx(model, path, vocab)
            elif args.format == "tflite":
                export_for_tflite(model, args.output_dir, vocab)
        
        print("\nExport complete!")


if __name__ == "__main__":
    main()
