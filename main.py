"""
ISL to English Translation System - Main Entry Point

A complete PyTorch implementation for translating Indian Sign Language
gesture sequences (represented as MediaPipe landmarks) to English sentences.

Usage:
    # Run complete pipeline demo
    python main.py --demo
    
    # Train with synthetic data
    python main.py --mode train --use_synthetic --epochs 50
    
    # Evaluate trained model
    python main.py --mode test --checkpoint checkpoints/best_model.pt
    
    # Export for mobile
    python main.py --mode export --checkpoint checkpoints/best_model.pt

Author: ISL Translation Project
Date: January 2026
"""

import argparse
import os
import sys
import torch

def check_dependencies():
    """Check if all required dependencies are installed."""
    required = ['torch', 'numpy', 'tqdm']
    missing = []
    
    for pkg in required:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)
    
    if missing:
        print(f"Missing dependencies: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    return True


def run_demo():
    """Run a complete demonstration of the system."""
    print("\n" + "=" * 60)
    print("ISL TO ENGLISH TRANSLATION SYSTEM - DEMO")
    print("=" * 60)
    
    from dataset import generate_synthetic_data, create_dataloaders
    from model import create_teacher_model, create_student_model
    from inference import ISLInference
    from test import ISLEvaluator, compute_wer, compute_bleu
    from quantize import dynamic_quantize_model, benchmark_inference
    
    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")
    
    # Step 1: Generate synthetic data
    print("\n[1/6] Generating synthetic data...")
    landmarks, sentences, vocab = generate_synthetic_data(
        num_samples=100,
        vocab_size=35
    )
    print(f"  - Generated {len(landmarks)} samples")
    print(f"  - Vocabulary size: {len(vocab)} tokens")
    print(f"  - Sample sentence: '{sentences[0]}'")
    
    # Step 2: Create models
    print("\n[2/6] Creating models...")
    teacher = create_teacher_model(len(vocab), pad_idx=vocab.pad_idx)
    student = create_student_model(len(vocab), pad_idx=vocab.pad_idx)
    
    print(f"  - Teacher: {teacher.count_parameters():,} parameters")
    print(f"  - Student: {student.count_parameters():,} parameters")
    
    # Step 3: Quick training demo (just a few steps)
    print("\n[3/6] Training demo (5 batches)...")
    
    train_loader, _, _, _ = create_dataloaders(
        landmarks[:80], sentences[:80],
        landmarks[80:], sentences[80:],
        vocab=vocab,
        batch_size=8
    )
    
    student = student.to(device)
    optimizer = torch.optim.Adam(student.parameters(), lr=3e-4)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)
    
    student.train()
    for i, batch in enumerate(train_loader):
        if i >= 5:
            break
        
        src = batch["src"].to(device)
        src_lens = batch["src_lens"].to(device)
        tgt = batch["tgt"].to(device)
        
        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]
        
        optimizer.zero_grad()
        logits, _ = student(src, tgt_input, src_lens)
        
        loss = criterion(
            logits.view(-1, len(vocab)),
            tgt_output.reshape(-1)
        )
        loss.backward()
        optimizer.step()
        
        print(f"    Batch {i+1}/5 - Loss: {loss.item():.4f}")
    
    # Step 4: Inference demo
    print("\n[4/6] Inference demo...")
    student.eval()
    student = student.to('cpu')
    
    inference = ISLInference(student, vocab, torch.device('cpu'))
    
    test_landmarks = landmarks[90]
    test_sentence = sentences[90]
    
    prediction, time_ms = inference.translate_with_timing(test_landmarks)
    
    print(f"  - Ground truth: '{test_sentence}'")
    print(f"  - Prediction:   '{prediction}'")
    print(f"  - Inference time: {time_ms:.2f} ms")
    
    wer = compute_wer(test_sentence, prediction)
    print(f"  - WER: {wer:.3f}")
    
    # Step 5: Quantization demo
    print("\n[5/6] Quantization demo...")
    quantized = dynamic_quantize_model(student)
    
    sample_input = torch.randn(1, 60, 138)
    
    fp32_stats = benchmark_inference(student, sample_input, num_runs=20)
    quant_stats = benchmark_inference(quantized, sample_input, num_runs=20)
    
    print(f"  - FP32 inference: {fp32_stats['mean_ms']:.2f} ms")
    print(f"  - INT8 inference: {quant_stats['mean_ms']:.2f} ms")
    print(f"  - Speedup: {fp32_stats['mean_ms']/quant_stats['mean_ms']:.2f}x")
    
    # Step 6: Export demo
    print("\n[6/6] Export demo...")
    os.makedirs("demo_exports", exist_ok=True)
    
    # Save model
    torch.save(student.state_dict(), "demo_exports/student_model.pt")
    vocab.save("demo_exports/vocab.json")
    
    # TorchScript export (encoder only for simplicity)
    from export import EncoderWrapper
    encoder_wrapper = EncoderWrapper(student.encoder)
    encoder_wrapper.eval()
    
    try:
        traced = torch.jit.trace(encoder_wrapper, sample_input)
        traced.save("demo_exports/encoder_traced.pt")
        print("  - TorchScript: demo_exports/encoder_traced.pt")
    except Exception as e:
        print(f"  - TorchScript export skipped: {e}")
    
    print("\n" + "=" * 60)
    print("DEMO COMPLETE!")
    print("=" * 60)
    print("\nGenerated files:")
    print("  - demo_exports/student_model.pt")
    print("  - demo_exports/vocab.json")
    print("  - demo_exports/encoder_traced.pt")
    print("\nNext steps:")
    print("  1. Train on real data: python train.py --epochs 100")
    print("  2. Evaluate: python test.py --checkpoint checkpoints/best_model.pt")
    print("  3. Export: python export.py --format all")


def main():
    parser = argparse.ArgumentParser(
        description="ISL to English Translation System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --demo                    Run complete demo
  python main.py --mode train              Train model
  python main.py --mode test               Evaluate model
  python main.py --mode export             Export for deployment
  python main.py --mode quantize           Quantize model
        """
    )
    
    parser.add_argument("--demo", action="store_true",
                        help="Run complete demonstration")
    parser.add_argument("--mode", type=str, default=None,
                        choices=["train", "test", "inference", "export", "quantize"],
                        help="Operation mode")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt",
                        help="Path to model checkpoint")
    parser.add_argument("--vocab", type=str, default="checkpoints/vocab.json",
                        help="Path to vocabulary file")
    parser.add_argument("--use_synthetic", action="store_true",
                        help="Use synthetic data")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Batch size")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device (cuda/cpu/auto)")
    
    args = parser.parse_args()
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    # Set device
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    
    # Run demo
    if args.demo:
        run_demo()
        return
    
    # Run specific mode
    if args.mode is None:
        parser.print_help()
        print("\nRun with --demo for a quick demonstration.")
        return
    
    if args.mode == "train":
        print("Starting training...")
        print("Run: python train.py --use_synthetic --epochs", args.epochs)
        import train
        sys.argv = [
            "train.py",
            "--use_synthetic" if args.use_synthetic else "",
            "--epochs", str(args.epochs),
            "--batch_size", str(args.batch_size),
            "--device", device
        ]
        sys.argv = [a for a in sys.argv if a]  # Remove empty strings
        train.main()
        
    elif args.mode == "test":
        print("Starting evaluation...")
        import test
        sys.argv = [
            "test.py",
            "--use_synthetic" if args.use_synthetic else "",
            "--device", device
        ]
        if os.path.exists(args.checkpoint):
            sys.argv.extend(["--checkpoint", args.checkpoint])
            sys.argv.extend(["--vocab", args.vocab])
        sys.argv = [a for a in sys.argv if a]
        test.main()
        
    elif args.mode == "inference":
        print("Starting inference...")
        import inference
        sys.argv = ["inference.py", "--device", device]
        if os.path.exists(args.checkpoint):
            sys.argv.extend(["--checkpoint", args.checkpoint])
            sys.argv.extend(["--vocab", args.vocab])
        inference.main()
        
    elif args.mode == "export":
        print("Starting export...")
        import export
        sys.argv = ["export.py", "--demo" if args.use_synthetic else ""]
        if os.path.exists(args.checkpoint):
            sys.argv = [
                "export.py",
                "--checkpoint", args.checkpoint,
                "--vocab", args.vocab,
                "--format", "all"
            ]
        sys.argv = [a for a in sys.argv if a]
        export.main()
        
    elif args.mode == "quantize":
        print("Starting quantization...")
        import quantize
        sys.argv = ["quantize.py", "--demo" if args.use_synthetic else ""]
        if os.path.exists(args.checkpoint):
            sys.argv = [
                "quantize.py",
                "--checkpoint", args.checkpoint,
                "--vocab", args.vocab
            ]
        sys.argv = [a for a in sys.argv if a]
        quantize.main()


if __name__ == "__main__":
    main()
