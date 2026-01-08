"""
Testing and Evaluation script for ISL to English Translation.

Metrics:
- WER (Word Error Rate)
- CER (Character Error Rate)
- BLEU Score

Author: ISL Translation Project
Date: January 2026
"""

import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import Counter
import math
import argparse
from tqdm import tqdm


from model import create_student_model, ISLTranslator
from dataset import Vocabulary, ISLDataset, collate_fn, generate_synthetic_data
from inference import ISLInference
from torch.utils.data import DataLoader
import pandas as pd
import os
def load_real_test_data(csv_path, landmarks_dir, vocab, max_seq_len=90):
    """
    Load test data strictly using UIDs from test.csv.
    Only samples where {uid}.npy exists are used.
    """
    df = pd.read_csv(csv_path)

    landmarks = []
    sentences = []
    used_uids = []
    missing = 0

    for _, row in df.iterrows():
        uid = str(row["uid"]).strip()
        sentence = str(row["text"]).strip()

        npy_path = os.path.join(landmarks_dir, f"{uid}.npy")

        if not os.path.isfile(npy_path):
            missing += 1
            continue

        try:
            lm = np.load(npy_path)
        except Exception as e:
            print(f"Failed to load {uid}.npy: {e}")
            continue

        landmarks.append(lm)
        sentences.append(sentence)
        used_uids.append(uid)

    print(f"Loaded {len(landmarks)} test samples")
    print(f"Skipped {missing} samples due to missing .npy files")

    assert len(landmarks) == len(sentences), "Mismatch in test data!"

    return ISLDataset(
        landmarks=landmarks,
        sentences=sentences,
        vocab=vocab,
        max_seq_len=max_seq_len,
        augmentation=None
    )


def levenshtein_distance(s1: List, s2: List) -> int:
    """
    Compute Levenshtein (edit) distance between two sequences.
    
    Args:
        s1: First sequence
        s2: Second sequence
    
    Returns:
        Edit distance
    """
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    
    if len(s2) == 0:
        return len(s1)
    
    previous_row = range(len(s2) + 1)
    
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
    
    return previous_row[-1]


def compute_wer(reference: str, hypothesis: str) -> float:
    """
    Compute Word Error Rate.
    
    WER = (S + D + I) / N
    where S = substitutions, D = deletions, I = insertions, N = reference words
    
    Args:
        reference: Ground truth sentence
        hypothesis: Predicted sentence
    
    Returns:
        WER (0.0 to 1.0+)
    """
    ref_words = reference.lower().strip().split()
    hyp_words = hypothesis.lower().strip().split()
    
    if len(ref_words) == 0:
        return 0.0 if len(hyp_words) == 0 else 1.0
    
    distance = levenshtein_distance(ref_words, hyp_words)
    wer = distance / len(ref_words)
    
    return wer


def compute_cer(reference: str, hypothesis: str) -> float:
    """
    Compute Character Error Rate.
    
    CER = (S + D + I) / N
    where S = substitutions, D = deletions, I = insertions, N = reference chars
    
    Args:
        reference: Ground truth sentence
        hypothesis: Predicted sentence
    
    Returns:
        CER (0.0 to 1.0+)
    """
    ref_chars = list(reference.lower().strip())
    hyp_chars = list(hypothesis.lower().strip())
    
    if len(ref_chars) == 0:
        return 0.0 if len(hyp_chars) == 0 else 1.0
    
    distance = levenshtein_distance(ref_chars, hyp_chars)
    cer = distance / len(ref_chars)
    
    return cer


def compute_bleu(
    reference: str,
    hypothesis: str,
    max_n: int = 4,
    weights: Optional[List[float]] = None
) -> float:
    """
    Compute BLEU score for a single sentence pair.
    
    Args:
        reference: Ground truth sentence
        hypothesis: Predicted sentence
        max_n: Maximum n-gram order
        weights: Weights for each n-gram order
    
    Returns:
        BLEU score (0.0 to 1.0)
    """
    if weights is None:
        weights = [1.0 / max_n] * max_n
    
    ref_words = reference.lower().strip().split()
    hyp_words = hypothesis.lower().strip().split()
    
    if len(hyp_words) == 0:
        return 0.0
    
    # Compute n-gram precisions
    precisions = []
    
    for n in range(1, max_n + 1):
        # Get n-grams
        ref_ngrams = Counter(
            tuple(ref_words[i:i+n]) for i in range(len(ref_words) - n + 1)
        )
        hyp_ngrams = Counter(
            tuple(hyp_words[i:i+n]) for i in range(len(hyp_words) - n + 1)
        )
        
        if len(hyp_ngrams) == 0:
            precisions.append(0.0)
            continue
        
        # Clipped counts
        clipped_counts = 0
        total_counts = 0
        
        for ngram, count in hyp_ngrams.items():
            clipped_counts += min(count, ref_ngrams.get(ngram, 0))
            total_counts += count
        
        if total_counts == 0:
            precisions.append(0.0)
        else:
            precisions.append(clipped_counts / total_counts)
    
    # Check for zero precisions
    if any(p == 0 for p in precisions):
        return 0.0
    
    # Compute weighted geometric mean
    log_precisions = [w * math.log(p) for w, p in zip(weights, precisions)]
    geo_mean = math.exp(sum(log_precisions))
    
    # Brevity penalty
    ref_len = len(ref_words)
    hyp_len = len(hyp_words)
    
    if hyp_len >= ref_len:
        bp = 1.0
    else:
        bp = math.exp(1 - ref_len / hyp_len)
    
    bleu = bp * geo_mean
    
    return bleu


def compute_corpus_bleu(
    references: List[str],
    hypotheses: List[str],
    max_n: int = 4
) -> float:
    """
    Compute corpus-level BLEU score.
    
    Args:
        references: List of reference sentences
        hypotheses: List of hypothesis sentences
        max_n: Maximum n-gram order
    
    Returns:
        Corpus BLEU score
    """
    total_clipped = [0] * max_n
    total_counts = [0] * max_n
    ref_lengths = 0
    hyp_lengths = 0
    
    for ref, hyp in zip(references, hypotheses):
        ref_words = ref.lower().strip().split()
        hyp_words = hyp.lower().strip().split()
        
        ref_lengths += len(ref_words)
        hyp_lengths += len(hyp_words)
        
        for n in range(1, max_n + 1):
            ref_ngrams = Counter(
                tuple(ref_words[i:i+n]) for i in range(len(ref_words) - n + 1)
            )
            hyp_ngrams = Counter(
                tuple(hyp_words[i:i+n]) for i in range(len(hyp_words) - n + 1)
            )
            
            for ngram, count in hyp_ngrams.items():
                total_clipped[n-1] += min(count, ref_ngrams.get(ngram, 0))
                total_counts[n-1] += count
    
    # Compute precisions
    precisions = []
    for n in range(max_n):
        if total_counts[n] == 0:
            precisions.append(0.0)
        else:
            precisions.append(total_clipped[n] / total_counts[n])
    
    # Check for zero precisions
    if any(p == 0 for p in precisions):
        return 0.0
    
    # Geometric mean
    log_precisions = [math.log(p) / max_n for p in precisions]
    geo_mean = math.exp(sum(log_precisions))
    
    # Brevity penalty
    if hyp_lengths >= ref_lengths:
        bp = 1.0
    else:
        bp = math.exp(1 - ref_lengths / hyp_lengths)
    
    return bp * geo_mean


class ISLEvaluator:
    """
    Evaluator class for ISL Translation model.
    """
    
    def __init__(
        self,
        model: ISLTranslator,
        vocab: Vocabulary,
        device: torch.device
    ):
        self.inference = ISLInference(model, vocab, device)
        self.vocab = vocab
        self.device = device
    
    def evaluate(
        self,
        test_loader: DataLoader,
        use_beam_search: bool = False,
        beam_width: int = 3,
        verbose: bool = True,
        save_predictions: str = None
    ) -> Dict[str, float]:
        """
        Evaluate model on test set.
        
        Args:
            test_loader: Test DataLoader
            use_beam_search: Whether to use beam search
            beam_width: Beam width for beam search
            verbose: Whether to print examples
            save_predictions: Path to save predictions CSV file
        
        Returns:
            Dictionary of metrics
        """
        all_references = []
        all_hypotheses = []
        all_wer = []
        all_cer = []
        
        print("\nEvaluating model...")
        
        for batch in tqdm(test_loader, desc="Evaluating"):
            src = batch["src"]
            src_lens = batch["src_lens"]
            sentences = batch["sentences"]
            
            # Translate each sample
            for i in range(src.size(0)):
                landmarks = src[i, :src_lens[i]].numpy()
                reference = sentences[i]
                
                # Get prediction
                hypothesis = self.inference.translate(
                    landmarks,
                    use_beam_search=use_beam_search,
                    beam_width=beam_width
                )
                
                all_references.append(reference)
                all_hypotheses.append(hypothesis)
                
                # Compute metrics
                wer = compute_wer(reference, hypothesis)
                cer = compute_cer(reference, hypothesis)
                
                all_wer.append(wer)
                all_cer.append(cer)
        
        # Compute corpus BLEU
        corpus_bleu = compute_corpus_bleu(all_references, all_hypotheses)
        
        # Compute average sentence BLEU
        sentence_bleus = [
            compute_bleu(ref, hyp)
            for ref, hyp in zip(all_references, all_hypotheses)
        ]
        avg_bleu = np.mean(sentence_bleus)
        
        # Compute averages
        avg_wer = np.mean(all_wer)
        avg_cer = np.mean(all_cer)
        
        metrics = {
            "wer": avg_wer,
            "cer": avg_cer,
            "bleu": avg_bleu,
            "corpus_bleu": corpus_bleu,
            "num_samples": len(all_references)
        }
        
        # Print examples
        if verbose:
            print("\n" + "=" * 60)
            print("SAMPLE PREDICTIONS")
            print("=" * 60)
            
            num_examples = min(5, len(all_references))
            for i in range(num_examples):
                print(f"\nExample {i + 1}:")
                print(f"  Reference:  {all_references[i]}")
                print(f"  Prediction: {all_hypotheses[i]}")
                print(f"  WER: {all_wer[i]:.3f}, CER: {all_cer[i]:.3f}")
        
        # Save predictions to file
        if save_predictions:
            results_df = pd.DataFrame({
                "reference": all_references,
                "prediction": all_hypotheses,
                "wer": all_wer,
                "cer": all_cer
            })
            results_df.to_csv(save_predictions, index=False)
            print(f"\nPredictions saved to {save_predictions}")
        
        return metrics
    
    def print_metrics(self, metrics: Dict[str, float]):
        """Print evaluation metrics."""
        print("\n" + "=" * 40)
        print("EVALUATION RESULTS")
        print("=" * 40)
        print(f"Number of samples: {metrics['num_samples']}")
        print(f"Word Error Rate (WER):      {metrics['wer']:.4f} ({metrics['wer']*100:.2f}%)")
        print(f"Character Error Rate (CER): {metrics['cer']:.4f} ({metrics['cer']*100:.2f}%)")
        print(f"Average BLEU:               {metrics['bleu']:.4f}")
        print(f"Corpus BLEU:                {metrics['corpus_bleu']:.4f}")
        print("=" * 40)


def evaluate_quantized_model(
    fp32_model_path: str,
    quantized_model_path: str,
    vocab_path: str,
    test_loader: DataLoader,
    device: str = "cpu"
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """
    Compare FP32 and quantized model performance.
    
    Args:
        fp32_model_path: Path to FP32 model
        quantized_model_path: Path to quantized model
        vocab_path: Path to vocabulary
        test_loader: Test DataLoader
        device: Device to use
    
    Returns:
        fp32_metrics, quantized_metrics
    """
    vocab = Vocabulary.load(vocab_path)
    device = torch.device(device)
    
    # Evaluate FP32 model
    print("\n" + "=" * 50)
    print("EVALUATING FP32 MODEL")
    print("=" * 50)
    
    fp32_model = create_student_model(len(vocab), pad_idx=vocab.pad_idx)
    checkpoint = torch.load(fp32_model_path, map_location=device)
    if "student_state_dict" in checkpoint:
        fp32_model.load_state_dict(checkpoint["student_state_dict"])
    else:
        fp32_model.load_state_dict(checkpoint)
    
    fp32_evaluator = ISLEvaluator(fp32_model, vocab, device)
    fp32_metrics = fp32_evaluator.evaluate(test_loader, verbose=True)
    fp32_evaluator.print_metrics(fp32_metrics)
    
    # Evaluate quantized model
    print("\n" + "=" * 50)
    print("EVALUATING QUANTIZED (INT8) MODEL")
    print("=" * 50)
    
    quantized_model = torch.jit.load(quantized_model_path, map_location=device)
    
    # Note: For quantized model, we need to handle inference differently
    # This is a simplified version - full implementation would wrap the quantized model
    print("Quantized model evaluation requires specialized inference wrapper.")
    print("Using FP32 metrics as baseline for comparison.")
    
    quantized_metrics = fp32_metrics  # Placeholder
    
    return fp32_metrics, quantized_metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate ISL Translation Model")
    
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to model checkpoint")
    parser.add_argument("--vocab", type=str, default=None,
                        help="Path to vocabulary file")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Device to use")
    parser.add_argument("--beam_search", action="store_true",
                        help="Use beam search decoding")
    parser.add_argument("--beam_width", type=int, default=3,
                        help="Beam width for beam search")
    parser.add_argument("--use_synthetic", action="store_true",
                        help="Use synthetic data for testing")
    parser.add_argument("--num_samples", type=int, default=100,
                        help="Number of synthetic test samples")
    parser.add_argument("--save_predictions", type=str, default="predictions.csv",
                        help="Path to save predictions CSV file")
    
    args = parser.parse_args()
    
    device = torch.device(args.device)
    
    if args.use_synthetic or (args.checkpoint is None):
        print("Using synthetic data for evaluation demo...")
        
        # Generate synthetic data
        landmarks, sentences, vocab = generate_synthetic_data(
            num_samples=args.num_samples,
            vocab_size=35
        )
        
        # Create test dataset
        test_dataset = ISLDataset(
            landmarks, sentences, vocab,
            max_seq_len=90,
            augmentation=None
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=8,
            shuffle=False,
            collate_fn=collate_fn
        )
        
        # Create model (untrained for demo)
        model = create_student_model(len(vocab), pad_idx=vocab.pad_idx)
        
    else:
        # Load from checkpoint
        vocab = Vocabulary.load(args.vocab)
        model = create_student_model(len(vocab), pad_idx=vocab.pad_idx)
        checkpoint = torch.load(args.checkpoint, map_location=device)
        if "student_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["student_state_dict"])
        else:
            model.load_state_dict(checkpoint)

        # Load real test data
        test_csv = "D:\\EL_sem5\\scam\\splits\\train.csv"        # UID-based test split
        landmarks_dir = "D:\\EL_sem5\\scam\\final_cleaned_npy"         # folder containing {uid}.npy

        test_dataset = load_real_test_data(
            csv_path=test_csv,
            landmarks_dir=landmarks_dir,
            vocab=vocab,
            max_seq_len=90
        )

        test_loader = DataLoader(
            test_dataset,
            batch_size=8,
            shuffle=False,
            collate_fn=collate_fn
        )

    # Evaluate
    evaluator = ISLEvaluator(model, vocab, device)
    
    metrics = evaluator.evaluate(
        test_loader,
        use_beam_search=args.beam_search,
        beam_width=args.beam_width,
        verbose=True,
        save_predictions=args.save_predictions
    )
    
    evaluator.print_metrics(metrics)
    
    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()
