"""
Inference script for ISL to English Translation.

Provides:
- Greedy decoding
- Beam search decoding
- Batch inference
- Single sample inference

Author: ISL Translation Project
Date: January 2026
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Optional, Tuple, Union
import time

from model import ISLTranslator, create_student_model
from dataset import Vocabulary


class ISLInference:
    """
    Inference class for ISL to English Translation.
    Supports greedy and beam search decoding.
    """
    
    def __init__(
        self,
        model: ISLTranslator,
        vocab: Vocabulary,
        device: torch.device,
        max_len: int = 50
    ):
        self.model = model.to(device)
        self.model.eval()
        self.vocab = vocab
        self.device = device
        self.max_len = max_len
    
    @torch.no_grad()
    def greedy_decode(
        self,
        src: torch.Tensor,
        src_len: Optional[torch.Tensor] = None
    ) -> Tuple[List[int], List[float]]:
        """
        Greedy decoding for a single sample.
        
        Args:
            src: (1, T, 138) - Source landmark sequence
            src_len: (1,) - Source sequence length
        
        Returns:
            tokens: List of predicted token indices
            probs: List of token probabilities
        """
        # Encode
        encoder_out, encoder_mask = self.model.encoder(src, src_len)
        
        # Initialize decoder
        batch_size = 1
        hidden = None
        
        # Initialize with mean-pooled encoder output
        if encoder_mask is not None:
            masked_encoder = encoder_out * encoder_mask.unsqueeze(-1).float()
            pooled = masked_encoder.sum(dim=1) / encoder_mask.sum(dim=1, keepdim=True).float()
        else:
            pooled = encoder_out.mean(dim=1)
        hidden = pooled.unsqueeze(0).repeat(self.model.decoder.num_layers, 1, 1)
        
        # Start with <sos> token
        current_token = torch.LongTensor([[self.vocab.sos_idx]]).to(self.device)
        
        tokens = []
        probs = []
        
        for _ in range(self.max_len):
            # Decode one step
            logits, hidden, _ = self.model.decoder.decode_step(
                current_token, encoder_out, encoder_mask, hidden
            )
            
            # Get probabilities
            prob = F.softmax(logits, dim=-1)
            
            # Greedy selection
            max_prob, next_token = prob.max(dim=-1)
            
            token_id = next_token.item()
            tokens.append(token_id)
            probs.append(max_prob.item())
            
            # Stop if <eos> generated
            if token_id == self.vocab.eos_idx:
                break
            
            # Update current token
            current_token = next_token.unsqueeze(1)
        
        return tokens, probs
    
    @torch.no_grad()
    def beam_search_decode(
        self,
        src: torch.Tensor,
        src_len: Optional[torch.Tensor] = None,
        beam_width: int = 3,
        length_penalty: float = 0.6
    ) -> Tuple[List[int], float]:
        """
        Beam search decoding for a single sample.
        
        Args:
            src: (1, T, 138) - Source landmark sequence
            src_len: (1,) - Source sequence length
            beam_width: Number of beams
            length_penalty: Length normalization factor
        
        Returns:
            tokens: List of predicted token indices
            score: Sequence score
        """
        # Encode
        encoder_out, encoder_mask = self.model.encoder(src, src_len)
        
        # Expand for beam search
        encoder_out = encoder_out.repeat(beam_width, 1, 1)
        if encoder_mask is not None:
            encoder_mask = encoder_mask.repeat(beam_width, 1)
        
        # Initialize hidden state
        if encoder_mask is not None:
            masked_encoder = encoder_out * encoder_mask.unsqueeze(-1).float()
            lengths = encoder_mask.sum(dim=1, keepdim=True).float()
            pooled = masked_encoder.sum(dim=1) / lengths
        else:
            pooled = encoder_out.mean(dim=1)
        hidden = pooled.unsqueeze(0).repeat(self.model.decoder.num_layers, 1, 1)
        
        # Initialize beams
        # Each beam: (tokens, score, hidden, finished)
        beams = [(
            [self.vocab.sos_idx],
            0.0,
            hidden[:, 0:1, :].clone(),
            False
        )]
        
        for step in range(self.max_len):
            all_candidates = []
            
            for beam_idx, (tokens, score, h, finished) in enumerate(beams):
                if finished:
                    all_candidates.append((tokens, score, h, True))
                    continue
                
                # Get current token
                current_token = torch.LongTensor([[tokens[-1]]]).to(self.device)
                
                # Decode one step
                logits, new_hidden, _ = self.model.decoder.decode_step(
                    current_token,
                    encoder_out[0:1],
                    encoder_mask[0:1] if encoder_mask is not None else None,
                    h
                )
                
                # Get log probabilities
                log_probs = F.log_softmax(logits, dim=-1)
                
                # Get top-k tokens
                top_probs, top_tokens = log_probs.topk(beam_width, dim=-1)
                
                for k in range(beam_width):
                    token_id = top_tokens[0, k].item()
                    token_prob = top_probs[0, k].item()
                    
                    new_tokens = tokens + [token_id]
                    new_score = score + token_prob
                    
                    is_finished = (token_id == self.vocab.eos_idx)
                    
                    all_candidates.append((
                        new_tokens,
                        new_score,
                        new_hidden.clone(),
                        is_finished
                    ))
            
            # Select top beams
            # Apply length penalty
            def get_score(candidate):
                tokens, score, _, finished = candidate
                length = len(tokens)
                if finished:
                    return score / (length ** length_penalty)
                return score / (length ** length_penalty)
            
            all_candidates.sort(key=get_score, reverse=True)
            beams = all_candidates[:beam_width]
            
            # Check if all beams finished
            if all(b[3] for b in beams):
                break
        
        # Return best beam
        best_beam = max(beams, key=lambda x: x[1] / (len(x[0]) ** length_penalty))
        tokens = best_beam[0][1:]  # Remove <sos>
        score = best_beam[1]
        
        return tokens, score
    
    def translate(
        self,
        landmarks: Union[np.ndarray, torch.Tensor],
        use_beam_search: bool = False,
        beam_width: int = 3
    ) -> str:
        """
        Translate landmark sequence to English sentence.
        
        Args:
            landmarks: (T, 138) - Landmark sequence
            use_beam_search: Whether to use beam search
            beam_width: Beam width for beam search
        
        Returns:
            Translated English sentence
        """
        # Convert to tensor
        if isinstance(landmarks, np.ndarray):
            landmarks = torch.FloatTensor(landmarks)
        
        # Add batch dimension
        src = landmarks.unsqueeze(0).to(self.device)
        src_len = torch.LongTensor([landmarks.shape[0]]).to(self.device)
        
        # Decode
        if use_beam_search:
            tokens, _ = self.beam_search_decode(src, src_len, beam_width)
        else:
            tokens, _ = self.greedy_decode(src, src_len)
        
        # Decode tokens to sentence
        sentence = self.vocab.decode(tokens, remove_special=True)
        
        return sentence
    
    def translate_batch(
        self,
        landmarks_batch: List[np.ndarray],
        use_beam_search: bool = False
    ) -> List[str]:
        """
        Translate a batch of landmark sequences.
        
        Args:
            landmarks_batch: List of (T, 138) landmark arrays
            use_beam_search: Whether to use beam search
        
        Returns:
            List of translated sentences
        """
        sentences = []
        
        for landmarks in landmarks_batch:
            sentence = self.translate(landmarks, use_beam_search)
            sentences.append(sentence)
        
        return sentences
    
    def translate_with_timing(
        self,
        landmarks: np.ndarray,
        use_beam_search: bool = False
    ) -> Tuple[str, float]:
        """
        Translate with timing information.
        
        Returns:
            sentence: Translated sentence
            time_ms: Inference time in milliseconds
        """
        start_time = time.time()
        sentence = self.translate(landmarks, use_beam_search)
        end_time = time.time()
        
        time_ms = (end_time - start_time) * 1000
        
        return sentence, time_ms


def load_model_for_inference(
    checkpoint_path: str,
    vocab_path: str,
    device: str = "cpu"
) -> ISLInference:
    """
    Load model and vocabulary for inference.
    
    Args:
        checkpoint_path: Path to model checkpoint
        vocab_path: Path to vocabulary file
        device: Device to use
    
    Returns:
        ISLInference object
    """
    # Load vocabulary
    vocab = Vocabulary.load(vocab_path)
    print(f"Loaded vocabulary with {len(vocab)} tokens")
    
    # Create model
    model = create_student_model(len(vocab), pad_idx=vocab.pad_idx)
    
    # Load weights
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if "student_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["student_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    
    print(f"Loaded model from {checkpoint_path}")
    
    # Create inference object
    device = torch.device(device)
    inference = ISLInference(model, vocab, device)
    
    return inference


def main():
    """Demo inference on synthetic data."""
    import argparse
    from dataset import generate_synthetic_data
    
    parser = argparse.ArgumentParser(description="ISL Translation Inference")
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
    
    args = parser.parse_args()
    
    if args.checkpoint and args.vocab:
        # Load from checkpoint
        inference = load_model_for_inference(
            args.checkpoint,
            args.vocab,
            args.device
        )
    else:
        # Demo with random model
        print("No checkpoint provided. Running demo with untrained model...")
        
        # Generate synthetic data
        landmarks, sentences, vocab = generate_synthetic_data(
            num_samples=10,
            vocab_size=35
        )
        
        # Create model
        device = torch.device(args.device)
        model = create_student_model(len(vocab), pad_idx=vocab.pad_idx)
        
        inference = ISLInference(model, vocab, device)
    
    # Test inference
    print("\n" + "=" * 50)
    print("INFERENCE DEMO")
    print("=" * 50)
    
    # Generate test sample
    test_landmarks = np.random.randn(60, 138).astype(np.float32) * 0.1
    
    # Greedy decoding
    sentence, time_ms = inference.translate_with_timing(
        test_landmarks,
        use_beam_search=False
    )
    print(f"\nGreedy Decoding:")
    print(f"  Translation: {sentence}")
    print(f"  Time: {time_ms:.2f} ms")
    
    # Beam search decoding
    if args.beam_search:
        sentence, time_ms = inference.translate_with_timing(
            test_landmarks,
            use_beam_search=True
        )
        print(f"\nBeam Search (width={args.beam_width}):")
        print(f"  Translation: {sentence}")
        print(f"  Time: {time_ms:.2f} ms")
    
    print("\nInference demo complete!")


if __name__ == "__main__":
    main()
