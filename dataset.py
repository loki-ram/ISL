"""
ISL Translation Dataset and DataLoader utilities.
Handles variable-length sequences with padding, masking, and augmentation.

Author: ISL Translation Project
Date: January 2026
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import numpy as np
import pandas as pd
import json
import os
import hashlib
import platform
from typing import List, Dict, Tuple, Optional, Union
from collections import Counter
import random


class Vocabulary:
    """
    Vocabulary class for tokenizing English sentences.
    Handles special tokens: <pad>, <sos>, <eos>, <unk>
    """
    
    PAD_TOKEN = "<pad>"
    SOS_TOKEN = "<sos>"
    EOS_TOKEN = "<eos>"
    UNK_TOKEN = "<unk>"
    
    def __init__(self, min_freq: int = 1):
        self.min_freq = min_freq
        self.word2idx: Dict[str, int] = {}
        self.idx2word: Dict[int, str] = {}
        self.word_freq: Counter = Counter()
        
        # Initialize with special tokens
        self._init_special_tokens()
    
    def _init_special_tokens(self):
        """Initialize special tokens."""
        special_tokens = [self.PAD_TOKEN, self.SOS_TOKEN, self.EOS_TOKEN, self.UNK_TOKEN]
        for idx, token in enumerate(special_tokens):
            self.word2idx[token] = idx
            self.idx2word[idx] = token
    
    @property
    def pad_idx(self) -> int:
        return self.word2idx[self.PAD_TOKEN]
    
    @property
    def sos_idx(self) -> int:
        return self.word2idx[self.SOS_TOKEN]
    
    @property
    def eos_idx(self) -> int:
        return self.word2idx[self.EOS_TOKEN]
    
    @property
    def unk_idx(self) -> int:
        return self.word2idx[self.UNK_TOKEN]
    
    def __len__(self) -> int:
        return len(self.word2idx)
    
    def build_vocab(self, sentences: List[str]):
        """
        Build vocabulary from list of sentences.
        
        Args:
            sentences: List of English sentences
        """
        # Count word frequencies
        for sentence in sentences:
            tokens = self.tokenize(sentence)
            self.word_freq.update(tokens)
        
        # Add words that meet minimum frequency
        idx = len(self.word2idx)
        for word, freq in self.word_freq.items():
            if freq >= self.min_freq and word not in self.word2idx:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                idx += 1
    
    def tokenize(self, sentence: str) -> List[str]:
        """Simple whitespace tokenization with lowercasing."""
        return sentence.lower().strip().split()
    
    def encode(self, sentence: str, add_special: bool = True) -> List[int]:
        """
        Encode sentence to token indices.
        
        Args:
            sentence: Input sentence
            add_special: Whether to add <sos> and <eos> tokens
        
        Returns:
            List of token indices
        """
        tokens = self.tokenize(sentence)
        indices = [self.word2idx.get(token, self.unk_idx) for token in tokens]
        
        if add_special:
            indices = [self.sos_idx] + indices + [self.eos_idx]
        
        return indices
    
    def decode(self, indices: List[int], remove_special: bool = True) -> str:
        """
        Decode token indices to sentence.
        
        Args:
            indices: List of token indices
            remove_special: Whether to remove special tokens
        
        Returns:
            Decoded sentence
        """
        tokens = []
        for idx in indices:
            token = self.idx2word.get(idx, self.UNK_TOKEN)
            
            if remove_special:
                if token in [self.PAD_TOKEN, self.SOS_TOKEN, self.EOS_TOKEN]:
                    continue
                if token == self.EOS_TOKEN:
                    break
            
            tokens.append(token)
        
        return " ".join(tokens)
    
    def save(self, path: str):
        """Save vocabulary to JSON file."""
        data = {
            "word2idx": self.word2idx,
            "min_freq": self.min_freq
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'Vocabulary':
        """Load vocabulary from JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        
        vocab = cls(min_freq=data.get("min_freq", 1))
        vocab.word2idx = data["word2idx"]
        vocab.idx2word = {int(v): k for k, v in vocab.word2idx.items()}
        
        return vocab


class LandmarkAugmentation:
    """
    Data augmentation for landmark sequences.
    Includes temporal and spatial augmentations.
    """
    
    def __init__(
        self,
        temporal_scale_range: Tuple[float, float] = (0.8, 1.2),
        noise_std: float = 0.01,
        frame_drop_prob: float = 0.1,
        enabled: bool = True
    ):
        self.temporal_scale_range = temporal_scale_range
        self.noise_std = noise_std
        self.frame_drop_prob = frame_drop_prob
        self.enabled = enabled
    
    def __call__(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Apply augmentations to landmark sequence.
        
        Args:
            landmarks: (T, 138) landmark array
        
        Returns:
            Augmented landmarks
        """
        if not self.enabled:
            return landmarks
        
        landmarks = landmarks.copy()
        
        # Temporal scaling (speed variation)
        landmarks = self._temporal_scale(landmarks)
        
        # Gaussian noise on keypoints
        landmarks = self._add_noise(landmarks)
        
        # Random frame dropping
        landmarks = self._drop_frames(landmarks)
        
        return landmarks
    
    def _temporal_scale(self, landmarks: np.ndarray) -> np.ndarray:
        """Apply random temporal scaling (speed variation)."""
        scale = random.uniform(*self.temporal_scale_range)
        T = landmarks.shape[0]
        new_T = int(T * scale)
        
        if new_T == T or new_T < 2:
            return landmarks
        
        # Interpolate to new length
        old_indices = np.linspace(0, T - 1, new_T)
        new_landmarks = np.zeros((new_T, landmarks.shape[1]))
        
        for i in range(landmarks.shape[1]):
            new_landmarks[:, i] = np.interp(
                old_indices,
                np.arange(T),
                landmarks[:, i]
            )
        
        return new_landmarks
    
    def _add_noise(self, landmarks: np.ndarray) -> np.ndarray:
        """Add Gaussian noise to keypoints."""
        noise = np.random.normal(0, self.noise_std, landmarks.shape)
        return landmarks + noise
    
    def _drop_frames(self, landmarks: np.ndarray) -> np.ndarray:
        """Randomly drop frames."""
        T = landmarks.shape[0]
        if T < 10:
            return landmarks
        
        mask = np.random.random(T) > self.frame_drop_prob
        # Ensure at least 50% of frames remain
        if mask.sum() < T * 0.5:
            return landmarks
        
        return landmarks[mask]


class ISLDataset(Dataset):
    """
    Dataset for ISL to English translation.
    
    Expects data in format:
        - landmarks: List of (T, 138) numpy arrays
        - sentences: List of English sentences
    """
    
    def __init__(
        self,
        landmarks: List[np.ndarray],
        sentences: List[str],
        vocab: Vocabulary,
        max_seq_len: int = 90,
        augmentation: Optional[LandmarkAugmentation] = None
    ):
        assert len(landmarks) == len(sentences), "Landmarks and sentences must have same length"
        
        self.landmarks = landmarks
        self.sentences = sentences
        self.vocab = vocab
        self.max_seq_len = max_seq_len
        self.augmentation = augmentation
    
    def __len__(self) -> int:
        return len(self.landmarks)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample.
        
        Returns:
            Dict with:
                - src: (T, 138) landmark tensor
                - src_len: Actual sequence length
                - tgt: (L,) target token indices
                - tgt_len: Actual target length
        """
        landmarks = self.landmarks[idx].copy()
        sentence = self.sentences[idx]
        
        # Apply augmentation
        if self.augmentation is not None:
            landmarks = self.augmentation(landmarks)
        
        # Truncate if too long
        if len(landmarks) > self.max_seq_len:
            landmarks = landmarks[:self.max_seq_len]
        
        src_len = len(landmarks)
        
        # Convert to tensor
        src = torch.FloatTensor(landmarks)
        
        # Encode target sentence
        tgt_indices = self.vocab.encode(sentence, add_special=True)
        tgt = torch.LongTensor(tgt_indices)
        tgt_len = len(tgt_indices)
        
        return {
            "src": src,
            "src_len": src_len,
            "tgt": tgt,
            "tgt_len": tgt_len,
            "sentence": sentence  # Keep original for evaluation
        }


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Collate function for DataLoader.
    Pads sequences to maximum length in batch.
    
    Args:
        batch: List of samples from dataset
    
    Returns:
        Batched and padded tensors
    """
    # Sort by source length (descending) for pack_padded_sequence
    batch = sorted(batch, key=lambda x: x["src_len"], reverse=True)
    
    # Extract components
    srcs = [item["src"] for item in batch]
    src_lens = torch.LongTensor([item["src_len"] for item in batch])
    tgts = [item["tgt"] for item in batch]
    tgt_lens = torch.LongTensor([item["tgt_len"] for item in batch])
    sentences = [item["sentence"] for item in batch]
    
    # Pad sequences
    src_padded = pad_sequence(srcs, batch_first=True, padding_value=0.0)
    tgt_padded = pad_sequence(tgts, batch_first=True, padding_value=0)
    
    return {
        "src": src_padded,
        "src_lens": src_lens,
        "tgt": tgt_padded,
        "tgt_lens": tgt_lens,
        "sentences": sentences
    }


def create_dataloaders(
    train_landmarks: List[np.ndarray],
    train_sentences: List[str],
    val_landmarks: Optional[List[np.ndarray]] = None,
    val_sentences: Optional[List[str]] = None,
    test_landmarks: Optional[List[np.ndarray]] = None,
    test_sentences: Optional[List[str]] = None,
    vocab: Optional[Vocabulary] = None,
    batch_size: int = 8,
    max_seq_len: int = 90,
    augmentation_enabled: bool = True,
    num_workers: int = 0
) -> Tuple[DataLoader, Optional[DataLoader], Optional[DataLoader], Vocabulary]:
    """
    Create DataLoaders for training, validation, and testing.
    
    Args:
        train_landmarks: Training landmark sequences
        train_sentences: Training sentences
        val_landmarks: Validation landmark sequences
        val_sentences: Validation sentences
        test_landmarks: Test landmark sequences
        test_sentences: Test sentences
        vocab: Pre-built vocabulary (if None, builds from training data)
        batch_size: Batch size
        max_seq_len: Maximum sequence length
        augmentation_enabled: Whether to enable augmentation for training
        num_workers: Number of data loading workers
    
    Returns:
        train_loader, val_loader, test_loader, vocabulary
    """
    # Build vocabulary if not provided
    if vocab is None:
        vocab = Vocabulary(min_freq=1)
        vocab.build_vocab(train_sentences)
        print(f"Built vocabulary with {len(vocab)} tokens")
    
    # Create augmentation for training
    train_aug = LandmarkAugmentation(enabled=augmentation_enabled)
    
    # Fix num_workers for Windows (multiprocessing issues)
    if platform.system() == "Windows" and num_workers > 0:
        print("Warning: Setting num_workers=0 on Windows to avoid multiprocessing issues")
        num_workers = 0
    
    # Create training dataset and loader
    train_dataset = ISLDataset(
        train_landmarks, train_sentences, vocab,
        max_seq_len=max_seq_len,
        augmentation=train_aug
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )
    
    # Create validation loader
    val_loader = None
    if val_landmarks is not None and val_sentences is not None:
        val_dataset = ISLDataset(
            val_landmarks, val_sentences, vocab,
            max_seq_len=max_seq_len,
            augmentation=None  # No augmentation for validation
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=num_workers,
            pin_memory=True if torch.cuda.is_available() else False
        )
    
    # Create test loader
    test_loader = None
    if test_landmarks is not None and test_sentences is not None:
        test_dataset = ISLDataset(
            test_landmarks, test_sentences, vocab,
            max_seq_len=max_seq_len,
            augmentation=None  # No augmentation for testing
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=num_workers,
            pin_memory=True if torch.cuda.is_available() else False
        )
    
    return train_loader, val_loader, test_loader, vocab


# =============================================================================
# VIDEO-LEVEL SPLIT UTILITIES
# =============================================================================

def extract_video_id(uid: str) -> str:
    """
    Extract video_id from UID by right-splitting on '-'.
    
    For example:
        '1782bea75c7d-2' -> '1782bea75c7d'
        '_-Db5LNVqTM--0' -> '_-Db5LNVqTM-'
    
    Args:
        uid: Unique identifier in format video_id-segment_number
    
    Returns:
        Video ID portion of the UID
    """
    return uid.rsplit("-", 1)[0]


def create_video_level_splits(
    csv_path: str,
    output_dir: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    random_seed: int = 42
) -> Tuple[str, str, str]:
    """
    Create train/val/test splits at the video level to prevent data leakage.
    
    All segments from the same video are assigned to the same split.
    Saves train.csv, val.csv, and test.csv to output_dir.
    
    Args:
        csv_path: Path to final_cleaned.csv with columns (uid, text)
        output_dir: Directory to save split CSV files
        train_ratio: Ratio of videos for training (default: 0.8)
        val_ratio: Ratio of videos for validation (default: 0.1)
        test_ratio: Ratio of videos for testing (default: 0.1)
        random_seed: Random seed for reproducibility
    
    Returns:
        Tuple of (train_csv_path, val_csv_path, test_csv_path)
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Ratios must sum to 1.0"
    
    # Load data
    df = pd.read_csv(csv_path, dtype={"text": str})
    df["text"] = df["text"].fillna("")
    
    # Extract video_id from uid
    df["video_id"] = df["uid"].apply(extract_video_id)
    
    # Get unique video IDs and shuffle with fixed seed
    unique_video_ids = df["video_id"].unique().tolist()
    random.seed(random_seed)
    random.shuffle(unique_video_ids)
    
    # Calculate split sizes
    n_videos = len(unique_video_ids)
    n_train = int(n_videos * train_ratio)
    n_val = int(n_videos * val_ratio)
    
    # Split video IDs
    train_video_ids = set(unique_video_ids[:n_train])
    val_video_ids = set(unique_video_ids[n_train:n_train + n_val])
    test_video_ids = set(unique_video_ids[n_train + n_val:])
    
    # Create split dataframes
    train_df = df[df["video_id"].isin(train_video_ids)][["uid", "text"]]
    val_df = df[df["video_id"].isin(val_video_ids)][["uid", "text"]]
    test_df = df[df["video_id"].isin(test_video_ids)][["uid", "text"]]
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Save split CSVs
    train_path = os.path.join(output_dir, "train.csv")
    val_path = os.path.join(output_dir, "val.csv")
    test_path = os.path.join(output_dir, "test.csv")
    
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    # Save metadata with CSV hash for validation
    csv_hash = _compute_file_hash(csv_path)
    metadata = {
        "source_csv": csv_path,
        "source_csv_hash": csv_hash,
        "random_seed": random_seed,
        "train_ratio": train_ratio,
        "val_ratio": val_ratio,
        "test_ratio": test_ratio,
        "n_videos": n_videos,
        "n_train_videos": len(train_video_ids),
        "n_val_videos": len(val_video_ids),
        "n_test_videos": len(test_video_ids),
        "n_train_segments": len(train_df),
        "n_val_segments": len(val_df),
        "n_test_segments": len(test_df)
    }
    metadata_path = os.path.join(output_dir, "split_metadata.json")
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Video-level splits created:")
    print(f"  Total videos: {n_videos}")
    print(f"  Train: {len(train_video_ids)} videos, {len(train_df)} segments")
    print(f"  Val:   {len(val_video_ids)} videos, {len(val_df)} segments")
    print(f"  Test:  {len(test_video_ids)} videos, {len(test_df)} segments")
    print(f"  Saved to: {output_dir}")
    
    return train_path, val_path, test_path


def _compute_file_hash(filepath: str) -> str:
    """Compute MD5 hash of a file for validation."""
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def _validate_splits(csv_path: str, output_dir: str) -> bool:
    """Validate that existing splits match the source CSV."""
    metadata_path = os.path.join(output_dir, "split_metadata.json")
    if not os.path.exists(metadata_path):
        return False
    
    try:
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        current_hash = _compute_file_hash(csv_path)
        if metadata.get("source_csv_hash") != current_hash:
            print("Warning: Source CSV has changed since splits were created!")
            print("  Use --rebuild_splits to regenerate splits.")
            return False
        return True
    except Exception as e:
        print(f"Warning: Could not validate splits: {e}")
        return False


def load_split_data(
    csv_path: str,
    npy_dir: str
) -> Tuple[List[np.ndarray], List[str], List[str]]:
    """
    Load landmarks and sentences from a split CSV file.
    
    Args:
        csv_path: Path to CSV file with (uid, text) columns
        npy_dir: Directory containing .npy landmark files
    
    Returns:
        Tuple of (landmarks, sentences, uids)
    """
    df = pd.read_csv(csv_path, dtype={"text": str})
    df["text"] = df["text"].fillna("")
    
    landmarks = []
    sentences = []
    uids = []
    missing_files = []
    corrupted_files = []
    
    for _, row in df.iterrows():
        uid = row["uid"]
        text = row["text"]
        npy_path = os.path.join(npy_dir, f"{uid}.npy")
        
        if not os.path.exists(npy_path):
            missing_files.append(uid)
            continue
            
        try:
            landmark = np.load(npy_path)
            # Validate landmark shape
            if landmark.ndim != 2 or landmark.shape[1] != 138:
                print(f"Warning: Invalid shape {landmark.shape} for {uid}, expected (T, 138)")
                corrupted_files.append(uid)
                continue
            landmarks.append(landmark)
            sentences.append(text)
            uids.append(uid)
        except Exception as e:
            print(f"Warning: Failed to load {npy_path}: {e}")
            corrupted_files.append(uid)
            continue
    
    if missing_files:
        print(f"Warning: {len(missing_files)} .npy files not found")
        if len(missing_files) <= 5:
            for f in missing_files:
                print(f"  - {f}")
    
    if corrupted_files:
        print(f"Warning: {len(corrupted_files)} .npy files corrupted or invalid")
    
    print(f"Loaded {len(landmarks)} samples from {csv_path}")
    
    return landmarks, sentences, uids


def load_data_with_video_splits(
    csv_path: str,
    npy_dir: str,
    output_dir: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    random_seed: int = 42,
    rebuild_splits: bool = False
) -> Tuple[List[np.ndarray], List[str], List[np.ndarray], List[str], 
           List[np.ndarray], List[str], Vocabulary]:
    """
    Load data with video-level splits and build vocabulary from training data only.
    
    This ensures no data leakage between splits by keeping all segments
    from the same video in the same split.
    
    Args:
        csv_path: Path to final_cleaned.csv with (uid, text)
        npy_dir: Directory containing .npy landmark files
        output_dir: Directory to save/load split CSVs
        train_ratio: Ratio for training split (default: 0.8)
        val_ratio: Ratio for validation split (default: 0.1)
        test_ratio: Ratio for test split (default: 0.1)
        random_seed: Random seed for reproducibility
        rebuild_splits: If True, recreate splits even if they exist
    
    Returns:
        train_landmarks, train_sentences,
        val_landmarks, val_sentences,
        test_landmarks, test_sentences,
        vocabulary (built from training data only)
    """
    train_csv = os.path.join(output_dir, "train.csv")
    val_csv = os.path.join(output_dir, "val.csv")
    test_csv = os.path.join(output_dir, "test.csv")
    
    # Check if splits exist and are valid
    splits_exist = all(os.path.exists(p) for p in [train_csv, val_csv, test_csv])
    splits_valid = splits_exist and _validate_splits(csv_path, output_dir)
    
    # Create splits if they don't exist, are invalid, or rebuild is requested
    if rebuild_splits or not splits_exist or not splits_valid:
        if not rebuild_splits and splits_exist and not splits_valid:
            print("Warning: Existing splits are invalid, rebuilding...")
        print("Creating video-level splits...")
        create_video_level_splits(
            csv_path=csv_path,
            output_dir=output_dir,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            random_seed=random_seed
        )
    else:
        print("Loading existing splits from:", output_dir)
    
    # Load data from each split
    print("\nLoading training data...")
    train_landmarks, train_sentences, _ = load_split_data(train_csv, npy_dir)
    
    print("Loading validation data...")
    val_landmarks, val_sentences, _ = load_split_data(val_csv, npy_dir)
    
    print("Loading test data...")
    test_landmarks, test_sentences, _ = load_split_data(test_csv, npy_dir)
    
    # Build vocabulary ONLY from training sentences
    print("\nBuilding vocabulary from training data only...")
    vocab = Vocabulary(min_freq=1)
    vocab.build_vocab(train_sentences)
    print(f"Vocabulary size: {len(vocab)} tokens")
    
    # Count OOV tokens in val/test for reporting
    val_oov = _count_oov_tokens(val_sentences, vocab)
    test_oov = _count_oov_tokens(test_sentences, vocab)
    print(f"OOV tokens - Val: {val_oov}, Test: {test_oov}")
    
    return (train_landmarks, train_sentences,
            val_landmarks, val_sentences,
            test_landmarks, test_sentences,
            vocab)


def _count_oov_tokens(sentences: List[str], vocab: Vocabulary) -> int:
    """Count out-of-vocabulary tokens in sentences."""
    oov_count = 0
    for sentence in sentences:
        tokens = vocab.tokenize(sentence)
        for token in tokens:
            if token not in vocab.word2idx:
                oov_count += 1
    return oov_count


def create_dataloaders_from_csv(
    csv_path: str,
    npy_dir: str,
    output_dir: str,
    batch_size: int = 8,
    max_seq_len: int = 90,
    augmentation_enabled: bool = True,
    num_workers: int = 0,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    random_seed: int = 42,
    rebuild_splits: bool = False
) -> Tuple[DataLoader, DataLoader, DataLoader, Vocabulary]:
    """
    Create DataLoaders from CSV file with video-level splits.
    
    This is the main entry point for loading real data with proper
    leakage-free splits and vocabulary built only from training data.
    
    Args:
        csv_path: Path to final_cleaned.csv with (uid, text)
        npy_dir: Directory containing .npy landmark files
        output_dir: Directory to save/load split CSVs and vocab
        batch_size: Batch size for dataloaders
        max_seq_len: Maximum sequence length for landmarks
        augmentation_enabled: Whether to enable training augmentation
        num_workers: Number of dataloader workers
        train_ratio: Ratio for training split (default: 0.8)
        val_ratio: Ratio for validation split (default: 0.1)
        test_ratio: Ratio for test split (default: 0.1)
        random_seed: Random seed for reproducibility
        rebuild_splits: If True, recreate splits even if they exist
    
    Returns:
        train_loader, val_loader, test_loader, vocabulary
    """
    # Load data with video-level splits
    (train_landmarks, train_sentences,
     val_landmarks, val_sentences,
     test_landmarks, test_sentences,
     vocab) = load_data_with_video_splits(
        csv_path=csv_path,
        npy_dir=npy_dir,
        output_dir=output_dir,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_seed=random_seed,
        rebuild_splits=rebuild_splits
    )
    
    # Save vocabulary to output directory
    vocab_path = os.path.join(output_dir, "vocab.json")
    vocab.save(vocab_path)
    print(f"Vocabulary saved to: {vocab_path}")
    
    # Create dataloaders using existing function
    train_loader, val_loader, test_loader, vocab = create_dataloaders(
        train_landmarks=train_landmarks,
        train_sentences=train_sentences,
        val_landmarks=val_landmarks,
        val_sentences=val_sentences,
        test_landmarks=test_landmarks,
        test_sentences=test_sentences,
        vocab=vocab,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        augmentation_enabled=augmentation_enabled,
        num_workers=num_workers
    )
    
    return train_loader, val_loader, test_loader, vocab


def generate_synthetic_data(
    num_samples: int = 1000,
    vocab_size: int = 35,
    min_frames: int = 30,
    max_frames: int = 90,
    max_sentence_len: int = 10
) -> Tuple[List[np.ndarray], List[str], Vocabulary]:
    """
    Generate synthetic data for testing the pipeline.
    
    Args:
        num_samples: Number of samples to generate
        vocab_size: Size of vocabulary
        min_frames: Minimum frames per sample
        max_frames: Maximum frames per sample
        max_sentence_len: Maximum sentence length
    
    Returns:
        landmarks, sentences, vocabulary
    """
    # Create synthetic vocabulary
    words = [f"word{i}" for i in range(vocab_size - 4)]  # Reserve 4 for special tokens
    
    landmarks = []
    sentences = []
    
    for _ in range(num_samples):
        # Random number of frames
        T = random.randint(min_frames, max_frames)
        
        # Random landmarks (simulating normalized coordinates)
        landmark = np.random.randn(T, 138).astype(np.float32) * 0.1
        landmarks.append(landmark)
        
        # Random sentence
        sent_len = random.randint(2, max_sentence_len)
        sentence = " ".join(random.choices(words, k=sent_len))
        sentences.append(sentence)
    
    # Build vocabulary
    vocab = Vocabulary(min_freq=1)
    vocab.build_vocab(sentences)
    
    return landmarks, sentences, vocab


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Dataset utilities")
    parser.add_argument("--mode", type=str, default="synthetic",
                        choices=["synthetic", "split", "load"],
                        help="Mode: synthetic (test), split (create splits), load (load real data)")
    parser.add_argument("--csv", type=str, default="final_cleaned.csv",
                        help="Path to final_cleaned.csv")
    parser.add_argument("--npy_dir", type=str, default="final_cleaned_npy",
                        help="Directory containing .npy files")
    parser.add_argument("--output_dir", type=str, default="splits",
                        help="Directory for split CSVs and vocab")
    parser.add_argument("--rebuild", action="store_true",
                        help="Rebuild splits even if they exist")
    
    args = parser.parse_args()
    
    if args.mode == "synthetic":
        # Test with synthetic data
        print("Generating synthetic data...")
        landmarks, sentences, vocab = generate_synthetic_data(
            num_samples=100,
            vocab_size=35
        )
        
        print(f"Generated {len(landmarks)} samples")
        print(f"Vocabulary size: {len(vocab)}")
        print(f"Sample sentence: {sentences[0]}")
        print(f"Encoded: {vocab.encode(sentences[0])}")
        print(f"Decoded: {vocab.decode(vocab.encode(sentences[0]))}")
        
        # Split data
        train_landmarks = landmarks[:80]
        train_sentences = sentences[:80]
        val_landmarks = landmarks[80:]
        val_sentences = sentences[80:]
        
        # Create dataloaders
        train_loader, val_loader, _, _ = create_dataloaders(
            train_landmarks, train_sentences,
            val_landmarks, val_sentences,
            vocab=vocab,
            batch_size=8
        )
        
        # Test batch
        batch = next(iter(train_loader))
        print(f"\nBatch shapes:")
        print(f"  src: {batch['src'].shape}")
        print(f"  src_lens: {batch['src_lens']}")
        print(f"  tgt: {batch['tgt'].shape}")
        print(f"  tgt_lens: {batch['tgt_lens']}")
        
        print("\nSynthetic dataset test passed!")
    
    elif args.mode == "split":
        # Create video-level splits
        print("Creating video-level splits...")
        train_path, val_path, test_path = create_video_level_splits(
            csv_path=args.csv,
            output_dir=args.output_dir,
            train_ratio=0.8,
            val_ratio=0.1,
            test_ratio=0.1,
            random_seed=42
        )
        print(f"\nSplit files created:")
        print(f"  Train: {train_path}")
        print(f"  Val:   {val_path}")
        print(f"  Test:  {test_path}")
    
    elif args.mode == "load":
        # Load real data with video-level splits
        print("Loading data with video-level splits...")
        train_loader, val_loader, test_loader, vocab = create_dataloaders_from_csv(
            csv_path=args.csv,
            npy_dir=args.npy_dir,
            output_dir=args.output_dir,
            batch_size=8,
            max_seq_len=90,
            augmentation_enabled=True,
            rebuild_splits=args.rebuild
        )
        
        print(f"\nDataloaders created:")
        print(f"  Train batches: {len(train_loader)}")
        print(f"  Val batches:   {len(val_loader)}")
        print(f"  Test batches:  {len(test_loader)}")
        print(f"  Vocab size:    {len(vocab)}")
        
        # Test batch
        batch = next(iter(train_loader))
        print(f"\nBatch shapes:")
        print(f"  src: {batch['src'].shape}")
        print(f"  src_lens: {batch['src_lens']}")
        print(f"  tgt: {batch['tgt'].shape}")
        print(f"  tgt_lens: {batch['tgt_lens']}")
        
        print("\nReal data loading test passed!")
