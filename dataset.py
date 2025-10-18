"""
Extended Dataset for CompSense Architecture
Based on ECIR.pdf Section 3 - Problem Formulation

Supports:
- 3-state aspect classification (0/1/2) for 6 aspects
- Multi-label severity classification (6×4 matrix)
- COMET cache integration
- Special token support
"""

import os
import re
import json
import torch
import numpy as np
import pandas as pd
import tempfile
from pathlib import Path
from torch.utils.data import Dataset, DataLoader, random_split
from tokenizers import Tokenizer
from tokenizers import ByteLevelBPETokenizer


class CompSenseDataset(Dataset):
    """
    Extended dataset for CompSense dual multi-label classification
    
    Supports:
    - 3-state aspect classification: 0=not mentioned, 1=present no complaint, 2=present with complaint
    - Multi-label severity classification: 6 aspects × 4 severity levels
    - COMET cache integration for commonsense knowledge
    """
    
    # Aspect vocabulary (6 aspects from ECIR.pdf)
    ASPECT_VOCAB = [
        "Software", "Hardware", "Design", "Packaging", "Price",
        "Service", "Quality"
    ]
    
    # Severity levels (4 levels from ECIR.pdf)
    SEVERITY_LEVELS = [
        "No Explicit Reproach",    # 0
        "Disapproval",             # 1  
        "Blame",                   # 2
        "Accusation"               # 3
    ]
    
    # Special tokens for commonsense integration
    CS_TOKENS = ["[CS]", "<xReason>", "<xWant>", "<xNeed>", "<RelatedTo>", "<Causes>"]
    BASIC_SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>", "<triple_sep>"]
    
    def __init__(
        self,
        excel_path: str = "GreiveStream.xlsx",
        cs_cache_path: str = "/content/cs_augmented.json",
        tokenizer_path: str = "tokenizer_cs.json",
        block_size: int = 256,
        max_aspects: int = 3  # Maximum 3 aspects can be active (from ECIR.pdf)
    ):
        self.block_size = block_size
        self.max_aspects = max_aspects
        
        # Load tokenizer
        self.tok = Tokenizer.from_file(tokenizer_path)
        
        # Load data
        self.df = pd.read_excel(excel_path)
        
        # Process aspect and severity labels
        self.df["aspects_3state"] = self.df["Aspect"].apply(self._clean_aspect_3state)
        self.df["severity_multilabel"] = self.df["Severity"].apply(self._clean_severity_multilabel)
        
        # Load COMET cache
        if os.path.exists(cs_cache_path):
            with open(cs_cache_path) as f:
                self.cs_cache = json.load(f)
        else:
            print(f"Warning: COMET cache not found at {cs_cache_path}")
            self.cs_cache = {}
        
        # Create mappings
        self.aspect2idx = {a: i for i, a in enumerate(self.ASPECT_VOCAB)}
        self.severity2idx = {s: i for i, s in enumerate(self.SEVERITY_LEVELS)}
        
        # Validate data
        self._validate_data()
    
    def _clean_text(self, x):
        """Clean and normalize text"""
        return re.sub(r"\s+", " ", str(x).lower()).strip()
    
    def _clean_aspect_3state(self, x):
        """
        Convert aspect labels to 3-state format
        Returns list of (aspect, state) tuples
        State: 0=not mentioned, 1=present no complaint, 2=present with complaint
        """
        text = self._clean_text(x)
        aspects = []
        
        # Check each aspect
        for aspect in self.ASPECT_VOCAB:
            aspect_lower = aspect.lower()
            
            # Check if aspect is mentioned
            if aspect_lower in text:
                # Determine if it's a complaint (negative sentiment indicators)
                negative_indicators = [
                    "terrible", "awful", "bad", "horrible", "disappointed",
                    "frustrated", "angry", "upset", "problem", "issue",
                    "broken", "defective", "poor", "worst", "hate"
                ]
                
                # Check for negative sentiment
                has_complaint = any(indicator in text for indicator in negative_indicators)
                
                if has_complaint:
                    aspects.append((aspect, 2))  # Present with complaint
                else:
                    aspects.append((aspect, 1))  # Present but no complaint
            else:
                aspects.append((aspect, 0))  # Not mentioned
        
        return aspects
    
    def _clean_severity_multilabel(self, x):
        """
        Convert severity labels to multi-label format
        Returns 6×4 matrix (6 aspects × 4 severity levels)
        """
        text = self._clean_text(x)
        severity_matrix = np.zeros((len(self.ASPECT_VOCAB), len(self.SEVERITY_LEVELS)))
        
        # Map severity levels
        severity_mapping = {
            "no explicit reproach": 0,
            "disapproval": 1,
            "blame": 2,
            "accusation": 3
        }
        
        # For each aspect, determine severity level
        for i, aspect in enumerate(self.ASPECT_VOCAB):
            aspect_lower = aspect.lower()
            
            if aspect_lower in text:
                # Determine severity level based on text content
                if any(word in text for word in ["accusation", "accuse", "blame", "fault"]):
                    severity_matrix[i, 3] = 1  # Accusation
                elif any(word in text for word in ["blame", "responsible", "caused"]):
                    severity_matrix[i, 2] = 1  # Blame
                elif any(word in text for word in ["disappointed", "unhappy", "dissatisfied"]):
                    severity_matrix[i, 1] = 1  # Disapproval
                else:
                    severity_matrix[i, 0] = 1  # No explicit reproach
        
        return severity_matrix
    
    def _validate_data(self):
        """Validate dataset integrity"""
        print(f"Dataset loaded: {len(self.df)} samples")
        print(f"Aspects: {self.ASPECT_VOCAB}")
        print(f"Severity levels: {self.SEVERITY_LEVELS}")
        
        # Check aspect distribution
        aspect_counts = {}
        for aspects in self.df["aspects_3state"]:
            for aspect, state in aspects:
                if state > 0:  # Only count mentioned aspects
                    aspect_counts[aspect] = aspect_counts.get(aspect, 0) + 1
        
        print(f"Aspect distribution: {aspect_counts}")
        
        # Check severity distribution
        severity_counts = np.zeros(len(self.SEVERITY_LEVELS))
        for severity_matrix in self.df["severity_multilabel"]:
            severity_counts += severity_matrix.sum(axis=0)
        
        print(f"Severity distribution: {dict(zip(self.SEVERITY_LEVELS, severity_counts))}")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        """
        Get item with 3-state aspect and multi-label severity labels
        
        Returns:
            tokens: Token IDs tensor
            aspect_3state: 3-state aspect labels (6×3)
            severity_multilabel: Multi-label severity (6×4)
            overall_severity: Overall severity level (4)
        """
        row = self.df.iloc[idx]
        text = str(row["text"]).strip()
        
        # Get COMET triplets
        cs_dict = self.cs_cache.get(str(idx), {})
        cs_str = " ; ".join([f"<{k}> {v}" for k, v in cs_dict.items()])
        
        # Tokenize complaint and commonsense separately
        comp_ids = self.tok.encode(text).ids
        cs_ids = self.tok.encode(f"[CS] {cs_str} </CS>").ids if cs_str else []
        
        # Truncate if needed (preserve full complaint)
        available = self.block_size - 2 - len(comp_ids)
        if available < len(cs_ids):
            cs_ids = cs_ids[:available]
        
        # Combine tokens
        ids = [1] + comp_ids + cs_ids + [2]  # [BOS] + complaint + commonsense + [EOS]
        ids.extend([0] * (self.block_size - len(ids)))  # Pad
        
        tokens = torch.tensor(ids, dtype=torch.long)
        
        # Create 3-state aspect labels (6×3)
        aspect_3state = torch.zeros(len(self.ASPECT_VOCAB), 3)
        for aspect, state in row["aspects_3state"]:
            aspect_idx = self.aspect2idx[aspect]
            aspect_3state[aspect_idx, state] = 1
        
        # Create multi-label severity labels (6×4)
        severity_multilabel = torch.tensor(row["severity_multilabel"], dtype=torch.float)
        
        # Create overall severity (highest severity across all aspects)
        overall_severity = torch.zeros(len(self.SEVERITY_LEVELS))
        max_severity = severity_multilabel.argmax(dim=1).max().item()
        overall_severity[max_severity] = 1
        
        return tokens, aspect_3state, severity_multilabel, overall_severity
    
    def get_class_weights(self):
        """Calculate class weights for balanced training"""
        # Count aspect states
        aspect_counts = torch.zeros(len(self.ASPECT_VOCAB), 3)
        severity_counts = torch.zeros(len(self.ASPECT_VOCAB), len(self.SEVERITY_LEVELS))
        
        for idx in range(len(self)):
            _, aspect_3state, severity_multilabel, _ = self[idx]
            aspect_counts += aspect_3state
            severity_counts += severity_multilabel
        
        # Calculate weights (inverse frequency)
        aspect_weights = 1.0 / (aspect_counts + 1e-8)
        severity_weights = 1.0 / (severity_counts + 1e-8)
        
        return aspect_weights, severity_weights


def create_dataloaders(
    dataset: CompSenseDataset,
    batch_size: int = 16,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    random_seed: int = 42
):
    """
    Create train/val/test dataloaders
    
    Args:
        dataset: CompSenseDataset instance
        batch_size: Batch size for dataloaders
        train_ratio: Training set ratio
        val_ratio: Validation set ratio  
        test_ratio: Test set ratio
        random_seed: Random seed for reproducibility
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Calculate split sizes
    total_size = len(dataset)
    train_size = int(train_ratio * total_size)
    val_size = int(val_ratio * total_size)
    test_size = total_size - train_size - val_size
    
    # Split dataset
    train_ds, val_ds, test_ds = random_split(
        dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(random_seed)
    )
    
    # Create dataloaders
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    
    print(f"Dataset splits:")
    print(f"  Train: {len(train_ds)} samples")
    print(f"  Val: {len(val_ds)} samples") 
    print(f"  Test: {len(test_ds)} samples")
    
    return train_loader, val_loader, test_loader


# Test the dataset
if __name__ == "__main__":
    # Test dataset creation
    try:
        dataset = CompSenseDataset()
        print(f"✓ Dataset created successfully with {len(dataset)} samples")
        
        # Test single item
        if len(dataset) > 0:
            tokens, aspect_3state, severity_multilabel, overall_severity = dataset[0]
            print(f"✓ Sample item shapes:")
            print(f"  Tokens: {tokens.shape}")
            print(f"  Aspect 3-state: {aspect_3state.shape}")
            print(f"  Severity multi-label: {severity_multilabel.shape}")
            print(f"  Overall severity: {overall_severity.shape}")
        
        # Test dataloaders
        train_loader, val_loader, test_loader = create_dataloaders(dataset)
        print(f"✓ Dataloaders created successfully")
        
    except Exception as e:
        print(f"✗ Error creating dataset: {e}")
        print("Note: This is expected if GreiveStream.xlsx is not available")
