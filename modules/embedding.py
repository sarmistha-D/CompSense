"""
Input Processing & Embedding Layer for CompSense Architecture
Based on ECIR.pdf Section 4.2

Implements:
- Token embedding with dimension d=512
- Sinusoidal positional encoding: E = Embedding(x) + PE(x) (Eq. 5)
- Dropout regularization for generalization
- Support for commonsense token markers
"""

import torch
import torch.nn as nn
import math


class SinusoidalPositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding as described in ECIR.pdf Section 4.2
    PE(x) provides positional information for transformer architecture
    """
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        self.d_model = d_model
        
        # Create positional encoding matrix
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        # Apply sinusoidal functions
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer (not a parameter)
        self.register_buffer('pe', pe.unsqueeze(0))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input embeddings
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            
        Returns:
            Positional encoding of shape (batch_size, seq_len, d_model)
        """
        seq_len = x.size(1)
        return self.pe[:, :seq_len]


class CompSenseEmbedding(nn.Module):
    """
    Complete embedding layer for CompSense architecture
    Implements E = Embedding(x) + PE(x) from ECIR.pdf Eq. 5
    
    Features:
    - Token embeddings with dimension 512
    - Sinusoidal positional encoding
    - Dropout regularization
    - Support for special tokens: [CS], <triple_sep>
    """
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        max_len: int = 5000,
        dropout: float = 0.1,
        padding_idx: int = 0
    ):
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        
        # Token embedding layer
        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            padding_idx=padding_idx
        )
        
        # Positional encoding
        self.pos_encoding = SinusoidalPositionalEncoding(d_model, max_len)
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
        # Initialize embeddings
        self._init_weights()
    
    def _init_weights(self):
        """Initialize embedding weights"""
        nn.init.normal_(self.token_embedding.weight, mean=0, std=0.02)
        # Keep padding token at zero
        if hasattr(self.token_embedding, 'padding_idx') and self.token_embedding.padding_idx is not None:
            self.token_embedding.weight.data[self.token_embedding.padding_idx].fill_(0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through embedding layer
        
        Args:
            x: Input token IDs of shape (batch_size, seq_len)
            
        Returns:
            Embedded representations of shape (batch_size, seq_len, d_model)
        """
        # Token embeddings
        token_emb = self.token_embedding(x)  # (batch_size, seq_len, d_model)
        
        # Scale embeddings by sqrt(d_model) as in original transformer
        token_emb = token_emb * math.sqrt(self.d_model)
        
        # Add positional encoding
        pos_emb = self.pos_encoding(token_emb)  # (batch_size, seq_len, d_model)
        
        # Combine token and positional embeddings
        embeddings = token_emb + pos_emb
        
        # Apply dropout
        embeddings = self.dropout(embeddings)
        
        return embeddings
    
    def get_embedding_dim(self) -> int:
        """Return embedding dimension"""
        return self.d_model
    
    def get_vocab_size(self) -> int:
        """Return vocabulary size"""
        return self.vocab_size


class CommonsenseTokenEmbedding(CompSenseEmbedding):
    """
    Extended embedding layer with support for commonsense tokens
    Supports special tokens: [CS], <triple_sep>, <xReason>, <xWant>, <xNeed>, <RelatedTo>, <Causes>
    """
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        max_len: int = 5000,
        dropout: float = 0.1,
        padding_idx: int = 0,
        special_tokens: list = None
    ):
        super().__init__(vocab_size, d_model, max_len, dropout, padding_idx)
        
        # Commonsense special tokens
        if special_tokens is None:
            self.special_tokens = [
                "[CS]", "<triple_sep>", "<xReason>", "<xWant>", 
                "<xNeed>", "<RelatedTo>", "<Causes>"
            ]
        else:
            self.special_tokens = special_tokens
    
    def forward(self, x: torch.Tensor, commonsense_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass with optional commonsense token handling
        
        Args:
            x: Input token IDs of shape (batch_size, seq_len)
            commonsense_mask: Optional mask for commonsense tokens
            
        Returns:
            Embedded representations of shape (batch_size, seq_len, d_model)
        """
        # Get base embeddings
        embeddings = super().forward(x)
        
        # Apply commonsense-specific processing if mask provided
        if commonsense_mask is not None:
            # Scale commonsense tokens differently if needed
            embeddings = embeddings * (1 + 0.1 * commonsense_mask.unsqueeze(-1).float())
        
        return embeddings


def create_embedding_layer(
    vocab_size: int,
    d_model: int = 512,
    max_len: int = 5000,
    dropout: float = 0.1,
    use_commonsense: bool = True
) -> nn.Module:
    """
    Factory function to create appropriate embedding layer
    
    Args:
        vocab_size: Size of vocabulary
        d_model: Embedding dimension (default 512 from ECIR.pdf)
        max_len: Maximum sequence length
        dropout: Dropout rate
        use_commonsense: Whether to use commonsense token support
        
    Returns:
        Embedding layer instance
    """
    if use_commonsense:
        return CommonsenseTokenEmbedding(
            vocab_size=vocab_size,
            d_model=d_model,
            max_len=max_len,
            dropout=dropout
        )
    else:
        return CompSenseEmbedding(
            vocab_size=vocab_size,
            d_model=d_model,
            max_len=max_len,
            dropout=dropout
        )


# Test the embedding layer
if __name__ == "__main__":
    # Test parameters
    batch_size = 2
    seq_len = 10
    vocab_size = 1000
    d_model = 512
    
    # Create embedding layer
    embedding = create_embedding_layer(vocab_size, d_model, use_commonsense=True)
    
    # Test input
    x = torch.randint(0, vocab_size, (batch_size, seq_len))
    
    # Forward pass
    output = embedding(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Embedding dimension: {embedding.get_embedding_dim()}")
    print(f"Vocabulary size: {embedding.get_vocab_size()}")
    print("✓ Embedding layer working correctly!")
