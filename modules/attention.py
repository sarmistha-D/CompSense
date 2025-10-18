"""
Multi-Head Self-Attention Module for CompSense Architecture
Based on ECIR.pdf Section 4.3.1

Implements:
- Attention(Q,K,V) = softmax(QK^T/√dk) * V (Eq. 6)
- MultiHead(H) = Concat(head1,...,headh) * WO (Eq. 7)
- Residual connections + Layer normalization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadSelfAttention(nn.Module):
    """
    Multi-Head Self-Attention mechanism as described in ECIR.pdf Section 4.3.1
    
    Implements:
    - Attention(Q,K,V) = softmax(QK^T/√dk) * V (Eq. 6)
    - MultiHead(H) = Concat(head1,...,headh) * WO (Eq. 7)
    """
    
    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        dropout: float = 0.1,
        bias: bool = True
    ):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.scale = math.sqrt(self.d_k)
        
        # Linear projections for Q, K, V
        self.w_q = nn.Linear(d_model, d_model, bias=bias)
        self.w_k = nn.Linear(d_model, d_model, bias=bias)
        self.w_v = nn.Linear(d_model, d_model, bias=bias)
        
        # Output projection
        self.w_o = nn.Linear(d_model, d_model, bias=bias)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize attention weights"""
        for module in [self.w_q, self.w_k, self.w_v, self.w_o]:
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor = None,
        return_attention: bool = False
    ) -> torch.Tensor:
        """
        Forward pass through multi-head attention
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            mask: Optional attention mask of shape (batch_size, seq_len, seq_len)
            return_attention: Whether to return attention weights
            
        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
            Optionally attention weights of shape (batch_size, num_heads, seq_len, seq_len)
        """
        batch_size, seq_len, d_model = x.shape
        
        # Linear projections
        Q = self.w_q(x)  # (batch_size, seq_len, d_model)
        K = self.w_k(x)  # (batch_size, seq_len, d_model)
        V = self.w_v(x)  # (batch_size, seq_len, d_model)
        
        # Reshape for multi-head attention
        Q = Q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        # Shape: (batch_size, num_heads, seq_len, d_k)
        
        # Compute attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale
        # Shape: (batch_size, num_heads, seq_len, seq_len)
        
        # Apply mask if provided
        if mask is not None:
            # Expand mask to match attention shape
            if mask.dim() == 2:
                mask = mask.unsqueeze(1).unsqueeze(1)  # (batch_size, 1, 1, seq_len)
            elif mask.dim() == 3:
                mask = mask.unsqueeze(1)  # (batch_size, 1, seq_len, seq_len)
            
            scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Apply softmax
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        context = torch.matmul(attention_weights, V)
        # Shape: (batch_size, num_heads, seq_len, d_k)
        
        # Concatenate heads
        context = context.transpose(1, 2).contiguous().view(
            batch_size, seq_len, d_model
        )
        # Shape: (batch_size, seq_len, d_model)
        
        # Output projection
        output = self.w_o(context)
        
        if return_attention:
            return output, attention_weights
        else:
            return output


class TransformerBlock(nn.Module):
    """
    Transformer block with multi-head attention and feed-forward network
    Includes residual connections and layer normalization
    """
    
    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        d_ff: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu"
    ):
        super().__init__()
        
        # Multi-head attention
        self.attention = MultiHeadSelfAttention(d_model, num_heads, dropout)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU() if activation == "relu" else nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor = None,
        return_attention: bool = False
    ) -> torch.Tensor:
        """
        Forward pass through transformer block
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            mask: Optional attention mask
            return_attention: Whether to return attention weights
            
        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
            Optionally attention weights
        """
        # Multi-head attention with residual connection
        if return_attention:
            attn_output, attention_weights = self.attention(x, mask, return_attention=True)
        else:
            attn_output = self.attention(x, mask, return_attention=False)
        
        x = self.norm1(x + self.dropout(attn_output))
        
        # Feed-forward network with residual connection
        ffn_output = self.ffn(x)
        x = self.norm2(x + ffn_output)
        
        if return_attention:
            return x, attention_weights
        else:
            return x


class TransformerEncoder(nn.Module):
    """
    Multi-layer transformer encoder
    """
    
    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        d_ff: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu"
    ):
        super().__init__()
        
        self.num_layers = num_layers
        
        # Stack transformer blocks
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout, activation)
            for _ in range(num_layers)
        ])
        
        # Final layer normalization
        self.norm = nn.LayerNorm(d_model)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor = None,
        return_attention: bool = False
    ) -> torch.Tensor:
        """
        Forward pass through transformer encoder
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            mask: Optional attention mask
            return_attention: Whether to return attention weights from all layers
            
        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
            Optionally list of attention weights from each layer
        """
        attention_weights = []
        
        for layer in self.layers:
            if return_attention:
                x, attn_weights = layer(x, mask, return_attention=True)
                attention_weights.append(attn_weights)
            else:
                x = layer(x, mask, return_attention=False)
        
        # Final layer normalization
        x = self.norm(x)
        
        if return_attention:
            return x, attention_weights
        else:
            return x


def create_attention_mask(
    seq_len: int,
    padding_mask: torch.Tensor = None,
    causal: bool = False
) -> torch.Tensor:
    """
    Create attention mask
    
    Args:
        seq_len: Sequence length
        padding_mask: Optional padding mask of shape (batch_size, seq_len)
        causal: Whether to use causal mask
        
    Returns:
        Attention mask of shape (batch_size, seq_len, seq_len)
    """
    batch_size = padding_mask.shape[0] if padding_mask is not None else 1
    
    # Start with all ones
    mask = torch.ones(batch_size, seq_len, seq_len, dtype=torch.bool)
    
    # Apply padding mask if provided
    if padding_mask is not None:
        # Expand padding mask to 2D
        mask = mask & padding_mask.unsqueeze(1) & padding_mask.unsqueeze(2)
    
    # Apply causal mask if requested
    if causal:
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))
        mask = mask & causal_mask.unsqueeze(0)
    
    return mask


# Test the attention module
if __name__ == "__main__":
    # Test parameters
    batch_size = 2
    seq_len = 10
    d_model = 512
    num_heads = 8
    
    # Create test input
    x = torch.randn(batch_size, seq_len, d_model)
    
    # Test multi-head attention
    attention = MultiHeadSelfAttention(d_model, num_heads)
    output = attention(x)
    print(f"Multi-head attention output shape: {output.shape}")
    
    # Test transformer block
    transformer_block = TransformerBlock(d_model, num_heads)
    output = transformer_block(x)
    print(f"Transformer block output shape: {output.shape}")
    
    # Test transformer encoder
    encoder = TransformerEncoder(d_model, num_heads, num_layers=2)
    output = encoder(x)
    print(f"Transformer encoder output shape: {output.shape}")
    
    # Test with attention weights
    output, attention_weights = encoder(x, return_attention=True)
    print(f"Attention weights shape: {attention_weights[0].shape}")
    
    print("✓ Attention modules working correctly!")
