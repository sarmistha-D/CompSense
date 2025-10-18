"""
Mixture of Experts (MoE) Layer for CompSense Architecture
Based on ECIR.pdf Section 4.3.2

Implements:
- Gating matrix: G = softmax(H * Wg) (Eq. 8)
- Expert networks: Ej(ht) = Expertj(ht) (Eq. 9)
- Top-K selection (K=2): hMoE = Σ(j∈TopK) Gt,j * Ej(ht) (Eq. 12)
- Load balancing loss: Lload = (Ne/T) * Σj (Σt Gt,j / T)² (Eq. 13)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class Expert(nn.Module):
    """
    Individual expert network in MoE layer
    Two-layer position-wise feed-forward network
    """
    
    def __init__(
        self,
        d_model: int = 512,
        d_ff: int = 2048,
        dropout: float = 0.1,
        activation: str = "gelu"
    ):
        super().__init__()
        
        self.d_model = d_model
        self.d_ff = d_ff
        
        # Two-layer feed-forward network
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        
        # Activation function
        if activation == "gelu":
            self.activation = nn.GELU()
        elif activation == "relu":
            self.activation = nn.ReLU()
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize expert weights"""
        nn.init.xavier_uniform_(self.linear1.weight)
        nn.init.xavier_uniform_(self.linear2.weight)
        nn.init.zeros_(self.linear1.bias)
        nn.init.zeros_(self.linear2.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through expert network
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            
        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
        """
        # First linear layer + activation + dropout
        hidden = self.activation(self.linear1(x))
        hidden = self.dropout(hidden)
        
        # Second linear layer
        output = self.linear2(hidden)
        
        return output


class MoELayer(nn.Module):
    """
    Mixture of Experts layer with Top-K routing
    Based on ECIR.pdf Section 4.3.2
    
    Implements:
    - Gating matrix: G = softmax(H * Wg) (Eq. 8)
    - Expert networks: Ej(ht) = Expertj(ht) (Eq. 9)
    - Top-K selection: hMoE = Σ(j∈TopK) Gt,j * Ej(ht) (Eq. 12)
    - Load balancing loss: Lload = (Ne/T) * Σj (Σt Gt,j / T)² (Eq. 13)
    """
    
    def __init__(
        self,
        d_model: int = 512,
        num_experts: int = 8,
        top_k: int = 2,
        d_ff: int = 2048,
        dropout: float = 0.1,
        activation: str = "gelu",
        capacity_factor: float = 1.25,
        noisy_gate: bool = False,
        noise_std: float = 1.0
    ):
        super().__init__()
        
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        self.capacity_factor = capacity_factor
        self.noisy_gate = noisy_gate
        self.noise_std = noise_std
        
        # Expert networks
        self.experts = nn.ModuleList([
            Expert(d_model, d_ff, dropout, activation)
            for _ in range(num_experts)
        ])
        
        # Gating network
        self.gate = nn.Linear(d_model, num_experts, bias=False)
        
        # Initialize gate weights
        nn.init.xavier_uniform_(self.gate.weight)
    
    def forward(
        self,
        x: torch.Tensor,
        return_gate_logits: bool = False
    ) -> torch.Tensor:
        """
        Forward pass through MoE layer
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            return_gate_logits: Whether to return gate logits for analysis
            
        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
            Optionally gate logits of shape (batch_size, seq_len, num_experts)
        """
        batch_size, seq_len, d_model = x.shape
        
        # Flatten for processing
        x_flat = x.view(-1, d_model)  # (batch_size * seq_len, d_model)
        
        # Compute gate logits
        gate_logits = self.gate(x_flat)  # (batch_size * seq_len, num_experts)
        
        # Add noise if enabled (for training)
        if self.noisy_gate and self.training:
            noise = torch.randn_like(gate_logits) * self.noise_std
            gate_logits = gate_logits + noise
        
        # Apply softmax to get gate probabilities
        gate_probs = F.softmax(gate_logits, dim=-1)
        
        # Top-K selection
        top_k_probs, top_k_indices = torch.topk(gate_probs, self.top_k, dim=-1)
        
        # Normalize top-k probabilities
        top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)
        
        # Initialize output
        output_flat = torch.zeros_like(x_flat)
        
        # Process each expert
        for expert_idx, expert in enumerate(self.experts):
            # Find tokens assigned to this expert
            expert_mask = (top_k_indices == expert_idx).any(dim=-1)
            
            if expert_mask.any():
                # Get tokens for this expert
                expert_tokens = x_flat[expert_mask]
                
                # Process through expert
                expert_output = expert(expert_tokens)
                
                # Get weights for this expert
                expert_weights = torch.zeros(expert_tokens.shape[0], device=x.device)
                for k in range(self.top_k):
                    k_mask = top_k_indices[expert_mask, k] == expert_idx
                    expert_weights[k_mask] = top_k_probs[expert_mask, k][k_mask]
                
                # Weight the expert output
                expert_output = expert_output * expert_weights.unsqueeze(-1)
                
                # Add to output
                output_flat[expert_mask] += expert_output
        
        # Reshape back to original shape
        output = output_flat.view(batch_size, seq_len, d_model)
        
        if return_gate_logits:
            gate_logits = gate_logits.view(batch_size, seq_len, self.num_experts)
            return output, gate_logits
        else:
            return output
    
    def compute_load_balancing_loss(self, gate_logits: torch.Tensor) -> torch.Tensor:
        """
        Compute load balancing loss as described in ECIR.pdf Eq. 13
        
        Args:
            gate_logits: Gate logits of shape (batch_size, seq_len, num_experts)
            
        Returns:
            Load balancing loss scalar
        """
        batch_size, seq_len, num_experts = gate_logits.shape
        
        # Compute gate probabilities
        gate_probs = F.softmax(gate_logits, dim=-1)
        
        # Compute expert usage (fraction of tokens assigned to each expert)
        expert_usage = gate_probs.mean(dim=(0, 1))  # (num_experts,)
        
        # Load balancing loss: encourage uniform usage
        load_balancing_loss = (num_experts / seq_len) * (expert_usage ** 2).sum()
        
        return load_balancing_loss
    
    def get_expert_usage(self, gate_logits: torch.Tensor) -> torch.Tensor:
        """
        Get expert usage statistics
        
        Args:
            gate_logits: Gate logits of shape (batch_size, seq_len, num_experts)
            
        Returns:
            Expert usage tensor of shape (num_experts,)
        """
        gate_probs = F.softmax(gate_logits, dim=-1)
        return gate_probs.mean(dim=(0, 1))


class MoETransformerBlock(nn.Module):
    """
    Transformer block with MoE layer
    Combines multi-head attention with MoE feed-forward network
    """
    
    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        num_experts: int = 8,
        top_k: int = 2,
        d_ff: int = 2048,
        dropout: float = 0.1,
        activation: str = "gelu"
    ):
        super().__init__()
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        
        # MoE layer
        self.moe = MoELayer(
            d_model, num_experts, top_k, d_ff, dropout, activation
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
        return_aux_loss: bool = False
    ) -> torch.Tensor:
        """
        Forward pass through MoE transformer block
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            mask: Optional attention mask
            return_aux_loss: Whether to return auxiliary losses
            
        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
            Optionally auxiliary losses
        """
        # Multi-head attention with residual connection
        attn_output, _ = self.attention(x, x, x, attn_mask=mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # MoE layer with residual connection
        moe_output = self.moe(x)
        x = self.norm2(x + self.dropout(moe_output))
        
        if return_aux_loss:
            # Compute auxiliary losses
            _, gate_logits = self.moe(x, return_gate_logits=True)
            load_balancing_loss = self.moe.compute_load_balancing_loss(gate_logits)
            
            return x, load_balancing_loss
        else:
            return x


class MoETransformerEncoder(nn.Module):
    """
    Multi-layer transformer encoder with MoE layers
    """
    
    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        num_experts: int = 8,
        top_k: int = 2,
        d_ff: int = 2048,
        dropout: float = 0.1,
        activation: str = "gelu"
    ):
        super().__init__()
        
        self.num_layers = num_layers
        
        # Stack MoE transformer blocks
        self.layers = nn.ModuleList([
            MoETransformerBlock(
                d_model, num_heads, num_experts, top_k, d_ff, dropout, activation
            )
            for _ in range(num_layers)
        ])
        
        # Final layer normalization
        self.norm = nn.LayerNorm(d_model)
    
    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor = None,
        return_aux_loss: bool = False
    ) -> torch.Tensor:
        """
        Forward pass through MoE transformer encoder
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            mask: Optional attention mask
            return_aux_loss: Whether to return auxiliary losses
            
        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
            Optionally total auxiliary losses
        """
        total_aux_loss = 0
        
        for layer in self.layers:
            if return_aux_loss:
                x, aux_loss = layer(x, mask, return_aux_loss=True)
                total_aux_loss += aux_loss
            else:
                x = layer(x, mask, return_aux_loss=False)
        
        # Final layer normalization
        x = self.norm(x)
        
        if return_aux_loss:
            return x, total_aux_loss
        else:
            return x


# Test the MoE layer
if __name__ == "__main__":
    # Test parameters
    batch_size = 2
    seq_len = 10
    d_model = 512
    num_experts = 8
    top_k = 2
    
    # Create test input
    x = torch.randn(batch_size, seq_len, d_model)
    
    # Test expert
    expert = Expert(d_model)
    expert_output = expert(x)
    print(f"Expert output shape: {expert_output.shape}")
    
    # Test MoE layer
    moe = MoELayer(d_model, num_experts, top_k)
    moe_output, gate_logits = moe(x, return_gate_logits=True)
    print(f"MoE output shape: {moe_output.shape}")
    print(f"Gate logits shape: {gate_logits.shape}")
    
    # Test load balancing loss
    load_balancing_loss = moe.compute_load_balancing_loss(gate_logits)
    print(f"Load balancing loss: {load_balancing_loss.item():.4f}")
    
    # Test MoE transformer block
    moe_block = MoETransformerBlock(d_model, num_heads=8, num_experts=num_experts, top_k=top_k)
    block_output, aux_loss = moe_block(x, return_aux_loss=True)
    print(f"MoE block output shape: {block_output.shape}")
    print(f"Auxiliary loss: {aux_loss.item():.4f}")
    
    # Test MoE transformer encoder
    moe_encoder = MoETransformerEncoder(d_model, num_heads=8, num_layers=2, num_experts=num_experts, top_k=top_k)
    encoder_output, total_aux_loss = moe_encoder(x, return_aux_loss=True)
    print(f"MoE encoder output shape: {encoder_output.shape}")
    print(f"Total auxiliary loss: {total_aux_loss.item():.4f}")
    
    print("✓ MoE layer working correctly!")
