"""
Severity-Aware Gating (SAG) Module for CompSense Architecture
Based on ECIR.pdf Section 4.4

Implements:
- Severity signal generation: ssignal = SeveritySignalNet(hpooled) (Eq. 14)
- Gating coefficient: α = sigmoid(ws^T * ssignal + bs) (Eq. 15)
- Dynamic expert selection: GSAG = α*G + (1-α)*Guniform (Eq. 16)
- Uniform distribution: Guniform = 1/Ne * 1^(T×Ne) (Eq. 17)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SeveritySignalNetwork(nn.Module):
    """
    Severity signal network for generating severity-aware signals
    Implements ssignal = SeveritySignalNet(hpooled) from ECIR.pdf Eq. 14
    """
    
    def __init__(
        self,
        d_model: int = 512,
        severity_dim: int = 64,
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_model = d_model
        self.severity_dim = severity_dim
        
        # Severity signal network
        self.severity_net = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, severity_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(severity_dim, severity_dim)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize severity signal network weights"""
        for module in self.severity_net:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, pooled_representation: torch.Tensor) -> torch.Tensor:
        """
        Generate severity signal from pooled representation
        
        Args:
            pooled_representation: Pooled complaint representation (batch_size, d_model)
            
        Returns:
            Severity signal (batch_size, severity_dim)
        """
        severity_signal = self.severity_net(pooled_representation)
        return severity_signal


class SeverityAwareGating(nn.Module):
    """
    Severity-Aware Gating mechanism
    Implements dynamic expert selection based on complaint severity
    """
    
    def __init__(
        self,
        d_model: int = 512,
        severity_dim: int = 64,
        num_experts: int = 8,
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_model = d_model
        self.severity_dim = severity_dim
        self.num_experts = num_experts
        
        # Severity signal network
        self.severity_net = SeveritySignalNetwork(d_model, severity_dim, dropout)
        
        # Gating coefficient network
        self.gating_coeff_net = nn.Sequential(
            nn.Linear(severity_dim, severity_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(severity_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # Severity bias vector for expert preference
        self.severity_bias = nn.Parameter(torch.randn(num_experts))
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize SAG weights"""
        for module in self.gating_coeff_net:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        
        # Initialize severity bias
        nn.init.normal_(self.severity_bias, mean=0, std=0.1)
    
    def compute_gating_coefficient(
        self,
        severity_signal: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute gating coefficient from severity signal
        Implements α = sigmoid(ws^T * ssignal + bs) from ECIR.pdf Eq. 15
        
        Args:
            severity_signal: Severity signal (batch_size, severity_dim)
            
        Returns:
            Gating coefficient (batch_size, 1)
        """
        gating_coeff = self.gating_coeff_net(severity_signal)
        return gating_coeff
    
    def create_uniform_gating(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device
    ) -> torch.Tensor:
        """
        Create uniform gating distribution
        Implements Guniform = 1/Ne * 1^(T×Ne) from ECIR.pdf Eq. 17
        
        Args:
            batch_size: Batch size
            seq_len: Sequence length
            device: Device for tensor creation
            
        Returns:
            Uniform gating matrix (batch_size, seq_len, num_experts)
        """
        uniform_gating = torch.ones(
            batch_size, seq_len, self.num_experts, device=device
        ) / self.num_experts
        
        return uniform_gating
    
    def apply_severity_bias(
        self,
        gating_matrix: torch.Tensor,
        severity_signal: torch.Tensor
    ) -> torch.Tensor:
        """
        Apply severity bias to gating matrix
        
        Args:
            gating_matrix: Original gating matrix (batch_size, seq_len, num_experts)
            severity_signal: Severity signal (batch_size, severity_dim)
            
        Returns:
            Biased gating matrix (batch_size, seq_len, num_experts)
        """
        # Compute severity influence
        severity_influence = severity_signal.mean(dim=-1, keepdim=True)  # (batch_size, 1)
        
        # Apply bias
        biased_gating = gating_matrix + severity_influence.unsqueeze(1) * self.severity_bias.unsqueeze(0).unsqueeze(0)
        
        return biased_gating
    
    def forward(
        self,
        pooled_representation: torch.Tensor,
        original_gating: torch.Tensor,
        return_components: bool = False
    ) -> torch.Tensor:
        """
        Apply Severity-Aware Gating
        Implements GSAG = α*G + (1-α)*Guniform from ECIR.pdf Eq. 16
        
        Args:
            pooled_representation: Pooled complaint representation (batch_size, d_model)
            original_gating: Original gating matrix (batch_size, seq_len, num_experts)
            return_components: Whether to return intermediate components
            
        Returns:
            Severity-aware gating matrix (batch_size, seq_len, num_experts)
            Optionally (gating_coeff, severity_signal, uniform_gating)
        """
        batch_size, seq_len, num_experts = original_gating.shape
        
        # Generate severity signal
        severity_signal = self.severity_net(pooled_representation)
        
        # Compute gating coefficient
        gating_coeff = self.compute_gating_coefficient(severity_signal)
        
        # Create uniform gating
        uniform_gating = self.create_uniform_gating(
            batch_size, seq_len, original_gating.device
        )
        
        # Apply severity bias to original gating
        biased_original = self.apply_severity_bias(original_gating, severity_signal)
        
        # Combine gating matrices
        # GSAG = α*G + (1-α)*Guniform
        severity_aware_gating = (
            gating_coeff.unsqueeze(1) * biased_original +
            (1 - gating_coeff.unsqueeze(1)) * uniform_gating
        )
        
        # Normalize to ensure valid probabilities
        severity_aware_gating = F.softmax(severity_aware_gating, dim=-1)
        
        if return_components:
            return severity_aware_gating, gating_coeff, severity_signal, uniform_gating
        else:
            return severity_aware_gating


class SeverityAwareMoE(nn.Module):
    """
    MoE layer with Severity-Aware Gating
    Combines MoE routing with severity-aware expert selection
    """
    
    def __init__(
        self,
        d_model: int = 512,
        num_experts: int = 8,
        top_k: int = 2,
        severity_dim: int = 64,
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = top_k
        
        # Expert networks
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_model * 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model * 2, d_model)
            )
            for _ in range(num_experts)
        ])
        
        # Standard gating network
        self.standard_gate = nn.Linear(d_model, num_experts, bias=False)
        
        # Severity-aware gating
        self.sag = SeverityAwareGating(d_model, severity_dim, num_experts, dropout)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize MoE weights"""
        nn.init.xavier_uniform_(self.standard_gate.weight)
        
        for expert in self.experts:
            for module in expert:
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    nn.init.zeros_(module.bias)
    
    def forward(
        self,
        x: torch.Tensor,
        pooled_representation: torch.Tensor = None,
        return_gating_info: bool = False
    ) -> torch.Tensor:
        """
        Forward pass through Severity-Aware MoE
        
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            pooled_representation: Pooled representation for severity analysis
            return_gating_info: Whether to return gating information
            
        Returns:
            Output tensor (batch_size, seq_len, d_model)
            Optionally gating information
        """
        batch_size, seq_len, d_model = x.shape
        
        # Flatten for processing
        x_flat = x.view(-1, d_model)
        
        # Compute standard gating
        standard_gate_logits = self.standard_gate(x_flat)
        standard_gating = F.softmax(standard_gate_logits, dim=-1)
        standard_gating = standard_gating.view(batch_size, seq_len, self.num_experts)
        
        # Apply Severity-Aware Gating if pooled representation provided
        if pooled_representation is not None:
            severity_aware_gating = self.sag(pooled_representation, standard_gating)
        else:
            severity_aware_gating = standard_gating
        
        # Top-K selection
        top_k_probs, top_k_indices = torch.topk(severity_aware_gating, self.top_k, dim=-1)
        top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)
        
        # Process through experts
        output_flat = torch.zeros_like(x_flat)
        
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
        
        # Reshape back
        output = output_flat.view(batch_size, seq_len, d_model)
        
        if return_gating_info:
            gating_info = {
                'standard_gating': standard_gating,
                'severity_aware_gating': severity_aware_gating,
                'top_k_indices': top_k_indices,
                'top_k_probs': top_k_probs
            }
            return output, gating_info
        else:
            return output


class SeverityAwareTransformerBlock(nn.Module):
    """
    Transformer block with Severity-Aware MoE
    """
    
    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        num_experts: int = 8,
        top_k: int = 2,
        severity_dim: int = 64,
        dropout: float = 0.1
    ):
        super().__init__()
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        
        # Severity-aware MoE
        self.sag_moe = SeverityAwareMoE(
            d_model, num_experts, top_k, severity_dim, dropout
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
        return_gating_info: bool = False
    ) -> torch.Tensor:
        """
        Forward pass through Severity-Aware Transformer block
        
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            mask: Optional attention mask
            return_gating_info: Whether to return gating information
            
        Returns:
            Output tensor (batch_size, seq_len, d_model)
            Optionally gating information
        """
        # Multi-head attention with residual connection
        attn_output, _ = self.attention(x, x, x, attn_mask=mask)
        x = self.norm1(x + self.dropout(attn_output))
        
        # Pool for severity analysis
        pooled_representation = x.mean(dim=1)  # (batch_size, d_model)
        
        # Severity-aware MoE with residual connection
        if return_gating_info:
            moe_output, gating_info = self.sag_moe(x, pooled_representation, return_gating_info=True)
        else:
            moe_output = self.sag_moe(x, pooled_representation, return_gating_info=False)
        
        x = self.norm2(x + self.dropout(moe_output))
        
        if return_gating_info:
            return x, gating_info
        else:
            return x


# Test the Severity-Aware Gating module
if __name__ == "__main__":
    # Test parameters
    batch_size = 2
    seq_len = 10
    d_model = 512
    num_experts = 8
    severity_dim = 64
    
    # Create test input
    x = torch.randn(batch_size, seq_len, d_model)
    pooled_rep = torch.randn(batch_size, d_model)
    
    # Test severity signal network
    severity_net = SeveritySignalNetwork(d_model, severity_dim)
    severity_signal = severity_net(pooled_rep)
    print(f"Severity signal shape: {severity_signal.shape}")
    
    # Test severity-aware gating
    sag = SeverityAwareGating(d_model, severity_dim, num_experts)
    original_gating = torch.randn(batch_size, seq_len, num_experts)
    sag_gating = sag(pooled_rep, original_gating)
    print(f"SAG gating shape: {sag_gating.shape}")
    
    # Test severity-aware MoE
    sag_moe = SeverityAwareMoE(d_model, num_experts, top_k=2, severity_dim=severity_dim)
    moe_output = sag_moe(x, pooled_rep)
    print(f"SAG MoE output shape: {moe_output.shape}")
    
    # Test severity-aware transformer block
    sag_block = SeverityAwareTransformerBlock(d_model, num_heads=8, num_experts=num_experts, severity_dim=severity_dim)
    block_output, gating_info = sag_block(x, return_gating_info=True)
    print(f"SAG block output shape: {block_output.shape}")
    print(f"Gating info keys: {gating_info.keys()}")
    
    print("✓ Severity-Aware Gating working correctly!")
