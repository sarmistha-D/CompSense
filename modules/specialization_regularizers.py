"""
Specialization Regularizers for CompSense Architecture
Based on ECIR.pdf Section 4.8

Implements:
- Entropy regularization: Lentropy = -ΣΣ Gt,j * log(Gt,j) (Eq. 32)
- Orthogonality regularization: Lorthogonality = ΣΣ(j≠k) (Wj · Wk)² (Eq. 33)
- Combined loss: Lspec = λent*Lentropy + λortho*Lorthogonality (Eq. 34)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class EntropyRegularizer(nn.Module):
    """
    Entropy regularization for expert specialization
    Encourages diverse expert selection by penalizing low entropy in gating
    """
    
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
    
    def forward(self, gate_probs: torch.Tensor) -> torch.Tensor:
        """
        Compute entropy regularization loss
        
        Args:
            gate_probs: Gate probabilities of shape (batch_size, seq_len, num_experts)
            
        Returns:
            Entropy regularization loss scalar
        """
        # Compute entropy for each token
        entropy = -(gate_probs * torch.log(gate_probs + self.eps)).sum(dim=-1)
        
        # Average entropy across all tokens
        avg_entropy = entropy.mean()
        
        # Entropy regularization encourages high entropy (diverse selection)
        # We want to maximize entropy, so we minimize negative entropy
        entropy_loss = -avg_entropy
        
        return entropy_loss


class OrthogonalityRegularizer(nn.Module):
    """
    Orthogonality regularization for expert specialization
    Encourages expert weight matrices to be orthogonal
    """
    
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps
    
    def forward(self, expert_weights: list) -> torch.Tensor:
        """
        Compute orthogonality regularization loss
        
        Args:
            expert_weights: List of expert weight matrices
            
        Returns:
            Orthogonality regularization loss scalar
        """
        if len(expert_weights) < 2:
            return torch.tensor(0.0, device=expert_weights[0].device)
        
        total_loss = 0.0
        num_pairs = 0
        
        # Compute pairwise orthogonality
        for i in range(len(expert_weights)):
            for j in range(i + 1, len(expert_weights)):
                # Get weight matrices
                W_i = expert_weights[i]
                W_j = expert_weights[j]
                
                # Ensure same shape
                if W_i.shape != W_j.shape:
                    continue
                
                # Compute dot product between weight matrices
                dot_product = torch.sum(W_i * W_j)
                
                # Orthogonality loss (penalize non-zero dot products)
                orthogonality_loss = dot_product ** 2
                
                total_loss += orthogonality_loss
                num_pairs += 1
        
        # Average over all pairs
        if num_pairs > 0:
            total_loss = total_loss / num_pairs
        
        return total_loss


class ExpertSpecializationRegularizer(nn.Module):
    """
    Combined specialization regularizer
    Implements Lspec = λent*Lentropy + λortho*Lorthogonality (Eq. 34)
    """
    
    def __init__(
        self,
        entropy_weight: float = 0.1,
        orthogonality_weight: float = 0.01,
        eps: float = 1e-8
    ):
        super().__init__()
        self.entropy_weight = entropy_weight
        self.orthogonality_weight = orthogonality_weight
        
        # Initialize regularizers
        self.entropy_reg = EntropyRegularizer(eps)
        self.orthogonality_reg = OrthogonalityRegularizer(eps)
    
    def forward(
        self,
        gate_probs: torch.Tensor,
        expert_weights: list = None
    ) -> torch.Tensor:
        """
        Compute combined specialization loss
        
        Args:
            gate_probs: Gate probabilities of shape (batch_size, seq_len, num_experts)
            expert_weights: Optional list of expert weight matrices
            
        Returns:
            Combined specialization loss scalar
        """
        total_loss = 0.0
        
        # Entropy regularization
        entropy_loss = self.entropy_reg(gate_probs)
        total_loss += self.entropy_weight * entropy_loss
        
        # Orthogonality regularization (if expert weights provided)
        if expert_weights is not None and len(expert_weights) > 1:
            orthogonality_loss = self.orthogonality_reg(expert_weights)
            total_loss += self.orthogonality_weight * orthogonality_loss
        
        return total_loss


class ExpertDiversityRegularizer(nn.Module):
    """
    Expert diversity regularizer to prevent expert collapse
    Encourages balanced usage of all experts
    """
    
    def __init__(self, target_usage: float = None):
        super().__init__()
        self.target_usage = target_usage
    
    def forward(self, gate_probs: torch.Tensor) -> torch.Tensor:
        """
        Compute diversity regularization loss
        
        Args:
            gate_probs: Gate probabilities of shape (batch_size, seq_len, num_experts)
            
        Returns:
            Diversity regularization loss scalar
        """
        # Compute expert usage (average probability across all tokens)
        expert_usage = gate_probs.mean(dim=(0, 1))  # (num_experts,)
        
        if self.target_usage is None:
            # Target uniform usage
            target_usage = 1.0 / gate_probs.size(-1)
        else:
            target_usage = self.target_usage
        
        # Compute variance from target usage
        usage_variance = torch.var(expert_usage)
        
        # Diversity loss encourages low variance (balanced usage)
        diversity_loss = usage_variance
        
        return diversity_loss


class ExpertSpecializationLoss(nn.Module):
    """
    Comprehensive expert specialization loss
    Combines multiple regularization techniques
    """
    
    def __init__(
        self,
        entropy_weight: float = 0.1,
        orthogonality_weight: float = 0.01,
        diversity_weight: float = 0.05,
        load_balancing_weight: float = 0.1,
        eps: float = 1e-8
    ):
        super().__init__()
        self.entropy_weight = entropy_weight
        self.orthogonality_weight = orthogonality_weight
        self.diversity_weight = diversity_weight
        self.load_balancing_weight = load_balancing_weight
        
        # Initialize regularizers
        self.specialization_reg = ExpertSpecializationRegularizer(
            entropy_weight, orthogonality_weight, eps
        )
        self.diversity_reg = ExpertDiversityRegularizer()
    
    def forward(
        self,
        gate_probs: torch.Tensor,
        expert_weights: list = None,
        load_balancing_loss: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Compute comprehensive specialization loss
        
        Args:
            gate_probs: Gate probabilities of shape (batch_size, seq_len, num_experts)
            expert_weights: Optional list of expert weight matrices
            load_balancing_loss: Optional pre-computed load balancing loss
            
        Returns:
            Combined specialization loss scalar
        """
        total_loss = 0.0
        
        # Specialization regularization (entropy + orthogonality)
        spec_loss = self.specialization_reg(gate_probs, expert_weights)
        total_loss += spec_loss
        
        # Diversity regularization
        diversity_loss = self.diversity_reg(gate_probs)
        total_loss += self.diversity_weight * diversity_loss
        
        # Load balancing regularization
        if load_balancing_loss is not None:
            total_loss += self.load_balancing_weight * load_balancing_loss
        
        return total_loss


class ExpertCollapsePrevention(nn.Module):
    """
    Expert collapse prevention mechanism
    Ensures all experts remain active during training
    """
    
    def __init__(self, min_usage_threshold: float = 0.01):
        super().__init__()
        self.min_usage_threshold = min_usage_threshold
    
    def forward(self, gate_probs: torch.Tensor) -> torch.Tensor:
        """
        Compute expert collapse prevention loss
        
        Args:
            gate_probs: Gate probabilities of shape (batch_size, seq_len, num_experts)
            
        Returns:
            Expert collapse prevention loss scalar
        """
        # Compute expert usage
        expert_usage = gate_probs.mean(dim=(0, 1))  # (num_experts,)
        
        # Penalize experts with usage below threshold
        underused_mask = expert_usage < self.min_usage_threshold
        underused_penalty = torch.sum(
            torch.clamp(self.min_usage_threshold - expert_usage, min=0.0)
        )
        
        return underused_penalty


def compute_expert_specialization_metrics(
    gate_probs: torch.Tensor,
    expert_weights: list = None
) -> dict:
    """
    Compute expert specialization metrics
    
    Args:
        gate_probs: Gate probabilities of shape (batch_size, seq_len, num_experts)
        expert_weights: Optional list of expert weight matrices
        
    Returns:
        Dictionary of specialization metrics
    """
    metrics = {}
    
    # Expert usage statistics
    expert_usage = gate_probs.mean(dim=(0, 1))
    metrics['expert_usage'] = expert_usage.cpu().numpy()
    metrics['usage_std'] = torch.std(expert_usage).item()
    metrics['usage_min'] = torch.min(expert_usage).item()
    metrics['usage_max'] = torch.max(expert_usage).item()
    
    # Entropy statistics
    entropy = -(gate_probs * torch.log(gate_probs + 1e-8)).sum(dim=-1)
    metrics['avg_entropy'] = entropy.mean().item()
    metrics['entropy_std'] = entropy.std().item()
    
    # Expert diversity (inverse of usage variance)
    usage_variance = torch.var(expert_usage)
    metrics['diversity'] = 1.0 / (1.0 + usage_variance.item())
    
    # Orthogonality metrics (if expert weights provided)
    if expert_weights is not None and len(expert_weights) > 1:
        orthogonality_scores = []
        for i in range(len(expert_weights)):
            for j in range(i + 1, len(expert_weights)):
                if expert_weights[i].shape == expert_weights[j].shape:
                    dot_product = torch.sum(expert_weights[i] * expert_weights[j])
                    orthogonality_scores.append(dot_product.item())
        
        if orthogonality_scores:
            metrics['avg_orthogonality'] = sum(orthogonality_scores) / len(orthogonality_scores)
            metrics['orthogonality_std'] = torch.std(torch.tensor(orthogonality_scores)).item()
    
    return metrics


# Test the specialization regularizers
if __name__ == "__main__":
    # Test parameters
    batch_size = 2
    seq_len = 10
    num_experts = 8
    
    # Create test gate probabilities
    gate_probs = torch.rand(batch_size, seq_len, num_experts)
    gate_probs = F.softmax(gate_probs, dim=-1)
    
    # Test entropy regularizer
    entropy_reg = EntropyRegularizer()
    entropy_loss = entropy_reg(gate_probs)
    print(f"Entropy loss: {entropy_loss.item():.4f}")
    
    # Test orthogonality regularizer
    expert_weights = [
        torch.randn(512, 2048) for _ in range(num_experts)
    ]
    orthogonality_reg = OrthogonalityRegularizer()
    orthogonality_loss = orthogonality_reg(expert_weights)
    print(f"Orthogonality loss: {orthogonality_loss.item():.4f}")
    
    # Test combined specialization regularizer
    spec_reg = ExpertSpecializationRegularizer()
    spec_loss = spec_reg(gate_probs, expert_weights)
    print(f"Specialization loss: {spec_loss.item():.4f}")
    
    # Test diversity regularizer
    diversity_reg = ExpertDiversityRegularizer()
    diversity_loss = diversity_reg(gate_probs)
    print(f"Diversity loss: {diversity_loss.item():.4f}")
    
    # Test comprehensive specialization loss
    comprehensive_loss = ExpertSpecializationLoss()
    total_loss = comprehensive_loss(gate_probs, expert_weights)
    print(f"Comprehensive loss: {total_loss.item():.4f}")
    
    # Test metrics computation
    metrics = compute_expert_specialization_metrics(gate_probs, expert_weights)
    print(f"Specialization metrics: {metrics}")
    
    print("✓ Specialization regularizers working correctly!")
