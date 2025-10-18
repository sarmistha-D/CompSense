"""
Comprehensive Loss Function for CompSense Architecture
Based on ECIR.pdf Section 4.10

Implements:
- Primary Losses: L3state, Lmultilabel, Loverall (Eq. 39-41)
- Auxiliary Losses: Lmoe = Lload + Lspec (Eq. 42)
- Total Loss: Ltotal = α*L3state + β*Lmultilabel + γ*Loverall + δ*Lmoe + ε*Lcontrastive (Eq. 43)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PrimaryClassificationLosses(nn.Module):
    """
    Primary classification losses for CompSense
    Implements L3state, Lmultilabel, Loverall from ECIR.pdf Eqs. 39-41
    """
    
    def __init__(
        self,
        num_aspects: int = 6,
        num_states: int = 3,
        num_severity_levels: int = 4,
        class_weights: torch.Tensor = None
    ):
        super().__init__()
        self.num_aspects = num_aspects
        self.num_states = num_states
        self.num_severity_levels = num_severity_levels
        self.class_weights = class_weights
    
    def compute_3state_loss(
        self,
        aspect_logits: torch.Tensor,
        aspect_labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute 3-state aspect loss
        Implements L3state = -(1/K) * ΣΣ Taspect * log(exp(Zaspect)/Σexp(Zaspect)) from ECIR.pdf Eq. 39
        
        Args:
            aspect_logits: Aspect logits (batch_size, num_aspects, num_states)
            aspect_labels: Aspect labels (batch_size, num_aspects, num_states)
            
        Returns:
            3-state loss scalar
        """
        # Compute cross-entropy loss for each aspect
        aspect_losses = []
        
        for i in range(self.num_aspects):
            aspect_logits_i = aspect_logits[:, i, :]  # (batch_size, num_states)
            aspect_labels_i = aspect_labels[:, i, :]   # (batch_size, num_states)
            
            # Cross-entropy loss
            aspect_loss_i = F.cross_entropy(aspect_logits_i, aspect_labels_i, reduction='mean')
            aspect_losses.append(aspect_loss_i)
        
        # Average over all aspects
        total_loss = torch.stack(aspect_losses).mean()
        
        return total_loss
    
    def compute_multilabel_severity_loss(
        self,
        severity_logits: torch.Tensor,
        severity_labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute multi-label severity loss
        Implements Lmultilabel = -(1/K*4) * ΣΣ [T*log(σ(Z)) + (1-T)*log(1-σ(Z))] from ECIR.pdf Eq. 40
        
        Args:
            severity_logits: Severity logits (batch_size, num_aspects, num_severity_levels)
            severity_labels: Severity labels (batch_size, num_aspects, num_severity_levels)
            
        Returns:
            Multi-label severity loss scalar
        """
        # Convert logits to probabilities
        severity_probs = torch.sigmoid(severity_logits)
        
        # Compute binary cross-entropy loss
        severity_loss = F.binary_cross_entropy(severity_probs, severity_labels, reduction='mean')
        
        return severity_loss
    
    def compute_overall_severity_loss(
        self,
        overall_severity_logits: torch.Tensor,
        overall_severity_labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute overall severity loss
        Implements Loverall = -Σ ysev * log(exp(zoverall)/Σexp(zoverall)) from ECIR.pdf Eq. 41
        
        Args:
            overall_severity_logits: Overall severity logits (batch_size, num_severity_levels)
            overall_severity_labels: Overall severity labels (batch_size, num_severity_levels)
            
        Returns:
            Overall severity loss scalar
        """
        # Compute cross-entropy loss
        overall_loss = F.cross_entropy(overall_severity_logits, overall_severity_labels, reduction='mean')
        
        return overall_loss
    
    def forward(
        self,
        aspect_logits: torch.Tensor,
        aspect_labels: torch.Tensor,
        severity_logits: torch.Tensor,
        severity_labels: torch.Tensor,
        overall_severity_logits: torch.Tensor,
        overall_severity_labels: torch.Tensor
    ) -> dict:
        """
        Compute all primary classification losses
        
        Args:
            aspect_logits: Aspect logits (batch_size, num_aspects, num_states)
            aspect_labels: Aspect labels (batch_size, num_aspects, num_states)
            severity_logits: Severity logits (batch_size, num_aspects, num_severity_levels)
            severity_labels: Severity labels (batch_size, num_aspects, num_severity_levels)
            overall_severity_logits: Overall severity logits (batch_size, num_severity_levels)
            overall_severity_labels: Overall severity labels (batch_size, num_severity_levels)
            
        Returns:
            Dictionary containing all primary losses
        """
        # Compute individual losses
        l3state = self.compute_3state_loss(aspect_logits, aspect_labels)
        lmultilabel = self.compute_multilabel_severity_loss(severity_logits, severity_labels)
        loverall = self.compute_overall_severity_loss(overall_severity_logits, overall_severity_labels)
        
        return {
            'l3state': l3state,
            'lmultilabel': lmultilabel,
            'loverall': loverall
        }


class AuxiliaryLosses(nn.Module):
    """
    Auxiliary losses for CompSense
    Implements Lmoe = Lload + Lspec from ECIR.pdf Eq. 42
    """
    
    def __init__(
        self,
        load_balancing_weight: float = 0.1,
        specialization_weight: float = 0.01
    ):
        super().__init__()
        self.load_balancing_weight = load_balancing_weight
        self.specialization_weight = specialization_weight
    
    def compute_load_balancing_loss(
        self,
        gate_logits: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute load balancing loss for MoE
        
        Args:
            gate_logits: Gate logits (batch_size, seq_len, num_experts)
            
        Returns:
            Load balancing loss scalar
        """
        # Compute gate probabilities
        gate_probs = F.softmax(gate_logits, dim=-1)
        
        # Compute expert usage
        expert_usage = gate_probs.mean(dim=(0, 1))  # (num_experts,)
        
        # Load balancing loss: encourage uniform usage
        load_balancing_loss = (expert_usage ** 2).sum()
        
        return load_balancing_loss * self.load_balancing_weight
    
    def compute_specialization_loss(
        self,
        gate_probs: torch.Tensor,
        expert_weights: list = None
    ) -> torch.Tensor:
        """
        Compute specialization loss for MoE
        
        Args:
            gate_probs: Gate probabilities (batch_size, seq_len, num_experts)
            expert_weights: Optional expert weight matrices
            
        Returns:
            Specialization loss scalar
        """
        total_loss = 0.0
        
        # Entropy regularization
        entropy_loss = -(gate_probs * torch.log(gate_probs + 1e-8)).sum(dim=-1).mean()
        total_loss += entropy_loss
        
        # Orthogonality regularization (if expert weights provided)
        if expert_weights is not None and len(expert_weights) > 1:
            orthogonality_loss = 0.0
            for i in range(len(expert_weights)):
                for j in range(i + 1, len(expert_weights)):
                    if expert_weights[i].shape == expert_weights[j].shape:
                        dot_product = torch.sum(expert_weights[i] * expert_weights[j])
                        orthogonality_loss += dot_product ** 2
            
            total_loss += orthogonality_loss
        
        return total_loss * self.specialization_weight
    
    def forward(
        self,
        gate_logits: torch.Tensor = None,
        gate_probs: torch.Tensor = None,
        expert_weights: list = None
    ) -> dict:
        """
        Compute all auxiliary losses
        
        Args:
            gate_logits: Gate logits (batch_size, seq_len, num_experts)
            gate_probs: Gate probabilities (batch_size, seq_len, num_experts)
            expert_weights: Expert weight matrices
            
        Returns:
            Dictionary containing all auxiliary losses
        """
        losses = {}
        
        # Load balancing loss
        if gate_logits is not None:
            losses['load_balancing'] = self.compute_load_balancing_loss(gate_logits)
        
        # Specialization loss
        if gate_probs is not None:
            losses['specialization'] = self.compute_specialization_loss(gate_probs, expert_weights)
        
        return losses


class ContrastiveLoss(nn.Module):
    """
    Contrastive loss for representation learning
    """
    
    def __init__(
        self,
        temperature: float = 0.07,
        similarity_threshold: float = 0.8
    ):
        super().__init__()
        self.temperature = temperature
        self.similarity_threshold = similarity_threshold
    
    def forward(
        self,
        embeddings: torch.Tensor,
        aspect_labels: torch.Tensor,
        severity_labels: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Compute contrastive loss
        
        Args:
            embeddings: Sample embeddings (batch_size, embedding_dim)
            aspect_labels: Aspect labels (batch_size, num_aspects, num_states)
            severity_labels: Optional severity labels (batch_size, num_aspects, num_severity_levels)
            
        Returns:
            Contrastive loss scalar
        """
        # Normalize embeddings
        embeddings = F.normalize(embeddings, p=2, dim=1)
        
        # Compute similarity matrix
        similarity_matrix = torch.matmul(embeddings, embeddings.T) / self.temperature
        
        # Create positive mask based on aspect labels
        positive_mask = self._create_positive_mask(aspect_labels)
        
        # Compute contrastive loss
        contrastive_loss = 0.0
        valid_samples = 0
        
        for i in range(embeddings.shape[0]):
            positive_samples = positive_mask[i]
            
            if positive_samples.sum() == 0:
                continue  # Skip if no positive samples
            
            # Get similarities for this anchor
            anchor_similarities = similarity_matrix[i]
            
            # Get positive similarities
            positive_similarities = anchor_similarities[positive_samples]
            
            # Get negative similarities
            negative_similarities = anchor_similarities[~positive_mask[i]]
            
            if len(negative_similarities) == 0:
                continue  # Skip if no negative samples
            
            # Compute contrastive loss
            all_similarities = torch.cat([positive_similarities, negative_similarities])
            labels = torch.cat([
                torch.zeros(len(positive_similarities), device=embeddings.device),
                torch.ones(len(negative_similarities), device=embeddings.device)
            ])
            
            loss = F.cross_entropy(all_similarities.unsqueeze(0), labels.unsqueeze(0).long())
            contrastive_loss += loss
            valid_samples += 1
        
        # Average over valid samples
        if valid_samples > 0:
            contrastive_loss = contrastive_loss / valid_samples
        else:
            contrastive_loss = torch.tensor(0.0, device=embeddings.device, requires_grad=True)
        
        return contrastive_loss
    
    def _create_positive_mask(self, aspect_labels: torch.Tensor) -> torch.Tensor:
        """Create positive mask based on aspect labels"""
        batch_size = aspect_labels.shape[0]
        positive_mask = torch.zeros(batch_size, batch_size, dtype=torch.bool, device=aspect_labels.device)
        
        for i in range(batch_size):
            for j in range(batch_size):
                if i == j:
                    continue
                
                # Compute aspect similarity
                aspect_1 = aspect_labels[i]
                aspect_2 = aspect_labels[j]
                
                # Convert to binary patterns
                pattern_1 = (aspect_1.sum(dim=-1) > 0).float()
                pattern_2 = (aspect_2.sum(dim=-1) > 0).float()
                
                # Compute similarity
                similarity = F.cosine_similarity(pattern_1.unsqueeze(0), pattern_2.unsqueeze(0), dim=1)
                
                # Mark as positive if similar enough
                if similarity.item() > self.similarity_threshold:
                    positive_mask[i, j] = True
        
        return positive_mask


class ComprehensiveLossFunction(nn.Module):
    """
    Comprehensive loss function for CompSense
    Implements Ltotal = α*L3state + β*Lmultilabel + γ*Loverall + δ*Lmoe + ε*Lcontrastive from ECIR.pdf Eq. 43
    """
    
    def __init__(
        self,
        num_aspects: int = 6,
        num_states: int = 3,
        num_severity_levels: int = 4,
        # Loss weights (hyperparameters)
        alpha: float = 0.6,      # 3-state aspect loss weight
        beta: float = 0.4,       # Multi-label severity loss weight
        gamma: float = 0.3,      # Overall severity loss weight
        delta: float = 0.1,      # MoE auxiliary loss weight
        epsilon: float = 0.05,   # Contrastive loss weight
        # Auxiliary loss weights
        load_balancing_weight: float = 0.1,
        specialization_weight: float = 0.01
    ):
        super().__init__()
        self.num_aspects = num_aspects
        self.num_states = num_states
        self.num_severity_levels = num_severity_levels
        
        # Loss weights
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.epsilon = epsilon
        
        # Initialize loss modules
        self.primary_losses = PrimaryClassificationLosses(num_aspects, num_states, num_severity_levels)
        self.auxiliary_losses = AuxiliaryLosses(load_balancing_weight, specialization_weight)
        self.contrastive_loss = ContrastiveLoss()
    
    def forward(
        self,
        # Primary predictions
        aspect_logits: torch.Tensor,
        aspect_labels: torch.Tensor,
        severity_logits: torch.Tensor,
        severity_labels: torch.Tensor,
        overall_severity_logits: torch.Tensor,
        overall_severity_labels: torch.Tensor,
        # Auxiliary inputs
        gate_logits: torch.Tensor = None,
        gate_probs: torch.Tensor = None,
        expert_weights: list = None,
        # Contrastive inputs
        embeddings: torch.Tensor = None,
        return_individual_losses: bool = False
    ) -> torch.Tensor:
        """
        Compute comprehensive loss
        
        Args:
            aspect_logits: Aspect logits (batch_size, num_aspects, num_states)
            aspect_labels: Aspect labels (batch_size, num_aspects, num_states)
            severity_logits: Severity logits (batch_size, num_aspects, num_severity_levels)
            severity_labels: Severity labels (batch_size, num_aspects, num_severity_levels)
            overall_severity_logits: Overall severity logits (batch_size, num_severity_levels)
            overall_severity_labels: Overall severity labels (batch_size, num_severity_levels)
            gate_logits: Optional gate logits for MoE
            gate_probs: Optional gate probabilities for MoE
            expert_weights: Optional expert weights for MoE
            embeddings: Optional embeddings for contrastive learning
            return_individual_losses: Whether to return individual loss components
            
        Returns:
            Total loss scalar
            Optionally dictionary of individual losses
        """
        # Compute primary losses
        primary_losses = self.primary_losses(
            aspect_logits, aspect_labels,
            severity_logits, severity_labels,
            overall_severity_logits, overall_severity_labels
        )
        
        # Compute auxiliary losses
        auxiliary_losses = self.auxiliary_losses(gate_logits, gate_probs, expert_weights)
        
        # Compute contrastive loss
        contrastive_loss = torch.tensor(0.0, device=aspect_logits.device, requires_grad=True)
        if embeddings is not None:
            contrastive_loss = self.contrastive_loss(embeddings, aspect_labels, severity_labels)
        
        # Compute total loss
        total_loss = (
            self.alpha * primary_losses['l3state'] +
            self.beta * primary_losses['lmultilabel'] +
            self.gamma * primary_losses['loverall'] +
            self.delta * sum(auxiliary_losses.values()) +
            self.epsilon * contrastive_loss
        )
        
        if return_individual_losses:
            individual_losses = {
                'primary': primary_losses,
                'auxiliary': auxiliary_losses,
                'contrastive': contrastive_loss,
                'total': total_loss
            }
            return total_loss, individual_losses
        else:
            return total_loss
    
    def update_loss_weights(
        self,
        alpha: float = None,
        beta: float = None,
        gamma: float = None,
        delta: float = None,
        epsilon: float = None
    ):
        """Update loss weights during training"""
        if alpha is not None:
            self.alpha = alpha
        if beta is not None:
            self.beta = beta
        if gamma is not None:
            self.gamma = gamma
        if delta is not None:
            self.delta = delta
        if epsilon is not None:
            self.epsilon = epsilon


# Test the comprehensive loss function
if __name__ == "__main__":
    # Test parameters
    batch_size = 2
    num_aspects = 6
    num_states = 3
    num_severity_levels = 4
    embedding_dim = 512
    
    # Create test data
    aspect_logits = torch.randn(batch_size, num_aspects, num_states)
    aspect_labels = torch.randint(0, num_states, (batch_size, num_aspects))
    aspect_labels = F.one_hot(aspect_labels, num_states).float()
    
    severity_logits = torch.randn(batch_size, num_aspects, num_severity_levels)
    severity_labels = torch.randint(0, 2, (batch_size, num_aspects, num_severity_levels)).float()
    
    overall_severity_logits = torch.randn(batch_size, num_severity_levels)
    overall_severity_labels = torch.randint(0, num_severity_levels, (batch_size,))
    overall_severity_labels = F.one_hot(overall_severity_labels, num_severity_levels).float()
    
    gate_logits = torch.randn(batch_size, 10, 8)
    gate_probs = F.softmax(gate_logits, dim=-1)
    
    embeddings = torch.randn(batch_size, embedding_dim)
    
    # Test primary losses
    primary_losses = PrimaryClassificationLosses(num_aspects, num_states, num_severity_levels)
    primary_output = primary_losses(
        aspect_logits, aspect_labels,
        severity_logits, severity_labels,
        overall_severity_logits, overall_severity_labels
    )
    print(f"Primary losses: {primary_output}")
    
    # Test auxiliary losses
    auxiliary_losses = AuxiliaryLosses()
    auxiliary_output = auxiliary_losses(gate_logits, gate_probs)
    print(f"Auxiliary losses: {auxiliary_output}")
    
    # Test contrastive loss
    contrastive_loss = ContrastiveLoss()
    contrastive_output = contrastive_loss(embeddings, aspect_labels, severity_labels)
    print(f"Contrastive loss: {contrastive_output.item():.4f}")
    
    # Test comprehensive loss function
    comprehensive_loss = ComprehensiveLossFunction(num_aspects, num_states, num_severity_levels)
    total_loss, individual_losses = comprehensive_loss(
        aspect_logits, aspect_labels,
        severity_logits, severity_labels,
        overall_severity_logits, overall_severity_labels,
        gate_logits, gate_probs, None, embeddings,
        return_individual_losses=True
    )
    print(f"Total loss: {total_loss.item():.4f}")
    print(f"Individual losses: {individual_losses}")
    
    print("✓ Comprehensive loss function working correctly!")
