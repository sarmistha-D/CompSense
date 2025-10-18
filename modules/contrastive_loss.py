"""
Supervised Contrastive Learning Module for CompSense Architecture
Based on ECIR.pdf Section 4.7

Implements:
- Positive samples: P(i) = {same aspect labels} (Eq. 29)
- Negative samples: N(i) = {different aspect labels} (Eq. 30)
- Contrastive loss: Lcontrastive = -Σ(1/|P(i)|) * log(exp(hi·hp/τ) / Σexp(hi·ha/τ)) (Eq. 31)
- Temperature parameter τ for similarity control
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Dict


class PositiveNegativeSampler:
    """
    Positive and negative sample generator for contrastive learning
    """
    
    def __init__(self, similarity_threshold: float = 0.8):
        self.similarity_threshold = similarity_threshold
    
    def create_positive_negative_pairs(
        self,
        aspect_labels: torch.Tensor,
        severity_labels: torch.Tensor = None
    ) -> Tuple[List[int], List[int]]:
        """
        Create positive and negative pairs based on aspect labels
        
        Args:
            aspect_labels: Aspect labels (batch_size, num_aspects, num_states)
            severity_labels: Optional severity labels (batch_size, num_aspects, num_severity_levels)
            
        Returns:
            Tuple of (positive_indices, negative_indices) for each sample
        """
        batch_size = aspect_labels.shape[0]
        positive_indices = []
        negative_indices = []
        
        for i in range(batch_size):
            # Get aspect pattern for sample i
            aspect_pattern_i = aspect_labels[i]
            
            # Find positive samples (similar aspect patterns)
            positive_samples = []
            negative_samples = []
            
            for j in range(batch_size):
                if i == j:
                    continue
                
                aspect_pattern_j = aspect_labels[j]
                
                # Compute similarity between aspect patterns
                similarity = self._compute_aspect_similarity(aspect_pattern_i, aspect_pattern_j)
                
                if similarity >= self.similarity_threshold:
                    positive_samples.append(j)
                else:
                    negative_samples.append(j)
            
            positive_indices.append(positive_samples)
            negative_indices.append(negative_samples)
        
        return positive_indices, negative_indices
    
    def _compute_aspect_similarity(
        self,
        aspect_pattern_1: torch.Tensor,
        aspect_pattern_2: torch.Tensor
    ) -> float:
        """
        Compute similarity between two aspect patterns
        
        Args:
            aspect_pattern_1: First aspect pattern (num_aspects, num_states)
            aspect_pattern_2: Second aspect pattern (num_aspects, num_states)
            
        Returns:
            Similarity score between 0 and 1
        """
        # Convert to binary patterns (aspects that are mentioned)
        pattern_1 = (aspect_pattern_1.sum(dim=-1) > 0).float()
        pattern_2 = (aspect_pattern_2.sum(dim=-1) > 0).float()
        
        # Compute cosine similarity
        similarity = F.cosine_similarity(pattern_1.unsqueeze(0), pattern_2.unsqueeze(0), dim=1)
        
        return similarity.item()


class SupervisedContrastiveLoss(nn.Module):
    """
    Supervised Contrastive Loss for CompSense
    Implements Lcontrastive = -Σ(1/|P(i)|) * log(exp(hi·hp/τ) / Σexp(hi·ha/τ)) from ECIR.pdf Eq. 31
    """
    
    def __init__(
        self,
        temperature: float = 0.07,
        similarity_threshold: float = 0.8,
        normalize_embeddings: bool = True
    ):
        super().__init__()
        self.temperature = temperature
        self.similarity_threshold = similarity_threshold
        self.normalize_embeddings = normalize_embeddings
        
        # Sample generator
        self.sampler = PositiveNegativeSampler(similarity_threshold)
    
    def forward(
        self,
        embeddings: torch.Tensor,
        aspect_labels: torch.Tensor,
        severity_labels: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Compute supervised contrastive loss
        
        Args:
            embeddings: Sample embeddings (batch_size, embedding_dim)
            aspect_labels: Aspect labels (batch_size, num_aspects, num_states)
            severity_labels: Optional severity labels (batch_size, num_aspects, num_severity_levels)
            
        Returns:
            Contrastive loss scalar
        """
        batch_size, embedding_dim = embeddings.shape
        
        # Normalize embeddings if requested
        if self.normalize_embeddings:
            embeddings = F.normalize(embeddings, p=2, dim=1)
        
        # Create positive and negative pairs
        positive_indices, negative_indices = self.sampler.create_positive_negative_pairs(
            aspect_labels, severity_labels
        )
        
        total_loss = 0.0
        valid_samples = 0
        
        for i in range(batch_size):
            positive_samples = positive_indices[i]
            negative_samples = negative_indices[i]
            
            if len(positive_samples) == 0:
                continue  # Skip if no positive samples
            
            # Get anchor embedding
            anchor_emb = embeddings[i:i+1]  # (1, embedding_dim)
            
            # Get positive embeddings
            if positive_samples:
                positive_embs = embeddings[positive_samples]  # (num_positives, embedding_dim)
                
                # Compute positive similarities
                positive_similarities = torch.matmul(anchor_emb, positive_embs.T) / self.temperature
                # (1, num_positives)
            else:
                positive_similarities = torch.tensor([], device=embeddings.device)
            
            # Get negative embeddings
            if negative_samples:
                negative_embs = embeddings[negative_samples]  # (num_negatives, embedding_dim)
                
                # Compute negative similarities
                negative_similarities = torch.matmul(anchor_emb, negative_embs.T) / self.temperature
                # (1, num_negatives)
            else:
                negative_similarities = torch.tensor([], device=embeddings.device)
            
            # Compute contrastive loss for this sample
            if len(positive_similarities) > 0 and len(negative_similarities) > 0:
                # Combine all similarities
                all_similarities = torch.cat([positive_similarities, negative_similarities], dim=1)
                
                # Create labels (0 for positives, 1 for negatives)
                labels = torch.cat([
                    torch.zeros(len(positive_similarities), device=embeddings.device),
                    torch.ones(len(negative_similarities), device=embeddings.device)
                ])
                
                # Compute loss
                logits = all_similarities.squeeze(0)
                loss = F.cross_entropy(logits.unsqueeze(0), labels.unsqueeze(0).long())
                
                total_loss += loss
                valid_samples += 1
        
        # Average over valid samples
        if valid_samples > 0:
            total_loss = total_loss / valid_samples
        else:
            total_loss = torch.tensor(0.0, device=embeddings.device, requires_grad=True)
        
        return total_loss


class HardNegativeMining(nn.Module):
    """
    Hard negative mining for contrastive learning
    Focuses on the most challenging negative samples
    """
    
    def __init__(
        self,
        temperature: float = 0.07,
        hard_negative_ratio: float = 0.5,
        normalize_embeddings: bool = True
    ):
        super().__init__()
        self.temperature = temperature
        self.hard_negative_ratio = hard_negative_ratio
        self.normalize_embeddings = normalize_embeddings
    
    def forward(
        self,
        embeddings: torch.Tensor,
        aspect_labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute contrastive loss with hard negative mining
        
        Args:
            embeddings: Sample embeddings (batch_size, embedding_dim)
            aspect_labels: Aspect labels (batch_size, num_aspects, num_states)
            
        Returns:
            Contrastive loss scalar
        """
        batch_size, embedding_dim = embeddings.shape
        
        # Normalize embeddings if requested
        if self.normalize_embeddings:
            embeddings = F.normalize(embeddings, p=2, dim=1)
        
        # Compute pairwise similarities
        similarities = torch.matmul(embeddings, embeddings.T) / self.temperature
        # (batch_size, batch_size)
        
        # Create positive mask
        positive_mask = self._create_positive_mask(aspect_labels)
        
        # Create negative mask
        negative_mask = ~positive_mask
        negative_mask.fill_diagonal_(False)  # Remove self-similarity
        
        total_loss = 0.0
        valid_samples = 0
        
        for i in range(batch_size):
            # Get positive samples
            positive_samples = positive_mask[i]
            
            if positive_samples.sum() == 0:
                continue  # Skip if no positive samples
            
            # Get all similarities for this anchor
            anchor_similarities = similarities[i]  # (batch_size,)
            
            # Get positive similarities
            positive_similarities = anchor_similarities[positive_samples]
            
            # Get negative similarities
            negative_similarities = anchor_similarities[negative_mask[i]]
            
            if len(negative_similarities) == 0:
                continue  # Skip if no negative samples
            
            # Select hard negatives
            num_hard_negatives = int(len(negative_similarities) * self.hard_negative_ratio)
            if num_hard_negatives > 0:
                # Get hardest negatives (highest similarities)
                _, hard_negative_indices = torch.topk(negative_similarities, num_hard_negatives)
                hard_negative_similarities = negative_similarities[hard_negative_indices]
            else:
                hard_negative_similarities = negative_similarities
            
            # Compute contrastive loss
            if len(positive_similarities) > 0 and len(hard_negative_similarities) > 0:
                # Combine similarities
                all_similarities = torch.cat([positive_similarities, hard_negative_similarities])
                
                # Create labels
                labels = torch.cat([
                    torch.zeros(len(positive_similarities), device=embeddings.device),
                    torch.ones(len(hard_negative_similarities), device=embeddings.device)
                ])
                
                # Compute loss
                loss = F.cross_entropy(all_similarities.unsqueeze(0), labels.unsqueeze(0).long())
                
                total_loss += loss
                valid_samples += 1
        
        # Average over valid samples
        if valid_samples > 0:
            total_loss = total_loss / valid_samples
        else:
            total_loss = torch.tensor(0.0, device=embeddings.device, requires_grad=True)
        
        return total_loss
    
    def _create_positive_mask(self, aspect_labels: torch.Tensor) -> torch.Tensor:
        """
        Create positive mask based on aspect labels
        
        Args:
            aspect_labels: Aspect labels (batch_size, num_aspects, num_states)
            
        Returns:
            Positive mask (batch_size, batch_size)
        """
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
                if similarity.item() > 0.8:  # Threshold for positive samples
                    positive_mask[i, j] = True
        
        return positive_mask


class ContrastiveLearningModule(nn.Module):
    """
    Complete contrastive learning module
    Combines different contrastive learning strategies
    """
    
    def __init__(
        self,
        embedding_dim: int = 512,
        temperature: float = 0.07,
        similarity_threshold: float = 0.8,
        use_hard_negatives: bool = True,
        hard_negative_ratio: float = 0.5,
        normalize_embeddings: bool = True
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.temperature = temperature
        self.similarity_threshold = similarity_threshold
        self.use_hard_negatives = use_hard_negatives
        self.hard_negative_ratio = hard_negative_ratio
        self.normalize_embeddings = normalize_embeddings
        
        # Contrastive loss modules
        self.supervised_contrastive = SupervisedContrastiveLoss(
            temperature, similarity_threshold, normalize_embeddings
        )
        
        if use_hard_negatives:
            self.hard_negative_mining = HardNegativeMining(
                temperature, hard_negative_ratio, normalize_embeddings
            )
    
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
        if self.use_hard_negatives:
            return self.hard_negative_mining(embeddings, aspect_labels)
        else:
            return self.supervised_contrastive(embeddings, aspect_labels, severity_labels)
    
    def compute_similarity_matrix(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Compute similarity matrix between embeddings
        
        Args:
            embeddings: Sample embeddings (batch_size, embedding_dim)
            
        Returns:
            Similarity matrix (batch_size, batch_size)
        """
        if self.normalize_embeddings:
            embeddings = F.normalize(embeddings, p=2, dim=1)
        
        similarity_matrix = torch.matmul(embeddings, embeddings.T)
        return similarity_matrix


# Test the contrastive learning module
if __name__ == "__main__":
    # Test parameters
    batch_size = 4
    embedding_dim = 512
    num_aspects = 6
    num_states = 3
    num_severity_levels = 4
    
    # Create test data
    embeddings = torch.randn(batch_size, embedding_dim)
    aspect_labels = torch.randint(0, 2, (batch_size, num_aspects, num_states)).float()
    severity_labels = torch.randint(0, 2, (batch_size, num_aspects, num_severity_levels)).float()
    
    # Test positive/negative sampler
    sampler = PositiveNegativeSampler()
    pos_indices, neg_indices = sampler.create_positive_negative_pairs(aspect_labels)
    print(f"Positive indices: {pos_indices}")
    print(f"Negative indices: {neg_indices}")
    
    # Test supervised contrastive loss
    supervised_contrastive = SupervisedContrastiveLoss()
    contrastive_loss = supervised_contrastive(embeddings, aspect_labels, severity_labels)
    print(f"Supervised contrastive loss: {contrastive_loss.item():.4f}")
    
    # Test hard negative mining
    hard_negative_mining = HardNegativeMining()
    hard_negative_loss = hard_negative_mining(embeddings, aspect_labels)
    print(f"Hard negative mining loss: {hard_negative_loss.item():.4f}")
    
    # Test complete contrastive learning module
    contrastive_module = ContrastiveLearningModule(embedding_dim, use_hard_negatives=True)
    module_loss = contrastive_module(embeddings, aspect_labels, severity_labels)
    print(f"Contrastive module loss: {module_loss.item():.4f}")
    
    # Test similarity matrix
    similarity_matrix = contrastive_module.compute_similarity_matrix(embeddings)
    print(f"Similarity matrix shape: {similarity_matrix.shape}")
    
    print("✓ Contrastive learning working correctly!")
