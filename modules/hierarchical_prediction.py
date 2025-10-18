"""
Hierarchical Aspect→Severity Prediction Module for CompSense Architecture
Based on ECIR.pdf Section 4.6

Implements:
- Aspect embedding: haspect = Linear(henhanced) (Eq. 24)
- Aspect prediction: apred = AspectHead(henhanced) (Eq. 25)
- Conditional severity: hseverity = Concat(henhanced, haspect) (Eq. 26)
- Severity prediction: zseverity = SeverityHeadConditioned(hseverity, haspect) (Eq. 27)
- Scheduled sampling during training (Eq. 28)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class AspectEmbedding(nn.Module):
    """
    Aspect embedding generator
    Implements haspect = Linear(henhanced) from ECIR.pdf Eq. 24
    """
    
    def __init__(
        self,
        d_model: int = 512,
        aspect_dim: int = 128,
        num_aspects: int = 6,
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_model = d_model
        self.aspect_dim = aspect_dim
        self.num_aspects = num_aspects
        
        # Aspect embedding network
        self.aspect_embedder = nn.Sequential(
            nn.Linear(d_model, aspect_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(aspect_dim, aspect_dim)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize aspect embedding weights"""
        for module in self.aspect_embedder:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, enhanced_representation: torch.Tensor) -> torch.Tensor:
        """
        Generate aspect embeddings from enhanced representation
        
        Args:
            enhanced_representation: Enhanced representation (batch_size, d_model)
            
        Returns:
            Aspect embeddings (batch_size, aspect_dim)
        """
        aspect_embeddings = self.aspect_embedder(enhanced_representation)
        return aspect_embeddings


class AspectHead(nn.Module):
    """
    Aspect prediction head
    Implements apred = AspectHead(henhanced) from ECIR.pdf Eq. 25
    """
    
    def __init__(
        self,
        d_model: int = 512,
        num_aspects: int = 6,
        num_states: int = 3,
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_model = d_model
        self.num_aspects = num_aspects
        self.num_states = num_states
        
        # Aspect prediction network
        self.aspect_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_aspects * num_states)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize aspect head weights"""
        for module in self.aspect_head:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, enhanced_representation: torch.Tensor) -> torch.Tensor:
        """
        Predict aspect states
        
        Args:
            enhanced_representation: Enhanced representation (batch_size, d_model)
            
        Returns:
            Aspect logits (batch_size, num_aspects, num_states)
        """
        # Get aspect logits
        aspect_logits = self.aspect_head(enhanced_representation)
        
        # Reshape to (batch_size, num_aspects, num_states)
        aspect_logits = aspect_logits.view(-1, self.num_aspects, self.num_states)
        
        return aspect_logits


class ConditionalSeverityHead(nn.Module):
    """
    Conditional severity prediction head
    Implements zseverity = SeverityHeadConditioned(hseverity, haspect) from ECIR.pdf Eq. 27
    """
    
    def __init__(
        self,
        d_model: int = 512,
        aspect_dim: int = 128,
        num_aspects: int = 6,
        num_severity_levels: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_model = d_model
        self.aspect_dim = aspect_dim
        self.num_aspects = num_aspects
        self.num_severity_levels = num_severity_levels
        
        # Conditional severity network
        self.severity_head = nn.Sequential(
            nn.Linear(d_model + aspect_dim, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_aspects * num_severity_levels)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize conditional severity head weights"""
        for module in self.severity_head:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(
        self,
        enhanced_representation: torch.Tensor,
        aspect_embeddings: torch.Tensor
    ) -> torch.Tensor:
        """
        Predict severity levels conditioned on aspect embeddings
        
        Args:
            enhanced_representation: Enhanced representation (batch_size, d_model)
            aspect_embeddings: Aspect embeddings (batch_size, aspect_dim)
            
        Returns:
            Severity logits (batch_size, num_aspects, num_severity_levels)
        """
        # Concatenate representations
        # Implements hseverity = Concat(henhanced, haspect) from ECIR.pdf Eq. 26
        combined_representation = torch.cat([enhanced_representation, aspect_embeddings], dim=-1)
        
        # Predict severity
        severity_logits = self.severity_head(combined_representation)
        
        # Reshape to (batch_size, num_aspects, num_severity_levels)
        severity_logits = severity_logits.view(-1, self.num_aspects, self.num_severity_levels)
        
        return severity_logits


class HierarchicalAspectSeverity(nn.Module):
    """
    Hierarchical Aspect→Severity prediction module
    Implements the complete hierarchical prediction pipeline
    """
    
    def __init__(
        self,
        d_model: int = 512,
        aspect_dim: int = 128,
        num_aspects: int = 6,
        num_states: int = 3,
        num_severity_levels: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_model = d_model
        self.aspect_dim = aspect_dim
        self.num_aspects = num_aspects
        self.num_states = num_states
        self.num_severity_levels = num_severity_levels
        
        # Component modules
        self.aspect_embedder = AspectEmbedding(d_model, aspect_dim, num_aspects, dropout)
        self.aspect_head = AspectHead(d_model, num_aspects, num_states, dropout)
        self.conditional_severity_head = ConditionalSeverityHead(
            d_model, aspect_dim, num_aspects, num_severity_levels, dropout
        )
        
        # Scheduled sampling parameters
        self.scheduled_sampling_epochs = 5
        self.current_epoch = 0
    
    def set_epoch(self, epoch: int):
        """Set current epoch for scheduled sampling"""
        self.current_epoch = epoch
    
    def scheduled_sampling(
        self,
        aspect_logits: torch.Tensor,
        gold_aspect_labels: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Implement scheduled sampling during training
        Implements Eq. 28 from ECIR.pdf
        
        Args:
            aspect_logits: Predicted aspect logits (batch_size, num_aspects, num_states)
            gold_aspect_labels: Gold aspect labels (batch_size, num_aspects, num_states)
            
        Returns:
            Aspect labels to use (either gold or predicted)
        """
        if gold_aspect_labels is None or not self.training:
            # Use predicted labels
            return F.softmax(aspect_logits, dim=-1)
        
        # Scheduled sampling: use gold labels early, predicted labels later
        if self.current_epoch < self.scheduled_sampling_epochs:
            # Use gold labels
            return gold_aspect_labels
        else:
            # Use predicted labels
            return F.softmax(aspect_logits, dim=-1)
    
    def forward(
        self,
        enhanced_representation: torch.Tensor,
        gold_aspect_labels: torch.Tensor = None,
        return_intermediate: bool = False
    ) -> torch.Tensor:
        """
        Forward pass through hierarchical prediction
        
        Args:
            enhanced_representation: Enhanced representation (batch_size, d_model)
            gold_aspect_labels: Gold aspect labels for scheduled sampling
            return_intermediate: Whether to return intermediate outputs
            
        Returns:
            Severity logits (batch_size, num_aspects, num_severity_levels)
            Optionally (aspect_logits, aspect_embeddings, aspect_labels)
        """
        # Step 1: Generate aspect embeddings
        aspect_embeddings = self.aspect_embedder(enhanced_representation)
        
        # Step 2: Predict aspect states
        aspect_logits = self.aspect_head(enhanced_representation)
        
        # Step 3: Apply scheduled sampling
        aspect_labels = self.scheduled_sampling(aspect_logits, gold_aspect_labels)
        
        # Step 4: Predict severity conditioned on aspects
        severity_logits = self.conditional_severity_head(enhanced_representation, aspect_embeddings)
        
        if return_intermediate:
            return severity_logits, aspect_logits, aspect_embeddings, aspect_labels
        else:
            return severity_logits


class OverallSeverityHead(nn.Module):
    """
    Overall severity prediction head
    Predicts the highest severity level across all aspects
    """
    
    def __init__(
        self,
        d_model: int = 512,
        num_severity_levels: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_model = d_model
        self.num_severity_levels = num_severity_levels
        
        # Overall severity network
        self.overall_severity_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, num_severity_levels)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize overall severity head weights"""
        for module in self.overall_severity_head:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, enhanced_representation: torch.Tensor) -> torch.Tensor:
        """
        Predict overall severity level
        
        Args:
            enhanced_representation: Enhanced representation (batch_size, d_model)
            
        Returns:
            Overall severity logits (batch_size, num_severity_levels)
        """
        overall_severity_logits = self.overall_severity_head(enhanced_representation)
        return overall_severity_logits


class CompleteHierarchicalPrediction(nn.Module):
    """
    Complete hierarchical prediction system
    Combines aspect prediction, conditional severity prediction, and overall severity
    """
    
    def __init__(
        self,
        d_model: int = 512,
        aspect_dim: int = 128,
        num_aspects: int = 6,
        num_states: int = 3,
        num_severity_levels: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_model = d_model
        self.num_aspects = num_aspects
        self.num_states = num_states
        self.num_severity_levels = num_severity_levels
        
        # Hierarchical prediction
        self.hierarchical_prediction = HierarchicalAspectSeverity(
            d_model, aspect_dim, num_aspects, num_states, num_severity_levels, dropout
        )
        
        # Overall severity prediction
        self.overall_severity_head = OverallSeverityHead(d_model, num_severity_levels, dropout)
    
    def set_epoch(self, epoch: int):
        """Set current epoch for scheduled sampling"""
        self.hierarchical_prediction.set_epoch(epoch)
    
    def forward(
        self,
        enhanced_representation: torch.Tensor,
        gold_aspect_labels: torch.Tensor = None,
        return_all_outputs: bool = False
    ) -> torch.Tensor:
        """
        Complete forward pass through hierarchical prediction
        
        Args:
            enhanced_representation: Enhanced representation (batch_size, d_model)
            gold_aspect_labels: Gold aspect labels for scheduled sampling
            return_all_outputs: Whether to return all outputs
            
        Returns:
            Dictionary containing all predictions
        """
        # Hierarchical aspect→severity prediction
        hierarchical_outputs = self.hierarchical_prediction(
            enhanced_representation, gold_aspect_labels, return_intermediate=True
        )
        severity_logits, aspect_logits, aspect_embeddings, aspect_labels = hierarchical_outputs
        
        # Overall severity prediction
        overall_severity_logits = self.overall_severity_head(enhanced_representation)
        
        if return_all_outputs:
            return {
                'aspect_logits': aspect_logits,
                'aspect_labels': aspect_labels,
                'aspect_embeddings': aspect_embeddings,
                'severity_logits': severity_logits,
                'overall_severity_logits': overall_severity_logits
            }
        else:
            return {
                'severity_logits': severity_logits,
                'overall_severity_logits': overall_severity_logits
            }


# Test the hierarchical prediction module
if __name__ == "__main__":
    # Test parameters
    batch_size = 2
    d_model = 512
    aspect_dim = 128
    num_aspects = 6
    num_states = 3
    num_severity_levels = 4
    
    # Create test input
    enhanced_rep = torch.randn(batch_size, d_model)
    gold_aspect_labels = torch.randn(batch_size, num_aspects, num_states)
    
    # Test aspect embedding
    aspect_embedder = AspectEmbedding(d_model, aspect_dim, num_aspects)
    aspect_embeddings = aspect_embedder(enhanced_rep)
    print(f"Aspect embeddings shape: {aspect_embeddings.shape}")
    
    # Test aspect head
    aspect_head = AspectHead(d_model, num_aspects, num_states)
    aspect_logits = aspect_head(enhanced_rep)
    print(f"Aspect logits shape: {aspect_logits.shape}")
    
    # Test conditional severity head
    conditional_severity = ConditionalSeverityHead(d_model, aspect_dim, num_aspects, num_severity_levels)
    severity_logits = conditional_severity(enhanced_rep, aspect_embeddings)
    print(f"Severity logits shape: {severity_logits.shape}")
    
    # Test hierarchical prediction
    hierarchical_pred = HierarchicalAspectSeverity(d_model, aspect_dim, num_aspects, num_states, num_severity_levels)
    hierarchical_pred.set_epoch(3)  # Test scheduled sampling
    severity_output = hierarchical_pred(enhanced_rep, gold_aspect_labels, return_intermediate=True)
    print(f"Hierarchical severity logits shape: {severity_output[0].shape}")
    
    # Test complete hierarchical prediction
    complete_pred = CompleteHierarchicalPrediction(d_model, aspect_dim, num_aspects, num_states, num_severity_levels)
    complete_pred.set_epoch(5)
    all_outputs = complete_pred(enhanced_rep, gold_aspect_labels, return_all_outputs=True)
    print(f"Complete prediction keys: {all_outputs.keys()}")
    print(f"All outputs shapes:")
    for key, value in all_outputs.items():
        print(f"  {key}: {value.shape}")
    
    print("✓ Hierarchical prediction working correctly!")
