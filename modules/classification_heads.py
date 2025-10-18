"""
Dual Classification Heads for CompSense Architecture
Based on ECIR.pdf Section 4.9

Implements:
- 3-State Aspect Classification (6 aspects × 3 states): Zaspect = MLPaspect(henhanced) ∈ R^(K×3) (Eq. 35)
- Multi-Label Severity Classification (6 aspects × 4 levels): Zseverity = MLPseverity(henhanced) ∈ R^(K×4) (Eq. 37)
- Overall Severity Classification: zoverall = MLPoverall(henhanced) ∈ R^4 (Eq. 38)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ThreeStateAspectHead(nn.Module):
    """
    3-State Aspect Classification Head
    Implements Zaspect = MLPaspect(henhanced) ∈ R^(K×3) from ECIR.pdf Eq. 35
    
    States:
    - 0: Not mentioned
    - 1: Present but no complaint (positive/neutral)
    - 2: Present with complaint (negative)
    """
    
    def __init__(
        self,
        d_model: int = 512,
        num_aspects: int = 6,
        num_states: int = 3,
        hidden_dim: int = 256,
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_model = d_model
        self.num_aspects = num_aspects
        self.num_states = num_states
        self.hidden_dim = hidden_dim
        
        # Aspect classification network
        self.aspect_mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_aspects * num_states)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize aspect head weights"""
        for module in self.aspect_mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, enhanced_representation: torch.Tensor) -> torch.Tensor:
        """
        Predict 3-state aspect classifications
        
        Args:
            enhanced_representation: Enhanced representation (batch_size, d_model)
            
        Returns:
            Aspect logits (batch_size, num_aspects, num_states)
        """
        # Get aspect logits
        aspect_logits = self.aspect_mlp(enhanced_representation)
        
        # Reshape to (batch_size, num_aspects, num_states)
        aspect_logits = aspect_logits.view(-1, self.num_aspects, self.num_states)
        
        return aspect_logits
    
    def predict_aspects(self, enhanced_representation: torch.Tensor) -> torch.Tensor:
        """
        Predict aspect states with softmax
        
        Args:
            enhanced_representation: Enhanced representation (batch_size, d_model)
            
        Returns:
            Aspect probabilities (batch_size, num_aspects, num_states)
        """
        aspect_logits = self.forward(enhanced_representation)
        aspect_probs = F.softmax(aspect_logits, dim=-1)
        return aspect_probs


class MultiLabelSeverityHead(nn.Module):
    """
    Multi-Label Severity Classification Head
    Implements Zseverity = MLPseverity(henhanced) ∈ R^(K×4) from ECIR.pdf Eq. 37
    
    Severity Levels:
    - 0: No explicit reproach
    - 1: Disapproval
    - 2: Blame
    - 3: Accusation
    """
    
    def __init__(
        self,
        d_model: int = 512,
        num_aspects: int = 6,
        num_severity_levels: int = 4,
        hidden_dim: int = 256,
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_model = d_model
        self.num_aspects = num_aspects
        self.num_severity_levels = num_severity_levels
        self.hidden_dim = hidden_dim
        
        # Severity classification network
        self.severity_mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_aspects * num_severity_levels)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize severity head weights"""
        for module in self.severity_mlp:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, enhanced_representation: torch.Tensor) -> torch.Tensor:
        """
        Predict multi-label severity classifications
        
        Args:
            enhanced_representation: Enhanced representation (batch_size, d_model)
            
        Returns:
            Severity logits (batch_size, num_aspects, num_severity_levels)
        """
        # Get severity logits
        severity_logits = self.severity_mlp(enhanced_representation)
        
        # Reshape to (batch_size, num_aspects, num_severity_levels)
        severity_logits = severity_logits.view(-1, self.num_aspects, self.num_severity_levels)
        
        return severity_logits
    
    def predict_severity(self, enhanced_representation: torch.Tensor) -> torch.Tensor:
        """
        Predict severity levels with sigmoid
        
        Args:
            enhanced_representation: Enhanced representation (batch_size, d_model)
            
        Returns:
            Severity probabilities (batch_size, num_aspects, num_severity_levels)
        """
        severity_logits = self.forward(enhanced_representation)
        severity_probs = torch.sigmoid(severity_logits)
        return severity_probs


class OverallSeverityHead(nn.Module):
    """
    Overall Severity Classification Head
    Implements zoverall = MLPoverall(henhanced) ∈ R^4 from ECIR.pdf Eq. 38
    """
    
    def __init__(
        self,
        d_model: int = 512,
        num_severity_levels: int = 4,
        hidden_dim: int = 256,
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_model = d_model
        self.num_severity_levels = num_severity_levels
        self.hidden_dim = hidden_dim
        
        # Overall severity network
        self.overall_mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_severity_levels)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize overall severity head weights"""
        for module in self.overall_mlp:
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
        overall_logits = self.overall_mlp(enhanced_representation)
        return overall_logits
    
    def predict_overall_severity(self, enhanced_representation: torch.Tensor) -> torch.Tensor:
        """
        Predict overall severity with softmax
        
        Args:
            enhanced_representation: Enhanced representation (batch_size, d_model)
            
        Returns:
            Overall severity probabilities (batch_size, num_severity_levels)
        """
        overall_logits = self.forward(enhanced_representation)
        overall_probs = F.softmax(overall_logits, dim=-1)
        return overall_probs


class DualClassificationHeads(nn.Module):
    """
    Complete dual classification heads system
    Combines all classification heads for CompSense
    """
    
    def __init__(
        self,
        d_model: int = 512,
        num_aspects: int = 6,
        num_states: int = 3,
        num_severity_levels: int = 4,
        hidden_dim: int = 256,
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_model = d_model
        self.num_aspects = num_aspects
        self.num_states = num_states
        self.num_severity_levels = num_severity_levels
        
        # Classification heads
        self.aspect_head = ThreeStateAspectHead(
            d_model, num_aspects, num_states, hidden_dim, dropout
        )
        
        self.severity_head = MultiLabelSeverityHead(
            d_model, num_aspects, num_severity_levels, hidden_dim, dropout
        )
        
        self.overall_severity_head = OverallSeverityHead(
            d_model, num_severity_levels, hidden_dim, dropout
        )
    
    def forward(
        self,
        enhanced_representation: torch.Tensor,
        return_all_outputs: bool = False
    ) -> torch.Tensor:
        """
        Forward pass through all classification heads
        
        Args:
            enhanced_representation: Enhanced representation (batch_size, d_model)
            return_all_outputs: Whether to return all outputs
            
        Returns:
            Dictionary containing all predictions
        """
        # 3-state aspect classification
        aspect_logits = self.aspect_head(enhanced_representation)
        
        # Multi-label severity classification
        severity_logits = self.severity_head(enhanced_representation)
        
        # Overall severity classification
        overall_severity_logits = self.overall_severity_head(enhanced_representation)
        
        if return_all_outputs:
            return {
                'aspect_logits': aspect_logits,
                'severity_logits': severity_logits,
                'overall_severity_logits': overall_severity_logits
            }
        else:
            return {
                'aspect_logits': aspect_logits,
                'severity_logits': severity_logits,
                'overall_severity_logits': overall_severity_logits
            }
    
    def predict_all(
        self,
        enhanced_representation: torch.Tensor
    ) -> dict:
        """
        Predict all classifications with probabilities
        
        Args:
            enhanced_representation: Enhanced representation (batch_size, d_model)
            
        Returns:
            Dictionary containing all predictions with probabilities
        """
        # Get logits
        outputs = self.forward(enhanced_representation, return_all_outputs=True)
        
        # Convert to probabilities
        aspect_probs = F.softmax(outputs['aspect_logits'], dim=-1)
        severity_probs = torch.sigmoid(outputs['severity_logits'])
        overall_severity_probs = F.softmax(outputs['overall_severity_logits'], dim=-1)
        
        return {
            'aspect_probs': aspect_probs,
            'severity_probs': severity_probs,
            'overall_severity_probs': overall_severity_probs,
            'aspect_logits': outputs['aspect_logits'],
            'severity_logits': outputs['severity_logits'],
            'overall_severity_logits': outputs['overall_severity_logits']
        }


class ClassificationMetrics(nn.Module):
    """
    Classification metrics calculator
    Computes various metrics for evaluation
    """
    
    def __init__(self, num_aspects: int = 6, num_states: int = 3, num_severity_levels: int = 4):
        super().__init__()
        self.num_aspects = num_aspects
        self.num_states = num_states
        self.num_severity_levels = num_severity_levels
    
    def compute_aspect_accuracy(
        self,
        aspect_logits: torch.Tensor,
        aspect_labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute 3-state aspect accuracy
        
        Args:
            aspect_logits: Aspect logits (batch_size, num_aspects, num_states)
            aspect_labels: Aspect labels (batch_size, num_aspects, num_states)
            
        Returns:
            Aspect accuracy scalar
        """
        # Get predicted states
        predicted_states = torch.argmax(aspect_logits, dim=-1)
        true_states = torch.argmax(aspect_labels, dim=-1)
        
        # Compute accuracy
        correct = (predicted_states == true_states).float()
        accuracy = correct.mean()
        
        return accuracy
    
    def compute_severity_accuracy(
        self,
        severity_logits: torch.Tensor,
        severity_labels: torch.Tensor,
        threshold: float = 0.5
    ) -> torch.Tensor:
        """
        Compute multi-label severity accuracy
        
        Args:
            severity_logits: Severity logits (batch_size, num_aspects, num_severity_levels)
            severity_labels: Severity labels (batch_size, num_aspects, num_severity_levels)
            threshold: Threshold for binary classification
            
        Returns:
            Severity accuracy scalar
        """
        # Convert to probabilities
        severity_probs = torch.sigmoid(severity_logits)
        
        # Binary predictions
        predicted_binary = (severity_probs > threshold).float()
        
        # Compute accuracy
        correct = (predicted_binary == severity_labels).float()
        accuracy = correct.mean()
        
        return accuracy
    
    def compute_overall_severity_accuracy(
        self,
        overall_severity_logits: torch.Tensor,
        overall_severity_labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute overall severity accuracy
        
        Args:
            overall_severity_logits: Overall severity logits (batch_size, num_severity_levels)
            overall_severity_labels: Overall severity labels (batch_size, num_severity_levels)
            
        Returns:
            Overall severity accuracy scalar
        """
        # Get predicted severity
        predicted_severity = torch.argmax(overall_severity_logits, dim=-1)
        true_severity = torch.argmax(overall_severity_labels, dim=-1)
        
        # Compute accuracy
        correct = (predicted_severity == true_severity).float()
        accuracy = correct.mean()
        
        return accuracy
    
    def compute_combined_accuracy(
        self,
        aspect_logits: torch.Tensor,
        aspect_labels: torch.Tensor,
        severity_logits: torch.Tensor,
        severity_labels: torch.Tensor,
        overall_severity_logits: torch.Tensor,
        overall_severity_labels: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute combined multi-label accuracy
        
        Args:
            aspect_logits: Aspect logits (batch_size, num_aspects, num_states)
            aspect_labels: Aspect labels (batch_size, num_aspects, num_states)
            severity_logits: Severity logits (batch_size, num_aspects, num_severity_levels)
            severity_labels: Severity labels (batch_size, num_aspects, num_severity_levels)
            overall_severity_logits: Overall severity logits (batch_size, num_severity_levels)
            overall_severity_labels: Overall severity labels (batch_size, num_severity_levels)
            
        Returns:
            Combined accuracy scalar
        """
        # Compute individual accuracies
        aspect_acc = self.compute_aspect_accuracy(aspect_logits, aspect_labels)
        severity_acc = self.compute_severity_accuracy(severity_logits, severity_labels)
        overall_acc = self.compute_overall_severity_accuracy(overall_severity_logits, overall_severity_labels)
        
        # Combined accuracy (average of all tasks)
        combined_acc = (aspect_acc + severity_acc + overall_acc) / 3
        
        return combined_acc


# Test the classification heads
if __name__ == "__main__":
    # Test parameters
    batch_size = 2
    d_model = 512
    num_aspects = 6
    num_states = 3
    num_severity_levels = 4
    
    # Create test input
    enhanced_rep = torch.randn(batch_size, d_model)
    
    # Test 3-state aspect head
    aspect_head = ThreeStateAspectHead(d_model, num_aspects, num_states)
    aspect_logits = aspect_head(enhanced_rep)
    aspect_probs = aspect_head.predict_aspects(enhanced_rep)
    print(f"3-state aspect logits shape: {aspect_logits.shape}")
    print(f"3-state aspect probs shape: {aspect_probs.shape}")
    
    # Test multi-label severity head
    severity_head = MultiLabelSeverityHead(d_model, num_aspects, num_severity_levels)
    severity_logits = severity_head(enhanced_rep)
    severity_probs = severity_head.predict_severity(enhanced_rep)
    print(f"Multi-label severity logits shape: {severity_logits.shape}")
    print(f"Multi-label severity probs shape: {severity_probs.shape}")
    
    # Test overall severity head
    overall_head = OverallSeverityHead(d_model, num_severity_levels)
    overall_logits = overall_head(enhanced_rep)
    overall_probs = overall_head.predict_overall_severity(enhanced_rep)
    print(f"Overall severity logits shape: {overall_logits.shape}")
    print(f"Overall severity probs shape: {overall_probs.shape}")
    
    # Test dual classification heads
    dual_heads = DualClassificationHeads(d_model, num_aspects, num_states, num_severity_levels)
    all_outputs = dual_heads.forward(enhanced_rep, return_all_outputs=True)
    all_predictions = dual_heads.predict_all(enhanced_rep)
    print(f"Dual heads outputs keys: {all_outputs.keys()}")
    print(f"All predictions keys: {all_predictions.keys()}")
    
    # Test classification metrics
    metrics = ClassificationMetrics(num_aspects, num_states, num_severity_levels)
    
    # Create test labels
    aspect_labels = torch.randint(0, num_states, (batch_size, num_aspects))
    aspect_labels = F.one_hot(aspect_labels, num_states).float()
    
    severity_labels = torch.randint(0, 2, (batch_size, num_aspects, num_severity_levels)).float()
    
    overall_severity_labels = torch.randint(0, num_severity_levels, (batch_size,))
    overall_severity_labels = F.one_hot(overall_severity_labels, num_severity_levels).float()
    
    # Compute metrics
    aspect_acc = metrics.compute_aspect_accuracy(aspect_logits, aspect_labels)
    severity_acc = metrics.compute_severity_accuracy(severity_logits, severity_labels)
    overall_acc = metrics.compute_overall_severity_accuracy(overall_logits, overall_severity_labels)
    combined_acc = metrics.compute_combined_accuracy(
        aspect_logits, aspect_labels,
        severity_logits, severity_labels,
        overall_logits, overall_severity_labels
    )
    
    print(f"Aspect accuracy: {aspect_acc.item():.4f}")
    print(f"Severity accuracy: {severity_acc.item():.4f}")
    print(f"Overall accuracy: {overall_acc.item():.4f}")
    print(f"Combined accuracy: {combined_acc.item():.4f}")
    
    print("✓ Classification heads working correctly!")
