"""
Complete CompSense Model Architecture
Based on ECIR.pdf Algorithm 1 (lines 1130-1169)

Integrates all components:
- Input Processing & Embedding
- COMET-BART Integration
- Transformer Encoder with MoE
- Severity-Aware Gating (SAG)
- Hierarchical Aspect→Severity Prediction
- Supervised Contrastive Learning
- Specialization Regularizers
- Dual Classification Heads
- Comprehensive Loss Function
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, List

# Import all modules
from modules.embedding import create_embedding_layer
from modules.attention import TransformerEncoder
from modules.moe_layer import MoETransformerEncoder
from modules.specialization_regularizers import ExpertSpecializationLoss
from modules.comet_integration import COMETBARTIntegration
from modules.severity_aware_gating import SeverityAwareTransformerBlock
from modules.hierarchical_prediction import CompleteHierarchicalPrediction
from modules.contrastive_loss import ContrastiveLearningModule
from modules.classification_heads import DualClassificationHeads
from modules.losses import ComprehensiveLossFunction


class CompSenseModel(nn.Module):
    """
    Complete CompSense Architecture
    Implements Algorithm 1 from ECIR.pdf
    """
    
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        num_heads: int = 8,
        num_layers: int = 6,
        num_experts: int = 8,
        top_k: int = 2,
        num_aspects: int = 6,
        num_states: int = 3,
        num_severity_levels: int = 4,
        dropout: float = 0.1,
        use_commonsense: bool = True,
        use_sag: bool = True,
        use_hierarchical: bool = True,
        use_contrastive: bool = True,
        use_specialization: bool = True
    ):
        super().__init__()
        
        # Model parameters
        self.d_model = d_model
        self.num_aspects = num_aspects
        self.num_states = num_states
        self.num_severity_levels = num_severity_levels
        self.use_commonsense = use_commonsense
        self.use_sag = use_sag
        self.use_hierarchical = use_hierarchical
        self.use_contrastive = use_contrastive
        self.use_specialization = use_specialization
        
        # 1. Input Processing & Embedding
        self.embedding = create_embedding_layer(
            vocab_size, d_model, use_commonsense=use_commonsense
        )
        
        # 2. COMET-BART Integration
        if use_commonsense:
            self.comet_integration = COMETBARTIntegration(d_model)
        
        # 3. Transformer Encoder with MoE
        if use_sag:
            # Use Severity-Aware Transformer blocks
            self.transformer_layers = nn.ModuleList([
                SeverityAwareTransformerBlock(
                    d_model, num_heads, num_experts, top_k, dropout=dropout
                )
                for _ in range(num_layers)
            ])
        else:
            # Use standard MoE Transformer blocks
            self.transformer_layers = nn.ModuleList([
                MoETransformerEncoder(
                    d_model, num_heads, num_layers=1, num_experts=num_experts, 
                    top_k=top_k, dropout=dropout
                )
                for _ in range(num_layers)
            ])
        
        # 4. Hierarchical Aspect→Severity Prediction
        if use_hierarchical:
            self.hierarchical_prediction = CompleteHierarchicalPrediction(
                d_model, d_model // 4, num_aspects, num_states, num_severity_levels, dropout
            )
        else:
            # Standard classification heads
            self.classification_heads = DualClassificationHeads(
                d_model, num_aspects, num_states, num_severity_levels, dropout=dropout
            )
        
        # 5. Supervised Contrastive Learning
        if use_contrastive:
            self.contrastive_learning = ContrastiveLearningModule(
                d_model, temperature=0.07, similarity_threshold=0.8
            )
        
        # 6. Specialization Regularizers
        if use_specialization:
            self.specialization_loss = ExpertSpecializationLoss()
        
        # 7. Comprehensive Loss Function
        self.loss_function = ComprehensiveLossFunction(
            num_aspects, num_states, num_severity_levels
        )
        
        # Pooling layer for global representation
        self.pooling = nn.AdaptiveAvgPool1d(1)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor = None,
        comet_cache: Dict = None,
        complaint_text: str = None,
        return_aux_losses: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass through CompSense model
        Implements Algorithm 1 from ECIR.pdf
        
        Args:
            input_ids: Input token IDs (batch_size, seq_len)
            attention_mask: Optional attention mask (batch_size, seq_len)
            comet_cache: Optional COMET cache
            complaint_text: Optional complaint text for COMET
            return_aux_losses: Whether to return auxiliary losses
            
        Returns:
            Dictionary containing all outputs and losses
        """
        batch_size, seq_len = input_ids.shape
        device = input_ids.device
        
        # Step 1: Input Processing & Embedding
        # E = Embedding(x) + PE(x) from ECIR.pdf Eq. 5
        embeddings = self.embedding(input_ids)
        
        # Step 2: COMET-BART Integration
        if self.use_commonsense and comet_cache is not None:
            # Enhanced representation with commonsense knowledge
            # henhanced = hpooled + hcomet from ECIR.pdf Eq. 23
            enhanced_embeddings = self.comet_integration(
                embeddings, complaint_text, comet_cache
            )
        else:
            enhanced_embeddings = embeddings
        
        # Step 3: Transformer Encoder with MoE
        transformer_output = enhanced_embeddings
        aux_losses = []
        gate_logits_list = []
        gate_probs_list = []
        
        for layer in self.transformer_layers:
            if self.use_sag:
                # Severity-Aware Transformer block
                if return_aux_losses:
                    transformer_output, gating_info = layer(
                        transformer_output, attention_mask, return_gating_info=True
                    )
                    if 'standard_gating' in gating_info:
                        gate_probs_list.append(gating_info['standard_gating'])
                else:
                    transformer_output = layer(transformer_output, attention_mask)
            else:
                # Standard MoE Transformer block
                if return_aux_losses:
                    transformer_output, aux_loss = layer(
                        transformer_output, attention_mask, return_aux_loss=True
                    )
                    aux_losses.append(aux_loss)
                else:
                    transformer_output = layer(transformer_output, attention_mask)
        
        # Step 4: Global Representation
        # Pool to get global representation
        pooled_representation = transformer_output.mean(dim=1)  # (batch_size, d_model)
        
        # Step 5: Hierarchical Aspect→Severity Prediction
        if self.use_hierarchical:
            # Hierarchical prediction with scheduled sampling
            hierarchical_outputs = self.hierarchical_prediction(
                pooled_representation, return_all_outputs=True
            )
            
            aspect_logits = hierarchical_outputs['aspect_logits']
            severity_logits = hierarchical_outputs['severity_logits']
            overall_severity_logits = hierarchical_outputs['overall_severity_logits']
        else:
            # Standard classification heads
            classification_outputs = self.classification_heads(
                pooled_representation, return_all_outputs=True
            )
            
            aspect_logits = classification_outputs['aspect_logits']
            severity_logits = classification_outputs['severity_logits']
            overall_severity_logits = classification_outputs['overall_severity_logits']
        
        # Step 6: Supervised Contrastive Learning
        contrastive_loss = torch.tensor(0.0, device=device, requires_grad=True)
        if self.use_contrastive:
            contrastive_loss = self.contrastive_learning(
                pooled_representation, aspect_logits, severity_logits
            )
        
        # Step 7: Specialization Regularizers
        specialization_loss = torch.tensor(0.0, device=device, requires_grad=True)
        if self.use_specialization and gate_probs_list:
            # Combine gate probabilities from all layers
            all_gate_probs = torch.stack(gate_probs_list, dim=0).mean(dim=0)
            specialization_loss = self.specialization_loss(all_gate_probs)
        
        # Prepare outputs
        outputs = {
            'aspect_logits': aspect_logits,
            'severity_logits': severity_logits,
            'overall_severity_logits': overall_severity_logits,
            'pooled_representation': pooled_representation,
            'transformer_output': transformer_output
        }
        
        if return_aux_losses:
            outputs.update({
                'aux_losses': aux_losses,
                'contrastive_loss': contrastive_loss,
                'specialization_loss': specialization_loss,
                'gate_probs': gate_probs_list
            })
        
        return outputs
    
    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        labels: Dict[str, torch.Tensor],
        return_individual_losses: bool = False
    ) -> torch.Tensor:
        """
        Compute comprehensive loss
        
        Args:
            outputs: Model outputs
            labels: Ground truth labels
            return_individual_losses: Whether to return individual loss components
            
        Returns:
            Total loss scalar
            Optionally dictionary of individual losses
        """
        # Extract predictions
        aspect_logits = outputs['aspect_logits']
        severity_logits = outputs['severity_logits']
        overall_severity_logits = outputs['overall_severity_logits']
        
        # Extract labels
        aspect_labels = labels['aspect_labels']
        severity_labels = labels['severity_labels']
        overall_severity_labels = labels['overall_severity_labels']
        
        # Auxiliary inputs
        gate_logits = outputs.get('gate_logits')
        gate_probs = outputs.get('gate_probs')
        expert_weights = outputs.get('expert_weights')
        embeddings = outputs.get('pooled_representation')
        
        # Compute comprehensive loss
        if return_individual_losses:
            total_loss, individual_losses = self.loss_function(
                aspect_logits, aspect_labels,
                severity_logits, severity_labels,
                overall_severity_logits, overall_severity_labels,
                gate_logits, gate_probs, expert_weights, embeddings,
                return_individual_losses=True
            )
            return total_loss, individual_losses
        else:
            total_loss = self.loss_function(
                aspect_logits, aspect_labels,
                severity_logits, severity_labels,
                overall_severity_logits, overall_severity_labels,
                gate_logits, gate_probs, expert_weights, embeddings
            )
            return total_loss
    
    def predict(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor = None,
        comet_cache: Dict = None,
        complaint_text: str = None
    ) -> Dict[str, torch.Tensor]:
        """
        Make predictions with the model
        
        Args:
            input_ids: Input token IDs (batch_size, seq_len)
            attention_mask: Optional attention mask (batch_size, seq_len)
            comet_cache: Optional COMET cache
            complaint_text: Optional complaint text for COMET
            
        Returns:
            Dictionary containing predictions with probabilities
        """
        # Forward pass
        outputs = self.forward(
            input_ids, attention_mask, comet_cache, complaint_text, return_aux_losses=False
        )
        
        # Convert logits to probabilities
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
    
    def set_epoch(self, epoch: int):
        """Set current epoch for scheduled sampling"""
        if self.use_hierarchical:
            self.hierarchical_prediction.set_epoch(epoch)
    
    def get_model_info(self) -> Dict[str, any]:
        """Get model information"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'model_dim': self.d_model,
            'num_aspects': self.num_aspects,
            'num_states': self.num_states,
            'num_severity_levels': self.num_severity_levels,
            'use_commonsense': self.use_commonsense,
            'use_sag': self.use_sag,
            'use_hierarchical': self.use_hierarchical,
            'use_contrastive': self.use_contrastive,
            'use_specialization': self.use_specialization
        }


def create_compsense_model(
    vocab_size: int,
    d_model: int = 512,
    num_heads: int = 8,
    num_layers: int = 6,
    num_experts: int = 8,
    top_k: int = 2,
    num_aspects: int = 6,
    num_states: int = 3,
    num_severity_levels: int = 4,
    dropout: float = 0.1,
    use_commonsense: bool = True,
    use_sag: bool = True,
    use_hierarchical: bool = True,
    use_contrastive: bool = True,
    use_specialization: bool = True
) -> CompSenseModel:
    """
    Factory function to create CompSense model
    
    Args:
        vocab_size: Vocabulary size
        d_model: Model dimension (default 512 from ECIR.pdf)
        num_heads: Number of attention heads
        num_layers: Number of transformer layers
        num_experts: Number of MoE experts
        top_k: Top-K selection for MoE
        num_aspects: Number of aspects (default 6)
        num_states: Number of aspect states (default 3)
        num_severity_levels: Number of severity levels (default 4)
        dropout: Dropout rate
        use_commonsense: Whether to use COMET integration
        use_sag: Whether to use Severity-Aware Gating
        use_hierarchical: Whether to use hierarchical prediction
        use_contrastive: Whether to use contrastive learning
        use_specialization: Whether to use specialization regularizers
        
    Returns:
        CompSense model instance
    """
    return CompSenseModel(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        num_experts=num_experts,
        top_k=top_k,
        num_aspects=num_aspects,
        num_states=num_states,
        num_severity_levels=num_severity_levels,
        dropout=dropout,
        use_commonsense=use_commonsense,
        use_sag=use_sag,
        use_hierarchical=use_hierarchical,
        use_contrastive=use_contrastive,
        use_specialization=use_specialization
    )


# Test the CompSense model
if __name__ == "__main__":
    # Test parameters
    batch_size = 2
    seq_len = 10
    vocab_size = 1000
    d_model = 512
    
    # Create test input
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)
    
    # Create test labels
    aspect_labels = torch.randint(0, 3, (batch_size, 6))
    aspect_labels = F.one_hot(aspect_labels, 3).float()
    
    severity_labels = torch.randint(0, 2, (batch_size, 6, 4)).float()
    
    overall_severity_labels = torch.randint(0, 4, (batch_size,))
    overall_severity_labels = F.one_hot(overall_severity_labels, 4).float()
    
    labels = {
        'aspect_labels': aspect_labels,
        'severity_labels': severity_labels,
        'overall_severity_labels': overall_severity_labels
    }
    
    # Test CompSense model
    model = create_compsense_model(
        vocab_size=vocab_size,
        d_model=d_model,
        use_commonsense=True,
        use_sag=True,
        use_hierarchical=True,
        use_contrastive=True,
        use_specialization=True
    )
    
    print(f"Model info: {model.get_model_info()}")
    
    # Test forward pass
    outputs = model(input_ids, attention_mask, return_aux_losses=True)
    print(f"Output keys: {outputs.keys()}")
    print(f"Aspect logits shape: {outputs['aspect_logits'].shape}")
    print(f"Severity logits shape: {outputs['severity_logits'].shape}")
    print(f"Overall severity logits shape: {outputs['overall_severity_logits'].shape}")
    
    # Test loss computation
    total_loss, individual_losses = model.compute_loss(outputs, labels, return_individual_losses=True)
    print(f"Total loss: {total_loss.item():.4f}")
    print(f"Individual losses: {individual_losses}")
    
    # Test predictions
    predictions = model.predict(input_ids, attention_mask)
    print(f"Prediction keys: {predictions.keys()}")
    print(f"Aspect probs shape: {predictions['aspect_probs'].shape}")
    print(f"Severity probs shape: {predictions['severity_probs'].shape}")
    print(f"Overall severity probs shape: {predictions['overall_severity_probs'].shape}")
    
    print("✓ CompSense model working correctly!")
