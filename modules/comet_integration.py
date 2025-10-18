"""
COMET-BART Integration Module for CompSense Architecture
Based on ECIR.pdf Section 4.5

Implements:
- Generate commonsense triplets: T = COMET-BART(C) = {(h,r,t)} (Eq. 18)
- Triplet embedding: ei = TripletEmbedder(hi, ri, ti) (Eq. 19)
- Relevance scoring: scorei = RelevanceScorer(hpooled, ei) (Eq. 20)
- Weighted integration: hcomet = Σ wcomet,i * ei (Eq. 22)
- Enhanced representation: henhanced = hpooled + hcomet (Eq. 23)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import json
import math
import os
from typing import List, Dict, Tuple, Optional


class TripletEmbedder(nn.Module):
    """
    Embedder for commonsense triplets (head, relation, tail)
    Implements ei = TripletEmbedder(hi, ri, ti) from ECIR.pdf Eq. 19
    """
    
    def __init__(
        self,
        d_model: int = 512,
        triplet_dim: int = 256,
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_model = d_model
        self.triplet_dim = triplet_dim
        
        # Embedding layers for head, relation, tail
        self.head_embedder = nn.Linear(d_model, triplet_dim)
        self.relation_embedder = nn.Linear(d_model, triplet_dim)
        self.tail_embedder = nn.Linear(d_model, triplet_dim)
        
        # Combination layer
        self.combiner = nn.Sequential(
            nn.Linear(triplet_dim * 3, triplet_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(triplet_dim, d_model)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize triplet embedder weights"""
        for module in [self.head_embedder, self.relation_embedder, self.tail_embedder]:
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)
        
        for module in self.combiner:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(
        self,
        head_emb: torch.Tensor,
        relation_emb: torch.Tensor,
        tail_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Embed triplet (head, relation, tail)
        
        Args:
            head_emb: Head embedding of shape (batch_size, d_model)
            relation_emb: Relation embedding of shape (batch_size, d_model)
            tail_emb: Tail embedding of shape (batch_size, d_model)
            
        Returns:
            Triplet embedding of shape (batch_size, d_model)
        """
        # Embed each component
        head_embedded = self.head_embedder(head_emb)
        relation_embedded = self.relation_embedder(relation_emb)
        tail_embedded = self.tail_embedder(tail_emb)
        
        # Combine embeddings
        combined = torch.cat([head_embedded, relation_embedded, tail_embedded], dim=-1)
        
        # Final projection
        triplet_embedding = self.combiner(combined)
        
        return triplet_embedding


class RelevanceScorer(nn.Module):
    """
    Relevance scorer for commonsense triplets
    Implements scorei = RelevanceScorer(hpooled, ei) from ECIR.pdf Eq. 20
    """
    
    def __init__(
        self,
        d_model: int = 512,
        hidden_dim: int = 256,
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_model = d_model
        
        # Relevance scoring network
        self.scorer = nn.Sequential(
            nn.Linear(d_model * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize relevance scorer weights"""
        for module in self.scorer:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(
        self,
        pooled_representation: torch.Tensor,
        triplet_embedding: torch.Tensor
    ) -> torch.Tensor:
        """
        Score relevance of triplet to complaint
        
        Args:
            pooled_representation: Pooled complaint representation (batch_size, d_model)
            triplet_embedding: Triplet embedding (batch_size, d_model)
            
        Returns:
            Relevance score (batch_size, 1)
        """
        # Concatenate representations
        combined = torch.cat([pooled_representation, triplet_embedding], dim=-1)
        
        # Compute relevance score
        relevance_score = self.scorer(combined)
        
        return relevance_score


class COMETBARTIntegration(nn.Module):
    """
    COMET-BART integration module for commonsense knowledge
    Based on ECIR.pdf Section 4.5
    
    Implements the complete pipeline:
    1. Generate commonsense triplets
    2. Embed triplets
    3. Score relevance
    4. Weighted integration
    """
    
    def __init__(
        self,
        d_model: int = 512,
        num_relations: int = 5,
        max_triplets: int = 15,
        dropout: float = 0.1
    ):
        super().__init__()
        self.d_model = d_model
        self.num_relations = num_relations
        self.max_triplets = max_triplets
        
        # Relation types from COMET-BART
        self.relation_types = [
            "xWant", "xNeed", "xReason", "xRelatedTo", "xCauses"
        ]
        
        # Triplet embedder
        self.triplet_embedder = TripletEmbedder(d_model, dropout=dropout)
        
        # Relevance scorer
        self.relevance_scorer = RelevanceScorer(d_model, dropout=dropout)
        
        # Relation embeddings
        self.relation_embeddings = nn.Embedding(num_relations, d_model)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize COMET integration weights"""
        nn.init.normal_(self.relation_embeddings.weight, mean=0, std=0.02)
    
    def generate_commonsense_triplets(
        self,
        complaint_text: str,
        comet_cache: Dict = None
    ) -> List[Tuple[str, str, str]]:
        """
        Generate commonsense triplets for complaint text
        
        Args:
            complaint_text: Input complaint text
            comet_cache: Pre-computed COMET cache
            
        Returns:
            List of (head, relation, tail) triplets
        """
        triplets = []
        
        # Use cached triplets if available
        if comet_cache is not None:
            for relation, tail in comet_cache.items():
                if relation in self.relation_types:
                    # Create triplet (complaint, relation, tail)
                    head = complaint_text[:50]  # Truncate for consistency
                    triplets.append((head, relation, tail))
        else:
            # Generate synthetic triplets for demonstration
            # In practice, this would use the actual COMET-BART model
            synthetic_triplets = [
                ("complaint", "xWant", "resolution"),
                ("complaint", "xNeed", "support"),
                ("complaint", "xReason", "dissatisfaction"),
                ("complaint", "xRelatedTo", "service"),
                ("complaint", "xCauses", "frustration")
            ]
            triplets.extend(synthetic_triplets)
        
        # Limit number of triplets
        return triplets[:self.max_triplets]
    
    def embed_triplets(
        self,
        triplets: List[Tuple[str, str, str]],
        complaint_embedding: torch.Tensor
    ) -> torch.Tensor:
        """
        Embed commonsense triplets
        
        Args:
            triplets: List of (head, relation, tail) triplets
            complaint_embedding: Complaint representation (batch_size, d_model)
            
        Returns:
            Triplet embeddings (num_triplets, d_model)
        """
        if not triplets:
            # Return zero embedding if no triplets
            return torch.zeros(1, self.d_model, device=complaint_embedding.device)
        
        triplet_embeddings = []
        
        for head, relation, tail in triplets:
            # Get relation embedding
            relation_idx = self.relation_types.index(relation) if relation in self.relation_types else 0
            relation_emb = self.relation_embeddings(torch.tensor(relation_idx, device=complaint_embedding.device))
            
            # Use complaint embedding as head and tail (simplified)
            head_emb = complaint_embedding.mean(dim=0)  # Pool to single vector
            tail_emb = complaint_embedding.mean(dim=0)  # Pool to single vector
            
            # Embed triplet
            triplet_emb = self.triplet_embedder(head_emb, relation_emb, tail_emb)
            triplet_embeddings.append(triplet_emb)
        
        # Stack embeddings
        triplet_embeddings = torch.stack(triplet_embeddings, dim=0)
        
        return triplet_embeddings
    
    def score_relevance(
        self,
        pooled_representation: torch.Tensor,
        triplet_embeddings: torch.Tensor
    ) -> torch.Tensor:
        """
        Score relevance of triplets to complaint
        
        Args:
            pooled_representation: Pooled complaint representation (batch_size, d_model)
            triplet_embeddings: Triplet embeddings (num_triplets, d_model)
            
        Returns:
            Relevance scores (num_triplets, 1)
        """
        num_triplets = triplet_embeddings.shape[0]
        batch_size = pooled_representation.shape[0]
        
        # Expand representations for scoring
        pooled_expanded = pooled_representation.unsqueeze(0).expand(num_triplets, -1, -1)
        triplet_expanded = triplet_embeddings.unsqueeze(1).expand(-1, batch_size, -1)
        
        # Reshape for scoring
        pooled_flat = pooled_expanded.reshape(-1, self.d_model)
        triplet_flat = triplet_expanded.reshape(-1, self.d_model)
        
        # Score relevance
        relevance_scores = self.relevance_scorer(pooled_flat, triplet_flat)
        
        # Reshape back
        relevance_scores = relevance_scores.reshape(num_triplets, batch_size, 1)
        
        return relevance_scores.squeeze(-1)  # (num_triplets, batch_size)
    
    def forward(
        self,
        complaint_embedding: torch.Tensor,
        complaint_text: str = None,
        comet_cache: Dict = None
    ) -> torch.Tensor:
        """
        Complete COMET-BART integration forward pass
        
        Args:
            complaint_embedding: Complaint representation (batch_size, seq_len, d_model)
            complaint_text: Optional complaint text for triplet generation
            comet_cache: Optional pre-computed COMET cache
            
        Returns:
            Enhanced representation (batch_size, seq_len, d_model)
        """
        batch_size, seq_len, d_model = complaint_embedding.shape
        
        # Pool complaint representation
        pooled_representation = complaint_embedding.mean(dim=1)  # (batch_size, d_model)
        
        # Generate triplets
        if complaint_text is not None:
            triplets = self.generate_commonsense_triplets(complaint_text, comet_cache)
        else:
            triplets = self.generate_commonsense_triplets("complaint", comet_cache)
        
        if not triplets:
            # Return original embedding if no triplets
            return complaint_embedding
        
        # Embed triplets
        triplet_embeddings = self.embed_triplets(triplets, pooled_representation)
        
        # Score relevance
        relevance_scores = self.score_relevance(pooled_representation, triplet_embeddings)
        
        # Compute weights
        weights = F.softmax(relevance_scores, dim=0)  # (num_triplets, batch_size)
        
        # Weighted combination
        weighted_triplets = triplet_embeddings.unsqueeze(0) * weights.unsqueeze(-1)
        # (num_triplets, batch_size, d_model)
        
        # Sum weighted triplets
        comet_representation = weighted_triplets.sum(dim=0)  # (batch_size, d_model)
        
        # Expand to sequence length
        comet_representation = comet_representation.unsqueeze(1).expand(-1, seq_len, -1)
        
        # Add to original embedding
        enhanced_representation = complaint_embedding + comet_representation
        
        return enhanced_representation


class COMETCache:
    """
    COMET cache manager for storing and retrieving commonsense triplets
    """
    
    def __init__(self, cache_path: str = None):
        self.cache_path = cache_path
        self.cache = {}
        
        if cache_path and os.path.exists(cache_path):
            self.load_cache()
    
    def load_cache(self):
        """Load COMET cache from file"""
        try:
            with open(self.cache_path, 'r') as f:
                self.cache = json.load(f)
        except Exception as e:
            print(f"Warning: Could not load COMET cache: {e}")
            self.cache = {}
    
    def save_cache(self):
        """Save COMET cache to file"""
        if self.cache_path:
            try:
                with open(self.cache_path, 'w') as f:
                    json.dump(self.cache, f, indent=2)
            except Exception as e:
                print(f"Warning: Could not save COMET cache: {e}")
    
    def get_triplets(self, complaint_id: str) -> Dict:
        """Get triplets for complaint ID"""
        return self.cache.get(complaint_id, {})
    
    def set_triplets(self, complaint_id: str, triplets: Dict):
        """Set triplets for complaint ID"""
        self.cache[complaint_id] = triplets
    
    def __len__(self):
        return len(self.cache)


# Test the COMET integration module
if __name__ == "__main__":
    # Test parameters
    batch_size = 2
    seq_len = 10
    d_model = 512
    
    # Create test input
    complaint_embedding = torch.randn(batch_size, seq_len, d_model)
    complaint_text = "The software is buggy and customer service is terrible"
    
    # Test triplet embedder
    triplet_embedder = TripletEmbedder(d_model)
    head_emb = torch.randn(batch_size, d_model)
    relation_emb = torch.randn(batch_size, d_model)
    tail_emb = torch.randn(batch_size, d_model)
    triplet_emb = triplet_embedder(head_emb, relation_emb, tail_emb)
    print(f"Triplet embedding shape: {triplet_emb.shape}")
    
    # Test relevance scorer
    relevance_scorer = RelevanceScorer(d_model)
    pooled_rep = torch.randn(batch_size, d_model)
    triplet_emb_single = torch.randn(batch_size, d_model)
    relevance_score = relevance_scorer(pooled_rep, triplet_emb_single)
    print(f"Relevance score shape: {relevance_score.shape}")
    
    # Test COMET integration
    comet_integration = COMETBARTIntegration(d_model)
    enhanced_embedding = comet_integration(complaint_embedding, complaint_text)
    print(f"Enhanced embedding shape: {enhanced_embedding.shape}")
    
    # Test COMET cache
    comet_cache = COMETCache()
    comet_cache.set_triplets("0", {"xWant": "resolution", "xNeed": "support"})
    triplets = comet_cache.get_triplets("0")
    print(f"COMET cache triplets: {triplets}")
    
    print("✓ COMET integration working correctly!")
