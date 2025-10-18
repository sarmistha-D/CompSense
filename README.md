# CompSense Architecture - Complete Implementation

This repository contains a complete implementation of the CompSense architecture for dual multi-label complaint analysis, based on the ECIR.pdf paper.

## Architecture Overview

![CompSense Architecture](Updated_Compsense.png)

The CompSense model implements a sophisticated dual multi-label classification framework with the following key components:

### Core Components

1. **Input Processing & Embedding** (`modules/embedding.py`)
   - Token embeddings with dimension 512
   - Sinusoidal positional encoding
   - Dropout regularization
   - Support for commonsense tokens

2. **COMET-BART Integration** (`modules/comet_integration.py`)
   - Commonsense triplet generation
   - Relevance scoring
   - Weighted integration
   - Enhanced representation

3. **Transformer Encoder with MoE** (`modules/moe_layer.py`)
   - Multi-head self-attention
   - Mixture of Experts with Top-K routing
   - Load balancing loss
   - Expert specialization

4. **Severity-Aware Gating (SAG)** (`modules/severity_aware_gating.py`)
   - Severity signal network
   - Dynamic gating coefficient
   - Adaptive expert selection

5. **Hierarchical Aspect→Severity Prediction** (`modules/hierarchical_prediction.py`)
   - Aspect embedding generation
   - Conditional severity prediction
   - Scheduled sampling

6. **Supervised Contrastive Learning** (`modules/contrastive_loss.py`)
   - Positive/negative sampling
   - Temperature parameter control
   - Hard negative mining

7. **Specialization Regularizers** (`modules/specialization_regularizers.py`)
   - Entropy regularization
   - Orthogonality regularization
   - Expert diversity

8. **Dual Classification Heads** (`modules/classification_heads.py`)
   - 3-state aspect classification (6×3)
   - Multi-label severity classification (6×4)
   - Overall severity classification (4)

9. **Comprehensive Loss Function** (`modules/losses.py`)
   - Primary classification losses
   - Auxiliary losses
   - Weighted combination

## Key Features

### Dual Multi-Label Classification

- **3-State Aspect Classification**: Distinguishes between not mentioned (0), present no complaint (1), and present with complaint (2)
- **Multi-Label Severity Classification**: Independent severity levels for each aspect (0-3: no reproach, disapproval, blame, accusation)
- **Overall Severity Classification**: Highest severity level across all aspects

### Advanced Components

- **Mixture of Experts**: Specialized expert networks with Top-K routing
- **Severity-Aware Gating**: Dynamic expert selection based on complaint severity
- **COMET Integration**: Commonsense knowledge enhancement
- **Hierarchical Prediction**: Aspect-first, then severity prediction
- **Contrastive Learning**: Representation learning with positive/negative sampling

## Dataset: GrieveStream

We extend a publicly available customer-support dialogue dataset with manual annotation for aspect and severity levels at the conversational level. The extended dataset (GrieveStream) contains customer support conversations with comprehensive annotations for:

- **6 Aspects**: Software, Hardware, Design, Packaging, Price, Service
- **4 Severity Levels**: No explicit reproach , Disapproval , Blame , Accusation 

### Sample Conversation Examples

![Sample Conversation with Predictions](sample_conversation.png)

The dataset includes annotated conversations showing:
- Customer complaints and support interactions
- Predicted aspect classifications 
- Predicted severity levels (multi-label)

### Dataset Format

The `GrieveStream.csv` file contains the following columns:
- `tweet_id`: Unique identifier for each tweet
- `author_id`: Author identifier (customer or support)
- `inbound`: Boolean indicating if message is from customer
- `created_at`: Timestamp of the message
- `text`: Message content
- `response_tweet_id`: ID of response tweet
- `in_response_to_tweet_id`: ID of tweet being responded to
- `aspect`: Manually annotated aspect (Software, Hardware, Design, Packaging, Price, Service)
- `severity`: Manually annotated severity level (No reproach, Disapproval, Blame, Accusation)


## File Structure

```
ECIR/
├── modules/
│   ├── embedding.py                    # Input processing & embedding
│   ├── attention.py                    # Multi-head self-attention
│   ├── moe_layer.py                    # Mixture of Experts
│   ├── specialization_regularizers.py  # Expert specialization
│   ├── comet_integration.py           # COMET-BART integration
│   ├── severity_aware_gating.py       # Severity-Aware Gating
│   ├── hierarchical_prediction.py     # Hierarchical prediction
│   ├── contrastive_loss.py            # Contrastive learning
│   ├── classification_heads.py         # Dual classification heads
│   └── losses.py                       # Comprehensive loss function
├── compsense_model.py                 # Main model architecture
├── dataset.py                         # Extended dataset
├── train.py                           # Training pipeline
├── evaluate.py                        # Evaluation metrics
├── GrieveStream.csv                   # Extended customer support dataset
├── Updated_Compsense.png              # Architecture diagram
├── sample_conversation.png            # Sample conversation examples
├── CompSense.py                       # Original implementation
├── ECIR.pdf                           # Primary paper
├── ECIR2026_paper_155.pdf             # Secondary paper
└── README.md                          # This file
```

## Usage

### Training

```bash
python train.py --vocab_size 1000 --d_model 512 --num_epochs 20 --batch_size 16
```

### Key Parameters

- `--d_model 512`: Model dimension (from ECIR.pdf)
- `--num_aspects 6`: Number of aspects (software, hardware, design, packaging, price, service)
- `--num_states 3`: Aspect states (not mentioned, present no complaint, present with complaint)
- `--num_severity_levels 4`: Severity levels (no reproach, disapproval, blame, accusation)
- `--num_experts 8`: Number of MoE experts
- `--top_k 2`: Top-K selection for MoE

### Model Creation

```python
from compsense_model import create_compsense_model

model = create_compsense_model(
    vocab_size=1000,
    d_model=512,
    num_heads=8,
    num_layers=6,
    num_experts=8,
    top_k=2,
    use_commonsense=True,
    use_sag=True,
    use_hierarchical=True,
    use_contrastive=True,
    use_specialization=True
)
```

### Evaluation

```python
from evaluate import CompSenseEvaluator, evaluate_model

evaluator = CompSenseEvaluator()
metrics = evaluate_model(model, dataloader, device, evaluator)
evaluator.print_evaluation_report(metrics)
```

#
## Implementation Details

### Loss Function

The comprehensive loss function combines:

- **Primary Losses**: 3-state aspect, multi-label severity, overall severity
- **Auxiliary Losses**: Load balancing, specialization regularizers
- **Contrastive Loss**: Representation learning
- **Total Loss**: `Ltotal = α*L3state + β*Lmultilabel + γ*Loverall + δ*Lmoe + ε*Lcontrastive`

### Training Features

- AdamW optimizer with learning rate scheduling
- Mixed precision training support
- Gradient clipping
- Early stopping
- Model checkpointing
- Comprehensive metrics tracking

### Evaluation Metrics

- 3-state aspect accuracy (exact match across 6 aspects)
- Multi-label severity accuracy (per-aspect and overall)
- Per-aspect F1, Precision, Recall (macro-averaged)
- Combined multi-label accuracy
- Ablation study support

## Dependencies

- PyTorch >= 1.9.0
- NumPy
- Pandas
- Scikit-learn
- Tqdm
- Tokenizers


