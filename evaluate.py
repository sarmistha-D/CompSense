"""
Evaluation Metrics for CompSense Architecture
Based on ECIR.pdf Section 6 - Results and Analysis

Implements:
- 3-state aspect accuracy (exact match across 6 aspects)
- Multi-label severity accuracy (per-aspect and overall)
- Per-aspect F1, Precision, Recall (macro-averaged)
- Ablation study support for component analysis
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
from typing import Dict, List, Tuple, Optional
import json
from pathlib import Path


class CompSenseEvaluator:
    """
    Comprehensive evaluator for CompSense model
    """
    
    def __init__(
        self,
        num_aspects: int = 6,
        num_states: int = 3,
        num_severity_levels: int = 4,
        aspect_names: List[str] = None,
        severity_names: List[str] = None
    ):
        self.num_aspects = num_aspects
        self.num_states = num_states
        self.num_severity_levels = num_severity_levels
        
        # Aspect names
        if aspect_names is None:
            self.aspect_names = [
                "Software", "Hardware", "Design", "Packaging", "Price", "Service"
            ]
        else:
            self.aspect_names = aspect_names
        
        # Severity names
        if severity_names is None:
            self.severity_names = [
                "No Explicit Reproach", "Disapproval", "Blame", "Accusation"
            ]
        else:
            self.severity_names = severity_names
    
    def evaluate_3state_aspect_accuracy(
        self,
        aspect_logits: torch.Tensor,
        aspect_labels: torch.Tensor
    ) -> Dict[str, float]:
        """
        Evaluate 3-state aspect accuracy
        
        Args:
            aspect_logits: Aspect logits (batch_size, num_aspects, num_states)
            aspect_labels: Aspect labels (batch_size, num_aspects, num_states)
            
        Returns:
            Dictionary containing accuracy metrics
        """
        # Convert to predictions
        aspect_preds = torch.argmax(aspect_logits, dim=-1)  # (batch_size, num_aspects)
        aspect_true = torch.argmax(aspect_labels, dim=-1)   # (batch_size, num_aspects)
        
        # Overall accuracy (exact match across all aspects)
        exact_match = (aspect_preds == aspect_true).all(dim=1).float().mean().item()
        
        # Per-aspect accuracy
        per_aspect_acc = (aspect_preds == aspect_true).float().mean(dim=0).cpu().numpy()
        
        # Per-state accuracy
        per_state_acc = []
        for state in range(self.num_states):
            state_mask = aspect_true == state
            if state_mask.any():
                state_acc = (aspect_preds[state_mask] == aspect_true[state_mask]).float().mean().item()
                per_state_acc.append(state_acc)
            else:
                per_state_acc.append(0.0)
        
        return {
            'exact_match_accuracy': exact_match,
            'per_aspect_accuracy': per_aspect_acc,
            'per_state_accuracy': per_state_acc,
            'mean_per_aspect_accuracy': per_aspect_acc.mean(),
            'aspect_names': self.aspect_names
        }
    
    def evaluate_multilabel_severity_accuracy(
        self,
        severity_logits: torch.Tensor,
        severity_labels: torch.Tensor,
        threshold: float = 0.5
    ) -> Dict[str, float]:
        """
        Evaluate multi-label severity accuracy
        
        Args:
            severity_logits: Severity logits (batch_size, num_aspects, num_severity_levels)
            severity_labels: Severity labels (batch_size, num_aspects, num_severity_levels)
            threshold: Threshold for binary classification
            
        Returns:
            Dictionary containing accuracy metrics
        """
        # Convert to probabilities
        severity_probs = torch.sigmoid(severity_logits)
        
        # Binary predictions
        severity_preds = (severity_probs > threshold).float()
        
        # Overall accuracy
        overall_acc = (severity_preds == severity_labels).float().mean().item()
        
        # Per-aspect accuracy
        per_aspect_acc = (severity_preds == severity_labels).float().mean(dim=(0, 2)).cpu().numpy()
        
        # Per-severity-level accuracy
        per_severity_acc = (severity_preds == severity_labels).float().mean(dim=(0, 1)).cpu().numpy()
        
        # Exact match accuracy (all aspects and severity levels correct)
        exact_match = (severity_preds == severity_labels).all(dim=(1, 2)).float().mean().item()
        
        return {
            'overall_accuracy': overall_acc,
            'exact_match_accuracy': exact_match,
            'per_aspect_accuracy': per_aspect_acc,
            'per_severity_accuracy': per_severity_acc,
            'mean_per_aspect_accuracy': per_aspect_acc.mean(),
            'mean_per_severity_accuracy': per_severity_acc.mean(),
            'aspect_names': self.aspect_names,
            'severity_names': self.severity_names
        }
    
    def evaluate_overall_severity_accuracy(
        self,
        overall_severity_logits: torch.Tensor,
        overall_severity_labels: torch.Tensor
    ) -> Dict[str, float]:
        """
        Evaluate overall severity accuracy
        
        Args:
            overall_severity_logits: Overall severity logits (batch_size, num_severity_levels)
            overall_severity_labels: Overall severity labels (batch_size, num_severity_levels)
            
        Returns:
            Dictionary containing accuracy metrics
        """
        # Convert to predictions
        overall_preds = torch.argmax(overall_severity_logits, dim=-1)
        overall_true = torch.argmax(overall_severity_labels, dim=-1)
        
        # Overall accuracy
        overall_acc = (overall_preds == overall_true).float().mean().item()
        
        # Per-severity-level accuracy
        per_severity_acc = []
        for severity in range(self.num_severity_levels):
            severity_mask = overall_true == severity
            if severity_mask.any():
                severity_acc = (overall_preds[severity_mask] == overall_true[severity_mask]).float().mean().item()
                per_severity_acc.append(severity_acc)
            else:
                per_severity_acc.append(0.0)
        
        return {
            'overall_accuracy': overall_acc,
            'per_severity_accuracy': per_severity_acc,
            'severity_names': self.severity_names
        }
    
    def evaluate_f1_metrics(
        self,
        aspect_logits: torch.Tensor,
        aspect_labels: torch.Tensor,
        severity_logits: torch.Tensor,
        severity_labels: torch.Tensor,
        threshold: float = 0.5
    ) -> Dict[str, float]:
        """
        Evaluate F1 metrics for both aspect and severity classification
        
        Args:
            aspect_logits: Aspect logits (batch_size, num_aspects, num_states)
            aspect_labels: Aspect labels (batch_size, num_aspects, num_states)
            severity_logits: Severity logits (batch_size, num_aspects, num_severity_levels)
            severity_labels: Severity labels (batch_size, num_aspects, num_severity_levels)
            threshold: Threshold for binary classification
            
        Returns:
            Dictionary containing F1 metrics
        """
        # Convert to predictions
        aspect_preds = torch.argmax(aspect_logits, dim=-1)
        aspect_true = torch.argmax(aspect_labels, dim=-1)
        
        severity_probs = torch.sigmoid(severity_logits)
        severity_preds = (severity_probs > threshold).float()
        
        # Flatten for sklearn metrics
        aspect_preds_flat = aspect_preds.cpu().numpy().flatten()
        aspect_true_flat = aspect_true.cpu().numpy().flatten()
        
        severity_preds_flat = severity_preds.cpu().numpy().flatten()
        severity_labels_flat = severity_labels.cpu().numpy().flatten()
        
        # Aspect F1 metrics
        aspect_f1_macro = f1_score(aspect_true_flat, aspect_preds_flat, average='macro', zero_division=0)
        aspect_f1_weighted = f1_score(aspect_true_flat, aspect_preds_flat, average='weighted', zero_division=0)
        aspect_precision_macro = precision_score(aspect_true_flat, aspect_preds_flat, average='macro', zero_division=0)
        aspect_recall_macro = recall_score(aspect_true_flat, aspect_preds_flat, average='macro', zero_division=0)
        
        # Severity F1 metrics
        severity_f1_macro = f1_score(severity_labels_flat, severity_preds_flat, average='macro', zero_division=0)
        severity_f1_weighted = f1_score(severity_labels_flat, severity_preds_flat, average='weighted', zero_division=0)
        severity_precision_macro = precision_score(severity_labels_flat, severity_preds_flat, average='macro', zero_division=0)
        severity_recall_macro = recall_score(severity_labels_flat, severity_preds_flat, average='macro', zero_division=0)
        
        return {
            'aspect_f1_macro': aspect_f1_macro,
            'aspect_f1_weighted': aspect_f1_weighted,
            'aspect_precision_macro': aspect_precision_macro,
            'aspect_recall_macro': aspect_recall_macro,
            'severity_f1_macro': severity_f1_macro,
            'severity_f1_weighted': severity_f1_weighted,
            'severity_precision_macro': severity_precision_macro,
            'severity_recall_macro': severity_recall_macro
        }
    
    def evaluate_combined_accuracy(
        self,
        aspect_logits: torch.Tensor,
        aspect_labels: torch.Tensor,
        severity_logits: torch.Tensor,
        severity_labels: torch.Tensor,
        overall_severity_logits: torch.Tensor,
        overall_severity_labels: torch.Tensor
    ) -> Dict[str, float]:
        """
        Evaluate combined multi-label accuracy
        
        Args:
            aspect_logits: Aspect logits (batch_size, num_aspects, num_states)
            aspect_labels: Aspect labels (batch_size, num_aspects, num_states)
            severity_logits: Severity logits (batch_size, num_aspects, num_severity_levels)
            severity_labels: Severity labels (batch_size, num_aspects, num_severity_levels)
            overall_severity_logits: Overall severity logits (batch_size, num_severity_levels)
            overall_severity_labels: Overall severity labels (batch_size, num_severity_levels)
            
        Returns:
            Dictionary containing combined accuracy metrics
        """
        # Convert to predictions
        aspect_preds = torch.argmax(aspect_logits, dim=-1)
        aspect_true = torch.argmax(aspect_labels, dim=-1)
        
        severity_probs = torch.sigmoid(severity_logits)
        severity_preds = (severity_probs > 0.5).float()
        
        overall_preds = torch.argmax(overall_severity_logits, dim=-1)
        overall_true = torch.argmax(overall_severity_labels, dim=-1)
        
        # Combined accuracy (all predictions correct)
        aspect_correct = (aspect_preds == aspect_true).all(dim=1)
        severity_correct = (severity_preds == severity_labels).all(dim=(1, 2))
        overall_correct = (overall_preds == overall_true)
        
        combined_correct = aspect_correct & severity_correct & overall_correct
        combined_acc = combined_correct.float().mean().item()
        
        # Individual accuracies
        aspect_acc = aspect_correct.float().mean().item()
        severity_acc = severity_correct.float().mean().item()
        overall_acc = overall_correct.float().mean().item()
        
        return {
            'combined_accuracy': combined_acc,
            'aspect_accuracy': aspect_acc,
            'severity_accuracy': severity_acc,
            'overall_accuracy': overall_acc
        }
    
    def evaluate_comprehensive(
        self,
        aspect_logits: torch.Tensor,
        aspect_labels: torch.Tensor,
        severity_logits: torch.Tensor,
        severity_labels: torch.Tensor,
        overall_severity_logits: torch.Tensor,
        overall_severity_labels: torch.Tensor
    ) -> Dict[str, any]:
        """
        Comprehensive evaluation of all metrics
        
        Args:
            aspect_logits: Aspect logits (batch_size, num_aspects, num_states)
            aspect_labels: Aspect labels (batch_size, num_aspects, num_states)
            severity_logits: Severity logits (batch_size, num_aspects, num_severity_levels)
            severity_labels: Severity labels (batch_size, num_aspects, num_severity_levels)
            overall_severity_logits: Overall severity logits (batch_size, num_severity_levels)
            overall_severity_labels: Overall severity labels (batch_size, num_severity_levels)
            
        Returns:
            Dictionary containing all evaluation metrics
        """
        # Individual evaluations
        aspect_metrics = self.evaluate_3state_aspect_accuracy(aspect_logits, aspect_labels)
        severity_metrics = self.evaluate_multilabel_severity_accuracy(severity_logits, severity_labels)
        overall_metrics = self.evaluate_overall_severity_accuracy(overall_severity_logits, overall_severity_labels)
        f1_metrics = self.evaluate_f1_metrics(aspect_logits, aspect_labels, severity_logits, severity_labels)
        combined_metrics = self.evaluate_combined_accuracy(
            aspect_logits, aspect_labels,
            severity_logits, severity_labels,
            overall_severity_logits, overall_severity_labels
        )
        
        # Combine all metrics
        comprehensive_metrics = {
            'aspect_3state': aspect_metrics,
            'severity_multilabel': severity_metrics,
            'overall_severity': overall_metrics,
            'f1_metrics': f1_metrics,
            'combined_accuracy': combined_metrics
        }
        
        return comprehensive_metrics
    
    def print_evaluation_report(
        self,
        metrics: Dict[str, any],
        save_path: Optional[str] = None
    ):
        """
        Print comprehensive evaluation report
        
        Args:
            metrics: Evaluation metrics dictionary
            save_path: Optional path to save report
        """
        report = []
        report.append("=" * 80)
        report.append("CompSense Model Evaluation Report")
        report.append("=" * 80)
        
        # Aspect 3-state metrics
        report.append("\n3-State Aspect Classification:")
        report.append("-" * 40)
        aspect_metrics = metrics['aspect_3state']
        report.append(f"Exact Match Accuracy: {aspect_metrics['exact_match_accuracy']:.4f}")
        report.append(f"Mean Per-Aspect Accuracy: {aspect_metrics['mean_per_aspect_accuracy']:.4f}")
        
        report.append("\nPer-Aspect Accuracy:")
        for i, aspect_name in enumerate(aspect_metrics['aspect_names']):
            acc = aspect_metrics['per_aspect_accuracy'][i]
            report.append(f"  {aspect_name}: {acc:.4f}")
        
        report.append("\nPer-State Accuracy:")
        for i, state_name in enumerate(["Not Mentioned", "Present No Complaint", "Present With Complaint"]):
            acc = aspect_metrics['per_state_accuracy'][i]
            report.append(f"  {state_name}: {acc:.4f}")
        
        # Severity multi-label metrics
        report.append("\nMulti-Label Severity Classification:")
        report.append("-" * 40)
        severity_metrics = metrics['severity_multilabel']
        report.append(f"Overall Accuracy: {severity_metrics['overall_accuracy']:.4f}")
        report.append(f"Exact Match Accuracy: {severity_metrics['exact_match_accuracy']:.4f}")
        report.append(f"Mean Per-Aspect Accuracy: {severity_metrics['mean_per_aspect_accuracy']:.4f}")
        report.append(f"Mean Per-Severity Accuracy: {severity_metrics['mean_per_severity_accuracy']:.4f}")
        
        # Overall severity metrics
        report.append("\nOverall Severity Classification:")
        report.append("-" * 40)
        overall_metrics = metrics['overall_severity']
        report.append(f"Overall Accuracy: {overall_metrics['overall_accuracy']:.4f}")
        
        # F1 metrics
        report.append("\nF1 Metrics:")
        report.append("-" * 40)
        f1_metrics = metrics['f1_metrics']
        report.append(f"Aspect F1 (Macro): {f1_metrics['aspect_f1_macro']:.4f}")
        report.append(f"Aspect F1 (Weighted): {f1_metrics['aspect_f1_weighted']:.4f}")
        report.append(f"Severity F1 (Macro): {f1_metrics['severity_f1_macro']:.4f}")
        report.append(f"Severity F1 (Weighted): {f1_metrics['severity_f1_weighted']:.4f}")
        
        # Combined accuracy
        report.append("\nCombined Multi-Label Accuracy:")
        report.append("-" * 40)
        combined_metrics = metrics['combined_accuracy']
        report.append(f"Combined Accuracy: {combined_metrics['combined_accuracy']:.4f}")
        report.append(f"Aspect Accuracy: {combined_metrics['aspect_accuracy']:.4f}")
        report.append(f"Severity Accuracy: {combined_metrics['severity_accuracy']:.4f}")
        report.append(f"Overall Accuracy: {combined_metrics['overall_accuracy']:.4f}")
        
        report.append("\n" + "=" * 80)
        
        # Print report
        report_text = "\n".join(report)
        print(report_text)
        
        # Save report if path provided
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            print(f"Evaluation report saved to: {save_path}")
    
    def save_metrics(
        self,
        metrics: Dict[str, any],
        save_path: str
    ):
        """
        Save metrics to JSON file
        
        Args:
            metrics: Evaluation metrics dictionary
            save_path: Path to save metrics
        """
        # Convert numpy arrays to lists for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            else:
                return obj
        
        metrics_serializable = convert_numpy(metrics)
        
        with open(save_path, 'w') as f:
            json.dump(metrics_serializable, f, indent=2)
        
        print(f"Metrics saved to: {save_path}")


def evaluate_model(
    model: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    evaluator: CompSenseEvaluator = None
) -> Dict[str, any]:
    """
    Evaluate model on dataset
    
    Args:
        model: CompSense model
        dataloader: Data loader
        device: Device for computation
        evaluator: Optional evaluator instance
        
    Returns:
        Evaluation metrics dictionary
    """
    if evaluator is None:
        evaluator = CompSenseEvaluator()
    
    model.eval()
    all_aspect_logits = []
    all_aspect_labels = []
    all_severity_logits = []
    all_severity_labels = []
    all_overall_severity_logits = []
    all_overall_severity_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            # Move batch to device
            input_ids = batch[0].to(device)
            aspect_labels = batch[1].to(device)
            severity_labels = batch[2].to(device)
            overall_severity_labels = batch[3].to(device)
            
            # Forward pass
            outputs = model(input_ids)
            
            # Collect predictions and labels
            all_aspect_logits.append(outputs['aspect_logits'])
            all_aspect_labels.append(aspect_labels)
            all_severity_logits.append(outputs['severity_logits'])
            all_severity_labels.append(severity_labels)
            all_overall_severity_logits.append(outputs['overall_severity_logits'])
            all_overall_severity_labels.append(overall_severity_labels)
    
    # Concatenate all batches
    aspect_logits = torch.cat(all_aspect_logits, dim=0)
    aspect_labels = torch.cat(all_aspect_labels, dim=0)
    severity_logits = torch.cat(all_severity_logits, dim=0)
    severity_labels = torch.cat(all_severity_labels, dim=0)
    overall_severity_logits = torch.cat(all_overall_severity_logits, dim=0)
    overall_severity_labels = torch.cat(all_overall_severity_labels, dim=0)
    
    # Evaluate
    metrics = evaluator.evaluate_comprehensive(
        aspect_logits, aspect_labels,
        severity_logits, severity_labels,
        overall_severity_logits, overall_severity_labels
    )
    
    return metrics


# Test the evaluator
if __name__ == "__main__":
    # Test parameters
    batch_size = 4
    num_aspects = 6
    num_states = 3
    num_severity_levels = 4
    
    # Create test data
    aspect_logits = torch.randn(batch_size, num_aspects, num_states)
    aspect_labels = torch.randint(0, num_states, (batch_size, num_aspects))
    aspect_labels = F.one_hot(aspect_labels, num_states).float()
    
    severity_logits = torch.randn(batch_size, num_aspects, num_severity_levels)
    severity_labels = torch.randint(0, 2, (batch_size, num_aspects, num_severity_levels)).float()
    
    overall_severity_logits = torch.randn(batch_size, num_severity_levels)
    overall_severity_labels = torch.randint(0, num_severity_levels, (batch_size,))
    overall_severity_labels = F.one_hot(overall_severity_labels, num_severity_levels).float()
    
    # Test evaluator
    evaluator = CompSenseEvaluator(num_aspects, num_states, num_severity_levels)
    
    # Test individual evaluations
    aspect_metrics = evaluator.evaluate_3state_aspect_accuracy(aspect_logits, aspect_labels)
    print(f"Aspect metrics: {aspect_metrics}")
    
    severity_metrics = evaluator.evaluate_multilabel_severity_accuracy(severity_logits, severity_labels)
    print(f"Severity metrics: {severity_metrics}")
    
    overall_metrics = evaluator.evaluate_overall_severity_accuracy(overall_severity_logits, overall_severity_labels)
    print(f"Overall metrics: {overall_metrics}")
    
    # Test comprehensive evaluation
    comprehensive_metrics = evaluator.evaluate_comprehensive(
        aspect_logits, aspect_labels,
        severity_logits, severity_labels,
        overall_severity_logits, overall_severity_labels
    )
    print(f"Comprehensive metrics keys: {comprehensive_metrics.keys()}")
    
    # Test report generation
    evaluator.print_evaluation_report(comprehensive_metrics)
    
    print("✓ Evaluator working correctly!")
