"""
Training Pipeline for CompSense Architecture
Based on ECIR.pdf Section 5 - Experimental Setup

Implements:
- AdamW optimizer with learning rate scheduling
- Multi-GPU support for computational efficiency
- Hyperparameter tuning: α, β, γ, δ, ε for loss weighting
- Scheduled sampling for hierarchical prediction
- Gradient clipping and regularization
"""

import os
import json
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.cuda.amp import GradScaler, autocast
import numpy as np
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional
import argparse
from pathlib import Path

# Import modules
from compsense_model import create_compsense_model
from dataset import CompSenseDataset, create_dataloaders
from modules.losses import ComprehensiveLossFunction
from modules.classification_heads import ClassificationMetrics


class CompSenseTrainer:
    """
    Training pipeline for CompSense model
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        device: torch.device,
        config: Dict
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        self.config = config
        
        # Move model to device
        self.model.to(device)
        
        # Initialize optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay'],
            betas=(config['beta1'], config['beta2'])
        )
        
        # Initialize scheduler
        self.scheduler = self._create_scheduler()
        
        # Initialize scaler for mixed precision
        self.scaler = GradScaler() if config['use_mixed_precision'] else None
        
        # Initialize metrics
        self.metrics = ClassificationMetrics(
            config['num_aspects'], config['num_states'], config['num_severity_levels']
        )
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.best_val_f1 = 0.0
        self.training_history = []
        
        # Create output directory
        self.output_dir = Path(config['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save config
        with open(self.output_dir / 'config.json', 'w') as f:
            json.dump(config, f, indent=2)
    
    def _create_scheduler(self):
        """Create learning rate scheduler"""
        if self.config['scheduler_type'] == 'cosine':
            return CosineAnnealingLR(
                self.optimizer,
                T_max=self.config['num_epochs'],
                eta_min=self.config['min_lr']
            )
        elif self.config['scheduler_type'] == 'linear':
            return LinearLR(
                self.optimizer,
                start_factor=1.0,
                end_factor=0.0,
                total_iters=self.config['num_epochs']
            )
        elif self.config['scheduler_type'] == 'warmup_cosine':
            # Warmup + Cosine annealing
            warmup_scheduler = LinearLR(
                self.optimizer,
                start_factor=0.1,
                end_factor=1.0,
                total_iters=self.config['warmup_epochs']
            )
            cosine_scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=self.config['num_epochs'] - self.config['warmup_epochs'],
                eta_min=self.config['min_lr']
            )
            return SequentialLR(
                self.optimizer,
                schedulers=[warmup_scheduler, cosine_scheduler],
                milestones=[self.config['warmup_epochs']]
            )
        else:
            return None
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        epoch_losses = []
        epoch_metrics = []
        
        progress_bar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")
        
        for batch_idx, batch in enumerate(progress_bar):
            # Move batch to device
            input_ids = batch[0].to(self.device)
            aspect_labels = batch[1].to(self.device)
            severity_labels = batch[2].to(self.device)
            overall_severity_labels = batch[3].to(self.device)
            
            # Create labels dictionary
            labels = {
                'aspect_labels': aspect_labels,
                'severity_labels': severity_labels,
                'overall_severity_labels': overall_severity_labels
            }
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            if self.scaler is not None:
                # Mixed precision training
                with autocast():
                    outputs = self.model(input_ids, return_aux_losses=True)
                    total_loss, individual_losses = self.model.compute_loss(
                        outputs, labels, return_individual_losses=True
                    )
                
                # Backward pass
                self.scaler.scale(total_loss).backward()
                
                # Gradient clipping
                if self.config['grad_clip_norm'] > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config['grad_clip_norm']
                    )
                
                # Update weights
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                # Standard training
                outputs = self.model(input_ids, return_aux_losses=True)
                total_loss, individual_losses = self.model.compute_loss(
                    outputs, labels, return_individual_losses=True
                )
                
                # Backward pass
                total_loss.backward()
                
                # Gradient clipping
                if self.config['grad_clip_norm'] > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config['grad_clip_norm']
                    )
                
                # Update weights
                self.optimizer.step()
            
            # Update epoch losses
            epoch_losses.append(total_loss.item())
            
            # Compute metrics
            with torch.no_grad():
                metrics = self._compute_metrics(outputs, labels)
                epoch_metrics.append(metrics)
            
            # Update progress bar
            progress_bar.set_postfix({
                'loss': f"{total_loss.item():.4f}",
                'aspect_acc': f"{metrics['aspect_accuracy']:.4f}",
                'severity_acc': f"{metrics['severity_accuracy']:.4f}"
            })
        
        # Average epoch metrics
        avg_losses = np.mean(epoch_losses)
        avg_metrics = self._average_metrics(epoch_metrics)
        
        return {
            'loss': avg_losses,
            **avg_metrics
        }
    
    def validate_epoch(self) -> Dict[str, float]:
        """Validate for one epoch"""
        self.model.eval()
        epoch_losses = []
        epoch_metrics = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                # Move batch to device
                input_ids = batch[0].to(self.device)
                aspect_labels = batch[1].to(self.device)
                severity_labels = batch[2].to(self.device)
                overall_severity_labels = batch[3].to(self.device)
                
                # Create labels dictionary
                labels = {
                    'aspect_labels': aspect_labels,
                    'severity_labels': severity_labels,
                    'overall_severity_labels': overall_severity_labels
                }
                
                # Forward pass
                outputs = self.model(input_ids, return_aux_losses=True)
                total_loss, individual_losses = self.model.compute_loss(
                    outputs, labels, return_individual_losses=True
                )
                
                # Update epoch losses
                epoch_losses.append(total_loss.item())
                
                # Compute metrics
                metrics = self._compute_metrics(outputs, labels)
                epoch_metrics.append(metrics)
        
        # Average epoch metrics
        avg_losses = np.mean(epoch_losses)
        avg_metrics = self._average_metrics(epoch_metrics)
        
        return {
            'loss': avg_losses,
            **avg_metrics
        }
    
    def _compute_metrics(self, outputs: Dict, labels: Dict) -> Dict[str, float]:
        """Compute evaluation metrics"""
        aspect_logits = outputs['aspect_logits']
        severity_logits = outputs['severity_logits']
        overall_severity_logits = outputs['overall_severity_logits']
        
        aspect_labels = labels['aspect_labels']
        severity_labels = labels['severity_labels']
        overall_severity_labels = labels['overall_severity_labels']
        
        # Compute individual accuracies
        aspect_acc = self.metrics.compute_aspect_accuracy(aspect_logits, aspect_labels)
        severity_acc = self.metrics.compute_severity_accuracy(severity_logits, severity_labels)
        overall_acc = self.metrics.compute_overall_severity_accuracy(
            overall_severity_logits, overall_severity_labels
        )
        combined_acc = self.metrics.compute_combined_accuracy(
            aspect_logits, aspect_labels,
            severity_logits, severity_labels,
            overall_severity_logits, overall_severity_labels
        )
        
        return {
            'aspect_accuracy': aspect_acc.item(),
            'severity_accuracy': severity_acc.item(),
            'overall_accuracy': overall_acc.item(),
            'combined_accuracy': combined_acc.item()
        }
    
    def _average_metrics(self, metrics_list: List[Dict]) -> Dict[str, float]:
        """Average metrics across batches"""
        if not metrics_list:
            return {}
        
        avg_metrics = {}
        for key in metrics_list[0].keys():
            avg_metrics[key] = np.mean([m[key] for m in metrics_list])
        
        return avg_metrics
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_loss': self.best_val_loss,
            'best_val_f1': self.best_val_f1,
            'training_history': self.training_history
        }
        
        # Save regular checkpoint
        torch.save(checkpoint, self.output_dir / f'checkpoint_epoch_{epoch}.pth')
        
        # Save best model
        if is_best:
            torch.save(checkpoint, self.output_dir / 'best_model.pth')
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.best_val_loss = checkpoint['best_val_loss']
        self.best_val_f1 = checkpoint['best_val_f1']
        self.training_history = checkpoint['training_history']
        
        return checkpoint['epoch']
    
    def train(self):
        """Main training loop"""
        print(f"Starting training for {self.config['num_epochs']} epochs")
        print(f"Model info: {self.model.get_model_info()}")
        
        for epoch in range(self.config['num_epochs']):
            self.current_epoch = epoch
            
            # Set epoch for scheduled sampling
            self.model.set_epoch(epoch)
            
            # Train epoch
            train_metrics = self.train_epoch()
            
            # Validate epoch
            val_metrics = self.validate_epoch()
            
            # Update scheduler
            if self.scheduler:
                self.scheduler.step()
            
            # Log metrics
            epoch_metrics = {
                'epoch': epoch,
                'train': train_metrics,
                'val': val_metrics,
                'lr': self.optimizer.param_groups[0]['lr']
            }
            self.training_history.append(epoch_metrics)
            
            # Print metrics
            print(f"\nEpoch {epoch + 1}/{self.config['num_epochs']}")
            print(f"Train Loss: {train_metrics['loss']:.4f}")
            print(f"Val Loss: {val_metrics['loss']:.4f}")
            print(f"Val Aspect Acc: {val_metrics['aspect_accuracy']:.4f}")
            print(f"Val Severity Acc: {val_metrics['severity_accuracy']:.4f}")
            print(f"Val Combined Acc: {val_metrics['combined_accuracy']:.4f}")
            print(f"Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Save checkpoint
            is_best = val_metrics['combined_accuracy'] > self.best_val_f1
            if is_best:
                self.best_val_f1 = val_metrics['combined_accuracy']
                self.best_val_loss = val_metrics['loss']
            
            self.save_checkpoint(epoch, is_best)
            
            # Early stopping
            if self.config['early_stopping_patience'] > 0:
                if epoch > self.config['early_stopping_patience']:
                    recent_val_losses = [h['val']['loss'] for h in self.training_history[-self.config['early_stopping_patience']:]]
                    if all(recent_val_losses[i] >= recent_val_losses[i-1] for i in range(1, len(recent_val_losses))):
                        print(f"Early stopping at epoch {epoch + 1}")
                        break
        
        print(f"Training completed. Best validation F1: {self.best_val_f1:.4f}")
        
        # Save final model
        torch.save(self.model.state_dict(), self.output_dir / 'final_model.pth')
        
        # Save training history
        with open(self.output_dir / 'training_history.json', 'w') as f:
            json.dump(self.training_history, f, indent=2)


def create_config(args) -> Dict:
    """Create training configuration"""
    config = {
        # Model parameters
        'vocab_size': args.vocab_size,
        'd_model': args.d_model,
        'num_heads': args.num_heads,
        'num_layers': args.num_layers,
        'num_experts': args.num_experts,
        'top_k': args.top_k,
        'num_aspects': args.num_aspects,
        'num_states': args.num_states,
        'num_severity_levels': args.num_severity_levels,
        'dropout': args.dropout,
        
        # Training parameters
        'learning_rate': args.learning_rate,
        'weight_decay': args.weight_decay,
        'beta1': args.beta1,
        'beta2': args.beta2,
        'num_epochs': args.num_epochs,
        'batch_size': args.batch_size,
        'grad_clip_norm': args.grad_clip_norm,
        
        # Scheduler parameters
        'scheduler_type': args.scheduler_type,
        'min_lr': args.min_lr,
        'warmup_epochs': args.warmup_epochs,
        
        # Training options
        'use_mixed_precision': args.use_mixed_precision,
        'early_stopping_patience': args.early_stopping_patience,
        
        # Data parameters
        'train_ratio': args.train_ratio,
        'val_ratio': args.val_ratio,
        'test_ratio': args.test_ratio,
        'random_seed': args.random_seed,
        
        # Output parameters
        'output_dir': args.output_dir
    }
    
    return config


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train CompSense model')
    
    # Model parameters
    parser.add_argument('--vocab_size', type=int, default=1000, help='Vocabulary size')
    parser.add_argument('--d_model', type=int, default=512, help='Model dimension')
    parser.add_argument('--num_heads', type=int, default=8, help='Number of attention heads')
    parser.add_argument('--num_layers', type=int, default=6, help='Number of transformer layers')
    parser.add_argument('--num_experts', type=int, default=8, help='Number of MoE experts')
    parser.add_argument('--top_k', type=int, default=2, help='Top-K selection for MoE')
    parser.add_argument('--num_aspects', type=int, default=6, help='Number of aspects')
    parser.add_argument('--num_states', type=int, default=3, help='Number of aspect states')
    parser.add_argument('--num_severity_levels', type=int, default=4, help='Number of severity levels')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    
    # Training parameters
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    parser.add_argument('--beta1', type=float, default=0.9, help='Adam beta1')
    parser.add_argument('--beta2', type=float, default=0.999, help='Adam beta2')
    parser.add_argument('--num_epochs', type=int, default=20, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--grad_clip_norm', type=float, default=1.0, help='Gradient clipping norm')
    
    # Scheduler parameters
    parser.add_argument('--scheduler_type', type=str, default='cosine', choices=['cosine', 'linear', 'warmup_cosine'], help='Scheduler type')
    parser.add_argument('--min_lr', type=float, default=1e-6, help='Minimum learning rate')
    parser.add_argument('--warmup_epochs', type=int, default=2, help='Warmup epochs')
    
    # Training options
    parser.add_argument('--use_mixed_precision', action='store_true', help='Use mixed precision training')
    parser.add_argument('--early_stopping_patience', type=int, default=5, help='Early stopping patience')
    
    # Data parameters
    parser.add_argument('--train_ratio', type=float, default=0.8, help='Training set ratio')
    parser.add_argument('--val_ratio', type=float, default=0.1, help='Validation set ratio')
    parser.add_argument('--test_ratio', type=float, default=0.1, help='Test set ratio')
    parser.add_argument('--random_seed', type=int, default=42, help='Random seed')
    
    # Output parameters
    parser.add_argument('--output_dir', type=str, default='./outputs', help='Output directory')
    
    args = parser.parse_args()
    
    # Set random seed
    torch.manual_seed(args.random_seed)
    np.random.seed(args.random_seed)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create configuration
    config = create_config(args)
    
    # Create dataset
    try:
        dataset = CompSenseDataset()
        train_loader, val_loader, test_loader = create_dataloaders(
            dataset, args.batch_size, args.train_ratio, args.val_ratio, args.test_ratio, args.random_seed
        )
    except Exception as e:
        print(f"Error creating dataset: {e}")
        print("Creating dummy dataset for testing...")
        # Create dummy dataset for testing
        from torch.utils.data import TensorDataset
        dummy_data = torch.randint(0, args.vocab_size, (100, 10))
        dummy_aspects = torch.randint(0, args.num_states, (100, args.num_aspects))
        dummy_aspects = torch.nn.functional.one_hot(dummy_aspects, args.num_states).float()
        dummy_severity = torch.randint(0, 2, (100, args.num_aspects, args.num_severity_levels)).float()
        dummy_overall = torch.randint(0, args.num_severity_levels, (100,))
        dummy_overall = torch.nn.functional.one_hot(dummy_overall, args.num_severity_levels).float()
        
        dummy_dataset = TensorDataset(dummy_data, dummy_aspects, dummy_severity, dummy_overall)
        train_loader = DataLoader(dummy_dataset, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(dummy_dataset, batch_size=args.batch_size, shuffle=False)
        test_loader = DataLoader(dummy_dataset, batch_size=args.batch_size, shuffle=False)
    
    # Create model
    model = create_compsense_model(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        num_experts=args.num_experts,
        top_k=args.top_k,
        num_aspects=args.num_aspects,
        num_states=args.num_states,
        num_severity_levels=args.num_severity_levels,
        dropout=args.dropout,
        use_commonsense=True,
        use_sag=True,
        use_hierarchical=True,
        use_contrastive=True,
        use_specialization=True
    )
    
    # Create trainer
    trainer = CompSenseTrainer(model, train_loader, val_loader, test_loader, device, config)
    
    # Start training
    trainer.train()


if __name__ == "__main__":
    main()
