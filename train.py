# -*- coding: utf-8 -*-
"""
Training Script for SAR Flood Detection using ResNet-18

Trains a ResNet-18 model on Sentinel-1 SAR data for binary flood classification.
Includes comprehensive metrics tracking, checkpointing, and logging.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
import numpy as np
from pathlib import Path
import json
from datetime import datetime
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)

from dataset import SARFloodDataset, get_train_transforms, get_val_transforms, calculate_class_weights
from model import SARResNet18, FocalLoss


class MetricsTracker:
    """Track and log training metrics."""
    
    def __init__(self, save_dir: Path):
        self.save_dir = save_dir
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_precision': [],
            'val_recall': [],
            'val_f1': [],
            'learning_rate': []
        }
    
    def update(self, metrics: dict):
        """Update metrics history."""
        for key, value in metrics.items():
            if key in self.history:
                self.history[key].append(value)
    
    def save(self):
        """Save metrics to JSON file."""
        save_path = self.save_dir / 'training_history.json'
        with open(save_path, 'w') as f:
            json.dump(self.history, f, indent=4)
        print(f"Metrics saved to {save_path}")
    
    def plot(self):
        """Plot training curves."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss
        axes[0, 0].plot(self.history['train_loss'], label='Train Loss')
        axes[0, 0].plot(self.history['val_loss'], label='Val Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Accuracy
        axes[0, 1].plot(self.history['train_acc'], label='Train Acc')
        axes[0, 1].plot(self.history['val_acc'], label='Val Acc')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Training and Validation Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Precision, Recall, F1
        axes[1, 0].plot(self.history['val_precision'], label='Precision')
        axes[1, 0].plot(self.history['val_recall'], label='Recall')
        axes[1, 0].plot(self.history['val_f1'], label='F1-Score')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Score')
        axes[1, 0].set_title('Validation Metrics')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Learning Rate
        axes[1, 1].plot(self.history['learning_rate'])
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        save_path = self.save_dir / 'training_curves.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
        plt.close()


class Trainer:
    """Main trainer class for SAR flood detection."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        scheduler,
        device: torch.device,
        save_dir: Path,
        num_epochs: int = 50
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.save_dir = save_dir
        self.num_epochs = num_epochs
        
        self.metrics_tracker = MetricsTracker(save_dir)
        self.best_f1 = 0.0
        self.best_epoch = 0
    
    def train_epoch(self, epoch: int) -> dict:
        """Train for one epoch."""
        self.model.train()
        
        running_loss = 0.0
        all_preds = []
        all_labels = []
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.num_epochs} [Train]')
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Track metrics
            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Update progress bar
            pbar.set_postfix({'loss': loss.item()})
        
        # Calculate epoch metrics
        epoch_loss = running_loss / len(self.train_loader.dataset)
        epoch_acc = accuracy_score(all_labels, all_preds)
        
        return {
            'train_loss': epoch_loss,
            'train_acc': epoch_acc
        }
    
    def validate(self, epoch: int) -> dict:
        """Validate the model."""
        self.model.eval()
        
        running_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f'Epoch {epoch+1}/{self.num_epochs} [Val]')
            for images, labels in pbar:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                # Track metrics
                running_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
                # Update progress bar
                pbar.set_postfix({'loss': loss.item()})
        
        # Calculate epoch metrics
        epoch_loss = running_loss / len(self.val_loader.dataset)
        epoch_acc = accuracy_score(all_labels, all_preds)
        
        # Calculate precision, recall, F1
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='weighted', zero_division=0
        )
        
        return {
            'val_loss': epoch_loss,
            'val_acc': epoch_acc,
            'val_precision': precision,
            'val_recall': recall,
            'val_f1': f1,
            'predictions': all_preds,
            'labels': all_labels
        }
    
    def save_checkpoint(self, epoch: int, metrics: dict, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'metrics': metrics,
            'best_f1': self.best_f1
        }
        
        # Save latest checkpoint
        latest_path = self.save_dir / 'checkpoint_latest.pth'
        torch.save(checkpoint, latest_path)
        
        # Save best checkpoint
        if is_best:
            best_path = self.save_dir / 'checkpoint_best.pth'
            torch.save(checkpoint, best_path)
            print(f"✓ Best model saved (F1: {metrics['val_f1']:.4f})")
    
    def train(self):
        """Main training loop."""
        print("=" * 80)
        print("STARTING TRAINING")
        print("=" * 80)
        print(f"Device: {self.device}")
        print(f"Epochs: {self.num_epochs}")
        print(f"Train samples: {len(self.train_loader.dataset)}")
        print(f"Val samples: {len(self.val_loader.dataset)}")
        print(f"Batch size: {self.train_loader.batch_size}")
        print("=" * 80)
        
        for epoch in range(self.num_epochs):
            # Train
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.validate(epoch)
            
            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Combine metrics
            epoch_metrics = {
                **train_metrics,
                **val_metrics,
                'learning_rate': current_lr
            }
            
            # Update metrics tracker
            self.metrics_tracker.update(epoch_metrics)
            
            # Print epoch summary
            print(f"\nEpoch {epoch+1}/{self.num_epochs} Summary:")
            print(f"  Train Loss: {train_metrics['train_loss']:.4f} | Train Acc: {train_metrics['train_acc']:.4f}")
            print(f"  Val Loss:   {val_metrics['val_loss']:.4f} | Val Acc:   {val_metrics['val_acc']:.4f}")
            print(f"  Val F1:     {val_metrics['val_f1']:.4f} | Val Precision: {val_metrics['val_precision']:.4f} | Val Recall: {val_metrics['val_recall']:.4f}")
            print(f"  LR: {current_lr:.6f}")
            
            # Check if best model
            is_best = val_metrics['val_f1'] > self.best_f1
            if is_best:
                self.best_f1 = val_metrics['val_f1']
                self.best_epoch = epoch + 1
            
            # Save checkpoint
            self.save_checkpoint(epoch, epoch_metrics, is_best)
            
            # Step scheduler
            if self.scheduler:
                self.scheduler.step()
            
            print("-" * 80)
        
        # Save final metrics and plots
        self.metrics_tracker.save()
        self.metrics_tracker.plot()
        
        print("\n" + "=" * 80)
        print("TRAINING COMPLETED")
        print("=" * 80)
        print(f"Best F1-Score: {self.best_f1:.4f} (Epoch {self.best_epoch})")
        print(f"Checkpoints saved to: {self.save_dir}")


def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    split_name: str = "Test"
) -> dict:
    """
    Evaluate model on a dataset split.
    
    Args:
        model: Trained model
        data_loader: DataLoader for the split
        device: Device to run on
        split_name: Name of the split (for logging)
        
    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in tqdm(data_loader, desc=f'Evaluating {split_name}'):
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average=None, zero_division=0
    )
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    
    # Classification report
    report = classification_report(
        all_labels, all_preds,
        target_names=['Non-Flooded', 'Flooded'],
        digits=4
    )
    
    results = {
        'accuracy': accuracy,
        'precision_per_class': precision.tolist(),
        'recall_per_class': recall.tolist(),
        'f1_per_class': f1.tolist(),
        'confusion_matrix': cm.tolist(),
        'classification_report': report
    }
    
    return results


def main():
    """Main training function."""
    
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
    
    # Configuration
    CONFIG = {
        'data_dir': r'c:\Users\PC\Documents\Zain_data\mozambiqu flood predictor\dataset_split',
        'save_dir': r'c:\Users\PC\Documents\Zain_data\mozambiqu flood predictor\checkpoints',
        'batch_size': 16,
        'num_epochs': 50,
        'learning_rate': 1e-4,
        'weight_decay': 1e-4,
        'pretrained': False,
        'freeze_early_layers': False,
        'use_focal_loss': False,  # Set to True to use Focal Loss instead of weighted CE
        'scheduler_type': 'cosine',  # 'cosine' or 'step'
        'num_workers': 4
    }
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create save directory
    save_dir = Path(CONFIG['save_dir'])
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Save configuration
    with open(save_dir / 'config.json', 'w') as f:
        json.dump(CONFIG, f, indent=4)
    
    # Create datasets
    print("\nLoading datasets...")
    train_dataset = SARFloodDataset(
        data_dir=Path(CONFIG['data_dir']) / 'train',
        transform=get_train_transforms(),
        normalize=True
    )
    
    val_dataset = SARFloodDataset(
        data_dir=Path(CONFIG['data_dir']) / 'val',
        transform=get_val_transforms(),
        normalize=True
    )
    
    test_dataset = SARFloodDataset(
        data_dir=Path(CONFIG['data_dir']) / 'test',
        transform=get_val_transforms(),
        normalize=True
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=True,
        num_workers=CONFIG['num_workers'],
        pin_memory=True if device.type == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=False,
        num_workers=CONFIG['num_workers'],
        pin_memory=True if device.type == 'cuda' else False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=False,
        num_workers=CONFIG['num_workers'],
        pin_memory=True if device.type == 'cuda' else False
    )
    
    # Calculate class weights
    class_weights = calculate_class_weights(train_dataset)
    class_weights = class_weights.to(device)
    
    # Create model
    print("\nCreating model...")
    model = SARResNet18(
        pretrained=CONFIG['pretrained'],
        freeze_early_layers=CONFIG['freeze_early_layers']
    )
    model = model.to(device)
    
    # Print model info
    params = model.get_trainable_params()
    print(f"Model parameters:")
    print(f"  Total: {params['total']:,}")
    print(f"  Trainable: {params['trainable']:,}")
    print(f"  Frozen: {params['frozen']:,}")
    
    # Create loss function
    if CONFIG['use_focal_loss']:
        criterion = FocalLoss(alpha=class_weights, gamma=2.0)
        print("\nUsing Focal Loss")
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print("\nUsing Weighted Cross-Entropy Loss")
    
    print(f"Class weights: {class_weights.cpu().numpy()}")
    
    # Create optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=CONFIG['learning_rate'],
        weight_decay=CONFIG['weight_decay']
    )
    
    # Create scheduler
    if CONFIG['scheduler_type'] == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=CONFIG['num_epochs'])
    elif CONFIG['scheduler_type'] == 'step':
        scheduler = StepLR(optimizer, step_size=20, gamma=0.1)
    else:
        scheduler = None
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        save_dir=save_dir,
        num_epochs=CONFIG['num_epochs']
    )
    
    # Train
    trainer.train()
    
    # Evaluate on test set
    print("\n" + "=" * 80)
    print("EVALUATING ON TEST SET")
    print("=" * 80)
    
    # Load best model
    best_checkpoint = torch.load(save_dir / 'checkpoint_best.pth')
    model.load_state_dict(best_checkpoint['model_state_dict'])
    
    # Evaluate
    test_results = evaluate_model(model, test_loader, device, "Test")
    
    # Print results
    print(f"\nTest Accuracy: {test_results['accuracy']:.4f}")
    print(f"\nPer-Class Metrics:")
    print(f"  Non-Flooded - Precision: {test_results['precision_per_class'][0]:.4f}, "
          f"Recall: {test_results['recall_per_class'][0]:.4f}, "
          f"F1: {test_results['f1_per_class'][0]:.4f}")
    print(f"  Flooded     - Precision: {test_results['precision_per_class'][1]:.4f}, "
          f"Recall: {test_results['recall_per_class'][1]:.4f}, "
          f"F1: {test_results['f1_per_class'][1]:.4f}")
    
    print(f"\nConfusion Matrix:")
    print(f"  {test_results['confusion_matrix']}")
    
    print(f"\nClassification Report:")
    print(test_results['classification_report'])
    
    # Save test results
    with open(save_dir / 'test_results.json', 'w') as f:
        json.dump(test_results, f, indent=4)
    
    print(f"\nTest results saved to {save_dir / 'test_results.json'}")
    print("\n" + "=" * 80)
    print("ALL DONE!")
    print("=" * 80)


if __name__ == "__main__":
    main()
