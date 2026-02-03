# -*- coding: utf-8 -*-
"""
Generate Confusion Matrix for SAR Flood Detection Model

Evaluates the trained model on the test set and generates a confusion matrix visualization.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, f1_score, recall_score, precision_score
from tqdm import tqdm

# Import from project
from model import SARResNet18
from dataset import SARFloodDataset, get_val_transforms


def evaluate_model(model, dataloader, device):
    """
    Evaluate model and return predictions and true labels.
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Evaluating"):
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    return np.array(all_preds), np.array(all_labels)


def plot_confusion_matrix(y_true, y_pred, save_path):
    """
    Create and save confusion matrix visualization.
    """
    cm = confusion_matrix(y_true, y_pred)
    
    # Create figure with two subplots - raw counts and normalized
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    class_names = ['Non-Flooded', 'Flooded']
    
    # Plot 1: Raw counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                ax=axes[0], annot_kws={'size': 16})
    axes[0].set_xlabel('Predicted Label', fontsize=12)
    axes[0].set_ylabel('True Label', fontsize=12)
    axes[0].set_title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold')
    
    # Plot 2: Normalized (percentages)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    sns.heatmap(cm_normalized, annot=True, fmt='.1f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                ax=axes[1], annot_kws={'size': 16})
    axes[1].set_xlabel('Predicted Label', fontsize=12)
    axes[1].set_ylabel('True Label', fontsize=12)
    axes[1].set_title('Confusion Matrix (Percentage %)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\nConfusion matrix saved to: {save_path}")
    
    return cm


def main():
    # Configuration
    PROJECT_DIR = Path(r"c:\Users\PC\Documents\Zain_data\mozambiqu flood predictor resnet 18 old")
    CHECKPOINT_PATH = PROJECT_DIR / "checkpoints" / "checkpoint_best.pth"
    TEST_DATA_DIR = PROJECT_DIR / "dataset_split" / "test"
    OUTPUT_PATH = PROJECT_DIR / "confusion_matrix.png"
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    print("\nLoading model...")
    model = SARResNet18(pretrained=False, freeze_early_layers=False, num_classes=2)
    
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded from: {CHECKPOINT_PATH}")
    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"Best validation accuracy: {checkpoint.get('best_val_acc', 'N/A'):.4f}" if 'best_val_acc' in checkpoint else "")
    
    # Load test dataset
    print("\nLoading test dataset...")
    test_dataset = SARFloodDataset(
        data_dir=str(TEST_DATA_DIR),
        transform=get_val_transforms(image_size=(512, 512)),
        normalize=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=8,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )
    
    # Evaluate model
    print("\nEvaluating model on test set...")
    y_pred, y_true = evaluate_model(model, test_loader, device)
    
    # Generate confusion matrix
    print("\nGenerating confusion matrix...")
    cm = plot_confusion_matrix(y_true, y_pred, OUTPUT_PATH)
    
    # Print detailed metrics
    print("\n" + "="*60)
    print("EVALUATION METRICS")
    print("="*60)
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    
    print(f"\nOverall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Weighted Precision: {precision:.4f}")
    print(f"Weighted Recall: {recall:.4f}")
    print(f"Weighted F1-Score: {f1:.4f}")
    
    print("\n" + "-"*60)
    print("Classification Report:")
    print("-"*60)
    print(classification_report(y_true, y_pred, target_names=['Non-Flooded', 'Flooded']))
    
    print("\n" + "-"*60)
    print("Confusion Matrix (Raw):")
    print("-"*60)
    print(f"                 Predicted")
    print(f"                 Non-Flood  Flooded")
    print(f"True Non-Flood     {cm[0,0]:4d}      {cm[0,1]:4d}")
    print(f"True Flooded       {cm[1,0]:4d}      {cm[1,1]:4d}")
    
    print("\n" + "="*60)
    print(f"Confusion matrix image saved to:\n{OUTPUT_PATH}")
    print("="*60)


if __name__ == "__main__":
    main()
