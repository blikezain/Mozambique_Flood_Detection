# SAR Flood Detection with ResNet-18

Binary flood detection using Sentinel-1 SAR imagery (VV + VH channels) and ResNet-18 deep learning model.

## Dataset

- **Format**: `.npz` files with 2-channel arrays (VV + VH polarization)
- **Classes**: Flooded (1) / Non-flooded (0)
- **Split**: Train (70.7%) / Val (12.1%) / Test (17.2%)
- **Total Images**: 1,011

### Directory Structure
```
dataset_split/
├── train/
│   ├── flooded/        (506 images)
│   └── non_flooded/    (209 images)
├── val/
│   ├── flooded/        (83 images)
│   └── non_flooded/    (39 images)
└── test/
    ├── flooded/        (123 images)
    └── non_flooded/    (51 images)
```

## Model Architecture

- **Base**: ResNet-18
- **Input**: 2 channels (VV + VH)
- **Output**: 2 classes (binary classification)
- **Modifications**:
  - First conv layer adapted for 2-channel input
  - Final FC layer outputs 2 logits
  - Optional layer freezing for transfer learning

## Training Configuration

### Loss Function
- **Primary**: Weighted Cross-Entropy
  - Non-flooded weight: 3.35
  - Flooded weight: 1.43
- **Alternative**: Focal Loss (gamma=2.0)

### Augmentation (Training Only)
- Horizontal flip (p=0.5)
- Vertical flip (p=0.5)
- Random shift/scale (±5%)
- Mild brightness/contrast adjustment (±5%)

### Hyperparameters
- **Optimizer**: Adam
- **Learning Rate**: 1e-4
- **Batch Size**: 16
- **Epochs**: 50
- **Scheduler**: Cosine Annealing
- **Weight Decay**: 1e-4

## Installation

```bash
pip install -r requirements.txt
```

### Requirements
- PyTorch >= 2.0.0
- torchvision >= 0.15.0
- albumentations >= 1.3.0
- numpy, matplotlib, scikit-learn, tqdm

## Usage

### 1. Test Setup
Verify all components before training:
```bash
python test_setup.py
```

### 2. Train Model
Start training with default configuration:
```bash
python train.py
```

### 3. Monitor Training
Training progress includes:
- Real-time loss and accuracy metrics
- Validation metrics per epoch
- Automatic checkpoint saving
- Training curves visualization

### 4. Outputs

Training generates:
```
checkpoints/
├── config.json                 # Training configuration
├── checkpoint_best.pth         # Best model (highest val F1)
├── checkpoint_latest.pth       # Latest checkpoint
├── training_history.json       # All metrics per epoch
├── training_curves.png         # Loss/accuracy plots
└── test_results.json          # Final test set evaluation
```

## Evaluation Metrics

The model is evaluated using:
- **Accuracy**: Overall classification accuracy
- **Precision**: Per-class precision
- **Recall**: Per-class recall (especially important for flooded class)
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Detailed classification breakdown

## Files

- `dataset.py` - Custom PyTorch dataset loader for SAR .npz files
- `model.py` - ResNet-18 model adapted for 2-channel input + Focal Loss
- `train.py` - Main training script with metrics tracking
- `test_setup.py` - Verification script for setup testing
- `requirements.txt` - Python dependencies

## Customization

### Modify Training Configuration

Edit `train.py` CONFIG dictionary:
```python
CONFIG = {
    'batch_size': 16,           # Adjust based on GPU memory
    'num_epochs': 50,           # Training duration
    'learning_rate': 1e-4,      # Learning rate
    'pretrained': False,        # Use ImageNet weights
    'freeze_early_layers': False,  # Freeze conv1, layer1, layer2
    'use_focal_loss': False,    # Use Focal Loss instead of CE
    'scheduler_type': 'cosine', # 'cosine' or 'step'
}
```

### Use Pretrained Weights
```python
CONFIG['pretrained'] = True
CONFIG['freeze_early_layers'] = True  # Fine-tune only later layers
```

### Use Focal Loss
```python
CONFIG['use_focal_loss'] = True  # Better for severe class imbalance
```

## Class Weights

Calculated from training set distribution:
- **Non-flooded (class 0)**: 3.35
- **Flooded (class 1)**: 1.43

These weights compensate for the ~70:30 class imbalance.

## Reproducibility

- Fixed random seed (42) for consistent results
- Deterministic operations where possible
- All hyperparameters logged in `config.json`

## Notes

- **Input normalization**: Each channel normalized independently (z-score)
- **Augmentation**: Applied only during training, not validation/test
- **Checkpointing**: Best model saved based on validation F1-score
- **Early stopping**: Monitor validation metrics to prevent overfitting

## Expected Performance

Target metrics (to be achieved through training):
- Validation Accuracy: > 85%
- Flooded Class Recall: > 80% (minimize false negatives)
- Overall F1-Score: > 0.85

## Troubleshooting

### Out of Memory
- Reduce `batch_size` in CONFIG
- Reduce `num_workers` in DataLoader

### Slow Training
- Increase `num_workers` for faster data loading
- Use GPU if available (CUDA)
- Reduce image size (add resize in transforms)

### Poor Performance
- Try pretrained weights: `pretrained=True`
- Experiment with Focal Loss: `use_focal_loss=True`
- Adjust learning rate
- Increase epochs
- Check data quality and distribution
