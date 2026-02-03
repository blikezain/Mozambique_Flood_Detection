# -*- coding: utf-8 -*-
"""
Quick test script to verify dataset and model setup before training.
"""

import torch
from pathlib import Path

print("Testing SAR Flood Detection Pipeline...")
print("=" * 80)

# Test 1: Import modules
print("\n1. Testing imports...")
try:
    from dataset import SARFloodDataset, get_train_transforms, get_val_transforms, calculate_class_weights
    from model import SARResNet18, FocalLoss
    print("   ✓ All imports successful")
except Exception as e:
    print(f"   ✗ Import error: {e}")
    exit(1)

# Test 2: Load dataset
print("\n2. Testing dataset loading...")
try:
    data_dir = r"c:\Users\PC\Documents\Zain_data\mozambiqu flood predictor\dataset_split\train"
    train_dataset = SARFloodDataset(
        data_dir=data_dir,
        transform=get_train_transforms(),
        normalize=True
    )
    print(f"   ✓ Dataset loaded: {len(train_dataset)} samples")
    
    # Test sample loading
    image, label = train_dataset[0]
    print(f"   ✓ Sample shape: {image.shape}, Label: {label}")
    print(f"   ✓ Data type: {image.dtype}, Range: [{image.min():.3f}, {image.max():.3f}]")
except Exception as e:
    print(f"   ✗ Dataset error: {e}")
    exit(1)

# Test 3: Calculate class weights
print("\n3. Testing class weight calculation...")
try:
    weights = calculate_class_weights(train_dataset)
    print(f"   ✓ Class weights: {weights.numpy()}")
except Exception as e:
    print(f"   ✗ Class weight error: {e}")
    exit(1)

# Test 4: Create model
print("\n4. Testing model creation...")
try:
    model = SARResNet18(pretrained=False, freeze_early_layers=False)
    params = model.get_trainable_params()
    print(f"   ✓ Model created")
    print(f"   ✓ Total parameters: {params['total']:,}")
    print(f"   ✓ Trainable parameters: {params['trainable']:,}")
except Exception as e:
    print(f"   ✗ Model error: {e}")
    exit(1)

# Test 5: Forward pass
print("\n5. Testing forward pass...")
try:
    model.eval()
    with torch.no_grad():
        dummy_input = torch.randn(2, 2, 256, 256)  # batch_size=2, channels=2
        output = model(dummy_input)
    print(f"   ✓ Forward pass successful")
    print(f"   ✓ Input shape: {dummy_input.shape}")
    print(f"   ✓ Output shape: {output.shape}")
except Exception as e:
    print(f"   ✗ Forward pass error: {e}")
    exit(1)

# Test 6: Loss functions
print("\n6. Testing loss functions...")
try:
    # Weighted Cross-Entropy
    criterion_ce = torch.nn.CrossEntropyLoss(weight=weights)
    loss_ce = criterion_ce(output, torch.tensor([0, 1]))
    print(f"   ✓ Weighted CE Loss: {loss_ce.item():.4f}")
    
    # Focal Loss
    criterion_focal = FocalLoss(alpha=weights, gamma=2.0)
    loss_focal = criterion_focal(output, torch.tensor([0, 1]))
    print(f"   ✓ Focal Loss: {loss_focal.item():.4f}")
except Exception as e:
    print(f"   ✗ Loss function error: {e}")
    exit(1)

# Test 7: Check CUDA availability
print("\n7. Checking CUDA availability...")
if torch.cuda.is_available():
    print(f"   ✓ CUDA available: {torch.cuda.get_device_name(0)}")
    print(f"   ✓ CUDA version: {torch.version.cuda}")
else:
    print("   ⚠ CUDA not available, will use CPU")

print("\n" + "=" * 80)
print("ALL TESTS PASSED! ✓")
print("=" * 80)
print("\nYou can now run the training script:")
print("  python train.py")
