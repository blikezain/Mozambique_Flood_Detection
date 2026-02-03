# -*- coding: utf-8 -*-
"""
Custom PyTorch Dataset for Sentinel-1 SAR Flood Detection

Loads .npz files containing 2-channel SAR data (VV + VH) for binary flood classification.
"""

import torch
from torch.utils.data import Dataset
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Callable
import albumentations as A
from albumentations.pytorch import ToTensorV2


class SARFloodDataset(Dataset):
    """
    PyTorch Dataset for Sentinel-1 SAR flood detection.
    
    Each sample is a .npz file containing 2-channel data (VV + VH).
    Labels: 0 = non-flooded, 1 = flooded
    """
    
    def __init__(
        self,
        data_dir: str,
        transform: Optional[Callable] = None,
        normalize: bool = True
    ):
        """
        Initialize the dataset.
        
        Args:
            data_dir: Path to directory containing flooded/ and non_flooded/ subdirectories
            transform: Albumentations transform pipeline
            normalize: Whether to normalize the data
        """
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.normalize = normalize
        
        # Collect all file paths and labels
        self.samples = []
        
        # Load flooded samples (label = 1)
        flooded_dir = self.data_dir / "flooded"
        if flooded_dir.exists():
            for npz_file in sorted(flooded_dir.glob("*.npz")):
                self.samples.append((npz_file, 1))
        
        # Load non-flooded samples (label = 0)
        non_flooded_dir = self.data_dir / "non_flooded"
        if non_flooded_dir.exists():
            for npz_file in sorted(non_flooded_dir.glob("*.npz")):
                self.samples.append((npz_file, 0))
        
        print(f"Loaded {len(self.samples)} samples from {data_dir}")
        print(f"  Flooded: {sum(1 for _, label in self.samples if label == 1)}")
        print(f"  Non-flooded: {sum(1 for _, label in self.samples if label == 0)}")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Get a sample from the dataset.
        
        Args:
            idx: Index of the sample
            
        Returns:
            Tuple of (image_tensor, label)
            - image_tensor: shape (2, H, W) - VV and VH channels
            - label: 0 or 1
        """
        file_path, label = self.samples[idx]
        
        # Load .npz file
        data = np.load(file_path)
        
        # Extract the array - data is stored with key 'combined' in shape (H, W, 2)
        if 'combined' in data:
            image = data['combined']  # Shape: (H, W, 2)
        elif 'data' in data:
            image = data['data']
        else:
            # Get the first array in the npz file
            image = data[list(data.keys())[0]]
        
        # Ensure we have the right shape
        # If shape is (H, W, 2), it's already correct
        # If shape is (2, H, W), transpose it
        if len(image.shape) == 3:
            if image.shape[2] == 2:
                # Already in (H, W, 2) format - correct!
                pass
            elif image.shape[0] == 2:
                # In (2, H, W) format - transpose to (H, W, 2)
                image = np.transpose(image, (1, 2, 0))
            else:
                raise ValueError(f"Expected 2 channels, got shape {image.shape} in {file_path}")
        else:
            raise ValueError(f"Expected 3D array, got shape {image.shape} in {file_path}")
        
        # Now image is guaranteed to be (H, W, 2)
        
        # Normalize if requested
        if self.normalize:
            # Normalize each channel independently
            for c in range(image.shape[2]):
                channel = image[:, :, c]
                mean = np.mean(channel)
                std = np.std(channel)
                if std > 0:
                    image[:, :, c] = (channel - mean) / std
        
        # Apply transformations
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        else:
            # Convert to tensor manually if no transform
            image = torch.from_numpy(image).float()
            image = image.permute(2, 0, 1)  # (H, W, 2) -> (2, H, W)
        
        return image, label
    
    def get_class_distribution(self) -> dict:
        """
        Get the distribution of classes in the dataset.
        
        Returns:
            Dictionary with class counts
        """
        labels = [label for _, label in self.samples]
        return {
            'non_flooded': labels.count(0),
            'flooded': labels.count(1),
            'total': len(labels)
        }


def get_train_transforms(image_size: Optional[Tuple[int, int]] = (512, 512)) -> A.Compose:
    """
    Get training augmentation pipeline.
    
    Args:
        image_size: Optional (H, W) to resize to. Default: (512, 512)
        
    Returns:
        Albumentations transform pipeline
    """
    transforms = []
    
    # Resize to standard size (required for batching)
    if image_size:
        transforms.append(A.Resize(height=image_size[0], width=image_size[1]))
    
    # Geometric augmentations
    transforms.extend([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.ShiftScaleRotate(
            shift_limit=0.05,
            scale_limit=0.05,
            rotate_limit=0,
            p=0.3,
            border_mode=0
        ),
    ])
    
    # Intensity augmentations (mild, applied to both channels)
    transforms.extend([
        A.RandomBrightnessContrast(
            brightness_limit=0.05,
            contrast_limit=0.05,
            p=0.3
        ),
    ])
    
    # Convert to tensor
    transforms.append(ToTensorV2())
    
    return A.Compose(transforms)


def get_val_transforms(image_size: Optional[Tuple[int, int]] = (512, 512)) -> A.Compose:
    """
    Get validation/test transform pipeline (no augmentation).
    
    Args:
        image_size: Optional (H, W) to resize to. Default: (512, 512)
        
    Returns:
        Albumentations transform pipeline
    """
    transforms = []
    
    # Resize to standard size (required for batching)
    if image_size:
        transforms.append(A.Resize(height=image_size[0], width=image_size[1]))
    
    # Convert to tensor
    transforms.append(ToTensorV2())
    
    return A.Compose(transforms)


def calculate_class_weights(dataset: SARFloodDataset) -> torch.Tensor:
    """
    Calculate class weights for weighted loss.
    
    Args:
        dataset: SARFloodDataset instance
        
    Returns:
        Tensor of class weights [weight_class_0, weight_class_1]
    """
    dist = dataset.get_class_distribution()
    total = dist['total']
    
    # Calculate weights as inverse frequency
    weight_non_flooded = total / (2 * dist['non_flooded'])
    weight_flooded = total / (2 * dist['flooded'])
    
    weights = torch.tensor([weight_non_flooded, weight_flooded], dtype=torch.float32)
    
    print(f"\nClass weights calculated:")
    print(f"  Non-flooded (class 0): {weight_non_flooded:.3f}")
    print(f"  Flooded (class 1): {weight_flooded:.3f}")
    
    return weights


if __name__ == "__main__":
    # Test the dataset loader
    print("Testing SARFloodDataset...")
    
    # Test on training data
    train_dataset = SARFloodDataset(
        data_dir=r"c:\Users\PC\Documents\Zain_data\mozambiqu flood predictor\dataset_split\train",
        transform=get_train_transforms(),
        normalize=True
    )
    
    # Get a sample
    image, label = train_dataset[0]
    print(f"\nSample shape: {image.shape}")
    print(f"Sample label: {label}")
    print(f"Sample dtype: {image.dtype}")
    print(f"Sample range: [{image.min():.3f}, {image.max():.3f}]")
    
    # Calculate class weights
    weights = calculate_class_weights(train_dataset)
    
    # Test validation dataset
    val_dataset = SARFloodDataset(
        data_dir=r"c:\Users\PC\Documents\Zain_data\mozambiqu flood predictor\dataset_split\val",
        transform=get_val_transforms(),
        normalize=True
    )
    
    print("\nDataset loader test completed successfully!")
