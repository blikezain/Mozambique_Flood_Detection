# -*- coding: utf-8 -*-
"""
ResNet-18 Model for SAR Flood Detection

Modified ResNet-18 to accept 2-channel input (VV + VH) for binary classification.
"""

import torch
import torch.nn as nn
from torchvision import models
from typing import Optional


class SARResNet18(nn.Module):
    """
    ResNet-18 adapted for 2-channel SAR input (VV + VH).
    
    Modifications:
    - First conv layer accepts 2 channels instead of 3
    - Final FC layer outputs 2 classes (flooded/non-flooded)
    - Optional layer freezing for transfer learning
    """
    
    def __init__(
        self,
        pretrained: bool = False,
        freeze_early_layers: bool = False,
        num_classes: int = 2
    ):
        """
        Initialize the model.
        
        Args:
            pretrained: Whether to use ImageNet pretrained weights (will be adapted)
            freeze_early_layers: Whether to freeze conv1, layer1, layer2
            num_classes: Number of output classes (default: 2)
        """
        super(SARResNet18, self).__init__()
        
        # Load base ResNet-18
        if pretrained:
            self.resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        else:
            self.resnet = models.resnet18(weights=None)
        
        # Modify first conv layer for 2-channel input
        original_conv1 = self.resnet.conv1
        self.resnet.conv1 = nn.Conv2d(
            in_channels=2,  # VV + VH
            out_channels=original_conv1.out_channels,
            kernel_size=original_conv1.kernel_size,
            stride=original_conv1.stride,
            padding=original_conv1.padding,
            bias=False
        )
        
        # Initialize new conv1 weights
        if pretrained:
            # Average the RGB weights to initialize 2-channel weights
            with torch.no_grad():
                # Take mean of RGB channels for initialization
                self.resnet.conv1.weight[:, :2, :, :] = original_conv1.weight[:, :2, :, :].clone()
        else:
            # Random initialization
            nn.init.kaiming_normal_(self.resnet.conv1.weight, mode='fan_out', nonlinearity='relu')
        
        # Modify final FC layer for binary classification
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_features, num_classes)
        
        # Freeze early layers if requested
        if freeze_early_layers:
            self._freeze_early_layers()
    
    def _freeze_early_layers(self):
        """
        Freeze conv1, layer1, and layer2.
        Keep layer3, layer4, and fc trainable.
        """
        # Freeze conv1
        for param in self.resnet.conv1.parameters():
            param.requires_grad = False
        
        # Freeze bn1
        for param in self.resnet.bn1.parameters():
            param.requires_grad = False
        
        # Freeze layer1
        for param in self.resnet.layer1.parameters():
            param.requires_grad = False
        
        # Freeze layer2
        for param in self.resnet.layer2.parameters():
            param.requires_grad = False
        
        print("Frozen layers: conv1, bn1, layer1, layer2")
        print("Trainable layers: layer3, layer4, fc")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch_size, 2, H, W)
            
        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        return self.resnet(x)
    
    def get_trainable_params(self):
        """
        Get count of trainable parameters.
        
        Returns:
            Dictionary with parameter counts
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'total': total_params,
            'trainable': trainable_params,
            'frozen': total_params - trainable_params
        }


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """
    
    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = 'mean'
    ):
        """
        Initialize Focal Loss.
        
        Args:
            alpha: Class weights tensor of shape (num_classes,)
            gamma: Focusing parameter (default: 2.0)
            reduction: 'mean', 'sum', or 'none'
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss.
        
        Args:
            inputs: Predicted logits (batch_size, num_classes)
            targets: Ground truth labels (batch_size,)
            
        Returns:
            Focal loss value
        """
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        p_t = torch.exp(-ce_loss)
        focal_loss = (1 - p_t) ** self.gamma * ce_loss
        
        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


if __name__ == "__main__":
    # Test the model
    print("Testing SARResNet18...")
    
    # Create model without pretrained weights
    model = SARResNet18(pretrained=False, freeze_early_layers=False)
    
    # Print parameter counts
    params = model.get_trainable_params()
    print(f"\nModel parameters:")
    print(f"  Total: {params['total']:,}")
    print(f"  Trainable: {params['trainable']:,}")
    print(f"  Frozen: {params['frozen']:,}")
    
    # Test forward pass
    batch_size = 4
    channels = 2
    height, width = 256, 256
    
    dummy_input = torch.randn(batch_size, channels, height, width)
    output = model(dummy_input)
    
    print(f"\nInput shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Expected output shape: ({batch_size}, 2)")
    
    # Test with frozen layers
    print("\n" + "="*50)
    print("Testing with frozen early layers...")
    model_frozen = SARResNet18(pretrained=False, freeze_early_layers=True)
    params_frozen = model_frozen.get_trainable_params()
    print(f"\nModel parameters (with frozen layers):")
    print(f"  Total: {params_frozen['total']:,}")
    print(f"  Trainable: {params_frozen['trainable']:,}")
    print(f"  Frozen: {params_frozen['frozen']:,}")
    
    # Test Focal Loss
    print("\n" + "="*50)
    print("Testing Focal Loss...")
    alpha = torch.tensor([1.43, 3.35])
    focal_loss = FocalLoss(alpha=alpha, gamma=2.0)
    
    dummy_logits = torch.randn(batch_size, 2)
    dummy_targets = torch.tensor([0, 1, 1, 0])
    
    loss = focal_loss(dummy_logits, dummy_targets)
    print(f"Focal loss: {loss.item():.4f}")
    
    print("\nModel test completed successfully!")
