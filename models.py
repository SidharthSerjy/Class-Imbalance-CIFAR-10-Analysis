"""
Model architectures for CIFAR-10 classification.

Provides ResNet models adapted for small 32x32 images:
- ResNet-50 with ImageNet pretraining
- ResNet-18 (lighter alternative)
- Modified architecture for CIFAR-10 (3x3 conv, no maxpool)
"""

import torch
import torch.nn as nn
import torchvision.models as models


class ResNet50CIFAR(nn.Module):
    """
    ResNet-50 adapted for CIFAR-10 (32x32 images).
    
    Modifications from standard ImageNet ResNet-50:
    - First conv: 3x3 kernel instead of 7x7
    - No max pooling after first conv
    - Optional dropout before final layer
    - Can use ImageNet pretrained weights
    """
    
    def __init__(self, num_classes=10, pretrained=True, dropout=0.0):
        """
        Initialize ResNet-50 for CIFAR-10.
        
        Args:
            num_classes (int): Number of output classes
            pretrained (bool): Use ImageNet pretrained weights
            dropout (float): Dropout probability before final layer
        """
        super(ResNet50CIFAR, self).__init__()
        
        # Load pretrained ResNet-50
        if pretrained:
            self.backbone = models.resnet50(pretrained=True)
        else:
            self.backbone = models.resnet50(pretrained=False)
        
        # Modify first conv layer for CIFAR-10 (32x32 images)
        # Original: 7x7 conv with stride 2
        # Modified: 3x3 conv with stride 1
        self.backbone.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        
        # Remove max pooling (too aggressive for 32x32 images)
        self.backbone.maxpool = nn.Identity()
        
        # Get feature dimension
        self.feature_dim = self.backbone.fc.in_features
        
        # Replace final FC layer
        self.backbone.fc = nn.Identity()
        
        # Optional dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
        # Final classifier
        self.fc = nn.Linear(self.feature_dim, num_classes)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x (torch.Tensor): Input images [batch_size, 3, 32, 32]
        
        Returns:
            torch.Tensor: Logits [batch_size, num_classes]
        """
        # Extract features
        features = self.backbone(x)  # [batch_size, 2048]
        
        # Dropout
        features = self.dropout(features)
        
        # Classify
        logits = self.fc(features)
        
        return logits
    
    def get_features(self, x):
        """
        Extract feature representations (before final FC).
        
        Useful for visualization (e.g., t-SNE).
        
        Args:
            x (torch.Tensor): Input images [batch_size, 3, 32, 32]
        
        Returns:
            torch.Tensor: Features [batch_size, 2048]
        """
        with torch.no_grad():
            features = self.backbone(x)
        return features


class ResNet18CIFAR(nn.Module):
    """
    ResNet-18 adapted for CIFAR-10 (lighter alternative to ResNet-50).
    
    Same modifications as ResNet-50:
    - First conv: 3x3 kernel
    - No max pooling
    - Optional dropout
    """
    
    def __init__(self, num_classes=10, pretrained=True, dropout=0.0):
        """
        Initialize ResNet-18 for CIFAR-10.
        
        Args:
            num_classes (int): Number of output classes
            pretrained (bool): Use ImageNet pretrained weights
            dropout (float): Dropout probability before final layer
        """
        super(ResNet18CIFAR, self).__init__()
        
        # Load pretrained ResNet-18
        if pretrained:
            self.backbone = models.resnet18(pretrained=True)
        else:
            self.backbone = models.resnet18(pretrained=False)
        
        # Modify first conv layer for CIFAR-10
        self.backbone.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        
        # Remove max pooling
        self.backbone.maxpool = nn.Identity()
        
        # Get feature dimension
        self.feature_dim = self.backbone.fc.in_features
        
        # Replace final FC layer
        self.backbone.fc = nn.Identity()
        
        # Optional dropout
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        
        # Final classifier
        self.fc = nn.Linear(self.feature_dim, num_classes)
    
    def forward(self, x):
        """Forward pass."""
        features = self.backbone(x)  # [batch_size, 512]
        features = self.dropout(features)
        logits = self.fc(features)
        return logits
    
    def get_features(self, x):
        """Extract feature representations."""
        with torch.no_grad():
            features = self.backbone(x)
        return features


def count_parameters(model):
    """
    Count model parameters.
    
    Args:
        model (nn.Module): PyTorch model
    
    Returns:
        dict: Parameter counts
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': total_params - trainable_params
    }


def freeze_backbone(model, freeze=True):
    """
    Freeze/unfreeze backbone parameters.
    
    Useful for transfer learning: freeze backbone and only train final layer.
    
    Args:
        model (ResNet50CIFAR or ResNet18CIFAR): Model
        freeze (bool): Whether to freeze backbone
    """
    for param in model.backbone.parameters():
        param.requires_grad = not freeze
    
    # Always keep final layer trainable
    for param in model.fc.parameters():
        param.requires_grad = True
    
    if freeze:
        print("✓ Backbone frozen (only final layer trainable)")
    else:
        print("✓ Backbone unfrozen (all parameters trainable)")


# Example usage
if __name__ == "__main__":
    # Create models
    print("\n" + "="*70)
    print("ResNet-50 CIFAR-10")
    print("="*70)
    
    model_50 = ResNet50CIFAR(num_classes=10, pretrained=True, dropout=0.2)
    params_50 = count_parameters(model_50)
    
    print(f"\nTotal parameters: {params_50['total']:,}")
    print(f"Trainable parameters: {params_50['trainable']:,}")
    
    # Test forward pass
    x = torch.randn(4, 3, 32, 32)
    out = model_50(x)
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    
    # Test feature extraction
    features = model_50.get_features(x)
    print(f"Features shape: {features.shape}")
    
    print("\n" + "="*70)
    print("ResNet-18 CIFAR-10")
    print("="*70)
    
    model_18 = ResNet18CIFAR(num_classes=10, pretrained=True, dropout=0.2)
    params_18 = count_parameters(model_18)
    
    print(f"\nTotal parameters: {params_18['total']:,}")
    print(f"Trainable parameters: {params_18['trainable']:,}")
    
    out = model_18(x)
    print(f"\nInput shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    
    features = model_18.get_features(x)
    print(f"Features shape: {features.shape}")
    
    # Test freezing
    print("\n" + "="*70)
    print("Freezing Backbone")
    print("="*70)
    
    freeze_backbone(model_50, freeze=True)
    params_frozen = count_parameters(model_50)
    print(f"Trainable parameters: {params_frozen['trainable']:,}")
