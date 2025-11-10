"""
AM-Softmax (Additive Angular Margin) Implementation

Reference: "CosFace: Large Margin Cosine Loss for Deep Face Recognition" 
          (Wang et al. 2018, CVPR)
Paper: https://arxiv.org/abs/1801.09414

AM-Softmax adds an angular margin in the cosine space:
- Standard softmax: exp(W_yi^T x) / sum(exp(W_j^T x))
- AM-Softmax: exp(s*(cos(θ_yi) - m)) / sum(exp(s*cos(θ_j)))

where:
- θ is the angle between feature vector and class weight
- m is the additive margin (pushes decision boundary)
- s is the scale parameter (typically 30)

For imbalanced learning:
- Fixed margin: Same m for all classes
- Frequency-adaptive: Larger m for minority classes
- Feature-adaptive: Margins based on class separability
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.nn import Parameter
import math


class AMSoftmaxLoss(nn.Module):
    """
    Additive Angular Margin Softmax Loss.
    
    Applies margins in the angular (cosine) space to create
    more discriminative features, especially for minority classes.
    """
    
    def __init__(self, in_features, num_classes, s=30.0, m=0.35):
        """
        Initialize AM-Softmax.
        
        Args:
            in_features (int): Size of input features (e.g., 2048 for ResNet-50)
            num_classes (int): Number of classes
            s (float): Scale parameter (default: 30.0)
            m (float or torch.Tensor): Margin (can be per-class)
                                       If float: same margin for all classes
                                       If tensor: per-class margins [num_classes]
        """
        super(AMSoftmaxLoss, self).__init__()
        
        self.in_features = in_features
        self.num_classes = num_classes
        self.s = s
        
        # Initialize weight parameters (L2 normalized)
        self.weight = Parameter(torch.FloatTensor(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        
        # Set margins
        if isinstance(m, (float, int)):
            # Fixed margin for all classes
            self.m = torch.tensor([m] * num_classes)
        else:
            # Per-class margins
            self.m = m
        
        self.register_buffer('m_buffer', self.m)
    
    def forward(self, input, label):
        """
        Compute AM-Softmax loss.
        
        Args:
            input (torch.Tensor): Feature vectors [batch_size, in_features]
            label (torch.Tensor): Ground truth labels [batch_size]
        
        Returns:
            torch.Tensor: Logits with margins applied [batch_size, num_classes]
        """
        # Normalize features and weights
        input_normalized = F.normalize(input, p=2, dim=1)
        weight_normalized = F.normalize(self.weight, p=2, dim=1)
        
        # Compute cosine similarity: cos(θ) = x^T w / (||x|| ||w||)
        cosine = F.linear(input_normalized, weight_normalized)
        
        # Clamp for numerical stability
        cosine = torch.clamp(cosine, -1.0, 1.0)
        
        # Create one-hot encoding of labels
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, label.view(-1, 1), 1.0)
        
        # Get margins for each sample (based on their class)
        if self.m_buffer.device != input.device:
            self.m_buffer = self.m_buffer.to(input.device)
        
        batch_margins = self.m_buffer[label].view(-1, 1)
        
        # Apply margins: subtract m from cosine of target class
        # cos(θ_yi) - m for target class, cos(θ_j) for others
        output = cosine - one_hot * batch_margins
        
        # Scale by s
        output = output * self.s
        
        return output
    
    def update_margins(self, new_margins):
        """
        Update per-class margins.
        
        Args:
            new_margins (torch.Tensor): New margins [num_classes]
        """
        self.m_buffer = new_margins.to(self.m_buffer.device)


class AMSoftmaxWithWarmup(nn.Module):
    """
    AM-Softmax with warmup schedule.
    
    Strategy:
    - Initial epochs: No margins (m=0) → learn basic representations
    - Later epochs: Apply margins → refine decision boundaries
    """
    
    def __init__(self, in_features, num_classes, s=30.0, m=0.35, warmup_epochs=3):
        super(AMSoftmaxWithWarmup, self).__init__()
        
        self.am_softmax = AMSoftmaxLoss(in_features, num_classes, s=s, m=m)
        self.warmup_epochs = warmup_epochs
        self.current_epoch = 0
        
        # Store target margins
        if isinstance(m, (float, int)):
            self.target_margins = torch.tensor([m] * num_classes)
        else:
            self.target_margins = m
    
    def set_epoch(self, epoch):
        """Set current epoch for warmup scheduling."""
        self.current_epoch = epoch
        
        if epoch < self.warmup_epochs:
            # Warmup: no margins
            self.am_softmax.update_margins(torch.zeros(self.am_softmax.num_classes))
        else:
            # Apply target margins
            self.am_softmax.update_margins(self.target_margins)
    
    def forward(self, input, label):
        """Forward pass."""
        return self.am_softmax(input, label)
    
    def is_warmup(self):
        """Check if currently in warmup phase."""
        return self.current_epoch < self.warmup_epochs


def compute_frequency_adaptive_margins(cls_num_list, base_margin=0.35, gamma=0.25, 
                                       min_margin=0.1, max_margin=0.5):
    """
    Compute frequency-adaptive margins.
    
    Formula: m_i = base_margin / (freq_i^gamma)
    
    More frequent classes → smaller margins
    Less frequent classes → larger margins
    
    Args:
        cls_num_list (list): Number of samples per class
        base_margin (float): Base margin value
        gamma (float): Exponent for frequency (typical: 0.25)
        min_margin (float): Minimum margin (clamp)
        max_margin (float): Maximum margin (clamp)
    
    Returns:
        torch.Tensor: Per-class margins [num_classes]
    """
    cls_num_array = np.array(cls_num_list)
    
    # Normalize frequencies to [0, 1]
    freq_normalized = cls_num_array / cls_num_array.max()
    
    # Compute margins: inverse of frequency to power gamma
    margins = base_margin / np.power(freq_normalized, gamma)
    
    # Clamp to valid range
    margins = np.clip(margins, min_margin, max_margin)
    
    return torch.FloatTensor(margins)


def compute_feature_adaptive_margins(model, train_loader, num_classes, device='cuda',
                                     base_margin=0.35, num_batches=50):
    """
    Compute feature-adaptive margins based on class separability.
    
    Strategy:
    1. Extract features for each class
    2. Compute intra-class variance (compactness)
    3. Compute inter-class distance (separability)
    4. Set margin based on ratio: larger margin for less separable classes
    
    Args:
        model: Trained model with feature extraction
        train_loader: Training data loader
        num_classes: Number of classes
        device: Device to use
        base_margin: Base margin value
        num_batches: Number of batches to process (for efficiency)
    
    Returns:
        torch.Tensor: Per-class margins [num_classes]
    """
    model.eval()
    
    # Collect features and labels
    class_features = {i: [] for i in range(num_classes)}
    
    with torch.no_grad():
        batch_count = 0
        for images, labels in train_loader:
            if batch_count >= num_batches:
                break
            
            images = images.to(device)
            features = model.get_features(images)  # [batch_size, feature_dim]
            
            for feat, label in zip(features, labels):
                class_features[label.item()].append(feat.cpu())
            
            batch_count += 1
    
    # Compute class centers and variances
    class_centers = []
    intra_variances = []
    
    for i in range(num_classes):
        if len(class_features[i]) == 0:
            # No samples for this class (shouldn't happen)
            class_centers.append(torch.zeros(model.feature_dim))
            intra_variances.append(1.0)
            continue
        
        # Stack features for this class
        feats = torch.stack(class_features[i])  # [num_samples, feature_dim]
        
        # Compute center (mean)
        center = feats.mean(dim=0)
        class_centers.append(center)
        
        # Compute intra-class variance
        variance = ((feats - center) ** 2).sum(dim=1).mean().item()
        intra_variances.append(variance)
    
    class_centers = torch.stack(class_centers)  # [num_classes, feature_dim]
    
    # Compute minimum inter-class distance for each class
    min_inter_distances = []
    
    for i in range(num_classes):
        # Compute distances to all other classes
        distances = []
        for j in range(num_classes):
            if i != j:
                dist = ((class_centers[i] - class_centers[j]) ** 2).sum().item()
                distances.append(dist)
        
        # Take minimum distance
        min_dist = min(distances) if distances else 1.0
        min_inter_distances.append(min_dist)
    
    # Compute margins: larger margin for classes with low separability
    # separability = min_inter_distance / intra_variance
    margins = []
    for i in range(num_classes):
        separability = min_inter_distances[i] / (intra_variances[i] + 1e-6)
        # Inverse relationship: low separability → large margin
        margin = base_margin / (separability + 1e-6)
        margins.append(margin)
    
    margins = np.array(margins)
    
    # Normalize and clamp
    margins = margins / margins.max() * base_margin
    margins = np.clip(margins, 0.1, 0.5)
    
    return torch.FloatTensor(margins)


def test_am_softmax():
    """Test AM-Softmax implementation."""
    print("\n" + "="*70)
    print("AM-SOFTMAX IMPLEMENTATION TEST")
    print("="*70)
    
    # Setup
    batch_size = 8
    in_features = 512
    num_classes = 10
    
    # Create dummy features and labels
    features = torch.randn(batch_size, in_features, requires_grad=True)
    labels = torch.randint(0, num_classes, (batch_size,))
    
    print(f"\nInput features shape: {features.shape}")
    print(f"Labels: {labels.tolist()}")
    
    # Test 1: Fixed margin
    print("\n" + "-"*70)
    print("Test 1: Fixed Margin (m=0.35 for all classes)")
    print("-"*70)
    
    criterion = AMSoftmaxLoss(in_features, num_classes, s=30.0, m=0.35)
    logits = criterion(features, labels)
    loss = F.cross_entropy(logits, labels)
    
    print(f"Logits shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")
    
    # Test backward
    loss.backward()
    print(f"✓ Backward pass successful")
    print(f"✓ Gradient norm: {features.grad.norm().item():.4f}")
    
    # Test 2: Per-class margins
    print("\n" + "-"*70)
    print("Test 2: Per-Class Margins (adaptive)")
    print("-"*70)
    
    # Simulate imbalanced class distribution
    cls_num_list = [5000, 3000, 2000, 1500, 1000, 500, 500, 250, 250, 250]
    
    # Compute frequency-adaptive margins
    margins = compute_frequency_adaptive_margins(cls_num_list, base_margin=0.35)
    
    print("\nFrequency-Adaptive Margins:")
    for i, (count, margin) in enumerate(zip(cls_num_list, margins)):
        marker = " ← MINORITY" if count < 500 else ""
        print(f"  Class {i}: {count:4d} samples → margin = {margin:.3f}{marker}")
    
    # Create criterion with adaptive margins
    features.grad = None  # Reset gradients
    criterion_adaptive = AMSoftmaxLoss(in_features, num_classes, s=30.0, m=margins)
    logits_adaptive = criterion_adaptive(features, labels)
    loss_adaptive = F.cross_entropy(logits_adaptive, labels)
    
    print(f"\nLoss (adaptive margins): {loss_adaptive.item():.4f}")
    print(f"Loss (fixed margins):    {loss.item():.4f}")
    
    # Test 3: Warmup schedule
    print("\n" + "-"*70)
    print("Test 3: Warmup Schedule")
    print("-"*70)
    
    criterion_warmup = AMSoftmaxWithWarmup(
        in_features, num_classes, s=30.0, m=0.35, warmup_epochs=3
    )
    
    print(f"Warmup epochs: {criterion_warmup.warmup_epochs}")
    print("\nMargins per epoch:")
    
    for epoch in range(5):
        criterion_warmup.set_epoch(epoch)
        is_warmup = criterion_warmup.is_warmup()
        phase = "WARMUP" if is_warmup else "MARGIN"
        
        logits_warmup = criterion_warmup(features, labels)
        loss_warmup = F.cross_entropy(logits_warmup, labels)
        
        print(f"  Epoch {epoch}: {phase:8s} | Loss = {loss_warmup.item():.4f}")
    
    # Test 4: Compare to standard softmax
    print("\n" + "-"*70)
    print("Test 4: Comparison to Standard Softmax")
    print("-"*70)
    
    # Standard softmax (using same weight matrix for fair comparison)
    weight_normalized = F.normalize(criterion.weight, p=2, dim=1)
    features_normalized = F.normalize(features, p=2, dim=1)
    logits_standard = F.linear(features_normalized, weight_normalized) * 30.0
    loss_standard = F.cross_entropy(logits_standard, labels)
    
    print(f"Standard Softmax Loss: {loss_standard.item():.4f}")
    print(f"AM-Softmax Loss:       {loss.item():.4f}")
    print(f"Difference:            {(loss.item() - loss_standard.item()):.4f}")
    
    print("\n" + "="*70)
    print("AM-SOFTMAX TEST COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    test_am_softmax()
