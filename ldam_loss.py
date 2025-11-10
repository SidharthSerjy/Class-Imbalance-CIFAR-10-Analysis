"""
LDAM Loss (Label-Distribution-Aware Margin) Implementation

Reference: "Learning Imbalanced Datasets with Label-Distribution-Aware Margin Loss" 
          (Cao et al. 2019, NeurIPS)
Paper: https://arxiv.org/abs/1906.07413

LDAM introduces class-dependent margins in the loss function:
- Minority classes get LARGER margins (harder decision boundary)
- Majority classes get SMALLER margins (easier decision boundary)

Margin formula:
m_i = C / n_i^(1/4)

where:
- m_i is the margin for class i
- n_i is the number of training samples in class i
- C is a scaling constant (max_margin parameter)

Combined with Deferred Re-weighting (DRW):
- Initial epochs: Uniform weights (let model learn representations)
- Later epochs: Inverse frequency weights (correct for imbalance)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class LDAMLoss(nn.Module):
    """
    LDAM Loss with optional Deferred Re-weighting.
    
    Key features:
    - Class-dependent margins based on sample frequency
    - Minority classes get larger margins (harder to classify correctly)
    - Can be combined with deferred re-weighting schedule
    """
    
    def __init__(self, cls_num_list, max_m=0.5, s=30, weight=None):
        """
        Initialize LDAM Loss.
        
        Args:
            cls_num_list (list or array): Number of samples per class [num_classes]
            max_m (float): Maximum margin (C in the formula, default: 0.5)
            s (float): Scale parameter (default: 30)
            weight (torch.Tensor or None): Class weights for DRW [num_classes]
        """
        super(LDAMLoss, self).__init__()
        
        # Compute margins: m_i = max_m / n_i^(1/4)
        m_list = 1.0 / np.sqrt(np.sqrt(cls_num_list))
        m_list = m_list * (max_m / np.max(m_list))  # Scale to max_m
        m_list = torch.FloatTensor(m_list)
        
        self.m_list = m_list
        self.s = s  # Scale parameter
        self.weight = weight  # Class weights (for DRW)
    
    def forward(self, x, target):
        """
        Compute LDAM loss.
        
        Args:
            x (torch.Tensor): Logits from model [batch_size, num_classes]
            target (torch.Tensor): Ground truth labels [batch_size]
        
        Returns:
            torch.Tensor: LDAM loss value
        """
        # Move margins to same device as input
        if self.m_list.device != x.device:
            self.m_list = self.m_list.to(x.device)
        
        # Get margins for each sample based on their class
        index = torch.zeros_like(x, dtype=torch.uint8)
        index.scatter_(1, target.data.view(-1, 1), 1)
        
        # Create margin matrix
        index_float = index.type(torch.FloatTensor).to(x.device)
        batch_m = torch.matmul(self.m_list[None, :], index_float.transpose(0, 1))
        batch_m = batch_m.view((-1, 1))
        
        # Apply margins: subtract margin from correct class logit
        x_m = x - batch_m
        
        # Compute cross-entropy with margins
        output = torch.where(index, x_m, x)
        
        # Apply class weights if provided (for DRW)
        if self.weight is not None:
            if self.weight.device != x.device:
                self.weight = self.weight.to(x.device)
            return F.cross_entropy(self.s * output, target, weight=self.weight)
        else:
            return F.cross_entropy(self.s * output, target)


class DeferredReweightingScheduler:
    """
    Scheduler for Deferred Re-weighting (DRW).
    
    DRW strategy:
    - Phase 1 (Warmup): Use uniform weights
      → Let model learn good representations without bias
    - Phase 2 (Re-weight): Use inverse frequency weights
      → Correct for class imbalance
    """
    
    def __init__(self, cls_num_list, warmup_epochs=5, total_epochs=20):
        """
        Initialize DRW scheduler.
        
        Args:
            cls_num_list (list): Number of samples per class
            warmup_epochs (int): Number of warmup epochs (uniform weights)
            total_epochs (int): Total training epochs
        """
        self.cls_num_list = np.array(cls_num_list)
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        
        # Compute inverse frequency weights
        self.inv_freq_weights = 1.0 / self.cls_num_list
        self.inv_freq_weights = self.inv_freq_weights / self.inv_freq_weights.sum() * len(self.cls_num_list)
        self.inv_freq_weights = torch.FloatTensor(self.inv_freq_weights)
        
        # Uniform weights
        self.uniform_weights = torch.ones(len(cls_num_list))
    
    def get_weights(self, epoch):
        """
        Get weights for current epoch.
        
        Args:
            epoch (int): Current epoch (0-indexed)
        
        Returns:
            torch.Tensor: Class weights for this epoch
        """
        if epoch < self.warmup_epochs:
            # Warmup phase: uniform weights
            return None  # None means uniform weights in PyTorch
        else:
            # Re-weighting phase: inverse frequency weights
            return self.inv_freq_weights
    
    def is_warmup(self, epoch):
        """Check if current epoch is in warmup phase."""
        return epoch < self.warmup_epochs


def compute_ldam_margins(cls_num_list, max_m=0.5):
    """
    Compute LDAM margins for visualization.
    
    Args:
        cls_num_list (list): Number of samples per class
        max_m (float): Maximum margin
    
    Returns:
        np.ndarray: Margins for each class
    """
    cls_num_array = np.array(cls_num_list)
    m_list = 1.0 / np.sqrt(np.sqrt(cls_num_array))
    m_list = m_list * (max_m / np.max(m_list))
    return m_list


def test_ldam_loss():
    """Test LDAM loss implementation."""
    print("\n" + "="*70)
    print("LDAM LOSS IMPLEMENTATION TEST")
    print("="*70)
    
    # Create imbalanced class distribution
    cls_num_list = [5000, 3000, 2000, 1500, 1000, 500, 500, 250, 250, 250]
    print(f"\nClass distribution: {cls_num_list}")
    
    # Compute margins
    margins = compute_ldam_margins(cls_num_list, max_m=0.5)
    print("\nLDAM Margins:")
    for i, (count, margin) in enumerate(zip(cls_num_list, margins)):
        marker = " ← MINORITY" if count < 500 else ""
        print(f"  Class {i}: {count:4d} samples → margin = {margin:.4f}{marker}")
    
    # Test forward pass
    print("\n" + "-"*70)
    print("Testing forward pass:")
    print("-"*70)
    
    batch_size = 8
    num_classes = 10
    
    # Create dummy data
    logits = torch.randn(batch_size, num_classes, requires_grad=True)
    labels = torch.randint(0, num_classes, (batch_size,))
    
    print(f"Input shape: {logits.shape}")
    print(f"Labels: {labels.tolist()}")
    
    # LDAM loss without weights
    criterion = LDAMLoss(cls_num_list, max_m=0.5, s=30)
    loss = criterion(logits, labels)
    print(f"\nLDAM Loss (no weights): {loss.item():.4f}")
    
    # LDAM loss with class weights (DRW)
    weights = torch.FloatTensor([1.0/c for c in cls_num_list])
    weights = weights / weights.sum() * num_classes
    
    criterion_weighted = LDAMLoss(cls_num_list, max_m=0.5, s=30, weight=weights)
    loss_weighted = criterion_weighted(logits, labels)
    print(f"LDAM Loss (with weights): {loss_weighted.item():.4f}")
    
    # Compare to standard CE
    print("\n" + "-"*70)
    print("Comparison to Standard Cross-Entropy:")
    print("-"*70)
    
    ce_loss = F.cross_entropy(logits, labels)
    print(f"Cross-Entropy:  {ce_loss.item():.4f}")
    print(f"LDAM Loss:      {loss.item():.4f}")
    print(f"Difference:     {(loss - ce_loss).item():.4f}")
    
    # Test backward pass
    print("\n" + "-"*70)
    print("Testing backward pass:")
    print("-"*70)
    
    loss.backward()
    print(f"✓ Backward pass successful")
    print(f"✓ Gradient shape: {logits.grad.shape}")
    print(f"✓ Gradient norm: {logits.grad.norm().item():.4f}")
    
    # Test DRW scheduler
    print("\n" + "-"*70)
    print("Testing Deferred Re-weighting Scheduler:")
    print("-"*70)
    
    drw_scheduler = DeferredReweightingScheduler(
        cls_num_list,
        warmup_epochs=5,
        total_epochs=20
    )
    
    print(f"Warmup epochs: {drw_scheduler.warmup_epochs}")
    print(f"Total epochs: {drw_scheduler.total_epochs}")
    print("\nWeights per epoch:")
    
    for epoch in [0, 2, 4, 5, 7, 10, 15, 19]:
        weights = drw_scheduler.get_weights(epoch)
        is_warmup = drw_scheduler.is_warmup(epoch)
        phase = "WARMUP" if is_warmup else "RE-WEIGHT"
        
        if weights is None:
            print(f"  Epoch {epoch:2d}: {phase:10s} | Uniform weights")
        else:
            print(f"  Epoch {epoch:2d}: {phase:10s} | Min weight: {weights.min():.4f}, "
                  f"Max weight: {weights.max():.4f}")
    
    print("\n" + "="*70)
    print("LDAM LOSS TEST COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    test_ldam_loss()
