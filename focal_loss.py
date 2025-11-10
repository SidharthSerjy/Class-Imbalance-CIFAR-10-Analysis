"""
Focal Loss Implementation

Reference: "Focal Loss for Dense Object Detection" (Lin et al. 2017)
Paper: https://arxiv.org/abs/1708.02002

Focal Loss formula:
FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)

where:
- p_t is the model's estimated probability for the correct class
- γ (gamma) is the focusing parameter (γ ≥ 0)
- α_t is the class weight (optional)

Effect:
- γ = 0: Equivalent to standard cross-entropy
- γ > 0: Down-weights easy examples, focuses on hard examples
- Higher γ: More aggressive focusing on hard examples
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance.
    
    Focuses training on hard examples by down-weighting easy examples.
    Can be combined with class balancing weights.
    """
    
    def __init__(self, gamma=2.0, alpha=None, reduction='mean'):
        """
        Initialize Focal Loss.
        
        Args:
            gamma (float): Focusing parameter (default: 2.0)
                          γ = 0: standard CE loss
                          γ > 0: focuses on hard examples
                          Typical values: 1.0, 2.0, 3.0
            alpha (torch.Tensor or None): Class weights [num_classes]
                                         If None, no class weighting
            reduction (str): 'mean', 'sum', or 'none'
        """
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        """
        Compute focal loss.
        
        Args:
            inputs (torch.Tensor): Logits from model [batch_size, num_classes]
            targets (torch.Tensor): Ground truth labels [batch_size]
        
        Returns:
            torch.Tensor: Focal loss value
        """
        # Get probabilities
        p = F.softmax(inputs, dim=1)
        
        # Get class probabilities
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        p_t = p.gather(1, targets.view(-1, 1)).squeeze(1)
        
        # Compute focal term: (1 - p_t)^gamma
        focal_term = (1 - p_t).pow(self.gamma)
        
        # Compute focal loss
        loss = focal_term * ce_loss
        
        # Apply class weights if provided
        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            alpha_t = self.alpha.gather(0, targets)
            loss = alpha_t * loss
        
        # Apply reduction
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class FocalLossAdaptive(nn.Module):
    """
    Focal Loss with adaptive gamma based on class difficulty.
    
    This variant can adjust gamma per class based on class-specific
    performance, though for simplicity we use a global gamma here.
    """
    
    def __init__(self, gamma=2.0, alpha=None, reduction='mean'):
        super(FocalLossAdaptive, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        """Compute focal loss (same as FocalLoss for now)."""
        return FocalLoss(self.gamma, self.alpha, self.reduction)(inputs, targets)


def test_focal_loss():
    """Test focal loss implementation."""
    print("\n" + "="*70)
    print("FOCAL LOSS IMPLEMENTATION TEST")
    print("="*70)
    
    # Create dummy data
    batch_size = 8
    num_classes = 10
    
    # Logits (model output)
    logits = torch.randn(batch_size, num_classes, requires_grad=True)
    
    # Labels
    labels = torch.randint(0, num_classes, (batch_size,))
    
    print(f"\nInput shape: {logits.shape}")
    print(f"Labels shape: {labels.shape}")
    
    # Test different gamma values
    print("\n" + "-"*70)
    print("Testing different γ values:")
    print("-"*70)
    
    for gamma in [0.0, 1.0, 2.0, 3.0]:
        criterion = FocalLoss(gamma=gamma)
        loss = criterion(logits, labels)
        print(f"γ = {gamma:.1f}: Loss = {loss.item():.4f}")
    
    # Test with class weights
    print("\n" + "-"*70)
    print("Testing with class weights:")
    print("-"*70)
    
    # Create class weights (higher for minority classes)
    class_weights = torch.tensor([
        1.0, 1.0, 1.0, 1.0, 1.0,  # Majority classes
        2.0, 2.0, 4.0, 4.0, 4.0   # Minority classes (higher weights)
    ])
    
    criterion_weighted = FocalLoss(gamma=2.0, alpha=class_weights)
    loss_weighted = criterion_weighted(logits, labels)
    
    criterion_unweighted = FocalLoss(gamma=2.0, alpha=None)
    loss_unweighted = criterion_unweighted(logits, labels)
    
    print(f"Focal Loss (γ=2.0, no weights):   {loss_unweighted.item():.4f}")
    print(f"Focal Loss (γ=2.0, with weights): {loss_weighted.item():.4f}")
    
    # Compare to standard CE
    print("\n" + "-"*70)
    print("Comparison to Standard Cross-Entropy:")
    print("-"*70)
    
    ce_loss = F.cross_entropy(logits, labels)
    focal_loss_gamma0 = FocalLoss(gamma=0.0)(logits, labels)
    focal_loss_gamma2 = FocalLoss(gamma=2.0)(logits, labels)
    
    print(f"Cross-Entropy:         {ce_loss.item():.4f}")
    print(f"Focal Loss (γ=0.0):    {focal_loss_gamma0.item():.4f} (should match CE)")
    print(f"Focal Loss (γ=2.0):    {focal_loss_gamma2.item():.4f}")
    
    # Test backward pass
    print("\n" + "-"*70)
    print("Testing backward pass:")
    print("-"*70)
    
    criterion = FocalLoss(gamma=2.0)
    loss = criterion(logits, labels)
    loss.backward()
    
    print(f"✓ Backward pass successful")
    print(f"✓ Gradient shape: {logits.grad.shape}")
    print(f"✓ Gradient norm: {logits.grad.norm().item():.4f}")
    
    print("\n" + "="*70)
    print("FOCAL LOSS TEST COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    test_focal_loss()
