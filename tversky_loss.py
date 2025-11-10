"""
Tversky Loss Implementation

Reference: "Tversky loss function for image segmentation using 3D fully 
          convolutional deep networks" (Salehi et al. 2017)
Paper: https://arxiv.org/abs/1706.05721

Originally designed for medical image segmentation, adapted here for 
multi-class imbalanced classification.

Tversky Index (TI):
TI = TP / (TP + α*FP + β*FN)

where:
- TP = True Positives
- FP = False Positives  
- FN = False Negatives
- α = weight for FP (false positive penalty)
- β = weight for FN (false negative penalty)

For imbalanced learning:
- α < β: Emphasize recall (reduce false negatives) → Good for minorities
- α > β: Emphasize precision (reduce false positives)
- α = β = 0.5: Equivalent to Dice/F1 score

Tversky Loss = 1 - TI

Key advantage: Asymmetric penalty allows fine-tuning precision-recall trade-off
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class TverskyLoss(nn.Module):
    """
    Tversky Loss for multi-class classification.
    
    Allows asymmetric weighting of false positives and false negatives,
    making it ideal for imbalanced learning where we want to emphasize
    recall for minority classes.
    """
    
    def __init__(self, alpha=0.7, beta=0.3, gamma=1.0, smooth=1.0, 
                 class_weights=None):
        """
        Initialize Tversky Loss.
        
        Args:
            alpha (float): Weight for false positives (default: 0.7)
            beta (float): Weight for false negatives (default: 0.3)
                         α < β → emphasize recall (better for minorities)
                         α > β → emphasize precision
                         α = β = 0.5 → Dice/F1 score
            gamma (float): Focal parameter (default: 1.0)
                          gamma > 1 → focus on hard examples
            smooth (float): Smoothing factor to avoid division by zero
            class_weights (torch.Tensor): Optional per-class weights [num_classes]
        """
        super(TverskyLoss, self).__init__()
        
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth
        self.class_weights = class_weights
        
        # Validate alpha + beta
        if not (0 <= alpha <= 1 and 0 <= beta <= 1):
            raise ValueError("Alpha and beta must be in [0, 1]")
    
    def forward(self, logits, targets):
        """
        Compute Tversky loss.
        
        Args:
            logits (torch.Tensor): Model outputs [batch_size, num_classes]
            targets (torch.Tensor): Ground truth labels [batch_size]
        
        Returns:
            torch.Tensor: Tversky loss value
        """
        # Get probabilities
        probs = F.softmax(logits, dim=1)  # [batch_size, num_classes]
        
        # One-hot encode targets
        num_classes = logits.shape[1]
        targets_one_hot = F.one_hot(targets, num_classes).float()  # [batch_size, num_classes]
        
        # Compute TP, FP, FN for each class
        # TP: predicted positive AND actually positive
        tp = (probs * targets_one_hot).sum(dim=0)  # [num_classes]
        
        # FP: predicted positive BUT actually negative
        fp = (probs * (1 - targets_one_hot)).sum(dim=0)  # [num_classes]
        
        # FN: predicted negative BUT actually positive
        fn = ((1 - probs) * targets_one_hot).sum(dim=0)  # [num_classes]
        
        # Compute Tversky index per class
        # TI = TP / (TP + α*FP + β*FN)
        tversky_index = (tp + self.smooth) / (
            tp + self.alpha * fp + self.beta * fn + self.smooth
        )
        
        # Tversky loss per class
        tversky_loss = 1 - tversky_index
        
        # Apply focal parameter (emphasize hard classes)
        if self.gamma != 1.0:
            tversky_loss = torch.pow(tversky_loss, self.gamma)
        
        # Apply class weights if provided
        if self.class_weights is not None:
            if self.class_weights.device != logits.device:
                self.class_weights = self.class_weights.to(logits.device)
            tversky_loss = tversky_loss * self.class_weights
        
        # Return mean over classes
        return tversky_loss.mean()


class FocalTverskyLoss(nn.Module):
    """
    Focal Tversky Loss - combines focal parameter with Tversky.
    
    Applies (1 - TI)^gamma to focus on hard examples.
    Especially useful when combined with high gamma values.
    """
    
    def __init__(self, alpha=0.7, beta=0.3, gamma=1.5, smooth=1.0):
        """
        Initialize Focal Tversky Loss.
        
        Args:
            alpha (float): Weight for FP
            beta (float): Weight for FN
            gamma (float): Focal parameter (typically 1.0-2.0)
            smooth (float): Smoothing factor
        """
        super(FocalTverskyLoss, self).__init__()
        self.tversky = TverskyLoss(alpha=alpha, beta=beta, gamma=gamma, smooth=smooth)
    
    def forward(self, logits, targets):
        """Compute focal Tversky loss."""
        return self.tversky(logits, targets)


def compute_optimal_alpha_beta(cls_num_list, strategy='recall_emphasis'):
    """
    Compute optimal alpha and beta values based on class distribution.
    
    Strategies:
    - 'recall_emphasis': Emphasize recall for minority classes (α < β)
    - 'precision_emphasis': Emphasize precision (α > β)
    - 'balanced': Dice-like behavior (α = β = 0.5)
    - 'adaptive': Adaptive based on imbalance ratio
    
    Args:
        cls_num_list (list): Number of samples per class
        strategy (str): Strategy to use
    
    Returns:
        tuple: (alpha, beta) values
    """
    if strategy == 'recall_emphasis':
        # Standard for imbalanced learning
        # Penalize FN more than FP → improve recall
        return 0.7, 0.3
    
    elif strategy == 'precision_emphasis':
        # Emphasize precision
        return 0.3, 0.7
    
    elif strategy == 'balanced':
        # Dice/F1 behavior
        return 0.5, 0.5
    
    elif strategy == 'adaptive':
        # Adapt based on imbalance ratio
        imbalance_ratio = max(cls_num_list) / min(cls_num_list)
        
        if imbalance_ratio > 50:
            # Severe imbalance: strong recall emphasis
            return 0.8, 0.2
        elif imbalance_ratio > 20:
            # Moderate-severe: standard recall emphasis
            return 0.7, 0.3
        elif imbalance_ratio > 10:
            # Moderate: slight recall emphasis
            return 0.6, 0.4
        else:
            # Mild: balanced
            return 0.5, 0.5
    
    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def compute_per_class_tversky(predictions, targets, num_classes, alpha=0.7, beta=0.3):
    """
    Compute per-class Tversky index for analysis.
    
    Args:
        predictions (torch.Tensor): Predicted labels [N]
        targets (torch.Tensor): True labels [N]
        num_classes (int): Number of classes
        alpha (float): FP weight
        beta (float): FN weight
    
    Returns:
        torch.Tensor: Tversky index per class [num_classes]
    """
    # Convert to numpy for easier computation
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.cpu().numpy()
    
    tversky_scores = []
    
    for c in range(num_classes):
        # Binary case for class c
        pred_c = (predictions == c).astype(float)
        target_c = (targets == c).astype(float)
        
        # TP, FP, FN
        tp = (pred_c * target_c).sum()
        fp = (pred_c * (1 - target_c)).sum()
        fn = ((1 - pred_c) * target_c).sum()
        
        # Tversky index
        ti = (tp + 1e-7) / (tp + alpha * fp + beta * fn + 1e-7)
        tversky_scores.append(ti)
    
    return torch.tensor(tversky_scores)


def test_tversky_loss():
    """Test Tversky loss implementation."""
    print("\n" + "="*70)
    print("TVERSKY LOSS IMPLEMENTATION TEST")
    print("="*70)
    
    # Setup
    batch_size = 8
    num_classes = 10
    
    # Create dummy data
    logits = torch.randn(batch_size, num_classes, requires_grad=True)
    targets = torch.randint(0, num_classes, (batch_size,))
    
    print(f"\nInput shape: {logits.shape}")
    print(f"Targets: {targets.tolist()}")
    
    # Test 1: Different alpha/beta combinations
    print("\n" + "-"*70)
    print("Test 1: Different α/β combinations")
    print("-"*70)
    
    configs = [
        (0.5, 0.5, "Balanced (Dice-like)"),
        (0.7, 0.3, "Recall emphasis (minority focus)"),
        (0.3, 0.7, "Precision emphasis"),
        (0.8, 0.2, "Strong recall emphasis"),
    ]
    
    for alpha, beta, desc in configs:
        criterion = TverskyLoss(alpha=alpha, beta=beta)
        loss = criterion(logits, targets)
        print(f"α={alpha}, β={beta} ({desc:30s}): Loss = {loss.item():.4f}")
    
    # Test 2: With class weights
    print("\n" + "-"*70)
    print("Test 2: With Class Weights")
    print("-"*70)
    
    # Create class weights (higher for minority classes)
    class_weights = torch.tensor([
        1.0, 1.0, 1.0, 1.0, 1.0,  # Majority
        2.0, 2.0, 4.0, 4.0, 4.0   # Minority (higher weights)
    ])
    
    criterion_weighted = TverskyLoss(alpha=0.7, beta=0.3, class_weights=class_weights)
    loss_weighted = criterion_weighted(logits, targets)
    
    criterion_unweighted = TverskyLoss(alpha=0.7, beta=0.3)
    loss_unweighted = criterion_unweighted(logits, targets)
    
    print(f"Without weights: {loss_unweighted.item():.4f}")
    print(f"With weights:    {loss_weighted.item():.4f}")
    
    # Test 3: Focal Tversky
    print("\n" + "-"*70)
    print("Test 3: Focal Tversky (different γ values)")
    print("-"*70)
    
    for gamma in [1.0, 1.5, 2.0]:
        criterion = TverskyLoss(alpha=0.7, beta=0.3, gamma=gamma)
        loss = criterion(logits, targets)
        print(f"γ={gamma}: Loss = {loss.item():.4f}")
    
    # Test 4: Backward pass
    print("\n" + "-"*70)
    print("Test 4: Backward Pass")
    print("-"*70)
    
    criterion = TverskyLoss(alpha=0.7, beta=0.3)
    loss = criterion(logits, targets)
    loss.backward()
    
    print(f"✓ Backward pass successful")
    print(f"✓ Gradient norm: {logits.grad.norm().item():.4f}")
    
    # Test 5: Per-class Tversky scores
    print("\n" + "-"*70)
    print("Test 5: Per-Class Tversky Scores")
    print("-"*70)
    
    # Create dummy predictions
    predictions = torch.randint(0, num_classes, (100,))
    targets_100 = torch.randint(0, num_classes, (100,))
    
    tversky_scores = compute_per_class_tversky(
        predictions, targets_100, num_classes, alpha=0.7, beta=0.3
    )
    
    print("Tversky Index per class:")
    for i, score in enumerate(tversky_scores):
        print(f"  Class {i}: TI = {score:.4f}")
    
    # Test 6: Optimal alpha/beta computation
    print("\n" + "-"*70)
    print("Test 6: Optimal α/β Computation")
    print("-"*70)
    
    # Simulate imbalanced distribution
    cls_num_list = [5000, 3000, 2000, 1500, 1000, 500, 500, 250, 250, 250]
    imbalance_ratio = max(cls_num_list) / min(cls_num_list)
    
    print(f"Class distribution: {cls_num_list}")
    print(f"Imbalance ratio: {imbalance_ratio:.1f}:1")
    print("\nRecommended α/β values:")
    
    for strategy in ['recall_emphasis', 'precision_emphasis', 'balanced', 'adaptive']:
        alpha, beta = compute_optimal_alpha_beta(cls_num_list, strategy)
        print(f"  {strategy:20s}: α={alpha}, β={beta}")
    
    # Compare to Dice/F1
    print("\n" + "-"*70)
    print("Test 7: Comparison to Dice Loss")
    print("-"*70)
    
    # Tversky with α=β=0.5 should be similar to Dice
    criterion_tversky = TverskyLoss(alpha=0.5, beta=0.5)
    loss_tversky = criterion_tversky(logits, targets)
    
    print(f"Tversky (α=0.5, β=0.5): {loss_tversky.item():.4f}")
    print("Note: Should be similar to Dice/F1 loss")
    
    print("\n" + "="*70)
    print("TVERSKY LOSS TEST COMPLETE!")
    print("="*70)


if __name__ == "__main__":
    test_tversky_loss()
