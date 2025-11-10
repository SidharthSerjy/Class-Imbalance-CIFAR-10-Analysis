"""
Logit Adjustment for Imbalanced Learning.

Implements post-hoc calibration to address prediction bias toward majority classes.

Key Idea:
    During inference, adjust logits by subtracting a term proportional to the 
    log of class frequencies: logits -= τ * log(π_i)
    
    This counteracts the model's tendency to predict frequent classes.

Reference:
    "Long-tail Learning via Logit Adjustment" (Menon et al., 2021)
"""

import torch
import torch.nn as nn
import numpy as np


class LogitAdjustment:
    """
    Logit Adjustment for long-tailed classification.
    
    Adjusts model predictions to account for class imbalance by subtracting
    a term proportional to log class frequencies from logits.
    
    Formula:
        adjusted_logits = logits - τ * log(π_i)
        
    where:
        - π_i is the class prior (frequency)
        - τ is the temperature parameter controlling adjustment strength
    """
    
    def __init__(self, class_distribution, tau=1.0, device='cuda'):
        """
        Initialize Logit Adjustment.
        
        Args:
            class_distribution (dict): Class index -> count
            tau (float): Temperature parameter (τ). Higher = stronger adjustment
            device (str): Device for computation
        """
        self.tau = tau
        self.device = device
        
        # Compute class priors (frequencies)
        num_classes = len(class_distribution)
        class_counts = np.array([class_distribution[i] for i in range(num_classes)])
        total_samples = class_counts.sum()
        
        # π_i = N_i / N_total
        self.class_priors = class_counts / total_samples
        
        # Compute adjustment: τ * log(π_i)
        # Add small epsilon to avoid log(0)
        self.adjustments = self.tau * np.log(self.class_priors + 1e-12)
        self.adjustments = torch.tensor(self.adjustments, dtype=torch.float32).to(device)
        
        # Store for analysis
        self.class_counts = class_counts
        self.num_classes = num_classes
    
    def adjust(self, logits):
        """
        Apply logit adjustment.
        
        Args:
            logits (torch.Tensor): Model logits [batch_size, num_classes]
        
        Returns:
            torch.Tensor: Adjusted logits
        """
        # Subtract adjustment from logits
        # Shape: [batch_size, num_classes] - [num_classes] (broadcast)
        adjusted_logits = logits - self.adjustments
        return adjusted_logits
    
    def __call__(self, logits):
        """Enable calling instance as function."""
        return self.adjust(logits)
    
    def get_adjustments(self):
        """Get adjustment values for each class."""
        return self.adjustments.cpu().numpy()
    
    def print_info(self, class_names=None):
        """Print logit adjustment information."""
        print("\n" + "="*70)
        print("LOGIT ADJUSTMENT INFO")
        print("="*70)
        
        print(f"\nTemperature (τ): {self.tau}")
        print(f"Number of classes: {self.num_classes}")
        
        print("\nPer-Class Adjustments:")
        print("-"*70)
        print(f"{'Class':<10} {'Name':<15} {'Count':<10} {'Prior π':<12} {'Adjustment':<12}")
        print("-"*70)
        
        adjustments = self.get_adjustments()
        
        for i in range(self.num_classes):
            name = class_names[i] if class_names else f"Class {i}"
            count = self.class_counts[i]
            prior = self.class_priors[i]
            adj = adjustments[i]
            
            print(f"{i:<10} {name:<15} {count:<10} {prior:<12.4f} {adj:<12.4f}")
        
        print("-"*70)
        
        # Analysis
        max_adj = adjustments.max()
        min_adj = adjustments.min()
        
        print(f"\nAdjustment Range: [{min_adj:.4f}, {max_adj:.4f}]")
        print(f"Range: {max_adj - min_adj:.4f}")
        
        # Effect interpretation
        print("\n💡 Effect:")
        print(f"  - Majority classes (large π): Large negative adjustment → Lower confidence")
        print(f"  - Minority classes (small π): Small negative adjustment → Higher relative confidence")
        print(f"  - Temperature τ={self.tau}: ", end="")
        
        if self.tau < 0.5:
            print("Weak adjustment (conservative)")
        elif self.tau > 1.5:
            print("Strong adjustment (aggressive)")
        else:
            print("Moderate adjustment (balanced)")


class LogitAdjustedModel(nn.Module):
    """
    Wrapper that applies logit adjustment to a model.
    
    Can apply adjustment at:
    - Training time only
    - Eval time only  
    - Both training and eval
    """
    
    def __init__(self, model, logit_adjustment, 
                 apply_train=False, apply_eval=True):
        """
        Initialize wrapped model.
        
        Args:
            model (nn.Module): Base model
            logit_adjustment (LogitAdjustment): Adjustment instance
            apply_train (bool): Apply adjustment during training
            apply_eval (bool): Apply adjustment during evaluation
        """
        super().__init__()
        self.model = model
        self.logit_adjustment = logit_adjustment
        self.apply_train = apply_train
        self.apply_eval = apply_eval
    
    def forward(self, x):
        """Forward pass with conditional adjustment."""
        # Get base logits
        logits = self.model(x)
        
        # Apply adjustment based on mode
        if self.training and self.apply_train:
            logits = self.logit_adjustment(logits)
        elif not self.training and self.apply_eval:
            logits = self.logit_adjustment(logits)
        
        return logits
    
    def print_config(self):
        """Print configuration."""
        print("\n" + "="*70)
        print("LOGIT ADJUSTED MODEL CONFIG")
        print("="*70)
        
        print(f"\nBase Model: {self.model.__class__.__name__}")
        print(f"Temperature (τ): {self.logit_adjustment.tau}")
        print(f"Apply during training: {self.apply_train}")
        print(f"Apply during eval: {self.apply_eval}")
        
        mode = []
        if self.apply_train:
            mode.append("training")
        if self.apply_eval:
            mode.append("eval")
        
        print(f"\nMode: {' + '.join(mode) if mode else 'No adjustment'}")


def create_logit_adjustment_variants(model, class_distribution, tau=1.0, device='cuda'):
    """
    Create all three logit adjustment variants.
    
    Args:
        model (nn.Module): Base model
        class_distribution (dict): Class distribution
        tau (float): Temperature parameter
        device (str): Device
    
    Returns:
        dict: Dictionary of model variants
    """
    # Create adjustment instance
    adjustment = LogitAdjustment(class_distribution, tau=tau, device=device)
    
    # Create three variants
    variants = {
        'none': model,  # No adjustment
        'train_only': LogitAdjustedModel(
            model, adjustment, apply_train=True, apply_eval=False
        ),
        'eval_only': LogitAdjustedModel(
            model, adjustment, apply_train=False, apply_eval=True
        ),
        'both': LogitAdjustedModel(
            model, adjustment, apply_train=True, apply_eval=True
        )
    }
    
    return variants, adjustment


def compare_predictions(model, adjusted_model, data_loader, device='cuda', 
                       num_batches=5, class_names=None):
    """
    Compare predictions before and after logit adjustment.
    
    Args:
        model (nn.Module): Original model
        adjusted_model (nn.Module): Model with adjustment
        data_loader: Data loader
        device (str): Device
        num_batches (int): Number of batches to analyze
        class_names (list): Class names
    """
    import matplotlib.pyplot as plt
    
    model.eval()
    adjusted_model.eval()
    
    all_original_probs = []
    all_adjusted_probs = []
    all_labels = []
    
    with torch.no_grad():
        for i, (images, labels) in enumerate(data_loader):
            if i >= num_batches:
                break
            
            images = images.to(device)
            labels = labels.to(device)
            
            # Original predictions
            original_logits = model(images)
            original_probs = torch.softmax(original_logits, dim=1)
            
            # Adjusted predictions
            adjusted_logits = adjusted_model(images)
            adjusted_probs = torch.softmax(adjusted_logits, dim=1)
            
            all_original_probs.append(original_probs.cpu())
            all_adjusted_probs.append(adjusted_probs.cpu())
            all_labels.append(labels.cpu())
    
    # Concatenate
    original_probs = torch.cat(all_original_probs, dim=0).numpy()
    adjusted_probs = torch.cat(all_adjusted_probs, dim=0).numpy()
    labels = torch.cat(all_labels, dim=0).numpy()
    
    num_classes = original_probs.shape[1]
    
    # Compute average confidence per class
    original_conf = []
    adjusted_conf = []
    
    for c in range(num_classes):
        mask = labels == c
        if mask.sum() > 0:
            original_conf.append(original_probs[mask, c].mean())
            adjusted_conf.append(adjusted_probs[mask, c].mean())
        else:
            original_conf.append(0)
            adjusted_conf.append(0)
    
    # Plot comparison
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    x = np.arange(num_classes)
    width = 0.35
    
    # Confidence comparison
    axes[0].bar(x - width/2, original_conf, width, 
                label='Original', color='steelblue', alpha=0.7)
    axes[0].bar(x + width/2, adjusted_conf, width,
                label='Adjusted', color='orange', alpha=0.7)
    
    axes[0].set_xlabel('Class')
    axes[0].set_ylabel('Average Confidence')
    axes[0].set_title('Average Confidence per Class')
    axes[0].set_xticks(x)
    if class_names:
        axes[0].set_xticklabels(class_names, rotation=45, ha='right')
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)
    
    # Confidence change
    conf_change = np.array(adjusted_conf) - np.array(original_conf)
    
    colors = ['green' if c > 0 else 'red' for c in conf_change]
    axes[1].bar(x, conf_change, color=colors, alpha=0.7)
    axes[1].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    axes[1].set_xlabel('Class')
    axes[1].set_ylabel('Confidence Change')
    axes[1].set_title('Effect of Logit Adjustment\n(Green = Increased, Red = Decreased)')
    axes[1].set_xticks(x)
    if class_names:
        axes[1].set_xticklabels(class_names, rotation=45, ha='right')
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('logit_adjustment_effect.png', dpi=150, bbox_inches='tight')
    print("\n✓ Comparison plot saved to: logit_adjustment_effect.png")
    plt.show()
    
    # Print summary
    print("\n" + "="*70)
    print("PREDICTION COMPARISON SUMMARY")
    print("="*70)
    
    print("\nAverage Confidence Change by Class:")
    print("-"*70)
    print(f"{'Class':<10} {'Name':<15} {'Original':<12} {'Adjusted':<12} {'Change':<12}")
    print("-"*70)
    
    for i in range(num_classes):
        name = class_names[i] if class_names else f"Class {i}"
        orig = original_conf[i]
        adj = adjusted_conf[i]
        change = conf_change[i]
        
        print(f"{i:<10} {name:<15} {orig:<12.4f} {adj:<12.4f} {change:+12.4f}")
    
    print("-"*70)


# Example usage and testing
if __name__ == "__main__":
    import sys
    sys.path.append('.')
    
    from data_utils import ImbalancedCIFAR10, get_default_imbalance
    
    print("\n" + "="*70)
    print("LOGIT ADJUSTMENT - MODULE TEST")
    print("="*70)
    
    # Load imbalanced CIFAR-10
    print("\nLoading imbalanced CIFAR-10...")
    cifar = ImbalancedCIFAR10(
        root='./data',
        imbalance_ratio=get_default_imbalance(),
        random_seed=42
    )
    
    cifar.print_statistics()
    
    # Test LogitAdjustment
    print("\n" + "="*70)
    print("TESTING LOGIT ADJUSTMENT")
    print("="*70)
    
    for tau in [0.5, 1.0, 1.5]:
        print(f"\n{'='*70}")
        print(f"τ = {tau}")
        print('='*70)
        
        adjustment = LogitAdjustment(
            cifar.train_distribution,
            tau=tau,
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
        
        adjustment.print_info(cifar.class_names)
    
    # Test on dummy logits
    print("\n" + "="*70)
    print("TESTING ON DUMMY LOGITS")
    print("="*70)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create dummy logits (batch_size=4, num_classes=10)
    dummy_logits = torch.randn(4, 10).to(device)
    
    print(f"\nOriginal logits (first sample):")
    print(dummy_logits[0].cpu().numpy())
    
    adjustment = LogitAdjustment(cifar.train_distribution, tau=1.0, device=device)
    adjusted_logits = adjustment(dummy_logits)
    
    print(f"\nAdjusted logits (first sample):")
    print(adjusted_logits[0].cpu().numpy())
    
    print(f"\nDifference:")
    print((adjusted_logits[0] - dummy_logits[0]).cpu().numpy())
    
    # Test LogitAdjustedModel
    print("\n" + "="*70)
    print("TESTING LOGIT ADJUSTED MODEL")
    print("="*70)
    
    from models import ResNet50CIFAR
    
    base_model = ResNet50CIFAR(num_classes=10, pretrained=False, dropout=0.0)
    
    # Create variants
    variants, adj = create_logit_adjustment_variants(
        base_model,
        cifar.train_distribution,
        tau=1.0,
        device=device
    )
    
    print("\nCreated model variants:")
    for name in variants.keys():
        print(f"  - {name}")
    
    # Test each variant
    dummy_input = torch.randn(2, 3, 32, 32).to(device)
    
    print("\nTesting variants with dummy input:")
    print("-"*70)
    
    for name, model in variants.items():
        model.eval()
        model = model.to(device)
        
        with torch.no_grad():
            output = model(dummy_input)
        
        print(f"{name:15s} Output shape: {output.shape}, "
              f"Mean: {output.mean().item():.4f}, "
              f"Std: {output.std().item():.4f}")
    
    print("\n" + "="*70)
    print("✓ Logit Adjustment Module Test Complete!")
    print("="*70)
