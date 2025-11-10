"""
MixUp and CutMix Data Augmentation for Imbalanced Learning.

Implementation of two popular augmentation strategies:
- MixUp: Linear interpolation of images and labels
- CutMix: Spatial mixing by cutting and pasting patches
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def mixup_data(x, y, alpha=0.2, device='cuda'):
    """
    Apply MixUp augmentation.
    
    MixUp creates virtual training examples by linearly interpolating
    between pairs of examples and their labels.
    
    Args:
        x (torch.Tensor): Input images [B, C, H, W]
        y (torch.Tensor): Labels [B]
        alpha (float): Beta distribution parameter (α=β)
        device (str): Device for computation
    
    Returns:
        tuple: (mixed_x, y_a, y_b, lam)
            - mixed_x: Mixed images
            - y_a: Original labels
            - y_b: Shuffled labels
            - lam: Mixing coefficient
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    
    batch_size = x.size(0)
    
    # Create random permutation on the SAME device as x
    index = torch.randperm(batch_size).to(x.device)
    
    # Mix images: x_mixed = λ * x_i + (1-λ) * x_j
    mixed_x = lam * x + (1 - lam) * x[index, :]
    
    # Return mixed images and both sets of labels
    y_a, y_b = y, y[index]
    
    return mixed_x, y_a, y_b, lam


def cutmix_data(x, y, alpha=1.0, device='cuda'):
    """
    Apply CutMix augmentation.
    
    CutMix cuts a random rectangular region from one image and pastes
    it onto another image. The mixing ratio λ is proportional to the
    area of the cut region.
    
    Args:
        x (torch.Tensor): Input images [B, C, H, W]
        y (torch.Tensor): Labels [B]
        alpha (float): Beta distribution parameter (α=β)
        device (str): Device for computation
    
    Returns:
        tuple: (mixed_x, y_a, y_b, lam)
            - mixed_x: Mixed images
            - y_a: Original labels
            - y_b: Shuffled labels
            - lam: Mixing coefficient (area ratio)
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    
    batch_size = x.size(0)
    
    # Create random permutation on the SAME device as x
    index = torch.randperm(batch_size).to(x.device)
    
    # Get image dimensions
    _, _, H, W = x.size()
    
    # Sample bounding box
    cut_ratio = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_ratio)
    cut_h = int(H * cut_ratio)
    
    # Random center point
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    
    # Bounding box coordinates
    x1 = np.clip(cx - cut_w // 2, 0, W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    x2 = np.clip(cx + cut_w // 2, 0, W)
    y2 = np.clip(cy + cut_h // 2, 0, H)
    
    # Create mixed image
    mixed_x = x.clone()
    mixed_x[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]
    
    # Adjust lambda to actual area ratio
    lam = 1 - ((x2 - x1) * (y2 - y1) / (W * H))
    
    # Return mixed images and labels
    y_a, y_b = y, y[index]
    
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """
    Compute loss for MixUp.
    
    Loss is a weighted combination of losses for both labels:
    L = λ * L(pred, y_a) + (1-λ) * L(pred, y_b)
    
    Args:
        criterion: Loss function
        pred (torch.Tensor): Predictions
        y_a (torch.Tensor): First set of labels
        y_b (torch.Tensor): Second set of labels
        lam (float): Mixing coefficient
    
    Returns:
        torch.Tensor: Mixed loss
    """
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def cutmix_criterion(criterion, pred, y_a, y_b, lam):
    """
    Compute loss for CutMix (same as MixUp).
    
    Args:
        criterion: Loss function
        pred (torch.Tensor): Predictions
        y_a (torch.Tensor): First set of labels
        y_b (torch.Tensor): Second set of labels
        lam (float): Mixing coefficient
    
    Returns:
        torch.Tensor: Mixed loss
    """
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def visualize_augmentations(images, labels, class_names, 
                            mixup_alpha=0.2, cutmix_alpha=1.0,
                            save_path=None):
    """
    Visualize MixUp and CutMix augmentation examples.
    
    Args:
        images (torch.Tensor): Sample images [N, C, H, W]
        labels (torch.Tensor): Sample labels [N]
        class_names (list): Class names
        mixup_alpha (float): MixUp alpha
        cutmix_alpha (float): CutMix alpha
        save_path (str): Path to save figure
    """
    # Ensure we have at least 2 images
    if images.size(0) < 2:
        print("⚠️  Need at least 2 images for visualization")
        return
    
    # Move to CPU for visualization
    images_cpu = images.cpu()
    labels_cpu = labels.cpu()
    device = images.device  # Remember original device
    
    # Take first 2 images
    img1, img2 = images_cpu[0], images_cpu[1]
    label1, label2 = labels_cpu[0].item(), labels_cpu[1].item()
    
    # Create figure
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    
    # Denormalize for display
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)
    
    def denormalize(img):
        img = img * std + mean
        img = torch.clamp(img, 0, 1)
        return img.permute(1, 2, 0).numpy()
    
    # Row 1: Original images
    axes[0, 0].imshow(denormalize(img1))
    axes[0, 0].set_title(f'Original 1\n{class_names[label1]}', fontsize=10)
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(denormalize(img2))
    axes[0, 1].set_title(f'Original 2\n{class_names[label2]}', fontsize=10)
    axes[0, 1].axis('off')
    
    axes[0, 2].axis('off')
    axes[0, 2].text(0.5, 0.5, 'Data Augmentation\nExamples', 
                    ha='center', va='center', fontsize=14, fontweight='bold')
    
    # Row 2: MixUp
    # Stack images for mixup (need batch dimension)
    images_batch = torch.stack([img1, img2]).to(device)
    labels_batch = torch.tensor([label1, label2]).to(device)
    
    mixup_img, _, _, lam_mix = mixup_data(
        images_batch, labels_batch, alpha=mixup_alpha, device=device
    )
    mixup_img = mixup_img[0].cpu()
    
    axes[1, 0].imshow(denormalize(mixup_img))
    axes[1, 0].set_title(f'MixUp (α={mixup_alpha})\nλ={lam_mix:.2f}', fontsize=10)
    axes[1, 0].axis('off')
    
    # Row 2: CutMix
    cutmix_img, _, _, lam_cut = cutmix_data(
        images_batch, labels_batch, alpha=cutmix_alpha, device=device
    )
    cutmix_img = cutmix_img[0].cpu()
    
    axes[1, 1].imshow(denormalize(cutmix_img))
    axes[1, 1].set_title(f'CutMix (α={cutmix_alpha})\nλ={lam_cut:.2f}', fontsize=10)
    axes[1, 1].axis('off')
    
    # Explanation
    axes[1, 2].axis('off')
    explanation = (
        f'MixUp:\n'
        f'x = {lam_mix:.2f}·x₁ + {1-lam_mix:.2f}·x₂\n'
        f'y = {lam_mix:.2f}·y₁ + {1-lam_mix:.2f}·y₂\n\n'
        f'CutMix:\n'
        f'Paste region from x₂ onto x₁\n'
        f'y = {lam_cut:.2f}·y₁ + {1-lam_cut:.2f}·y₂'
    )
    axes[1, 2].text(0.1, 0.5, explanation, ha='left', va='center', 
                    fontsize=9, family='monospace',
                    bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    plt.suptitle('Data Augmentation Strategies for Imbalanced Learning', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Augmentation visualization saved to: {save_path}")
    
    plt.show()


def test_augmentations():
    """Test augmentation functions with dummy data."""
    print("\n" + "="*70)
    print("TESTING AUGMENTATION FUNCTIONS")
    print("="*70)
    
    # Create dummy data
    batch_size = 4
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Random images and labels
    images = torch.randn(batch_size, 3, 32, 32).to(device)
    labels = torch.randint(0, 10, (batch_size,)).to(device)
    
    print(f"\n✓ Device: {device}")
    print(f"✓ Input shape: {images.shape}")
    print(f"✓ Labels: {labels.tolist()}")
    
    # Test MixUp
    print("\n" + "-"*70)
    print("TESTING MIXUP")
    print("-"*70)
    
    mixed_x, y_a, y_b, lam = mixup_data(images, labels, alpha=0.2, device=device)
    
    print(f"✓ Mixed images shape: {mixed_x.shape}")
    print(f"✓ Lambda: {lam:.4f}")
    print(f"✓ Original labels (y_a): {y_a.tolist()}")
    print(f"✓ Shuffled labels (y_b): {y_b.tolist()}")
    print(f"✓ Mix ratio: {lam:.2f} × y_a + {1-lam:.2f} × y_b")
    
    # Verify mixed images
    assert mixed_x.shape == images.shape, "Shape mismatch!"
    assert y_a.shape == labels.shape, "Label shape mismatch!"
    assert y_b.shape == labels.shape, "Label shape mismatch!"
    print("✓ MixUp validation passed!")
    
    # Test CutMix
    print("\n" + "-"*70)
    print("TESTING CUTMIX")
    print("-"*70)
    
    mixed_x, y_a, y_b, lam = cutmix_data(images, labels, alpha=1.0, device=device)
    
    print(f"✓ Mixed images shape: {mixed_x.shape}")
    print(f"✓ Lambda: {lam:.4f}")
    print(f"✓ Original labels (y_a): {y_a.tolist()}")
    print(f"✓ Shuffled labels (y_b): {y_b.tolist()}")
    print(f"✓ Mix ratio: {lam:.2f} × y_a + {1-lam:.2f} × y_b")
    
    # Verify
    assert mixed_x.shape == images.shape, "Shape mismatch!"
    assert y_a.shape == labels.shape, "Label shape mismatch!"
    assert y_b.shape == labels.shape, "Label shape mismatch!"
    print("✓ CutMix validation passed!")
    
    # Test loss computation
    print("\n" + "-"*70)
    print("TESTING LOSS COMPUTATION")
    print("-"*70)
    
    criterion = torch.nn.CrossEntropyLoss()
    
    # Dummy predictions
    pred = torch.randn(batch_size, 10).to(device)
    
    # MixUp loss
    loss_mixup = mixup_criterion(criterion, pred, y_a, y_b, lam)
    print(f"✓ MixUp loss: {loss_mixup.item():.4f}")
    
    # CutMix loss
    loss_cutmix = cutmix_criterion(criterion, pred, y_a, y_b, lam)
    print(f"✓ CutMix loss: {loss_cutmix.item():.4f}")
    
    # Verify losses are scalars
    assert loss_mixup.ndim == 0, "Loss should be scalar!"
    assert loss_cutmix.ndim == 0, "Loss should be scalar!"
    print("✓ Loss computation validated!")
    
    # Test with no augmentation (lam=1.0)
    print("\n" + "-"*70)
    print("TESTING NO AUGMENTATION (λ=1.0)")
    print("-"*70)
    
    mixed_x_no_aug, _, _, lam_no_aug = mixup_data(
        images, labels, alpha=0.0, device=device  # alpha=0 → lam=1.0
    )
    
    print(f"✓ Lambda: {lam_no_aug:.4f}")
    assert lam_no_aug == 1.0, "Lambda should be 1.0 with alpha=0!"
    assert torch.allclose(mixed_x_no_aug, images), "Images should be unchanged!"
    print("✓ No augmentation case validated!")
    
    print("\n" + "="*70)
    print("✅ ALL TESTS PASSED!")
    print("="*70)


if __name__ == "__main__":
    test_augmentations()
    
    print("\n" + "="*70)
    print("VISUALIZATION TEST")
    print("="*70)
    print("\nGenerating sample visualization...")
    print("(This requires actual CIFAR-10 data)")
    
    try:
        import sys
        sys.path.append('.')
        from data_utils import ImbalancedCIFAR10, get_default_imbalance
        
        cifar = ImbalancedCIFAR10(root='./data', imbalance_ratio=get_default_imbalance())
        train_loader, _ = cifar.get_loaders(batch_size=4)
        
        sample_images, sample_labels = next(iter(train_loader))
        
        visualize_augmentations(
            sample_images[:2], 
            sample_labels[:2],
            cifar.class_names,
            save_path='augmentation_test.png'
        )
        
        print("\n✓ Visualization test complete!")
        
    except Exception as e:
        print(f"\n⚠️  Visualization test skipped: {e}")
        print("(Run with CIFAR-10 data available to test visualization)")
    
    print("\n" + "="*70)
    print("✨ MixUp & CutMix Module Ready!")
    print("="*70)
