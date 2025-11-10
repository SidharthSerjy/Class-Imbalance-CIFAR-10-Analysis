"""
Grad-CAM (Gradient-weighted Class Activation Mapping) for CNN Visualization.

Implements Grad-CAM to visualize which regions of an image the model focuses on
when making predictions. Particularly useful for analyzing model behavior on
minority classes in imbalanced datasets.

Reference:
    "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization"
    (Selvaraju et al., ICCV 2017)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import cv2


class GradCAM:
    """
    Grad-CAM implementation for visualizing CNN decisions.
    
    Generates class activation maps showing which regions of the input
    image are most important for the model's prediction.
    """
    
    def __init__(self, model, target_layer):
        """
        Initialize Grad-CAM.
        
        Args:
            model (nn.Module): The CNN model
            target_layer (nn.Module): The layer to extract gradients from
                                     (usually the last convolutional layer)
        """
        self.model = model
        self.target_layer = target_layer
        
        # Storage for gradients and activations
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self.register_hooks()
    
    def register_hooks(self):
        """Register forward and backward hooks."""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)
    
    def generate_cam(self, input_image, target_class=None):
        """
        Generate class activation map.
        
        Args:
            input_image (torch.Tensor): Input image [1, C, H, W]
            target_class (int): Target class index. If None, uses predicted class.
        
        Returns:
            tuple: (cam, predicted_class, prediction_score)
                - cam: Class activation map [H, W]
                - predicted_class: Predicted class index
                - prediction_score: Prediction confidence
        """
        self.model.eval()
        
        # Forward pass
        output = self.model(input_image)
        
        # Get predicted class if not specified
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Get prediction score
        prediction_score = torch.softmax(output, dim=1)[0, target_class].item()
        
        # Zero gradients
        self.model.zero_grad()
        
        # Backward pass for target class
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        
        # Get gradients and activations
        gradients = self.gradients[0]  # [C, H, W]
        activations = self.activations[0]  # [C, H, W]
        
        # Global average pooling of gradients
        weights = gradients.mean(dim=(1, 2))  # [C]
        
        # Weighted combination of activation maps
        cam = torch.zeros(activations.shape[1:], dtype=torch.float32)  # [H, W]
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # ReLU to keep only positive influences
        cam = F.relu(cam)
        
        # Normalize to [0, 1]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        
        return cam.cpu().numpy(), target_class, prediction_score
    
    def visualize_cam(self, image, cam, alpha=0.5, colormap=cv2.COLORMAP_JET):
        """
        Overlay CAM on original image.
        
        Args:
            image (np.ndarray): Original image [H, W, C] in range [0, 1]
            cam (np.ndarray): Class activation map [H_cam, W_cam]
            alpha (float): Overlay transparency (0=only image, 1=only CAM)
            colormap: OpenCV colormap
        
        Returns:
            np.ndarray: Visualization [H, W, C]
        """
        # Resize CAM to match image size
        h, w = image.shape[:2]
        cam_resized = cv2.resize(cam, (w, h))
        
        # Convert to heatmap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), colormap)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        heatmap = heatmap.astype(np.float32) / 255
        
        # Overlay
        visualization = alpha * heatmap + (1 - alpha) * image
        visualization = np.clip(visualization, 0, 1)
        
        return visualization


def get_target_layer(model, model_name='resnet50'):
    """
    Get the appropriate target layer for Grad-CAM.
    
    Args:
        model (nn.Module): The model
        model_name (str): Model architecture name
    
    Returns:
        nn.Module: Target layer (last conv layer)
    """
    if 'resnet' in model_name.lower():
        # For ResNet50CIFAR (has backbone attribute)
        if hasattr(model, 'backbone'):
            return model.backbone.layer4[-1].conv2
        # For standard ResNet
        elif hasattr(model, 'layer4'):
            return model.layer4[-1].conv2
        else:
            raise ValueError("ResNet model structure not recognized")
    elif 'vgg' in model_name.lower():
        # For VGG, use the last conv layer
        return model.features[-1]
    else:
        # Default: try to find last conv layer
        for module in reversed(list(model.modules())):
            if isinstance(module, nn.Conv2d):
                return module
        raise ValueError(f"Could not find target layer for {model_name}")


def compare_gradcam(
    model1, model2, 
    images, labels, class_names,
    model1_name='Baseline', model2_name='Best',
    target_classes=None,
    num_samples=4,
    save_path=None
):
    """
    Compare Grad-CAM visualizations between two models.
    
    Args:
        model1, model2: Models to compare
        images (torch.Tensor): Images [B, C, H, W]
        labels (torch.Tensor): True labels [B]
        class_names (list): Class names
        model1_name, model2_name: Model names for display
        target_classes (list): Specific classes to visualize
        num_samples (int): Number of samples per class
        save_path (str): Path to save figure
    """
    device = next(model1.parameters()).device
    images = images.to(device)
    
    # Create Grad-CAM instances
    layer1 = get_target_layer(model1, 'resnet50')
    layer2 = get_target_layer(model2, 'resnet50')
    
    gradcam1 = GradCAM(model1, layer1)
    gradcam2 = GradCAM(model2, layer2)
    
    # Denormalization
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1).to(device)
    std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1).to(device)
    
    # Select samples
    if target_classes is None:
        target_classes = [7, 8, 9]  # Minority classes
    
    selected_indices = []
    for cls in target_classes:
        cls_indices = (labels == cls).nonzero(as_tuple=True)[0]
        if len(cls_indices) >= num_samples:
            selected = cls_indices[:num_samples]
        else:
            selected = cls_indices
        selected_indices.extend(selected.tolist())
    
    n_samples = len(selected_indices)
    
    # Create figure
    fig, axes = plt.subplots(n_samples, 4, figsize=(16, 4 * n_samples))
    if n_samples == 1:
        axes = axes.reshape(1, -1)
    
    for idx, sample_idx in enumerate(selected_indices):
        image = images[sample_idx:sample_idx+1]
        label = labels[sample_idx].item()
        
        # Denormalize for display
        img_display = (image * std + mean).squeeze(0).permute(1, 2, 0).cpu().numpy()
        img_display = np.clip(img_display, 0, 1)
        
        # Model 1 prediction and CAM
        with torch.no_grad():
            output1 = model1(image)
            pred1 = output1.argmax(dim=1).item()
            conf1 = torch.softmax(output1, dim=1)[0, pred1].item()
        
        cam1, _, _ = gradcam1.generate_cam(image, target_class=label)
        viz1 = gradcam1.visualize_cam(img_display, cam1)
        
        # Model 2 prediction and CAM
        with torch.no_grad():
            output2 = model2(image)
            pred2 = output2.argmax(dim=1).item()
            conf2 = torch.softmax(output2, dim=1)[0, pred2].item()
        
        cam2, _, _ = gradcam2.generate_cam(image, target_class=label)
        viz2 = gradcam2.visualize_cam(img_display, cam2)
        
        # Plot
        # Original image
        axes[idx, 0].imshow(img_display)
        axes[idx, 0].set_title(f'Original\nTrue: {class_names[label]}', fontsize=10)
        axes[idx, 0].axis('off')
        
        # Model 1 prediction
        color1 = 'green' if pred1 == label else 'red'
        axes[idx, 1].imshow(img_display)
        axes[idx, 1].set_title(f'{model1_name}\nPred: {class_names[pred1]} ({conf1:.2f})',
                               fontsize=10, color=color1, fontweight='bold')
        axes[idx, 1].axis('off')
        
        # Model 1 Grad-CAM
        axes[idx, 2].imshow(viz1)
        axes[idx, 2].set_title(f'{model1_name} Grad-CAM', fontsize=10)
        axes[idx, 2].axis('off')
        
        # Model 2 Grad-CAM
        axes[idx, 3].imshow(viz2)
        color2 = 'green' if pred2 == label else 'red'
        axes[idx, 3].set_title(f'{model2_name} Grad-CAM\nPred: {class_names[pred2]} ({conf2:.2f})',
                               fontsize=10, color=color2, fontweight='bold')
        axes[idx, 3].axis('off')
    
    plt.suptitle(f'Grad-CAM Comparison: {model1_name} vs {model2_name}\n(Focus on Minority Classes)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Grad-CAM comparison saved to: {save_path}")
    
    plt.show()


def analyze_attention_quality(
    model, images, labels, class_names,
    save_path=None
):
    """
    Analyze attention quality: Does model focus on object or background?
    
    Args:
        model: Model to analyze
        images (torch.Tensor): Images [B, C, H, W]
        labels (torch.Tensor): Labels [B]
        class_names (list): Class names
        save_path (str): Path to save analysis
    """
    device = next(model.parameters()).device
    images = images.to(device)
    
    layer = get_target_layer(model, 'resnet50')
    gradcam = GradCAM(model, layer)
    
    # Denormalization
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1).to(device)
    std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1).to(device)
    
    # Analyze attention distribution
    attention_stats = {
        'center_attention': [],  # % attention in center region
        'edge_attention': [],    # % attention in edge region
        'peak_intensity': [],    # Maximum CAM value
        'attention_spread': []   # Std of CAM values
    }
    
    for i in range(len(images)):
        image = images[i:i+1]
        label = labels[i].item()
        
        cam, _, _ = gradcam.generate_cam(image, target_class=label)
        
        h, w = cam.shape
        center_h, center_w = h // 2, w // 2
        margin = min(h, w) // 4
        
        # Center region (middle 50%)
        center_cam = cam[center_h-margin:center_h+margin, center_w-margin:center_w+margin]
        center_attn = center_cam.mean()
        
        # Edge region (outer 25% on each side)
        edge_margin = min(h, w) // 8
        edge_cam = np.concatenate([
            cam[:edge_margin, :].flatten(),
            cam[-edge_margin:, :].flatten(),
            cam[:, :edge_margin].flatten(),
            cam[:, -edge_margin:].flatten()
        ])
        edge_attn = edge_cam.mean()
        
        # Statistics
        attention_stats['center_attention'].append(center_attn)
        attention_stats['edge_attention'].append(edge_attn)
        attention_stats['peak_intensity'].append(cam.max())
        attention_stats['attention_spread'].append(cam.std())
    
    # Convert to arrays
    for key in attention_stats:
        attention_stats[key] = np.array(attention_stats[key])
    
    # Print analysis
    print("\n" + "="*70)
    print("ATTENTION QUALITY ANALYSIS")
    print("="*70)
    
    print(f"\nCenter Attention:  {attention_stats['center_attention'].mean():.4f} ± {attention_stats['center_attention'].std():.4f}")
    print(f"Edge Attention:    {attention_stats['edge_attention'].mean():.4f} ± {attention_stats['edge_attention'].std():.4f}")
    print(f"Peak Intensity:    {attention_stats['peak_intensity'].mean():.4f} ± {attention_stats['peak_intensity'].std():.4f}")
    print(f"Attention Spread:  {attention_stats['attention_spread'].mean():.4f} ± {attention_stats['attention_spread'].std():.4f}")
    
    ratio = attention_stats['center_attention'].mean() / (attention_stats['edge_attention'].mean() + 1e-8)
    print(f"\nCenter/Edge Ratio: {ratio:.2f}")
    
    if ratio > 1.5:
        print("  ✓ Model focuses on center (likely object)")
    elif ratio > 1.0:
        print("  ⚠️  Model somewhat focuses on center")
    else:
        print("  ❌ Model focuses on edges (possibly background)")
    
    return attention_stats


# Testing
if __name__ == "__main__":
    import sys
    sys.path.append('.')
    
    from data_utils import ImbalancedCIFAR10, get_default_imbalance
    from models import ResNet50CIFAR
    
    print("\n" + "="*70)
    print("GRAD-CAM - MODULE TEST")
    print("="*70)
    
    # Load data
    print("\nLoading CIFAR-10...")
    cifar = ImbalancedCIFAR10(root='./data', imbalance_ratio=get_default_imbalance())
    _, test_loader = cifar.get_loaders(batch_size=32)
    
    # Get sample images
    images, labels = next(iter(test_loader))
    
    # Create model
    print("\nCreating model...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ResNet50CIFAR(num_classes=10, pretrained=True).to(device)
    model.eval()
    
    print(f"✓ Device: {device}")
    print(f"✓ Model created")
    
    # Test Grad-CAM
    print("\n" + "="*70)
    print("TESTING GRAD-CAM")
    print("="*70)
    
    target_layer = get_target_layer(model, 'resnet50')
    print(f"\n✓ Target layer: {target_layer}")
    
    gradcam = GradCAM(model, target_layer)
    
    # Generate CAM for first image
    image = images[0:1].to(device)
    label = labels[0].item()
    
    print(f"\nGenerating CAM for class: {cifar.class_names[label]}")
    cam, pred_class, score = gradcam.generate_cam(image, target_class=label)
    
    print(f"✓ CAM shape: {cam.shape}")
    print(f"✓ Predicted class: {cifar.class_names[pred_class]}")
    print(f"✓ Confidence: {score:.4f}")
    print(f"✓ CAM range: [{cam.min():.4f}, {cam.max():.4f}]")
    
    # Visualize
    print("\nGenerating visualization...")
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1).to(device)
    std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1).to(device)
    img_display = (image * std + mean).squeeze(0).permute(1, 2, 0).cpu().numpy()
    img_display = np.clip(img_display, 0, 1)
    
    visualization = gradcam.visualize_cam(img_display, cam)
    
    print(f"✓ Visualization shape: {visualization.shape}")
    
    # Test attention quality analysis
    print("\n" + "="*70)
    print("TESTING ATTENTION QUALITY ANALYSIS")
    print("="*70)
    
    stats = analyze_attention_quality(
        model,
        images[:10].to(device),
        labels[:10],
        cifar.class_names
    )
    
    print("\n" + "="*70)
    print("✓ Grad-CAM Module Test Complete!")
    print("="*70)
