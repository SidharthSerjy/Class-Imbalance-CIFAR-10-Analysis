"""
t-SNE Visualization for Feature Analysis.

Visualizes high-dimensional features from the penultimate layer of neural networks
using t-SNE dimensionality reduction. Useful for analyzing how well the model
separates different classes, especially minority classes in imbalanced datasets.

Reference:
    "Visualizing Data using t-SNE" (van der Maaten & Hinton, JMLR 2008)
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import seaborn as sns


def extract_features(model, data_loader, device='cuda', max_samples=None):
    """
    Extract features from penultimate layer of model.
    
    Args:
        model (nn.Module): The model
        data_loader: Data loader
        device (str): Device
        max_samples (int): Maximum number of samples to extract
    
    Returns:
        tuple: (features, labels, predictions)
            - features: np.ndarray [N, D]
            - labels: np.ndarray [N]
            - predictions: np.ndarray [N]
    """
    model.eval()
    
    all_features = []
    all_labels = []
    all_predictions = []
    
    # Hook to extract features
    features_hook = []
    
    def hook_fn(module, input, output):
        features_hook.append(output.detach())
    
    # Register hook on penultimate layer
    # For ResNet50CIFAR, features come from backbone
    if hasattr(model, 'backbone'):
        # ResNet50CIFAR: hook the backbone output (before dropout and fc)
        handle = model.backbone.register_forward_hook(hook_fn)
    elif hasattr(model, 'avgpool'):
        # Standard ResNet: hook avgpool
        handle = model.avgpool.register_forward_hook(hook_fn)
    elif hasattr(model, 'fc'):
        # If no avgpool, use layer before fc
        handle = list(model.children())[-2].register_forward_hook(hook_fn)
    else:
        raise ValueError("Could not find penultimate layer")
    
    with torch.no_grad():
        total_samples = 0
        for images, labels in data_loader:
            if max_samples and total_samples >= max_samples:
                break
            
            images = images.to(device)
            labels = labels.to(device)
            
            # Clear hook storage
            features_hook.clear()
            
            # Forward pass
            outputs = model(images)
            
            # Get features
            features = features_hook[0]
            if features.dim() > 2:
                features = features.flatten(1)  # Flatten spatial dims
            
            # Get predictions
            predictions = outputs.argmax(dim=1)
            
            all_features.append(features.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_predictions.append(predictions.cpu().numpy())
            
            total_samples += len(images)
    
    # Remove hook
    handle.remove()
    
    # Concatenate
    features = np.concatenate(all_features, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    predictions = np.concatenate(all_predictions, axis=0)
    
    if max_samples:
        features = features[:max_samples]
        labels = labels[:max_samples]
        predictions = predictions[:max_samples]
    
    return features, labels, predictions


def visualize_tsne(
    features, labels, class_names,
    title='t-SNE Visualization',
    perplexity=30, n_iter=1000,
    highlight_classes=None,
    save_path=None
):
    """
    Visualize features using t-SNE.
    
    Args:
        features (np.ndarray): Features [N, D]
        labels (np.ndarray): Labels [N]
        class_names (list): Class names
        title (str): Plot title
        perplexity (int): t-SNE perplexity
        n_iter (int): t-SNE iterations
        highlight_classes (list): Classes to highlight (e.g., minority classes)
        save_path (str): Path to save figure
    
    Returns:
        np.ndarray: t-SNE embeddings [N, 2]
    """
    print(f"\nRunning t-SNE (perplexity={perplexity}, n_iter={n_iter})...")
    
    # Apply PCA first for faster t-SNE
    if features.shape[1] > 50:
        print(f"  Applying PCA: {features.shape[1]} → 50 dimensions")
        pca = PCA(n_components=50)
        features_pca = pca.fit_transform(features)
        print(f"  PCA explained variance: {pca.explained_variance_ratio_.sum():.2%}")
    else:
        features_pca = features
    
    # Run t-SNE
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        n_iter=n_iter,
        random_state=42,
        verbose=1
    )
    embeddings = tsne.fit_transform(features_pca)
    
    print("✓ t-SNE complete!")
    
    # Plot
    fig, ax = plt.subplots(figsize=(12, 10))
    
    num_classes = len(class_names)
    colors = plt.cm.tab10(np.linspace(0, 1, num_classes))
    
    # Plot each class
    for i in range(num_classes):
        mask = labels == i
        
        if highlight_classes and i in highlight_classes:
            # Highlight minority classes
            ax.scatter(
                embeddings[mask, 0], embeddings[mask, 1],
                c=[colors[i]], label=f'{class_names[i]} (minority)',
                alpha=0.8, s=50, edgecolors='black', linewidths=1.5
            )
        else:
            ax.scatter(
                embeddings[mask, 0], embeddings[mask, 1],
                c=[colors[i]], label=class_names[i],
                alpha=0.6, s=30
            )
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ t-SNE plot saved to: {save_path}")
    
    plt.show()
    
    return embeddings


def compare_tsne(
    model1, model2, data_loader,
    class_names,
    model1_name='Baseline', model2_name='Best',
    highlight_classes=None,
    max_samples=2000,
    device='cuda',
    save_path=None
):
    """
    Compare t-SNE visualizations between two models.
    
    Args:
        model1, model2: Models to compare
        data_loader: Data loader
        class_names (list): Class names
        model1_name, model2_name: Model names
        highlight_classes (list): Classes to highlight
        max_samples (int): Max samples to visualize
        device (str): Device
        save_path (str): Path to save figure
    """
    print("\n" + "="*70)
    print(f"COMPARING t-SNE: {model1_name} vs {model2_name}")
    print("="*70)
    
    # Extract features from both models
    print(f"\nExtracting features from {model1_name}...")
    features1, labels1, preds1 = extract_features(
        model1, data_loader, device, max_samples
    )
    
    print(f"\nExtracting features from {model2_name}...")
    features2, labels2, preds2 = extract_features(
        model2, data_loader, device, max_samples
    )
    
    print(f"\n✓ Features extracted: {features1.shape}")
    
    # Create side-by-side comparison
    fig, axes = plt.subplots(1, 2, figsize=(20, 9))
    
    # PCA preprocessing
    print("\nApplying PCA preprocessing...")
    pca1 = PCA(n_components=50)
    pca2 = PCA(n_components=50)
    features1_pca = pca1.fit_transform(features1)
    features2_pca = pca2.fit_transform(features2)
    
    # t-SNE
    print("\nRunning t-SNE for both models...")
    tsne = TSNE(n_components=2, perplexity=30, n_iter=1000, random_state=42, verbose=0)
    
    print(f"  {model1_name}...")
    embeddings1 = tsne.fit_transform(features1_pca)
    
    print(f"  {model2_name}...")
    embeddings2 = tsne.fit_transform(features2_pca)
    
    print("✓ t-SNE complete!")
    
    # Plot
    num_classes = len(class_names)
    colors = plt.cm.tab10(np.linspace(0, 1, num_classes))
    
    for ax, embeddings, labels, preds, name in [
        (axes[0], embeddings1, labels1, preds1, model1_name),
        (axes[1], embeddings2, labels2, preds2, model2_name)
    ]:
        # Plot each class
        for i in range(num_classes):
            mask = labels == i
            
            if highlight_classes and i in highlight_classes:
                # Highlight minority classes
                ax.scatter(
                    embeddings[mask, 0], embeddings[mask, 1],
                    c=[colors[i]], label=f'{class_names[i]} (minority)',
                    alpha=0.8, s=50, edgecolors='black', linewidths=1.5
                )
            else:
                ax.scatter(
                    embeddings[mask, 0], embeddings[mask, 1],
                    c=[colors[i]], label=class_names[i],
                    alpha=0.6, s=30
                )
        
        # Calculate accuracy
        accuracy = (preds == labels).mean()
        
        ax.set_title(f'{name}\n(Accuracy: {accuracy:.2%})',
                    fontsize=12, fontweight='bold')
        ax.set_xlabel('t-SNE Dimension 1', fontsize=10)
        ax.set_ylabel('t-SNE Dimension 2', fontsize=10)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        ax.grid(alpha=0.3)
    
    plt.suptitle('t-SNE Feature Space Comparison', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n✓ Comparison plot saved to: {save_path}")
    
    plt.show()
    
    return embeddings1, embeddings2


def analyze_cluster_quality(features, labels, class_names):
    """
    Analyze cluster quality metrics.
    
    Args:
        features (np.ndarray): Features [N, D]
        labels (np.ndarray): Labels [N]
        class_names (list): Class names
    
    Returns:
        dict: Cluster quality metrics
    """
    from sklearn.metrics import silhouette_score, calinski_harabasz_score
    
    print("\n" + "="*70)
    print("CLUSTER QUALITY ANALYSIS")
    print("="*70)
    
    # Overall metrics
    silhouette = silhouette_score(features, labels)
    calinski = calinski_harabasz_score(features, labels)
    
    print(f"\nOverall Metrics:")
    print(f"  Silhouette Score:        {silhouette:.4f} (higher = better separation)")
    print(f"  Calinski-Harabasz Score: {calinski:.2f} (higher = better defined clusters)")
    
    # Per-class analysis
    print(f"\nPer-Class Analysis:")
    print("-"*70)
    print(f"{'Class':<10} {'Name':<15} {'Samples':<10} {'Intra-Class Dist':<20} {'Inter-Class Dist':<20}")
    print("-"*70)
    
    num_classes = len(class_names)
    
    for i in range(num_classes):
        mask = labels == i
        class_features = features[mask]
        
        if len(class_features) < 2:
            continue
        
        # Intra-class distance (compactness)
        class_center = class_features.mean(axis=0)
        intra_dist = np.linalg.norm(class_features - class_center, axis=1).mean()
        
        # Inter-class distance (separation from other classes)
        other_features = features[~mask]
        if len(other_features) > 0:
            other_center = other_features.mean(axis=0)
            inter_dist = np.linalg.norm(class_center - other_center)
        else:
            inter_dist = 0
        
        print(f"{i:<10} {class_names[i]:<15} {len(class_features):<10} "
              f"{intra_dist:<20.4f} {inter_dist:<20.4f}")
    
    print("-"*70)
    
    # Interpretation
    print("\n💡 Interpretation:")
    if silhouette > 0.5:
        print("  ✓ Strong cluster separation")
    elif silhouette > 0.3:
        print("  ⚠️  Moderate cluster separation")
    else:
        print("  ❌ Weak cluster separation")
    
    return {
        'silhouette': silhouette,
        'calinski_harabasz': calinski
    }


def visualize_misclassifications(
    embeddings, labels, predictions, class_names,
    save_path=None
):
    """
    Visualize misclassifications in t-SNE space.
    
    Args:
        embeddings (np.ndarray): t-SNE embeddings [N, 2]
        labels (np.ndarray): True labels [N]
        predictions (np.ndarray): Predicted labels [N]
        class_names (list): Class names
        save_path (str): Path to save figure
    """
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Separate correct and incorrect predictions
    correct_mask = labels == predictions
    incorrect_mask = ~correct_mask
    
    num_classes = len(class_names)
    colors = plt.cm.tab10(np.linspace(0, 1, num_classes))
    
    # Plot correct predictions (smaller, transparent)
    for i in range(num_classes):
        mask = (labels == i) & correct_mask
        if mask.sum() > 0:
            ax.scatter(
                embeddings[mask, 0], embeddings[mask, 1],
                c=[colors[i]], label=f'{class_names[i]} (correct)',
                alpha=0.3, s=20
            )
    
    # Plot incorrect predictions (larger, with edge)
    ax.scatter(
        embeddings[incorrect_mask, 0], embeddings[incorrect_mask, 1],
        c='none', edgecolors='red', linewidths=2, s=100,
        label='Misclassified', marker='x'
    )
    
    ax.set_title('Misclassification Analysis in t-SNE Space',
                fontsize=14, fontweight='bold')
    ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    ax.grid(alpha=0.3)
    
    # Statistics
    total = len(labels)
    errors = incorrect_mask.sum()
    accuracy = correct_mask.mean()
    
    stats_text = f'Total: {total}\nErrors: {errors}\nAccuracy: {accuracy:.2%}'
    ax.text(0.02, 0.98, stats_text, transform=ax.transAxes,
           fontsize=10, verticalalignment='top',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Misclassification plot saved to: {save_path}")
    
    plt.show()


# Testing
if __name__ == "__main__":
    import sys
    sys.path.append('.')
    
    from data_utils import ImbalancedCIFAR10, get_default_imbalance
    from models import ResNet50CIFAR
    
    print("\n" + "="*70)
    print("t-SNE VISUALIZATION - MODULE TEST")
    print("="*70)
    
    # Load data
    print("\nLoading CIFAR-10...")
    cifar = ImbalancedCIFAR10(root='./data', imbalance_ratio=get_default_imbalance())
    _, test_loader = cifar.get_loaders(batch_size=128)
    
    # Create model
    print("\nCreating model...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ResNet50CIFAR(num_classes=10, pretrained=True).to(device)
    model.eval()
    
    print(f"✓ Device: {device}")
    
    # Extract features
    print("\n" + "="*70)
    print("TESTING FEATURE EXTRACTION")
    print("="*70)
    
    features, labels, predictions = extract_features(
        model, test_loader, device, max_samples=1000
    )
    
    print(f"\n✓ Features shape: {features.shape}")
    print(f"✓ Labels shape: {labels.shape}")
    print(f"✓ Predictions shape: {predictions.shape}")
    print(f"✓ Accuracy: {(predictions == labels).mean():.2%}")
    
    # Test t-SNE
    print("\n" + "="*70)
    print("TESTING t-SNE VISUALIZATION")
    print("="*70)
    
    embeddings = visualize_tsne(
        features, labels, cifar.class_names,
        title='t-SNE Test',
        perplexity=30, n_iter=500,  # Faster for testing
        highlight_classes=[7, 8, 9],
        save_path='tsne_test.png'
    )
    
    print(f"\n✓ Embeddings shape: {embeddings.shape}")
    
    # Test cluster quality
    print("\n" + "="*70)
    print("TESTING CLUSTER QUALITY ANALYSIS")
    print("="*70)
    
    metrics = analyze_cluster_quality(features, labels, cifar.class_names)
    
    print(f"\n✓ Silhouette: {metrics['silhouette']:.4f}")
    print(f"✓ Calinski-Harabasz: {metrics['calinski_harabasz']:.2f}")
    
    # Test misclassification visualization
    print("\n" + "="*70)
    print("TESTING MISCLASSIFICATION VISUALIZATION")
    print("="*70)
    
    visualize_misclassifications(
        embeddings, labels, predictions, cifar.class_names,
        save_path='misclassification_test.png'
    )
    
    print("\n" + "="*70)
    print("✓ t-SNE Module Test Complete!")
    print("="*70)
