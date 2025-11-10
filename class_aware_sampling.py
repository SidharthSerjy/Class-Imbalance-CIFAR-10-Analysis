"""
Class-Aware Sampling for Imbalanced Learning.

Provides sampling strategies that balance batch composition:
- ClassAwareSampler: Ensures similar number of samples per class in each batch
- HybridSampler: Combines class-aware and standard sampling
- Utilities for batch analysis and visualization
"""

import torch
import numpy as np
from torch.utils.data import Sampler, DataLoader
from collections import Counter
import matplotlib.pyplot as plt


class ClassAwareSampler(Sampler):
    """
    Class-Aware Sampler for balanced batch composition.
    
    Ensures each batch contains approximately equal number of samples
    from each class by oversampling minority classes and undersampling
    majority classes.
    
    Strategy:
    - Calculate samples needed per epoch per class
    - Oversample minority classes (with replacement)
    - Undersample majority classes (without replacement)
    - Shuffle to create balanced batches
    """
    
    def __init__(self, dataset, labels, num_classes=10, samples_per_class=None, random_seed=42):
        """
        Initialize Class-Aware Sampler.
        
        Args:
            dataset: PyTorch dataset
            labels (np.ndarray): Class labels for all samples
            num_classes (int): Number of classes
            samples_per_class (int): Target samples per class per epoch
                                    If None, uses average class count
            random_seed (int): Random seed for reproducibility
        """
        self.dataset = dataset
        self.labels = labels
        self.num_classes = num_classes
        self.random_seed = random_seed
        
        # Count samples per class
        self.class_counts = Counter(labels)
        self.class_indices = {
            c: np.where(labels == c)[0] for c in range(num_classes)
        }
        
        # Determine samples per class
        if samples_per_class is None:
            # Use average as target (balanced)
            total_samples = len(labels)
            self.samples_per_class = total_samples // num_classes
        else:
            self.samples_per_class = samples_per_class
        
        # Total samples per epoch
        self.num_samples = self.samples_per_class * num_classes
        
        # Set random seed
        np.random.seed(random_seed)
    
    def __iter__(self):
        """
        Generate indices for one epoch.
        
        Returns:
            iterator: Indices for sampling
        """
        indices = []
        
        for class_idx in range(self.num_classes):
            class_indices = self.class_indices[class_idx]
            class_count = len(class_indices)
            
            if class_count >= self.samples_per_class:
                # Undersample (without replacement)
                selected = np.random.choice(
                    class_indices,
                    size=self.samples_per_class,
                    replace=False
                )
            else:
                # Oversample (with replacement)
                selected = np.random.choice(
                    class_indices,
                    size=self.samples_per_class,
                    replace=True
                )
            
            indices.extend(selected)
        
        # Shuffle all indices
        indices = np.array(indices)
        np.random.shuffle(indices)
        
        return iter(indices)
    
    def __len__(self):
        """Return number of samples per epoch."""
        return self.num_samples
    
    def get_effective_distribution(self):
        """
        Get the effective class distribution per epoch.
        
        Returns:
            dict: Class index -> number of samples per epoch
        """
        return {i: self.samples_per_class for i in range(self.num_classes)}
    
    def print_info(self):
        """Print sampler information."""
        print("\n" + "="*70)
        print("CLASS-AWARE SAMPLER INFO")
        print("="*70)
        
        print(f"\nSamples per class per epoch: {self.samples_per_class}")
        print(f"Total samples per epoch: {self.num_samples}")
        
        print("\nOriginal vs Effective Distribution:")
        print("-"*70)
        print(f"{'Class':<10} {'Original':<15} {'Effective':<15} {'Change':<15}")
        print("-"*70)
        
        for i in range(self.num_classes):
            original = self.class_counts[i]
            effective = self.samples_per_class
            change = effective - original
            change_pct = (change / original) * 100
            
            print(f"{i:<10} {original:<15} {effective:<15} "
                  f"{change:+d} ({change_pct:+.1f}%)")
        
        print("-"*70)


class HybridSampler(Sampler):
    """
    Hybrid Sampler: Class-aware for first N epochs, then standard.
    
    Strategy:
    - Use class-aware sampling early to establish balanced learning
    - Switch to standard sampling later to see natural distribution
    - Smoothly transitions between strategies
    """
    
    def __init__(self, dataset, labels, num_classes=10, 
                 switch_epoch=10, current_epoch=0,
                 samples_per_class=None, random_seed=42):
        """
        Initialize Hybrid Sampler.
        
        Args:
            dataset: PyTorch dataset
            labels (np.ndarray): Class labels for all samples
            num_classes (int): Number of classes
            switch_epoch (int): Epoch to switch from class-aware to standard
            current_epoch (int): Current epoch (updated externally)
            samples_per_class (int): Target samples per class (for class-aware phase)
            random_seed (int): Random seed
        """
        self.dataset = dataset
        self.labels = labels
        self.num_classes = num_classes
        self.switch_epoch = switch_epoch
        self.current_epoch = current_epoch
        self.random_seed = random_seed
        
        # Create class-aware sampler
        self.class_aware_sampler = ClassAwareSampler(
            dataset, labels, num_classes, samples_per_class, random_seed
        )
        
        # Standard sampling: use all indices
        self.standard_indices = np.arange(len(labels))
        
        np.random.seed(random_seed)
    
    def set_epoch(self, epoch):
        """Update current epoch."""
        self.current_epoch = epoch
    
    def __iter__(self):
        """Generate indices based on current epoch."""
        if self.current_epoch < self.switch_epoch:
            # Use class-aware sampling
            return iter(self.class_aware_sampler)
        else:
            # Use standard sampling (shuffle all indices)
            indices = self.standard_indices.copy()
            np.random.shuffle(indices)
            return iter(indices)
    
    def __len__(self):
        """Return number of samples per epoch."""
        if self.current_epoch < self.switch_epoch:
            return len(self.class_aware_sampler)
        else:
            return len(self.standard_indices)
    
    def print_info(self):
        """Print sampler information."""
        print("\n" + "="*70)
        print("HYBRID SAMPLER INFO")
        print("="*70)
        
        print(f"\nSwitch Epoch: {self.switch_epoch}")
        print(f"Current Epoch: {self.current_epoch}")
        print(f"Current Strategy: {'Class-Aware' if self.current_epoch < self.switch_epoch else 'Standard'}")
        
        print("\nClass-Aware Phase (Epochs 0-{})".format(self.switch_epoch - 1))
        self.class_aware_sampler.print_info()
        
        print("\nStandard Phase (Epochs {}+)".format(self.switch_epoch))
        print(f"Samples per epoch: {len(self.standard_indices)}")


def analyze_batch_distribution(loader, num_batches=10):
    """
    Analyze class distribution in batches.
    
    Args:
        loader (DataLoader): Data loader to analyze
        num_batches (int): Number of batches to analyze
    
    Returns:
        dict: Statistics about batch distributions
    """
    batch_distributions = []
    
    for i, (images, labels) in enumerate(loader):
        if i >= num_batches:
            break
        
        # Count classes in this batch
        batch_dist = Counter(labels.numpy())
        batch_distributions.append(batch_dist)
    
    # Compute statistics
    num_classes = max(max(d.keys()) for d in batch_distributions) + 1
    
    # Get counts per class across batches
    class_counts = {c: [] for c in range(num_classes)}
    for dist in batch_distributions:
        for c in range(num_classes):
            class_counts[c].append(dist.get(c, 0))
    
    # Compute mean and std
    stats = {}
    for c in range(num_classes):
        counts = class_counts[c]
        stats[c] = {
            'mean': np.mean(counts),
            'std': np.std(counts),
            'min': np.min(counts),
            'max': np.max(counts)
        }
    
    return stats


def print_batch_analysis(stats, class_names=None):
    """
    Print batch distribution analysis.
    
    Args:
        stats (dict): Statistics from analyze_batch_distribution
        class_names (list): Class names (optional)
    """
    print("\n" + "="*70)
    print("BATCH DISTRIBUTION ANALYSIS")
    print("="*70)
    
    print("\nSamples per class per batch:")
    print("-"*70)
    print(f"{'Class':<10} {'Name':<15} {'Mean':<10} {'Std':<10} {'Min':<10} {'Max':<10}")
    print("-"*70)
    
    num_classes = len(stats)
    for c in range(num_classes):
        name = class_names[c] if class_names else f"Class {c}"
        s = stats[c]
        print(f"{c:<10} {name:<15} {s['mean']:<10.2f} {s['std']:<10.2f} "
              f"{s['min']:<10} {s['max']:<10}")
    
    print("-"*70)
    
    # Compute balance metric (coefficient of variation)
    means = [stats[c]['mean'] for c in range(num_classes)]
    stds = [stats[c]['std'] for c in range(num_classes)]
    
    overall_cv = np.std(means) / np.mean(means)
    print(f"\nBatch Balance (CV of means): {overall_cv:.4f}")
    print("  (Lower = more balanced batches)")
    
    if overall_cv < 0.2:
        print("  ✓ Highly balanced batches")
    elif overall_cv < 0.5:
        print("  ⚠️  Moderately balanced batches")
    else:
        print("  ❌ Imbalanced batches")


def plot_batch_distributions(loader, num_batches=20, class_names=None, save_path=None):
    """
    Visualize batch class distributions.
    
    Args:
        loader (DataLoader): Data loader
        num_batches (int): Number of batches to plot
        class_names (list): Class names (optional)
        save_path (str): Path to save figure (optional)
    """
    batch_distributions = []
    
    for i, (images, labels) in enumerate(loader):
        if i >= num_batches:
            break
        batch_dist = Counter(labels.numpy())
        batch_distributions.append(batch_dist)
    
    # Prepare data for plotting
    num_classes = max(max(d.keys()) for d in batch_distributions) + 1
    
    # Create matrix: batches x classes
    data_matrix = np.zeros((num_batches, num_classes))
    for i, dist in enumerate(batch_distributions):
        for c in range(num_classes):
            data_matrix[i, c] = dist.get(c, 0)
    
    # Plot heatmap
    fig, ax = plt.subplots(figsize=(12, 6))
    
    im = ax.imshow(data_matrix.T, aspect='auto', cmap='YlOrRd', interpolation='nearest')
    
    # Labels
    ax.set_xlabel('Batch Number', fontsize=12)
    ax.set_ylabel('Class', fontsize=12)
    ax.set_title('Class Distribution Across Batches', fontsize=14)
    
    # Y-axis: class names or indices
    if class_names:
        ax.set_yticks(range(num_classes))
        ax.set_yticklabels(class_names)
    else:
        ax.set_yticks(range(num_classes))
    
    # X-axis: batch numbers
    ax.set_xticks(range(0, num_batches, max(1, num_batches // 10)))
    
    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Samples per Batch', rotation=270, labelpad=20)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\n✓ Batch distribution plot saved to: {save_path}")
    
    plt.show()


def compare_samplers(dataset, labels, batch_size=64, num_batches=20, class_names=None):
    """
    Compare standard vs class-aware sampling.
    
    Args:
        dataset: PyTorch dataset
        labels (np.ndarray): Class labels
        batch_size (int): Batch size
        num_batches (int): Number of batches to analyze
        class_names (list): Class names (optional)
    """
    num_classes = len(np.unique(labels))
    
    # Standard sampler
    print("\n" + "="*70)
    print("STANDARD SAMPLING")
    print("="*70)
    
    standard_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )
    
    standard_stats = analyze_batch_distribution(standard_loader, num_batches)
    print_batch_analysis(standard_stats, class_names)
    
    # Class-aware sampler
    print("\n" + "="*70)
    print("CLASS-AWARE SAMPLING")
    print("="*70)
    
    class_aware_sampler = ClassAwareSampler(
        dataset, labels, num_classes,
        samples_per_class=None
    )
    class_aware_sampler.print_info()
    
    class_aware_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=class_aware_sampler,
        num_workers=0
    )
    
    class_aware_stats = analyze_batch_distribution(class_aware_loader, num_batches)
    print_batch_analysis(class_aware_stats, class_names)
    
    # Plot comparison
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Standard sampling plot
    standard_means = [standard_stats[c]['mean'] for c in range(num_classes)]
    standard_stds = [standard_stats[c]['std'] for c in range(num_classes)]
    
    axes[0].bar(range(num_classes), standard_means, yerr=standard_stds,
                color='steelblue', alpha=0.7, capsize=5)
    axes[0].set_xlabel('Class')
    axes[0].set_ylabel('Samples per Batch')
    axes[0].set_title('Standard Sampling\n(Imbalanced Batches)')
    axes[0].set_xticks(range(num_classes))
    if class_names:
        axes[0].set_xticklabels(class_names, rotation=45, ha='right')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Class-aware sampling plot
    class_aware_means = [class_aware_stats[c]['mean'] for c in range(num_classes)]
    class_aware_stds = [class_aware_stats[c]['std'] for c in range(num_classes)]
    
    axes[1].bar(range(num_classes), class_aware_means, yerr=class_aware_stds,
                color='green', alpha=0.7, capsize=5)
    axes[1].set_xlabel('Class')
    axes[1].set_ylabel('Samples per Batch')
    axes[1].set_title('Class-Aware Sampling\n(Balanced Batches)')
    axes[1].set_xticks(range(num_classes))
    if class_names:
        axes[1].set_xticklabels(class_names, rotation=45, ha='right')
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('sampler_comparison.png', dpi=150, bbox_inches='tight')
    print("\n✓ Comparison plot saved to: sampler_comparison.png")
    plt.show()


# Example usage and testing
if __name__ == "__main__":
    import sys
    sys.path.append('.')
    
    from data_utils import ImbalancedCIFAR10, get_default_imbalance
    
    print("\n" + "="*70)
    print("CLASS-AWARE SAMPLING - MODULE TEST")
    print("="*70)
    
    # Load imbalanced CIFAR-10
    print("\nLoading imbalanced CIFAR-10...")
    cifar = ImbalancedCIFAR10(
        root='./data',
        imbalance_ratio=get_default_imbalance(),
        random_seed=42
    )
    
    # Print original distribution
    cifar.print_statistics()
    
    # Test Class-Aware Sampler
    print("\n" + "="*70)
    print("TESTING CLASS-AWARE SAMPLER")
    print("="*70)
    
    class_aware_sampler = ClassAwareSampler(
        cifar.train_dataset,
        cifar.train_labels,
        num_classes=10
    )
    
    class_aware_sampler.print_info()
    
    # Create loaders
    standard_loader = DataLoader(
        cifar.train_dataset,
        batch_size=64,
        shuffle=True,
        num_workers=2
    )
    
    class_aware_loader = DataLoader(
        cifar.train_dataset,
        batch_size=64,
        sampler=class_aware_sampler,
        num_workers=2
    )
    
    # Compare samplers
    print("\n" + "="*70)
    print("COMPARING SAMPLERS")
    print("="*70)
    
    compare_samplers(
        cifar.train_dataset,
        cifar.train_labels,
        batch_size=64,
        num_batches=20,
        class_names=cifar.class_names
    )
    
    # Test Hybrid Sampler
    print("\n" + "="*70)
    print("TESTING HYBRID SAMPLER")
    print("="*70)
    
    hybrid_sampler = HybridSampler(
        cifar.train_dataset,
        cifar.train_labels,
        num_classes=10,
        switch_epoch=10,
        current_epoch=0
    )
    
    hybrid_sampler.print_info()
    
    # Simulate epoch progression
    print("\nSimulating epoch progression...")
    for epoch in [0, 5, 10, 15]:
        hybrid_sampler.set_epoch(epoch)
        print(f"\nEpoch {epoch}: Using {'Class-Aware' if epoch < 10 else 'Standard'} sampling")
        print(f"  Samples per epoch: {len(hybrid_sampler)}")
    
    print("\n" + "="*70)
    print("✓ Class-Aware Sampling Module Test Complete!")
    print("="*70)
