"""
Data utilities for imbalanced CIFAR-10 dataset.

This module provides tools to create CIFAR-10 datasets with configurable
class imbalance ratios for studying imbalanced learning problems.
"""

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter


def get_default_imbalance():
    """
    Returns the default imbalance ratio configuration.
    
    This creates severe imbalance with:
    - Classes 0-6: Decreasing ratios (100% to 10%)
    - Classes 7-9: Minority classes (5% each)
    
    Returns:
        dict: Class index -> imbalance ratio (0.0 to 1.0)
    """
    return {
        0: 1.0,   # airplane: 100% (5000 samples)
        1: 0.6,   # automobile: 60% (3000 samples)
        2: 0.4,   # bird: 40% (2000 samples)
        3: 0.3,   # cat: 30% (1500 samples)
        4: 0.2,   # deer: 20% (1000 samples)
        5: 0.1,   # dog: 10% (500 samples)
        6: 0.1,   # frog: 10% (500 samples)
        7: 0.05,  # horse: 5% (250 samples) - MINORITY
        8: 0.05,  # ship: 5% (250 samples) - MINORITY
        9: 0.05,  # truck: 5% (250 samples) - MINORITY
    }


class ImbalancedCIFAR10:
    """
    CIFAR-10 dataset with configurable class imbalance.
    
    This class handles:
    - Loading CIFAR-10 (with automatic download)
    - Creating imbalanced training set
    - Keeping balanced test set
    - Computing class distributions and weights
    - Visualization
    """
    
    def __init__(self, root='./data', imbalance_ratio=None, random_seed=42):
        """
        Initialize imbalanced CIFAR-10 dataset.
        
        Args:
            root (str): Root directory for dataset storage
            imbalance_ratio (dict): Class index -> ratio (0.0 to 1.0)
                                   If None, uses get_default_imbalance()
            random_seed (int): Random seed for reproducibility
        """
        self.root = root
        self.random_seed = random_seed
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)
        
        # Use default imbalance if not provided
        if imbalance_ratio is None:
            imbalance_ratio = get_default_imbalance()
        self.imbalance_ratio = imbalance_ratio
        
        # CIFAR-10 class names
        self.class_names = [
            'airplane', 'automobile', 'bird', 'cat', 'deer',
            'dog', 'frog', 'horse', 'ship', 'truck'
        ]
        self.num_classes = 10
        
        # Data transforms
        self.train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.4914, 0.4822, 0.4465],
                std=[0.2023, 0.1994, 0.2010]
            )
        ])
        
        self.test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.4914, 0.4822, 0.4465],
                std=[0.2023, 0.1994, 0.2010]
            )
        ])
        
        # Load datasets
        self._load_datasets()
        
        # Create imbalanced training set
        self._create_imbalanced_dataset()
        
        # Compute statistics
        self._compute_statistics()
    
    def _load_datasets(self):
        """Load original CIFAR-10 datasets."""
        # Load full training set (without transforms for now)
        self.train_dataset_full = torchvision.datasets.CIFAR10(
            root=self.root,
            train=True,
            download=True,
            transform=None
        )
        
        # Load test set
        self.test_dataset = torchvision.datasets.CIFAR10(
            root=self.root,
            train=False,
            download=True,
            transform=self.test_transform
        )
        
        # Get original labels
        self.original_labels = np.array(self.train_dataset_full.targets)
    
    def _create_imbalanced_dataset(self):
        """Create imbalanced training set based on imbalance ratios."""
        indices_to_keep = []
        
        for class_idx in range(self.num_classes):
            # Get all indices for this class
            class_indices = np.where(self.original_labels == class_idx)[0]
            
            # Calculate number of samples to keep
            num_original = len(class_indices)
            ratio = self.imbalance_ratio.get(class_idx, 1.0)
            num_to_keep = int(num_original * ratio)
            
            # Randomly sample indices
            np.random.seed(self.random_seed + class_idx)  # Different seed per class
            selected_indices = np.random.choice(
                class_indices,
                size=num_to_keep,
                replace=False
            )
            
            indices_to_keep.extend(selected_indices)
        
        # Create subset
        indices_to_keep = np.array(indices_to_keep)
        np.random.shuffle(indices_to_keep)  # Shuffle for good measure
        
        # Create imbalanced dataset with transforms
        self.train_dataset_full.transform = self.train_transform
        self.train_dataset = Subset(self.train_dataset_full, indices_to_keep)
        
        # Store imbalanced labels
        self.train_labels = self.original_labels[indices_to_keep]
    
    def _compute_statistics(self):
        """Compute class distributions and other statistics."""
        # Training distribution (imbalanced)
        self.train_distribution = Counter(self.train_labels)
        self.train_distribution = {
            i: self.train_distribution.get(i, 0) 
            for i in range(self.num_classes)
        }
        
        # Test distribution (balanced)
        test_labels = np.array(self.test_dataset.targets)
        self.test_distribution = Counter(test_labels)
        self.test_distribution = {
            i: self.test_distribution.get(i, 0)
            for i in range(self.num_classes)
        }
        
        # Original distribution
        self.original_distribution = Counter(self.original_labels)
        self.original_distribution = {
            i: self.original_distribution.get(i, 0)
            for i in range(self.num_classes)
        }
        
        # Compute imbalance factor
        counts = list(self.train_distribution.values())
        self.imbalance_factor = max(counts) / min(counts)
    
    def get_class_weights(self, method='inverse_frequency', beta=0.9999):
        """
        Compute class weights for loss reweighting.
        
        Args:
            method (str): 'inverse_frequency' or 'effective_number'
            beta (float): For effective number method (typically 0.9999)
        
        Returns:
            torch.Tensor: Class weights [num_classes]
        """
        counts = np.array([self.train_distribution[i] for i in range(self.num_classes)])
        
        if method == 'inverse_frequency':
            # Inverse of class frequency
            weights = 1.0 / counts
            weights = weights / weights.sum() * self.num_classes  # Normalize
        
        elif method == 'effective_number':
            # Effective number of samples (Cui et al. 2019)
            effective_num = 1.0 - np.power(beta, counts)
            weights = (1.0 - beta) / effective_num
            weights = weights / weights.sum() * self.num_classes  # Normalize
        
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return torch.FloatTensor(weights)
    
    def get_loaders(self, batch_size=128, num_workers=2, pin_memory=True):
        """
        Create data loaders for training and testing.
        
        Args:
            batch_size (int): Batch size
            num_workers (int): Number of worker processes
            pin_memory (bool): Pin memory for faster GPU transfer
        
        Returns:
            tuple: (train_loader, test_loader)
        """
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory
        )
        
        test_loader = DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory
        )
        
        return train_loader, test_loader
    
    def print_statistics(self):
        """Print dataset statistics."""
        print("\n" + "="*70)
        print("CIFAR-10 IMBALANCED DATASET STATISTICS")
        print("="*70)
        
        print(f"\nImbalance Factor: {self.imbalance_factor:.2f}:1")
        print(f"Total Training Samples: {len(self.train_dataset)}")
        print(f"Total Test Samples: {len(self.test_dataset)}")
        
        print("\nPer-Class Distribution:")
        print("-"*70)
        print(f"{'Class':<5} {'Name':<12} {'Original':<10} {'Imbalanced':<12} {'Ratio':<10}")
        print("-"*70)
        
        for i in range(self.num_classes):
            name = self.class_names[i]
            original = self.original_distribution[i]
            imbalanced = self.train_distribution[i]
            ratio = self.imbalance_ratio[i]
            
            print(f"{i:<5} {name:<12} {original:<10} {imbalanced:<12} {ratio:<10.2%}")
        
        print("-"*70)
        
        # Identify minority classes (< 10% of max)
        max_count = max(self.train_distribution.values())
        minority_threshold = 0.1 * max_count
        minority_classes = [
            i for i in range(self.num_classes)
            if self.train_distribution[i] < minority_threshold
        ]
        
        if minority_classes:
            print(f"\nMinority Classes (< 10% of max): {minority_classes}")
            for i in minority_classes:
                print(f"  - Class {i} ({self.class_names[i]}): {self.train_distribution[i]} samples")
    
    def plot_distribution(self, save_path=None):
        """
        Plot class distribution comparison.
        
        Args:
            save_path (str): Path to save figure (optional)
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Original distribution
        axes[0].bar(
            range(self.num_classes),
            [self.original_distribution[i] for i in range(self.num_classes)],
            color='steelblue',
            alpha=0.7
        )
        axes[0].set_xlabel('Class')
        axes[0].set_ylabel('Number of Samples')
        axes[0].set_title('Original CIFAR-10 (Balanced)')
        axes[0].set_xticks(range(self.num_classes))
        axes[0].set_xticklabels(self.class_names, rotation=45, ha='right')
        axes[0].grid(axis='y', alpha=0.3)
        
        # Imbalanced distribution
        colors = ['red' if self.imbalance_ratio[i] <= 0.1 else 'steelblue' 
                  for i in range(self.num_classes)]
        axes[1].bar(
            range(self.num_classes),
            [self.train_distribution[i] for i in range(self.num_classes)],
            color=colors,
            alpha=0.7
        )
        axes[1].set_xlabel('Class')
        axes[1].set_ylabel('Number of Samples')
        axes[1].set_title(f'Imbalanced CIFAR-10 (Factor: {self.imbalance_factor:.1f}:1)')
        axes[1].set_xticks(range(self.num_classes))
        axes[1].set_xticklabels(self.class_names, rotation=45, ha='right')
        axes[1].grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"\n✓ Distribution plot saved to: {save_path}")
        
        plt.show()


# Example usage
if __name__ == "__main__":
    # Create imbalanced dataset
    cifar = ImbalancedCIFAR10(
        root='./data',
        imbalance_ratio=get_default_imbalance(),
        random_seed=42
    )
    
    # Print statistics
    cifar.print_statistics()
    
    # Plot distribution
    cifar.plot_distribution(save_path='class_distribution.png')
    
    # Get data loaders
    train_loader, test_loader = cifar.get_loaders(batch_size=128)
    
    # Get class weights
    weights_inv = cifar.get_class_weights(method='inverse_frequency')
    weights_eff = cifar.get_class_weights(method='effective_number', beta=0.9999)
    
    print("\nClass Weights (Inverse Frequency):")
    print(weights_inv)
    print("\nClass Weights (Effective Number):")
    print(weights_eff)
