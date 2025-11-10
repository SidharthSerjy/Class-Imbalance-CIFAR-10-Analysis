"""
Two-Stage Fine-Tuning for Imbalanced Learning.

Stage 1: Train on full imbalanced dataset with advanced loss
Stage 2: Fine-tune on balanced subset (cap each class to K samples)

Key Idea:
    - Stage 1 learns from all available data (including many majority samples)
    - Stage 2 refines with balanced data to reduce bias
    
Benefits:
    - Combines abundance of majority data with balanced fine-tuning
    - Often improves minority recall without hurting majority too much
"""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Subset, DataLoader
from collections import Counter


class BalancedSubsetSampler:
    """
    Creates a balanced subset by capping each class to K samples.
    """
    
    def __init__(self, labels, samples_per_class=500, random_seed=42):
        """
        Initialize balanced subset sampler.
        
        Args:
            labels (np.ndarray): All labels
            samples_per_class (int): Maximum samples per class (K)
            random_seed (int): Random seed
        """
        self.labels = labels
        self.samples_per_class = samples_per_class
        self.random_seed = random_seed
        
        np.random.seed(random_seed)
        
        # Get class indices
        self.num_classes = len(np.unique(labels))
        self.class_indices = {
            c: np.where(labels == c)[0] for c in range(self.num_classes)
        }
        
        # Select balanced subset
        self.selected_indices = self._select_balanced_indices()
    
    def _select_balanced_indices(self):
        """Select balanced indices."""
        selected = []
        
        for class_idx in range(self.num_classes):
            class_indices = self.class_indices[class_idx]
            n_samples = len(class_indices)
            
            if n_samples <= self.samples_per_class:
                # Use all samples if fewer than K
                selected.extend(class_indices)
            else:
                # Randomly sample K samples
                sampled = np.random.choice(
                    class_indices,
                    size=self.samples_per_class,
                    replace=False
                )
                selected.extend(sampled)
        
        # Shuffle
        selected = np.array(selected)
        np.random.shuffle(selected)
        
        return selected
    
    def get_indices(self):
        """Get selected indices."""
        return self.selected_indices
    
    def get_distribution(self):
        """Get class distribution of selected subset."""
        subset_labels = self.labels[self.selected_indices]
        distribution = Counter(subset_labels)
        return dict(distribution)
    
    def print_info(self, class_names=None):
        """Print subset information."""
        print("\n" + "="*70)
        print("BALANCED SUBSET INFO")
        print("="*70)
        
        print(f"\nSamples per class cap (K): {self.samples_per_class}")
        print(f"Total selected samples: {len(self.selected_indices)}")
        
        # Original distribution
        original_dist = Counter(self.labels)
        
        # Subset distribution
        subset_dist = self.get_distribution()
        
        print("\nOriginal vs Subset Distribution:")
        print("-"*70)
        print(f"{'Class':<10} {'Name':<15} {'Original':<12} {'Subset':<12} {'Reduction':<12}")
        print("-"*70)
        
        for c in range(self.num_classes):
            name = class_names[c] if class_names else f"Class {c}"
            orig = original_dist[c]
            subset = subset_dist.get(c, 0)
            reduction = orig - subset
            
            print(f"{c:<10} {name:<15} {orig:<12} {subset:<12} {reduction:<12} (-{reduction/orig*100:.1f}%)")
        
        print("-"*70)
        
        # Balance metric
        subset_counts = [subset_dist.get(c, 0) for c in range(self.num_classes)]
        cv = np.std(subset_counts) / np.mean(subset_counts)
        
        print(f"\nSubset Balance (CV): {cv:.4f}")
        if cv < 0.1:
            print("  ✓ Highly balanced")
        elif cv < 0.3:
            print("  ⚠️  Moderately balanced")
        else:
            print("  ❌ Still imbalanced")


def create_balanced_subset(dataset, labels, samples_per_class=500, random_seed=42):
    """
    Create a balanced subset of the dataset.
    
    Args:
        dataset: PyTorch dataset
        labels (np.ndarray): Labels for all samples
        samples_per_class (int): Maximum samples per class
        random_seed (int): Random seed
    
    Returns:
        tuple: (subset_dataset, subset_labels, sampler)
    """
    sampler = BalancedSubsetSampler(
        labels, 
        samples_per_class=samples_per_class,
        random_seed=random_seed
    )
    
    indices = sampler.get_indices()
    subset_dataset = Subset(dataset, indices)
    subset_labels = labels[indices]
    
    return subset_dataset, subset_labels, sampler


class TwoStageTrainer:
    """
    Two-stage training protocol.
    
    Stage 1: Train on full imbalanced dataset
    Stage 2: Fine-tune on balanced subset with lower learning rate
    """
    
    def __init__(
        self, model, train_dataset, train_labels, test_loader,
        criterion, device='cuda', metrics_tracker=None,
        stage1_epochs=20, stage1_lr=1e-3,
        stage2_epochs=5, stage2_lr=1e-4, stage2_k=500,
        save_dir='./checkpoints', experiment_name='two_stage'
    ):
        """
        Initialize two-stage trainer.
        
        Args:
            model (nn.Module): Model to train
            train_dataset: Training dataset
            train_labels (np.ndarray): Training labels
            test_loader: Test data loader
            criterion: Loss function
            device (str): Device
            metrics_tracker: Metrics tracker
            stage1_epochs (int): Stage 1 epochs
            stage1_lr (float): Stage 1 learning rate
            stage2_epochs (int): Stage 2 epochs
            stage2_lr (float): Stage 2 learning rate (should be lower)
            stage2_k (int): Samples per class for stage 2
            save_dir (str): Checkpoint directory
            experiment_name (str): Experiment name
        """
        self.model = model.to(device)
        self.train_dataset = train_dataset
        self.train_labels = train_labels
        self.test_loader = test_loader
        self.criterion = criterion
        self.device = device
        self.metrics_tracker = metrics_tracker
        
        # Stage 1 parameters
        self.stage1_epochs = stage1_epochs
        self.stage1_lr = stage1_lr
        
        # Stage 2 parameters
        self.stage2_epochs = stage2_epochs
        self.stage2_lr = stage2_lr
        self.stage2_k = stage2_k
        
        # Save directory
        from pathlib import Path
        self.save_dir = Path(save_dir) / experiment_name
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # History
        self.history = {
            'stage1': {'train_loss': [], 'train_acc': [], 
                      'test_loss': [], 'test_acc': [], 'test_balanced_acc': []},
            'stage2': {'train_loss': [], 'train_acc': [],
                      'test_loss': [], 'test_acc': [], 'test_balanced_acc': []}
        }
        
        self.best_balanced_acc = {'stage1': 0.0, 'stage2': 0.0}
        self.best_epoch = {'stage1': 0, 'stage2': 0}
    
    def train_stage1(self):
        """Stage 1: Train on full imbalanced dataset."""
        print("\n" + "="*70)
        print("STAGE 1: TRAINING ON FULL IMBALANCED DATASET")
        print("="*70)
        
        print(f"\nStage 1 Configuration:")
        print(f"  Epochs: {self.stage1_epochs}")
        print(f"  Learning Rate: {self.stage1_lr}")
        print(f"  Training Samples: {len(self.train_dataset)}")
        
        # Create data loader for full dataset
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=128,
            shuffle=True,
            num_workers=2,
            pin_memory=True
        )
        
        # Optimizer and scheduler
        from trainer import create_optimizer, create_scheduler
        optimizer = create_optimizer(self.model, 'adamw', 
                                     lr=self.stage1_lr, weight_decay=1e-4)
        scheduler = create_scheduler(optimizer, 'cosine', 
                                     num_epochs=self.stage1_epochs)
        
        # Training loop
        for epoch in range(self.stage1_epochs):
            print(f"\nStage 1 - Epoch {epoch+1}/{self.stage1_epochs}")
            print("-" * 70)
            
            # Train
            train_loss, train_acc = self._train_epoch(train_loader, optimizer)
            
            # Evaluate
            test_loss, test_acc, test_balanced_acc = self._evaluate()
            
            # Record history
            self.history['stage1']['train_loss'].append(train_loss)
            self.history['stage1']['train_acc'].append(train_acc)
            self.history['stage1']['test_loss'].append(test_loss)
            self.history['stage1']['test_acc'].append(test_acc)
            self.history['stage1']['test_balanced_acc'].append(test_balanced_acc)
            
            print(f"Train: Loss={train_loss:.4f}, Acc={train_acc:.4f}")
            print(f"Test:  Loss={test_loss:.4f}, Acc={test_acc:.4f}, Bal={test_balanced_acc:.4f}")
            
            # Track best
            if test_balanced_acc > self.best_balanced_acc['stage1']:
                self.best_balanced_acc['stage1'] = test_balanced_acc
                self.best_epoch['stage1'] = epoch + 1
                print(f"✓ Stage 1 - New best! ({test_balanced_acc:.4f})")
                
                # Save checkpoint
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': self.model.state_dict(),
                    'balanced_acc': test_balanced_acc
                }, self.save_dir / 'stage1_best.pth')
            
            scheduler.step()
        
        print(f"\n✓ Stage 1 Complete!")
        print(f"  Best: Epoch {self.best_epoch['stage1']} | Balanced Acc: {self.best_balanced_acc['stage1']:.4f}")
        
        # Load best stage 1 checkpoint for stage 2
        checkpoint = torch.load(self.save_dir / 'stage1_best.pth')
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"  Loaded best Stage 1 checkpoint for Stage 2")
    
    def train_stage2(self, class_names=None):
        """Stage 2: Fine-tune on balanced subset."""
        print("\n" + "="*70)
        print("STAGE 2: FINE-TUNING ON BALANCED SUBSET")
        print("="*70)
        
        print(f"\nStage 2 Configuration:")
        print(f"  Epochs: {self.stage2_epochs}")
        print(f"  Learning Rate: {self.stage2_lr} (lower than Stage 1)")
        print(f"  Samples per class (K): {self.stage2_k}")
        
        # Create balanced subset
        balanced_dataset, balanced_labels, sampler = create_balanced_subset(
            self.train_dataset,
            self.train_labels,
            samples_per_class=self.stage2_k,
            random_seed=42
        )
        
        sampler.print_info(class_names)
        
        # Create data loader for balanced subset
        train_loader = DataLoader(
            balanced_dataset,
            batch_size=128,
            shuffle=True,
            num_workers=2,
            pin_memory=True
        )
        
        # Optimizer with lower LR (no scheduler for stage 2)
        from trainer import create_optimizer
        optimizer = create_optimizer(self.model, 'adamw',
                                     lr=self.stage2_lr, weight_decay=1e-4)
        
        # Training loop
        for epoch in range(self.stage2_epochs):
            print(f"\nStage 2 - Epoch {epoch+1}/{self.stage2_epochs}")
            print("-" * 70)
            
            # Train
            train_loss, train_acc = self._train_epoch(train_loader, optimizer)
            
            # Evaluate
            test_loss, test_acc, test_balanced_acc = self._evaluate()
            
            # Record history
            self.history['stage2']['train_loss'].append(train_loss)
            self.history['stage2']['train_acc'].append(train_acc)
            self.history['stage2']['test_loss'].append(test_loss)
            self.history['stage2']['test_acc'].append(test_acc)
            self.history['stage2']['test_balanced_acc'].append(test_balanced_acc)
            
            print(f"Train: Loss={train_loss:.4f}, Acc={train_acc:.4f}")
            print(f"Test:  Loss={test_loss:.4f}, Acc={test_acc:.4f}, Bal={test_balanced_acc:.4f}")
            
            # Track best
            if test_balanced_acc > self.best_balanced_acc['stage2']:
                self.best_balanced_acc['stage2'] = test_balanced_acc
                self.best_epoch['stage2'] = epoch + 1
                print(f"✓ Stage 2 - New best! ({test_balanced_acc:.4f})")
                
                # Save checkpoint
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': self.model.state_dict(),
                    'balanced_acc': test_balanced_acc
                }, self.save_dir / 'stage2_best.pth')
        
        print(f"\n✓ Stage 2 Complete!")
        print(f"  Best: Epoch {self.best_epoch['stage2']} | Balanced Acc: {self.best_balanced_acc['stage2']:.4f}")
        
        # Load best stage 2 checkpoint for final evaluation
        checkpoint = torch.load(self.save_dir / 'stage2_best.pth')
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"  Loaded best Stage 2 checkpoint for evaluation")
    
    def _train_epoch(self, train_loader, optimizer):
        """Train one epoch."""
        self.model.train()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        return total_loss / total, correct / total
    
    @torch.no_grad()
    def _evaluate(self):
        """Evaluate on test set."""
        self.model.eval()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        if self.metrics_tracker:
            self.metrics_tracker.reset()
        
        for images, labels in self.test_loader:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            if self.metrics_tracker:
                self.metrics_tracker.update(predicted, labels)
        
        balanced_acc = None
        if self.metrics_tracker:
            balanced_acc = self.metrics_tracker.compute_metrics()['balanced_accuracy']
        
        return total_loss / total, correct / total, balanced_acc
    
    def train(self, class_names=None):
        """Run full two-stage training."""
        # Stage 1
        self.train_stage1()
        
        # Stage 2
        self.train_stage2(class_names)
        
        return self.history


# Testing
if __name__ == "__main__":
    import sys
    sys.path.append('.')
    
    from data_utils import ImbalancedCIFAR10, get_default_imbalance
    
    print("\n" + "="*70)
    print("TWO-STAGE FINE-TUNING - MODULE TEST")
    print("="*70)
    
    # Load data
    print("\nLoading imbalanced CIFAR-10...")
    cifar = ImbalancedCIFAR10(
        root='./data',
        imbalance_ratio=get_default_imbalance(),
        random_seed=42
    )
    
    cifar.print_statistics()
    
    # Test balanced subset creation
    print("\n" + "="*70)
    print("TESTING BALANCED SUBSET CREATION")
    print("="*70)
    
    for k in [100, 500, 1000]:
        print(f"\n{'='*70}")
        print(f"K = {k}")
        print('='*70)
        
        subset, subset_labels, sampler = create_balanced_subset(
            cifar.train_dataset,
            cifar.train_labels,
            samples_per_class=k,
            random_seed=42
        )
        
        sampler.print_info(cifar.class_names)
        
        print(f"\nSubset size: {len(subset)}")
        print(f"Expected size: {min(k, max(cifar.train_distribution.values())) * 10}")
    
    print("\n" + "="*70)
    print("✓ Two-Stage Fine-Tuning Module Test Complete!")
    print("="*70)
