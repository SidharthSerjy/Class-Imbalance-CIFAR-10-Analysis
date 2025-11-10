"""
Step 3.1: Data Augmentation Experiments

Runs two experiments with data augmentation:
1. MixUp (α=0.2) + Best loss from Phase 2
2. CutMix (α=1.0) + Best loss from Phase 2

For this implementation, we'll use LDAM+DRW as the "best Phase 2 loss"
(you can modify this based on your actual best performer)

Key benefits of augmentation:
- Better generalization
- More data for minority classes
- Regularization effect
- Improved robustness
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json
from tqdm import tqdm

# Import modules
from data_utils import ImbalancedCIFAR10, get_default_imbalance
from metrics import ImbalanceMetrics
from models import ResNet50CIFAR
from trainer import create_optimizer, create_scheduler
from ldam_loss import LDAMLoss, DeferredReweightingScheduler
from mixup_cutmix import (
    mixup_data, mixup_criterion,
    cutmix_data, cutmix_criterion,
    visualize_augmentations
)


class AugmentedTrainer:
    """Trainer with MixUp or CutMix augmentation."""
    
    def __init__(
        self, model, train_loader, test_loader, criterion_fn,
        optimizer, scheduler, augmentation='mixup', aug_alpha=0.2,
        device='cuda', metrics_tracker=None, save_dir='./checkpoints',
        experiment_name='augmented', drw_scheduler=None
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.criterion_fn = criterion_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.augmentation = augmentation  # 'mixup' or 'cutmix'
        self.aug_alpha = aug_alpha
        self.device = device
        self.metrics_tracker = metrics_tracker
        self.drw_scheduler = drw_scheduler
        
        self.save_dir = Path(save_dir) / experiment_name
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.history = {
            'train_loss': [], 'train_acc': [],
            'test_loss': [], 'test_acc': [], 'test_balanced_acc': [],
            'learning_rates': []
        }
        
        self.best_balanced_acc = 0.0
        self.best_epoch = 0
    
    def train_epoch(self, epoch):
        """Train one epoch with augmentation."""
        self.model.train()
        
        # Get DRW weights if applicable
        if self.drw_scheduler:
            current_weights = self.drw_scheduler.get_weights(epoch)
        else:
            current_weights = None
        
        criterion = self.criterion_fn(current_weights)
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in self.train_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Apply augmentation
            if self.augmentation == 'mixup':
                mixed_images, labels_a, labels_b, lam = mixup_data(
                    images, labels, alpha=self.aug_alpha, device=self.device
                )
            elif self.augmentation == 'cutmix':
                mixed_images, labels_a, labels_b, lam = cutmix_data(
                    images, labels, alpha=self.aug_alpha, device=self.device
                )
            else:
                mixed_images, labels_a, labels_b, lam = images, labels, labels, 1.0
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(mixed_images)
            
            # Compute mixed loss
            if lam < 1.0:
                if self.augmentation == 'mixup':
                    loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
                else:  # cutmix
                    loss = cutmix_criterion(criterion, outputs, labels_a, labels_b, lam)
            else:
                loss = criterion(outputs, labels_a)
            
            # Backward
            loss.backward()
            self.optimizer.step()
            
            # Statistics (approximate for mixed labels)
            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += (lam * predicted.eq(labels_a).sum().item() + 
                       (1-lam) * predicted.eq(labels_b).sum().item())
        
        return total_loss / total, correct / total
    
    @torch.no_grad()
    def evaluate(self):
        """Evaluate (no augmentation during test)."""
        self.model.eval()
        
        criterion = self.criterion_fn(None)
        total_loss = 0.0
        correct = 0
        total = 0
        
        if self.metrics_tracker:
            self.metrics_tracker.reset()
        
        for images, labels in self.test_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            outputs = self.model(images)
            loss = criterion(outputs, labels)
            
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
    
    def train(self, num_epochs):
        """Train for multiple epochs."""
        print(f"\n{'='*70}")
        print(f"Training with {self.augmentation.upper()} (α={self.aug_alpha})")
        print(f"{'='*70}\n")
        
        for epoch in range(num_epochs):
            print(f"Epoch {epoch+1}/{num_epochs}")
            print("-" * 70)
            
            train_loss, train_acc = self.train_epoch(epoch)
            test_loss, test_acc, test_balanced_acc = self.evaluate()
            
            current_lr = self.optimizer.param_groups[0]['lr']
            
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['test_loss'].append(test_loss)
            self.history['test_acc'].append(test_acc)
            if test_balanced_acc:
                self.history['test_balanced_acc'].append(test_balanced_acc)
            self.history['learning_rates'].append(current_lr)
            
            print(f"Train: {train_loss:.4f} | {train_acc:.4f}")
            print(f"Test:  {test_loss:.4f} | {test_acc:.4f} | Bal: {test_balanced_acc:.4f if test_balanced_acc else 'N/A'}")
            
            if test_balanced_acc and test_balanced_acc > self.best_balanced_acc:
                self.best_balanced_acc = test_balanced_acc
                self.best_epoch = epoch + 1
                print(f"✓ New best! ({test_balanced_acc:.4f})")
            
            if self.scheduler:
                self.scheduler.step()
            print()
        
        print(f"Best: Epoch {self.best_epoch} | {self.best_balanced_acc:.4f}\n")
        return self.history


def compare_results(results_dict, class_names, save_dir):
    """Compare augmentation results."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    experiments = list(results_dict.keys())
    colors = ['red', 'orange', 'lightblue', 'blue'][:len(experiments)]
    
    # Balanced accuracy
    bal_accs = [results_dict[exp]['balanced_accuracy'] for exp in experiments]
    axes[0, 0].bar(range(len(experiments)), bal_accs, color=colors, alpha=0.8)
    axes[0, 0].set_ylabel('Balanced Accuracy')
    axes[0, 0].set_title('Balanced Accuracy')
    axes[0, 0].set_xticks(range(len(experiments)))
    axes[0, 0].set_xticklabels(experiments, rotation=15, ha='right', fontsize=9)
    axes[0, 0].set_ylim([0, 1])
    axes[0, 0].grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(bal_accs):
        axes[0, 0].text(i, v+0.02, f'{v:.3f}', ha='center', fontweight='bold')
    
    # Minority recall
    minority = [7, 8, 9]
    minority_recalls = [np.mean([results_dict[exp]['per_class_recall'][c] for c in minority])
                        for exp in experiments]
    axes[0, 1].bar(range(len(experiments)), minority_recalls, color=colors, alpha=0.8)
    axes[0, 1].set_ylabel('Recall')
    axes[0, 1].set_title('Minority Class Recall (7,8,9)')
    axes[0, 1].set_xticks(range(len(experiments)))
    axes[0, 1].set_xticklabels(experiments, rotation=15, ha='right', fontsize=9)
    axes[0, 1].set_ylim([0, 1])
    axes[0, 1].grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(minority_recalls):
        axes[0, 1].text(i, v+0.02, f'{v:.3f}', ha='center', fontweight='bold')
    
    # Augmentation benefit
    if 'No Aug' in results_dict:
        baseline_bal = results_dict['No Aug']['balanced_accuracy']
        improvements = [(results_dict[exp]['balanced_accuracy'] - baseline_bal) 
                       for exp in experiments if exp != 'No Aug']
        aug_names = [exp for exp in experiments if exp != 'No Aug']
        
        axes[1, 0].bar(range(len(aug_names)), improvements, 
                      color=colors[1:len(aug_names)+1], alpha=0.8)
        axes[1, 0].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        axes[1, 0].set_ylabel('Improvement')
        axes[1, 0].set_title('Augmentation Benefit (vs No Aug)')
        axes[1, 0].set_xticks(range(len(aug_names)))
        axes[1, 0].set_xticklabels(aug_names, fontsize=9)
        axes[1, 0].grid(axis='y', alpha=0.3)
        
        for i, v in enumerate(improvements):
            axes[1, 0].text(i, v+0.005, f'{v:+.3f}', ha='center', fontweight='bold')
    
    # Summary table
    axes[1, 1].axis('off')
    summary_text = "SUMMARY:\n\n"
    for exp in experiments:
        bal = results_dict[exp]['balanced_accuracy']
        summary_text += f"{exp}:\n  Balanced Acc: {bal:.4f}\n\n"
    
    axes[1, 1].text(0.1, 0.5, summary_text, fontsize=10, 
                   verticalalignment='center', family='monospace',
                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(save_dir / 'augmentation_comparison.png', dpi=150, bbox_inches='tight')
    print("✓ Comparison saved")
    plt.show()


def main():
    print("\n" + "="*80)
    print("STEP 3.1: DATA AUGMENTATION EXPERIMENTS")
    print("="*80)
    print("\nExperiments:")
    print("  1. LDAM+DRW (No augmentation) - Baseline")
    print("  2. LDAM+DRW + MixUp (α=0.2)")
    print("  3. LDAM+DRW + CutMix (α=1.0)")
    print("\nEstimated time: 45-60 minutes")
    print("="*80)
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n✓ Device: {device}")
    
    results_dir = Path('./step_3_1_results')
    results_dir.mkdir(exist_ok=True)
    
    # Load data
    cifar = ImbalancedCIFAR10(root='./data', imbalance_ratio=get_default_imbalance())
    train_loader, test_loader = cifar.get_loaders(batch_size=128, num_workers=2)
    cls_num_list = [cifar.train_distribution[i] for i in range(10)]
    
    # Visualize augmentations
    print("\nVisualizing augmentations...")
    sample_images, sample_labels = next(iter(train_loader))
    visualize_augmentations(sample_images[:2], sample_labels[:2], 
                           cifar.class_names, 
                           save_path=results_dir / 'augmentation_examples.png')
    
    all_results = {}
    
    # Define criterion function for LDAM+DRW
    def create_criterion(weights):
        return LDAMLoss(cls_num_list, max_m=0.5, s=30, weight=weights.to(device) if weights is not None else None)
    
    # Experiments
    experiments = [
        {'name': 'No Aug', 'augmentation': None, 'alpha': 0},
        {'name': 'MixUp', 'augmentation': 'mixup', 'alpha': 0.2},
        {'name': 'CutMix', 'augmentation': 'cutmix', 'alpha': 1.0},
    ]
    
    for exp_config in experiments:
        exp_name = exp_config['name']
        aug_type = exp_config['augmentation']
        alpha = exp_config['alpha']
        
        print("\n" + "="*80)
        print(f"EXPERIMENT: {exp_name}")
        print("="*80)
        
        model = ResNet50CIFAR(num_classes=10, pretrained=True, dropout=0.0)
        optimizer = create_optimizer(model, 'adamw', lr=1e-3, weight_decay=1e-4)
        scheduler = create_scheduler(optimizer, 'cosine', num_epochs=20)
        drw = DeferredReweightingScheduler(cls_num_list, warmup_epochs=5, total_epochs=20)
        metrics = ImbalanceMetrics(cifar.class_names, num_classes=10)
        
        trainer = AugmentedTrainer(
            model=model, train_loader=train_loader, test_loader=test_loader,
            criterion_fn=create_criterion, optimizer=optimizer, scheduler=scheduler,
            augmentation=aug_type, aug_alpha=alpha, device=device,
            metrics_tracker=metrics, save_dir='./checkpoints',
            experiment_name=f'step_3_1_{exp_name.replace(" ", "_")}',
            drw_scheduler=drw
        )
        
        history = trainer.train(num_epochs=20)
        all_results[exp_name] = metrics.compute_metrics()
        
        print(f"✓ Best: {trainer.best_balanced_acc:.4f}")
    
    # Compare
    print("\n" + "="*80)
    print("GENERATING COMPARISON...")
    print("="*80)
    
    compare_results(all_results, cifar.class_names, results_dir)
    
    # Summary
    print("\n" + "="*80)
    print("STEP 3.1 COMPLETE!")
    print("="*80)
    
    print("\n📊 RESULTS:")
    for exp in ['No Aug', 'MixUp', 'CutMix']:
        if exp in all_results:
            bal = all_results[exp]['balanced_accuracy']
            print(f"{exp:15s} {bal:.4f}")
    
    # Best
    best = max(all_results.items(), key=lambda x: x[1]['balanced_accuracy'])
    print(f"\n🏆 Best: {best[0]} ({best[1]['balanced_accuracy']:.4f})")
    
    if 'No Aug' in all_results:
        improvement = best[1]['balanced_accuracy'] - all_results['No Aug']['balanced_accuracy']
        print(f"Improvement: {improvement:+.4f}")
    
    print("\n💾 Saved:")
    print(f"  - {results_dir}/augmentation_examples.png")
    print(f"  - {results_dir}/augmentation_comparison.png")
    
    print("\n✨ Phase 3.1 Complete!")
    print("="*80)


if __name__ == "__main__":
    main()
