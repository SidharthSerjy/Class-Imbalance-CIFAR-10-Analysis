"""
Step 2.3: LDAM + Deferred Re-weighting (DRW) Experiments

This script runs three experiments with LDAM loss:
1. LDAM alone (no DRW) - Margins only
2. LDAM + DRW (warmup=5 epochs) - Standard DRW schedule
3. LDAM + DRW (warmup=10 epochs) - Longer warmup

LDAM (Label-Distribution-Aware Margin):
- Assigns larger margins to minority classes
- Forces model to have more confident predictions for rare classes

DRW (Deferred Re-weighting):
- Phase 1 (warmup): Uniform weights → learn good representations
- Phase 2 (re-weight): Inverse frequency weights → correct imbalance

Compares against:
- Step 1.2 baseline
- Step 2.1 CB-CE
- Step 2.2 Focal Loss
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from copy import deepcopy

# Import our modules
from data_utils import ImbalancedCIFAR10, get_default_imbalance
from metrics import ImbalanceMetrics
from models import ResNet50CIFAR, count_parameters
from trainer import create_optimizer, create_scheduler
from ldam_loss import LDAMLoss, DeferredReweightingScheduler, compute_ldam_margins


class LDAMTrainer:
    """
    Custom trainer for LDAM with optional DRW.
    
    Similar to the base Trainer but handles DRW weight scheduling.
    """
    
    def __init__(
        self,
        model,
        train_loader,
        test_loader,
        criterion_fn,  # Function that returns criterion given weights
        optimizer,
        scheduler,
        device='cuda',
        metrics_tracker=None,
        save_dir='./checkpoints',
        experiment_name='ldam_experiment',
        drw_scheduler=None
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.criterion_fn = criterion_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.metrics_tracker = metrics_tracker
        self.drw_scheduler = drw_scheduler
        
        # Setup save directory
        self.save_dir = Path(save_dir) / experiment_name
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # History tracking
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'test_loss': [],
            'test_acc': [],
            'test_balanced_acc': [],
            'learning_rates': [],
            'drw_phase': []  # Track warmup vs re-weight phase
        }
        
        # Best model tracking
        self.best_balanced_acc = 0.0
        self.best_epoch = 0
    
    def train_epoch(self, epoch):
        """Train for one epoch with current DRW weights."""
        self.model.train()
        
        # Get weights for this epoch (DRW)
        if self.drw_scheduler is not None:
            current_weights = self.drw_scheduler.get_weights(epoch)
            is_warmup = self.drw_scheduler.is_warmup(epoch)
            self.history['drw_phase'].append('warmup' if is_warmup else 'reweight')
        else:
            current_weights = None
            self.history['drw_phase'].append('none')
        
        # Update criterion with current weights
        criterion = self.criterion_fn(current_weights)
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in self.train_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        avg_loss = total_loss / total
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    @torch.no_grad()
    def evaluate(self):
        """Evaluate on test set."""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        # Use criterion without weights for evaluation
        criterion = self.criterion_fn(None)
        
        # Reset metrics tracker if provided
        if self.metrics_tracker is not None:
            self.metrics_tracker.reset()
        
        for images, labels in self.test_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Forward pass
            outputs = self.model(images)
            loss = criterion(outputs, labels)
            
            # Statistics
            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update metrics tracker
            if self.metrics_tracker is not None:
                self.metrics_tracker.update(predicted, labels)
        
        avg_loss = total_loss / total
        accuracy = correct / total
        
        # Get balanced accuracy if metrics tracker provided
        balanced_acc = None
        if self.metrics_tracker is not None:
            metrics = self.metrics_tracker.compute_metrics()
            balanced_acc = metrics['balanced_accuracy']
        
        return avg_loss, accuracy, balanced_acc
    
    def train(self, num_epochs):
        """Train for multiple epochs with DRW scheduling."""
        print(f"\n{'='*70}")
        print(f"Training for {num_epochs} epochs")
        if self.drw_scheduler is not None:
            print(f"DRW warmup: {self.drw_scheduler.warmup_epochs} epochs")
        print(f"{'='*70}\n")
        
        for epoch in range(num_epochs):
            # Print phase info
            if self.drw_scheduler is not None and epoch == self.drw_scheduler.warmup_epochs:
                print(f"\n{'='*70}")
                print(f"SWITCHING TO RE-WEIGHTING PHASE (epoch {epoch+1})")
                print(f"{'='*70}\n")
            
            print(f"Epoch {epoch+1}/{num_epochs}")
            print("-" * 70)
            
            # Train
            train_loss, train_acc = self.train_epoch(epoch)
            
            # Evaluate
            test_loss, test_acc, test_balanced_acc = self.evaluate()
            
            # Learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['test_loss'].append(test_loss)
            self.history['test_acc'].append(test_acc)
            if test_balanced_acc is not None:
                self.history['test_balanced_acc'].append(test_balanced_acc)
            self.history['learning_rates'].append(current_lr)
            
            # Print epoch summary
            phase = self.history['drw_phase'][-1]
            print(f"Phase: {phase.upper()}")
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"Test Loss:  {test_loss:.4f} | Test Acc:  {test_acc:.4f}", end="")
            if test_balanced_acc is not None:
                print(f" | Balanced Acc: {test_balanced_acc:.4f}")
            else:
                print()
            print(f"Learning Rate: {current_lr:.6f}")
            
            # Save best model
            if test_balanced_acc is not None:
                if test_balanced_acc > self.best_balanced_acc:
                    self.best_balanced_acc = test_balanced_acc
                    self.best_epoch = epoch + 1
                    self.save_checkpoint(epoch + 1, is_best=True)
                    print(f"✓ New best model! (Balanced Acc: {test_balanced_acc:.4f})")
            
            # Save last checkpoint
            self.save_checkpoint(epoch + 1, is_best=False)
            
            # Update scheduler
            if self.scheduler is not None:
                self.scheduler.step()
            
            print()
        
        print(f"{'='*70}")
        print(f"Training Complete!")
        print(f"Best Epoch: {self.best_epoch} | Best Balanced Acc: {self.best_balanced_acc:.4f}")
        print(f"{'='*70}\n")
        
        return self.history
    
    def save_checkpoint(self, epoch, is_best=False):
        """Save checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
            'best_balanced_acc': self.best_balanced_acc,
            'best_epoch': self.best_epoch
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # Save checkpoint
        if is_best:
            path = self.save_dir / 'best_checkpoint.pth'
        else:
            path = self.save_dir / 'last_checkpoint.pth'
        
        torch.save(checkpoint, path)
        
        # Also save history as JSON
        history_path = self.save_dir / 'history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)


def visualize_ldam_margins(cls_num_list, class_names, max_m=0.5, save_dir=None):
    """
    Visualize LDAM margins vs class frequency.
    
    Args:
        cls_num_list (list): Number of samples per class
        class_names (list): Class names
        max_m (float): Maximum margin
        save_dir (Path): Directory to save plot
    """
    margins = compute_ldam_margins(cls_num_list, max_m=max_m)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Margins per class
    colors = ['red' if count < 500 else 'steelblue' for count in cls_num_list]
    axes[0].bar(range(len(class_names)), margins, color=colors, alpha=0.8)
    axes[0].set_xlabel('Class')
    axes[0].set_ylabel('Margin')
    axes[0].set_title(f'LDAM Margins (max_m={max_m})')
    axes[0].set_xticks(range(len(class_names)))
    axes[0].set_xticklabels(class_names, rotation=45, ha='right')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, v in enumerate(margins):
        axes[0].text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=8)
    
    # Plot 2: Margin vs Frequency (log scale)
    axes[1].scatter(cls_num_list, margins, s=100, alpha=0.7, c=colors, edgecolors='black')
    axes[1].set_xlabel('Number of Training Samples (log scale)')
    axes[1].set_ylabel('Margin')
    axes[1].set_title('LDAM Margin vs Class Frequency')
    axes[1].set_xscale('log')
    axes[1].grid(alpha=0.3)
    
    # Add labels for minority classes
    for i, (count, margin) in enumerate(zip(cls_num_list, margins)):
        if count < 500:
            axes[1].annotate(class_names[i], (count, margin), 
                           xytext=(5, 5), textcoords='offset points',
                           fontsize=8, color='red')
    
    # Add trend line
    log_counts = np.log(cls_num_list)
    z = np.polyfit(log_counts, margins, 1)
    p = np.poly1d(z)
    x_trend = np.logspace(np.log10(min(cls_num_list)), np.log10(max(cls_num_list)), 100)
    y_trend = p(np.log(x_trend))
    axes[1].plot(x_trend, y_trend, 'r--', alpha=0.5, label='Trend: m ∝ 1/n^(1/4)')
    axes[1].legend()
    
    plt.tight_layout()
    
    if save_dir:
        plt.savefig(save_dir / 'ldam_margins.png', dpi=150, bbox_inches='tight')
        print(f"\n✓ LDAM margins plot saved to: {save_dir / 'ldam_margins.png'}")
    
    plt.show()


def visualize_drw_schedule(drw_scheduler, save_dir=None):
    """
    Visualize DRW weight schedule over epochs.
    
    Args:
        drw_scheduler: DRW scheduler instance
        save_dir (Path): Directory to save plot
    """
    epochs = range(drw_scheduler.total_epochs)
    
    # Get min and max weights for each epoch
    min_weights = []
    max_weights = []
    avg_weights = []
    
    for epoch in epochs:
        weights = drw_scheduler.get_weights(epoch)
        if weights is None:
            # Uniform weights
            min_weights.append(1.0)
            max_weights.append(1.0)
            avg_weights.append(1.0)
        else:
            min_weights.append(weights.min().item())
            max_weights.append(weights.max().item())
            avg_weights.append(weights.mean().item())
    
    # Plot
    plt.figure(figsize=(10, 6))
    
    # Shaded area for min-max range
    plt.fill_between(epochs, min_weights, max_weights, alpha=0.3, color='blue', label='Weight Range')
    plt.plot(epochs, avg_weights, 'b-', linewidth=2, label='Average Weight')
    
    # Mark warmup phase
    plt.axvline(x=drw_scheduler.warmup_epochs, color='red', linestyle='--', linewidth=2,
               label=f'Warmup End (epoch {drw_scheduler.warmup_epochs})')
    
    # Annotations
    plt.text(drw_scheduler.warmup_epochs/2, max(max_weights)*0.9, 
            'WARMUP\n(Uniform Weights)', ha='center', fontsize=11,
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    
    plt.text(drw_scheduler.warmup_epochs + (drw_scheduler.total_epochs - drw_scheduler.warmup_epochs)/2, 
            max(max_weights)*0.9, 
            'RE-WEIGHT\n(Inverse Frequency)', ha='center', fontsize=11,
            bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))
    
    plt.xlabel('Epoch')
    plt.ylabel('Weight Value')
    plt.title('Deferred Re-weighting (DRW) Schedule')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    if save_dir:
        plt.savefig(save_dir / 'drw_schedule.png', dpi=150, bbox_inches='tight')
        print(f"✓ DRW schedule plot saved to: {save_dir / 'drw_schedule.png'}")
    
    plt.show()


def compare_all_results(results_dict, class_names, save_dir):
    """
    Compare all LDAM experiments.
    
    Args:
        results_dict (dict): All experiment results
        class_names (list): Class names
        save_dir (Path): Directory to save plots
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    experiments = list(results_dict.keys())
    
    # Color scheme
    colors = {
        'Baseline': 'red',
        'CB-CE β=0.9999': 'orange',
        'Focal γ=2.0 + CB': 'purple',
        'LDAM': 'lightblue',
        'LDAM + DRW (5ep)': 'blue',
        'LDAM + DRW (10ep)': 'darkblue'
    }
    
    exp_colors = [colors.get(exp, 'gray') for exp in experiments]
    
    # 1. Balanced Accuracy
    balanced_accs = [results_dict[exp]['balanced_accuracy'] for exp in experiments]
    
    axes[0, 0].bar(range(len(experiments)), balanced_accs, color=exp_colors, alpha=0.8)
    axes[0, 0].set_ylabel('Balanced Accuracy')
    axes[0, 0].set_title('Balanced Accuracy: All Methods')
    axes[0, 0].set_xticks(range(len(experiments)))
    axes[0, 0].set_xticklabels(experiments, rotation=25, ha='right', fontsize=9)
    axes[0, 0].set_ylim([0, 1])
    axes[0, 0].grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(balanced_accs):
        axes[0, 0].text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=8, fontweight='bold')
    
    # 2. Minority Class Performance
    minority_classes = [7, 8, 9]
    minority_avg = [np.mean([results_dict[exp]['per_class_recall'][c] for c in minority_classes])
                    for exp in experiments]
    
    axes[0, 1].bar(range(len(experiments)), minority_avg, color=exp_colors, alpha=0.8)
    axes[0, 1].set_ylabel('Average Accuracy')
    axes[0, 1].set_title('Minority Class Performance (Avg of 7, 8, 9)')
    axes[0, 1].set_xticks(range(len(experiments)))
    axes[0, 1].set_xticklabels(experiments, rotation=25, ha='right', fontsize=9)
    axes[0, 1].set_ylim([0, 1])
    axes[0, 1].grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(minority_avg):
        axes[0, 1].text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=8, fontweight='bold')
    
    # 3. DRW Warmup Effect (LDAM experiments only)
    ldam_experiments = [exp for exp in experiments if 'LDAM' in exp]
    
    if len(ldam_experiments) >= 2:
        ldam_bal_accs = [results_dict[exp]['balanced_accuracy'] for exp in ldam_experiments]
        warmup_epochs = ['No DRW', '5 epochs', '10 epochs'][:len(ldam_experiments)]
        
        axes[1, 0].bar(range(len(ldam_experiments)), ldam_bal_accs, 
                      color=['lightblue', 'blue', 'darkblue'][:len(ldam_experiments)], alpha=0.8)
        axes[1, 0].set_xlabel('Warmup Duration')
        axes[1, 0].set_ylabel('Balanced Accuracy')
        axes[1, 0].set_title('Effect of DRW Warmup Duration (LDAM only)')
        axes[1, 0].set_xticks(range(len(ldam_experiments)))
        axes[1, 0].set_xticklabels(warmup_epochs)
        axes[1, 0].set_ylim([0, 1])
        axes[1, 0].grid(axis='y', alpha=0.3)
        
        for i, v in enumerate(ldam_bal_accs):
            axes[1, 0].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
    
    # 4. Method Comparison
    method_comparison = {}
    for exp in experiments:
        if 'Baseline' in exp:
            method_comparison['Baseline'] = results_dict[exp]['balanced_accuracy']
        elif 'CB-CE' in exp:
            method_comparison['CB-CE'] = results_dict[exp]['balanced_accuracy']
        elif 'Focal' in exp and 'CB' in exp:
            method_comparison['Focal+CB'] = results_dict[exp]['balanced_accuracy']
        elif 'LDAM + DRW (5ep)' in exp:
            method_comparison['LDAM+DRW'] = results_dict[exp]['balanced_accuracy']
    
    if method_comparison:
        methods = list(method_comparison.keys())
        values = list(method_comparison.values())
        method_colors = ['red', 'orange', 'purple', 'blue'][:len(methods)]
        
        axes[1, 1].bar(range(len(methods)), values, color=method_colors, alpha=0.8)
        axes[1, 1].set_ylabel('Balanced Accuracy')
        axes[1, 1].set_title('Best Representative from Each Method')
        axes[1, 1].set_xticks(range(len(methods)))
        axes[1, 1].set_xticklabels(methods, fontsize=10)
        axes[1, 1].set_ylim([0, 1])
        axes[1, 1].grid(axis='y', alpha=0.3)
        
        for i, v in enumerate(values):
            axes[1, 1].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_dir / 'ldam_comparison.png', dpi=150, bbox_inches='tight')
    print(f"✓ LDAM comparison plot saved to: {save_dir / 'ldam_comparison.png'}")
    plt.show()


def generate_final_report(results_dict, baseline_results, save_dir):
    """Generate comprehensive final report."""
    report = []
    report.append("="*80)
    report.append("STEP 2.3: LDAM + DEFERRED RE-WEIGHTING EXPERIMENTS - FINAL REPORT")
    report.append("="*80)
    report.append("")
    
    # Method description
    report.append("METHOD: LDAM (Label-Distribution-Aware Margin)")
    report.append("-"*80)
    report.append("Margin formula: m_i = C / n_i^(1/4)")
    report.append("where n_i = number of training samples in class i")
    report.append("")
    report.append("Effect:")
    report.append("  - Minority classes get LARGER margins (harder to classify)")
    report.append("  - Majority classes get SMALLER margins (easier to classify)")
    report.append("  - Forces model to be more confident about minority classes")
    report.append("")
    
    report.append("METHOD: DRW (Deferred Re-weighting)")
    report.append("-"*80)
    report.append("Two-phase training strategy:")
    report.append("  Phase 1 (Warmup): Uniform weights")
    report.append("    → Let model learn good feature representations")
    report.append("  Phase 2 (Re-weight): Inverse frequency weights")
    report.append("    → Correct for class imbalance")
    report.append("")
    
    # Results table
    report.append("RESULTS SUMMARY")
    report.append("="*80)
    report.append("")
    report.append(f"{'Experiment':<30} {'Overall':<12} {'Balanced':<12} {'F1-Macro':<12}")
    report.append("-"*80)
    
    for exp_name in results_dict.keys():
        results = results_dict[exp_name]
        report.append(f"{exp_name:<30} {results['overall_accuracy']:<12.4f} "
                     f"{results['balanced_accuracy']:<12.4f} "
                     f"{results['f1_macro']:<12.4f}")
    
    report.append("-"*80)
    report.append("")
    
    # Improvements
    if baseline_results:
        report.append("IMPROVEMENTS OVER BASELINE")
        report.append("="*80)
        report.append("")
        
        minority_classes = [7, 8, 9]
        baseline_minority = np.mean([baseline_results['per_class_recall'][i] 
                                    for i in minority_classes])
        
        for exp_name in results_dict.keys():
            if exp_name == 'Baseline':
                continue
            
            results = results_dict[exp_name]
            
            bal_acc_imp = results['balanced_accuracy'] - baseline_results['balanced_accuracy']
            bal_acc_pct = (bal_acc_imp / baseline_results['balanced_accuracy']) * 100
            
            current_minority = np.mean([results['per_class_recall'][i] 
                                       for i in minority_classes])
            minority_imp = current_minority - baseline_minority
            minority_pct = (minority_imp / baseline_minority) * 100 if baseline_minority > 0 else 0
            
            report.append(f"{exp_name}:")
            report.append(f"  Balanced Accuracy: +{bal_acc_imp:.4f} (+{bal_acc_pct:.2f}%)")
            report.append(f"  Minority Avg:      +{minority_imp:.4f} (+{minority_pct:.2f}%)")
            report.append("")
    
    # DRW Analysis
    ldam_experiments = {k: v for k, v in results_dict.items() if 'LDAM' in k}
    
    if len(ldam_experiments) > 1:
        report.append("DRW WARMUP ANALYSIS")
        report.append("="*80)
        report.append("")
        
        for exp_name in ['LDAM', 'LDAM + DRW (5ep)', 'LDAM + DRW (10ep)']:
            if exp_name in ldam_experiments:
                bal_acc = ldam_experiments[exp_name]['balanced_accuracy']
                report.append(f"{exp_name:25s}: {bal_acc:.4f} balanced accuracy")
        
        report.append("")
        
        # Compare warmup durations
        if 'LDAM' in ldam_experiments and 'LDAM + DRW (5ep)' in ldam_experiments:
            no_drw = ldam_experiments['LDAM']['balanced_accuracy']
            drw_5 = ldam_experiments['LDAM + DRW (5ep)']['balanced_accuracy']
            improvement = drw_5 - no_drw
            
            report.append(f"DRW Effect (5 epoch warmup):")
            report.append(f"  Improvement over LDAM alone: {improvement:+.4f}")
            
            if improvement > 0.02:
                report.append("  ✓ DRW provides SIGNIFICANT benefit")
            elif improvement > 0:
                report.append("  → DRW provides MODEST benefit")
            else:
                report.append("  ⚠️  DRW provides NO benefit (LDAM alone is better)")
            
            report.append("")
        
        if 'LDAM + DRW (5ep)' in ldam_experiments and 'LDAM + DRW (10ep)' in ldam_experiments:
            drw_5 = ldam_experiments['LDAM + DRW (5ep)']['balanced_accuracy']
            drw_10 = ldam_experiments['LDAM + DRW (10ep)']['balanced_accuracy']
            diff = drw_10 - drw_5
            
            report.append(f"Warmup Duration Effect:")
            report.append(f"  5 epochs:  {drw_5:.4f}")
            report.append(f"  10 epochs: {drw_10:.4f}")
            report.append(f"  Difference: {diff:+.4f}")
            
            if abs(diff) < 0.01:
                report.append("  → Warmup duration has MINIMAL effect")
                report.append("  → Recommendation: Use 5 epochs (faster)")
            elif diff > 0:
                report.append("  ✓ Longer warmup is BETTER")
                report.append("  → Recommendation: Use 10 epochs")
            else:
                report.append("  ✓ Shorter warmup is BETTER")
                report.append("  → Recommendation: Use 5 epochs")
            
            report.append("")
    
    # Best method
    best_exp = max(results_dict.items(), key=lambda x: x[1]['balanced_accuracy'])
    
    report.append("KEY FINDINGS")
    report.append("="*80)
    report.append("")
    report.append(f"1. BEST PERFORMER: {best_exp[0]}")
    report.append(f"   Balanced Accuracy: {best_exp[1]['balanced_accuracy']:.4f}")
    
    if baseline_results:
        improvement = best_exp[1]['balanced_accuracy'] - baseline_results['balanced_accuracy']
        improvement_pct = (improvement / baseline_results['balanced_accuracy']) * 100
        report.append(f"   Improvement: +{improvement:.4f} (+{improvement_pct:.2f}%)")
    
    report.append("")
    
    # Comparison to other methods
    report.append("2. METHOD COMPARISON:")
    
    for method_name in ['CB-CE β=0.9999', 'Focal γ=2.0 + CB', 'LDAM + DRW (5ep)']:
        if method_name in results_dict:
            bal_acc = results_dict[method_name]['balanced_accuracy']
            report.append(f"   {method_name:25s}: {bal_acc:.4f}")
    
    report.append("")
    
    # Recommendations
    report.append("RECOMMENDATIONS")
    report.append("="*80)
    report.append("")
    report.append(f"🏆 Best overall method: {best_exp[0]}")
    
    if 'LDAM + DRW' in best_exp[0]:
        report.append("   → LDAM + DRW is the winner!")
        report.append("   → Use margin-based loss with deferred re-weighting")
    elif 'LDAM' in best_exp[0]:
        report.append("   → LDAM alone (no DRW) works best")
        report.append("   → Margin-based approach is effective")
    
    report.append("")
    report.append("💡 Key Insights:")
    report.append("  - Margin-based losses provide strong baseline")
    report.append("  - DRW helps if representation learning needs time")
    report.append("  - Warmup duration: 5 epochs usually sufficient")
    report.append("")
    
    report.append("="*80)
    
    # Save and print
    report_text = "\n".join(report)
    print(report_text)
    
    report_path = save_dir / 'step_2_3_final_report.txt'
    with open(report_path, 'w') as f:
        f.write(report_text)
    
    print(f"\n✓ Final report saved to: {report_path}")


def main():
    """Run Step 2.3: LDAM + DRW Experiments."""
    
    print("\n" + "="*80)
    print("STEP 2.3: LDAM + DEFERRED RE-WEIGHTING EXPERIMENTS")
    print("="*80)
    print("\nThis script will run THREE experiments:")
    print("  1. LDAM alone (no DRW)")
    print("  2. LDAM + DRW (warmup=5 epochs)")
    print("  3. LDAM + DRW (warmup=10 epochs)")
    print("\nEach experiment: 20 epochs on imbalanced CIFAR-10")
    print("Estimated time: 45-60 minutes (depending on GPU)")
    print("="*80)
    
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n✓ Device: {device}")
    if device == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    
    # Create results directory
    results_dir = Path('./step_2_3_results')
    results_dir.mkdir(exist_ok=True)
    print(f"✓ Results directory: {results_dir}")
    
    # Load imbalanced dataset
    print("\nLoading imbalanced CIFAR-10...")
    imbalance_ratio = get_default_imbalance()
    cifar = ImbalancedCIFAR10(
        root='./data',
        imbalance_ratio=imbalance_ratio,
        random_seed=42
    )
    cifar.print_statistics()
    
    train_loader, test_loader = cifar.get_loaders(
        batch_size=128,
        num_workers=2,
        pin_memory=True
    )
    
    # Get class distribution as list
    cls_num_list = [cifar.train_distribution[i] for i in range(10)]
    
    # Visualize LDAM margins
    print("\nVisualizing LDAM margins...")
    visualize_ldam_margins(cls_num_list, cifar.class_names, max_m=0.5, save_dir=results_dir)
    
    # Store results
    all_results = {}
    all_metrics = {}
    
    # Experiment configurations
    experiments = [
        {'name': 'LDAM', 'use_drw': False, 'warmup': 0},
        {'name': 'LDAM + DRW (5ep)', 'use_drw': True, 'warmup': 5},
        {'name': 'LDAM + DRW (10ep)', 'use_drw': True, 'warmup': 10},
    ]
    
    # Run experiments
    for exp_config in experiments:
        exp_name = exp_config['name']
        use_drw = exp_config['use_drw']
        warmup = exp_config['warmup']
        
        print("\n" + "="*80)
        print(f"EXPERIMENT: {exp_name}")
        print("="*80)
        
        # Setup DRW scheduler if needed
        drw_scheduler = None
        if use_drw:
            print(f"\nSetting up DRW with {warmup} epoch warmup...")
            drw_scheduler = DeferredReweightingScheduler(
                cls_num_list,
                warmup_epochs=warmup,
                total_epochs=20
            )
            
            # Visualize DRW schedule (once)
            if warmup == 5:
                visualize_drw_schedule(drw_scheduler, save_dir=results_dir)
        
        # Create criterion function
        def create_criterion(weights):
            return LDAMLoss(
                cls_num_list,
                max_m=0.5,
                s=30,
                weight=weights.to(device) if weights is not None else None
            )
        
        # Create model
        print("\nCreating ResNet-50 model...")
        model = ResNet50CIFAR(num_classes=10, pretrained=True, dropout=0.0)
        
        # Optimizer and scheduler
        optimizer = create_optimizer(model, 'adamw', lr=1e-3, weight_decay=1e-4)
        scheduler = create_scheduler(optimizer, 'cosine', num_epochs=20)
        
        # Metrics tracker
        metrics = ImbalanceMetrics(cifar.class_names, num_classes=10)
        
        # Trainer
        exp_name_safe = exp_name.replace(' ', '_').replace('(', '').replace(')', '')
        trainer = LDAMTrainer(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            criterion_fn=create_criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            metrics_tracker=metrics,
            save_dir='./checkpoints',
            experiment_name=f'step_2_3_{exp_name_safe}',
            drw_scheduler=drw_scheduler
        )
        
        # Train
        print(f"\nStarting training...")
        history = trainer.train(num_epochs=20)
        
        # Store results
        all_results[exp_name] = metrics.compute_metrics()
        all_metrics[exp_name] = metrics
        
        print(f"\n✓ Experiment Complete!")
        print(f"  Best Balanced Accuracy: {trainer.best_balanced_acc:.4f}")
        
        # Print classification report
        print(f"\n{exp_name} - Classification Report:")
        metrics.print_classification_report()
    
    # Load previous results for comparison
    print("\n" + "="*80)
    print("LOADING PREVIOUS RESULTS FOR COMPARISON")
    print("="*80)
    
    baseline_results = None
    
    # Load baseline
    baseline_path = Path('./checkpoints/step_1_2_imbalanced/best_checkpoint.pth')
    if baseline_path.exists():
        print("\n✓ Loading baseline...")
        model_baseline = ResNet50CIFAR(num_classes=10, pretrained=True, dropout=0.0)
        checkpoint = torch.load(baseline_path, map_location=device)
        model_baseline.load_state_dict(checkpoint['model_state_dict'])
        model_baseline = model_baseline.to(device)
        model_baseline.eval()
        
        metrics_baseline = ImbalanceMetrics(cifar.class_names, num_classes=10)
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model_baseline(images)
                _, predicted = outputs.max(1)
                metrics_baseline.update(predicted, labels)
        
        baseline_results = metrics_baseline.compute_metrics()
        all_results['Baseline'] = baseline_results
        print(f"  Baseline Balanced Accuracy: {baseline_results['balanced_accuracy']:.4f}")
    
    # Load CB-CE
    cb_path = Path('./checkpoints/step_2_1_cb_ce_beta_0.9999/best_checkpoint.pth')
    if cb_path.exists():
        print("\n✓ Loading CB-CE...")
        model_cb = ResNet50CIFAR(num_classes=10, pretrained=True, dropout=0.0)
        checkpoint = torch.load(cb_path, map_location=device)
        model_cb.load_state_dict(checkpoint['model_state_dict'])
        model_cb = model_cb.to(device)
        model_cb.eval()
        
        metrics_cb = ImbalanceMetrics(cifar.class_names, num_classes=10)
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model_cb(images)
                _, predicted = outputs.max(1)
                metrics_cb.update(predicted, labels)
        
        cb_results = metrics_cb.compute_metrics()
        all_results['CB-CE β=0.9999'] = cb_results
        print(f"  CB-CE Balanced Accuracy: {cb_results['balanced_accuracy']:.4f}")
    
    # Load Focal+CB
    focal_path = Path('./checkpoints/step_2_2_Focal_gamma2.0_plusCB/best_checkpoint.pth')
    if focal_path.exists():
        print("\n✓ Loading Focal+CB...")
        model_focal = ResNet50CIFAR(num_classes=10, pretrained=True, dropout=0.0)
        checkpoint = torch.load(focal_path, map_location=device)
        model_focal.load_state_dict(checkpoint['model_state_dict'])
        model_focal = model_focal.to(device)
        model_focal.eval()
        
        metrics_focal = ImbalanceMetrics(cifar.class_names, num_classes=10)
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model_focal(images)
                _, predicted = outputs.max(1)
                metrics_focal.update(predicted, labels)
        
        focal_results = metrics_focal.compute_metrics()
        all_results['Focal γ=2.0 + CB'] = focal_results
        print(f"  Focal+CB Balanced Accuracy: {focal_results['balanced_accuracy']:.4f}")
    
    # Generate comparison
    print("\n" + "="*80)
    print("GENERATING COMPARISON AND ANALYSIS")
    print("="*80)
    
    print("\nGenerating comparison plots...")
    compare_all_results(all_results, cifar.class_names, results_dir)
    
    print("\nGenerating final report...")
    generate_final_report(all_results, baseline_results, results_dir)
    
    # Summary
    print("\n" + "="*80)
    print("STEP 2.3 COMPLETE!")
    print("="*80)
    
    print("\n📊 RESULTS SUMMARY:")
    print("-"*80)
    print(f"{'Experiment':<30} {'Balanced Acc':<15}")
    print("-"*80)
    
    for exp_name in ['Baseline', 'CB-CE β=0.9999', 'Focal γ=2.0 + CB',
                     'LDAM', 'LDAM + DRW (5ep)', 'LDAM + DRW (10ep)']:
        if exp_name in all_results:
            bal_acc = all_results[exp_name]['balanced_accuracy']
            print(f"{exp_name:<30} {bal_acc:<15.4f}")
    
    print("-"*80)
    
    # Best performer
    ldam_experiments = {k: v for k, v in all_results.items() if 'LDAM' in k}
    if ldam_experiments:
        best_ldam = max(ldam_experiments.items(), key=lambda x: x[1]['balanced_accuracy'])
        print(f"\n🏆 BEST LDAM METHOD: {best_ldam[0]}")
        print(f"   Balanced Accuracy: {best_ldam[1]['balanced_accuracy']:.4f}")
        
        if baseline_results:
            improvement = best_ldam[1]['balanced_accuracy'] - baseline_results['balanced_accuracy']
            improvement_pct = (improvement / baseline_results['balanced_accuracy']) * 100
            print(f"   Improvement: +{improvement:.4f} (+{improvement_pct:.2f}%)")
    
    print("\n💾 SAVED FILES:")
    print(f"  📁 {results_dir}/")
    print(f"    - ldam_margins.png")
    print(f"    - drw_schedule.png")
    print(f"    - ldam_comparison.png")
    print(f"    - step_2_3_final_report.txt")
    
    print("\n✨ Phase 2 Complete!")
    print("  - All loss function methods tested")
    print("  - Ready for Phase 3: Data-level or ensemble methods")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    main()
