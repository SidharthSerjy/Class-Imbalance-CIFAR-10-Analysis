"""
Step 2.4: AM-Softmax (Additive Angular Margin) Experiments

This script runs three experiments with AM-Softmax:
1. Fixed margin (m=0.35 for all classes)
2. Frequency-adaptive margins (larger margins for minority classes)
3. Feature-adaptive margins (based on class separability)

All experiments use:
- 3 epoch warmup without margins
- Then apply margins for remaining 17 epochs

AM-Softmax applies margins in angular (cosine) space:
- Creates more discriminative features
- Especially effective for face recognition
- Adapted here for imbalanced classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from tqdm import tqdm

# Import our modules
from data_utils import ImbalancedCIFAR10, get_default_imbalance
from metrics import ImbalanceMetrics
from models import ResNet50CIFAR
from trainer import create_optimizer, create_scheduler
from am_softmax import (
    AMSoftmaxWithWarmup,
    compute_frequency_adaptive_margins,
    compute_feature_adaptive_margins
)


class AMSoftmaxTrainer:
    """
    Custom trainer for AM-Softmax with warmup.
    
    Handles:
    - Warmup scheduling (no margins initially)
    - Feature extraction and AM-Softmax forward pass
    - Margin adaptation over epochs
    """
    
    def __init__(
        self,
        model,
        am_softmax,
        train_loader,
        test_loader,
        optimizer,
        scheduler,
        device='cuda',
        metrics_tracker=None,
        save_dir='./checkpoints',
        experiment_name='am_softmax_experiment'
    ):
        self.model = model.to(device)
        self.am_softmax = am_softmax.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.metrics_tracker = metrics_tracker
        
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
            'warmup_phase': []
        }
        
        # Best model tracking
        self.best_balanced_acc = 0.0
        self.best_epoch = 0
    
    def train_epoch(self, epoch):
        """Train for one epoch."""
        self.model.train()
        self.am_softmax.train()
        
        # Set warmup epoch
        self.am_softmax.set_epoch(epoch)
        is_warmup = self.am_softmax.is_warmup()
        self.history['warmup_phase'].append('warmup' if is_warmup else 'margin')
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        for images, labels in self.train_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            # Extract features
            features = self.model.get_features(images)
            
            # Apply AM-Softmax
            logits = self.am_softmax(features, labels)
            
            # Compute loss
            loss = F.cross_entropy(logits, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item() * images.size(0)
            _, predicted = logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        avg_loss = total_loss / total
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    @torch.no_grad()
    def evaluate(self):
        """Evaluate on test set."""
        self.model.eval()
        self.am_softmax.eval()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        # Reset metrics tracker
        if self.metrics_tracker is not None:
            self.metrics_tracker.reset()
        
        for images, labels in self.test_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Extract features
            features = self.model.get_features(images)
            
            # Apply AM-Softmax
            logits = self.am_softmax(features, labels)
            
            # Compute loss
            loss = F.cross_entropy(logits, labels)
            
            # Statistics
            total_loss += loss.item() * images.size(0)
            _, predicted = logits.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update metrics tracker
            if self.metrics_tracker is not None:
                self.metrics_tracker.update(predicted, labels)
        
        avg_loss = total_loss / total
        accuracy = correct / total
        
        # Get balanced accuracy
        balanced_acc = None
        if self.metrics_tracker is not None:
            metrics = self.metrics_tracker.compute_metrics()
            balanced_acc = metrics['balanced_accuracy']
        
        return avg_loss, accuracy, balanced_acc
    
    def train(self, num_epochs):
        """Train for multiple epochs."""
        print(f"\n{'='*70}")
        print(f"Training for {num_epochs} epochs")
        print(f"Warmup: {self.am_softmax.warmup_epochs} epochs (no margins)")
        print(f"{'='*70}\n")
        
        for epoch in range(num_epochs):
            # Print phase transition
            if epoch == self.am_softmax.warmup_epochs:
                print(f"\n{'='*70}")
                print(f"WARMUP COMPLETE - APPLYING MARGINS (epoch {epoch+1})")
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
            phase = self.history['warmup_phase'][-1]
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
            'am_softmax_state_dict': self.am_softmax.state_dict(),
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
        
        # Save history as JSON
        history_path = self.save_dir / 'history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)


def visualize_margin_strategies(cls_num_list, class_names, save_dir):
    """
    Visualize different margin strategies.
    
    Args:
        cls_num_list (list): Class distribution
        class_names (list): Class names
        save_dir (Path): Directory to save plots
    """
    # Compute margins using different strategies
    fixed_margins = torch.tensor([0.35] * len(class_names))
    freq_margins = compute_frequency_adaptive_margins(cls_num_list, base_margin=0.35)
    
    # For feature-adaptive, we'll simulate based on frequency (placeholder)
    # In practice, this is computed from actual features
    # Simulate: less frequent classes have lower separability
    freq_normalized = np.array(cls_num_list) / max(cls_num_list)
    simulated_separability = freq_normalized + 0.5  # Add baseline
    feature_margins = torch.FloatTensor(0.35 / simulated_separability)
    feature_margins = torch.clamp(feature_margins, 0.1, 0.5)
    
    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    x = np.arange(len(class_names))
    width = 0.25
    
    # 1. Margin comparison
    axes[0, 0].bar(x - width, fixed_margins.numpy(), width, 
                   label='Fixed (0.35)', color='steelblue', alpha=0.8)
    axes[0, 0].bar(x, freq_margins.numpy(), width, 
                   label='Frequency-Adaptive', color='orange', alpha=0.8)
    axes[0, 0].bar(x + width, feature_margins.numpy(), width, 
                   label='Feature-Adaptive (simulated)', color='green', alpha=0.8)
    
    axes[0, 0].set_xlabel('Class')
    axes[0, 0].set_ylabel('Margin')
    axes[0, 0].set_title('Margin Strategies Comparison')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(class_names, rotation=45, ha='right')
    axes[0, 0].legend()
    axes[0, 0].grid(axis='y', alpha=0.3)
    
    # 2. Frequency-adaptive margins details
    colors = ['red' if count < 500 else 'steelblue' for count in cls_num_list]
    axes[0, 1].bar(x, freq_margins.numpy(), color=colors, alpha=0.8)
    axes[0, 1].set_xlabel('Class')
    axes[0, 1].set_ylabel('Margin')
    axes[0, 1].set_title('Frequency-Adaptive Margins\n(Larger margins for minority classes)')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(class_names, rotation=45, ha='right')
    axes[0, 1].grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(freq_margins.numpy()):
        axes[0, 1].text(i, v + 0.01, f'{v:.2f}', ha='center', fontsize=8)
    
    # 3. Margin vs Frequency
    axes[1, 0].scatter(cls_num_list, freq_margins.numpy(), s=100, alpha=0.7, 
                      c=colors, edgecolors='black')
    axes[1, 0].set_xlabel('Number of Training Samples')
    axes[1, 0].set_ylabel('Margin')
    axes[1, 0].set_title('Frequency-Adaptive: Margin vs Sample Count')
    axes[1, 0].set_xscale('log')
    axes[1, 0].grid(alpha=0.3)
    
    # Add labels for minority classes
    for i, (count, margin) in enumerate(zip(cls_num_list, freq_margins.numpy())):
        if count < 500:
            axes[1, 0].annotate(class_names[i], (count, margin),
                              xytext=(5, 5), textcoords='offset points',
                              fontsize=8, color='red')
    
    # 4. Training distribution context
    axes[1, 1].bar(x, cls_num_list, color=colors, alpha=0.7)
    axes[1, 1].set_xlabel('Class')
    axes[1, 1].set_ylabel('Training Samples')
    axes[1, 1].set_title('Training Distribution (Context)')
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(class_names, rotation=45, ha='right')
    axes[1, 1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_dir / 'margin_strategies.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ Margin strategies plot saved to: {save_dir / 'margin_strategies.png'}")
    plt.show()


def compare_all_results(results_dict, class_names, save_dir):
    """Compare all AM-Softmax experiments."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    experiments = list(results_dict.keys())
    
    # Colors
    colors_map = {
        'Baseline': 'red',
        'LDAM + DRW (5ep)': 'purple',
        'AM-Softmax (Fixed)': 'lightblue',
        'AM-Softmax (Freq-Adaptive)': 'blue',
        'AM-Softmax (Feature-Adaptive)': 'darkblue'
    }
    
    exp_colors = [colors_map.get(exp, 'gray') for exp in experiments]
    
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
    
    # 3. Margin Strategy Effect (AM-Softmax only)
    am_experiments = [exp for exp in experiments if 'AM-Softmax' in exp]
    
    if am_experiments:
        am_bal_accs = [results_dict[exp]['balanced_accuracy'] for exp in am_experiments]
        strategy_names = ['Fixed', 'Freq-Adapt', 'Feat-Adapt'][:len(am_experiments)]
        strategy_colors = ['lightblue', 'blue', 'darkblue'][:len(am_experiments)]
        
        axes[1, 0].bar(range(len(am_experiments)), am_bal_accs, 
                      color=strategy_colors, alpha=0.8)
        axes[1, 0].set_xlabel('Margin Strategy')
        axes[1, 0].set_ylabel('Balanced Accuracy')
        axes[1, 0].set_title('Effect of Margin Strategy (AM-Softmax only)')
        axes[1, 0].set_xticks(range(len(am_experiments)))
        axes[1, 0].set_xticklabels(strategy_names)
        axes[1, 0].set_ylim([0, 1])
        axes[1, 0].grid(axis='y', alpha=0.3)
        
        for i, v in enumerate(am_bal_accs):
            axes[1, 0].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
    
    # 4. Method Comparison Summary
    method_comparison = {}
    for exp in experiments:
        if 'Baseline' in exp:
            method_comparison['Baseline'] = results_dict[exp]['balanced_accuracy']
        elif 'LDAM' in exp:
            method_comparison['LDAM+DRW'] = results_dict[exp]['balanced_accuracy']
        elif 'Freq-Adaptive' in exp:
            method_comparison['AM-Softmax'] = results_dict[exp]['balanced_accuracy']
    
    if method_comparison:
        methods = list(method_comparison.keys())
        values = list(method_comparison.values())
        method_colors = ['red', 'purple', 'blue'][:len(methods)]
        
        axes[1, 1].bar(range(len(methods)), values, color=method_colors, alpha=0.8)
        axes[1, 1].set_ylabel('Balanced Accuracy')
        axes[1, 1].set_title('Best Representative from Each Method Family')
        axes[1, 1].set_xticks(range(len(methods)))
        axes[1, 1].set_xticklabels(methods, fontsize=10)
        axes[1, 1].set_ylim([0, 1])
        axes[1, 1].grid(axis='y', alpha=0.3)
        
        for i, v in enumerate(values):
            axes[1, 1].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_dir / 'am_softmax_comparison.png', dpi=150, bbox_inches='tight')
    print(f"✓ AM-Softmax comparison plot saved to: {save_dir / 'am_softmax_comparison.png'}")
    plt.show()


def generate_final_report(results_dict, baseline_results, save_dir):
    """Generate comprehensive final report."""
    report = []
    report.append("="*80)
    report.append("STEP 2.4: AM-SOFTMAX (ADDITIVE ANGULAR MARGIN) - FINAL REPORT")
    report.append("="*80)
    report.append("")
    
    # Method description
    report.append("METHOD: AM-SOFTMAX (CosFace)")
    report.append("-"*80)
    report.append("Additive margin in angular (cosine) space:")
    report.append("  - Standard: cos(θ)")
    report.append("  - AM-Softmax: cos(θ) - m")
    report.append("")
    report.append("Effect:")
    report.append("  - Pushes decision boundary away from class center")
    report.append("  - Creates more discriminative features")
    report.append("  - Especially effective in angular space (normalized features)")
    report.append("")
    
    report.append("MARGIN STRATEGIES TESTED:")
    report.append("-"*80)
    report.append("1. Fixed: m = 0.35 for all classes")
    report.append("   → Simple, treats all classes equally")
    report.append("")
    report.append("2. Frequency-Adaptive: m_i = base / freq_i^0.25")
    report.append("   → Larger margins for minority classes")
    report.append("   → Automatically adapts to imbalance")
    report.append("")
    report.append("3. Feature-Adaptive: m_i based on class separability")
    report.append("   → Larger margins for less separable classes")
    report.append("   → Requires feature analysis")
    report.append("")
    
    report.append("TRAINING SCHEDULE:")
    report.append("-"*80)
    report.append("All experiments use 3-epoch warmup:")
    report.append("  - Epochs 1-3: No margins (m=0) → learn representations")
    report.append("  - Epochs 4-20: Apply margins → refine boundaries")
    report.append("")
    
    # Results table
    report.append("RESULTS SUMMARY")
    report.append("="*80)
    report.append("")
    report.append(f"{'Experiment':<35} {'Overall':<12} {'Balanced':<12} {'F1-Macro':<12}")
    report.append("-"*80)
    
    for exp_name in results_dict.keys():
        results = results_dict[exp_name]
        report.append(f"{exp_name:<35} {results['overall_accuracy']:<12.4f} "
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
    
    # Margin strategy analysis
    am_experiments = {k: v for k, v in results_dict.items() if 'AM-Softmax' in k}
    
    if len(am_experiments) > 1:
        report.append("MARGIN STRATEGY ANALYSIS")
        report.append("="*80)
        report.append("")
        
        for strategy in ['Fixed', 'Freq-Adaptive', 'Feature-Adaptive']:
            exp_name = f'AM-Softmax ({strategy})'
            if exp_name in am_experiments:
                bal_acc = am_experiments[exp_name]['balanced_accuracy']
                report.append(f"{strategy:20s}: {bal_acc:.4f} balanced accuracy")
        
        report.append("")
        
        # Find best strategy
        best_am = max(am_experiments.items(), key=lambda x: x[1]['balanced_accuracy'])
        strategy_name = best_am[0].split('(')[1].split(')')[0]
        
        report.append(f"Best Strategy: {strategy_name}")
        report.append(f"  Balanced Accuracy: {best_am[1]['balanced_accuracy']:.4f}")
        report.append("")
        
        # Compare to fixed
        if 'AM-Softmax (Fixed)' in am_experiments:
            fixed_bal = am_experiments['AM-Softmax (Fixed)']['balanced_accuracy']
            best_bal = best_am[1]['balanced_accuracy']
            improvement = best_bal - fixed_bal
            
            if improvement > 0.02:
                report.append(f"Adaptive margins provide SIGNIFICANT benefit: +{improvement:.4f}")
            elif improvement > 0:
                report.append(f"Adaptive margins provide MODEST benefit: +{improvement:.4f}")
            else:
                report.append(f"Adaptive margins provide NO benefit (fixed is better)")
        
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
    report.append("2. COMPARISON TO OTHER METHODS:")
    
    for method_name in ['LDAM + DRW (5ep)', 'AM-Softmax (Freq-Adaptive)']:
        if method_name in results_dict:
            bal_acc = results_dict[method_name]['balanced_accuracy']
            report.append(f"   {method_name:30s}: {bal_acc:.4f}")
    
    report.append("")
    
    # Angular margins insight
    report.append("3. ANGULAR MARGIN EFFECTIVENESS:")
    
    if 'AM-Softmax (Fixed)' in results_dict and baseline_results:
        am_bal = results_dict['AM-Softmax (Fixed)']['balanced_accuracy']
        baseline_bal = baseline_results['balanced_accuracy']
        improvement = am_bal - baseline_bal
        
        if improvement > 0.15:
            report.append("   ✓ Angular margins are HIGHLY EFFECTIVE")
        elif improvement > 0.08:
            report.append("   ✓ Angular margins provide MODERATE benefit")
        else:
            report.append("   → Angular margins provide LIMITED benefit")
        
        report.append(f"   → Improvement over baseline: +{improvement:.4f}")
    
    report.append("")
    
    # Recommendations
    report.append("RECOMMENDATIONS")
    report.append("="*80)
    report.append("")
    report.append(f"🏆 Best method: {best_exp[0]}")
    
    if 'Freq-Adaptive' in best_exp[0]:
        report.append("   → Use frequency-adaptive margins")
        report.append("   → Automatically adapts to class imbalance")
    elif 'Feature-Adaptive' in best_exp[0]:
        report.append("   → Use feature-adaptive margins")
        report.append("   → Requires feature analysis but more precise")
    else:
        report.append("   → Fixed margins work well")
        report.append("   → Simpler approach is sufficient")
    
    report.append("")
    report.append("💡 When to use AM-Softmax:")
    report.append("  - When feature discrimination is important")
    report.append("  - When L2 normalization makes sense for your data")
    report.append("  - When you can afford warmup training schedule")
    report.append("")
    report.append("💡 When to use other methods:")
    report.append("  - LDAM+DRW: If margin-based loss with reweighting works better")
    report.append("  - Focal+CB: If focusing on hard examples is more important")
    report.append("  - CB-CE: If you want simplest effective method")
    report.append("")
    
    report.append("="*80)
    
    # Save and print
    report_text = "\n".join(report)
    print(report_text)
    
    report_path = save_dir / 'step_2_4_final_report.txt'
    with open(report_path, 'w') as f:
        f.write(report_text)
    
    print(f"\n✓ Final report saved to: {report_path}")


def main():
    """Run Step 2.4: AM-Softmax Experiments."""
    
    print("\n" + "="*80)
    print("STEP 2.4: AM-SOFTMAX (ADDITIVE ANGULAR MARGIN) EXPERIMENTS")
    print("="*80)
    print("\nThis script will run THREE experiments:")
    print("  1. AM-Softmax with fixed margin (m=0.35)")
    print("  2. AM-Softmax with frequency-adaptive margins")
    print("  3. AM-Softmax with feature-adaptive margins")
    print("\nAll use 3-epoch warmup + 17 epochs with margins (20 total)")
    print("Estimated time: 45-60 minutes (depending on GPU)")
    print("="*80)
    
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n✓ Device: {device}")
    if device == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    
    # Create results directory
    results_dir = Path('./step_2_4_results')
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
    
    # Get class distribution
    cls_num_list = [cifar.train_distribution[i] for i in range(10)]
    
    # Visualize margin strategies
    print("\nVisualizing margin strategies...")
    visualize_margin_strategies(cls_num_list, cifar.class_names, results_dir)
    
    # Store results
    all_results = {}
    all_metrics = {}
    
    # Experiment configurations
    experiments = [
        {'name': 'AM-Softmax (Fixed)', 'margin_type': 'fixed'},
        {'name': 'AM-Softmax (Freq-Adaptive)', 'margin_type': 'frequency'},
        # Feature-adaptive will be computed after first model is trained
    ]
    
    # Feature dimension (ResNet-50)
    feature_dim = 2048
    
    # Run experiments
    for exp_config in experiments:
        exp_name = exp_config['name']
        margin_type = exp_config['margin_type']
        
        print("\n" + "="*80)
        print(f"EXPERIMENT: {exp_name}")
        print("="*80)
        
        # Compute margins
        if margin_type == 'fixed':
            print("\nUsing fixed margin: m=0.35 for all classes")
            margins = 0.35
        elif margin_type == 'frequency':
            print("\nComputing frequency-adaptive margins...")
            margins = compute_frequency_adaptive_margins(
                cls_num_list,
                base_margin=0.35,
                gamma=0.25,
                min_margin=0.1,
                max_margin=0.5
            )
            print("Frequency-adaptive margins:")
            for i, margin in enumerate(margins):
                samples = cls_num_list[i]
                marker = " ← MINORITY" if samples < 500 else ""
                print(f"  Class {i} ({cifar.class_names[i]:10s}): "
                      f"margin={margin:.3f} | {samples:4d} samples{marker}")
        
        # Create model
        print("\nCreating ResNet-50 model...")
        model = ResNet50CIFAR(num_classes=10, pretrained=True, dropout=0.0)
        
        # Create AM-Softmax layer
        print(f"Creating AM-Softmax layer (feature_dim={feature_dim})...")
        am_softmax = AMSoftmaxWithWarmup(
            in_features=feature_dim,
            num_classes=10,
            s=30.0,
            m=margins,
            warmup_epochs=3
        )
        
        # Optimizer (for both model and AM-Softmax)
        params = list(model.parameters()) + list(am_softmax.parameters())
        optimizer = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
        
        # Metrics tracker
        metrics = ImbalanceMetrics(cifar.class_names, num_classes=10)
        
        # Trainer
        exp_name_safe = exp_name.replace(' ', '_').replace('(', '').replace(')', '')
        trainer = AMSoftmaxTrainer(
            model=model,
            am_softmax=am_softmax,
            train_loader=train_loader,
            test_loader=test_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            metrics_tracker=metrics,
            save_dir='./checkpoints',
            experiment_name=f'step_2_4_{exp_name_safe}'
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
        
        # Save model for feature-adaptive margin computation
        if margin_type == 'fixed':
            trained_model_for_features = model
    
    # Experiment 3: Feature-adaptive margins
    print("\n" + "="*80)
    print("EXPERIMENT: AM-Softmax (Feature-Adaptive)")
    print("="*80)
    print("\nComputing feature-adaptive margins from trained model...")
    
    # Compute feature-adaptive margins
    feature_margins = compute_feature_adaptive_margins(
        trained_model_for_features,
        train_loader,
        num_classes=10,
        device=device,
        base_margin=0.35,
        num_batches=50
    )
    
    print("\nFeature-adaptive margins:")
    for i, margin in enumerate(feature_margins):
        samples = cls_num_list[i]
        marker = " ← MINORITY" if samples < 500 else ""
        print(f"  Class {i} ({cifar.class_names[i]:10s}): "
              f"margin={margin:.3f} | {samples:4d} samples{marker}")
    
    # Create new model and AM-Softmax with feature margins
    model = ResNet50CIFAR(num_classes=10, pretrained=True, dropout=0.0)
    am_softmax = AMSoftmaxWithWarmup(
        in_features=feature_dim,
        num_classes=10,
        s=30.0,
        m=feature_margins,
        warmup_epochs=3
    )
    
    # Optimizer and scheduler
    params = list(model.parameters()) + list(am_softmax.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
    
    # Metrics
    metrics = ImbalanceMetrics(cifar.class_names, num_classes=10)
    
    # Trainer
    trainer = AMSoftmaxTrainer(
        model=model,
        am_softmax=am_softmax,
        train_loader=train_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        metrics_tracker=metrics,
        save_dir='./checkpoints',
        experiment_name='step_2_4_AM-Softmax_Feature-Adaptive'
    )
    
    # Train
    print(f"\nStarting training...")
    history = trainer.train(num_epochs=20)
    
    # Store results
    all_results['AM-Softmax (Feature-Adaptive)'] = metrics.compute_metrics()
    all_metrics['AM-Softmax (Feature-Adaptive)'] = metrics
    
    print(f"\n✓ Experiment Complete!")
    print(f"  Best Balanced Accuracy: {trainer.best_balanced_acc:.4f}")
    
    # Print classification report
    print(f"\nAM-Softmax (Feature-Adaptive) - Classification Report:")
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
    
    # Load LDAM+DRW (best previous method)
    ldam_path = Path('./checkpoints/step_2_3_LDAM_DRW_5ep/best_checkpoint.pth')
    if ldam_path.exists():
        print("\n✓ Loading LDAM+DRW results (from checkpoint history)...")
        checkpoint = torch.load(ldam_path, map_location=device)
        if 'history' in checkpoint:
            history = checkpoint['history']
            best_bal_acc = checkpoint.get('best_balanced_acc', 0)
            # Create placeholder results (simplified)
            all_results['LDAM + DRW (5ep)'] = {
                'balanced_accuracy': best_bal_acc,
                'overall_accuracy': history['test_acc'][-1] if 'test_acc' in history else 0,
                'f1_macro': 0,  # Not stored in checkpoint
                'per_class_recall': [0]*10  # Not stored
            }
            print(f"  LDAM+DRW Balanced Accuracy: {best_bal_acc:.4f}")
    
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
    print("STEP 2.4 COMPLETE!")
    print("="*80)
    
    print("\n📊 RESULTS SUMMARY:")
    print("-"*80)
    print(f"{'Experiment':<35} {'Balanced Acc':<15}")
    print("-"*80)
    
    for exp_name in ['Baseline', 'LDAM + DRW (5ep)', 
                     'AM-Softmax (Fixed)', 'AM-Softmax (Freq-Adaptive)', 
                     'AM-Softmax (Feature-Adaptive)']:
        if exp_name in all_results:
            bal_acc = all_results[exp_name]['balanced_accuracy']
            print(f"{exp_name:<35} {bal_acc:<15.4f}")
    
    print("-"*80)
    
    # Best AM-Softmax
    am_experiments = {k: v for k, v in all_results.items() if 'AM-Softmax' in k}
    if am_experiments:
        best_am = max(am_experiments.items(), key=lambda x: x[1]['balanced_accuracy'])
        print(f"\n🏆 BEST AM-SOFTMAX METHOD: {best_am[0]}")
        print(f"   Balanced Accuracy: {best_am[1]['balanced_accuracy']:.4f}")
        
        if baseline_results:
            improvement = best_am[1]['balanced_accuracy'] - baseline_results['balanced_accuracy']
            improvement_pct = (improvement / baseline_results['balanced_accuracy']) * 100
            print(f"   Improvement: +{improvement:.4f} (+{improvement_pct:.2f}%)")
    
    print("\n💾 SAVED FILES:")
    print(f"  📁 {results_dir}/")
    print(f"    - margin_strategies.png")
    print(f"    - am_softmax_comparison.png")
    print(f"    - step_2_4_final_report.txt")
    
    print("\n🎉 Phase 2 COMPLETE!")
    print("  All loss-based methods tested:")
    print("  ✅ CB-CE (Class-balanced)")
    print("  ✅ Focal Loss (Hard example mining)")
    print("  ✅ LDAM + DRW (Margin + deferred reweighting)")
    print("  ✅ AM-Softmax (Angular margin)")
    
    print("\n✨ Ready for Phase 3 or final comparison!")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    main()
