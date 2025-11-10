"""
Step 1.2: Cross-Entropy Baseline Experiments

This script runs two complete baseline experiments:
1. ResNet-50 on Balanced CIFAR-10 (reference performance)
2. ResNet-50 on Imbalanced CIFAR-10 (demonstrates the bias problem)

Both experiments:
- Train for 20 epochs
- Use AdamW optimizer with cosine annealing
- Track comprehensive metrics
- Generate visualizations

Output:
- Checkpoints for both experiments
- Training history plots
- Confusion matrices
- Per-class accuracy comparisons
- Frequency-accuracy correlation analysis
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json

# Import our modules
from data_utils import ImbalancedCIFAR10, get_default_imbalance
from metrics import ImbalanceMetrics
from models import ResNet50CIFAR, count_parameters
from trainer import Trainer, create_optimizer, create_scheduler


def plot_training_history(history_balanced, history_imbalanced, save_dir):
    """
    Plot training curves comparing balanced vs imbalanced experiments.
    
    Args:
        history_balanced (dict): Training history from balanced experiment
        history_imbalanced (dict): Training history from imbalanced experiment
        save_dir (Path): Directory to save plots
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    epochs_balanced = range(1, len(history_balanced['train_loss']) + 1)
    epochs_imbalanced = range(1, len(history_imbalanced['train_loss']) + 1)
    
    # Training Loss
    axes[0, 0].plot(epochs_balanced, history_balanced['train_loss'], 
                    'b-', label='Balanced', linewidth=2)
    axes[0, 0].plot(epochs_imbalanced, history_imbalanced['train_loss'], 
                    'r-', label='Imbalanced', linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # Test Loss
    axes[0, 1].plot(epochs_balanced, history_balanced['test_loss'], 
                    'b-', label='Balanced', linewidth=2)
    axes[0, 1].plot(epochs_imbalanced, history_imbalanced['test_loss'], 
                    'r-', label='Imbalanced', linewidth=2)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].set_title('Test Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    # Overall Accuracy
    axes[1, 0].plot(epochs_balanced, history_balanced['test_acc'], 
                    'b-', label='Balanced', linewidth=2)
    axes[1, 0].plot(epochs_imbalanced, history_imbalanced['test_acc'], 
                    'r-', label='Imbalanced', linewidth=2)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy')
    axes[1, 0].set_title('Test Accuracy (Overall)')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)
    axes[1, 0].set_ylim([0, 1])
    
    # Balanced Accuracy
    axes[1, 1].plot(epochs_balanced, history_balanced['test_balanced_acc'], 
                    'b-', label='Balanced', linewidth=2)
    axes[1, 1].plot(epochs_imbalanced, history_imbalanced['test_balanced_acc'], 
                    'r-', label='Imbalanced', linewidth=2)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Balanced Accuracy')
    axes[1, 1].set_title('Test Accuracy (Balanced)')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    axes[1, 1].set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(save_dir / 'training_curves_comparison.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ Training curves saved to: {save_dir / 'training_curves_comparison.png'}")
    plt.show()


def compare_confusion_matrices(metrics_balanced, metrics_imbalanced, class_names, save_dir):
    """
    Plot confusion matrices side by side.
    
    Args:
        metrics_balanced (ImbalanceMetrics): Metrics from balanced experiment
        metrics_imbalanced (ImbalanceMetrics): Metrics from imbalanced experiment
        class_names (list): Class names
        save_dir (Path): Directory to save plots
    """
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    
    # Get confusion matrices (normalized by true label)
    cm_balanced = metrics_balanced.compute_metrics()['confusion_matrix']
    cm_balanced_norm = cm_balanced.astype('float') / cm_balanced.sum(axis=1, keepdims=True)
    
    cm_imbalanced = metrics_imbalanced.compute_metrics()['confusion_matrix']
    cm_imbalanced_norm = cm_imbalanced.astype('float') / cm_imbalanced.sum(axis=1, keepdims=True)
    
    # Balanced experiment
    sns.heatmap(
        cm_balanced_norm,
        annot=True,
        fmt='.2f',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[0],
        vmin=0,
        vmax=1,
        cbar_kws={'label': 'Proportion'}
    )
    axes[0].set_xlabel('Predicted Label')
    axes[0].set_ylabel('True Label')
    axes[0].set_title('Balanced CIFAR-10\n(Normalized by True Label)')
    
    # Imbalanced experiment
    sns.heatmap(
        cm_imbalanced_norm,
        annot=True,
        fmt='.2f',
        cmap='Reds',
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[1],
        vmin=0,
        vmax=1,
        cbar_kws={'label': 'Proportion'}
    )
    axes[1].set_xlabel('Predicted Label')
    axes[1].set_ylabel('True Label')
    axes[1].set_title('Imbalanced CIFAR-10\n(Normalized by True Label)')
    
    plt.tight_layout()
    plt.savefig(save_dir / 'confusion_matrices_comparison.png', dpi=150, bbox_inches='tight')
    print(f"✓ Confusion matrices saved to: {save_dir / 'confusion_matrices_comparison.png'}")
    plt.show()


def compare_per_class_accuracy(metrics_balanced, metrics_imbalanced, 
                                class_names, train_dist_imbalanced, save_dir):
    """
    Compare per-class accuracy between balanced and imbalanced experiments.
    
    Args:
        metrics_balanced (ImbalanceMetrics): Metrics from balanced experiment
        metrics_imbalanced (ImbalanceMetrics): Metrics from imbalanced experiment
        class_names (list): Class names
        train_dist_imbalanced (dict): Training distribution for imbalanced dataset
        save_dir (Path): Directory to save plots
    """
    acc_balanced = metrics_balanced.get_per_class_accuracy()
    acc_imbalanced = metrics_imbalanced.get_per_class_accuracy()
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    x = np.arange(len(class_names))
    width = 0.35
    
    # Per-class accuracy comparison
    bars1 = axes[0].bar(x - width/2, acc_balanced, width, 
                        label='Balanced', color='steelblue', alpha=0.8)
    bars2 = axes[0].bar(x + width/2, acc_imbalanced, width, 
                        label='Imbalanced', color='coral', alpha=0.8)
    
    axes[0].set_xlabel('Class')
    axes[0].set_ylabel('Accuracy (Recall)')
    axes[0].set_title('Per-Class Accuracy: Balanced vs Imbalanced')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(class_names, rotation=45, ha='right')
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)
    axes[0].set_ylim([0, 1])
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.2f}',
                        ha='center', va='bottom', fontsize=8)
    
    # Training distribution (imbalanced only)
    train_counts = [train_dist_imbalanced[i] for i in range(len(class_names))]
    colors = ['red' if count < 500 else 'steelblue' for count in train_counts]
    axes[1].bar(x, train_counts, color=colors, alpha=0.7)
    axes[1].set_xlabel('Class')
    axes[1].set_ylabel('Training Samples')
    axes[1].set_title('Training Distribution (Imbalanced Experiment)')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(class_names, rotation=45, ha='right')
    axes[1].grid(axis='y', alpha=0.3)
    
    # Highlight minority classes
    for i, count in enumerate(train_counts):
        if count < 500:
            axes[1].text(i, count, f'{count}', ha='center', va='bottom', 
                        fontsize=9, fontweight='bold', color='red')
    
    plt.tight_layout()
    plt.savefig(save_dir / 'per_class_accuracy_comparison.png', dpi=150, bbox_inches='tight')
    print(f"✓ Per-class accuracy comparison saved to: {save_dir / 'per_class_accuracy_comparison.png'}")
    plt.show()


def generate_final_report(metrics_balanced, metrics_imbalanced, 
                          history_balanced, history_imbalanced,
                          train_dist_balanced, train_dist_imbalanced,
                          correlation_imbalanced, p_value_imbalanced,
                          save_dir):
    """
    Generate comprehensive final report.
    
    Args:
        metrics_balanced: Metrics from balanced experiment
        metrics_imbalanced: Metrics from imbalanced experiment
        history_balanced: Training history from balanced experiment
        history_imbalanced: Training history from imbalanced experiment
        train_dist_balanced: Training distribution (balanced)
        train_dist_imbalanced: Training distribution (imbalanced)
        correlation_imbalanced: Frequency-accuracy correlation (imbalanced)
        p_value_imbalanced: P-value for correlation
        save_dir: Directory to save report
    """
    results_balanced = metrics_balanced.compute_metrics()
    results_imbalanced = metrics_imbalanced.compute_metrics()
    
    report = []
    report.append("="*80)
    report.append("STEP 1.2: CROSS-ENTROPY BASELINE EXPERIMENTS - FINAL REPORT")
    report.append("="*80)
    report.append("")
    
    # Experiment Setup
    report.append("EXPERIMENT SETUP")
    report.append("-"*80)
    report.append("Model: ResNet-50 (ImageNet pretrained)")
    report.append("Optimizer: AdamW (lr=1e-3, weight_decay=1e-4)")
    report.append("Scheduler: CosineAnnealingLR (T_max=20)")
    report.append("Loss: Cross-Entropy (standard, no modifications)")
    report.append("Epochs: 20")
    report.append("Batch Size: 128")
    report.append("")
    
    # Dataset Information
    report.append("DATASETS")
    report.append("-"*80)
    report.append("Experiment 1 (Balanced):")
    report.append(f"  Total training samples: {sum(train_dist_balanced.values())}")
    report.append(f"  Samples per class: ~{list(train_dist_balanced.values())[0]}")
    report.append(f"  Imbalance ratio: 1:1 (perfectly balanced)")
    report.append("")
    report.append("Experiment 2 (Imbalanced):")
    report.append(f"  Total training samples: {sum(train_dist_imbalanced.values())}")
    max_samples = max(train_dist_imbalanced.values())
    min_samples = min(train_dist_imbalanced.values())
    report.append(f"  Max samples (class 0): {max_samples}")
    report.append(f"  Min samples (classes 7,8,9): {min_samples}")
    report.append(f"  Imbalance ratio: {max_samples/min_samples:.1f}:1")
    report.append("")
    
    # Results Summary
    report.append("RESULTS SUMMARY")
    report.append("="*80)
    report.append("")
    
    # Experiment 1: Balanced
    report.append("EXPERIMENT 1: BALANCED CIFAR-10")
    report.append("-"*80)
    report.append(f"Final Overall Accuracy:    {results_balanced['overall_accuracy']:.4f} ({results_balanced['overall_accuracy']*100:.2f}%)")
    report.append(f"Final Balanced Accuracy:   {results_balanced['balanced_accuracy']:.4f} ({results_balanced['balanced_accuracy']*100:.2f}%)")
    report.append(f"Final F1-Score (Macro):    {results_balanced['f1_macro']:.4f}")
    report.append(f"Final F1-Score (Weighted): {results_balanced['f1_weighted']:.4f}")
    report.append("")
    report.append("Per-Class Accuracy (Recall):")
    for i in range(10):
        class_name = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                      'dog', 'frog', 'horse', 'ship', 'truck'][i]
        acc = results_balanced['per_class_recall'][i]
        report.append(f"  Class {i} ({class_name:10s}): {acc:.4f} ({acc*100:.2f}%)")
    report.append("")
    
    # Experiment 2: Imbalanced
    report.append("EXPERIMENT 2: IMBALANCED CIFAR-10")
    report.append("-"*80)
    report.append(f"Final Overall Accuracy:    {results_imbalanced['overall_accuracy']:.4f} ({results_imbalanced['overall_accuracy']*100:.2f}%)")
    report.append(f"Final Balanced Accuracy:   {results_imbalanced['balanced_accuracy']:.4f} ({results_imbalanced['balanced_accuracy']*100:.2f}%)")
    report.append(f"Final F1-Score (Macro):    {results_imbalanced['f1_macro']:.4f}")
    report.append(f"Final F1-Score (Weighted): {results_imbalanced['f1_weighted']:.4f}")
    report.append("")
    report.append("Per-Class Accuracy (Recall):")
    for i in range(10):
        class_name = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                      'dog', 'frog', 'horse', 'ship', 'truck'][i]
        acc = results_imbalanced['per_class_recall'][i]
        samples = train_dist_imbalanced[i]
        marker = " ⚠️ MINORITY" if samples < 500 else ""
        report.append(f"  Class {i} ({class_name:10s}): {acc:.4f} ({acc*100:.2f}%) | {samples:4d} samples{marker}")
    report.append("")
    
    # Frequency-Accuracy Correlation (Imbalanced)
    report.append("FREQUENCY-ACCURACY CORRELATION (IMBALANCED)")
    report.append("-"*80)
    report.append(f"Pearson Correlation: ρ = {correlation_imbalanced:.4f} (p = {p_value_imbalanced:.6f})")
    if correlation_imbalanced > 0.7:
        report.append("⚠️  STRONG POSITIVE CORRELATION - Model heavily biased toward frequent classes!")
    elif correlation_imbalanced > 0.4:
        report.append("⚠️  MODERATE POSITIVE CORRELATION - Model shows bias toward frequent classes")
    else:
        report.append("✓ Low correlation - Model is relatively unbiased")
    report.append("")
    
    # Key Findings
    report.append("KEY FINDINGS")
    report.append("="*80)
    
    # Finding 1: Overall vs Balanced Accuracy Gap
    gap_balanced = results_balanced['overall_accuracy'] - results_balanced['balanced_accuracy']
    gap_imbalanced = results_imbalanced['overall_accuracy'] - results_imbalanced['balanced_accuracy']
    
    report.append("1. ACCURACY GAP (Overall - Balanced):")
    report.append(f"   Balanced Dataset:   {gap_balanced:.4f} (small gap = fair performance)")
    report.append(f"   Imbalanced Dataset: {gap_imbalanced:.4f} (large gap = biased performance)")
    report.append("")
    
    # Finding 2: Minority Class Performance
    minority_classes = [7, 8, 9]
    minority_acc_balanced = np.mean([results_balanced['per_class_recall'][i] for i in minority_classes])
    minority_acc_imbalanced = np.mean([results_imbalanced['per_class_recall'][i] for i in minority_classes])
    
    report.append("2. MINORITY CLASS PERFORMANCE (Classes 7, 8, 9):")
    report.append(f"   Balanced Dataset:   {minority_acc_balanced:.4f} ({minority_acc_balanced*100:.2f}%)")
    report.append(f"   Imbalanced Dataset: {minority_acc_imbalanced:.4f} ({minority_acc_imbalanced*100:.2f}%)")
    report.append(f"   Performance Drop:   {(minority_acc_balanced - minority_acc_imbalanced):.4f} ({(minority_acc_balanced - minority_acc_imbalanced)*100:.2f}%)")
    report.append("")
    
    # Finding 3: Majority Class Performance
    majority_classes = [0, 1, 2]
    majority_acc_balanced = np.mean([results_balanced['per_class_recall'][i] for i in majority_classes])
    majority_acc_imbalanced = np.mean([results_imbalanced['per_class_recall'][i] for i in majority_classes])
    
    report.append("3. MAJORITY CLASS PERFORMANCE (Classes 0, 1, 2):")
    report.append(f"   Balanced Dataset:   {majority_acc_balanced:.4f} ({majority_acc_balanced*100:.2f}%)")
    report.append(f"   Imbalanced Dataset: {majority_acc_imbalanced:.4f} ({majority_acc_imbalanced*100:.2f}%)")
    report.append(f"   Performance Change: {(majority_acc_imbalanced - majority_acc_balanced):.4f} ({(majority_acc_imbalanced - majority_acc_balanced)*100:.2f}%)")
    report.append("")
    
    # Conclusions
    report.append("CONCLUSIONS")
    report.append("="*80)
    report.append("")
    report.append("✓ BASELINE ESTABLISHED:")
    report.append(f"  - Balanced CIFAR-10: {results_balanced['balanced_accuracy']*100:.2f}% balanced accuracy (reference)")
    report.append(f"  - Imbalanced CIFAR-10: {results_imbalanced['balanced_accuracy']*100:.2f}% balanced accuracy (baseline to improve)")
    report.append("")
    report.append("⚠️  IMBALANCE PROBLEM CONFIRMED:")
    report.append(f"  - Frequency-Accuracy Correlation: ρ = {correlation_imbalanced:.4f}")
    report.append(f"  - Minority class accuracy: {minority_acc_imbalanced*100:.2f}%")
    report.append(f"  - Majority class accuracy: {majority_acc_imbalanced*100:.2f}%")
    report.append("")
    report.append("🎯 NEXT STEPS:")
    report.append("  Step 2: Data-level solutions (resampling, augmentation)")
    report.append("  Step 3: Algorithm-level solutions (cost-sensitive learning)")
    report.append("  Step 4: Loss-level solutions (Focal Loss, CB Loss, etc.)")
    report.append("")
    report.append("="*80)
    
    # Print report
    report_text = "\n".join(report)
    print(report_text)
    
    # Save report
    report_path = save_dir / 'final_report.txt'
    with open(report_path, 'w') as f:
        f.write(report_text)
    
    print(f"\n✓ Final report saved to: {report_path}")
    
    return report_text


def main():
    """Run Step 1.2: Cross-Entropy Baseline Experiments."""
    
    print("\n" + "="*80)
    print("STEP 1.2: CROSS-ENTROPY BASELINE EXPERIMENTS")
    print("="*80)
    print("\nThis script will run TWO complete experiments:")
    print("  1. ResNet-50 on BALANCED CIFAR-10 (20 epochs)")
    print("  2. ResNet-50 on IMBALANCED CIFAR-10 (20 epochs)")
    print("\nEstimated time: 20-40 minutes (depending on GPU)")
    print("="*80)
    
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n✓ Device: {device}")
    if device == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    
    # Create results directory
    results_dir = Path('./step_1_2_results')
    results_dir.mkdir(exist_ok=True)
    print(f"✓ Results directory: {results_dir}")
    
    # =========================================================================
    # EXPERIMENT 1: BALANCED CIFAR-10
    # =========================================================================
    print("\n" + "="*80)
    print("EXPERIMENT 1: BALANCED CIFAR-10")
    print("="*80)
    
    # Create balanced dataset (all ratios = 1.0)
    balanced_ratio = {i: 1.0 for i in range(10)}
    
    print("\nLoading balanced CIFAR-10...")
    cifar_balanced = ImbalancedCIFAR10(
        root='./data',
        imbalance_ratio=balanced_ratio,
        random_seed=42
    )
    cifar_balanced.print_statistics()
    
    train_loader_balanced, test_loader_balanced = cifar_balanced.get_loaders(
        batch_size=128,
        num_workers=2,
        pin_memory=True
    )
    
    # Create model
    print("\nCreating ResNet-50 model...")
    model_balanced = ResNet50CIFAR(num_classes=10, pretrained=True, dropout=0.0)
    params = count_parameters(model_balanced)
    print(f"✓ Total parameters: {params['total']:,}")
    
    # Setup training
    criterion_balanced = nn.CrossEntropyLoss()
    optimizer_balanced = create_optimizer(model_balanced, 'adamw', lr=1e-3, weight_decay=1e-4)
    scheduler_balanced = create_scheduler(optimizer_balanced, 'cosine', num_epochs=20)
    
    # Metrics tracker
    metrics_balanced = ImbalanceMetrics(cifar_balanced.class_names, num_classes=10)
    
    # Trainer
    trainer_balanced = Trainer(
        model=model_balanced,
        train_loader=train_loader_balanced,
        test_loader=test_loader_balanced,
        criterion=criterion_balanced,
        optimizer=optimizer_balanced,
        scheduler=scheduler_balanced,
        device=device,
        metrics_tracker=metrics_balanced,
        save_dir='./checkpoints',
        experiment_name='step_1_2_balanced'
    )
    
    # Train
    print("\nStarting training (20 epochs)...")
    history_balanced = trainer_balanced.train(num_epochs=20)
    
    print("\n✓ Experiment 1 Complete!")
    print(f"  Best Balanced Accuracy: {trainer_balanced.best_balanced_acc:.4f}")
    
    # =========================================================================
    # EXPERIMENT 2: IMBALANCED CIFAR-10
    # =========================================================================
    print("\n" + "="*80)
    print("EXPERIMENT 2: IMBALANCED CIFAR-10")
    print("="*80)
    
    # Create imbalanced dataset
    imbalanced_ratio = get_default_imbalance()
    
    print("\nLoading imbalanced CIFAR-10...")
    cifar_imbalanced = ImbalancedCIFAR10(
        root='./data',
        imbalance_ratio=imbalanced_ratio,
        random_seed=42
    )
    cifar_imbalanced.print_statistics()
    
    train_loader_imbalanced, test_loader_imbalanced = cifar_imbalanced.get_loaders(
        batch_size=128,
        num_workers=2,
        pin_memory=True
    )
    
    # Create model
    print("\nCreating ResNet-50 model...")
    model_imbalanced = ResNet50CIFAR(num_classes=10, pretrained=True, dropout=0.0)
    
    # Setup training
    criterion_imbalanced = nn.CrossEntropyLoss()
    optimizer_imbalanced = create_optimizer(model_imbalanced, 'adamw', lr=1e-3, weight_decay=1e-4)
    scheduler_imbalanced = create_scheduler(optimizer_imbalanced, 'cosine', num_epochs=20)
    
    # Metrics tracker
    metrics_imbalanced = ImbalanceMetrics(cifar_imbalanced.class_names, num_classes=10)
    
    # Trainer
    trainer_imbalanced = Trainer(
        model=model_imbalanced,
        train_loader=train_loader_imbalanced,
        test_loader=test_loader_imbalanced,
        criterion=criterion_imbalanced,
        optimizer=optimizer_imbalanced,
        scheduler=scheduler_imbalanced,
        device=device,
        metrics_tracker=metrics_imbalanced,
        save_dir='./checkpoints',
        experiment_name='step_1_2_imbalanced'
    )
    
    # Train
    print("\nStarting training (20 epochs)...")
    history_imbalanced = trainer_imbalanced.train(num_epochs=20)
    
    print("\n✓ Experiment 2 Complete!")
    print(f"  Best Balanced Accuracy: {trainer_imbalanced.best_balanced_acc:.4f}")
    
    # =========================================================================
    # ANALYSIS AND VISUALIZATION
    # =========================================================================
    print("\n" + "="*80)
    print("GENERATING ANALYSIS AND VISUALIZATIONS")
    print("="*80)
    
    # Plot training curves
    print("\nGenerating training curves...")
    plot_training_history(history_balanced, history_imbalanced, results_dir)
    
    # Compare confusion matrices
    print("\nGenerating confusion matrices...")
    compare_confusion_matrices(
        metrics_balanced, metrics_imbalanced,
        cifar_balanced.class_names, results_dir
    )
    
    # Compare per-class accuracy
    print("\nGenerating per-class accuracy comparison...")
    compare_per_class_accuracy(
        metrics_balanced, metrics_imbalanced,
        cifar_balanced.class_names,
        cifar_imbalanced.train_distribution,
        results_dir
    )
    
    # Frequency-accuracy correlation (imbalanced only)
    print("\nAnalyzing frequency-accuracy correlation...")
    correlation, p_value = metrics_imbalanced.analyze_frequency_correlation(
        class_distribution=cifar_imbalanced.train_distribution,
        save_path=results_dir / 'frequency_correlation_imbalanced.png'
    )
    
    # Generate individual reports
    print("\nGenerating classification reports...")
    
    print("\n" + "-"*80)
    print("BALANCED EXPERIMENT - CLASSIFICATION REPORT")
    print("-"*80)
    metrics_balanced.print_classification_report()
    
    print("\n" + "-"*80)
    print("IMBALANCED EXPERIMENT - CLASSIFICATION REPORT")
    print("-"*80)
    metrics_imbalanced.print_classification_report()
    
    # Generate final comprehensive report
    print("\nGenerating final report...")
    generate_final_report(
        metrics_balanced, metrics_imbalanced,
        history_balanced, history_imbalanced,
        cifar_balanced.train_distribution,
        cifar_imbalanced.train_distribution,
        correlation, p_value,
        results_dir
    )
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "="*80)
    print("STEP 1.2 COMPLETE!")
    print("="*80)
    
    results_balanced = metrics_balanced.compute_metrics()
    results_imbalanced = metrics_imbalanced.compute_metrics()
    
    print("\n📊 QUICK SUMMARY:")
    print("-"*80)
    print(f"{'Metric':<30} {'Balanced':<15} {'Imbalanced':<15} {'Difference':<15}")
    print("-"*80)
    print(f"{'Overall Accuracy':<30} {results_balanced['overall_accuracy']:<15.4f} "
          f"{results_imbalanced['overall_accuracy']:<15.4f} "
          f"{results_imbalanced['overall_accuracy'] - results_balanced['overall_accuracy']:<15.4f}")
    print(f"{'Balanced Accuracy':<30} {results_balanced['balanced_accuracy']:<15.4f} "
          f"{results_imbalanced['balanced_accuracy']:<15.4f} "
          f"{results_imbalanced['balanced_accuracy'] - results_balanced['balanced_accuracy']:<15.4f}")
    print(f"{'F1-Score (Macro)':<30} {results_balanced['f1_macro']:<15.4f} "
          f"{results_imbalanced['f1_macro']:<15.4f} "
          f"{results_imbalanced['f1_macro'] - results_balanced['f1_macro']:<15.4f}")
    print("-"*80)
    
    minority_acc_balanced = np.mean([results_balanced['per_class_recall'][i] for i in [7, 8, 9]])
    minority_acc_imbalanced = np.mean([results_imbalanced['per_class_recall'][i] for i in [7, 8, 9]])
    
    print(f"{'Minority Class Avg (7,8,9)':<30} {minority_acc_balanced:<15.4f} "
          f"{minority_acc_imbalanced:<15.4f} "
          f"{minority_acc_imbalanced - minority_acc_balanced:<15.4f}")
    print(f"{'Frequency-Acc Correlation':<30} {'N/A':<15} "
          f"{correlation:<15.4f} {'--':<15}")
    print("-"*80)
    
    print("\n💾 SAVED FILES:")
    print(f"  📁 {results_dir}/")
    print(f"    - training_curves_comparison.png")
    print(f"    - confusion_matrices_comparison.png")
    print(f"    - per_class_accuracy_comparison.png")
    print(f"    - frequency_correlation_imbalanced.png")
    print(f"    - final_report.txt")
    print(f"  📁 ./checkpoints/")
    print(f"    - step_1_2_balanced/ (best & last checkpoints)")
    print(f"    - step_1_2_imbalanced/ (best & last checkpoints)")
    
    print("\n✨ Next Steps:")
    print("  - Review final_report.txt for detailed analysis")
    print("  - Use these baselines to measure improvements in future steps")
    print("  - Ready for Step 2: Data-level solutions")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    main()
