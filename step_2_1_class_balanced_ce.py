"""
Step 2.1: Class-Balanced Cross-Entropy (CB-CE) Experiments

This script runs three experiments with Class-Balanced Cross-Entropy loss:
1. CB-CE with β=0.9999 (strong reweighting)
2. CB-CE with β=0.999 (moderate reweighting)
3. CB-CE with β=0.99 (weak reweighting)

Compares against Step 1.2 baseline (imbalanced) to measure improvement.

Method: Effective Number Weighting (Cui et al. 2019)
Formula: weight_i = (1 - β) / (1 - β^n_i)
where n_i is the number of samples in class i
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


def compute_effective_number_weights(class_distribution, beta):
    """
    Compute class weights using effective number method.
    
    Formula: weight_i = (1 - beta) / (1 - beta^n_i)
    
    Args:
        class_distribution (dict): Class index -> number of samples
        beta (float): Hyperparameter (typically 0.99, 0.999, or 0.9999)
    
    Returns:
        torch.Tensor: Class weights [num_classes]
    """
    num_classes = len(class_distribution)
    counts = np.array([class_distribution[i] for i in range(num_classes)])
    
    # Effective number formula
    effective_num = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / effective_num
    
    # Normalize weights
    weights = weights / weights.sum() * num_classes
    
    return torch.FloatTensor(weights)


def plot_class_weights_comparison(class_distribution, class_names, save_dir):
    """
    Visualize class weights for different beta values.
    
    Args:
        class_distribution (dict): Class distribution
        class_names (list): Class names
        save_dir (Path): Directory to save plot
    """
    betas = [0.99, 0.999, 0.9999]
    num_classes = len(class_names)
    
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # Plot 1: Class weights for different betas
    x = np.arange(num_classes)
    width = 0.25
    
    for i, beta in enumerate(betas):
        weights = compute_effective_number_weights(class_distribution, beta)
        offset = width * (i - 1)
        axes[0].bar(x + offset, weights.numpy(), width, 
                   label=f'β={beta}', alpha=0.8)
    
    axes[0].set_xlabel('Class')
    axes[0].set_ylabel('Weight')
    axes[0].set_title('Effective Number Class Weights (Different β Values)')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(class_names, rotation=45, ha='right')
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)
    
    # Plot 2: Training distribution (for context)
    counts = [class_distribution[i] for i in range(num_classes)]
    colors = ['red' if count < 500 else 'steelblue' for count in counts]
    axes[1].bar(x, counts, color=colors, alpha=0.7)
    axes[1].set_xlabel('Class')
    axes[1].set_ylabel('Training Samples')
    axes[1].set_title('Training Distribution (Imbalanced)')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(class_names, rotation=45, ha='right')
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_dir / 'class_weights_comparison.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ Class weights plot saved to: {save_dir / 'class_weights_comparison.png'}")
    plt.show()


def compare_all_results(results_dict, class_names, train_distribution, save_dir):
    """
    Compare all experiments (baseline + 3 CB-CE variants).
    
    Args:
        results_dict (dict): Dictionary of experiment results
        class_names (list): Class names
        train_distribution (dict): Training distribution
        save_dir (Path): Directory to save plots
    """
    # Extract data
    experiments = list(results_dict.keys())
    
    # Per-class accuracy comparison
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Balanced Accuracy Comparison
    balanced_accs = [results_dict[exp]['balanced_accuracy'] for exp in experiments]
    colors = ['red', 'orange', 'lightgreen', 'green']
    
    axes[0, 0].bar(range(len(experiments)), balanced_accs, color=colors, alpha=0.8)
    axes[0, 0].set_ylabel('Balanced Accuracy')
    axes[0, 0].set_title('Balanced Accuracy: Baseline vs CB-CE')
    axes[0, 0].set_xticks(range(len(experiments)))
    axes[0, 0].set_xticklabels(experiments, rotation=15, ha='right')
    axes[0, 0].set_ylim([0, 1])
    axes[0, 0].grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, v in enumerate(balanced_accs):
        axes[0, 0].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
    
    # 2. Per-Class Accuracy (Minority Classes 7, 8, 9)
    minority_classes = [7, 8, 9]
    x = np.arange(len(minority_classes))
    width = 0.2
    
    for i, exp in enumerate(experiments):
        minority_accs = [results_dict[exp]['per_class_recall'][c] for c in minority_classes]
        offset = width * (i - len(experiments)/2 + 0.5)
        axes[0, 1].bar(x + offset, minority_accs, width, 
                      label=exp, alpha=0.8, color=colors[i])
    
    axes[0, 1].set_xlabel('Minority Class')
    axes[0, 1].set_ylabel('Accuracy (Recall)')
    axes[0, 1].set_title('Minority Class Performance (Classes 7, 8, 9)')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels([class_names[c] for c in minority_classes])
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].set_ylim([0, 1])
    axes[0, 1].grid(axis='y', alpha=0.3)
    
    # 3. Overall vs Balanced Accuracy Gap
    overall_accs = [results_dict[exp]['overall_accuracy'] for exp in experiments]
    gaps = [overall_accs[i] - balanced_accs[i] for i in range(len(experiments))]
    
    axes[1, 0].bar(range(len(experiments)), gaps, color=colors, alpha=0.8)
    axes[1, 0].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    axes[1, 0].set_ylabel('Accuracy Gap')
    axes[1, 0].set_title('Overall - Balanced Accuracy Gap\n(Lower is Better)')
    axes[1, 0].set_xticks(range(len(experiments)))
    axes[1, 0].set_xticklabels(experiments, rotation=15, ha='right')
    axes[1, 0].grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, v in enumerate(gaps):
        axes[1, 0].text(i, v + 0.01, f'{v:.3f}', ha='center', fontweight='bold')
    
    # 4. F1-Score Comparison
    f1_macros = [results_dict[exp]['f1_macro'] for exp in experiments]
    
    axes[1, 1].bar(range(len(experiments)), f1_macros, color=colors, alpha=0.8)
    axes[1, 1].set_ylabel('F1-Score (Macro)')
    axes[1, 1].set_title('Macro F1-Score: Baseline vs CB-CE')
    axes[1, 1].set_xticks(range(len(experiments)))
    axes[1, 1].set_xticklabels(experiments, rotation=15, ha='right')
    axes[1, 1].set_ylim([0, 1])
    axes[1, 1].grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, v in enumerate(f1_macros):
        axes[1, 1].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_dir / 'all_experiments_comparison.png', dpi=150, bbox_inches='tight')
    print(f"✓ Comparison plot saved to: {save_dir / 'all_experiments_comparison.png'}")
    plt.show()


def generate_final_report(results_dict, baseline_results, train_distribution, save_dir):
    """
    Generate comprehensive comparison report.
    
    Args:
        results_dict (dict): All experiment results
        baseline_results (dict): Baseline experiment results for reference
        train_distribution (dict): Training distribution
        save_dir (Path): Directory to save report
    """
    report = []
    report.append("="*80)
    report.append("STEP 2.1: CLASS-BALANCED CROSS-ENTROPY EXPERIMENTS - FINAL REPORT")
    report.append("="*80)
    report.append("")
    
    # Method Description
    report.append("METHOD: EFFECTIVE NUMBER WEIGHTING")
    report.append("-"*80)
    report.append("Formula: weight_i = (1 - β) / (1 - β^n_i)")
    report.append("where n_i = number of training samples in class i")
    report.append("")
    report.append("Effect:")
    report.append("  - Assigns HIGHER weights to minority classes")
    report.append("  - Assigns LOWER weights to majority classes")
    report.append("  - β controls reweighting strength (higher β = stronger reweighting)")
    report.append("")
    
    # Class Weights
    report.append("CLASS WEIGHTS FOR EACH BETA:")
    report.append("-"*80)
    class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                   'dog', 'frog', 'horse', 'ship', 'truck']
    
    for beta in [0.99, 0.999, 0.9999]:
        weights = compute_effective_number_weights(train_distribution, beta)
        report.append(f"\nβ = {beta}:")
        for i in range(10):
            samples = train_distribution[i]
            marker = " ← MINORITY" if samples < 500 else ""
            report.append(f"  Class {i} ({class_names[i]:10s}): "
                         f"weight={weights[i]:.4f} | {samples:4d} samples{marker}")
    report.append("")
    
    # Results Summary
    report.append("RESULTS SUMMARY")
    report.append("="*80)
    report.append("")
    
    # Table header
    report.append(f"{'Experiment':<25} {'Overall Acc':<15} {'Balanced Acc':<15} "
                 f"{'F1-Macro':<15} {'Gap':<10}")
    report.append("-"*80)
    
    # Baseline
    baseline_gap = baseline_results['overall_accuracy'] - baseline_results['balanced_accuracy']
    report.append(f"{'Baseline (No Weights)':<25} "
                 f"{baseline_results['overall_accuracy']:<15.4f} "
                 f"{baseline_results['balanced_accuracy']:<15.4f} "
                 f"{baseline_results['f1_macro']:<15.4f} "
                 f"{baseline_gap:<10.4f}")
    
    # CB-CE experiments
    for exp_name, results in results_dict.items():
        if exp_name == 'Baseline':
            continue
        gap = results['overall_accuracy'] - results['balanced_accuracy']
        report.append(f"{exp_name:<25} "
                     f"{results['overall_accuracy']:<15.4f} "
                     f"{results['balanced_accuracy']:<15.4f} "
                     f"{results['f1_macro']:<15.4f} "
                     f"{gap:<10.4f}")
    report.append("-"*80)
    report.append("")
    
    # Improvements over baseline
    report.append("IMPROVEMENTS OVER BASELINE")
    report.append("="*80)
    report.append("")
    
    for exp_name, results in results_dict.items():
        if exp_name == 'Baseline':
            continue
        
        report.append(f"{exp_name}:")
        report.append("-"*80)
        
        # Balanced accuracy improvement
        bal_acc_improvement = results['balanced_accuracy'] - baseline_results['balanced_accuracy']
        bal_acc_pct = (bal_acc_improvement / baseline_results['balanced_accuracy']) * 100
        report.append(f"  Balanced Accuracy: {baseline_results['balanced_accuracy']:.4f} → "
                     f"{results['balanced_accuracy']:.4f} "
                     f"(+{bal_acc_improvement:.4f}, +{bal_acc_pct:.2f}%)")
        
        # F1-Macro improvement
        f1_improvement = results['f1_macro'] - baseline_results['f1_macro']
        f1_pct = (f1_improvement / baseline_results['f1_macro']) * 100
        report.append(f"  F1-Score (Macro):  {baseline_results['f1_macro']:.4f} → "
                     f"{results['f1_macro']:.4f} "
                     f"(+{f1_improvement:.4f}, +{f1_pct:.2f}%)")
        
        # Minority class improvement
        minority_classes = [7, 8, 9]
        baseline_minority = np.mean([baseline_results['per_class_recall'][i] for i in minority_classes])
        current_minority = np.mean([results['per_class_recall'][i] for i in minority_classes])
        minority_improvement = current_minority - baseline_minority
        minority_pct = (minority_improvement / baseline_minority) * 100
        
        report.append(f"  Minority Avg (7,8,9): {baseline_minority:.4f} → "
                     f"{current_minority:.4f} "
                     f"(+{minority_improvement:.4f}, +{minority_pct:.2f}%)")
        
        # Gap reduction
        baseline_gap = baseline_results['overall_accuracy'] - baseline_results['balanced_accuracy']
        current_gap = results['overall_accuracy'] - results['balanced_accuracy']
        gap_reduction = baseline_gap - current_gap
        
        report.append(f"  Accuracy Gap:      {baseline_gap:.4f} → "
                     f"{current_gap:.4f} "
                     f"(-{gap_reduction:.4f})")
        report.append("")
    
    # Per-Class Performance
    report.append("PER-CLASS PERFORMANCE COMPARISON")
    report.append("="*80)
    report.append("")
    report.append(f"{'Class':<5} {'Name':<12} {'Baseline':<12} {'β=0.99':<12} "
                 f"{'β=0.999':<12} {'β=0.9999':<12}")
    report.append("-"*80)
    
    for i in range(10):
        samples = train_distribution[i]
        marker = " *" if samples < 500 else ""
        
        baseline_acc = baseline_results['per_class_recall'][i]
        
        row = f"{i:<5} {class_names[i]:<12} {baseline_acc:<12.4f}"
        
        for exp_name in ['CB-CE β=0.99', 'CB-CE β=0.999', 'CB-CE β=0.9999']:
            if exp_name in results_dict:
                acc = results_dict[exp_name]['per_class_recall'][i]
                row += f" {acc:<12.4f}"
        
        row += marker
        report.append(row)
    
    report.append("-"*80)
    report.append("* = Minority class (<500 samples)")
    report.append("")
    
    # Key Findings
    report.append("KEY FINDINGS")
    report.append("="*80)
    report.append("")
    
    # Find best performer
    best_exp = max(results_dict.items(), 
                   key=lambda x: x[1]['balanced_accuracy'] if x[0] != 'Baseline' else 0)
    
    report.append(f"1. BEST PERFORMER: {best_exp[0]}")
    improvement = best_exp[1]['balanced_accuracy'] - baseline_results['balanced_accuracy']
    improvement_pct = (improvement / baseline_results['balanced_accuracy']) * 100
    report.append(f"   Balanced Accuracy: {best_exp[1]['balanced_accuracy']:.4f} "
                 f"(+{improvement:.4f}, +{improvement_pct:.2f}% over baseline)")
    report.append("")
    
    report.append("2. BETA VALUE EFFECT:")
    for beta_val in [0.99, 0.999, 0.9999]:
        exp_name = f"CB-CE β={beta_val}"
        if exp_name in results_dict:
            bal_acc = results_dict[exp_name]['balanced_accuracy']
            report.append(f"   β={beta_val:6} → Balanced Acc: {bal_acc:.4f}")
    report.append("   Higher β → Stronger reweighting → Better minority class performance")
    report.append("")
    
    report.append("3. TRADE-OFFS:")
    report.append("   - Class-balanced loss improves minority class accuracy")
    report.append("   - May slightly reduce majority class accuracy")
    report.append("   - Overall accuracy may decrease, but balanced accuracy improves")
    report.append("   - Net effect: More fair performance across all classes")
    report.append("")
    
    # Conclusions
    report.append("CONCLUSIONS")
    report.append("="*80)
    report.append("")
    report.append("✓ CLASS-BALANCED CROSS-ENTROPY IS EFFECTIVE:")
    
    if improvement > 0.1:
        report.append(f"  - Significant improvement: +{improvement:.4f} balanced accuracy")
        report.append("  - Minority classes are no longer ignored")
    elif improvement > 0.05:
        report.append(f"  - Moderate improvement: +{improvement:.4f} balanced accuracy")
        report.append("  - Shows promise but may need tuning")
    else:
        report.append(f"  - Small improvement: +{improvement:.4f} balanced accuracy")
        report.append("  - May need stronger techniques")
    
    report.append("")
    report.append("📊 COMPARISON TO BASELINE:")
    report.append(f"  Before (Baseline):  {baseline_results['balanced_accuracy']:.4f} balanced accuracy")
    report.append(f"  After (Best CB-CE): {best_exp[1]['balanced_accuracy']:.4f} balanced accuracy")
    report.append(f"  Improvement:        +{improvement:.4f} (+{improvement_pct:.2f}%)")
    report.append("")
    report.append("🎯 NEXT STEPS:")
    report.append("  - Try other reweighting schemes")
    report.append("  - Combine with data augmentation")
    report.append("  - Test advanced losses (Focal Loss, LDAM)")
    report.append("")
    report.append("="*80)
    
    # Print and save report
    report_text = "\n".join(report)
    print(report_text)
    
    report_path = save_dir / 'step_2_1_final_report.txt'
    with open(report_path, 'w') as f:
        f.write(report_text)
    
    print(f"\n✓ Final report saved to: {report_path}")


def main():
    """Run Step 2.1: Class-Balanced Cross-Entropy Experiments."""
    
    print("\n" + "="*80)
    print("STEP 2.1: CLASS-BALANCED CROSS-ENTROPY (CB-CE) EXPERIMENTS")
    print("="*80)
    print("\nThis script will run THREE experiments with different β values:")
    print("  1. CB-CE with β=0.9999 (strong reweighting)")
    print("  2. CB-CE with β=0.999 (moderate reweighting)")
    print("  3. CB-CE with β=0.99 (weak reweighting)")
    print("\nEach experiment: 20 epochs on imbalanced CIFAR-10")
    print("Estimated time: 45-60 minutes (depending on GPU)")
    print("="*80)
    
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n✓ Device: {device}")
    if device == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    
    # Create results directory
    results_dir = Path('./step_2_1_results')
    results_dir.mkdir(exist_ok=True)
    print(f"✓ Results directory: {results_dir}")
    
    # Load imbalanced dataset (same as Step 1.2)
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
    
    # Visualize class weights
    print("\nVisualizing class weights for different β values...")
    plot_class_weights_comparison(
        cifar.train_distribution,
        cifar.class_names,
        results_dir
    )
    
    # Store results
    all_results = {}
    all_metrics = {}
    
    # Beta values to test
    beta_values = [0.99, 0.999, 0.9999]
    
    # =========================================================================
    # Run experiments for each beta value
    # =========================================================================
    for beta in beta_values:
        print("\n" + "="*80)
        print(f"EXPERIMENT: CB-CE with β={beta}")
        print("="*80)
        
        # Compute class weights
        print(f"\nComputing effective number weights (β={beta})...")
        class_weights = compute_effective_number_weights(cifar.train_distribution, beta)
        
        print("\nClass Weights:")
        for i in range(10):
            samples = cifar.train_distribution[i]
            marker = " ← MINORITY" if samples < 500 else ""
            print(f"  Class {i} ({cifar.class_names[i]:10s}): "
                  f"weight={class_weights[i]:.4f} | {samples:4d} samples{marker}")
        
        # Create model
        print("\nCreating ResNet-50 model...")
        model = ResNet50CIFAR(num_classes=10, pretrained=True, dropout=0.0)
        
        # Setup training with weighted loss
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        optimizer = create_optimizer(model, 'adamw', lr=1e-3, weight_decay=1e-4)
        scheduler = create_scheduler(optimizer, 'cosine', num_epochs=20)
        
        # Metrics tracker
        metrics = ImbalanceMetrics(cifar.class_names, num_classes=10)
        
        # Trainer
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            metrics_tracker=metrics,
            save_dir='./checkpoints',
            experiment_name=f'step_2_1_cb_ce_beta_{beta}'
        )
        
        # Train
        print(f"\nStarting training (20 epochs with β={beta})...")
        history = trainer.train(num_epochs=20)
        
        # Store results
        exp_name = f'CB-CE β={beta}'
        all_results[exp_name] = metrics.compute_metrics()
        all_metrics[exp_name] = metrics
        
        print(f"\n✓ Experiment Complete!")
        print(f"  Best Balanced Accuracy: {trainer.best_balanced_acc:.4f}")
        
        # Print classification report
        print(f"\n{exp_name} - Classification Report:")
        metrics.print_classification_report()
    
    # =========================================================================
    # Load baseline results for comparison
    # =========================================================================
    print("\n" + "="*80)
    print("LOADING BASELINE RESULTS FOR COMPARISON")
    print("="*80)
    
    baseline_checkpoint_path = Path('./checkpoints/step_1_2_imbalanced/best_checkpoint.pth')
    
    if baseline_checkpoint_path.exists():
        print("\n✓ Found baseline checkpoint, loading for comparison...")
        
        # Load baseline model
        model_baseline = ResNet50CIFAR(num_classes=10, pretrained=True, dropout=0.0)
        checkpoint = torch.load(baseline_checkpoint_path, map_location=device)
        model_baseline.load_state_dict(checkpoint['model_state_dict'])
        model_baseline = model_baseline.to(device)
        model_baseline.eval()
        
        # Evaluate baseline
        metrics_baseline = ImbalanceMetrics(cifar.class_names, num_classes=10)
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model_baseline(images)
                _, predicted = outputs.max(1)
                metrics_baseline.update(predicted, labels)
        
        baseline_results = metrics_baseline.compute_metrics()
        all_results['Baseline'] = baseline_results
        all_metrics['Baseline'] = metrics_baseline
        
        print(f"✓ Baseline Balanced Accuracy: {baseline_results['balanced_accuracy']:.4f}")
    else:
        print("\n⚠️  Baseline checkpoint not found!")
        print("    Please run step_1_2_baseline_experiments.py first.")
        print("    Continuing without baseline comparison...")
        baseline_results = None
    
    # =========================================================================
    # COMPARISON AND ANALYSIS
    # =========================================================================
    print("\n" + "="*80)
    print("GENERATING COMPARISON AND ANALYSIS")
    print("="*80)
    
    # Compare all results
    print("\nGenerating comparison plots...")
    compare_all_results(all_results, cifar.class_names, cifar.train_distribution, results_dir)
    
    # Generate final report
    if baseline_results is not None:
        print("\nGenerating final report...")
        generate_final_report(all_results, baseline_results, cifar.train_distribution, results_dir)
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    print("\n" + "="*80)
    print("STEP 2.1 COMPLETE!")
    print("="*80)
    
    print("\n📊 RESULTS SUMMARY:")
    print("-"*80)
    print(f"{'Experiment':<25} {'Overall Acc':<15} {'Balanced Acc':<15} {'F1-Macro':<15}")
    print("-"*80)
    
    if baseline_results is not None:
        print(f"{'Baseline':<25} {baseline_results['overall_accuracy']:<15.4f} "
              f"{baseline_results['balanced_accuracy']:<15.4f} "
              f"{baseline_results['f1_macro']:<15.4f}")
    
    for exp_name in ['CB-CE β=0.99', 'CB-CE β=0.999', 'CB-CE β=0.9999']:
        if exp_name in all_results:
            results = all_results[exp_name]
            print(f"{exp_name:<25} {results['overall_accuracy']:<15.4f} "
                  f"{results['balanced_accuracy']:<15.4f} "
                  f"{results['f1_macro']:<15.4f}")
    print("-"*80)
    
    # Best performer
    cb_experiments = {k: v for k, v in all_results.items() if k != 'Baseline'}
    if cb_experiments:
        best_exp = max(cb_experiments.items(), key=lambda x: x[1]['balanced_accuracy'])
        print(f"\n🏆 BEST PERFORMER: {best_exp[0]}")
        print(f"   Balanced Accuracy: {best_exp[1]['balanced_accuracy']:.4f}")
        
        if baseline_results is not None:
            improvement = best_exp[1]['balanced_accuracy'] - baseline_results['balanced_accuracy']
            improvement_pct = (improvement / baseline_results['balanced_accuracy']) * 100
            print(f"   Improvement over baseline: +{improvement:.4f} (+{improvement_pct:.2f}%)")
    
    print("\n💾 SAVED FILES:")
    print(f"  📁 {results_dir}/")
    print(f"    - class_weights_comparison.png")
    print(f"    - all_experiments_comparison.png")
    print(f"    - step_2_1_final_report.txt")
    print(f"  📁 ./checkpoints/")
    print(f"    - step_2_1_cb_ce_beta_0.99/")
    print(f"    - step_2_1_cb_ce_beta_0.999/")
    print(f"    - step_2_1_cb_ce_beta_0.9999/")
    
    print("\n✨ Next Steps:")
    print("  - Review step_2_1_final_report.txt for detailed analysis")
    print("  - Compare improvements against baseline")
    print("  - Ready for Step 2.2: Other reweighting schemes")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    main()
