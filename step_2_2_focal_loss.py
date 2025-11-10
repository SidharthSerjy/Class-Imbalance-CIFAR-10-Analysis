"""
Step 2.2: Focal Loss Experiments

This script runs four experiments with Focal Loss:
1. Focal Loss (γ=2.0) - Standard configuration
2. Focal Loss (γ=1.0) - Mild focusing
3. Focal Loss (γ=3.0) - Aggressive focusing
4. Focal Loss (γ=2.0) + CB weights - Combined approach

Compares against:
- Step 1.2 baseline (no special loss)
- Step 2.1 best CB-CE (loss reweighting only)

Focal Loss focuses training on hard examples by down-weighting easy examples.
This should help minority classes even without explicit class weighting.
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
from focal_loss import FocalLoss


def compute_effective_number_weights(class_distribution, beta):
    """
    Compute class weights using effective number method.
    
    Args:
        class_distribution (dict): Class index -> number of samples
        beta (float): Hyperparameter (typically 0.9999)
    
    Returns:
        torch.Tensor: Class weights [num_classes]
    """
    num_classes = len(class_distribution)
    counts = np.array([class_distribution[i] for i in range(num_classes)])
    
    effective_num = 1.0 - np.power(beta, counts)
    weights = (1.0 - beta) / effective_num
    weights = weights / weights.sum() * num_classes
    
    return torch.FloatTensor(weights)


def visualize_focal_effect(save_dir):
    """
    Visualize how focal loss down-weights easy examples.
    
    Args:
        save_dir (Path): Directory to save plot
    """
    # Create probability range
    p_t = np.linspace(0.01, 0.99, 100)
    
    # Standard CE loss: -log(p_t)
    ce_loss = -np.log(p_t)
    
    # Focal loss for different gamma values
    focal_gamma1 = -(1 - p_t)**1.0 * np.log(p_t)
    focal_gamma2 = -(1 - p_t)**2.0 * np.log(p_t)
    focal_gamma3 = -(1 - p_t)**3.0 * np.log(p_t)
    
    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss curves
    axes[0].plot(p_t, ce_loss, 'k-', linewidth=2, label='CE (γ=0)')
    axes[0].plot(p_t, focal_gamma1, 'b-', linewidth=2, label='Focal (γ=1)')
    axes[0].plot(p_t, focal_gamma2, 'g-', linewidth=2, label='Focal (γ=2)')
    axes[0].plot(p_t, focal_gamma3, 'r-', linewidth=2, label='Focal (γ=3)')
    axes[0].set_xlabel('Probability of True Class (p_t)')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Focal Loss vs Cross-Entropy')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[0].set_xlim([0, 1])
    
    # Relative weighting (normalized by CE)
    axes[1].plot(p_t, focal_gamma1/ce_loss, 'b-', linewidth=2, label='γ=1')
    axes[1].plot(p_t, focal_gamma2/ce_loss, 'g-', linewidth=2, label='γ=2')
    axes[1].plot(p_t, focal_gamma3/ce_loss, 'r-', linewidth=2, label='γ=3')
    axes[1].axhline(y=1.0, color='k', linestyle='--', alpha=0.5, label='CE baseline')
    axes[1].axvline(x=0.5, color='gray', linestyle=':', alpha=0.5)
    axes[1].set_xlabel('Probability of True Class (p_t)')
    axes[1].set_ylabel('Relative Loss Weight (vs CE)')
    axes[1].set_title('Down-weighting Effect of Focal Loss')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    axes[1].set_xlim([0, 1])
    axes[1].set_ylim([0, 1.2])
    
    # Add annotations
    axes[1].text(0.8, 0.15, 'Easy examples\n(high p_t)\n→ down-weighted', 
                ha='center', fontsize=9, bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    axes[1].text(0.2, 0.9, 'Hard examples\n(low p_t)\n→ emphasized', 
                ha='center', fontsize=9, bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(save_dir / 'focal_loss_effect.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ Focal loss effect visualization saved to: {save_dir / 'focal_loss_effect.png'}")
    plt.show()


def compare_all_results(results_dict, class_names, train_distribution, save_dir):
    """
    Compare all focal loss experiments.
    
    Args:
        results_dict (dict): Dictionary of experiment results
        class_names (list): Class names
        train_distribution (dict): Training distribution
        save_dir (Path): Directory to save plots
    """
    experiments = list(results_dict.keys())
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Color scheme
    colors = {
        'Baseline': 'red',
        'CB-CE β=0.9999': 'orange',
        'Focal γ=1.0': 'lightblue',
        'Focal γ=2.0': 'blue',
        'Focal γ=3.0': 'darkblue',
        'Focal γ=2.0 + CB': 'green'
    }
    
    exp_colors = [colors.get(exp, 'gray') for exp in experiments]
    
    # 1. Balanced Accuracy Comparison
    balanced_accs = [results_dict[exp]['balanced_accuracy'] for exp in experiments]
    
    axes[0, 0].bar(range(len(experiments)), balanced_accs, color=exp_colors, alpha=0.8)
    axes[0, 0].set_ylabel('Balanced Accuracy')
    axes[0, 0].set_title('Balanced Accuracy: All Methods')
    axes[0, 0].set_xticks(range(len(experiments)))
    axes[0, 0].set_xticklabels(experiments, rotation=25, ha='right', fontsize=8)
    axes[0, 0].set_ylim([0, 1])
    axes[0, 0].grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(balanced_accs):
        axes[0, 0].text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=8, fontweight='bold')
    
    # 2. Minority Class Performance (7, 8, 9)
    minority_classes = [7, 8, 9]
    minority_avg = []
    
    for exp in experiments:
        avg_acc = np.mean([results_dict[exp]['per_class_recall'][c] for c in minority_classes])
        minority_avg.append(avg_acc)
    
    axes[0, 1].bar(range(len(experiments)), minority_avg, color=exp_colors, alpha=0.8)
    axes[0, 1].set_ylabel('Average Accuracy')
    axes[0, 1].set_title('Minority Class Performance (Avg of Classes 7, 8, 9)')
    axes[0, 1].set_xticks(range(len(experiments)))
    axes[0, 1].set_xticklabels(experiments, rotation=25, ha='right', fontsize=8)
    axes[0, 1].set_ylim([0, 1])
    axes[0, 1].grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(minority_avg):
        axes[0, 1].text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=8, fontweight='bold')
    
    # 3. Gamma Value Effect (Focal only)
    focal_experiments = [exp for exp in experiments if 'Focal' in exp and 'CB' not in exp]
    
    if focal_experiments:
        gammas = []
        focal_bal_accs = []
        focal_minority_avgs = []
        
        for exp in focal_experiments:
            # Extract gamma value
            if 'γ=1.0' in exp:
                gamma = 1.0
            elif 'γ=2.0' in exp:
                gamma = 2.0
            elif 'γ=3.0' in exp:
                gamma = 3.0
            else:
                continue
            
            gammas.append(gamma)
            focal_bal_accs.append(results_dict[exp]['balanced_accuracy'])
            focal_minority_avgs.append(np.mean([results_dict[exp]['per_class_recall'][c] 
                                                for c in minority_classes]))
        
        # Sort by gamma
        sorted_indices = np.argsort(gammas)
        gammas = [gammas[i] for i in sorted_indices]
        focal_bal_accs = [focal_bal_accs[i] for i in sorted_indices]
        focal_minority_avgs = [focal_minority_avgs[i] for i in sorted_indices]
        
        axes[1, 0].plot(gammas, focal_bal_accs, 'o-', linewidth=2, markersize=10, 
                       label='Balanced Accuracy', color='blue')
        axes[1, 0].plot(gammas, focal_minority_avgs, 's-', linewidth=2, markersize=10, 
                       label='Minority Avg', color='red')
        axes[1, 0].set_xlabel('Gamma (γ)')
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].set_title('Effect of Gamma Parameter (Focal Loss Only)')
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.3)
        axes[1, 0].set_ylim([0, 1])
        axes[1, 0].set_xticks(gammas)
    
    # 4. Method Comparison: Focal vs CB vs Combined
    method_groups = {
        'Baseline': ['Baseline'],
        'CB Only': ['CB-CE β=0.9999'],
        'Focal Only\n(γ=2.0)': ['Focal γ=2.0'],
        'Focal + CB': ['Focal γ=2.0 + CB']
    }
    
    group_names = []
    group_bal_accs = []
    group_colors = []
    
    for group_name, exp_list in method_groups.items():
        for exp in exp_list:
            if exp in results_dict:
                group_names.append(group_name)
                group_bal_accs.append(results_dict[exp]['balanced_accuracy'])
                group_colors.append(colors.get(exp, 'gray'))
                break
    
    axes[1, 1].bar(range(len(group_names)), group_bal_accs, color=group_colors, alpha=0.8)
    axes[1, 1].set_ylabel('Balanced Accuracy')
    axes[1, 1].set_title('Method Comparison: CB vs Focal vs Combined')
    axes[1, 1].set_xticks(range(len(group_names)))
    axes[1, 1].set_xticklabels(group_names, fontsize=9)
    axes[1, 1].set_ylim([0, 1])
    axes[1, 1].grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(group_bal_accs):
        axes[1, 1].text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_dir / 'focal_loss_comparison.png', dpi=150, bbox_inches='tight')
    print(f"✓ Focal loss comparison plot saved to: {save_dir / 'focal_loss_comparison.png'}")
    plt.show()


def generate_final_report(results_dict, baseline_results, cb_results, train_distribution, save_dir):
    """
    Generate comprehensive final report.
    
    Args:
        results_dict (dict): All focal loss experiment results
        baseline_results (dict): Baseline results
        cb_results (dict): Best CB-CE results (for comparison)
        train_distribution (dict): Training distribution
        save_dir (Path): Directory to save report
    """
    report = []
    report.append("="*80)
    report.append("STEP 2.2: FOCAL LOSS EXPERIMENTS - FINAL REPORT")
    report.append("="*80)
    report.append("")
    
    # Method Description
    report.append("METHOD: FOCAL LOSS")
    report.append("-"*80)
    report.append("Formula: FL(p_t) = -(1 - p_t)^γ * log(p_t)")
    report.append("where p_t = probability of correct class")
    report.append("")
    report.append("Effect:")
    report.append("  - γ = 0: Standard cross-entropy")
    report.append("  - γ > 0: Down-weights easy examples, focuses on hard examples")
    report.append("  - Higher γ: More aggressive focusing")
    report.append("")
    report.append("Key Insight:")
    report.append("  Minority classes are often 'hard' examples (low confidence)")
    report.append("  Focal loss should help minority classes even without explicit weighting")
    report.append("")
    
    # Results Summary Table
    report.append("RESULTS SUMMARY")
    report.append("="*80)
    report.append("")
    report.append(f"{'Experiment':<30} {'Overall':<12} {'Balanced':<12} {'F1-Macro':<12} {'Gap':<10}")
    report.append("-"*80)
    
    # Baseline
    if baseline_results:
        gap = baseline_results['overall_accuracy'] - baseline_results['balanced_accuracy']
        report.append(f"{'Baseline (No Special Loss)':<30} "
                     f"{baseline_results['overall_accuracy']:<12.4f} "
                     f"{baseline_results['balanced_accuracy']:<12.4f} "
                     f"{baseline_results['f1_macro']:<12.4f} "
                     f"{gap:<10.4f}")
    
    # CB-CE (for reference)
    if cb_results:
        gap = cb_results['overall_accuracy'] - cb_results['balanced_accuracy']
        report.append(f"{'CB-CE β=0.9999 (Step 2.1)':<30} "
                     f"{cb_results['overall_accuracy']:<12.4f} "
                     f"{cb_results['balanced_accuracy']:<12.4f} "
                     f"{cb_results['f1_macro']:<12.4f} "
                     f"{gap:<10.4f}")
    
    # Focal experiments
    for exp_name in ['Focal γ=1.0', 'Focal γ=2.0', 'Focal γ=3.0', 'Focal γ=2.0 + CB']:
        if exp_name in results_dict:
            results = results_dict[exp_name]
            gap = results['overall_accuracy'] - results['balanced_accuracy']
            report.append(f"{exp_name:<30} "
                         f"{results['overall_accuracy']:<12.4f} "
                         f"{results['balanced_accuracy']:<12.4f} "
                         f"{results['f1_macro']:<12.4f} "
                         f"{gap:<10.4f}")
    
    report.append("-"*80)
    report.append("")
    
    # Improvements Analysis
    report.append("IMPROVEMENTS OVER BASELINE")
    report.append("="*80)
    report.append("")
    
    minority_classes = [7, 8, 9]
    
    for exp_name in ['Focal γ=1.0', 'Focal γ=2.0', 'Focal γ=3.0', 'Focal γ=2.0 + CB']:
        if exp_name not in results_dict or not baseline_results:
            continue
        
        results = results_dict[exp_name]
        
        report.append(f"{exp_name}:")
        report.append("-"*80)
        
        # Balanced accuracy
        bal_acc_improvement = results['balanced_accuracy'] - baseline_results['balanced_accuracy']
        bal_acc_pct = (bal_acc_improvement / baseline_results['balanced_accuracy']) * 100
        report.append(f"  Balanced Accuracy: {baseline_results['balanced_accuracy']:.4f} → "
                     f"{results['balanced_accuracy']:.4f} "
                     f"(+{bal_acc_improvement:.4f}, +{bal_acc_pct:.2f}%)")
        
        # Minority classes
        baseline_minority = np.mean([baseline_results['per_class_recall'][i] for i in minority_classes])
        current_minority = np.mean([results['per_class_recall'][i] for i in minority_classes])
        minority_improvement = current_minority - baseline_minority
        minority_pct = (minority_improvement / baseline_minority) * 100 if baseline_minority > 0 else 0
        
        report.append(f"  Minority Avg (7,8,9): {baseline_minority:.4f} → "
                     f"{current_minority:.4f} "
                     f"(+{minority_improvement:.4f}, +{minority_pct:.2f}%)")
        report.append("")
    
    # Comparison to CB-CE
    if cb_results:
        report.append("COMPARISON: FOCAL vs CB-CE")
        report.append("="*80)
        report.append("")
        
        focal_std = results_dict.get('Focal γ=2.0')
        focal_cb = results_dict.get('Focal γ=2.0 + CB')
        
        if focal_std and cb_results:
            report.append("Focal γ=2.0 (no CB weights) vs CB-CE β=0.9999:")
            diff = focal_std['balanced_accuracy'] - cb_results['balanced_accuracy']
            report.append(f"  Balanced Accuracy: {focal_std['balanced_accuracy']:.4f} vs "
                         f"{cb_results['balanced_accuracy']:.4f} "
                         f"({'better' if diff > 0 else 'worse'} by {abs(diff):.4f})")
            report.append("")
        
        if focal_cb and cb_results:
            report.append("Focal γ=2.0 + CB vs CB-CE β=0.9999:")
            diff = focal_cb['balanced_accuracy'] - cb_results['balanced_accuracy']
            report.append(f"  Balanced Accuracy: {focal_cb['balanced_accuracy']:.4f} vs "
                         f"{cb_results['balanced_accuracy']:.4f} "
                         f"({'better' if diff > 0 else 'worse'} by {abs(diff):.4f})")
            report.append("")
    
    # Gamma Analysis
    report.append("GAMMA PARAMETER ANALYSIS")
    report.append("="*80)
    report.append("")
    
    focal_only = {k: v for k, v in results_dict.items() if 'Focal' in k and 'CB' not in k}
    if focal_only:
        report.append("Effect of γ on Performance (Focal Loss only, no CB weights):")
        report.append("")
        
        for gamma_val in [1.0, 2.0, 3.0]:
            exp_name = f'Focal γ={gamma_val}'
            if exp_name in focal_only:
                results = focal_only[exp_name]
                minority_avg = np.mean([results['per_class_recall'][i] for i in minority_classes])
                report.append(f"  γ = {gamma_val}: Balanced Acc = {results['balanced_accuracy']:.4f}, "
                             f"Minority Avg = {minority_avg:.4f}")
        
        report.append("")
        report.append("Observation:")
        
        # Find best gamma
        best_focal = max(focal_only.items(), key=lambda x: x[1]['balanced_accuracy'])
        gamma_str = best_focal[0].split('γ=')[1]
        report.append(f"  - Best γ for this dataset: {gamma_str}")
        report.append(f"  - Higher γ may help with severe imbalance")
        report.append(f"  - Too high γ can be unstable or overfit to hard examples")
        report.append("")
    
    # Key Findings
    report.append("KEY FINDINGS")
    report.append("="*80)
    report.append("")
    
    # Find best overall
    best_exp = max(results_dict.items(), key=lambda x: x[1]['balanced_accuracy'])
    
    report.append(f"1. BEST PERFORMER: {best_exp[0]}")
    report.append(f"   Balanced Accuracy: {best_exp[1]['balanced_accuracy']:.4f}")
    
    if baseline_results:
        improvement = best_exp[1]['balanced_accuracy'] - baseline_results['balanced_accuracy']
        improvement_pct = (improvement / baseline_results['balanced_accuracy']) * 100
        report.append(f"   Improvement over baseline: +{improvement:.4f} (+{improvement_pct:.2f}%)")
    report.append("")
    
    # Focal alone analysis
    focal_std = results_dict.get('Focal γ=2.0')
    if focal_std and baseline_results:
        improvement = focal_std['balanced_accuracy'] - baseline_results['balanced_accuracy']
        report.append("2. FOCAL LOSS ALONE (γ=2.0, no CB weights):")
        
        if improvement > 0.05:
            report.append(f"   ✓ Effective without explicit class weighting!")
            report.append(f"   ✓ Improvement: +{improvement:.4f}")
            report.append(f"   ✓ Confirms: Minority classes ARE hard examples")
        else:
            report.append(f"   ⚠️  Limited improvement without CB weights (+{improvement:.4f})")
            report.append(f"   → Focal loss alone may not be enough for severe imbalance")
        report.append("")
    
    # Synergy analysis
    focal_cb = results_dict.get('Focal γ=2.0 + CB')
    if focal_cb and focal_std and cb_results:
        report.append("3. SYNERGY: FOCAL + CB WEIGHTING:")
        
        # Compare combined to individual methods
        focal_only_bal = focal_std['balanced_accuracy']
        cb_only_bal = cb_results['balanced_accuracy']
        combined_bal = focal_cb['balanced_accuracy']
        
        synergy_over_focal = combined_bal - focal_only_bal
        synergy_over_cb = combined_bal - cb_only_bal
        
        report.append(f"   Focal only:     {focal_only_bal:.4f}")
        report.append(f"   CB only:        {cb_only_bal:.4f}")
        report.append(f"   Focal + CB:     {combined_bal:.4f}")
        report.append("")
        report.append(f"   Improvement over Focal alone: +{synergy_over_focal:.4f}")
        report.append(f"   Improvement over CB alone:    +{synergy_over_cb:.4f}")
        report.append("")
        
        if synergy_over_focal > 0.02 and synergy_over_cb > 0.02:
            report.append("   ✓ POSITIVE SYNERGY: Combined is better than either alone!")
        elif synergy_over_focal < -0.02 or synergy_over_cb < -0.02:
            report.append("   ⚠️  NEGATIVE SYNERGY: Combined is worse than best individual method")
        else:
            report.append("   → NEUTRAL: Combined is similar to best individual method")
        report.append("")
    
    # Conclusions
    report.append("CONCLUSIONS")
    report.append("="*80)
    report.append("")
    
    report.append("📊 FOCAL LOSS EFFECTIVENESS:")
    
    if focal_std and baseline_results:
        improvement = focal_std['balanced_accuracy'] - baseline_results['balanced_accuracy']
        if improvement > 0.1:
            report.append("  ✓ Focal loss alone is HIGHLY EFFECTIVE for imbalanced data")
        elif improvement > 0.05:
            report.append("  ✓ Focal loss alone shows MODERATE improvement")
        else:
            report.append("  ⚠️  Focal loss alone shows LIMITED improvement")
        
        report.append(f"  → Without CB weights: +{improvement:.4f} balanced accuracy")
    
    report.append("")
    
    if focal_cb and cb_results:
        report.append("🔄 FOCAL + CB COMBINATION:")
        combined_vs_cb = focal_cb['balanced_accuracy'] - cb_results['balanced_accuracy']
        
        if combined_vs_cb > 0.02:
            report.append("  ✓ Combining Focal + CB gives ADDITIONAL improvement")
            report.append("  → RECOMMENDATION: Use both together")
        elif combined_vs_cb > -0.02:
            report.append("  → Combining Focal + CB gives similar results to CB alone")
            report.append("  → RECOMMENDATION: Either method works, CB simpler")
        else:
            report.append("  ⚠️  Combining Focal + CB is worse than CB alone")
            report.append("  → RECOMMENDATION: Use CB-CE, skip Focal")
    
    report.append("")
    report.append("🎯 RECOMMENDATIONS:")
    report.append(f"  1. Best method overall: {best_exp[0]}")
    report.append(f"  2. Optimal gamma: {gamma_str if 'gamma_str' in locals() else '2.0'} (for this imbalance level)")
    
    if focal_cb and cb_results:
        if focal_cb['balanced_accuracy'] > cb_results['balanced_accuracy']:
            report.append("  3. Use Focal + CB combination for maximum performance")
        else:
            report.append("  3. CB-CE alone is sufficient, Focal adds complexity without gain")
    
    report.append("")
    report.append("="*80)
    
    # Print and save
    report_text = "\n".join(report)
    print(report_text)
    
    report_path = save_dir / 'step_2_2_final_report.txt'
    with open(report_path, 'w') as f:
        f.write(report_text)
    
    print(f"\n✓ Final report saved to: {report_path}")


def main():
    """Run Step 2.2: Focal Loss Experiments."""
    
    print("\n" + "="*80)
    print("STEP 2.2: FOCAL LOSS EXPERIMENTS")
    print("="*80)
    print("\nThis script will run FOUR experiments:")
    print("  1. Focal Loss (γ=2.0) - Standard")
    print("  2. Focal Loss (γ=1.0) - Mild focusing")
    print("  3. Focal Loss (γ=3.0) - Aggressive focusing")
    print("  4. Focal Loss (γ=2.0) + CB weights - Combined")
    print("\nEach experiment: 20 epochs on imbalanced CIFAR-10")
    print("Estimated time: 60-80 minutes (depending on GPU)")
    print("="*80)
    
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n✓ Device: {device}")
    if device == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    
    # Create results directory
    results_dir = Path('./step_2_2_results')
    results_dir.mkdir(exist_ok=True)
    print(f"✓ Results directory: {results_dir}")
    
    # Visualize focal loss effect
    print("\nVisualizing focal loss effect...")
    visualize_focal_effect(results_dir)
    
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
    
    # Store results
    all_results = {}
    all_metrics = {}
    
    # Experiment configurations
    experiments = [
        {'name': 'Focal γ=1.0', 'gamma': 1.0, 'use_cb': False},
        {'name': 'Focal γ=2.0', 'gamma': 2.0, 'use_cb': False},
        {'name': 'Focal γ=3.0', 'gamma': 3.0, 'use_cb': False},
        {'name': 'Focal γ=2.0 + CB', 'gamma': 2.0, 'use_cb': True},
    ]
    
    # Run experiments
    for exp_config in experiments:
        exp_name = exp_config['name']
        gamma = exp_config['gamma']
        use_cb = exp_config['use_cb']
        
        print("\n" + "="*80)
        print(f"EXPERIMENT: {exp_name}")
        print("="*80)
        
        # Setup class weights if using CB
        class_weights = None
        if use_cb:
            print(f"\nComputing CB weights (β=0.9999)...")
            class_weights = compute_effective_number_weights(cifar.train_distribution, beta=0.9999)
            print("Class weights:")
            for i in range(10):
                print(f"  Class {i}: {class_weights[i]:.4f}")
        
        # Create model
        print("\nCreating ResNet-50 model...")
        model = ResNet50CIFAR(num_classes=10, pretrained=True, dropout=0.0)
        
        # Setup focal loss
        print(f"\nSetting up Focal Loss (γ={gamma}, CB weights={'Yes' if use_cb else 'No'})...")
        criterion = FocalLoss(gamma=gamma, alpha=class_weights)
        
        # Optimizer and scheduler
        optimizer = create_optimizer(model, 'adamw', lr=1e-3, weight_decay=1e-4)
        scheduler = create_scheduler(optimizer, 'cosine', num_epochs=20)
        
        # Metrics tracker
        metrics = ImbalanceMetrics(cifar.class_names, num_classes=10)
        
        # Trainer
        exp_name_safe = exp_name.replace(' ', '_').replace('γ', 'gamma').replace('=', '').replace('+', 'plus')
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
            experiment_name=f'step_2_2_{exp_name_safe}'
        )
        
        # Train
        print(f"\nStarting training (20 epochs)...")
        history = trainer.train(num_epochs=20)
        
        # Store results
        all_results[exp_name] = metrics.compute_metrics()
        all_metrics[exp_name] = metrics
        
        print(f"\n✓ Experiment Complete!")
        print(f"  Best Balanced Accuracy: {trainer.best_balanced_acc:.4f}")
        
        # Print classification report
        print(f"\n{exp_name} - Classification Report:")
        metrics.print_classification_report()
    
    # Load baseline and CB results for comparison
    print("\n" + "="*80)
    print("LOADING PREVIOUS RESULTS FOR COMPARISON")
    print("="*80)
    
    baseline_results = None
    cb_results = None
    
    # Load baseline
    baseline_path = Path('./checkpoints/step_1_2_imbalanced/best_checkpoint.pth')
    if baseline_path.exists():
        print("\n✓ Loading baseline results...")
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
        print(f"  Baseline Balanced Accuracy: {baseline_results['balanced_accuracy']:.4f}")
    
    # Load CB-CE results
    cb_path = Path('./checkpoints/step_2_1_cb_ce_beta_0.9999/best_checkpoint.pth')
    if cb_path.exists():
        print("\n✓ Loading CB-CE β=0.9999 results...")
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
        print(f"  CB-CE Balanced Accuracy: {cb_results['balanced_accuracy']:.4f}")
    
    # Generate comparison plots
    print("\n" + "="*80)
    print("GENERATING COMPARISON AND ANALYSIS")
    print("="*80)
    
    # Add baseline and CB to results for plotting
    if baseline_results:
        all_results['Baseline'] = baseline_results
    if cb_results:
        all_results['CB-CE β=0.9999'] = cb_results
    
    print("\nGenerating comparison plots...")
    compare_all_results(all_results, cifar.class_names, cifar.train_distribution, results_dir)
    
    # Generate final report
    print("\nGenerating final report...")
    generate_final_report(all_results, baseline_results, cb_results, cifar.train_distribution, results_dir)
    
    # Summary
    print("\n" + "="*80)
    print("STEP 2.2 COMPLETE!")
    print("="*80)
    
    print("\n📊 RESULTS SUMMARY:")
    print("-"*80)
    print(f"{'Experiment':<30} {'Overall':<12} {'Balanced':<12} {'F1-Macro':<12}")
    print("-"*80)
    
    for exp_name in ['Baseline', 'CB-CE β=0.9999', 'Focal γ=1.0', 'Focal γ=2.0', 
                     'Focal γ=3.0', 'Focal γ=2.0 + CB']:
        if exp_name in all_results:
            results = all_results[exp_name]
            print(f"{exp_name:<30} {results['overall_accuracy']:<12.4f} "
                  f"{results['balanced_accuracy']:<12.4f} "
                  f"{results['f1_macro']:<12.4f}")
    print("-"*80)
    
    # Best performer
    focal_experiments = {k: v for k, v in all_results.items() 
                         if k not in ['Baseline', 'CB-CE β=0.9999']}
    if focal_experiments:
        best_exp = max(focal_experiments.items(), key=lambda x: x[1]['balanced_accuracy'])
        print(f"\n🏆 BEST FOCAL METHOD: {best_exp[0]}")
        print(f"   Balanced Accuracy: {best_exp[1]['balanced_accuracy']:.4f}")
        
        if baseline_results:
            improvement = best_exp[1]['balanced_accuracy'] - baseline_results['balanced_accuracy']
            improvement_pct = (improvement / baseline_results['balanced_accuracy']) * 100
            print(f"   Improvement over baseline: +{improvement:.4f} (+{improvement_pct:.2f}%)")
    
    print("\n💾 SAVED FILES:")
    print(f"  📁 {results_dir}/")
    print(f"    - focal_loss_effect.png")
    print(f"    - focal_loss_comparison.png")
    print(f"    - step_2_2_final_report.txt")
    
    print("\n✨ Next Steps:")
    print("  - Review step_2_2_final_report.txt for detailed analysis")
    print("  - Compare Focal vs CB-CE vs Combined approach")
    print("  - Ready for Step 2.3: LDAM or other advanced losses")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    main()
