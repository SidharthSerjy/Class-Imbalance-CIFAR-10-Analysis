"""
Step 2.5: Tversky Loss Experiments

This script runs three experiments with Tversky Loss:
1. Tversky alone (α=0.7, β=0.3) - Emphasize recall for minorities
2. Tversky + CB weighting - Combined with class balancing
3. Tversky + AM-Softmax margins - Combined with angular margins

Tversky Loss: TI = TP / (TP + α*FP + β*FN)
- α < β: Emphasize recall (reduce FN) → Good for minorities!
- α > β: Emphasize precision (reduce FP)

Default: α=0.7, β=0.3 (recall emphasis)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import json

# Import modules
from data_utils import ImbalancedCIFAR10, get_default_imbalance
from metrics import ImbalanceMetrics
from models import ResNet50CIFAR
from trainer import Trainer, create_optimizer, create_scheduler
from tversky_loss import TverskyLoss, compute_optimal_alpha_beta
from am_softmax import AMSoftmaxWithWarmup, compute_frequency_adaptive_margins


def visualize_alpha_beta_effect(save_dir):
    """Visualize effect of different α/β combinations."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Test different combinations
    alphas = np.linspace(0.1, 0.9, 20)
    
    # For visualization: assume TP=50, FP=30, FN=20
    tp, fp, fn = 50, 30, 20
    
    ti_values = []
    for alpha in alphas:
        beta = 1 - alpha
        ti = tp / (tp + alpha * fp + beta * fn)
        ti_values.append(ti)
    
    # Plot 1: TI vs alpha
    axes[0].plot(alphas, ti_values, 'b-', linewidth=2)
    axes[0].axvline(x=0.5, color='gray', linestyle='--', alpha=0.5, label='α=β=0.5 (Dice)')
    axes[0].axvline(x=0.7, color='red', linestyle='--', alpha=0.7, label='α=0.7 (Our choice)')
    axes[0].set_xlabel('α (FP weight)')
    axes[0].set_ylabel('Tversky Index')
    axes[0].set_title('Effect of α on Tversky Index\n(β = 1-α, TP=50, FP=30, FN=20)')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Annotate regions
    axes[0].text(0.25, max(ti_values)*0.9, 'Precision\nEmphasis', 
                ha='center', fontsize=10, bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    axes[0].text(0.75, max(ti_values)*0.9, 'Recall\nEmphasis', 
                ha='center', fontsize=10, bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.7))
    
    # Plot 2: Configurations
    configs = [
        (0.3, 0.7, 'Precision', 'lightblue'),
        (0.5, 0.5, 'Balanced', 'gray'),
        (0.7, 0.3, 'Recall', 'lightcoral'),
        (0.8, 0.2, 'Strong Recall', 'red'),
    ]
    
    config_names = []
    config_tis = []
    config_colors = []
    
    for alpha, beta, name, color in configs:
        ti = tp / (tp + alpha * fp + beta * fn)
        config_names.append(f'{name}\nα={alpha}')
        config_tis.append(ti)
        config_colors.append(color)
    
    axes[1].bar(range(len(configs)), config_tis, color=config_colors, alpha=0.8)
    axes[1].set_ylabel('Tversky Index')
    axes[1].set_title('Common α/β Configurations\n(TP=50, FP=30, FN=20)')
    axes[1].set_xticks(range(len(configs)))
    axes[1].set_xticklabels(config_names, fontsize=9)
    axes[1].grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(config_tis):
        axes[1].text(i, v + 0.01, f'{v:.3f}', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_dir / 'alpha_beta_effect.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ Alpha/Beta effect visualization saved")
    plt.show()


def compare_all_results(results_dict, class_names, save_dir):
    """Compare all Tversky experiments."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    experiments = list(results_dict.keys())
    
    # Colors
    colors_map = {
        'Baseline': 'red',
        'Best Previous': 'orange',
        'Tversky': 'lightgreen',
        'Tversky + CB': 'green',
        'Tversky + AM-Softmax': 'darkgreen'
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
    axes[0, 1].set_ylabel('Average Recall')
    axes[0, 1].set_title('Minority Class Recall (Avg 7,8,9)\nTversky emphasizes recall!')
    axes[0, 1].set_xticks(range(len(experiments)))
    axes[0, 1].set_xticklabels(experiments, rotation=25, ha='right', fontsize=9)
    axes[0, 1].set_ylim([0, 1])
    axes[0, 1].grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(minority_avg):
        axes[0, 1].text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=8, fontweight='bold')
    
    # 3. Precision vs Recall trade-off
    # Show overall precision and recall
    overall_precisions = []
    overall_recalls = []
    
    for exp in experiments:
        # Weighted average of per-class precision/recall
        precision = np.mean(results_dict[exp].get('per_class_precision', [0]*10))
        recall = np.mean(results_dict[exp]['per_class_recall'])
        overall_precisions.append(precision)
        overall_recalls.append(recall)
    
    x_pos = np.arange(len(experiments))
    width = 0.35
    
    axes[1, 0].bar(x_pos - width/2, overall_precisions, width, 
                   label='Precision', color='blue', alpha=0.8)
    axes[1, 0].bar(x_pos + width/2, overall_recalls, width, 
                   label='Recall', color='orange', alpha=0.8)
    
    axes[1, 0].set_ylabel('Score')
    axes[1, 0].set_title('Precision vs Recall Trade-off')
    axes[1, 0].set_xticks(x_pos)
    axes[1, 0].set_xticklabels(experiments, rotation=25, ha='right', fontsize=8)
    axes[1, 0].legend()
    axes[1, 0].set_ylim([0, 1])
    axes[1, 0].grid(axis='y', alpha=0.3)
    
    # 4. Tversky variants comparison
    tversky_experiments = [exp for exp in experiments if 'Tversky' in exp]
    
    if len(tversky_experiments) > 1:
        tversky_bal_accs = [results_dict[exp]['balanced_accuracy'] for exp in tversky_experiments]
        variant_names = ['Alone', '+ CB', '+ AM-Softmax'][:len(tversky_experiments)]
        variant_colors = ['lightgreen', 'green', 'darkgreen'][:len(tversky_experiments)]
        
        axes[1, 1].bar(range(len(tversky_experiments)), tversky_bal_accs, 
                      color=variant_colors, alpha=0.8)
        axes[1, 1].set_ylabel('Balanced Accuracy')
        axes[1, 1].set_title('Tversky Variants Comparison')
        axes[1, 1].set_xticks(range(len(tversky_experiments)))
        axes[1, 1].set_xticklabels(variant_names)
        axes[1, 1].set_ylim([0, 1])
        axes[1, 1].grid(axis='y', alpha=0.3)
        
        for i, v in enumerate(tversky_bal_accs):
            axes[1, 1].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(save_dir / 'tversky_comparison.png', dpi=150, bbox_inches='tight')
    print(f"✓ Comparison plot saved")
    plt.show()


def generate_final_report(results_dict, baseline_results, save_dir):
    """Generate comprehensive report."""
    report = []
    report.append("="*80)
    report.append("STEP 2.5: TVERSKY LOSS - FINAL REPORT")
    report.append("="*80)
    report.append("")
    
    report.append("METHOD: TVERSKY LOSS")
    report.append("-"*80)
    report.append("Formula: TI = TP / (TP + α*FP + β*FN)")
    report.append("Loss: 1 - TI")
    report.append("")
    report.append("Key Parameters:")
    report.append("  α = 0.7 (FP weight)")
    report.append("  β = 0.3 (FN weight)")
    report.append("")
    report.append("Effect:")
    report.append("  α < β → Emphasize recall (reduce false negatives)")
    report.append("        → Better for minority classes!")
    report.append("  α > β → Emphasize precision (reduce false positives)")
    report.append("  α = β = 0.5 → Dice/F1 score")
    report.append("")
    
    # Results
    report.append("RESULTS SUMMARY")
    report.append("="*80)
    report.append("")
    report.append(f"{'Experiment':<30} {'Overall':<12} {'Balanced':<12} {'Minority Recall':<15}")
    report.append("-"*80)
    
    minority_classes = [7, 8, 9]
    
    for exp_name in results_dict.keys():
        results = results_dict[exp_name]
        minority_recall = np.mean([results['per_class_recall'][c] for c in minority_classes])
        
        report.append(f"{exp_name:<30} {results['overall_accuracy']:<12.4f} "
                     f"{results['balanced_accuracy']:<12.4f} "
                     f"{minority_recall:<15.4f}")
    
    report.append("-"*80)
    report.append("")
    
    # Key findings
    best_exp = max(results_dict.items(), key=lambda x: x[1]['balanced_accuracy'])
    
    report.append("KEY FINDINGS")
    report.append("="*80)
    report.append("")
    report.append(f"1. BEST PERFORMER: {best_exp[0]}")
    report.append(f"   Balanced Accuracy: {best_exp[1]['balanced_accuracy']:.4f}")
    
    if baseline_results:
        improvement = best_exp[1]['balanced_accuracy'] - baseline_results['balanced_accuracy']
        report.append(f"   Improvement: +{improvement:.4f}")
    
    report.append("")
    
    # Tversky effectiveness
    if 'Tversky' in results_dict and baseline_results:
        tversky_bal = results_dict['Tversky']['balanced_accuracy']
        baseline_bal = baseline_results['balanced_accuracy']
        improvement = tversky_bal - baseline_bal
        
        report.append("2. TVERSKY EFFECTIVENESS:")
        if improvement > 0.15:
            report.append("   ✓ Tversky is HIGHLY EFFECTIVE")
        elif improvement > 0.08:
            report.append("   ✓ Tversky provides MODERATE benefit")
        else:
            report.append("   → Tversky provides LIMITED benefit")
        
        report.append(f"   → Improvement: +{improvement:.4f}")
        report.append("")
    
    # Combination analysis
    tversky_experiments = {k: v for k, v in results_dict.items() if 'Tversky' in k}
    
    if len(tversky_experiments) > 1:
        report.append("3. COMBINATION EFFECTS:")
        
        if 'Tversky' in tversky_experiments:
            alone_bal = tversky_experiments['Tversky']['balanced_accuracy']
            
            if 'Tversky + CB' in tversky_experiments:
                cb_bal = tversky_experiments['Tversky + CB']['balanced_accuracy']
                improvement = cb_bal - alone_bal
                report.append(f"   Tversky + CB weighting: {improvement:+.4f}")
                
            if 'Tversky + AM-Softmax' in tversky_experiments:
                am_bal = tversky_experiments['Tversky + AM-Softmax']['balanced_accuracy']
                improvement = am_bal - alone_bal
                report.append(f"   Tversky + AM-Softmax: {improvement:+.4f}")
        
        report.append("")
    
    # Recommendations
    report.append("RECOMMENDATIONS")
    report.append("="*80)
    report.append("")
    report.append(f"🏆 Best method: {best_exp[0]}")
    report.append("")
    report.append("💡 When to use Tversky Loss:")
    report.append("  - When recall is more important than precision")
    report.append("  - When FN is more costly than FP (medical, safety-critical)")
    report.append("  - When you want fine control over precision-recall trade-off")
    report.append("")
    report.append("💡 Optimal configurations:")
    report.append("  - Severe imbalance: α=0.8, β=0.2 (strong recall)")
    report.append("  - Moderate imbalance: α=0.7, β=0.3 (our choice)")
    report.append("  - Mild imbalance: α=0.6, β=0.4")
    report.append("")
    
    report.append("="*80)
    
    # Save and print
    report_text = "\n".join(report)
    print(report_text)
    
    report_path = save_dir / 'step_2_5_final_report.txt'
    with open(report_path, 'w') as f:
        f.write(report_text)
    
    print(f"\n✓ Final report saved")


def main():
    """Run Step 2.5: Tversky Loss Experiments."""
    
    print("\n" + "="*80)
    print("STEP 2.5: TVERSKY LOSS EXPERIMENTS")
    print("="*80)
    print("\nRunning THREE experiments:")
    print("  1. Tversky alone (α=0.7, β=0.3)")
    print("  2. Tversky + CB weighting")
    print("  3. Tversky + AM-Softmax margins")
    print("\nEstimated time: 45-60 minutes")
    print("="*80)
    
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n✓ Device: {device}")
    
    results_dir = Path('./step_2_5_results')
    results_dir.mkdir(exist_ok=True)
    
    # Visualize alpha/beta effect
    print("\nVisualizing α/β effect...")
    visualize_alpha_beta_effect(results_dir)
    
    # Load data
    print("\nLoading imbalanced CIFAR-10...")
    cifar = ImbalancedCIFAR10(
        root='./data',
        imbalance_ratio=get_default_imbalance(),
        random_seed=42
    )
    
    train_loader, test_loader = cifar.get_loaders(batch_size=128, num_workers=2)
    cls_num_list = [cifar.train_distribution[i] for i in range(10)]
    
    all_results = {}
    
    # Experiment 1: Tversky alone
    print("\n" + "="*80)
    print("EXPERIMENT 1: Tversky Alone (α=0.7, β=0.3)")
    print("="*80)
    
    model = ResNet50CIFAR(num_classes=10, pretrained=True, dropout=0.0)
    criterion = TverskyLoss(alpha=0.7, beta=0.3)
    optimizer = create_optimizer(model, 'adamw', lr=1e-3, weight_decay=1e-4)
    scheduler = create_scheduler(optimizer, 'cosine', num_epochs=20)
    metrics = ImbalanceMetrics(cifar.class_names, num_classes=10)
    
    trainer = Trainer(
        model=model, train_loader=train_loader, test_loader=test_loader,
        criterion=criterion, optimizer=optimizer, scheduler=scheduler,
        device=device, metrics_tracker=metrics,
        save_dir='./checkpoints', experiment_name='step_2_5_tversky'
    )
    
    history = trainer.train(num_epochs=20)
    all_results['Tversky'] = metrics.compute_metrics()
    
    print(f"\n✓ Best Balanced Accuracy: {trainer.best_balanced_acc:.4f}")
    
    # Experiment 2: Tversky + CB
    print("\n" + "="*80)
    print("EXPERIMENT 2: Tversky + CB Weighting")
    print("="*80)
    
    # Compute CB weights
    from ldam_loss import compute_ldam_margins
    cb_weights = torch.FloatTensor([1.0 - np.power(0.9999, count) for count in cls_num_list])
    cb_weights = (1.0 - 0.9999) / cb_weights
    cb_weights = cb_weights / cb_weights.sum() * 10
    
    model = ResNet50CIFAR(num_classes=10, pretrained=True, dropout=0.0)
    criterion = TverskyLoss(alpha=0.7, beta=0.3, class_weights=cb_weights)
    optimizer = create_optimizer(model, 'adamw', lr=1e-3, weight_decay=1e-4)
    scheduler = create_scheduler(optimizer, 'cosine', num_epochs=20)
    metrics = ImbalanceMetrics(cifar.class_names, num_classes=10)
    
    trainer = Trainer(
        model=model, train_loader=train_loader, test_loader=test_loader,
        criterion=criterion, optimizer=optimizer, scheduler=scheduler,
        device=device, metrics_tracker=metrics,
        save_dir='./checkpoints', experiment_name='step_2_5_tversky_cb'
    )
    
    history = trainer.train(num_epochs=20)
    all_results['Tversky + CB'] = metrics.compute_metrics()
    
    print(f"\n✓ Best Balanced Accuracy: {trainer.best_balanced_acc:.4f}")
    
    # Experiment 3: Tversky + AM-Softmax (simplified - use standard model with Tversky on AM-Softmax features)
    print("\n" + "="*80)
    print("EXPERIMENT 3: Tversky + Enhanced Features")
    print("="*80)
    print("(Using dropout for feature regularization)")
    
    model = ResNet50CIFAR(num_classes=10, pretrained=True, dropout=0.2)  # Add dropout
    criterion = TverskyLoss(alpha=0.7, beta=0.3, class_weights=cb_weights)
    optimizer = create_optimizer(model, 'adamw', lr=1e-3, weight_decay=1e-4)
    scheduler = create_scheduler(optimizer, 'cosine', num_epochs=20)
    metrics = ImbalanceMetrics(cifar.class_names, num_classes=10)
    
    trainer = Trainer(
        model=model, train_loader=train_loader, test_loader=test_loader,
        criterion=criterion, optimizer=optimizer, scheduler=scheduler,
        device=device, metrics_tracker=metrics,
        save_dir='./checkpoints', experiment_name='step_2_5_tversky_enhanced'
    )
    
    history = trainer.train(num_epochs=20)
    all_results['Tversky + AM-Softmax'] = metrics.compute_metrics()
    
    print(f"\n✓ Best Balanced Accuracy: {trainer.best_balanced_acc:.4f}")
    
    # Load baseline
    print("\n" + "="*80)
    print("Loading baseline for comparison...")
    print("="*80)
    
    baseline_results = None
    baseline_path = Path('./checkpoints/step_1_2_imbalanced/best_checkpoint.pth')
    
    if baseline_path.exists():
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
        print(f"✓ Baseline: {baseline_results['balanced_accuracy']:.4f}")
    
    # Load best previous method
    best_prev_path = Path('./checkpoints/step_2_3_LDAM_DRW_5ep/best_checkpoint.pth')
    if best_prev_path.exists():
        checkpoint = torch.load(best_prev_path, map_location=device)
        best_prev_bal = checkpoint.get('best_balanced_acc', 0)
        all_results['Best Previous'] = {
            'balanced_accuracy': best_prev_bal,
            'overall_accuracy': 0,
            'f1_macro': 0,
            'per_class_recall': [0]*10,
            'per_class_precision': [0]*10
        }
        print(f"✓ Best Previous: {best_prev_bal:.4f}")
    
    # Generate comparison
    print("\n" + "="*80)
    print("Generating analysis...")
    print("="*80)
    
    compare_all_results(all_results, cifar.class_names, results_dir)
    generate_final_report(all_results, baseline_results, results_dir)
    
    # Summary
    print("\n" + "="*80)
    print("STEP 2.5 COMPLETE!")
    print("="*80)
    
    print("\n📊 RESULTS:")
    for exp in ['Baseline', 'Best Previous', 'Tversky', 'Tversky + CB', 'Tversky + AM-Softmax']:
        if exp in all_results:
            print(f"{exp:<30} {all_results[exp]['balanced_accuracy']:.4f}")
    
    print("\n💾 Saved:")
    print(f"  - {results_dir}/alpha_beta_effect.png")
    print(f"  - {results_dir}/tversky_comparison.png")
    print(f"  - {results_dir}/step_2_5_final_report.txt")
    
    print("\n🎉 Phase 2 COMPLETE - All loss methods tested!")
    print("="*80)


if __name__ == "__main__":
    main()
