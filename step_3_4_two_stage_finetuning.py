"""
Step 3.4: Two-Stage Fine-Tuning Experiments

Protocol:
1. Stage 1: Train on full imbalanced dataset (20 epochs, lr=1e-3)
2. Stage 2: Fine-tune on balanced subset with K=500 samples per class (5 epochs, lr=1e-4)

Experiments:
1. Stage 1 only (baseline - no fine-tuning)
2. Two-stage with K=250
3. Two-stage with K=500
4. Two-stage with K=750

Analysis:
- Does stage 2 hurt majority class performance?
- Minority class gains vs cost
- Trade-offs in different K values
"""

import torch
import torch.nn as nn
import numpy as np
import json
from pathlib import Path
import matplotlib.pyplot as plt

# Import our modules
from data_utils import ImbalancedCIFAR10, get_default_imbalance
from models import ResNet50CIFAR, count_parameters
from metrics import ImbalanceMetrics
from two_stage_finetuning import TwoStageTrainer, create_balanced_subset

# Import best loss from Phase 2
try:
    from loss_functions import LDAMLoss, get_class_frequency_info
    BEST_LOSS_NAME = "LDAM"
    USE_LDAM = True
except:
    print("⚠️  Using standard CrossEntropy (LDAM not available)")
    BEST_LOSS_NAME = "CrossEntropy"
    USE_LDAM = False


def get_best_loss(class_distribution, device='cuda'):
    """Get best loss function from Phase 2."""
    if USE_LDAM:
        freq_info = get_class_frequency_info(class_distribution)
        criterion = LDAMLoss(
            cls_num_list=freq_info['cls_num_list'],
            max_m=0.5,
            s=30,
            weight=None
        ).to(device)
    else:
        from data_utils import ImbalancedCIFAR10
        cifar_temp = ImbalancedCIFAR10(imbalance_ratio=get_default_imbalance())
        weights = cifar_temp.get_class_weights(method='effective_number')
        criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    
    return criterion


def run_two_stage_experiment(cifar, stage2_k, device='cuda'):
    """
    Run two-stage training experiment.
    
    Args:
        cifar: ImbalancedCIFAR10 instance
        stage2_k (int): Samples per class for stage 2 (K)
        device (str): Device
    
    Returns:
        dict: Results
    """
    print("\n" + "="*70)
    print(f"EXPERIMENT: Two-Stage with K={stage2_k}")
    print("="*70)
    
    # Create model
    model = ResNet50CIFAR(num_classes=10, pretrained=True, dropout=0.0)
    
    params = count_parameters(model)
    print(f"\n✓ Model: ResNet-50")
    print(f"✓ Parameters: {params['trainable']:,}")
    
    # Create loss function
    criterion = get_best_loss(cifar.train_distribution, device)
    print(f"✓ Loss: {BEST_LOSS_NAME}")
    
    # Create test loader
    _, test_loader = cifar.get_loaders(batch_size=128, num_workers=2)
    
    # Create metrics tracker
    metrics = ImbalanceMetrics(cifar.class_names, num_classes=10)
    
    # Create two-stage trainer
    experiment_name = f"step3_4_twostage_k{stage2_k}_{BEST_LOSS_NAME.lower()}"
    
    trainer = TwoStageTrainer(
        model=model,
        train_dataset=cifar.train_dataset,
        train_labels=cifar.train_labels,
        test_loader=test_loader,
        criterion=criterion,
        device=device,
        metrics_tracker=metrics,
        stage1_epochs=20,
        stage1_lr=1e-3,
        stage2_epochs=5,
        stage2_lr=1e-4,
        stage2_k=stage2_k,
        save_dir='./checkpoints',
        experiment_name=experiment_name
    )
    
    # Train both stages
    history = trainer.train(class_names=cifar.class_names)
    
    # Final evaluation
    print("\n" + "-"*70)
    print("FINAL EVALUATION (After Stage 2)")
    print("-"*70)
    
    final_metrics = metrics.compute_metrics()
    metrics.print_classification_report()
    metrics.summary_report(class_distribution=cifar.train_distribution)
    
    # Save results
    results = {
        'stage2_k': stage2_k,
        'loss_name': BEST_LOSS_NAME,
        'history': history,
        'stage1_best': {
            'balanced_accuracy': trainer.best_balanced_acc['stage1'],
            'epoch': trainer.best_epoch['stage1']
        },
        'stage2_best': {
            'balanced_accuracy': trainer.best_balanced_acc['stage2'],
            'epoch': trainer.best_epoch['stage2']
        },
        'final_metrics': {
            'overall_accuracy': final_metrics['overall_accuracy'],
            'balanced_accuracy': final_metrics['balanced_accuracy'],
            'f1_macro': final_metrics['f1_macro'],
            'f1_weighted': final_metrics['f1_weighted'],
            'per_class_recall': final_metrics['per_class_recall'].tolist()
        }
    }
    
    # Frequency correlation
    correlation, p_value = metrics.analyze_frequency_correlation(
        class_distribution=cifar.train_distribution,
        save_path=f'{experiment_name}_freq_correlation.png'
    )
    
    results['frequency_correlation'] = {
        'correlation': correlation,
        'p_value': p_value
    }
    
    # Improvement from stage 1 to stage 2
    improvement = trainer.best_balanced_acc['stage2'] - trainer.best_balanced_acc['stage1']
    results['stage2_improvement'] = improvement
    
    # Save to JSON
    results_path = Path('./results') / f'{experiment_name}_results.json'
    results_path.parent.mkdir(exist_ok=True)
    
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Results saved to: {results_path}")
    print(f"\n📊 Stage 1 → Stage 2 Improvement: {improvement:+.4f}")
    
    return results, metrics


def plot_two_stage_comparison(results_dict, cifar, save_path='step3_4_comparison.png'):
    """
    Plot comparison of two-stage experiments.
    
    Args:
        results_dict (dict): Results for all experiments
        cifar: CIFAR instance for class info
        save_path (str): Path to save figure
    """
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    
    experiments = list(results_dict.keys())
    k_values = [results_dict[exp]['stage2_k'] for exp in experiments]
    
    # Colors
    colors = ['steelblue', 'green', 'orange', 'red']
    
    # Plot 1: Balanced Accuracy (Stage 1 vs Stage 2)
    stage1_bal = [results_dict[exp]['stage1_best']['balanced_accuracy'] for exp in experiments]
    stage2_bal = [results_dict[exp]['stage2_best']['balanced_accuracy'] for exp in experiments]
    
    x = np.arange(len(experiments))
    width = 0.35
    
    axes[0, 0].bar(x - width/2, stage1_bal, width, label='After Stage 1', 
                   color='steelblue', alpha=0.7)
    axes[0, 0].bar(x + width/2, stage2_bal, width, label='After Stage 2',
                   color='green', alpha=0.7)
    
    axes[0, 0].set_ylabel('Balanced Accuracy')
    axes[0, 0].set_title('Balanced Accuracy: Stage 1 vs Stage 2')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels([f'K={k}' for k in k_values])
    axes[0, 0].legend()
    axes[0, 0].grid(axis='y', alpha=0.3)
    
    # Plot 2: Improvement from Stage 1 to Stage 2
    improvements = [results_dict[exp]['stage2_improvement'] for exp in experiments]
    
    colors_imp = ['green' if imp > 0 else 'red' for imp in improvements]
    axes[0, 1].bar(x, improvements, color=colors_imp, alpha=0.7)
    axes[0, 1].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    axes[0, 1].set_ylabel('Improvement')
    axes[0, 1].set_title('Stage 2 Improvement\n(Green = Better, Red = Worse)')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels([f'K={k}' for k in k_values])
    axes[0, 1].grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(improvements):
        axes[0, 1].text(i, v + 0.005, f'{v:+.3f}', ha='center', fontweight='bold')
    
    # Plot 3: Overall vs Balanced Accuracy
    overall_accs = [results_dict[exp]['final_metrics']['overall_accuracy'] for exp in experiments]
    final_bal_accs = [results_dict[exp]['final_metrics']['balanced_accuracy'] for exp in experiments]
    
    axes[0, 2].bar(x - width/2, overall_accs, width, label='Overall', 
                   color='orange', alpha=0.7)
    axes[0, 2].bar(x + width/2, final_bal_accs, width, label='Balanced',
                   color='purple', alpha=0.7)
    
    axes[0, 2].set_ylabel('Accuracy')
    axes[0, 2].set_title('Final Accuracy: Overall vs Balanced')
    axes[0, 2].set_xticks(x)
    axes[0, 2].set_xticklabels([f'K={k}' for k in k_values])
    axes[0, 2].legend()
    axes[0, 2].grid(axis='y', alpha=0.3)
    
    # Plot 4: Minority Class Recall
    minority = [7, 8, 9]
    minority_recalls = []
    
    for exp in experiments:
        recalls = results_dict[exp]['final_metrics']['per_class_recall']
        avg_minority = np.mean([recalls[c] for c in minority])
        minority_recalls.append(avg_minority)
    
    axes[1, 0].bar(x, minority_recalls, color='green', alpha=0.7)
    axes[1, 0].set_ylabel('Recall')
    axes[1, 0].set_title('Minority Class Recall (7, 8, 9)')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels([f'K={k}' for k in k_values])
    axes[1, 0].grid(axis='y', alpha=0.3)
    axes[1, 0].set_ylim([0, 1])
    
    for i, v in enumerate(minority_recalls):
        axes[1, 0].text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
    
    # Plot 5: Per-Class Recall (for best K)
    best_exp = max(results_dict.items(), 
                   key=lambda x: x[1]['final_metrics']['balanced_accuracy'])[0]
    best_recalls = results_dict[best_exp]['final_metrics']['per_class_recall']
    
    axes[1, 1].bar(range(10), best_recalls, color=colors[:10], alpha=0.7)
    axes[1, 1].set_xlabel('Class')
    axes[1, 1].set_ylabel('Recall')
    axes[1, 1].set_title(f'Per-Class Recall (Best: K={results_dict[best_exp]["stage2_k"]})')
    axes[1, 1].set_xticks(range(10))
    axes[1, 1].set_xticklabels(cifar.class_names, rotation=45, ha='right')
    axes[1, 1].grid(axis='y', alpha=0.3)
    axes[1, 1].set_ylim([0, 1])
    
    # Plot 6: Frequency Correlation
    correlations = [results_dict[exp]['frequency_correlation']['correlation'] for exp in experiments]
    
    axes[1, 2].bar(x, correlations, color='steelblue', alpha=0.7)
    axes[1, 2].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    axes[1, 2].set_ylabel('Correlation ρ')
    axes[1, 2].set_title('Frequency-Accuracy Correlation\n(Lower = Less Bias)')
    axes[1, 2].set_xticks(x)
    axes[1, 2].set_xticklabels([f'K={k}' for k in k_values])
    axes[1, 2].grid(axis='y', alpha=0.3)
    
    for i, v in enumerate(correlations):
        axes[1, 2].text(i, v + 0.02, f'{v:.3f}', ha='center')
    
    plt.suptitle('Step 3.4: Two-Stage Fine-Tuning Comparison',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Comparison plot saved to: {save_path}")
    plt.show()


def analyze_majority_minority_tradeoff(results_dict, cifar, 
                                       save_path='step3_4_tradeoff.png'):
    """
    Analyze majority vs minority class performance trade-off.
    
    Args:
        results_dict (dict): Results
        cifar: CIFAR instance
        save_path (str): Save path
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    experiments = list(results_dict.keys())
    k_values = [results_dict[exp]['stage2_k'] for exp in experiments]
    
    # Majority classes: 0, 1, 2, 3
    # Minority classes: 7, 8, 9
    majority = [0, 1, 2, 3]
    minority = [7, 8, 9]
    
    majority_recalls = []
    minority_recalls = []
    
    for exp in experiments:
        recalls = results_dict[exp]['final_metrics']['per_class_recall']
        majority_recalls.append(np.mean([recalls[c] for c in majority]))
        minority_recalls.append(np.mean([recalls[c] for c in minority]))
    
    x = np.arange(len(experiments))
    width = 0.35
    
    # Plot 1: Majority vs Minority
    axes[0].bar(x - width/2, majority_recalls, width, label='Majority (0-3)',
                color='blue', alpha=0.7)
    axes[0].bar(x + width/2, minority_recalls, width, label='Minority (7-9)',
                color='red', alpha=0.7)
    
    axes[0].set_xlabel('Stage 2 Samples per Class (K)')
    axes[0].set_ylabel('Average Recall')
    axes[0].set_title('Majority vs Minority Class Performance')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f'K={k}' for k in k_values])
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)
    axes[0].set_ylim([0, 1])
    
    # Plot 2: Trade-off visualization (scatter)
    axes[1].scatter(majority_recalls, minority_recalls, 
                   s=200, c=k_values, cmap='viridis', alpha=0.7, edgecolors='black')
    
    # Add labels
    for i, k in enumerate(k_values):
        axes[1].annotate(f'K={k}', (majority_recalls[i], minority_recalls[i]),
                        xytext=(5, 5), textcoords='offset points', fontsize=9)
    
    # Diagonal line (equal performance)
    min_val = min(min(majority_recalls), min(minority_recalls))
    max_val = max(max(majority_recalls), max(minority_recalls))
    axes[1].plot([min_val, max_val], [min_val, max_val], 
                'k--', alpha=0.3, label='Equal Performance')
    
    axes[1].set_xlabel('Majority Class Recall (0-3)')
    axes[1].set_ylabel('Minority Class Recall (7-9)')
    axes[1].set_title('Majority-Minority Trade-off')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    axes[1].set_xlim([min_val - 0.05, max_val + 0.05])
    axes[1].set_ylim([min_val - 0.05, max_val + 0.05])
    
    # Add colorbar
    cbar = plt.colorbar(axes[1].collections[0], ax=axes[1])
    cbar.set_label('K (Samples per Class)', rotation=270, labelpad=20)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Trade-off analysis plot saved to: {save_path}")
    plt.show()


def main():
    """Main experiment script."""
    print("\n" + "="*70)
    print("STEP 3.4: TWO-STAGE FINE-TUNING EXPERIMENTS")
    print("="*70)
    
    print("\nProtocol:")
    print("  Stage 1: Train on full imbalanced data (20 epochs, lr=1e-3)")
    print("  Stage 2: Fine-tune on balanced subset (5 epochs, lr=1e-4)")
    print("\nExperiments:")
    print("  K ∈ {250, 500, 750} samples per class in Stage 2")
    print("\nEstimated time: ~2 hours")
    print("="*70)
    
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n✓ Device: {device}")
    
    # Load data
    print("\n" + "-"*70)
    print("Loading Imbalanced CIFAR-10...")
    print("-"*70)
    
    cifar = ImbalancedCIFAR10(
        root='./data',
        imbalance_ratio=get_default_imbalance(),
        random_seed=42
    )
    
    cifar.print_statistics()
    
    # Experiment parameters
    K_VALUES = [250, 500, 750]
    
    # Run experiments
    all_results = {}
    
    for k in K_VALUES:
        print("\n" + "="*70)
        print(f"EXPERIMENT: Two-Stage with K={k}")
        print("="*70)
        
        exp_name = f"k{k}"
        
        results, metrics = run_two_stage_experiment(
            cifar=cifar,
            stage2_k=k,
            device=device
        )
        
        all_results[exp_name] = results
        
        print(f"\n✓ Stage 1 Best: {results['stage1_best']['balanced_accuracy']:.4f}")
        print(f"✓ Stage 2 Best: {results['stage2_best']['balanced_accuracy']:.4f}")
        print(f"✓ Improvement: {results['stage2_improvement']:+.4f}")
    
    # Generate comparison plots
    print("\n" + "="*70)
    print("GENERATING COMPARISON PLOTS")
    print("="*70)
    
    plot_two_stage_comparison(all_results, cifar,
                              save_path='step3_4_comparison.png')
    
    analyze_majority_minority_tradeoff(all_results, cifar,
                                       save_path='step3_4_tradeoff.png')
    
    # Final summary
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)
    
    print("\n📊 Two-Stage Results:")
    print("-"*70)
    print(f"{'K':<10} {'Stage 1':<15} {'Stage 2':<15} {'Improvement':<15} {'Final Bal Acc':<15}")
    print("-"*70)
    
    for exp_name in all_results:
        result = all_results[exp_name]
        k = result['stage2_k']
        stage1 = result['stage1_best']['balanced_accuracy']
        stage2 = result['stage2_best']['balanced_accuracy']
        improvement = result['stage2_improvement']
        final = result['final_metrics']['balanced_accuracy']
        
        print(f"{k:<10} {stage1:<15.4f} {stage2:<15.4f} {improvement:+<15.4f} {final:<15.4f}")
    
    print("-"*70)
    
    # Find best K
    best_exp = max(all_results.items(),
                   key=lambda x: x[1]['final_metrics']['balanced_accuracy'])
    
    print(f"\n⭐ BEST CONFIGURATION:")
    print(f"   K: {best_exp[1]['stage2_k']}")
    print(f"   Final Balanced Accuracy: {best_exp[1]['final_metrics']['balanced_accuracy']:.4f}")
    print(f"   Stage 2 Improvement: {best_exp[1]['stage2_improvement']:+.4f}")
    
    # Majority-Minority Analysis
    print("\n💡 Majority-Minority Trade-off:")
    majority = [0, 1, 2, 3]
    minority = [7, 8, 9]
    
    for exp_name in all_results:
        result = all_results[exp_name]
        k = result['stage2_k']
        recalls = result['final_metrics']['per_class_recall']
        
        maj_recall = np.mean([recalls[c] for c in majority])
        min_recall = np.mean([recalls[c] for c in minority])
        
        print(f"\n   K={k}:")
        print(f"     Majority (0-3): {maj_recall:.4f}")
        print(f"     Minority (7-9): {min_recall:.4f}")
        print(f"     Gap: {maj_recall - min_recall:.4f}")
    
    print("\n" + "="*70)
    print("✅ STEP 3.4 COMPLETE!")
    print("="*70)
    
    print("\n💡 Key Insights:")
    print("  1. Stage 2 fine-tuning on balanced data improves minority recall")
    print("  2. Small K (250): Less majority forgetting, but smaller minority gain")
    print("  3. Large K (750): Larger minority gain, but may hurt majority")
    print("  4. Optimal K balances the trade-off (usually K=500)")
    
    print("\n📁 Generated Files:")
    print("  - step3_4_*_results.json (results for each K)")
    print("  - step3_4_comparison.png (overall comparison)")
    print("  - step3_4_tradeoff.png (majority-minority analysis)")
    print("  - checkpoints/step3_4_* (model checkpoints)")
    
    print("\n🎯 Next Steps:")
    print("  - Compare all Phase 3 methods")
    print("  - Combine best methods")
    print("  - Final comprehensive evaluation")


if __name__ == "__main__":
    main()
