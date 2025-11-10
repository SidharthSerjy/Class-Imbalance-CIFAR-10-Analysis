"""
Step 3.3: Logit Adjustment Experiments

Explores post-hoc calibration via logit adjustment to reduce prediction bias
toward majority classes.

Experiments:
1. Training-time adjustment (apply during both train and eval)
2. Eval-time only adjustment (apply only during inference)
3. Both (same as #1, but explicit comparison)

Hyperparameter Sweep: τ ∈ {0.5, 1.0, 1.5}

Total: 3 modes × 3 τ values = 9 experiments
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
from trainer import Trainer, create_optimizer, create_scheduler
from logit_adjustment import (
    LogitAdjustment, LogitAdjustedModel,
    create_logit_adjustment_variants, compare_predictions
)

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


def run_experiment(cifar, tau, adjustment_mode, num_epochs=20, device='cuda'):
    """
    Run single logit adjustment experiment.
    
    Args:
        cifar: ImbalancedCIFAR10 instance
        tau (float): Temperature parameter
        adjustment_mode (str): 'none', 'train_only', 'eval_only', or 'both'
        num_epochs (int): Number of epochs
        device (str): Device
    
    Returns:
        dict: Results
    """
    print("\n" + "="*70)
    print(f"EXPERIMENT: τ={tau}, Mode={adjustment_mode}")
    print("="*70)
    
    # Create base model
    base_model = ResNet50CIFAR(num_classes=10, pretrained=True, dropout=0.0)
    
    params = count_parameters(base_model)
    print(f"\n✓ Model: ResNet-50")
    print(f"✓ Parameters: {params['trainable']:,}")
    
    # Create logit adjustment
    adjustment = LogitAdjustment(
        cifar.train_distribution,
        tau=tau,
        device=device
    )
    
    adjustment.print_info(cifar.class_names)
    
    # Wrap model with adjustment
    apply_train = (adjustment_mode in ['train_only', 'both'])
    apply_eval = (adjustment_mode in ['eval_only', 'both'])
    
    if adjustment_mode == 'none':
        model = base_model
        print("\n✓ No logit adjustment")
    else:
        model = LogitAdjustedModel(
            base_model, adjustment,
            apply_train=apply_train,
            apply_eval=apply_eval
        )
        model.print_config()
    
    model = model.to(device)
    
    # Create loss function
    criterion = get_best_loss(cifar.train_distribution, device)
    
    # Create optimizer and scheduler
    optimizer = create_optimizer(model, 'adamw', lr=1e-3, weight_decay=1e-4)
    scheduler = create_scheduler(optimizer, 'cosine', num_epochs=num_epochs)
    
    # Create data loaders
    train_loader, test_loader = cifar.get_loaders(batch_size=128, num_workers=2)
    
    print(f"\n✓ Loss: {BEST_LOSS_NAME}")
    print(f"✓ Optimizer: AdamW (lr=1e-3)")
    print(f"✓ Scheduler: Cosine")
    
    # Create metrics tracker
    metrics = ImbalanceMetrics(cifar.class_names, num_classes=10)
    
    # Create trainer
    experiment_name = f"step3_3_tau{tau}_{adjustment_mode}_{BEST_LOSS_NAME.lower()}"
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
        experiment_name=experiment_name
    )
    
    # Train
    print(f"\nTraining for {num_epochs} epochs...")
    history = trainer.train(num_epochs=num_epochs)
    
    # Evaluate final model
    print("\n" + "-"*70)
    print("FINAL EVALUATION")
    print("-"*70)
    
    final_metrics = metrics.compute_metrics()
    metrics.print_classification_report()
    metrics.summary_report(class_distribution=cifar.train_distribution)
    
    # Save results
    results = {
        'tau': tau,
        'adjustment_mode': adjustment_mode,
        'loss_name': BEST_LOSS_NAME,
        'num_epochs': num_epochs,
        'apply_train': apply_train,
        'apply_eval': apply_eval,
        'history': history,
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
    
    # Save to JSON
    results_path = Path('./results') / f'{experiment_name}_results.json'
    results_path.parent.mkdir(exist_ok=True)
    
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Results saved to: {results_path}")
    
    return results, metrics, model


def plot_tau_comparison(results_by_tau, modes, save_path='step3_3_tau_comparison.png'):
    """
    Plot comparison across different τ values.
    
    Args:
        results_by_tau (dict): Results organized by tau
        modes (list): Adjustment modes
        save_path (str): Path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    tau_values = sorted(results_by_tau.keys())
    colors = {'none': 'gray', 'train_only': 'blue', 
              'eval_only': 'green', 'both': 'orange'}
    
    # Plot 1: Balanced Accuracy vs Tau
    for mode in modes:
        bal_accs = [results_by_tau[tau][mode]['final_metrics']['balanced_accuracy']
                    for tau in tau_values]
        axes[0, 0].plot(tau_values, bal_accs, marker='o', 
                       label=mode, color=colors.get(mode, 'black'), linewidth=2)
    
    axes[0, 0].set_xlabel('Temperature τ')
    axes[0, 0].set_ylabel('Balanced Accuracy')
    axes[0, 0].set_title('Balanced Accuracy vs Temperature')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # Plot 2: Overall Accuracy vs Tau
    for mode in modes:
        overall_accs = [results_by_tau[tau][mode]['final_metrics']['overall_accuracy']
                       for tau in tau_values]
        axes[0, 1].plot(tau_values, overall_accs, marker='o',
                       label=mode, color=colors.get(mode, 'black'), linewidth=2)
    
    axes[0, 1].set_xlabel('Temperature τ')
    axes[0, 1].set_ylabel('Overall Accuracy')
    axes[0, 1].set_title('Overall Accuracy vs Temperature')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    # Plot 3: Frequency Correlation vs Tau
    for mode in modes:
        correlations = [results_by_tau[tau][mode]['frequency_correlation']['correlation']
                       for tau in tau_values]
        axes[1, 0].plot(tau_values, correlations, marker='o',
                       label=mode, color=colors.get(mode, 'black'), linewidth=2)
    
    axes[1, 0].axhline(y=0, color='black', linestyle='--', alpha=0.3)
    axes[1, 0].set_xlabel('Temperature τ')
    axes[1, 0].set_ylabel('Frequency Correlation ρ')
    axes[1, 0].set_title('Frequency-Accuracy Correlation vs Temperature\n(Lower = Less Bias)')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)
    
    # Plot 4: Minority Recall vs Tau
    minority = [7, 8, 9]
    for mode in modes:
        minority_recalls = []
        for tau in tau_values:
            recalls = results_by_tau[tau][mode]['final_metrics']['per_class_recall']
            avg_minority = np.mean([recalls[c] for c in minority])
            minority_recalls.append(avg_minority)
        
        axes[1, 1].plot(tau_values, minority_recalls, marker='o',
                       label=mode, color=colors.get(mode, 'black'), linewidth=2)
    
    axes[1, 1].set_xlabel('Temperature τ')
    axes[1, 1].set_ylabel('Minority Recall')
    axes[1, 1].set_title('Minority Class Recall vs Temperature\n(Classes 7, 8, 9)')
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    
    plt.suptitle('Step 3.3: Logit Adjustment - Temperature Sweep',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Temperature comparison plot saved to: {save_path}")
    plt.show()


def plot_mode_comparison(results_dict, save_path='step3_3_mode_comparison.png'):
    """
    Plot comparison across adjustment modes.
    
    Args:
        results_dict (dict): Results for all experiments
        save_path (str): Path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    experiments = list(results_dict.keys())
    num_exp = len(experiments)
    
    # Extract metrics
    bal_accs = [results_dict[exp]['final_metrics']['balanced_accuracy'] for exp in experiments]
    overall_accs = [results_dict[exp]['final_metrics']['overall_accuracy'] for exp in experiments]
    f1_macros = [results_dict[exp]['final_metrics']['f1_macro'] for exp in experiments]
    correlations = [results_dict[exp]['frequency_correlation']['correlation'] for exp in experiments]
    
    # Colors based on mode
    colors = []
    for exp in experiments:
        mode = results_dict[exp]['adjustment_mode']
        if mode == 'none':
            colors.append('gray')
        elif mode == 'train_only':
            colors.append('blue')
        elif mode == 'eval_only':
            colors.append('green')
        else:  # both
            colors.append('orange')
    
    # Plot 1: Balanced Accuracy
    axes[0, 0].bar(range(num_exp), bal_accs, color=colors, alpha=0.7)
    axes[0, 0].set_ylabel('Balanced Accuracy')
    axes[0, 0].set_title('Balanced Accuracy')
    axes[0, 0].set_xticks(range(num_exp))
    axes[0, 0].set_xticklabels([f"τ={results_dict[exp]['tau']}\n{results_dict[exp]['adjustment_mode']}"
                                 for exp in experiments], rotation=45, ha='right', fontsize=8)
    axes[0, 0].grid(axis='y', alpha=0.3)
    axes[0, 0].set_ylim([0.6, 0.85])
    
    # Plot 2: Overall Accuracy
    axes[0, 1].bar(range(num_exp), overall_accs, color=colors, alpha=0.7)
    axes[0, 1].set_ylabel('Overall Accuracy')
    axes[0, 1].set_title('Overall Accuracy')
    axes[0, 1].set_xticks(range(num_exp))
    axes[0, 1].set_xticklabels([f"τ={results_dict[exp]['tau']}\n{results_dict[exp]['adjustment_mode']}"
                                 for exp in experiments], rotation=45, ha='right', fontsize=8)
    axes[0, 1].grid(axis='y', alpha=0.3)
    axes[0, 1].set_ylim([0.6, 0.85])
    
    # Plot 3: F1 Macro
    axes[1, 0].bar(range(num_exp), f1_macros, color=colors, alpha=0.7)
    axes[1, 0].set_ylabel('F1 Score (Macro)')
    axes[1, 0].set_title('F1 Score (Macro)')
    axes[1, 0].set_xticks(range(num_exp))
    axes[1, 0].set_xticklabels([f"τ={results_dict[exp]['tau']}\n{results_dict[exp]['adjustment_mode']}"
                                 for exp in experiments], rotation=45, ha='right', fontsize=8)
    axes[1, 0].grid(axis='y', alpha=0.3)
    axes[1, 0].set_ylim([0.6, 0.85])
    
    # Plot 4: Frequency Correlation
    axes[1, 1].bar(range(num_exp), correlations, color=colors, alpha=0.7)
    axes[1, 1].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    axes[1, 1].set_ylabel('Correlation ρ')
    axes[1, 1].set_title('Frequency-Accuracy Correlation\n(Lower = Less Bias)')
    axes[1, 1].set_xticks(range(num_exp))
    axes[1, 1].set_xticklabels([f"τ={results_dict[exp]['tau']}\n{results_dict[exp]['adjustment_mode']}"
                                 for exp in experiments], rotation=45, ha='right', fontsize=8)
    axes[1, 1].grid(axis='y', alpha=0.3)
    
    plt.suptitle('Step 3.3: Logit Adjustment - All Experiments',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Mode comparison plot saved to: {save_path}")
    plt.show()


def main():
    """Main experiment script."""
    print("\n" + "="*70)
    print("STEP 3.3: LOGIT ADJUSTMENT EXPERIMENTS")
    print("="*70)
    
    print("\nExperiments:")
    print("  Modes: none, train_only, eval_only, both")
    print("  Temperature τ: 0.5, 1.0, 1.5")
    print("  Total: 4 modes × 3 τ = 12 experiments")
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
    NUM_EPOCHS = 20
    TAU_VALUES = [0.5, 1.0, 1.5]
    MODES = ['none', 'train_only', 'eval_only', 'both']
    
    # Run experiments
    all_results = {}
    results_by_tau = {tau: {} for tau in TAU_VALUES}
    
    for tau in TAU_VALUES:
        for mode in MODES:
            print("\n" + "="*70)
            print(f"EXPERIMENT: τ={tau}, Mode={mode}")
            print("="*70)
            
            exp_name = f"tau{tau}_{mode}"
            
            results, metrics, model = run_experiment(
                cifar=cifar,
                tau=tau,
                adjustment_mode=mode,
                num_epochs=NUM_EPOCHS,
                device=device
            )
            
            all_results[exp_name] = results
            results_by_tau[tau][mode] = results
            
            print(f"\n✓ Best Balanced Accuracy: {results['final_metrics']['balanced_accuracy']:.4f}")
    
    # Generate comparison plots
    print("\n" + "="*70)
    print("GENERATING COMPARISON PLOTS")
    print("="*70)
    
    plot_tau_comparison(results_by_tau, MODES, 
                       save_path='step3_3_tau_comparison.png')
    
    plot_mode_comparison(all_results,
                        save_path='step3_3_mode_comparison.png')
    
    # Final summary
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)
    
    print("\n📊 All Results:")
    print("-"*70)
    print(f"{'Experiment':<25} {'τ':<8} {'Mode':<15} {'Bal Acc':<10} {'Overall':<10} {'Freq Corr':<10}")
    print("-"*70)
    
    for exp_name in all_results:
        result = all_results[exp_name]
        tau = result['tau']
        mode = result['adjustment_mode']
        bal_acc = result['final_metrics']['balanced_accuracy']
        overall = result['final_metrics']['overall_accuracy']
        corr = result['frequency_correlation']['correlation']
        
        print(f"{exp_name:<25} {tau:<8} {mode:<15} {bal_acc:<10.4f} {overall:<10.4f} {corr:<10.4f}")
    
    print("-"*70)
    
    # Find best
    best_exp = max(all_results.items(), 
                   key=lambda x: x[1]['final_metrics']['balanced_accuracy'])
    
    print(f"\n⭐ BEST CONFIGURATION:")
    print(f"   Experiment: {best_exp[0]}")
    print(f"   τ: {best_exp[1]['tau']}")
    print(f"   Mode: {best_exp[1]['adjustment_mode']}")
    print(f"   Balanced Accuracy: {best_exp[1]['final_metrics']['balanced_accuracy']:.4f}")
    print(f"   Overall Accuracy: {best_exp[1]['final_metrics']['overall_accuracy']:.4f}")
    
    print("\n" + "="*70)
    print("✅ STEP 3.3 COMPLETE!")
    print("="*70)
    
    print("\n💡 Key Insights:")
    print("  1. Eval-time adjustment: Simple post-hoc calibration")
    print("  2. Train-time adjustment: Encourages balanced learning")
    print("  3. Temperature τ: Controls strength of adjustment")
    print("  4. Higher τ: Stronger minority boost, but may hurt overall acc")
    
    print("\n📁 Generated Files:")
    print("  - step3_3_*_results.json (results for each experiment)")
    print("  - step3_3_tau_comparison.png (temperature sweep)")
    print("  - step3_3_mode_comparison.png (mode comparison)")
    print("  - checkpoints/step3_3_* (model checkpoints)")
    
    print("\n🎯 Next Steps:")
    print("  - Try Step 3.4: Two-Stage Fine-Tuning")
    print("  - Combine best methods from all steps")
    print("  - Final comprehensive comparison")


if __name__ == "__main__":
    main()
