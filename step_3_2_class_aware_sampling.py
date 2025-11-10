"""
Step 3.2: Class-Aware Sampling Experiments

Experiments:
1. Best loss + Standard Sampling (Baseline)
2. Best loss + Class-Aware Sampling
3. Best loss + Hybrid Sampling (Class-Aware → Standard)

Goal: Improve minority class performance through balanced batch composition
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
from class_aware_sampling import (
    ClassAwareSampler, HybridSampler,
    compare_samplers, plot_batch_distributions
)

# Import best loss from Phase 2 (assuming LDAM or Tversky)
# You can change this based on your Phase 2 results
try:
    from loss_functions import LDAMLoss, get_class_frequency_info
    BEST_LOSS_NAME = "LDAM"
    USE_LDAM = True
except:
    print("⚠️  Using standard CrossEntropy (LDAM not available)")
    BEST_LOSS_NAME = "CrossEntropy"
    USE_LDAM = False


def get_best_loss(class_distribution, device='cuda', loss_name="LDAM"):
    """
    Get the best loss function from Phase 2.
    
    Args:
        class_distribution (dict): Class distribution
        device (str): Device
        loss_name (str): Loss function name
    
    Returns:
        nn.Module: Loss function
    """
    if loss_name == "LDAM" and USE_LDAM:
        # LDAM Loss
        freq_info = get_class_frequency_info(class_distribution)
        criterion = LDAMLoss(
            cls_num_list=freq_info['cls_num_list'],
            max_m=0.5,
            s=30,
            weight=None
        ).to(device)
        print(f"✓ Using LDAM Loss (max_m=0.5, s=30)")
    else:
        # Fallback to weighted CrossEntropy
        from data_utils import ImbalancedCIFAR10
        cifar_temp = ImbalancedCIFAR10(imbalance_ratio=get_default_imbalance())
        weights = cifar_temp.get_class_weights(method='effective_number')
        criterion = nn.CrossEntropyLoss(weight=weights.to(device))
        print(f"✓ Using Weighted CrossEntropy")
    
    return criterion


def create_loader_with_sampler(dataset, labels, sampler_type='standard', 
                               batch_size=128, num_workers=2, **kwargs):
    """
    Create data loader with specified sampler.
    
    Args:
        dataset: PyTorch dataset
        labels (np.ndarray): Class labels
        sampler_type (str): 'standard', 'class_aware', or 'hybrid'
        batch_size (int): Batch size
        num_workers (int): Number of workers
        **kwargs: Additional arguments for samplers
    
    Returns:
        DataLoader: Data loader with sampler
    """
    from torch.utils.data import DataLoader
    
    if sampler_type == 'standard':
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        )
    
    elif sampler_type == 'class_aware':
        sampler = ClassAwareSampler(
            dataset=dataset,
            labels=labels,
            num_classes=kwargs.get('num_classes', 10),
            samples_per_class=kwargs.get('samples_per_class', None),
            random_seed=kwargs.get('random_seed', 42)
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True
        )
    
    elif sampler_type == 'hybrid':
        sampler = HybridSampler(
            dataset=dataset,
            labels=labels,
            num_classes=kwargs.get('num_classes', 10),
            switch_epoch=kwargs.get('switch_epoch', 10),
            current_epoch=kwargs.get('current_epoch', 0),
            samples_per_class=kwargs.get('samples_per_class', None),
            random_seed=kwargs.get('random_seed', 42)
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True
        )
    
    else:
        raise ValueError(f"Unknown sampler type: {sampler_type}")
    
    return loader


def run_experiment(cifar, sampler_type, num_epochs=20, device='cuda', 
                   switch_epoch=10, loss_name="LDAM"):
    """
    Run single sampling experiment.
    
    Args:
        cifar: ImbalancedCIFAR10 instance
        sampler_type (str): 'standard', 'class_aware', or 'hybrid'
        num_epochs (int): Number of epochs
        device (str): Device
        switch_epoch (int): For hybrid sampler
        loss_name (str): Loss function name
    
    Returns:
        dict: Results
    """
    print("\n" + "="*70)
    print(f"EXPERIMENT: {sampler_type.upper()} SAMPLING")
    print("="*70)
    
    # Create model
    model = ResNet50CIFAR(num_classes=10, pretrained=True, dropout=0.0)
    model = model.to(device)
    
    params = count_parameters(model)
    print(f"\n✓ Model: ResNet-50")
    print(f"✓ Parameters: {params['trainable']:,}")
    
    # Create loss function (best from Phase 2)
    criterion = get_best_loss(cifar.train_distribution, device, loss_name)
    
    # Create optimizer and scheduler
    optimizer = create_optimizer(model, 'adamw', lr=1e-3, weight_decay=1e-4)
    scheduler = create_scheduler(optimizer, 'cosine', num_epochs=num_epochs)
    
    # Create train loader with sampler
    train_loader = create_loader_with_sampler(
        dataset=cifar.train_dataset,
        labels=cifar.train_labels,
        sampler_type=sampler_type,
        batch_size=128,
        num_workers=2,
        num_classes=10,
        switch_epoch=switch_epoch,
        random_seed=42
    )
    
    # Test loader (always standard)
    test_loader = cifar.get_loaders(batch_size=128)[1]
    
    print(f"\n✓ Sampler: {sampler_type}")
    print(f"✓ Train batches per epoch: {len(train_loader)}")
    print(f"✓ Loss: {BEST_LOSS_NAME}")
    
    # Create metrics tracker
    metrics = ImbalanceMetrics(cifar.class_names, num_classes=10)
    
    # Create trainer
    experiment_name = f"step3_2_{sampler_type}_{loss_name.lower()}"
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
        'sampler_type': sampler_type,
        'loss_name': loss_name,
        'num_epochs': num_epochs,
        'history': history,
        'final_metrics': {
            'overall_accuracy': final_metrics['overall_accuracy'],
            'balanced_accuracy': final_metrics['balanced_accuracy'],
            'f1_macro': final_metrics['f1_macro'],
            'f1_weighted': final_metrics['f1_weighted'],
            'per_class_recall': final_metrics['per_class_recall'].tolist()
        }
    }
    
    # Analyze frequency correlation
    correlation, p_value = metrics.analyze_frequency_correlation(
        class_distribution=cifar.train_distribution,
        save_path=f'{experiment_name}_freq_correlation.png'
    )
    
    results['frequency_correlation'] = {
        'correlation': correlation,
        'p_value': p_value
    }
    
    # Save results to JSON
    results_path = Path('./results') / f'{experiment_name}_results.json'
    results_path.parent.mkdir(exist_ok=True)
    
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Results saved to: {results_path}")
    
    return results, metrics


def plot_comparison(results_list, save_path='step3_2_comparison.png'):
    """
    Plot comparison of all experiments.
    
    Args:
        results_list (list): List of result dictionaries
        save_path (str): Path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Extract data
    sampler_names = [r['sampler_type'] for r in results_list]
    overall_accs = [r['final_metrics']['overall_accuracy'] for r in results_list]
    balanced_accs = [r['final_metrics']['balanced_accuracy'] for r in results_list]
    f1_macros = [r['final_metrics']['f1_macro'] for r in results_list]
    correlations = [r['frequency_correlation']['correlation'] for r in results_list]
    
    colors = ['steelblue', 'green', 'orange']
    
    # Plot 1: Overall Accuracy
    axes[0, 0].bar(range(len(sampler_names)), overall_accs, color=colors, alpha=0.7)
    axes[0, 0].set_xticks(range(len(sampler_names)))
    axes[0, 0].set_xticklabels(sampler_names, rotation=45, ha='right')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].set_title('Overall Accuracy')
    axes[0, 0].grid(axis='y', alpha=0.3)
    axes[0, 0].set_ylim([0.6, 0.85])
    
    # Add values on bars
    for i, v in enumerate(overall_accs):
        axes[0, 0].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    
    # Plot 2: Balanced Accuracy
    axes[0, 1].bar(range(len(sampler_names)), balanced_accs, color=colors, alpha=0.7)
    axes[0, 1].set_xticks(range(len(sampler_names)))
    axes[0, 1].set_xticklabels(sampler_names, rotation=45, ha='right')
    axes[0, 1].set_ylabel('Balanced Accuracy')
    axes[0, 1].set_title('Balanced Accuracy (⭐ Key Metric)')
    axes[0, 1].grid(axis='y', alpha=0.3)
    axes[0, 1].set_ylim([0.6, 0.85])
    
    for i, v in enumerate(balanced_accs):
        axes[0, 1].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Plot 3: F1 Macro
    axes[1, 0].bar(range(len(sampler_names)), f1_macros, color=colors, alpha=0.7)
    axes[1, 0].set_xticks(range(len(sampler_names)))
    axes[1, 0].set_xticklabels(sampler_names, rotation=45, ha='right')
    axes[1, 0].set_ylabel('F1 Score (Macro)')
    axes[1, 0].set_title('F1 Score (Macro)')
    axes[1, 0].grid(axis='y', alpha=0.3)
    axes[1, 0].set_ylim([0.6, 0.85])
    
    for i, v in enumerate(f1_macros):
        axes[1, 0].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    
    # Plot 4: Frequency Correlation
    axes[1, 1].bar(range(len(sampler_names)), correlations, color=colors, alpha=0.7)
    axes[1, 1].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    axes[1, 1].set_xticks(range(len(sampler_names)))
    axes[1, 1].set_xticklabels(sampler_names, rotation=45, ha='right')
    axes[1, 1].set_ylabel('Correlation ρ')
    axes[1, 1].set_title('Frequency-Accuracy Correlation\n(Lower = Less Bias)')
    axes[1, 1].grid(axis='y', alpha=0.3)
    axes[1, 1].set_ylim([-0.2, 1.0])
    
    for i, v in enumerate(correlations):
        axes[1, 1].text(i, v + 0.05, f'{v:.3f}', ha='center', va='bottom')
    
    plt.suptitle(f'Step 3.2: Class-Aware Sampling Comparison\n(Loss: {BEST_LOSS_NAME})',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Comparison plot saved to: {save_path}")
    plt.show()


def plot_minority_class_comparison(results_list, minority_classes=[7, 8, 9],
                                   class_names=None, save_path='step3_2_minority.png'):
    """
    Plot minority class performance comparison.
    
    Args:
        results_list (list): List of result dictionaries
        minority_classes (list): Indices of minority classes
        class_names (list): Class names
        save_path (str): Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    sampler_names = [r['sampler_type'] for r in results_list]
    num_samplers = len(sampler_names)
    num_minority = len(minority_classes)
    
    x = np.arange(num_minority)
    width = 0.25
    
    colors = ['steelblue', 'green', 'orange']
    
    for i, result in enumerate(results_list):
        recalls = result['final_metrics']['per_class_recall']
        minority_recalls = [recalls[c] for c in minority_classes]
        
        offset = (i - num_samplers / 2 + 0.5) * width
        ax.bar(x + offset, minority_recalls, width, 
               label=sampler_names[i], color=colors[i], alpha=0.7)
    
    # Labels
    ax.set_xlabel('Minority Class', fontsize=12)
    ax.set_ylabel('Recall (Accuracy)', fontsize=12)
    ax.set_title('Minority Class Performance Comparison\n(Classes 7, 8, 9 with ~5% of data)',
                fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    
    if class_names:
        labels = [f"{c}: {class_names[c]}" for c in minority_classes]
    else:
        labels = [f"Class {c}" for c in minority_classes]
    ax.set_xticklabels(labels)
    
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Minority class plot saved to: {save_path}")
    plt.show()


def main():
    """Main experiment script."""
    print("\n" + "="*70)
    print("STEP 3.2: CLASS-AWARE SAMPLING EXPERIMENTS")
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
    
    # Analyze sampling strategies
    print("\n" + "="*70)
    print("COMPARING SAMPLING STRATEGIES")
    print("="*70)
    
    compare_samplers(
        dataset=cifar.train_dataset,
        labels=cifar.train_labels,
        batch_size=128,
        num_batches=20,
        class_names=cifar.class_names
    )
    
    # Experiment parameters
    NUM_EPOCHS = 20
    SWITCH_EPOCH = 10  # For hybrid sampler
    
    # Run experiments
    results_list = []
    
    # Experiment 1: Standard Sampling (Baseline)
    print("\n" + "="*70)
    print("EXPERIMENT 1: STANDARD SAMPLING (BASELINE)")
    print("="*70)
    
    results_standard, metrics_standard = run_experiment(
        cifar=cifar,
        sampler_type='standard',
        num_epochs=NUM_EPOCHS,
        device=device,
        loss_name=BEST_LOSS_NAME
    )
    results_list.append(results_standard)
    
    # Experiment 2: Class-Aware Sampling
    print("\n" + "="*70)
    print("EXPERIMENT 2: CLASS-AWARE SAMPLING")
    print("="*70)
    
    results_class_aware, metrics_class_aware = run_experiment(
        cifar=cifar,
        sampler_type='class_aware',
        num_epochs=NUM_EPOCHS,
        device=device,
        loss_name=BEST_LOSS_NAME
    )
    results_list.append(results_class_aware)
    
    # Experiment 3: Hybrid Sampling
    print("\n" + "="*70)
    print(f"EXPERIMENT 3: HYBRID SAMPLING (Switch at epoch {SWITCH_EPOCH})")
    print("="*70)
    
    results_hybrid, metrics_hybrid = run_experiment(
        cifar=cifar,
        sampler_type='hybrid',
        num_epochs=NUM_EPOCHS,
        device=device,
        switch_epoch=SWITCH_EPOCH,
        loss_name=BEST_LOSS_NAME
    )
    results_list.append(results_hybrid)
    
    # Generate comparison plots
    print("\n" + "="*70)
    print("GENERATING COMPARISON PLOTS")
    print("="*70)
    
    plot_comparison(results_list, save_path='step3_2_comparison.png')
    
    plot_minority_class_comparison(
        results_list,
        minority_classes=[7, 8, 9],
        class_names=cifar.class_names,
        save_path='step3_2_minority.png'
    )
    
    # Final summary
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)
    
    print("\n📊 Results Overview:")
    print("-"*70)
    print(f"{'Sampler':<20} {'Overall Acc':<15} {'Balanced Acc':<15} {'F1 Macro':<15} {'Freq Corr':<15}")
    print("-"*70)
    
    for result in results_list:
        print(f"{result['sampler_type']:<20} "
              f"{result['final_metrics']['overall_accuracy']:<15.4f} "
              f"{result['final_metrics']['balanced_accuracy']:<15.4f} "
              f"{result['final_metrics']['f1_macro']:<15.4f} "
              f"{result['frequency_correlation']['correlation']:<15.4f}")
    
    print("-"*70)
    
    # Find best
    best_idx = max(range(len(results_list)), 
                   key=lambda i: results_list[i]['final_metrics']['balanced_accuracy'])
    best_result = results_list[best_idx]
    
    print(f"\n⭐ BEST APPROACH: {best_result['sampler_type'].upper()}")
    print(f"   Balanced Accuracy: {best_result['final_metrics']['balanced_accuracy']:.4f}")
    print(f"   Overall Accuracy: {best_result['final_metrics']['overall_accuracy']:.4f}")
    print(f"   F1 Macro: {best_result['final_metrics']['f1_macro']:.4f}")
    
    # Minority class analysis
    print("\n📈 Minority Class Improvement (Classes 7, 8, 9):")
    print("-"*70)
    
    for result in results_list:
        recalls = result['final_metrics']['per_class_recall']
        minority_recalls = [recalls[i] for i in [7, 8, 9]]
        avg_minority = np.mean(minority_recalls)
        
        print(f"{result['sampler_type']:<20} Avg Recall: {avg_minority:.4f}")
        print(f"{'':>20} Individual: {minority_recalls[0]:.3f}, {minority_recalls[1]:.3f}, {minority_recalls[2]:.3f}")
    
    print("\n" + "="*70)
    print("✅ STEP 3.2 COMPLETE!")
    print("="*70)
    
    print("\n💡 Key Insights:")
    print("  1. Class-aware sampling balances batches")
    print("  2. Improves minority class performance")
    print("  3. May reduce overall accuracy slightly")
    print("  4. Hybrid approach balances both goals")
    
    print("\n📁 Generated Files:")
    print("  - step3_2_*_results.json (results for each experiment)")
    print("  - step3_2_comparison.png (overall comparison)")
    print("  - step3_2_minority.png (minority class focus)")
    print("  - sampler_comparison.png (batch distribution analysis)")
    print("  - checkpoints/step3_2_* (model checkpoints)")
    
    print("\n🎯 Next Steps:")
    print("  - Combine best augmentation + best sampling")
    print("  - Final comprehensive comparison")
    print("  - Write up conclusions")


if __name__ == "__main__":
    main()
