"""
Step 1.1 Complete Example: Testing the Core Infrastructure

This script demonstrates how to use all the modules together:
- Data loading with imbalance
- Model creation
- Metrics tracking
- Training loop
"""

import torch
import torch.nn as nn
import sys

# Import our modules
from data_utils import ImbalancedCIFAR10, get_default_imbalance
from metrics import ImbalanceMetrics
from models import ResNet50CIFAR, count_parameters
from trainer import Trainer, create_optimizer, create_scheduler


def main():
    print("\n" + "="*70)
    print("STEP 1.1: CORE INFRASTRUCTURE TEST")
    print("="*70)
    
    # ===================================================================
    # 1. SETUP
    # ===================================================================
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n✓ Device: {device}")
    
    # ===================================================================
    # 2. DATA LOADING
    # ===================================================================
    print("\n" + "-"*70)
    print("Loading CIFAR-10 with Imbalance...")
    print("-"*70)
    
    # Get default imbalance ratio
    imbalance_ratio = get_default_imbalance()
    
    # Create imbalanced dataset
    cifar = ImbalancedCIFAR10(
        root='./data',
        imbalance_ratio=imbalance_ratio,
        random_seed=42
    )
    
    # Print statistics
    cifar.print_statistics()
    
    # Plot distribution
    cifar.plot_distribution(save_path='class_distribution.png')
    
    # Get data loaders
    train_loader, test_loader = cifar.get_loaders(
        batch_size=128,
        num_workers=2,
        pin_memory=True
    )
    
    print(f"\n✓ Train batches: {len(train_loader)}")
    print(f"✓ Test batches: {len(test_loader)}")
    
    # ===================================================================
    # 3. MODEL CREATION
    # ===================================================================
    print("\n" + "-"*70)
    print("Creating ResNet-50 Model...")
    print("-"*70)
    
    model = ResNet50CIFAR(
        num_classes=10,
        pretrained=True,
        dropout=0.0
    )
    
    # Print parameter count
    params = count_parameters(model)
    print(f"\n✓ Total parameters: {params['total']:,}")
    print(f"✓ Trainable parameters: {params['trainable']:,}")
    
    # Test forward pass
    test_input = torch.randn(4, 3, 32, 32).to(device)
    model = model.to(device)
    test_output = model(test_input)
    print(f"✓ Output shape: {test_output.shape} (expected: [4, 10])")
    
    # Test feature extraction
    test_features = model.get_features(test_input)
    print(f"✓ Feature shape: {test_features.shape} (expected: [4, 2048])")
    
    # ===================================================================
    # 4. METRICS SETUP
    # ===================================================================
    print("\n" + "-"*70)
    print("Setting up Metrics Tracker...")
    print("-"*70)
    
    metrics = ImbalanceMetrics(
        class_names=cifar.class_names,
        num_classes=10
    )
    
    print("✓ Metrics tracker initialized")
    print(f"✓ Tracking: Overall Acc, Balanced Acc, F1 (Macro/Weighted), Per-class metrics")
    
    # ===================================================================
    # 5. TRAINING SETUP
    # ===================================================================
    print("\n" + "-"*70)
    print("Setting up Training Components...")
    print("-"*70)
    
    # Loss function (standard cross-entropy for baseline)
    criterion = nn.CrossEntropyLoss()
    print("✓ Loss: Cross-Entropy")
    
    # Optimizer
    optimizer = create_optimizer(
        model,
        optimizer_name='adamw',
        lr=1e-3,
        weight_decay=1e-4
    )
    print("✓ Optimizer: AdamW (lr=1e-3, weight_decay=1e-4)")
    
    # Scheduler
    scheduler = create_scheduler(
        optimizer,
        scheduler_name='cosine',
        num_epochs=20
    )
    print("✓ Scheduler: CosineAnnealingLR (T_max=20)")
    
    # ===================================================================
    # 6. TRAINER SETUP
    # ===================================================================
    print("\n" + "-"*70)
    print("Setting up Trainer...")
    print("-"*70)
    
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
        experiment_name='test_infrastructure'
    )
    
    print(f"✓ Trainer initialized")
    print(f"✓ Checkpoints will be saved to: {trainer.save_dir}")
    
    # ===================================================================
    # 7. QUICK TEST (1 EPOCH)
    # ===================================================================
    print("\n" + "-"*70)
    print("Running Quick Test (1 epoch)...")
    print("-"*70)
    
    history = trainer.train(num_epochs=1)
    
    # ===================================================================
    # 8. METRICS ANALYSIS
    # ===================================================================
    print("\n" + "-"*70)
    print("Analyzing Results...")
    print("-"*70)
    
    # Compute final metrics
    final_metrics = metrics.compute_metrics()
    
    # Print classification report
    metrics.print_classification_report()
    
    # Print summary
    metrics.summary_report(class_distribution=cifar.train_distribution)
    
    # Plot confusion matrix
    metrics.plot_confusion_matrix(
        normalize='true',
        save_path='confusion_matrix_test.png'
    )
    
    # Plot per-class accuracy
    metrics.plot_per_class_accuracy(
        class_distribution=cifar.train_distribution,
        save_path='per_class_accuracy_test.png'
    )
    
    # Analyze frequency correlation
    correlation, p_value = metrics.analyze_frequency_correlation(
        class_distribution=cifar.train_distribution,
        save_path='frequency_correlation_test.png'
    )
    
    # ===================================================================
    # 9. SUMMARY
    # ===================================================================
    print("\n" + "="*70)
    print("INFRASTRUCTURE TEST COMPLETE!")
    print("="*70)
    
    print("\n✓ All modules working correctly:")
    print("  1. Data loading with imbalance ✓")
    print("  2. Model creation (ResNet-50) ✓")
    print("  3. Metrics tracking ✓")
    print("  4. Training loop ✓")
    print("  5. Evaluation and visualization ✓")
    
    print("\n📊 Quick Results Summary:")
    print(f"  Overall Accuracy:    {final_metrics['overall_accuracy']:.4f}")
    print(f"  Balanced Accuracy:   {final_metrics['balanced_accuracy']:.4f}")
    print(f"  F1 Macro:            {final_metrics['f1_macro']:.4f}")
    print(f"  Freq-Acc Correlation: {correlation:.4f} (p={p_value:.6f})")
    
    print("\n💾 Saved Files:")
    print("  - class_distribution.png")
    print("  - confusion_matrix_test.png")
    print("  - per_class_accuracy_test.png")
    print("  - frequency_correlation_test.png")
    print(f"  - {trainer.save_dir}/best_checkpoint.pth")
    print(f"  - {trainer.save_dir}/last_checkpoint.pth")
    print(f"  - {trainer.save_dir}/history.json")
    
    print("\n✨ Ready for Step 1.2: Baseline Cross-Entropy Experiments!")
    print("="*70)


if __name__ == "__main__":
    main()
