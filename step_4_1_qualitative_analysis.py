"""
Step 4.1: Qualitative Analysis

Comprehensive visual diagnostics comparing baseline and best models:
1. Grad-CAM visualizations (attention maps)
2. t-SNE embeddings (feature space)
3. Attention quality analysis
4. Cluster quality metrics
5. Misclassification analysis

Focus on minority classes (7, 8, 9) to understand model improvements.
"""

import torch
import numpy as np
from pathlib import Path

# Import our modules
from data_utils import ImbalancedCIFAR10, get_default_imbalance
from models import ResNet50CIFAR
from gradcam import compare_gradcam, analyze_attention_quality
from tsne_visualization import (
    compare_tsne, extract_features, analyze_cluster_quality,
    visualize_tsne, visualize_misclassifications
)


def load_models(baseline_path=None, best_path=None, device='cuda'):
    """
    Load baseline and best models.
    
    Args:
        baseline_path (str): Path to baseline checkpoint (or None for fresh model)
        best_path (str): Path to best checkpoint (required)
        device (str): Device
    
    Returns:
        tuple: (baseline_model, best_model)
    """
    print("\n" + "="*70)
    print("LOADING MODELS")
    print("="*70)
    
    # Baseline model
    print("\nLoading baseline model...")
    baseline_model = ResNet50CIFAR(num_classes=10, pretrained=True, dropout=0.0)
    
    if baseline_path and Path(baseline_path).exists():
        checkpoint = torch.load(baseline_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            baseline_model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✓ Loaded from: {baseline_path}")
        else:
            baseline_model.load_state_dict(checkpoint)
            print(f"✓ Loaded from: {baseline_path}")
    else:
        print("✓ Using pretrained weights (no checkpoint)")
    
    baseline_model = baseline_model.to(device)
    baseline_model.eval()
    
    # Best model
    print("\nLoading best model...")
    best_model = ResNet50CIFAR(num_classes=10, pretrained=True, dropout=0.0)
    
    if best_path and Path(best_path).exists():
        checkpoint = torch.load(best_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            best_model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✓ Loaded from: {best_path}")
        else:
            best_model.load_state_dict(checkpoint)
            print(f"✓ Loaded from: {best_path}")
    else:
        print("⚠️  Best model checkpoint not found!")
        print("   Using same model as baseline for demonstration")
        best_model = baseline_model
    
    best_model = best_model.to(device)
    best_model.eval()
    
    return baseline_model, best_model


def analyze_gradcam(baseline_model, best_model, test_loader, cifar, results_dir):
    """Run Grad-CAM analysis."""
    print("\n" + "="*70)
    print("GRAD-CAM ANALYSIS")
    print("="*70)
    
    # Get sample images (focus on minority classes)
    print("\nSelecting samples from minority classes...")
    
    all_images = []
    all_labels = []
    
    minority_classes = [7, 8, 9]
    samples_per_class = 3
    
    for images, labels in test_loader:
        all_images.append(images)
        all_labels.append(labels)
        if len(all_images) > 10:  # Get enough samples
            break
    
    all_images = torch.cat(all_images, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    
    # Compare Grad-CAM
    print("\nGenerating Grad-CAM comparison...")
    compare_gradcam(
        baseline_model, best_model,
        all_images, all_labels, cifar.class_names,
        model1_name='Baseline',
        model2_name='Best Model',
        target_classes=minority_classes,
        num_samples=samples_per_class,
        save_path=results_dir / 'gradcam_comparison.png'
    )
    
    # Analyze attention quality for both models
    print("\n" + "-"*70)
    print("ATTENTION QUALITY: BASELINE")
    print("-"*70)
    
    baseline_stats = analyze_attention_quality(
        baseline_model,
        all_images[:50],
        all_labels[:50],
        cifar.class_names
    )
    
    print("\n" + "-"*70)
    print("ATTENTION QUALITY: BEST MODEL")
    print("-"*70)
    
    best_stats = analyze_attention_quality(
        best_model,
        all_images[:50],
        all_labels[:50],
        cifar.class_names
    )
    
    # Compare attention stats
    print("\n" + "="*70)
    print("ATTENTION QUALITY COMPARISON")
    print("="*70)
    
    print(f"\n{'Metric':<25} {'Baseline':<15} {'Best Model':<15} {'Change':<15}")
    print("-"*70)
    
    for metric in ['center_attention', 'edge_attention', 'peak_intensity', 'attention_spread']:
        baseline_val = baseline_stats[metric].mean()
        best_val = best_stats[metric].mean()
        change = best_val - baseline_val
        
        print(f"{metric:<25} {baseline_val:<15.4f} {best_val:<15.4f} {change:+15.4f}")
    
    print("-"*70)


def analyze_tsne(baseline_model, best_model, test_loader, cifar, results_dir, device='cuda'):
    """Run t-SNE analysis."""
    print("\n" + "="*70)
    print("t-SNE ANALYSIS")
    print("="*70)
    
    minority_classes = [7, 8, 9]
    
    # Compare t-SNE
    print("\nGenerating t-SNE comparison...")
    embeddings_baseline, embeddings_best = compare_tsne(
        baseline_model, best_model, test_loader,
        cifar.class_names,
        model1_name='Baseline',
        model2_name='Best Model',
        highlight_classes=minority_classes,
        max_samples=2000,
        device=device,
        save_path=results_dir / 'tsne_comparison.png'
    )
    
    # Extract features for cluster quality analysis
    print("\n" + "="*70)
    print("CLUSTER QUALITY ANALYSIS")
    print("="*70)
    
    print("\nExtracting features for detailed analysis...")
    features_baseline, labels_baseline, preds_baseline = extract_features(
        baseline_model, test_loader, device, max_samples=2000
    )
    
    features_best, labels_best, preds_best = extract_features(
        best_model, test_loader, device, max_samples=2000
    )
    
    # Analyze cluster quality
    print("\n" + "-"*70)
    print("CLUSTER QUALITY: BASELINE")
    print("-"*70)
    
    metrics_baseline = analyze_cluster_quality(
        features_baseline, labels_baseline, cifar.class_names
    )
    
    print("\n" + "-"*70)
    print("CLUSTER QUALITY: BEST MODEL")
    print("-"*70)
    
    metrics_best = analyze_cluster_quality(
        features_best, labels_best, cifar.class_names
    )
    
    # Compare metrics
    print("\n" + "="*70)
    print("CLUSTER QUALITY COMPARISON")
    print("="*70)
    
    print(f"\n{'Metric':<30} {'Baseline':<15} {'Best Model':<15} {'Improvement':<15}")
    print("-"*70)
    
    for metric in ['silhouette', 'calinski_harabasz']:
        baseline_val = metrics_baseline[metric]
        best_val = metrics_best[metric]
        improvement = best_val - baseline_val
        
        print(f"{metric:<30} {baseline_val:<15.4f} {best_val:<15.4f} {improvement:+15.4f}")
    
    print("-"*70)
    
    # Misclassification analysis
    print("\n" + "="*70)
    print("MISCLASSIFICATION ANALYSIS")
    print("="*70)
    
    print("\nBaseline model misclassifications...")
    visualize_misclassifications(
        embeddings_baseline, labels_baseline, preds_baseline,
        cifar.class_names,
        save_path=results_dir / 'misclassification_baseline.png'
    )
    
    print("\nBest model misclassifications...")
    visualize_misclassifications(
        embeddings_best, labels_best, preds_best,
        cifar.class_names,
        save_path=results_dir / 'misclassification_best.png'
    )
    
    # Per-class analysis
    print("\n" + "="*70)
    print("PER-CLASS ACCURACY ANALYSIS")
    print("="*70)
    
    print(f"\n{'Class':<10} {'Name':<15} {'Baseline Acc':<15} {'Best Acc':<15} {'Improvement':<15}")
    print("-"*70)
    
    for i, name in enumerate(cifar.class_names):
        mask_baseline = labels_baseline == i
        mask_best = labels_best == i
        
        if mask_baseline.sum() > 0:
            acc_baseline = (preds_baseline[mask_baseline] == labels_baseline[mask_baseline]).mean()
        else:
            acc_baseline = 0
        
        if mask_best.sum() > 0:
            acc_best = (preds_best[mask_best] == labels_best[mask_best]).mean()
        else:
            acc_best = 0
        
        improvement = acc_best - acc_baseline
        
        marker = "⭐" if i in minority_classes else ""
        print(f"{i:<10} {name:<15} {acc_baseline:<15.2%} {acc_best:<15.2%} {improvement:+15.2%} {marker}")
    
    print("-"*70)


def generate_summary_report(results_dir):
    """Generate summary report."""
    print("\n" + "="*70)
    print("GENERATING SUMMARY REPORT")
    print("="*70)
    
    summary = """
# Step 4.1: Qualitative Analysis - Summary Report

## 🎯 Objective
Visual analysis of model improvements, focusing on:
- Attention patterns (Grad-CAM)
- Feature space organization (t-SNE)
- Minority class performance

## 📊 Generated Visualizations

### 1. Grad-CAM Analysis
- **File:** `gradcam_comparison.png`
- **Shows:** Where models focus attention (object vs background)
- **Focus:** Minority classes (7, 8, 9)

**Key Questions:**
- Does best model focus more on objects?
- Are attention patterns more consistent?
- Do improvements show in minority class attention?

### 2. t-SNE Embeddings
- **File:** `tsne_comparison.png`
- **Shows:** Feature space organization
- **Highlights:** Minority class separation

**Key Metrics:**
- Cluster separation (Silhouette score)
- Cluster definition (Calinski-Harabasz score)
- Visual separation of minority classes

### 3. Misclassification Analysis
- **Files:** `misclassification_baseline.png`, `misclassification_best.png`
- **Shows:** Where models make errors in feature space

**Key Questions:**
- Are misclassifications clustered?
- Do minority classes have more errors?
- Does best model reduce confusion?

## 💡 What to Look For

### Grad-CAM (Good Signs)
✅ Focus on center/object (not edges/background)
✅ Consistent attention across similar images
✅ Less scattered attention for minority classes

### t-SNE (Good Signs)
✅ Higher silhouette score (>0.5)
✅ Clear cluster separation
✅ Minority classes form distinct clusters
✅ Fewer misclassifications at cluster boundaries

## 🎓 Interpretation Guide

### Attention Quality
- **High center/edge ratio (>1.5):** Model focuses on objects ✓
- **Low center/edge ratio (<1.0):** Model focuses on background ✗
- **High peak intensity:** Strong, focused attention
- **Low spread:** Consistent attention patterns

### Cluster Quality
- **Silhouette > 0.5:** Strong separation ✓
- **Silhouette > 0.3:** Moderate separation ⚠️
- **Silhouette < 0.3:** Weak separation ✗

## 📈 Expected Results

**Baseline Model:**
- Scattered attention, especially on minority classes
- Lower cluster quality metrics
- More misclassifications at boundaries
- Minority classes overlap with majorities

**Best Model:**
- Focused attention on objects
- Higher cluster quality metrics
- Clearer separation of minority classes
- Fewer boundary errors

## 🎯 Conclusions

Based on visualizations, assess:
1. **Did improvements come from better attention?**
2. **Are minority classes better separated?**
3. **Where are remaining failure modes?**
4. **What further improvements are possible?**

---

Generated by Step 4.1: Qualitative Analysis
"""
    
    report_path = results_dir / 'SUMMARY_REPORT.md'
    with open(report_path, 'w') as f:
        f.write(summary)
    
    print(f"\n✓ Summary report saved to: {report_path}")


def main():
    """Main experiment script."""
    print("\n" + "="*70)
    print("STEP 4.1: QUALITATIVE ANALYSIS")
    print("="*70)
    
    print("\nAnalysis Components:")
    print("  1. Grad-CAM visualizations (attention maps)")
    print("  2. t-SNE embeddings (feature space)")
    print("  3. Attention quality analysis")
    print("  4. Cluster quality metrics")
    print("  5. Misclassification analysis")
    
    print("\nEstimated time: 2-3 hours")
    print("="*70)
    
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n✓ Device: {device}")
    
    # Create results directory
    results_dir = Path('./step_4_1_results')
    results_dir.mkdir(exist_ok=True)
    print(f"✓ Results directory: {results_dir}")
    
    # Load data
    print("\n" + "-"*70)
    print("Loading CIFAR-10...")
    print("-"*70)
    
    cifar = ImbalancedCIFAR10(
        root='./data',
        imbalance_ratio=get_default_imbalance(),
        random_seed=42
    )
    
    cifar.print_statistics()
    
    _, test_loader = cifar.get_loaders(batch_size=128, num_workers=2)
    
    # Load models
    # TODO: Update these paths to your actual checkpoints!
    BASELINE_PATH = None  # Or path to baseline checkpoint
    BEST_PATH = './checkpoints/best_model.pth'  # Update this!
    
    print("\n" + "="*70)
    print("⚠️  IMPORTANT: Update model paths!")
    print("="*70)
    print(f"\nBaseline: {BASELINE_PATH if BASELINE_PATH else 'Fresh pretrained model'}")
    print(f"Best:     {BEST_PATH}")
    print("\n💡 To use your trained models, update BASELINE_PATH and BEST_PATH")
    print("   in the main() function of this script.")
    print("="*70)
    
    baseline_model, best_model = load_models(
        baseline_path=BASELINE_PATH,
        best_path=BEST_PATH,
        device=device
    )
    
    # Run analyses
    print("\n" + "="*70)
    print("RUNNING ANALYSES")
    print("="*70)
    
    # 1. Grad-CAM Analysis
    analyze_gradcam(baseline_model, best_model, test_loader, cifar, results_dir)
    
    # 2. t-SNE Analysis
    analyze_tsne(baseline_model, best_model, test_loader, cifar, results_dir, device)
    
    # 3. Generate summary report
    generate_summary_report(results_dir)
    
    # Final summary
    print("\n" + "="*70)
    print("✅ STEP 4.1 COMPLETE!")
    print("="*70)
    
    print("\n📁 Generated Files:")
    print(f"  - {results_dir}/gradcam_comparison.png")
    print(f"  - {results_dir}/tsne_comparison.png")
    print(f"  - {results_dir}/misclassification_baseline.png")
    print(f"  - {results_dir}/misclassification_best.png")
    print(f"  - {results_dir}/SUMMARY_REPORT.md")
    
    print("\n💡 Next Steps:")
    print("  1. Examine visualizations to understand improvements")
    print("  2. Check if best model has better attention patterns")
    print("  3. Verify minority classes are better separated")
    print("  4. Identify remaining failure modes")
    
    print("\n🎓 Key Insights to Look For:")
    print("  - Does best model focus on objects (not background)?")
    print("  - Are minority classes better clustered?")
    print("  - Where do models still make mistakes?")
    print("  - What patterns explain the improvements?")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
