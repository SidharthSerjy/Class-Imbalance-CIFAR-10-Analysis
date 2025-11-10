"""
Metrics module for imbalanced learning evaluation.

Provides comprehensive metrics tracking including:
- Overall and balanced accuracy
- Per-class precision, recall, F1
- Confusion matrix
- Frequency-accuracy correlation analysis
"""

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    precision_recall_fscore_support, confusion_matrix,
    classification_report
)
from scipy.stats import pearsonr, spearmanr
import matplotlib.pyplot as plt
import seaborn as sns


class ImbalanceMetrics:
    """
    Comprehensive metrics tracker for imbalanced classification.
    
    Tracks and computes:
    - Overall accuracy
    - Balanced accuracy (macro-average recall)
    - Per-class precision, recall, F1
    - Macro and weighted F1 scores
    - Confusion matrix
    - Frequency-accuracy correlation
    """
    
    def __init__(self, class_names, num_classes=10):
        """
        Initialize metrics tracker.
        
        Args:
            class_names (list): List of class names
            num_classes (int): Number of classes
        """
        self.class_names = class_names
        self.num_classes = num_classes
        self.reset()
    
    def reset(self):
        """Reset all predictions and labels."""
        self.all_predictions = []
        self.all_labels = []
    
    def update(self, predictions, labels):
        """
        Update metrics with new batch.
        
        Args:
            predictions (torch.Tensor): Predicted class indices [batch_size]
            labels (torch.Tensor): True class indices [batch_size]
        """
        # Convert to numpy
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()
        if isinstance(labels, torch.Tensor):
            labels = labels.cpu().numpy()
        
        self.all_predictions.extend(predictions)
        self.all_labels.extend(labels)
    
    def compute_metrics(self):
        """
        Compute all metrics.
        
        Returns:
            dict: Dictionary containing all computed metrics
        """
        if len(self.all_predictions) == 0:
            raise ValueError("No predictions to compute metrics from!")
        
        y_true = np.array(self.all_labels)
        y_pred = np.array(self.all_predictions)
        
        # Overall accuracy
        overall_acc = accuracy_score(y_true, y_pred)
        
        # Balanced accuracy (macro-average recall)
        balanced_acc = balanced_accuracy_score(y_true, y_pred)
        
        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            y_true, y_pred, average=None, zero_division=0
        )
        
        # Macro and weighted F1
        f1_macro = f1.mean()
        f1_weighted = np.average(f1, weights=support)
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        
        return {
            'overall_accuracy': overall_acc,
            'balanced_accuracy': balanced_acc,
            'per_class_precision': precision,
            'per_class_recall': recall,
            'per_class_f1': f1,
            'per_class_support': support,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
            'confusion_matrix': cm,
        }
    
    def get_per_class_accuracy(self):
        """
        Compute per-class accuracy (recall).
        
        Returns:
            np.ndarray: Per-class accuracies [num_classes]
        """
        metrics = self.compute_metrics()
        return metrics['per_class_recall']
    
    def print_classification_report(self):
        """Print detailed classification report."""
        y_true = np.array(self.all_labels)
        y_pred = np.array(self.all_predictions)
        
        print("\n" + "="*70)
        print("CLASSIFICATION REPORT")
        print("="*70)
        
        report = classification_report(
            y_true, y_pred,
            target_names=self.class_names,
            digits=4,
            zero_division=0
        )
        print(report)
    
    def summary_report(self, class_distribution=None):
        """
        Print summary of key metrics.
        
        Args:
            class_distribution (dict): Training class distribution (optional)
        """
        metrics = self.compute_metrics()
        
        print("\n" + "="*70)
        print("METRICS SUMMARY")
        print("="*70)
        
        print(f"\nOverall Accuracy:     {metrics['overall_accuracy']:.4f}")
        print(f"Balanced Accuracy:    {metrics['balanced_accuracy']:.4f}")
        print(f"F1 Score (Macro):     {metrics['f1_macro']:.4f}")
        print(f"F1 Score (Weighted):  {metrics['f1_weighted']:.4f}")
        
        print("\nPer-Class Performance:")
        print("-"*70)
        print(f"{'Class':<5} {'Name':<12} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<10}")
        print("-"*70)
        
        for i in range(self.num_classes):
            print(f"{i:<5} {self.class_names[i]:<12} "
                  f"{metrics['per_class_precision'][i]:<12.4f} "
                  f"{metrics['per_class_recall'][i]:<12.4f} "
                  f"{metrics['per_class_f1'][i]:<12.4f} "
                  f"{int(metrics['per_class_support'][i]):<10}")
        
        print("-"*70)
        
        # If class distribution provided, show correlation
        if class_distribution is not None:
            frequencies = np.array([class_distribution[i] for i in range(self.num_classes)])
            accuracies = metrics['per_class_recall']
            
            correlation, p_value = pearsonr(frequencies, accuracies)
            print(f"\nFrequency-Accuracy Correlation: {correlation:.4f} (p={p_value:.6f})")
            
            if correlation > 0.5:
                print("⚠️  Strong positive correlation detected!")
                print("    Model is biased towards frequent classes.")
    
    def plot_confusion_matrix(self, normalize=None, save_path=None):
        """
        Plot confusion matrix.
        
        Args:
            normalize (str): None, 'true', 'pred', or 'all'
            save_path (str): Path to save figure (optional)
        """
        metrics = self.compute_metrics()
        cm = metrics['confusion_matrix']
        
        # Normalize if requested
        if normalize == 'true':
            cm = cm.astype('float') / cm.sum(axis=1, keepdims=True)
            fmt = '.2f'
            title = 'Confusion Matrix (Normalized by True Label)'
        elif normalize == 'pred':
            cm = cm.astype('float') / cm.sum(axis=0, keepdims=True)
            fmt = '.2f'
            title = 'Confusion Matrix (Normalized by Prediction)'
        elif normalize == 'all':
            cm = cm.astype('float') / cm.sum()
            fmt = '.2f'
            title = 'Confusion Matrix (Normalized)'
        else:
            fmt = 'd'
            title = 'Confusion Matrix'
        
        # Plot
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm,
            annot=True,
            fmt=fmt,
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Count' if normalize is None else 'Proportion'}
        )
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.title(title)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"\n✓ Confusion matrix saved to: {save_path}")
        
        plt.show()
    
    def plot_per_class_accuracy(self, class_distribution=None, save_path=None):
        """
        Plot per-class accuracy (recall) with optional class frequencies.
        
        Args:
            class_distribution (dict): Training class distribution (optional)
            save_path (str): Path to save figure (optional)
        """
        metrics = self.compute_metrics()
        accuracies = metrics['per_class_recall']
        
        if class_distribution is not None:
            fig, axes = plt.subplots(2, 1, figsize=(12, 8))
            
            # Accuracy plot
            colors = ['red' if acc < 0.3 else 'orange' if acc < 0.6 else 'green' 
                     for acc in accuracies]
            axes[0].bar(range(self.num_classes), accuracies, color=colors, alpha=0.7)
            axes[0].axhline(y=accuracies.mean(), color='blue', linestyle='--', 
                           label=f'Mean: {accuracies.mean():.3f}')
            axes[0].set_ylabel('Accuracy (Recall)')
            axes[0].set_title('Per-Class Accuracy')
            axes[0].set_xticks(range(self.num_classes))
            axes[0].set_xticklabels(self.class_names, rotation=45, ha='right')
            axes[0].legend()
            axes[0].grid(axis='y', alpha=0.3)
            axes[0].set_ylim([0, 1])
            
            # Sample count plot
            counts = [class_distribution[i] for i in range(self.num_classes)]
            axes[1].bar(range(self.num_classes), counts, color='steelblue', alpha=0.7)
            axes[1].set_xlabel('Class')
            axes[1].set_ylabel('Training Samples')
            axes[1].set_title('Class Distribution (Training Set)')
            axes[1].set_xticks(range(self.num_classes))
            axes[1].set_xticklabels(self.class_names, rotation=45, ha='right')
            axes[1].grid(axis='y', alpha=0.3)
            
            plt.tight_layout()
        else:
            # Just accuracy plot
            plt.figure(figsize=(12, 5))
            colors = ['red' if acc < 0.3 else 'orange' if acc < 0.6 else 'green' 
                     for acc in accuracies]
            plt.bar(range(self.num_classes), accuracies, color=colors, alpha=0.7)
            plt.axhline(y=accuracies.mean(), color='blue', linestyle='--',
                       label=f'Mean: {accuracies.mean():.3f}')
            plt.xlabel('Class')
            plt.ylabel('Accuracy (Recall)')
            plt.title('Per-Class Accuracy')
            plt.xticks(range(self.num_classes), self.class_names, rotation=45, ha='right')
            plt.legend()
            plt.grid(axis='y', alpha=0.3)
            plt.ylim([0, 1])
            plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"\n✓ Per-class accuracy plot saved to: {save_path}")
        
        plt.show()
    
    def analyze_frequency_correlation(self, class_distribution, save_path=None):
        """
        Analyze correlation between class frequency and accuracy.
        
        Args:
            class_distribution (dict): Training class distribution
            save_path (str): Path to save figure (optional)
        
        Returns:
            tuple: (correlation, p_value)
        """
        frequencies = np.array([class_distribution[i] for i in range(self.num_classes)])
        accuracies = self.get_per_class_accuracy()
        
        # Compute correlations
        pearson_corr, pearson_p = pearsonr(frequencies, accuracies)
        spearman_corr, spearman_p = spearmanr(frequencies, accuracies)
        
        # Plot
        plt.figure(figsize=(10, 6))
        
        # Scatter plot
        colors = plt.cm.viridis(np.linspace(0, 1, self.num_classes))
        for i in range(self.num_classes):
            plt.scatter(frequencies[i], accuracies[i], 
                       color=colors[i], s=150, alpha=0.7,
                       label=self.class_names[i], edgecolors='black')
        
        # Regression line
        z = np.polyfit(frequencies, accuracies, 1)
        p = np.poly1d(z)
        x_line = np.linspace(frequencies.min(), frequencies.max(), 100)
        plt.plot(x_line, p(x_line), 'r--', linewidth=2, alpha=0.7,
                label=f'Linear Fit (ρ={pearson_corr:.3f})')
        
        plt.xlabel('Training Frequency (Number of Samples)', fontsize=12)
        plt.ylabel('Test Accuracy (Recall)', fontsize=12)
        plt.title('Frequency-Accuracy Correlation Analysis', fontsize=14)
        plt.grid(alpha=0.3)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        
        # Add statistics text
        textstr = f'Pearson ρ = {pearson_corr:.4f} (p={pearson_p:.6f})\n'
        textstr += f'Spearman ρ = {spearman_corr:.4f} (p={spearman_p:.6f})'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        plt.text(0.05, 0.95, textstr, transform=plt.gca().transAxes,
                fontsize=10, verticalalignment='top', bbox=props)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"\n✓ Frequency correlation plot saved to: {save_path}")
        
        plt.show()
        
        # Print results
        print("\n" + "="*70)
        print("FREQUENCY-ACCURACY CORRELATION ANALYSIS")
        print("="*70)
        print(f"\nPearson Correlation:  ρ = {pearson_corr:.4f} (p = {pearson_p:.6f})")
        print(f"Spearman Correlation: ρ = {spearman_corr:.4f} (p = {spearman_p:.6f})")
        
        if pearson_corr > 0.7:
            print("\n⚠️  STRONG POSITIVE CORRELATION!")
            print("    Model is heavily biased towards frequent classes.")
        elif pearson_corr > 0.4:
            print("\n⚠️  MODERATE POSITIVE CORRELATION")
            print("    Model shows some bias towards frequent classes.")
        else:
            print("\n✓ Low correlation - Model is relatively unbiased.")
        
        return pearson_corr, pearson_p


# Example usage
if __name__ == "__main__":
    # Simulate some predictions
    np.random.seed(42)
    num_samples = 1000
    num_classes = 10
    
    # Simulate imbalanced predictions (biased towards class 0)
    true_labels = np.random.randint(0, num_classes, num_samples)
    predictions = true_labels.copy()
    
    # Add bias: make predictions tend towards class 0
    bias_mask = np.random.rand(num_samples) < 0.3
    predictions[bias_mask] = 0
    
    # Create metrics tracker
    class_names = ['class_' + str(i) for i in range(num_classes)]
    metrics = ImbalanceMetrics(class_names, num_classes)
    
    # Update with predictions
    metrics.update(predictions, true_labels)
    
    # Compute and print metrics
    results = metrics.compute_metrics()
    metrics.print_classification_report()
    metrics.summary_report()
    
    # Plot confusion matrix
    metrics.plot_confusion_matrix(normalize='true')
