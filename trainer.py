"""
Training utilities for imbalanced learning experiments.

Provides:
- Flexible training loop with progress bars
- Automatic checkpointing (best and last)
- History tracking and logging
- Resume from checkpoint
- Learning rate scheduling
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import (
    CosineAnnealingLR, StepLR, ReduceLROnPlateau, MultiStepLR
)
from tqdm import tqdm
import json
import os
from pathlib import Path


def create_optimizer(model, optimizer_name='adamw', **kwargs):
    """
    Create optimizer.
    
    Args:
        model (nn.Module): Model to optimize
        optimizer_name (str): 'sgd', 'adam', or 'adamw'
        **kwargs: Optimizer-specific arguments
    
    Returns:
        torch.optim.Optimizer: Optimizer
    """
    if optimizer_name.lower() == 'sgd':
        optimizer = optim.SGD(
            model.parameters(),
            lr=kwargs.get('lr', 0.1),
            momentum=kwargs.get('momentum', 0.9),
            weight_decay=kwargs.get('weight_decay', 1e-4),
            nesterov=kwargs.get('nesterov', True)
        )
    
    elif optimizer_name.lower() == 'adam':
        optimizer = optim.Adam(
            model.parameters(),
            lr=kwargs.get('lr', 1e-3),
            weight_decay=kwargs.get('weight_decay', 1e-4),
            betas=kwargs.get('betas', (0.9, 0.999))
        )
    
    elif optimizer_name.lower() == 'adamw':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=kwargs.get('lr', 1e-3),
            weight_decay=kwargs.get('weight_decay', 1e-4),
            betas=kwargs.get('betas', (0.9, 0.999))
        )
    
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    return optimizer


def create_scheduler(optimizer, scheduler_name='cosine', **kwargs):
    """
    Create learning rate scheduler.
    
    Args:
        optimizer (Optimizer): Optimizer
        scheduler_name (str): 'cosine', 'step', 'multistep', or 'plateau'
        **kwargs: Scheduler-specific arguments
    
    Returns:
        torch.optim.lr_scheduler: Scheduler
    """
    if scheduler_name.lower() == 'cosine':
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=kwargs.get('num_epochs', 100),
            eta_min=kwargs.get('eta_min', 1e-6)
        )
    
    elif scheduler_name.lower() == 'step':
        scheduler = StepLR(
            optimizer,
            step_size=kwargs.get('step_size', 30),
            gamma=kwargs.get('gamma', 0.1)
        )
    
    elif scheduler_name.lower() == 'multistep':
        scheduler = MultiStepLR(
            optimizer,
            milestones=kwargs.get('milestones', [30, 60, 90]),
            gamma=kwargs.get('gamma', 0.1)
        )
    
    elif scheduler_name.lower() == 'plateau':
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='max',  # For accuracy
            factor=kwargs.get('factor', 0.1),
            patience=kwargs.get('patience', 10),
            verbose=True
        )
    
    elif scheduler_name.lower() == 'none':
        scheduler = None
    
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_name}")
    
    return scheduler


class Trainer:
    """
    Flexible trainer for imbalanced learning experiments.
    
    Features:
    - Progress bars with tqdm
    - Automatic checkpointing (best and last)
    - History tracking
    - Resume from checkpoint
    - Integrated metrics evaluation
    """
    
    def __init__(
        self,
        model,
        train_loader,
        test_loader,
        criterion,
        optimizer,
        scheduler=None,
        device='cuda',
        metrics_tracker=None,
        save_dir='./checkpoints',
        experiment_name='experiment'
    ):
        """
        Initialize trainer.
        
        Args:
            model (nn.Module): Model to train
            train_loader (DataLoader): Training data loader
            test_loader (DataLoader): Test data loader
            criterion (nn.Module): Loss function
            optimizer (Optimizer): Optimizer
            scheduler (Scheduler): Learning rate scheduler (optional)
            device (str): Device to use
            metrics_tracker (ImbalanceMetrics): Metrics tracker (optional)
            save_dir (str): Directory to save checkpoints
            experiment_name (str): Name of experiment
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.metrics_tracker = metrics_tracker
        
        # Setup save directory
        self.save_dir = Path(save_dir) / experiment_name
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # History tracking
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'test_loss': [],
            'test_acc': [],
            'test_balanced_acc': [],
            'learning_rates': []
        }
        
        # Best model tracking
        self.best_balanced_acc = 0.0
        self.best_epoch = 0
    
    def train_epoch(self):
        """
        Train for one epoch.
        
        Returns:
            tuple: (average_loss, accuracy)
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc='Training', leave=False)
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.0 * correct / total:.2f}%'
            })
        
        avg_loss = total_loss / total
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    @torch.no_grad()
    def evaluate(self):
        """
        Evaluate on test set.
        
        Returns:
            tuple: (average_loss, accuracy, balanced_accuracy)
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        # Reset metrics tracker if provided
        if self.metrics_tracker is not None:
            self.metrics_tracker.reset()
        
        pbar = tqdm(self.test_loader, desc='Evaluating', leave=False)
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # Statistics
            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # Update metrics tracker
            if self.metrics_tracker is not None:
                self.metrics_tracker.update(predicted, labels)
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.0 * correct / total:.2f}%'
            })
        
        avg_loss = total_loss / total
        accuracy = correct / total
        
        # Get balanced accuracy if metrics tracker provided
        balanced_acc = None
        if self.metrics_tracker is not None:
            metrics = self.metrics_tracker.compute_metrics()
            balanced_acc = metrics['balanced_accuracy']
        
        return avg_loss, accuracy, balanced_acc
    
    def train(self, num_epochs, resume_from=None):
        """
        Train for multiple epochs.
        
        Args:
            num_epochs (int): Number of epochs to train
            resume_from (str): Path to checkpoint to resume from (optional)
        
        Returns:
            dict: Training history
        """
        start_epoch = 0
        
        # Resume from checkpoint if provided
        if resume_from is not None:
            start_epoch = self.load_checkpoint(resume_from)
            print(f"✓ Resumed from epoch {start_epoch}")
        
        print(f"\n{'='*70}")
        print(f"Training for {num_epochs} epochs")
        print(f"{'='*70}\n")
        
        for epoch in range(start_epoch, num_epochs):
            print(f"Epoch {epoch+1}/{num_epochs}")
            print("-" * 70)
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Evaluate
            test_loss, test_acc, test_balanced_acc = self.evaluate()
            
            # Learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['test_loss'].append(test_loss)
            self.history['test_acc'].append(test_acc)
            if test_balanced_acc is not None:
                self.history['test_balanced_acc'].append(test_balanced_acc)
            self.history['learning_rates'].append(current_lr)
            
            # Print epoch summary
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"Test Loss:  {test_loss:.4f} | Test Acc:  {test_acc:.4f}", end="")
            if test_balanced_acc is not None:
                print(f" | Balanced Acc: {test_balanced_acc:.4f}")
            else:
                print()
            print(f"Learning Rate: {current_lr:.6f}")
            
            # Save best model
            if test_balanced_acc is not None:
                if test_balanced_acc > self.best_balanced_acc:
                    self.best_balanced_acc = test_balanced_acc
                    self.best_epoch = epoch + 1
                    self.save_checkpoint(epoch + 1, is_best=True)
                    print(f"✓ New best model! (Balanced Acc: {test_balanced_acc:.4f})")
            else:
                if test_acc > self.best_balanced_acc:
                    self.best_balanced_acc = test_acc
                    self.best_epoch = epoch + 1
                    self.save_checkpoint(epoch + 1, is_best=True)
                    print(f"✓ New best model! (Acc: {test_acc:.4f})")
            
            # Save last checkpoint
            self.save_checkpoint(epoch + 1, is_best=False)
            
            # Update scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, ReduceLROnPlateau):
                    metric = test_balanced_acc if test_balanced_acc is not None else test_acc
                    self.scheduler.step(metric)
                else:
                    self.scheduler.step()
            
            print()
        
        print(f"{'='*70}")
        print(f"Training Complete!")
        print(f"Best Epoch: {self.best_epoch} | Best Balanced Acc: {self.best_balanced_acc:.4f}")
        print(f"{'='*70}\n")
        
        return self.history
    
    def save_checkpoint(self, epoch, is_best=False):
        """
        Save checkpoint.
        
        Args:
            epoch (int): Current epoch
            is_best (bool): Whether this is the best model
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
            'best_balanced_acc': self.best_balanced_acc,
            'best_epoch': self.best_epoch
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # Save checkpoint
        if is_best:
            path = self.save_dir / 'best_checkpoint.pth'
        else:
            path = self.save_dir / 'last_checkpoint.pth'
        
        torch.save(checkpoint, path)
        
        # Also save history as JSON
        history_path = self.save_dir / 'history.json'
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)
    
    def load_checkpoint(self, checkpoint_path):
        """
        Load checkpoint.
        
        Args:
            checkpoint_path (str): Path to checkpoint
        
        Returns:
            int: Epoch to resume from
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint['history']
        self.best_balanced_acc = checkpoint['best_balanced_acc']
        self.best_epoch = checkpoint['best_epoch']
        
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        return checkpoint['epoch']


# Example usage
if __name__ == "__main__":
    import sys
    sys.path.append('.')
    
    from data_utils import ImbalancedCIFAR10, get_default_imbalance
    from models import ResNet18CIFAR
    from metrics import ImbalanceMetrics
    
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Data
    cifar = ImbalancedCIFAR10(imbalance_ratio=get_default_imbalance())
    train_loader, test_loader = cifar.get_loaders(batch_size=128)
    
    # Model
    model = ResNet18CIFAR(num_classes=10, pretrained=True)
    
    # Training components
    criterion = nn.CrossEntropyLoss()
    optimizer = create_optimizer(model, 'adamw', lr=1e-3)
    scheduler = create_scheduler(optimizer, 'cosine', num_epochs=5)
    
    # Metrics
    metrics = ImbalanceMetrics(cifar.class_names)
    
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
        experiment_name='test_trainer'
    )
    
    # Train
    history = trainer.train(num_epochs=2)
    
    print("\n✓ Trainer test complete!")
