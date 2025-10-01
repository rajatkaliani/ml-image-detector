"""
Training module for real vs fake face detection.
Includes training loop, validation, early stopping, and model saving.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import os
import time
from typing import Dict, List, Tuple, Optional
import logging
from google.cloud import storage

from model import FaceDetectorModel, count_parameters
from utils import calculate_accuracy, plot_training_curves, save_training_metrics

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Early stopping utility to prevent overfitting."""
    
    def __init__(self, patience: int = 7, min_delta: float = 0.0, restore_best_weights: bool = True):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as an improvement
            restore_best_weights: Whether to restore best weights when stopping
        """
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = None
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        """
        Check if training should stop.
        
        Args:
            val_loss: Current validation loss
            model: Model to potentially save weights from
        
        Returns:
            True if training should stop, False otherwise
        """
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.save_checkpoint(model)
        else:
            self.counter += 1
            
        if self.counter >= self.patience:
            if self.restore_best_weights:
                model.load_state_dict(self.best_weights)
            return True
        return False
    
    def save_checkpoint(self, model: nn.Module):
        """Save model weights."""
        self.best_weights = model.state_dict().copy()


class Trainer:
    """Main trainer class for the face detection model."""
    
    def __init__(self,
                 model: nn.Module,
                 train_loader,
                 val_loader,
                 device: torch.device,
                 learning_rate: float = 1e-4,
                 weight_decay: float = 1e-4,
                 scheduler_patience: int = 5,
                 early_stopping_patience: int = 10,
                 log_dir: str = 'logs',
                 save_dir: str = 'checkpoints'):
        """
        Initialize the trainer.
        
        Args:
            model: PyTorch model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            device: Device to train on
            learning_rate: Learning rate for optimizer
            weight_decay: Weight decay for optimizer
            scheduler_patience: Patience for learning rate scheduler
            early_stopping_patience: Patience for early stopping
            log_dir: Directory for tensorboard logs
            save_dir: Directory for model checkpoints
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Loss and optimizer
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.5,
            patience=scheduler_patience,
            verbose=True
        )
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=early_stopping_patience,
            min_delta=1e-4,
            restore_best_weights=True
        )
        
        # Logging and saving
        self.log_dir = log_dir
        self.save_dir = save_dir
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(save_dir, exist_ok=True)
        
        self.writer = SummaryWriter(log_dir)
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        self.learning_rates = []
        
        logger.info(f"Trainer initialized on device: {device}")
        logger.info(f"Model parameters: {count_parameters(model)}")
    
    def train_epoch(self) -> Tuple[float, float]:
        """
        Train for one epoch.
        
        Returns:
            Tuple of (average_loss, accuracy)
        """
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(self.train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            output = self.model(data)
            loss = self.criterion(output, target)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
            
            # Log batch progress
            if batch_idx % 100 == 0:
                logger.info(f'Batch {batch_idx}/{len(self.train_loader)}, '
                          f'Loss: {loss.item():.4f}, '
                          f'Acc: {100. * correct / total:.2f}%')
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate_epoch(self) -> Tuple[float, float]:
        """
        Validate for one epoch.
        
        Returns:
            Tuple of (average_loss, accuracy)
        """
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in self.val_loader:
                data, target = data.to(self.device), target.to(self.device)
                
                output = self.model(data)
                loss = self.criterion(output, target)
                
                running_loss += loss.item()
                _, predicted = torch.max(output.data, 1)
                total += target.size(0)
                correct += (predicted == target).sum().item()
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def train(self, num_epochs: int = 100) -> Dict:
        """
        Main training loop.
        
        Args:
            num_epochs: Maximum number of epochs to train
        
        Returns:
            Dictionary with training history
        """
        logger.info(f"Starting training for {num_epochs} epochs")
        start_time = time.time()
        
        for epoch in range(num_epochs):
            epoch_start_time = time.time()
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_loss, val_acc = self.validate_epoch()
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Record metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            self.learning_rates.append(current_lr)
            
            # Log to tensorboard
            self.writer.add_scalar('Loss/Train', train_loss, epoch)
            self.writer.add_scalar('Loss/Validation', val_loss, epoch)
            self.writer.add_scalar('Accuracy/Train', train_acc, epoch)
            self.writer.add_scalar('Accuracy/Validation', val_acc, epoch)
            self.writer.add_scalar('Learning_Rate', current_lr, epoch)
            
            # Log epoch results
            epoch_time = time.time() - epoch_start_time
            logger.info(f'Epoch {epoch+1}/{num_epochs}: '
                       f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, '
                       f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, '
                       f'LR: {current_lr:.6f}, Time: {epoch_time:.2f}s')
            
            # Save checkpoint
            if epoch % 10 == 0:
                self.save_checkpoint(epoch, val_loss, val_acc)
            
            # Early stopping
            if self.early_stopping(val_loss, self.model):
                logger.info(f"Early stopping triggered at epoch {epoch+1}")
                break
        
        total_time = time.time() - start_time
        logger.info(f"Training completed in {total_time:.2f} seconds")
        
        # Save final model
        self.save_checkpoint(epoch, val_loss, val_acc, is_final=True)
        
        # Close tensorboard writer
        self.writer.close()
        
        # Return training history
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_accuracies,
            'val_accuracies': self.val_accuracies,
            'learning_rates': self.learning_rates,
            'total_epochs': len(self.train_losses),
            'total_time': total_time
        }
    
    def save_checkpoint(self, epoch: int, val_loss: float, val_acc: float, is_final: bool = False):
        """
        Save model checkpoint.
        
        Args:
            epoch: Current epoch number
            val_loss: Validation loss
            val_acc: Validation accuracy
            is_final: Whether this is the final checkpoint
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'val_acc': val_acc,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_accuracies,
            'val_accuracies': self.val_accuracies,
            'learning_rates': self.learning_rates
        }
        
        if is_final:
            filename = os.path.join(self.save_dir, 'final_model.pth')
        else:
            filename = os.path.join(self.save_dir, f'checkpoint_epoch_{epoch}.pth')
        
        torch.save(checkpoint, filename)
        logger.info(f"Checkpoint saved: {filename}")
    
    def save_to_gcs(self, gcs_bucket: str, gcs_path: str):
        """
        Save the best model to Google Cloud Storage.
        
        Args:
            gcs_bucket: GCS bucket name
            gcs_path: GCS path to save the model
        """
        try:
            client = storage.Client()
            bucket = client.bucket(gcs_bucket)
            
            # Save model state dict
            model_path = os.path.join(self.save_dir, 'final_model.pth')
            blob = bucket.blob(f"{gcs_path}/face_detector.pth")
            blob.upload_from_filename(model_path)
            
            logger.info(f"Model saved to GCS: gs://{gcs_bucket}/{gcs_path}/face_detector.pth")
            
        except Exception as e:
            logger.error(f"Failed to save model to GCS: {e}")
            raise


def load_checkpoint(model: nn.Module, checkpoint_path: str, device: torch.device) -> Dict:
    """
    Load model from checkpoint.
    
    Args:
        model: Model to load weights into
        checkpoint_path: Path to checkpoint file
        device: Device to load model on
    
    Returns:
        Dictionary with checkpoint information
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    logger.info(f"Model loaded from checkpoint: {checkpoint_path}")
    logger.info(f"Epoch: {checkpoint['epoch']}, Val Loss: {checkpoint['val_loss']:.4f}, "
               f"Val Acc: {checkpoint['val_acc']:.2f}%")
    
    return checkpoint


if __name__ == "__main__":
    # Example usage
    from dataset import create_data_loaders
    from model import create_model
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create data loaders
    data_path = "data_faces/real_vs_fake/real-vs-fake"
    train_loader, val_loader, test_loader = create_data_loaders(
        data_path=data_path,
        batch_size=32,
        num_workers=4
    )
    
    # Create model
    model = create_model('resnet50', num_classes=2, pretrained=True, freeze_backbone=False)
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=1e-4,
        early_stopping_patience=10
    )
    
    # Train model
    history = trainer.train(num_epochs=50)
    
    print("Training completed!")
    print(f"Final validation accuracy: {history['val_accuracies'][-1]:.2f}%")
