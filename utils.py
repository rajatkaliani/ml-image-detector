"""
Utility functions for the face detection project.
Includes plotting, metrics calculation, and helper functions.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os
import json
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


def calculate_accuracy(predictions: np.ndarray, targets: np.ndarray) -> float:
    """
    Calculate accuracy from predictions and targets.
    
    Args:
        predictions: Array of predicted labels
        targets: Array of true labels
    
    Returns:
        Accuracy as a percentage
    """
    correct = np.sum(predictions == targets)
    total = len(targets)
    return 100.0 * correct / total


def plot_training_curves(history: Dict, save_path: Optional[str] = None):
    """
    Plot training and validation curves.
    
    Args:
        history: Dictionary with training history
        save_path: Path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    epochs = range(1, len(history['train_losses']) + 1)
    
    # Loss curves
    axes[0, 0].plot(epochs, history['train_losses'], 'b-', label='Training Loss')
    axes[0, 0].plot(epochs, history['val_losses'], 'r-', label='Validation Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Accuracy curves
    axes[0, 1].plot(epochs, history['train_accuracies'], 'b-', label='Training Accuracy')
    axes[0, 1].plot(epochs, history['val_accuracies'], 'r-', label='Validation Accuracy')
    axes[0, 1].set_title('Training and Validation Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Learning rate curve
    axes[1, 0].plot(epochs, history['learning_rates'], 'g-', label='Learning Rate')
    axes[1, 0].set_title('Learning Rate Schedule')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Learning Rate')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    axes[1, 0].set_yscale('log')
    
    # Loss difference (overfitting indicator)
    loss_diff = np.array(history['val_losses']) - np.array(history['train_losses'])
    axes[1, 1].plot(epochs, loss_diff, 'purple', label='Val Loss - Train Loss')
    axes[1, 1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    axes[1, 1].set_title('Overfitting Indicator')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Loss Difference')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Training curves saved to: {save_path}")
    
    plt.show()


def plot_sample_predictions(model: torch.nn.Module,
                          data_loader,
                          device: torch.device,
                          num_samples: int = 8,
                          class_names: List[str] = ['Real', 'Fake'],
                          save_path: Optional[str] = None):
    """
    Plot sample predictions with ground truth labels.
    
    Args:
        model: Trained model
        data_loader: Data loader to get samples from
        device: Device to run inference on
        num_samples: Number of samples to display
        class_names: List of class names
        save_path: Path to save the plot
    """
    model.eval()
    
    # Get a batch of data
    data_iter = iter(data_loader)
    images, labels = next(data_iter)
    
    # Move to device
    images = images.to(device)
    labels = labels.to(device)
    
    # Get predictions
    with torch.no_grad():
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        probabilities = torch.softmax(outputs, dim=1)
    
    # Convert to CPU for plotting
    images = images.cpu()
    labels = labels.cpu()
    predicted = predicted.cpu()
    probabilities = probabilities.cpu()
    
    # Create subplot
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.ravel()
    
    for i in range(min(num_samples, len(images))):
        # Denormalize image for display
        img = images[i]
        img = img * torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        img = img + torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        img = torch.clamp(img, 0, 1)
        img = img.permute(1, 2, 0)
        
        # Plot image
        axes[i].imshow(img)
        
        # Set title with prediction and confidence
        true_label = class_names[labels[i]]
        pred_label = class_names[predicted[i]]
        confidence = probabilities[i][predicted[i]] * 100
        
        color = 'green' if labels[i] == predicted[i] else 'red'
        axes[i].set_title(f'True: {true_label}\nPred: {pred_label}\nConf: {confidence:.1f}%',
                         color=color)
        axes[i].axis('off')
    
    # Hide unused subplots
    for i in range(num_samples, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Sample predictions saved to: {save_path}")
    
    plt.show()


def save_training_metrics(history: Dict, save_path: str):
    """
    Save training metrics to JSON file.
    
    Args:
        history: Dictionary with training history
        save_path: Path to save the metrics
    """
    # Convert numpy arrays to lists for JSON serialization
    metrics = {}
    for key, value in history.items():
        if isinstance(value, np.ndarray):
            metrics[key] = value.tolist()
        else:
            metrics[key] = value
    
    with open(save_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"Training metrics saved to: {save_path}")


def load_training_metrics(load_path: str) -> Dict:
    """
    Load training metrics from JSON file.
    
    Args:
        load_path: Path to load metrics from
    
    Returns:
        Dictionary with training history
    """
    with open(load_path, 'r') as f:
        metrics = json.load(f)
    
    logger.info(f"Training metrics loaded from: {load_path}")
    return metrics


def get_device_info() -> Dict:
    """
    Get information about available devices.
    
    Returns:
        Dictionary with device information
    """
    device_info = {
        'cuda_available': torch.cuda.is_available(),
        'device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'current_device': torch.cuda.current_device() if torch.cuda.is_available() else None,
        'device_name': torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        'cuda_version': torch.version.cuda if torch.cuda.is_available() else None,
        'pytorch_version': torch.__version__
    }
    
    return device_info


def print_device_info():
    """Print device information."""
    info = get_device_info()
    
    print("="*50)
    print("DEVICE INFORMATION")
    print("="*50)
    print(f"PyTorch Version: {info['pytorch_version']}")
    print(f"CUDA Available: {info['cuda_available']}")
    
    if info['cuda_available']:
        print(f"CUDA Version: {info['cuda_version']}")
        print(f"Device Count: {info['device_count']}")
        print(f"Current Device: {info['current_device']}")
        print(f"Device Name: {info['device_name']}")
    else:
        print("Using CPU")
    print("="*50)


def create_directory_structure(base_dir: str):
    """
    Create the standard directory structure for the project.
    
    Args:
        base_dir: Base directory for the project
    """
    directories = [
        'checkpoints',
        'logs',
        'evaluation_plots',
        'results',
        'data',
        'models'
    ]
    
    for directory in directories:
        dir_path = os.path.join(base_dir, directory)
        os.makedirs(dir_path, exist_ok=True)
        logger.info(f"Created directory: {dir_path}")


def set_random_seeds(seed: int = 42):
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    logger.info(f"Random seeds set to: {seed}")


def format_time(seconds: float) -> str:
    """
    Format time in seconds to human-readable format.
    
    Args:
        seconds: Time in seconds
    
    Returns:
        Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.2f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.2f}h"


def calculate_model_size(model: torch.nn.Module) -> Dict:
    """
    Calculate model size in different units.
    
    Args:
        model: PyTorch model
    
    Returns:
        Dictionary with size information
    """
    param_count = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Estimate model size in MB (assuming float32)
    model_size_mb = param_count * 4 / (1024 * 1024)
    
    return {
        'total_parameters': param_count,
        'trainable_parameters': trainable_params,
        'frozen_parameters': param_count - trainable_params,
        'model_size_mb': model_size_mb
    }


def print_model_summary(model: torch.nn.Module):
    """
    Print a summary of the model.
    
    Args:
        model: PyTorch model
    """
    size_info = calculate_model_size(model)
    
    print("="*50)
    print("MODEL SUMMARY")
    print("="*50)
    print(f"Total Parameters: {size_info['total_parameters']:,}")
    print(f"Trainable Parameters: {size_info['trainable_parameters']:,}")
    print(f"Frozen Parameters: {size_info['frozen_parameters']:,}")
    print(f"Model Size: {size_info['model_size_mb']:.2f} MB")
    print("="*50)


def plot_class_distribution(data_loader, class_names: List[str] = ['Real', 'Fake'], 
                          save_path: Optional[str] = None):
    """
    Plot the distribution of classes in the dataset.
    
    Args:
        data_loader: Data loader to analyze
        class_names: List of class names
        save_path: Path to save the plot
    """
    class_counts = [0] * len(class_names)
    
    for _, labels in data_loader:
        for label in labels:
            class_counts[label] += 1
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(class_names, class_counts, color=['skyblue', 'lightcoral'])
    
    # Add value labels on bars
    for bar, count in zip(bars, class_counts):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(class_counts)*0.01,
                f'{count:,}', ha='center', va='bottom')
    
    plt.title('Class Distribution in Dataset')
    plt.xlabel('Class')
    plt.ylabel('Number of Samples')
    plt.grid(axis='y', alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Class distribution plot saved to: {save_path}")
    
    plt.show()
    
    return dict(zip(class_names, class_counts))


if __name__ == "__main__":
    # Example usage
    print_device_info()
    
    # Example training history
    example_history = {
        'train_losses': [0.8, 0.6, 0.5, 0.4, 0.3],
        'val_losses': [0.9, 0.7, 0.6, 0.5, 0.4],
        'train_accuracies': [60, 70, 80, 85, 90],
        'val_accuracies': [55, 65, 75, 80, 85],
        'learning_rates': [1e-4, 1e-4, 5e-5, 5e-5, 2.5e-5]
    }
    
    # Plot training curves
    plot_training_curves(example_history)
    
    # Test accuracy calculation
    predictions = np.array([0, 1, 0, 1, 0])
    targets = np.array([0, 1, 1, 1, 0])
    accuracy = calculate_accuracy(predictions, targets)
    print(f"Test accuracy: {accuracy:.2f}%")
