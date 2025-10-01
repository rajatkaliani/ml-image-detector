"""
Evaluation module for real vs fake face detection.
Includes test set evaluation, metrics calculation, and model loading from GCS.
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from typing import Dict, List, Tuple, Optional
import logging
from google.cloud import storage
import os

from model import create_model, count_parameters
from utils import calculate_accuracy

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Class for evaluating trained models."""
    
    def __init__(self, model: nn.Module, device: torch.device):
        """
        Initialize the evaluator.
        
        Args:
            model: Trained PyTorch model
            device: Device to run evaluation on
        """
        self.model = model.to(device)
        self.device = device
        self.model.eval()
        
        logger.info(f"Model evaluator initialized on device: {device}")
        logger.info(f"Model parameters: {count_parameters(model)}")
    
    def evaluate_test_set(self, test_loader) -> Dict:
        """
        Evaluate model on test set.
        
        Args:
            test_loader: Test data loader
        
        Returns:
            Dictionary with evaluation metrics
        """
        logger.info("Starting test set evaluation...")
        
        all_predictions = []
        all_targets = []
        all_probabilities = []
        test_loss = 0.0
        
        criterion = nn.CrossEntropyLoss()
        
        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(test_loader):
                data, target = data.to(self.device), target.to(self.device)
                
                # Forward pass
                output = self.model(data)
                loss = criterion(output, target)
                test_loss += loss.item()
                
                # Get predictions and probabilities
                probabilities = torch.softmax(output, dim=1)
                _, predicted = torch.max(output, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
                
                if batch_idx % 100 == 0:
                    logger.info(f'Evaluated batch {batch_idx}/{len(test_loader)}')
        
        # Convert to numpy arrays
        all_predictions = np.array(all_predictions)
        all_targets = np.array(all_targets)
        all_probabilities = np.array(all_probabilities)
        
        # Calculate metrics
        test_loss /= len(test_loader)
        test_accuracy = calculate_accuracy(all_predictions, all_targets)
        
        # Classification report
        class_names = ['Real', 'Fake']
        report = classification_report(
            all_targets, all_predictions, 
            target_names=class_names, 
            output_dict=True
        )
        
        # Confusion matrix
        cm = confusion_matrix(all_targets, all_predictions)
        
        # ROC AUC
        roc_auc = roc_auc_score(all_targets, all_probabilities[:, 1])
        
        # ROC curve
        fpr, tpr, _ = roc_curve(all_targets, all_probabilities[:, 1])
        
        results = {
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'predictions': all_predictions,
            'targets': all_targets,
            'probabilities': all_probabilities,
            'classification_report': report,
            'confusion_matrix': cm,
            'roc_auc': roc_auc,
            'roc_curve': (fpr, tpr),
            'class_names': class_names
        }
        
        logger.info(f"Test evaluation completed:")
        logger.info(f"Test Loss: {test_loss:.4f}")
        logger.info(f"Test Accuracy: {test_accuracy:.2f}%")
        logger.info(f"ROC AUC: {roc_auc:.4f}")
        
        return results
    
    def plot_confusion_matrix(self, results: Dict, save_path: Optional[str] = None):
        """
        Plot confusion matrix.
        
        Args:
            results: Results from evaluate_test_set
            save_path: Path to save the plot
        """
        cm = results['confusion_matrix']
        class_names = results['class_names']
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to: {save_path}")
        
        plt.show()
    
    def plot_roc_curve(self, results: Dict, save_path: Optional[str] = None):
        """
        Plot ROC curve.
        
        Args:
            results: Results from evaluate_test_set
            save_path: Path to save the plot
        """
        fpr, tpr = results['roc_curve']
        roc_auc = results['roc_auc']
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC curve saved to: {save_path}")
        
        plt.show()
    
    def print_detailed_report(self, results: Dict):
        """
        Print detailed evaluation report.
        
        Args:
            results: Results from evaluate_test_set
        """
        print("\n" + "="*50)
        print("DETAILED EVALUATION REPORT")
        print("="*50)
        
        print(f"\nTest Loss: {results['test_loss']:.4f}")
        print(f"Test Accuracy: {results['test_accuracy']:.2f}%")
        print(f"ROC AUC: {results['roc_auc']:.4f}")
        
        print("\nClassification Report:")
        print(classification_report(
            results['targets'], 
            results['predictions'], 
            target_names=results['class_names']
        ))
        
        print("\nConfusion Matrix:")
        print(results['confusion_matrix'])
        
        # Per-class accuracy
        cm = results['confusion_matrix']
        for i, class_name in enumerate(results['class_names']):
            class_accuracy = cm[i, i] / cm[i, :].sum()
            print(f"{class_name} Accuracy: {class_accuracy:.4f}")


def load_model_from_checkpoint(checkpoint_path: str, 
                              model_type: str = 'resnet50',
                              device: torch.device = None) -> nn.Module:
    """
    Load model from checkpoint file.
    
    Args:
        checkpoint_path: Path to checkpoint file
        model_type: Type of model to create
        device: Device to load model on
    
    Returns:
        Loaded model
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create model
    model = create_model(model_type, num_classes=2, pretrained=False)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    logger.info(f"Model loaded from checkpoint: {checkpoint_path}")
    logger.info(f"Epoch: {checkpoint['epoch']}, Val Loss: {checkpoint['val_loss']:.4f}, "
               f"Val Acc: {checkpoint['val_acc']:.2f}%")
    
    return model


def load_model_from_gcs(gcs_bucket: str, 
                       gcs_path: str,
                       model_type: str = 'resnet50',
                       device: torch.device = None,
                       local_path: str = 'temp_model.pth') -> nn.Module:
    """
    Load model from Google Cloud Storage.
    
    Args:
        gcs_bucket: GCS bucket name
        gcs_path: GCS path to model file
        model_type: Type of model to create
        device: Device to load model on
        local_path: Local path to temporarily save the model
    
    Returns:
        Loaded model
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    try:
        # Download model from GCS
        client = storage.Client()
        bucket = client.bucket(gcs_bucket)
        blob = bucket.blob(gcs_path)
        blob.download_to_filename(local_path)
        
        logger.info(f"Model downloaded from GCS: gs://{gcs_bucket}/{gcs_path}")
        
        # Load model
        model = load_model_from_checkpoint(local_path, model_type, device)
        
        # Clean up temporary file
        os.remove(local_path)
        
        return model
        
    except Exception as e:
        logger.error(f"Failed to load model from GCS: {e}")
        raise


def evaluate_model_performance(model_path: str,
                             test_loader,
                             model_type: str = 'resnet50',
                             device: torch.device = None,
                             save_plots: bool = True,
                             plot_dir: str = 'evaluation_plots') -> Dict:
    """
    Complete evaluation pipeline.
    
    Args:
        model_path: Path to model checkpoint or GCS path
        test_loader: Test data loader
        model_type: Type of model
        device: Device to run evaluation on
        save_plots: Whether to save evaluation plots
        plot_dir: Directory to save plots
    
    Returns:
        Dictionary with evaluation results
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    if model_path.startswith('gs://'):
        # Parse GCS path
        gcs_path = model_path[5:]  # Remove 'gs://'
        bucket_name, model_file = gcs_path.split('/', 1)
        model = load_model_from_gcs(bucket_name, model_file, model_type, device)
    else:
        model = load_model_from_checkpoint(model_path, model_type, device)
    
    # Create evaluator
    evaluator = ModelEvaluator(model, device)
    
    # Evaluate
    results = evaluator.evaluate_test_set(test_loader)
    
    # Print report
    evaluator.print_detailed_report(results)
    
    # Save plots
    if save_plots:
        os.makedirs(plot_dir, exist_ok=True)
        evaluator.plot_confusion_matrix(results, 
                                      os.path.join(plot_dir, 'confusion_matrix.png'))
        evaluator.plot_roc_curve(results, 
                               os.path.join(plot_dir, 'roc_curve.png'))
    
    return results


if __name__ == "__main__":
    # Example usage
    from dataset import create_data_loaders
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create test data loader
    data_path = "data_faces/real_vs_fake/real-vs-fake"
    _, _, test_loader = create_data_loaders(
        data_path=data_path,
        batch_size=32,
        num_workers=4
    )
    
    # Example: Evaluate local model
    model_path = "checkpoints/final_model.pth"
    if os.path.exists(model_path):
        results = evaluate_model_performance(
            model_path=model_path,
            test_loader=test_loader,
            model_type='resnet50',
            device=device
        )
        print(f"Final test accuracy: {results['test_accuracy']:.2f}%")
    else:
        print(f"Model checkpoint not found at {model_path}")
        print("Please train a model first or provide the correct path.")
    
    # Example: Evaluate GCS model
    # gcs_model_path = "gs://ml-image-detector/models/face_detector.pth"
    # results = evaluate_model_performance(
    #     model_path=gcs_model_path,
    #     test_loader=test_loader,
    #     model_type='resnet50',
    #     device=device
    # )
