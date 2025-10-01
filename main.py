"""
Main entry point for the real vs fake face detection project.
Supports training, evaluation, and inference modes.
"""

import argparse
import os
import torch
import logging
from typing import Optional

from dataset import create_data_loaders, sync_gcs_to_local
from model import create_model
from train import Trainer
from evaluate import evaluate_model_performance, ModelEvaluator
from utils import (
    print_device_info, set_random_seeds, create_directory_structure,
    plot_training_curves, save_training_metrics, print_model_summary
)

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Real vs Fake Face Detection')
    
    # Mode selection
    parser.add_argument('--mode', type=str, choices=['train', 'eval', 'inference'],
                       default='train', help='Mode to run the script in')
    
    # Data configuration
    parser.add_argument('--data_path', type=str, 
                       default='data_faces/real_vs_fake/real-vs-fake',
                       help='Path to data directory')
    parser.add_argument('--use_gcs', action='store_true',
                       help='Use Google Cloud Storage for data')
    parser.add_argument('--gcs_bucket', type=str,
                       help='GCS bucket name (required if use_gcs=True)')
    parser.add_argument('--gcs_data_path', type=str,
                       help='GCS data path (required if use_gcs=True)')
    
    # Model configuration
    parser.add_argument('--model_type', type=str, choices=['resnet50', 'resnet50_v2'],
                       default='resnet50', help='Model architecture to use')
    parser.add_argument('--pretrained', action='store_true', default=True,
                       help='Use pretrained weights')
    parser.add_argument('--freeze_backbone', action='store_true',
                       help='Freeze backbone layers during training')
    parser.add_argument('--dropout_rate', type=float, default=0.5,
                       help='Dropout rate for classifier')
    
    # Training configuration
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--num_epochs', type=int, default=100,
                       help='Number of epochs to train')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                       help='Learning rate for optimizer')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay for optimizer')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of worker processes for data loading')
    parser.add_argument('--image_size', type=int, default=128,
                       help='Image size for training')
    
    # Early stopping and scheduling
    parser.add_argument('--early_stopping_patience', type=int, default=10,
                       help='Patience for early stopping')
    parser.add_argument('--scheduler_patience', type=int, default=5,
                       help='Patience for learning rate scheduler')
    
    # Model saving and loading
    parser.add_argument('--checkpoint_path', type=str,
                       help='Path to model checkpoint for evaluation/inference')
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                       help='Directory to save model checkpoints')
    parser.add_argument('--log_dir', type=str, default='logs',
                       help='Directory for tensorboard logs')
    parser.add_argument('--save_to_gcs', action='store_true',
                       help='Save trained model to GCS')
    parser.add_argument('--gcs_model_bucket', type=str,
                       help='GCS bucket for saving model')
    parser.add_argument('--gcs_model_path', type=str,
                       help='GCS path for saving model')
    
    # Evaluation configuration
    parser.add_argument('--eval_plots', action='store_true', default=True,
                       help='Generate evaluation plots')
    parser.add_argument('--plot_dir', type=str, default='evaluation_plots',
                       help='Directory to save evaluation plots')
    
    # Utility configuration
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    parser.add_argument('--device', type=str, choices=['auto', 'cpu', 'cuda'],
                       default='auto', help='Device to use for training')
    
    return parser.parse_args()


def setup_environment(args):
    """Set up the environment for training/evaluation."""
    # Set random seeds
    set_random_seeds(args.seed)
    
    # Create directory structure
    create_directory_structure('.')
    
    # Set device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    # Print device information
    print_device_info()
    logger.info(f"Using device: {device}")
    
    return device


def prepare_data(args):
    """Prepare data loaders based on configuration."""
    if args.use_gcs:
        if not args.gcs_bucket or not args.gcs_data_path:
            raise ValueError("gcs_bucket and gcs_data_path are required when use_gcs=True")
        
        # Sync GCS data to local if needed
        local_data_path = 'temp_data'
        sync_gcs_to_local(args.gcs_data_path, local_data_path, args.gcs_bucket)
        data_path = local_data_path
    else:
        data_path = args.data_path
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        data_path=data_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        use_gcs=args.use_gcs,
        gcs_bucket=args.gcs_bucket
    )
    
    logger.info(f"Data loaders created successfully")
    logger.info(f"Train batches: {len(train_loader)}")
    logger.info(f"Validation batches: {len(val_loader)}")
    logger.info(f"Test batches: {len(test_loader)}")
    
    return train_loader, val_loader, test_loader


def train_model(args, device):
    """Train the model."""
    logger.info("Starting training mode...")
    
    # Prepare data
    train_loader, val_loader, test_loader = prepare_data(args)
    
    # Create model
    model = create_model(
        model_type=args.model_type,
        num_classes=2,
        pretrained=args.pretrained,
        freeze_backbone=args.freeze_backbone,
        dropout_rate=args.dropout_rate
    )
    
    # Print model summary
    print_model_summary(model)
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        scheduler_patience=args.scheduler_patience,
        early_stopping_patience=args.early_stopping_patience,
        log_dir=args.log_dir,
        save_dir=args.save_dir
    )
    
    # Train model
    history = trainer.train(num_epochs=args.num_epochs)
    
    # Save training metrics
    save_training_metrics(history, os.path.join(args.save_dir, 'training_metrics.json'))
    
    # Plot training curves
    plot_training_curves(history, os.path.join(args.plot_dir, 'training_curves.png'))
    
    # Save model to GCS if requested
    if args.save_to_gcs:
        if not args.gcs_model_bucket or not args.gcs_model_path:
            logger.warning("GCS model bucket and path not specified, skipping GCS save")
        else:
            trainer.save_to_gcs(args.gcs_model_bucket, args.gcs_model_path)
    
    logger.info("Training completed successfully!")
    return history


def evaluate_model(args, device):
    """Evaluate the model."""
    logger.info("Starting evaluation mode...")
    
    if not args.checkpoint_path:
        raise ValueError("checkpoint_path is required for evaluation mode")
    
    # Prepare data
    train_loader, val_loader, test_loader = prepare_data(args)
    
    # Evaluate model
    results = evaluate_model_performance(
        model_path=args.checkpoint_path,
        test_loader=test_loader,
        model_type=args.model_type,
        device=device,
        save_plots=args.eval_plots,
        plot_dir=args.plot_dir
    )
    
    logger.info("Evaluation completed successfully!")
    return results


def run_inference(args, device):
    """Run inference on new images."""
    logger.info("Starting inference mode...")
    
    if not args.checkpoint_path:
        raise ValueError("checkpoint_path is required for inference mode")
    
    # Load model
    if args.checkpoint_path.startswith('gs://'):
        from evaluate import load_model_from_gcs
        gcs_path = args.checkpoint_path[5:]  # Remove 'gs://'
        bucket_name, model_file = gcs_path.split('/', 1)
        model = load_model_from_gcs(bucket_name, model_file, args.model_type, device)
    else:
        from evaluate import load_model_from_checkpoint
        model = load_model_from_checkpoint(args.checkpoint_path, args.model_type, device)
    
    # Create evaluator
    evaluator = ModelEvaluator(model, device)
    
    # TODO: Add inference on single images or batches
    logger.info("Inference mode not fully implemented yet")
    logger.info("Use evaluation mode to test on the test set")


def main():
    """Main function."""
    args = parse_arguments()
    
    # Set up environment
    device = setup_environment(args)
    
    try:
        if args.mode == 'train':
            history = train_model(args, device)
        elif args.mode == 'eval':
            results = evaluate_model(args, device)
        elif args.mode == 'inference':
            run_inference(args, device)
        else:
            raise ValueError(f"Unknown mode: {args.mode}")
    
    except Exception as e:
        logger.error(f"Error in {args.mode} mode: {e}")
        raise
    
    logger.info("Script completed successfully!")


if __name__ == "__main__":
    main()
