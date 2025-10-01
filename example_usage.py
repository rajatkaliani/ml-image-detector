"""
Example usage script for the face detection project.
Demonstrates how to use the different components.
"""

import torch
import os
from dataset import create_data_loaders
from model import create_model, count_parameters
from train import Trainer
from evaluate import evaluate_model_performance, ModelEvaluator
from utils import print_device_info, plot_training_curves, print_model_summary
from config import get_config


def example_training():
    """Example of training a model."""
    print("="*60)
    print("EXAMPLE: Training a Model")
    print("="*60)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print_device_info()
    
    # Get configuration
    config = get_config('development')  # Use development config for quick example
    
    # Create data loaders
    print("\nCreating data loaders...")
    train_loader, val_loader, test_loader = create_data_loaders(
        data_path=config.DATA_PATH,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
        image_size=config.IMAGE_SIZE
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Create model
    print("\nCreating model...")
    model = create_model(
        model_type=config.MODEL_TYPE,
        num_classes=config.NUM_CLASSES,
        pretrained=config.PRETRAINED,
        freeze_backbone=config.FREEZE_BACKBONE,
        dropout_rate=config.DROPOUT_RATE
    )
    
    print_model_summary(model)
    
    # Create trainer
    print("\nCreating trainer...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        learning_rate=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
        scheduler_patience=config.SCHEDULER_PATIENCE,
        early_stopping_patience=config.EARLY_STOPPING_PATIENCE,
        log_dir=config.LOG_DIR,
        save_dir=config.SAVE_DIR
    )
    
    # Train model (with reduced epochs for example)
    print("\nStarting training...")
    history = trainer.train(num_epochs=config.NUM_EPOCHS)
    
    print(f"\nTraining completed!")
    print(f"Final validation accuracy: {history['val_accuracies'][-1]:.2f}%")
    
    return history


def example_evaluation():
    """Example of evaluating a trained model."""
    print("="*60)
    print("EXAMPLE: Evaluating a Model")
    print("="*60)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Get configuration
    config = get_config('default')
    
    # Check if model exists
    model_path = os.path.join(config.SAVE_DIR, 'final_model.pth')
    if not os.path.exists(model_path):
        print(f"Model not found at {model_path}")
        print("Please train a model first or provide the correct path.")
        return None
    
    # Create test data loader
    print("Creating test data loader...")
    _, _, test_loader = create_data_loaders(
        data_path=config.DATA_PATH,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
        image_size=config.IMAGE_SIZE
    )
    
    # Evaluate model
    print("Evaluating model...")
    results = evaluate_model_performance(
        model_path=model_path,
        test_loader=test_loader,
        model_type=config.MODEL_TYPE,
        device=device,
        save_plots=True,
        plot_dir=config.PLOT_DIR
    )
    
    print(f"\nEvaluation completed!")
    print(f"Test accuracy: {results['test_accuracy']:.2f}%")
    print(f"ROC AUC: {results['roc_auc']:.4f}")
    
    return results


def example_model_analysis():
    """Example of analyzing model architecture."""
    print("="*60)
    print("EXAMPLE: Model Architecture Analysis")
    print("="*60)
    
    # Create different model variants
    models = {
        'ResNet50 Basic': create_model('resnet50', pretrained=True, freeze_backbone=False),
        'ResNet50 Frozen': create_model('resnet50', pretrained=True, freeze_backbone=True),
        'ResNet50 V2': create_model('resnet50_v2', pretrained=True, freeze_backbone=False)
    }
    
    print("Model Comparison:")
    print("-" * 40)
    
    for name, model in models.items():
        param_info = count_parameters(model)
        print(f"\n{name}:")
        print(f"  Total Parameters: {param_info['total']:,}")
        print(f"  Trainable Parameters: {param_info['trainable']:,}")
        print(f"  Frozen Parameters: {param_info['frozen']:,}")
        
        # Test forward pass
        dummy_input = torch.randn(1, 3, 128, 128)
        with torch.no_grad():
            output = model(dummy_input)
        print(f"  Output Shape: {output.shape}")


def example_data_analysis():
    """Example of analyzing the dataset."""
    print("="*60)
    print("EXAMPLE: Dataset Analysis")
    print("="*60)
    
    from utils import plot_class_distribution
    
    # Get configuration
    config = get_config('default')
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_data_loaders(
        data_path=config.DATA_PATH,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
        image_size=config.IMAGE_SIZE
    )
    
    # Analyze class distribution
    print("Analyzing class distribution...")
    
    train_dist = plot_class_distribution(train_loader, config.CLASS_NAMES, 
                                       os.path.join(config.PLOT_DIR, 'train_distribution.png'))
    val_dist = plot_class_distribution(val_loader, config.CLASS_NAMES,
                                     os.path.join(config.PLOT_DIR, 'val_distribution.png'))
    test_dist = plot_class_distribution(test_loader, config.CLASS_NAMES,
                                      os.path.join(config.PLOT_DIR, 'test_distribution.png'))
    
    print("\nClass Distribution Summary:")
    print(f"Train: {train_dist}")
    print(f"Validation: {val_dist}")
    print(f"Test: {test_dist}")


def main():
    """Main function to run examples."""
    print("Face Detection Project - Example Usage")
    print("="*60)
    
    # Create necessary directories
    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    os.makedirs('evaluation_plots', exist_ok=True)
    
    try:
        # Run examples
        print("\n1. Model Architecture Analysis")
        example_model_analysis()
        
        print("\n2. Dataset Analysis")
        example_data_analysis()
        
        print("\n3. Training Example")
        history = example_training()
        
        if history:
            print("\n4. Evaluation Example")
            results = example_evaluation()
        
        print("\n" + "="*60)
        print("All examples completed successfully!")
        print("="*60)
        
    except Exception as e:
        print(f"\nError running examples: {e}")
        print("Please check your data path and dependencies.")


if __name__ == "__main__":
    main()
