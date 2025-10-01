"""
Configuration file for the face detection project.
Contains default settings and configuration options.
"""

import os
from typing import Dict, Any


class Config:
    """Configuration class with default settings."""
    
    # Data configuration
    DATA_PATH = "data_faces/real_vs_fake/real-vs-fake"
    USE_GCS = False
    GCS_BUCKET = "ml-image-detector"
    GCS_DATA_PATH = "data_faces/real_vs_fake_subset"
    
    # Model configuration
    MODEL_TYPE = "resnet50"  # "resnet50" or "resnet50_v2"
    NUM_CLASSES = 2
    PRETRAINED = True
    FREEZE_BACKBONE = False
    DROPOUT_RATE = 0.5
    
    # Training configuration
    BATCH_SIZE = 32
    NUM_EPOCHS = 100
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4
    NUM_WORKERS = 4
    IMAGE_SIZE = 128
    
    # Early stopping and scheduling
    EARLY_STOPPING_PATIENCE = 10
    SCHEDULER_PATIENCE = 5
    
    # Directories
    SAVE_DIR = "checkpoints"
    LOG_DIR = "logs"
    PLOT_DIR = "evaluation_plots"
    RESULTS_DIR = "results"
    
    # GCS model saving
    SAVE_TO_GCS = False
    GCS_MODEL_BUCKET = "ml-image-detector"
    GCS_MODEL_PATH = "models"
    
    # Evaluation
    EVAL_PLOTS = True
    
    # Utility
    SEED = 42
    DEVICE = "auto"  # "auto", "cpu", "cuda"
    
    # ImageNet normalization
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]
    
    # Class names
    CLASS_NAMES = ["Real", "Fake"]
    
    @classmethod
    def get_training_config(cls) -> Dict[str, Any]:
        """Get training configuration as dictionary."""
        return {
            'batch_size': cls.BATCH_SIZE,
            'num_epochs': cls.NUM_EPOCHS,
            'learning_rate': cls.LEARNING_RATE,
            'weight_decay': cls.WEIGHT_DECAY,
            'num_workers': cls.NUM_WORKERS,
            'image_size': cls.IMAGE_SIZE,
            'early_stopping_patience': cls.EARLY_STOPPING_PATIENCE,
            'scheduler_patience': cls.SCHEDULER_PATIENCE,
            'save_dir': cls.SAVE_DIR,
            'log_dir': cls.LOG_DIR
        }
    
    @classmethod
    def get_model_config(cls) -> Dict[str, Any]:
        """Get model configuration as dictionary."""
        return {
            'model_type': cls.MODEL_TYPE,
            'num_classes': cls.NUM_CLASSES,
            'pretrained': cls.PRETRAINED,
            'freeze_backbone': cls.FREEZE_BACKBONE,
            'dropout_rate': cls.DROPOUT_RATE
        }
    
    @classmethod
    def get_data_config(cls) -> Dict[str, Any]:
        """Get data configuration as dictionary."""
        return {
            'data_path': cls.DATA_PATH,
            'use_gcs': cls.USE_GCS,
            'gcs_bucket': cls.GCS_BUCKET,
            'gcs_data_path': cls.GCS_DATA_PATH,
            'batch_size': cls.BATCH_SIZE,
            'num_workers': cls.NUM_WORKERS,
            'image_size': cls.IMAGE_SIZE
        }
    
    @classmethod
    def create_directories(cls):
        """Create necessary directories."""
        directories = [cls.SAVE_DIR, cls.LOG_DIR, cls.PLOT_DIR, cls.RESULTS_DIR]
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
    
    @classmethod
    def update_from_dict(cls, config_dict: Dict[str, Any]):
        """Update configuration from dictionary."""
        for key, value in config_dict.items():
            if hasattr(cls, key.upper()):
                setattr(cls, key.upper(), value)


# Environment-specific configurations
class DevelopmentConfig(Config):
    """Development configuration with smaller dataset and faster training."""
    BATCH_SIZE = 16
    NUM_EPOCHS = 10
    NUM_WORKERS = 2
    EARLY_STOPPING_PATIENCE = 5


class ProductionConfig(Config):
    """Production configuration optimized for performance."""
    BATCH_SIZE = 64
    NUM_EPOCHS = 200
    NUM_WORKERS = 8
    LEARNING_RATE = 5e-5
    EARLY_STOPPING_PATIENCE = 15


class GCSConfig(Config):
    """Configuration for Google Cloud Storage usage."""
    USE_GCS = True
    SAVE_TO_GCS = True
    GCS_BUCKET = "ml-image-detector"
    GCS_DATA_PATH = "data_faces/real_vs_fake_subset"
    GCS_MODEL_BUCKET = "ml-image-detector"
    GCS_MODEL_PATH = "models"


# Configuration presets
CONFIG_PRESETS = {
    'default': Config,
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'gcs': GCSConfig
}


def get_config(preset: str = 'default') -> Config:
    """
    Get configuration preset.
    
    Args:
        preset: Configuration preset name
    
    Returns:
        Configuration instance
    """
    if preset not in CONFIG_PRESETS:
        raise ValueError(f"Unknown config preset: {preset}. Available: {list(CONFIG_PRESETS.keys())}")
    
    return CONFIG_PRESETS[preset]


if __name__ == "__main__":
    # Example usage
    config = get_config('default')
    print("Default Configuration:")
    print(f"Batch Size: {config.BATCH_SIZE}")
    print(f"Learning Rate: {config.LEARNING_RATE}")
    print(f"Model Type: {config.MODEL_TYPE}")
    
    # Create directories
    config.create_directories()
    print("Directories created successfully!")
    
    # Get configuration dictionaries
    training_config = config.get_training_config()
    model_config = config.get_model_config()
    data_config = config.get_data_config()
    
    print("\nTraining Config:", training_config)
    print("Model Config:", model_config)
    print("Data Config:", data_config)
