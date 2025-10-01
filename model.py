"""
ResNet50-based model for real vs fake face detection.
Uses transfer learning with ImageNet pretrained weights.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class FaceDetectorModel(nn.Module):
    """
    ResNet50-based model for binary classification of real vs fake faces.
    """
    
    def __init__(self, 
                 num_classes: int = 2,
                 pretrained: bool = True,
                 freeze_backbone: bool = False,
                 dropout_rate: float = 0.5):
        """
        Initialize the model.
        
        Args:
            num_classes: Number of output classes (2 for binary classification)
            pretrained: Whether to use pretrained ImageNet weights
            freeze_backbone: Whether to freeze the backbone layers
            dropout_rate: Dropout rate for the classifier
        """
        super(FaceDetectorModel, self).__init__()
        
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.freeze_backbone = freeze_backbone
        
        # Load pretrained ResNet50
        self.backbone = models.resnet50(pretrained=pretrained)
        
        # Get the number of features from the last layer
        num_features = self.backbone.fc.in_features
        
        # Replace the final fully connected layer
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes)
        )
        
        # Freeze backbone if specified
        if freeze_backbone:
            self._freeze_backbone()
        
        logger.info(f"Model initialized with {num_classes} classes")
        logger.info(f"Pretrained: {pretrained}, Frozen backbone: {freeze_backbone}")
    
    def _freeze_backbone(self):
        """Freeze all backbone parameters except the final classifier."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # Unfreeze the final classifier
        for param in self.backbone.fc.parameters():
            param.requires_grad = True
        
        logger.info("Backbone layers frozen")
    
    def forward(self, x):
        """Forward pass through the model."""
        return self.backbone(x)
    
    def get_feature_extractor(self):
        """Get the feature extractor (backbone without final classifier)."""
        feature_extractor = nn.Sequential(*list(self.backbone.children())[:-1])
        return feature_extractor
    
    def unfreeze_all(self):
        """Unfreeze all parameters for fine-tuning."""
        for param in self.parameters():
            param.requires_grad = True
        logger.info("All parameters unfrozen for fine-tuning")


class FaceDetectorModelV2(nn.Module):
    """
    Alternative model architecture with more sophisticated classifier.
    """
    
    def __init__(self, 
                 num_classes: int = 2,
                 pretrained: bool = True,
                 freeze_backbone: bool = False,
                 dropout_rate: float = 0.3):
        """
        Initialize the enhanced model.
        
        Args:
            num_classes: Number of output classes
            pretrained: Whether to use pretrained ImageNet weights
            freeze_backbone: Whether to freeze the backbone layers
            dropout_rate: Dropout rate for the classifier
        """
        super(FaceDetectorModelV2, self).__init__()
        
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.freeze_backbone = freeze_backbone
        
        # Load pretrained ResNet50
        self.backbone = models.resnet50(pretrained=pretrained)
        
        # Get the number of features from the last layer
        num_features = self.backbone.fc.in_features
        
        # Remove the original classifier
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])
        
        # Add custom classifier with batch normalization
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.BatchNorm1d(num_features),
            nn.Dropout(dropout_rate),
            nn.Linear(num_features, 1024),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(1024),
            nn.Dropout(dropout_rate),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes)
        )
        
        # Freeze backbone if specified
        if freeze_backbone:
            self._freeze_backbone()
        
        logger.info(f"Enhanced model initialized with {num_classes} classes")
        logger.info(f"Pretrained: {pretrained}, Frozen backbone: {freeze_backbone}")
    
    def _freeze_backbone(self):
        """Freeze all backbone parameters except the classifier."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # Unfreeze the classifier
        for param in self.classifier.parameters():
            param.requires_grad = True
        
        logger.info("Backbone layers frozen")
    
    def forward(self, x):
        """Forward pass through the model."""
        features = self.backbone(x)
        output = self.classifier(features)
        return output
    
    def unfreeze_all(self):
        """Unfreeze all parameters for fine-tuning."""
        for param in self.parameters():
            param.requires_grad = True
        logger.info("All parameters unfrozen for fine-tuning")


def create_model(model_type: str = 'resnet50',
                num_classes: int = 2,
                pretrained: bool = True,
                freeze_backbone: bool = False,
                dropout_rate: float = 0.5) -> nn.Module:
    """
    Factory function to create different model architectures.
    
    Args:
        model_type: Type of model ('resnet50', 'resnet50_v2')
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights
        freeze_backbone: Whether to freeze backbone layers
        dropout_rate: Dropout rate for classifier
    
    Returns:
        Initialized model
    """
    if model_type == 'resnet50':
        model = FaceDetectorModel(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            dropout_rate=dropout_rate
        )
    elif model_type == 'resnet50_v2':
        model = FaceDetectorModelV2(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=freeze_backbone,
            dropout_rate=dropout_rate
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return model


def count_parameters(model: nn.Module) -> dict:
    """
    Count the number of trainable and total parameters in the model.
    
    Args:
        model: PyTorch model
    
    Returns:
        Dictionary with parameter counts
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'frozen': total_params - trainable_params
    }


if __name__ == "__main__":
    # Test model creation
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Test basic model
    model = create_model('resnet50', num_classes=2, pretrained=True, freeze_backbone=False)
    model = model.to(device)
    
    # Count parameters
    param_counts = count_parameters(model)
    print(f"Model parameters: {param_counts}")
    
    # Test forward pass
    dummy_input = torch.randn(2, 3, 128, 128).to(device)
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    
    # Test enhanced model
    model_v2 = create_model('resnet50_v2', num_classes=2, pretrained=True, freeze_backbone=False)
    model_v2 = model_v2.to(device)
    
    param_counts_v2 = count_parameters(model_v2)
    print(f"Enhanced model parameters: {param_counts_v2}")
    
    output_v2 = model_v2(dummy_input)
    print(f"Enhanced model output shape: {output_v2.shape}")
