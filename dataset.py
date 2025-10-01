"""
Dataset loader for real vs fake face detection.
Supports both local and Google Cloud Storage data sources.
"""

import os
import io
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from PIL import Image
import pandas as pd
from google.cloud import storage
from typing import Optional, Tuple, List
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FaceDataset(Dataset):
    """
    Custom dataset for face images with support for both local and GCS data.
    """
    
    def __init__(self, 
                 data_path: str,
                 split: str = 'train',
                 transform=None,
                 use_gcs: bool = False,
                 gcs_bucket: Optional[str] = None):
        """
        Initialize the dataset.
        
        Args:
            data_path: Path to data (local path or GCS path)
            split: Dataset split ('train', 'valid', 'test')
            transform: Transformations to apply to images
            use_gcs: Whether to use Google Cloud Storage
            gcs_bucket: GCS bucket name (required if use_gcs=True)
        """
        self.data_path = data_path
        self.split = split
        self.transform = transform
        self.use_gcs = use_gcs
        self.gcs_bucket = gcs_bucket
        
        if use_gcs:
            self._setup_gcs_client()
            self.samples = self._load_gcs_samples()
        else:
            self.samples = self._load_local_samples()
        
        logger.info(f"Loaded {len(self.samples)} samples for {split} split")
    
    def _setup_gcs_client(self):
        """Initialize GCS client."""
        try:
            self.gcs_client = storage.Client()
            logger.info("GCS client initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize GCS client: {e}")
            raise
    
    def _load_gcs_samples(self) -> List[Tuple[str, int]]:
        """Load sample paths and labels from GCS."""
        samples = []
        
        # Define class mapping
        class_to_idx = {'real': 0, 'fake': 1}
        
        bucket = self.gcs_client.bucket(self.gcs_bucket)
        
        for class_name, class_idx in class_to_idx.items():
            # Construct GCS path for this class and split
            gcs_prefix = f"{self.data_path}/{self.split}/{class_name}/"
            
            # List all blobs with this prefix
            blobs = bucket.list_blobs(prefix=gcs_prefix)
            
            for blob in blobs:
                if blob.name.lower().endswith(('.jpg', '.jpeg', '.png')):
                    samples.append((blob.name, class_idx))
        
        return samples
    
    def _load_local_samples(self) -> List[Tuple[str, int]]:
        """Load sample paths and labels from local filesystem."""
        samples = []
        
        # Define class mapping
        class_to_idx = {'real': 0, 'fake': 1}
        
        for class_name, class_idx in class_to_idx.items():
            class_dir = os.path.join(self.data_path, self.split, class_name)
            
            if not os.path.exists(class_dir):
                logger.warning(f"Directory {class_dir} does not exist")
                continue
            
            for filename in os.listdir(class_dir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    filepath = os.path.join(class_dir, filename)
                    samples.append((filepath, class_idx))
        
        return samples
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """Get a sample from the dataset."""
        filepath, label = self.samples[idx]
        
        if self.use_gcs:
            # Load image from GCS
            bucket = self.gcs_client.bucket(self.gcs_bucket)
            blob = bucket.blob(filepath)
            
            # Download image data
            image_data = blob.download_as_bytes()
            image = Image.open(io.BytesIO(image_data)).convert('RGB')
        else:
            # Load image from local filesystem
            image = Image.open(filepath).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def get_data_transforms(image_size: int = 128) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Get data transforms for training and validation.
    
    Args:
        image_size: Target image size (default: 128)
    
    Returns:
        Tuple of (train_transforms, val_transforms)
    """
    # ImageNet normalization
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    # Training transforms with augmentation
    train_transforms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    # Validation transforms (no augmentation)
    val_transforms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    
    return train_transforms, val_transforms


def create_data_loaders(data_path: str,
                       batch_size: int = 32,
                       num_workers: int = 4,
                       image_size: int = 128,
                       use_gcs: bool = False,
                       gcs_bucket: Optional[str] = None) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create data loaders for train, validation, and test sets.
    
    Args:
        data_path: Path to data directory or GCS path
        batch_size: Batch size for data loaders
        num_workers: Number of worker processes
        image_size: Target image size
        use_gcs: Whether to use Google Cloud Storage
        gcs_bucket: GCS bucket name (required if use_gcs=True)
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    train_transforms, val_transforms = get_data_transforms(image_size)
    
    # Create datasets
    train_dataset = FaceDataset(
        data_path=data_path,
        split='train',
        transform=train_transforms,
        use_gcs=use_gcs,
        gcs_bucket=gcs_bucket
    )
    
    val_dataset = FaceDataset(
        data_path=data_path,
        split='valid',
        transform=val_transforms,
        use_gcs=use_gcs,
        gcs_bucket=gcs_bucket
    )
    
    test_dataset = FaceDataset(
        data_path=data_path,
        split='test',
        transform=val_transforms,
        use_gcs=use_gcs,
        gcs_bucket=gcs_bucket
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


def sync_gcs_to_local(gcs_path: str, local_path: str, bucket_name: str):
    """
    Sync data from GCS to local filesystem.
    
    Args:
        gcs_path: GCS path to sync from
        local_path: Local path to sync to
        bucket_name: GCS bucket name
    """
    try:
        client = storage.Client()
        bucket = client.bucket(bucket_name)
        
        # Create local directory if it doesn't exist
        os.makedirs(local_path, exist_ok=True)
        
        # List all blobs with the given prefix
        blobs = bucket.list_blobs(prefix=gcs_path)
        
        logger.info(f"Syncing {gcs_path} from bucket {bucket_name} to {local_path}")
        
        for blob in blobs:
            # Create local file path
            local_file_path = os.path.join(local_path, blob.name[len(gcs_path):].lstrip('/'))
            
            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(local_file_path), exist_ok=True)
            
            # Download file
            blob.download_to_filename(local_file_path)
        
        logger.info("GCS sync completed successfully")
        
    except Exception as e:
        logger.error(f"Failed to sync from GCS: {e}")
        raise


if __name__ == "__main__":
    # Example usage
    data_path = "data_faces/real_vs_fake/real-vs-fake"
    
    # Test local data loading
    train_loader, val_loader, test_loader = create_data_loaders(
        data_path=data_path,
        batch_size=16,
        num_workers=2
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Test a batch
    for images, labels in train_loader:
        print(f"Batch shape: {images.shape}, Labels: {labels}")
        break
