import cv2
import torch
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset, DataLoader
from typing import List, Optional, Tuple

class AegisDataset(Dataset):
    """
    PyTorch Dataset for medical image training under domain shift.
    Handles loading, BGR->RGB conversion, and applying domain-shift augmentations.
    """
    def __init__(self, image_paths: List[str], labels: List[int], transform: Optional[A.Compose] = None):
        """
        Args:
            image_paths: List of file paths to images.
            labels: List of corresponding binary labels (0=Low Risk, 1=High Risk).
            transform: Albumentations transform pipeline.
        """
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image_path = self.image_paths[idx]
        label = self.labels[idx]

        # Safe image loading using OpenCV
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError(f"Could not load image at {image_path}")

        # Convert BGR -> RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Apply augmentations if provided
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']

        # Convert label to tensor
        label_tensor = torch.tensor(label, dtype=torch.float32)

        return image, label_tensor

def get_train_transforms() -> A.Compose:
    """
    Returns the training augmentation pipeline specifically designing for domain shift.
    Simulates low-quality phone cameras and environmental factors.
    """
    return A.Compose([
        A.Resize(height=224, width=224),
        
        # Domain-Shift Augmentations
        A.CoarseDropout(p=0.5), # Simulate dust / occlusion
        A.GaussNoise(p=0.5),    # Sensor grain
        A.OneOf([
            A.MotionBlur(p=1.0),
            A.Defocus(p=1.0)
        ], p=0.5),              # Shaky hands / focus issues
        A.RandomBrightnessContrast(p=0.5), # Poor lighting
        A.CLAHE(p=0.5),         # Essential for X-rays
        A.ISONoise(p=0.5),      # Camera sensor noise

        # Normalization and Tensor conversion
        A.Normalize(mean=(0, 0, 0), std=(1, 1, 1), max_pixel_value=255.0), # Normalize to [0, 1]
        ToTensorV2()
    ])

def get_val_transforms() -> A.Compose:
    """
    Returns the deterministic validation augmentation pipeline.
    """
    return A.Compose([
        A.Resize(height=224, width=224),
        A.CLAHE(p=1.0), # Consistent preprocessing
        A.Normalize(mean=(0, 0, 0), std=(1, 1, 1), max_pixel_value=255.0),
        ToTensorV2()
    ])

def create_dataloader(
    image_paths: List[str], 
    labels: List[int], 
    is_training: bool = True, 
    batch_size: int = 32
) -> DataLoader:
    """
    Factory function to create a configured DataLoader.
    
    Args:
        image_paths: List of file paths.
        labels: List of binary labels.
        is_training: Whether to use training transforms and shuffling.
        batch_size: Batch size.
        
    Returns:
        Configured PyTorch DataLoader.
    """
    if is_training:
        transform = get_train_transforms()
        shuffle = True
    else:
        transform = get_val_transforms()
        shuffle = False

    dataset = AegisDataset(image_paths, labels, transform=transform)

    # num_workers=2, pin_memory=True as required across platforms including Apple Silicon
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=2,
        pin_memory=True
    )
