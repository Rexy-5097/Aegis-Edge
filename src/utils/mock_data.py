import os
import cv2
import numpy as np
import random
from typing import Tuple, List

def generate_mock_dataset(root_dir: str = "data/raw", num_images: int = 50) -> Tuple[List[str], List[int]]:
    """
    Generates a mock dataset of synthetic images for pipeline validation.
    
    Args:
        root_dir: Target directory to save images.
        num_images: Number of images to generate.
        
    Returns:
        List of image file paths and list of random binary labels.
    """
    # Ensure absolute path for robustness
    root_dir = os.path.abspath(root_dir)
    os.makedirs(root_dir, exist_ok=True)
    
    image_paths = []
    labels = []
    
    print(f"[MockData] Generating {num_images} synthetic images in {root_dir}...")
    
    for i in range(num_images):
        # 1. Generate Gaussian noise (224x224)
        # Mean 0.5, Std 0.1
        noise = np.random.normal(0.5, 0.1, (224, 224))
        
        # 2. Clip to [0, 1] and scale to [0, 255]
        noise = np.clip(noise, 0, 1)
        img_uint8 = (noise * 255).astype(np.uint8)
        
        # 3. Convert to 3-channel BGR (for OpenCV)
        img_bgr = cv2.merge([img_uint8, img_uint8, img_uint8])
        
        # 4. Save
        filename = f"synthetic_{i:04d}.jpg"
        filepath = os.path.join(root_dir, filename)
        cv2.imwrite(filepath, img_bgr)
        
        # 5. Assign label
        label = random.randint(0, 1)
        
        image_paths.append(filepath)
        labels.append(label)
        
    return image_paths, labels
