import os
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

# Adjust python path to include proj root
import sys
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.data_loader import create_dataloader
from src.models.ood_autoencoder import MicroAutoencoder

# Configuration
DATA_DIR = "data/raw"
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 1e-3

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

def train_ood():
    device = get_device()
    print(f"Using device: {device}")

    # 1. Setup Data
    # Assuming data exists in data/raw. Recursively find images.
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(DATA_DIR, '**', ext), recursive=True))
    
    if not image_paths:
        print(f"No images found in {DATA_DIR}. Please add data to train.")
        # Create dummy data for demonstration if empty, BUT script requires real data structure
        # User requested "Use ONLY valid medical images"
        # We will exit if no data found to be safe/clear
        return

    # Dummy labels (0) since OOD AE is unsupervised
    labels = [0] * len(image_paths)

    # Split into train/val (e.g., 80/20)
    split_idx = int(0.8 * len(image_paths))
    train_paths, val_paths = image_paths[:split_idx], image_paths[split_idx:]
    train_labels, val_labels = labels[:split_idx], labels[split_idx:]

    train_loader = create_dataloader(train_paths, train_labels, is_training=True, batch_size=BATCH_SIZE)
    val_loader = create_dataloader(val_paths, val_labels, is_training=False, batch_size=BATCH_SIZE)

    # 2. Setup Model
    model = MicroAutoencoder().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # 3. Training Loop
    print("Starting training...")
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        
        for images, _ in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            images = images.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, images)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * images.size(0)
            
        train_loss /= len(train_loader.dataset)
        print(f"Epoch {epoch+1} Loss: {train_loss:.6f}")

    # 4. Threshold Computation
    print("\nComputing OOD Threshold on Validation Set...")
    model.eval()
    mse_scores = []

    with torch.no_grad():
        for images, _ in val_loader:
            images = images.to(device)
            reconstructions = model(images)
            
            # Compute MSE per image
            # images: (B, C, H, W)
            # mse per image: mean over C, H, W
            error = (images - reconstructions) ** 2
            error = error.mean(dim=[1, 2, 3]) # Shape: (B,)
            
            mse_scores.extend(error.cpu().numpy())

    mse_scores = np.array(mse_scores)
    mean_error = np.mean(mse_scores)
    std_deviation = np.std(mse_scores)
    
    threshold = mean_error + 3 * std_deviation
    
    print("----------------------------------------------------")
    print(f"Mean Reconstruction Error: {mean_error:.6f}")
    print(f"Standard Deviation:        {std_deviation:.6f}")
    print(f"OOD THRESHOLD:             {threshold:.6f}")
    print("----------------------------------------------------")
    
    # Save model
    os.makedirs("src/training/checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "src/training/checkpoints/ood_autoencoder.pth")
    print("Model saved to src/training/checkpoints/ood_autoencoder.pth")

if __name__ == "__main__":
    train_ood()
