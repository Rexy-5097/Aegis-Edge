import torch
import torch.nn as nn

class MicroAutoencoder(nn.Module):
    """
    Lightweight Convolutional Autoencoder for Out-Of-Distribution (OOD) detection.
    Compresses input (3, 224, 224) to a latent vector of size 64.
    """
    def __init__(self):
        super(MicroAutoencoder, self).__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            # 3 x 224 x 224 -> 16 x 112 x 112
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # 16 x 112 x 112 -> 32 x 56 x 56
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            # 32 x 56 x 56 -> 64 x 28 x 28
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Flatten(),
            # 64 * 28 * 28 = 50176 -> 64
            nn.Linear(64 * 28 * 28, 64)
        )
        
        # Decoder
        self.decoder_fc = nn.Linear(64, 64 * 28 * 28)
        
        self.decoder_conv = nn.Sequential(
            nn.Unflatten(1, (64, 28, 28)),
            
            # 64 x 28 x 28 -> 32 x 56 x 56
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            
            # 32 x 56 x 56 -> 16 x 112 x 112
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            
            # 16 x 112 x 112 -> 3 x 224 x 224
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        x = self.decoder_fc(x)
        x = self.decoder_conv(x)
        return x
