import torch.nn as nn


class CAE(nn.Module):
    """
    Convolutional Autoencoder for image inpainting on CIFAR-10.

    Architecture:
        Encoder: (B, 3, 32, 32) -> (B, latent_channels, 4, 4)
        Decoder: (B, latent_channels, 4, 4) -> (B, 3, 32, 32)

    Args:
        latent_channels (int): Number of channels at the bottleneck.
                               Larger = more capacity, more memory.
                               Try: 32, 64, 128, 256
    """
    def __init__(self, latent_channels=128):
        super().__init__()

        # --- Encoder ---
        # Each Conv2d with stride=2 halves the spatial dimensions.
        # 32x32 -> 16x16 -> 8x8 -> 4x4
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),              # (B, 32, 16, 16)
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),             # (B, 64, 8, 8)
            nn.ReLU(),
            nn.Conv2d(64, latent_channels, kernel_size=3, stride=2, padding=1),# (B, latent_channels, 4, 4)
            nn.ReLU()
        )

        # --- Decoder ---
        # Each ConvTranspose2d with stride=2 doubles the spatial dimensions.
        # 4x4 -> 8x8 -> 16x16 -> 32x32
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, 64, kernel_size=3, stride=2, padding=1, output_padding=1), # (B, 64, 8, 8)
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),              # (B, 32, 16, 16)
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=3, stride=2, padding=1, output_padding=1),               # (B, 3, 32, 32)
            nn.Tanh()  # Output range [-1, 1] to match normalized input
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)
    
model = CAE(latent_channels=128)
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total Trainable Parameters: {total_params:,}")

