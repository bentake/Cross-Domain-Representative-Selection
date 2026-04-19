"""
MAE model supporting both grayscale (1 channel) and RGB (3 channels)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleMAE(nn.Module):
    def __init__(self, in_channels: int = 1, embed_dim: int = 256):
        super().__init__()
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, 4, 2, 1),
            nn.ReLU(True),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(True),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(True),
            nn.Conv2d(128, embed_dim, 4, 2, 1),
            # No activation — preserve full range for richer embeddings
        )
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, 128, 4, 2, 1),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(True),
            nn.ConvTranspose2d(32, in_channels, 4, 2, 1),
            nn.Sigmoid(),
        )
    
    def forward(self, x):
        return self.decoder(self.encoder(x))
    
    @torch.no_grad()
    def encode(self, x):
        z = self.encoder(x)
        return F.adaptive_avg_pool2d(z, 1).flatten(1)