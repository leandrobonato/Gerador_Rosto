"""DCGAN — Gerador e Discriminador, seguindo a arquitetura especificada:

Gerador:   z(100,) -> Dense(4x4x1024) -> ConvT 4->8 (512) -> ConvT 8->16 (256)
           -> ConvT 16->32 (128) -> ConvT 32->64 (3, Tanh)
Discriminador: img(64x64x3) -> Conv 64->32 (64) -> Conv 32->16 (128)
           -> Conv 16->8 (256) -> Conv 8->4 (512) -> Dense(1, Sigmoid)
"""
import torch
import torch.nn as nn


class Generator(nn.Module):
    def __init__(self, latent_dim: int = 100, feature_maps: int = 64, channels: int = 3):
        super().__init__()
        fm = feature_maps
        self.project = nn.Sequential(
            nn.Linear(latent_dim, fm * 16 * 4 * 4),
            nn.BatchNorm1d(fm * 16 * 4 * 4),
            nn.ReLU(True),
        )
        self.fm16 = fm * 16  # 1024 filtros no reshape 4x4, casando com a espec.

        self.conv_blocks = nn.Sequential(
            # 4x4 (1024) -> 8x8 (512)
            nn.ConvTranspose2d(fm * 16, fm * 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(fm * 8),
            nn.ReLU(True),
            # 8x8 (512) -> 16x16 (256)
            nn.ConvTranspose2d(fm * 8, fm * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(fm * 4),
            nn.ReLU(True),
            # 16x16 (256) -> 32x32 (128)
            nn.ConvTranspose2d(fm * 4, fm * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(fm * 2),
            nn.ReLU(True),
            # 32x32 (128) -> 64x64 (3)
            nn.ConvTranspose2d(fm * 2, channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.project(z)
        x = x.view(x.size(0), self.fm16, 4, 4)
        return self.conv_blocks(x)


class Discriminator(nn.Module):
    def __init__(self, feature_maps: int = 64, channels: int = 3):
        super().__init__()
        fm = feature_maps
        self.features = nn.Sequential(
            # 64x64 (3) -> 32x32 (64)  -- sem BatchNorm na 1a camada (padrão DCGAN)
            nn.Conv2d(channels, fm, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # 32x32 (64) -> 16x16 (128)
            nn.Conv2d(fm, fm * 2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(fm * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # 16x16 (128) -> 8x8 (256)
            nn.Conv2d(fm * 2, fm * 4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(fm * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # 8x8 (256) -> 4x4 (512)
            nn.Conv2d(fm * 4, fm * 8, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(fm * 8),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(fm * 8 * 4 * 4, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def weights_init(m: nn.Module):
    """Inicialização Normal(0, 0.02), recomendada no paper original do DCGAN."""
    classname = m.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)
